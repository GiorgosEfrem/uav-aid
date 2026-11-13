"""Run a geometry-aware CFD graph resolution study for selected wings.

Set DATASET_PATH and WING_IDS below. Run from the uav-aid repository or
place this script inside it so the existing XML reader can be found.
"""
from heapq import heappop, heappush
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# Add repository root to Python path.
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from scripts.xml_summary import read_xml_file
from scripts.plot_config import configure_matplotlib

configure_matplotlib()

def parse_node_ids(values):
    # Read as strings first so IDs are never rounded through a float.
    ids = values.astype("string").str.strip()
    if not ids.str.fullmatch(r"[+-]?[0-9]+").fillna(False).all():
        raise ValueError("Expected integer node IDs.")
    return ids.astype("int64").to_numpy()


def load_cfd_surface(path):
    """Recover face boundary walks from the cyclic edge order at each node."""
    mesh = pd.read_csv(path, dtype={"Node_ID": "string", "Connected_Node_IDs": "string"})
    node_ids = parse_node_ids(mesh["Node_ID"])
    if len(node_ids) == 0 or len(set(node_ids)) != len(node_ids):
        raise ValueError("CFD mesh must contain unique node IDs.")
    coords = mesh[["x", "y", "z"]].to_numpy(dtype=float)
    if not np.isfinite(coords).all():
        raise ValueError("CFD mesh coordinates must be finite.")
    normals = mesh[["nx", "ny", "nz"]].to_numpy(dtype=float)
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(~np.isfinite(lengths) | (lengths == 0)):
        raise ValueError("CFD normals must be finite and nonzero.")
    normals /= lengths[:, None]
    row_for_id = {node_id: row for row, node_id in enumerate(node_ids)}

    neighbors = [set() for _ in node_ids]
    for i, connected in enumerate(mesh["Connected_Node_IDs"].fillna("")):
        for token in connected.split("|"):
            if not token.strip():
                continue
            try:
                j = row_for_id[int(token)]
            except (KeyError, ValueError) as error:
                raise ValueError(f"Invalid neighbor {token!r} at CFD node {node_ids[i]}.") from error
            if i == j:
                raise ValueError(f"Self-edge at CFD node {node_ids[i]}.")
            neighbors[i].add(j)
            neighbors[j].add(i)

    # Viewed from the CSV normal, the predecessor of the incoming edge
    # keeps the face on the left as the boundary is traversed.
    axes = np.eye(3)[np.argmin(np.abs(normals), axis=1)]
    tangent_x = np.cross(axes, normals)
    tangent_x /= np.linalg.norm(tangent_x, axis=1)[:, None]
    tangent_y = np.cross(normals, tangent_x)
    successor = {}
    for i, adjacent in enumerate(neighbors):
        if len(adjacent) < 2:
            raise ValueError(f"CFD node {node_ids[i]} has fewer than two neighbors.")
        adjacent = np.asarray(sorted(adjacent), dtype=np.int64)
        offsets = coords[adjacent] - coords[i]
        x = offsets @ tangent_x[i]
        y = offsets @ tangent_y[i]
        if np.any(np.hypot(x, y) <= 1e-10 * np.linalg.norm(offsets, axis=1)):
            raise ValueError(f"Undefined tangent direction at CFD node {node_ids[i]}.")
        angles = np.arctan2(y, x)
        order = np.argsort(angles)
        sorted_angles = angles[order]
        angle_steps = np.diff(np.r_[sorted_angles, sorted_angles[0] + 2 * np.pi])
        if np.any(angle_steps <= 1e-10):
            raise ValueError(f"Ambiguous edge order at CFD node {node_ids[i]}.")
        ordered = adjacent[order].tolist()
        for j, k in zip(ordered, ordered[-1:] + ordered[:-1]):
            successor[j, i] = (i, k)

    triangles, quads, boundary_walks = [], [], []
    face_edges = set()
    seen = set()
    for start in successor:
        if start in seen:
            continue
        walk, directed_edges = [], []
        edge = start
        while edge not in seen:
            seen.add(edge)
            directed_edges.append(edge)
            walk.append(edge[0])
            edge = successor[edge]

        if len(walk) in (3, 4) and len(set(walk)) == len(walk):
            points = coords[walk] - coords[walk[0]]
            area_vector = np.cross(points, np.roll(points, -1, axis=0)).sum(axis=0)
            if area_vector @ normals[walk].sum(axis=0) > 0:
                (triangles if len(walk) == 3 else quads).append(walk)
                face_edges.update(directed_edges)
                continue
        boundary_walks.append(directed_edges)

    # Every edge must bound at least one recovered face. Each discarded
    # walk must consist of genuine boundary edges of that reconstruction.
    for walk in boundary_walks:
        if any((j, i) not in face_edges for i, j in walk):
            sample = [int(node_ids[i]) for i, _ in walk[:8]]
            raise ValueError(
                f"Could not recover a triangle/quad mesh near CFD IDs {sample}. "
                "Check that the CSV contains the original surface edges and consistent normals."
            )
    if not triangles and not quads:
        raise ValueError("No CFD faces were recovered.")
    return (
        node_ids, coords, normals,
        np.asarray(triangles, dtype=np.int64).reshape(-1, 3),
        np.asarray(quads, dtype=np.int64).reshape(-1, 4),
        np.asarray([(i, j) for i, j in successor if i < j], dtype=np.int64),
    )


def read_cfd_fields(path, node_ids, mesh_coords, coordinate_tolerance_m):
    """Return field rows in CFD mesh order, with verified ID or coordinate matching."""
    field_columns = ["pressure", "x-wall-shear", "y-wall-shear", "z-wall-shear"]
    header = pd.read_csv(path, nrows=0).columns
    id_names = {"nodeid", "nodenumber"}
    id_columns = [name for name in header if "".join(filter(str.isalnum, name.lower())) in id_names]
    data = pd.read_csv(path, dtype={name: "string" for name in id_columns})
    data.columns = data.columns.str.strip()
    if not data.columns.is_unique:
        raise ValueError(f"{path.name} contains duplicate column names.")
    if len(data) != len(node_ids):
        raise ValueError(f"{path.name} has {len(data)} rows for {len(node_ids)} CFD nodes.")

    coordinate_columns = next(
        (columns for columns in (["x-coordinate", "y-coordinate", "z-coordinate"], ["x", "y", "z"])
         if all(column in data for column in columns)),
        None,
    )
    coords = None if coordinate_columns is None else data[coordinate_columns].to_numpy(dtype=float)
    if coords is not None and not np.isfinite(coords).all():
        raise ValueError(f"{path.name} contains non-finite coordinates.")

    for id_column in id_columns:
        ids = pd.Index(parse_node_ids(data[id_column.strip()]))
        if ids.is_unique:
            order = ids.get_indexer(node_ids)
            if np.all(order >= 0) and (
                coords is None or np.all(np.linalg.norm(coords[order] - mesh_coords, axis=1)
                                        <= coordinate_tolerance_m)
            ):
                return data[field_columns].to_numpy(dtype=float)[order]

    if coords is None:
        raise ValueError(f"{path.name} needs matching node IDs or XYZ coordinates.")
    # Require a unique coordinate match. Coincident nodes need matching IDs.
    distances, indices = cKDTree(coords).query(mesh_coords, k=2)
    order = indices[:, 0]
    if (
        np.any(distances[:, 0] > coordinate_tolerance_m)
        or np.any(distances[:, 1] <= coordinate_tolerance_m)
        or len(np.unique(order)) != len(order)
    ):
        raise ValueError(
            f"{path.name} has missing or ambiguous CFD mesh coordinate matches "
            f"within {coordinate_tolerance_m:g} m. Check coordinates and node IDs."
        )
    return data[field_columns].to_numpy(dtype=float)[order]


def nodal_areas(coords, triangles, quads):
    """Return nodal areas and the original surface triangulated for plotting."""
    area = np.zeros(len(coords))

    def area_vectors(points):
        return np.cross(points[..., 1, :] - points[..., 0, :],
                        points[..., 2, :] - points[..., 0, :])

    tri_area = 0.5 * np.linalg.norm(area_vectors(coords[triangles]), axis=1)
    pts = coords[quads]
    splits = np.array([[[0, 1, 2], [0, 2, 3]], [[0, 1, 3], [1, 2, 3]]])
    vectors = area_vectors(pts[:, splits])
    ref = vectors[:, 0].sum(axis=1)
    valid = (np.einsum("qdti,qi->qdt", vectors, ref) > 0).all(axis=2)
    if np.any(~valid.any(axis=1)) or np.any(tri_area <= 0):
        raise ValueError("Recovered surface has a degenerate triangle or an invalid quad.")
    diag_lengths = np.stack([
        np.linalg.norm(pts[:, 2] - pts[:, 0], axis=1),
        np.linalg.norm(pts[:, 3] - pts[:, 1], axis=1),
    ], axis=1)
    diag = np.argmin(np.where(valid, diag_lengths, np.inf), axis=1)
    quad_area = 0.5 * np.linalg.norm(vectors[np.arange(len(pts)), diag], axis=2).sum(axis=1)
    for faces, face_area in ((triangles, tri_area), (quads, quad_area)):
        np.add.at(area, faces.ravel(), np.repeat(face_area / faces.shape[1], faces.shape[1]))
    if np.any(~np.isfinite(area) | (area <= 0)):
        raise ValueError("Every fine node must have positive finite nodal area.")
    quad_triangles = quads[np.arange(len(quads))[:, None, None], splits[diag]]
    return area, np.concatenate([triangles, quad_triangles.reshape(-1, 3)])


def pick_seeds(coords, normals, area, components, leading_edge, n_patches):
    """Split spatial bins by physical extent and normal variation, then seed each bin."""
    heap = []
    counter = 0

    def push(rows):
        nonlocal counter
        xyz = coords[rows]
        span = np.ptp(xyz, axis=0)
        axis = int(np.argmax(span))
        # Favor additional samples where the surface normal varies within a bin.
        spread = 1 - min(1.0, np.linalg.norm(normals[rows].mean(axis=0)))
        score = -1.0
        if len(rows) > 1:
            score = span[axis] * (1 + 2 * spread) * (1 + 4 * leading_edge[rows].mean())
        heappush(heap, (-score, counter, axis, rows))
        counter += 1

    ordered = np.argsort(components, kind="stable")
    starts = np.flatnonzero(np.diff(components[ordered])) + 1
    for rows in np.split(ordered, starts):
        push(rows)
    if not len(heap) <= n_patches <= len(coords):
        raise ValueError(f"Patch count {n_patches} must be between {len(heap)} and {len(coords)}.")

    while len(heap) < n_patches:
        _, _, axis, rows = heappop(heap)
        order = rows[np.argsort(coords[rows, axis], kind="stable")]
        split = len(order) // 2
        push(order[:split])
        push(order[split:])

    seeds = []
    for _, _, _, rows in heap:
        center = np.average(coords[rows], weights=area[rows], axis=0)
        seed = rows[np.argmin(np.sum((coords[rows] - center)**2, axis=1))]
        seeds.append(seed)
    return np.sort(seeds)


def grow_patches(growth, normals, seeds, budget, leading_edge, max_seed_angle_deg):
    """Grow connected patches with a hard limit relative to each seed normal."""
    n = len(normals)
    limit = np.cos(np.deg2rad(max_seed_angle_deg))
    adjacency = [
        list(zip(growth.indices[a:b], growth.data[a:b]))
        for a, b in zip(growth.indptr[:-1], growth.indptr[1:])
    ]
    seeds = list(map(int, seeds))
    labels = np.full(n, -1, dtype=int)
    parent = np.full(n, -1, dtype=int)
    distance = np.zeros(n)
    children = np.zeros(n, dtype=int)
    queue = []

    def enqueue(node, patch):
        seed_normal = normals[seeds[patch]]
        for neighbor, cost in adjacency[node]:
            if labels[neighbor] < 0 and normals[neighbor] @ seed_normal >= limit:
                heappush(queue, (distance[node] + cost, patch, int(neighbor), node))

    labels[seeds] = np.arange(len(seeds))
    for patch, seed in enumerate(seeds):
        enqueue(seed, patch)

    unassigned = np.argsort(-leading_edge, kind="stable")
    next_node = 0
    while True:
        while queue:
            cost, patch, node, previous = heappop(queue)
            if labels[node] >= 0:
                continue
            labels[node] = patch
            parent[node] = previous
            children[previous] += 1
            distance[node] = cost
            enqueue(node, patch)

        while next_node < n and labels[unassigned[next_node]] >= 0:
            next_node += 1
        if next_node == n:
            break
        if len(seeds) == budget:
            return None
        node = int(unassigned[next_node])
        labels[node] = len(seeds)
        seeds.append(node)
        enqueue(node, labels[node])

    repair_count = len(seeds)
    # Use spare seeds to split distant leaf nodes, prioritizing the leading edge.
    # Removing a leaf from its growth tree preserves the old patch's connectivity.
    priority = distance * (1 + 4 * leading_edge)
    leaves = []
    for node in np.flatnonzero((children == 0) & (parent >= 0)):
        heappush(leaves, (-priority[node], int(node)))
    while len(seeds) < budget:
        _, node = heappop(leaves)
        previous = parent[node]
        labels[node] = len(seeds)
        seeds.append(node)
        children[previous] -= 1
        if children[previous] == 0 and parent[previous] >= 0:
            heappush(leaves, (-priority[previous], previous))

    return labels, np.asarray(seeds), repair_count


def patch_sum(values, fine_to_patch, count):
    shape = (count,) + values.shape[1:]
    result = np.zeros(shape, dtype=float)
    np.add.at(result, fine_to_patch, values)
    return result


def coefficients(fields, geometry, aoa, sref, mac):
    """Use the baseline wind-axis convention and pitching moment about the origin."""
    area_normal, pressure_moment_weight, area_position, area = geometry
    cp, cf = fields[:, :1], fields[:, 1:]
    pressure_force = (-cp * area_normal).sum(axis=0)
    shear_force = (cf * area[:, None]).sum(axis=0)
    moment = (-cp * pressure_moment_weight + np.cross(area_position, cf)).sum(axis=0)
    angle = np.deg2rad(float(aoa))
    drag_direction = np.array([np.cos(angle), 0.0, np.sin(angle)])
    lift_direction = np.array([-np.sin(angle), 0.0, np.cos(angle)])
    cd_p = pressure_force @ drag_direction / sref
    cd_f = shear_force @ drag_direction / sref
    return {
        "CL": (pressure_force + shear_force) @ lift_direction / sref,
        "CD": cd_p + cd_f,
        "CD_pressure": cd_p,
        "CD_friction": cd_f,
        "Cm_0": moment[1] / (sref * mac),
    }


def plot_contours(output, wing_id, coords, triangles, dense, coarse, aoa, target_names):
    """Plot the two faces of the wing with shared dense/coarse color limits."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import Normalize, TwoSlopeNorm

    xyz = coords[triangles]
    normal_z = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])[:, 2]
    xy = xyz[:, :, [1, 0]]  # span across the page, streamwise coordinate vertically
    sides = (normal_z > 0, normal_z < 0)

    for column, name in enumerate(target_names):
        # Display the same triangle averages for both fields on the same surface.
        values = (dense[triangles, column].mean(axis=1), coarse[triangles, column].mean(axis=1))
        residual = values[1] - values[0]
        lo = min(v.min() for v in values)
        hi = max(v.max() for v in values)
        if lo == hi:
            margin = max(abs(lo) * 1e-6, 1e-12)
            lo, hi = lo - margin, hi + margin
        norm = Normalize(lo, hi)
        limit = max(float(np.abs(residual).max()), 1e-12)
        error_norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True,
                                 layout="constrained")
        for row, (mask, side) in enumerate(zip(sides, ("Upper", "Lower"))):
            for col, (field, label) in enumerate(zip(
                (*values, residual), ("Dense CFD", "Coarse patch values", "Coarse − dense")
            )):
                ax = axes[row, col]
                collection = PolyCollection(
                    xy[mask], array=field[mask], edgecolors="none",
                    cmap="RdBu_r" if col == 2 else "viridis",
                    norm=error_norm if col == 2 else norm,
                )
                ax.add_collection(collection)
                ax.set_xlim(coords[:, 1].min(), coords[:, 1].max())
                ax.set_ylim(coords[:, 0].max(), coords[:, 0].min())
                ax.set_aspect("equal")
                ax.set_title(f"{side} | {label}")
                if row == 1:
                    ax.set_xlabel("Spanwise y [m]")
                if col == 0:
                    ax.set_ylabel("Streamwise x [m]")
                if col == 1:
                    shared_color = collection
                if col == 2:
                    error_color = collection
        fig.colorbar(shared_color, ax=axes[:, :2], orientation="horizontal", shrink=0.65, label=name)
        fig.colorbar(error_color, ax=axes[:, 2], orientation="horizontal", shrink=0.8,
                     label=f"Δ{name}")
        fig.suptitle(f"Wing {wing_id} | {name} | AoA {aoa:+g}°")
        fig.savefig(output / f"{name}_aoa_{aoa:+g}.png", dpi=150)
        plt.close(fig)


def plot_graph(path, wing_id, coords, edge_index):
    """Draw the actual coarse patch centroids and inherited edges in 3D."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    undirected = edge_index[:, edge_index[0] < edge_index[1]].T
    segments = coords[undirected]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), subplot_kw={"projection": "3d"},
                             layout="constrained")
    for ax, elev, azim in zip(axes, (65, 20), (-80, -55)):
        ax.add_collection3d(Line3DCollection(segments, colors="#526679", linewidths=0.25,
                                              alpha=0.45))
        ax.scatter(*coords.T, s=2, color="#137e8e", depthshade=False)
        ax.set_box_aspect(np.maximum(np.ptp(coords, axis=0), 1e-6))
        ax.set(xlabel="x [m]", ylabel="y [m]", zlabel="z [m]")
        ax.view_init(elev=elev, azim=azim)
    fig.suptitle(f"Wing {wing_id} coarse graph | {len(coords):,} nodes · {len(undirected):,} edges")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_patch_map(path, wing_id, coords, triangles, fine_edges, fine_to_patch,
                   patch_coords, edge_index, show_coarse_edges):
    """Draw categorical patch regions on the CFD surface in upper and lower views."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection

    count = len(patch_coords)

    # Use the original patch interfaces to choose contrasting neighbor colors,
    # including interfaces whose coarse graph edge was pruned.
    patch_pairs = fine_to_patch[fine_edges]
    patch_pairs = patch_pairs[patch_pairs[:, 0] != patch_pairs[:, 1]]
    patch_pairs = np.unique(np.sort(patch_pairs, axis=1), axis=0)
    neighbors = [set() for _ in range(count)]
    for a, b in patch_pairs:
        neighbors[a].add(b)
        neighbors[b].add(a)

    rng = np.random.default_rng(42)
    color_ids = np.full(count, -1, dtype=int)
    palette = list(plt.get_cmap("tab20").colors)
    for patch in sorted(range(count), key=lambda i: (-len(neighbors[i]), i)):
        used = {color_ids[other] for other in neighbors[patch]}
        available = [i for i in range(len(palette)) if i not in used]
        if not available:
            palette.append(tuple(rng.uniform(0.2, 0.9, size=3)))
            available = [len(palette) - 1]
        color_ids[patch] = rng.choice(available)
    patch_colors = np.asarray(palette)[color_ids]

    xyz = coords[triangles]
    xy = xyz[:, :, [1, 0]]  # spanwise y horizontally, streamwise x vertically
    normal_z = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])[:, 2]
    labels = fine_to_patch[triangles]
    homogeneous = (labels == labels[:, :1]).all(axis=1)

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, sharey=True,
                             layout="constrained")
    # The optional overlay uses only the actual coarse edges in edge_index.
    graph_edges = edge_index[:, edge_index[0] < edge_index[1]].T
    for ax, side, side_name in zip(axes, (normal_z > 0, normal_z < 0), ("Upper", "Lower")):
        uniform = side & homogeneous
        ax.add_collection(PolyCollection(xy[uniform], facecolors=patch_colors[labels[uniform, 0]],
                                         edgecolors="none", antialiaseds=False))

        # For a mixed triangle, assign a region to each vertex using the two
        # incident edge midpoints and the triangle centroid as boundaries.
        mixed = side & ~homogeneous
        points = xy[mixed]
        midpoints = 0.5 * (points + np.roll(points, -1, axis=1))
        centers = points.mean(axis=1)
        for k in range(3):
            regions = np.stack((points[:, k], midpoints[:, k], centers, midpoints[:, k - 1]), axis=1)
            ax.add_collection(PolyCollection(regions, facecolors=patch_colors[labels[mixed, k]],
                                             edgecolors="none", antialiaseds=False))

        if show_coarse_edges:
            # Draw an edge on a view only when both patches touch that surface.
            visible = np.zeros(count, dtype=bool)
            visible[labels[side].ravel()] = True
            edges = graph_edges[visible[graph_edges].all(axis=1)]
            ax.add_collection(LineCollection(patch_coords[edges][:, :, [1, 0]],
                                             colors="black", linewidths=0.3, alpha=0.42))
        ax.set_xlim(coords[:, 1].min(), coords[:, 1].max())
        ax.set_ylim(coords[:, 0].max(), coords[:, 0].min())
        ax.set_aspect("equal")
        ax.set_title(f"{side_name} surface", loc="left")
        ax.set_ylabel("Streamwise x [m]")

    axes[-1].set_xlabel("Spanwise y [m]")
    suffix = " with coarse edges" if show_coarse_edges else ""
    fig.suptitle(f"Wing {wing_id} | {count:,} patches{suffix}")
    fig.savefig(path, dpi=240)
    plt.close(fig)


def prepare_patch_growth(coords, normals, fine_edges, max_edge_angle_deg):
    """Build the fine graph used for patch growth and leading-edge seed weights."""
    a, b = fine_edges.T
    cosine = np.clip(np.sum(normals[a] * normals[b], axis=1), -1, 1)
    lengths = np.linalg.norm(coords[a] - coords[b], axis=1)
    if np.any(~np.isfinite(lengths) | (lengths <= 0)):
        raise ValueError("The CFD graph contains invalid or zero-length edges.")
    keep = cosine >= np.cos(np.deg2rad(max_edge_angle_deg))
    weights = lengths[keep] * (1 + 2 * (1 - cosine[keep]))
    a, b = a[keep], b[keep]
    n = len(coords)
    growth = csr_matrix((np.tile(weights, 2), (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    component_count, components = connected_components(growth, directed=False)

    # These CFD wings use y for span and increasing x from leading to trailing edge.
    x, y, _ = coords.T
    span = np.ptp(y)
    if span <= 0:
        raise ValueError("Expected a nonzero span along y.")
    strip = np.minimum((100 * (y - y.min()) / span).astype(int), 99)
    x_le = np.full(100, np.inf)
    x_te = np.full(100, -np.inf)
    np.minimum.at(x_le, strip, x)
    np.maximum.at(x_te, strip, x)
    valid = np.isfinite(x_le) & (x_te > x_le)
    if not valid.any():
        raise ValueError("Cannot estimate local chords from the spanwise strips.")
    occupied = np.flatnonzero(valid)
    start = np.interp(strip, occupied, x_le[valid])
    end = np.interp(strip, occupied, x_te[valid])
    chord_fraction = np.clip((x - start) / (end - start), 0, 1)
    return growth, component_count, components, chord_fraction


def partition_surface(coords, normals, area, growth, component_count, components,
                      leading_edge, count, max_seed_angle_deg):
    """Use the Wing 5 seed placement and hard normal cap for one patch count."""
    # Reserve part of the budget for seeding points blocked by the normal cap.
    initial_counts = dict.fromkeys(max(component_count, int(count * fraction))
                                  for fraction in (0.975, 0.95, 0.9, 0.8))
    for initial_count in initial_counts:
        seeds = pick_seeds(coords, normals, area, components, leading_edge, initial_count)
        partition = grow_patches(growth, normals, seeds, count, leading_edge, max_seed_angle_deg)
        if partition is not None:
            index, seeds, _ = partition
            return index, seeds
    return None


def build_coarse_edges(fine_edges, fine_to_patch, patch_coords, max_length_m=None):
    """Contract fine edges into unique coarse interfaces and optionally prune by length."""
    endpoints = fine_to_patch[fine_edges]
    edges = endpoints[endpoints[:, 0] != endpoints[:, 1]]
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    lengths = np.linalg.norm(patch_coords[edges[:, 1]] - patch_coords[edges[:, 0]], axis=1)
    inherited_count = len(edges)
    inherited_p95 = np.percentile(lengths, 95) if inherited_count else np.nan
    longest_inherited = lengths.max() if inherited_count else np.nan
    if max_length_m is not None:
        keep = lengths <= max_length_m
        edges, lengths = edges[keep], lengths[keep]

    # PyG-style directed edge index. CSV counts refer to undirected edges.
    edge_index = np.concatenate([edges, edges[:, ::-1]], axis=0).T
    n = len(patch_coords)
    adjacency = csr_matrix((np.ones(edge_index.shape[1]), tuple(edge_index)), shape=(n, n))
    component_count, component_ids = connected_components(adjacency, directed=False)
    stats = {
        "num_edges": len(edges),
        "num_edges_inherited": inherited_count,
        "num_edges_removed": inherited_count - len(edges),
        "edge_length_limit_m": max_length_m,
        "edge_length_p95_inherited_m": inherited_p95,
        "edge_length_max_inherited_m": longest_inherited,
        "edge_length_p95_m": np.percentile(lengths, 95) if len(lengths) else np.nan,
        "edge_length_max_m": lengths.max() if len(lengths) else np.nan,
        "graph_components": component_count,
        "isolated_nodes": int(np.count_nonzero(np.diff(adjacency.indptr) == 0)),
        "largest_component_fraction": np.bincount(component_ids).max() / n,
    }
    return edge_index, np.tile(lengths, 2), stats


if __name__ == "__main__":
    PATCH_COUNTS = [8000]
    WING_IDS = [5]
    
    DATASET_PATH = Path("C:/Users/User/Documents/SynologyDrive/INDIANA_data/public_100_wings")
    # DATASET_PATH = Path("Z:/public_100_wings")
    
    MAX_SEED_ANGLE_DEG = 5.0
    MAX_EDGE_ANGLE_DEG = 40.0
    LEADING_EDGE_CHORD_FRACTION = 0.16
    MAX_COARSE_EDGE_LENGTH_M = None  # Centroid-to-centroid distance in metres.
    PRESSURE_REFERENCE_PA = 0.0
    COORDINATE_TOLERANCE_M = 1e-6
    
    SAVE_PLOTS = True
    SAVE_PATCH_MAP = True
    SHOW_COARSE_EDGES_ON_PATCH_MAP = False
    PLOT_AOAS = (-4.0, 4.0, 12.0)  # None plots every AoA.
    TARGET_NAMES = ("Cp", "Cf_x", "Cf_y", "Cf_z")
    
    if SAVE_PLOTS or SAVE_PATCH_MAP:
        import matplotlib
        matplotlib.use("Agg")
    
    for ID in WING_IDS:
        
        folder_path = DATASET_PATH / f"wing_{ID}"
        XML_FILE = folder_path / f"wing_{ID}.xml"
        CFD_MESH_GRAPH_FILE = folder_path / f"wing_{ID}_cfd_mesh_surface_graph.csv"
        
        # Read the CFD surface and the XML reference values once per wing.
        node_ids, coords, normals, triangles, quads, fine_edges = load_cfd_surface(CFD_MESH_GRAPH_FILE)
        case_data = read_xml_file(XML_FILE, output_format="dataframe")
        mac = float(case_data["Geometry"]["MAC"])
        Sref = float(case_data["Geometry"]["Surface"])
        rho = float(case_data["FlightConditions"]["Density"])
        Vinf = float(case_data["FlightConditions"]["Speed"])
        q = 0.5 * rho * Vinf**2
        
        area, plot_triangles = nodal_areas(coords, triangles, quads)
        fine_area_normal = normals * area[:, None]
        geometry = (fine_area_normal, np.cross(coords, fine_area_normal), coords * area[:, None], area)
        growth, component_count, components, chord_fraction = prepare_patch_growth(
            coords, normals, fine_edges, MAX_EDGE_ANGLE_DEG,
        )
        leading_edge_weights = np.exp(-(chord_fraction / LEADING_EDGE_CHORD_FRACTION)**2)
        leading_edge = chord_fraction <= LEADING_EDGE_CHORD_FRACTION
        
        # Load each field file once, in XML AoA order.
        prefix, suffix = f"wing_{ID}_aoa_", "_field_data.csv"
        files = {}
        for path in sorted(folder_path.glob(f"{prefix}*{suffix}")):
            try:
                aoa = float(path.name[len(prefix):-len(suffix)])
            except ValueError:
                continue
            if aoa in files:
                raise ValueError(f"Two field CSVs for wing {ID}, AoA {aoa:g}°.")
            files[aoa] = path
        
        cases = []
        missing = []
        for aoa, cl, cd, cm in zip(case_data["Results"]["AoA"].tolist(), case_data["Results"]["CL"],
                                   case_data["Results"]["CD"], case_data["Results"]["Cm_0"]):
            aoa = float(aoa)
            if aoa not in files:
                missing.append(aoa)
                continue
            values = read_cfd_fields(files[aoa], node_ids, coords, COORDINATE_TOLERANCE_M)
            if not np.isfinite(values).all():
                raise ValueError(f"{files[aoa].name} contains invalid field values.")
            values[:, 0] -= PRESSURE_REFERENCE_PA
            cases.append((aoa, dict(CL=float(cl), CD=float(cd), CMy=float(cm)), values / q))
        if missing:
            print(f"Wing {ID}: skipping XML AoAs with missing field CSVs: {missing}")
        if not cases:
            print(f"Wing {ID}: no XML AoAs with matching field CSVs.")
            continue
        
        save_folder_path = Path(f"graphs/custom_graphs_and_mapping/grid_study/wing_{ID}/cfd_patches")
        save_folder_path.mkdir(parents=True, exist_ok=True)
        results_list = []
        print(f"Wing {ID}: {len(coords):,} CFD nodes, {len(fine_edges):,} edges, {len(cases)} AoAs.")

        for count in PATCH_COUNTS:

            # Create the coarse graph for this patch count.
            if not component_count <= count <= len(coords):
                print(f"Wing {ID}: skipping {count:,} patches. Valid range is "
                      f"{component_count:,}–{len(coords):,}.")
                continue

            partition = partition_surface(coords, normals, area, growth, component_count,
                                          components, leading_edge_weights, count, MAX_SEED_ANGLE_DEG)
            if partition is None:
                print(f"Wing {ID}: skipping {count:,} patches. Could not cover the surface "
                      f"with the {MAX_SEED_ANGLE_DEG:g}° seed-normal cap.")
                continue
            fine_to_patch, seeds = partition
            area_normal, moment_weight, area_position, patch_area = (
                patch_sum(weight, fine_to_patch, count) for weight in geometry
            )
            patch_coords = area_position / patch_area[:, None]
            patch_normals = area_normal / np.linalg.norm(area_normal, axis=1)[:, None]
            edge_index, edge_lengths, edge_stats = build_coarse_edges(
                fine_edges, fine_to_patch, patch_coords, MAX_COARSE_EDGE_LENGTH_M
            )
            print(f"  {count:,} patches: {edge_stats['num_edges']:,} edges, "
                  f"{edge_stats['num_edges_removed']:,} removed, "
                  f"{edge_stats['graph_components']} components, "
                  f"{edge_stats['isolated_nodes']} isolated nodes.")
            if edge_stats["num_edges_removed"] and edge_stats["graph_components"] > 1:
                print("    Check graph connectivity before using this edge limit for message passing.")
            if SAVE_PATCH_MAP:
                plot_patch_map(
                    save_folder_path / f"patches_{count}_map.png", ID, coords, plot_triangles,
                    fine_edges, fine_to_patch, patch_coords, edge_index, SHOW_COARSE_EDGES_ON_PATCH_MAP,
                )
                

            seed_cosine = np.sum(normals * normals[seeds[fine_to_patch]], axis=1)
            max_seed_angle = np.rad2deg(np.arccos(np.clip(seed_cosine.min(), -1, 1)))
            if max_seed_angle > MAX_SEED_ANGLE_DEG + 1e-8:
                raise RuntimeError("A fine node exceeded the seed-normal angle limit.")
            geometry_stats = {
                "centroid_distance_p95_m": np.percentile(np.linalg.norm(coords - patch_coords[fine_to_patch], axis=1), 95),
                "normal_change_p95_deg": np.percentile(np.rad2deg(np.arccos(np.clip(
                    np.sum(normals * patch_normals[fine_to_patch], axis=1), -1, 1,
                ))), 95),
                "seed_angle_max_deg": max_seed_angle,
            }
            targets = []
            for aoa, reference, fields in cases:

                # Map pressure and shear using area-weighted patch averages.
                coarse = patch_sum(fields * area[:, None], fine_to_patch, count) / patch_area[:, None]
                targets.append(coarse)
                # Integrate the mapped fields and compare them with the XML values.
                graph_coeffs = coefficients(
                    coarse, (area_normal, moment_weight, area_position, patch_area), aoa, Sref, mac,
                )
                CL_graph = graph_coeffs["CL"]
                CD_graph = graph_coeffs["CD"]
                CMy_graph = graph_coeffs["Cm_0"]
                CL_CFD, CD_CFD, CMy_CFD = reference["CL"], reference["CD"], reference["CMy"]
                reconstructed = coarse[fine_to_patch]
                error = reconstructed - fields
                new_row = {
                    "Wing_ID": ID,
                    "patch_count": count,
                    "num_nodes": len(patch_coords),
                    "num_edges": edge_stats["num_edges"],
                    "aoa": aoa,
                    "CL_graph": CL_graph,
                    "CD_graph": CD_graph,
                    "CMy_graph": CMy_graph,
                    "CFD_mesh_num_nodes": len(coords),
                    "CFD_mesh_num_edges": len(fine_edges),
                    "CL_CFD": CL_CFD,
                    "CD_CFD": CD_CFD,
                    "CMy_CFD": CMy_CFD,
                    **{key: value for key, value in edge_stats.items() if key != "num_edges"},
                    **geometry_stats,
                    "CD_pressure_graph": graph_coeffs["CD_pressure"],
                    "CD_friction_graph": graph_coeffs["CD_friction"],
                }
                for label, value, cfd in (
                    ("CL", CL_graph, CL_CFD),
                    ("CD", CD_graph, CD_CFD),
                    ("CMy", CMy_graph, CMy_CFD),
                ):
                    delta = value - cfd
                    new_row[f"{label}_coarse_minus_xml"] = delta
                    new_row[f"{label}_abs_error"] = abs(delta)
                    new_row[f"{label}_error"] = abs(delta) / abs(cfd) if cfd != 0 else np.nan
                for name, column_error in zip(TARGET_NAMES, error.T):
                    new_row[f"{name}_area_rmse"] = np.sqrt(np.average(column_error**2, weights=area))
                new_row["Cp_le_area_rmse"] = np.sqrt(np.average(error[leading_edge, 0]**2, weights=area[leading_edge]))
                new_row["Cp_le_min_dense_csv"] = fields[leading_edge, 0].min()
                new_row["Cp_le_min_reconstructed"] = reconstructed[leading_edge, 0].min()
                results_list.append(new_row)
                
                if SAVE_PLOTS and (PLOT_AOAS is None or aoa in PLOT_AOAS):
                    contour_output = save_folder_path / f"patches_{count}_contours"
                    contour_output.mkdir(exist_ok=True)
                    plot_contours(contour_output, ID, coords, plot_triangles,
                                  fields, reconstructed, aoa, TARGET_NAMES)

            np.savez_compressed(
                save_folder_path / f"wing_{ID}_patches_{count}.npz",
                coords=patch_coords, normals=patch_normals, area=patch_area,
                edge_index=edge_index, edge_lengths_m=edge_lengths,
                targets=np.stack(targets), field_names=np.array(TARGET_NAMES),
                aoa_deg=np.array([aoa for aoa, _, _ in cases]), fine_node_ids=node_ids,
                fine_to_patch=fine_to_patch, seed_node_ids=node_ids[seeds], area_normal=area_normal,
                pressure_moment_weight=moment_weight, area_position=area_position,
                q_pa=q, mac_m=mac, sref_m2=Sref, pressure_reference_pa=PRESSURE_REFERENCE_PA,
            )

        if not results_list:
            print(f"Wing {ID}: no requested patch count could be tested.")
            continue

        results_df = pd.DataFrame(results_list)
        print("Results DataFrame:")
        print(results_df)
        results_df.to_csv(save_folder_path / "graph_resolution_study_results.csv", index=False)
