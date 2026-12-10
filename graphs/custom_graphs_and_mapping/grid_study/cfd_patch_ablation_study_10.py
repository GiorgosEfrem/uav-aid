"""Run geometry-aware CFD patch ablations for selected wings.

Set DATASET_PATH, SAMPLE_SIZE and RANDOM_SEED below. Run from the uav-aid repository or
place this script inside it so the existing XML reader can be found.
"""
from heapq import heappop, heappush
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


# Add repository root to Python path.
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from scripts.plot_config import configure_matplotlib

configure_matplotlib()



def manuscript_plot_labels():
    """MathText labels keyed by existing column and parameter names."""
    return {
        "patch_count": "Patch count",
        "leading_edge_fraction": r"$f_{\mathrm{LE}}$",
        "max_seed_angle_deg": r"$\theta_{\mathrm{seed,max}}$ (deg)",
        "max_edge_angle_deg": r"$\theta_{\mathrm{edge,max}}$ (deg)",
        "CL_coarse_minus_xml": r"$\Delta C_L$",
        "CD_coarse_minus_xml": r"$\Delta C_D$",
        "CMy_coarse_minus_xml": r"$\Delta C_{m,0}$",
        "Cp_area_rmse": r"$C_p$",
        "Cf_x_area_rmse": r"$C_{f,x}$",
        "Cf_y_area_rmse": r"$C_{f,y}$",
        "Cf_z_area_rmse": r"$C_{f,z}$",
        "Cp": r"$C_p$",
        "Cf_x": r"$C_{f,x}$",
        "Cf_y": r"$C_{f,y}$",
        "Cf_z": r"$C_{f,z}$",
    }



def parse_node_ids(values):
    # Read as strings first so IDs are never rounded through a float.
    ids = values.astype("string").str.strip()
    if not ids.str.fullmatch(r"[+-]?[0-9]+").fillna(False).all():
        raise ValueError("Expected integer node IDs.")
    return ids.astype("int64").to_numpy()


def load_cfd_surface(path):
    """Read the original graph and get nodal areas, with a fallback for invalid faces."""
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

    fine_edges = np.asarray(
        [(i, j) for i, adjacent in enumerate(neighbors) for j in sorted(adjacent) if i < j],
        dtype=np.int64,
    ).reshape(-1, 2)
    area_source = "recovered_faces"
    try:
        triangles, quads = recover_faces(node_ids, coords, normals, neighbors)
        area, plot_triangles = nodal_areas(coords, triangles, quads)
    except FaceRecoveryError:
        plot_triangles = np.empty((0, 3), dtype=np.int64)
        area = None
        for area_column in ("nodal_area", "area"):
            if area_column not in mesh:
                continue
            supplied = pd.to_numeric(mesh[area_column], errors="coerce").to_numpy(dtype=float)
            if np.all(np.isfinite(supplied) & (supplied > 0)):
                area = supplied
                area_source = f"csv_{area_column}"
                break
        if area is None:
            area = estimate_nodal_areas(coords, normals, neighbors)
            area_source = "estimated_edge_fan"
    return node_ids, coords, normals, fine_edges, area, plot_triangles, area_source


class FaceRecoveryError(ValueError):
    """The edge graph is readable, but ordered triangle/quad faces are unavailable."""


def recover_faces(node_ids, coords, normals, neighbors):
    """Recover oriented face cycles from the fine graph and surface normals."""
    # Viewed from the CSV normal, the predecessor of the incoming edge
    # keeps the face on the left as the boundary is traversed.
    axes = np.eye(3)[np.argmin(np.abs(normals), axis=1)]
    tangent_x = np.cross(axes, normals)
    tangent_x /= np.linalg.norm(tangent_x, axis=1)[:, None]
    tangent_y = np.cross(normals, tangent_x)
    successor = {}
    for i, adjacent in enumerate(neighbors):
        if len(adjacent) < 2:
            raise FaceRecoveryError(f"CFD node {node_ids[i]} has fewer than two neighbors.")
        adjacent = np.asarray(sorted(adjacent), dtype=np.int64)
        offsets = coords[adjacent] - coords[i]
        x = offsets @ tangent_x[i]
        y = offsets @ tangent_y[i]
        if np.any(np.hypot(x, y) <= 1e-10 * np.linalg.norm(offsets, axis=1)):
            raise FaceRecoveryError(f"Undefined tangent direction at CFD node {node_ids[i]}.")
        angles = np.arctan2(y, x)
        order = np.argsort(angles)
        sorted_angles = angles[order]
        angle_steps = np.diff(np.r_[sorted_angles, sorted_angles[0] + 2 * np.pi])
        if np.any(angle_steps <= 1e-10):
            raise FaceRecoveryError(f"Ambiguous edge order at CFD node {node_ids[i]}.")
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
            raise FaceRecoveryError(
                f"Could not recover a triangle/quad mesh near CFD IDs {sample}. "
                "Check that the CSV contains the original surface edges and consistent normals."
            )
    if not triangles and not quads:
        raise FaceRecoveryError("No CFD faces were recovered.")
    return (np.asarray(triangles, dtype=np.int64).reshape(-1, 3),
            np.asarray(quads, dtype=np.int64).reshape(-1, 4))


def estimate_nodal_areas(coords, normals, neighbors):
    """Estimate areas from the original one-ring edges in each node's tangent plane."""
    area = np.zeros(len(coords))
    axes = np.eye(3)[np.argmin(np.abs(normals), axis=1)]
    tangent_x = np.cross(axes, normals)
    tangent_x /= np.linalg.norm(tangent_x, axis=1)[:, None]
    tangent_y = np.cross(normals, tangent_x)
    for i, adjacent in enumerate(neighbors):
        adjacent = np.asarray(sorted(adjacent), dtype=np.int64)
        offsets = coords[adjacent] - coords[i]
        x, y = offsets @ tangent_x[i], offsets @ tangent_y[i]
        valid = np.hypot(x, y) > 1e-10 * np.linalg.norm(offsets, axis=1)
        adjacent, x, y = adjacent[valid], x[valid], y[valid]
        if len(adjacent) < 2:
            continue
        angles = np.arctan2(y, x)
        order = np.argsort(angles)
        adjacent, x, y, angles = adjacent[order], x[order], y[order], angles[order]
        gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
        cross = x * np.roll(y, -1) - y * np.roll(x, -1)
        for k in np.flatnonzero((gaps > 1e-10) & (gaps < np.pi - 1e-10)):
            left, right = adjacent[k], adjacent[(k + 1) % len(adjacent)]
            # A closed triangle contributes one-third of its area. For an
            # open wedge use the local parallelogram estimate shared by four nodes.
            area[i] += cross[k] / (6 if right in neighbors[left] else 4)

    # Near singular one-rings may have no usable projected wedge. Borrow a
    # local scale only from immediate neighbors with valid area estimates.
    good = np.isfinite(area) & (area > 0)
    for i in np.flatnonzero(~good):
        donors = [j for j in neighbors[i] if good[j]]
        if not donors:
            raise FaceRecoveryError(f"Cannot estimate a positive nodal area at mesh row {i}.")
        area[i] = np.median(area[donors])
    return area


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
        raise FaceRecoveryError("Recovered surface has a degenerate triangle or an invalid quad.")
    diag_lengths = np.stack([
        np.linalg.norm(pts[:, 2] - pts[:, 0], axis=1),
        np.linalg.norm(pts[:, 3] - pts[:, 1], axis=1),
    ], axis=1)
    diag = np.argmin(np.where(valid, diag_lengths, np.inf), axis=1)
    quad_area = 0.5 * np.linalg.norm(vectors[np.arange(len(pts)), diag], axis=2).sum(axis=1)
    for faces, face_area in ((triangles, tri_area), (quads, quad_area)):
        np.add.at(area, faces.ravel(), np.repeat(face_area / faces.shape[1], faces.shape[1]))
    if np.any(~np.isfinite(area) | (area <= 0)):
        raise FaceRecoveryError("Every fine node must have positive finite nodal area.")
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
    """Plot dense, coarse, and signed coarse-minus-dense fields."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import Normalize, TwoSlopeNorm

    labels = manuscript_plot_labels()
    xyz = coords[triangles]
    normal_z = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])[:, 2]
    xy = xyz[:, :, [1, 0]]
    sides = (normal_z > 0, normal_z < 0)

    for column, name in enumerate(target_names):
        values = (
            dense[triangles, column].mean(axis=1),
            coarse[triangles, column].mean(axis=1),
        )
        residual = values[1] - values[0]
        lo = min(v.min() for v in values)
        hi = max(v.max() for v in values)

        if lo == hi:
            margin = max(abs(lo) * 1e-6, 1e-12)
            lo, hi = lo - margin, hi + margin

        norm = Normalize(lo, hi)
        limit = max(float(np.abs(residual).max()), 1e-12)
        error_norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)

        fig, axes = plt.subplots(
            2, 3, figsize=(14, 7), sharex=True,
            sharey=True, layout="constrained"
        )

        for row, (mask, side) in enumerate(zip(sides, ("Upper", "Lower"))):
            for col, (field, title) in enumerate(zip(
                (*values, residual),
                ("Dense CFD", "Coarse patch values", "Coarse − dense")
            )):
                ax = axes[row, col]
                collection = PolyCollection(
                    xy[mask],
                    array=field[mask],
                    edgecolors="none",
                    cmap="RdBu_r" if col == 2 else "viridis",
                    norm=error_norm if col == 2 else norm,
                )
                ax.add_collection(collection)
                ax.set_xlim(coords[:, 1].min(), coords[:, 1].max())
                ax.set_ylim(coords[:, 0].max(), coords[:, 0].min())
                ax.set_aspect("equal")
                ax.set_title(f"{side} | {title}")

                if row == 1:
                    ax.set_xlabel(r"Spanwise $y$ (m)")
                if col == 0:
                    ax.set_ylabel(r"Streamwise $x$ (m)")
                if col == 1:
                    shared_color = collection
                if col == 2:
                    error_color = collection

                ax.grid(False, which="both")

        symbol = labels[name]
        fig.colorbar(
            shared_color, ax=axes[:, :2],
            orientation="horizontal", shrink=0.65, label=symbol
        )
        fig.colorbar(
            error_color, ax=axes[:, 2],
            orientation="horizontal", shrink=0.8,
            label=f"{symbol} (coarse − dense)"
        )
        fig.suptitle(
            f"Wing {wing_id} | {symbol} | " + rf"$\alpha={aoa:+g}^\circ$"
        )
        fig.savefig(output / f"{name}_aoa_{aoa:+g}.png", dpi=150)
        plt.close(fig)



def plot_graph(path, wing_id, coords, edge_index):
    """Draw coarse patch centroids and inherited edges in 3D."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    undirected = edge_index[:, edge_index[0] < edge_index[1]].T
    segments = coords[undirected]

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 7),
        subplot_kw={"projection": "3d"}, layout="constrained"
    )

    for ax, elev, azim in zip(axes, (65, 20), (-80, -55)):
        ax.add_collection3d(Line3DCollection(
            segments, colors="#526679", linewidths=0.25, alpha=0.45
        ))
        ax.scatter(*coords.T, s=2, color="#137e8e", depthshade=False)
        ax.set_box_aspect(np.maximum(np.ptp(coords, axis=0), 1e-6))
        ax.set(xlabel=r"$x$ (m)", ylabel=r"$y$ (m)", zlabel=r"$z$ (m)")
        ax.view_init(elev=elev, azim=azim)

    fig.suptitle(
        f"Wing {wing_id} coarse graph | "
        f"{len(coords):,} nodes · {len(undirected):,} edges"
    )
    fig.savefig(path, dpi=180)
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


def plot_ablation_lines(results, output, parameter, levels, metrics, sample_label):
    """Plot mean signed coefficient differences or mean field RMSE at each AoA."""
    import matplotlib.pyplot as plt

    labels = manuscript_plot_labels()
    parameter_label = labels[parameter]
    aoas = np.sort(results["aoa"].unique())
    positions = np.full(len(aoas), 0.5)

    if len(aoas) > 1:
        positions = (aoas - aoas[0]) / (aoas[-1] - aoas[0])

    colors = plt.get_cmap("viridis")(0.12 + 0.76 * positions)
    legend_columns = min(len(aoas), 8)
    legend_rows = (len(aoas) + legend_columns - 1) // legend_columns
    header_height = 0.65 + 0.20 * legend_rows
    figure_height = 3.55 + header_height

    for kind, items in metrics.items():
        fig, axes = plt.subplots(
            1, len(items),
            figsize=(max(9, 4.5 * len(items)), figure_height),
            squeeze=False
        )

        for ax, (column, _, scale) in zip(axes[0], items):
            symbol = labels[column]
            unit = " (drag counts)" if column == "CD_coarse_minus_xml" else ""
            ylabel = (
                f"Mean signed {symbol}{unit}" if kind == "loads"
                else f"Mean area-weighted RMSE of {symbol}"
            )

            table = results.pivot(
                index="aoa", columns=parameter, values=column
            )
            data = table.reindex(
                index=aoas, columns=levels
            ).to_numpy() * scale

            for angle, values, color in zip(aoas, data, colors):
                ax.plot(
                    levels, values, "o-", color=color,
                    markersize=4, label=f"{angle:+g}°"
                )

            if kind == "loads":
                ax.axhline(0, color="0.55", lw=0.8)

            ax.grid(alpha=0.25)
            ax.set(
                xlabel=parameter_label,
                ylabel=ylabel,
                xticks=levels,
                xticklabels=[f"{v:g}" for v in levels]
            )

        handles, legend_labels = axes[0, 0].get_legend_handles_labels()
        order = [
            i for column in range(legend_columns)
            for i in range(column, len(aoas), legend_columns)
        ]

        title = fig.suptitle(
            f"{sample_label} | Mean across wings at each "
            + r"$\alpha$" + f" | {parameter_label}",
            y=1 - 0.10 / figure_height
        )
        title.set_in_layout(False)

        fig.legend(
            [handles[i] for i in order],
            [legend_labels[i] for i in order],
            title=r"$\alpha$",
            loc="upper center",
            bbox_to_anchor=(0.5, 1 - 0.37 / figure_height),
            ncol=legend_columns, fontsize=8, frameon=False
        )
        fig.tight_layout(
            rect=(0, 0, 1, 1 - header_height / figure_height)
        )
        fig.savefig(output / f"{parameter}_{kind}_lines.png", dpi=170)
        plt.close(fig)
    


def summarize_wings(results, configuration_columns, metric_columns):
    """Compute each wing's RMS across its matched AoAs, then average wings equally."""
    values = results[metric_columns].where(results["status"].eq("ok"), np.nan)
    values = values.where(np.isfinite(values))
    keys = [results[column] for column in configuration_columns]
    per_wing = np.sqrt(values.pow(2).groupby([*keys, results["Wing_ID"]]).mean())
    valid_aoas = values.groupby([*keys, results["Wing_ID"]]).count()
    expected_aoas = results.groupby("Wing_ID")["aoa"].nunique()
    complete = valid_aoas.eq(expected_aoas.reindex(per_wing.index.get_level_values("Wing_ID")).to_numpy(),
                            axis=0)
    per_wing = per_wing.where(complete)
    grouped = per_wing.groupby(level=configuration_columns)
    means = grouped.mean()
    coverage = grouped.count().add_suffix("_n_wings")
    return per_wing.reset_index(), means.join(coverage).reset_index()


def plot_interaction_heatmaps(
    summary, output, parameter, levels, patch_counts,
    metrics, sample_size, fixed_settings, candidate
):
    """Show mean wing-wise AoA RMS and valid-wing counts in each cell."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    labels = manuscript_plot_labels()
    parameter_label = labels[parameter]

    fixed_settings = (
        fixed_settings
        .replace("Leading-edge fraction", labels["leading_edge_fraction"])
        .replace(
            "Seed-normal cap",
            labels["max_seed_angle_deg"].replace(" (°)", "")
        )
        .replace(
            "Fine-edge cap",
            labels["max_edge_angle_deg"].replace(" (°)", "")
        )
    )

    for kind, items in metrics.items():
        fig, axes = plt.subplots(
            1, len(items),
            figsize=(4.65 * len(items), 4.75),
            layout="constrained", squeeze=False
        )

        for ax, (column, _, scale) in zip(axes[0], items):
            symbol = labels[column]
            unit = " (drag counts)" if column == "CD_coarse_minus_xml" else ""

            panel_title = (
                f"Mean per-wing RMS of {symbol}{unit}"
                if kind == "loads"
                else f"Mean per-wing RMS of field RMSE ({symbol})"
            )

            grid = summary.pivot(
                index=parameter, columns="patch_count", values=column
            )
            grid = grid.reindex(
                index=levels, columns=patch_counts
            ).to_numpy() * scale

            counts = summary.pivot(
                index=parameter, columns="patch_count",
                values=f"{column}_n_wings"
            )
            counts = counts.reindex(
                index=levels, columns=patch_counts
            ).fillna(0).to_numpy(dtype=int)

            finite = grid[np.isfinite(grid)]
            vmax = max(finite.max(), 1e-12) if finite.size else 1.0
            cmap = plt.get_cmap("viridis").copy()
            cmap.set_bad("#e5e7eb")

            im = ax.imshow(
                np.ma.masked_invalid(grid),
                origin="lower", aspect="auto",
                cmap=cmap, vmin=0, vmax=vmax
            )

            for (row, col), value in np.ndenumerate(grid):
                label = f"{value:.3g}" if np.isfinite(value) else "—"
                label += f"\n{counts[row, col]}/{sample_size}"
                color = (
                    "white"
                    if np.isfinite(value) and value < 0.48 * vmax
                    else "#152234"
                )
                ax.text(
                    col, row, label,
                    ha="center", va="center",
                    fontsize=8, color=color
                )

                if (patch_counts[col], levels[row]) == candidate:
                    ax.add_patch(Rectangle(
                        (col - 0.5, row - 0.5), 1, 1,
                        fill=False, edgecolor="#f97316",
                        linewidth=2, clip_on=False
                    ))

            ax.set(
                xlabel="Patch count",
                ylabel=parameter_label,
                title=panel_title,
                xticks=np.arange(len(patch_counts)),
                xticklabels=[f"{v:,}" for v in patch_counts],
                yticks=np.arange(len(levels)),
                yticklabels=[f"{v:g}" for v in levels]
            )

            # Override the global axes.grid=True setting.
            ax.grid(False, which="both")
            fig.colorbar(im, ax=ax, shrink=0.82)

        aggregation = (
            "RMS over AoAs per wing, then mean across wings"
            if kind == "loads"
            else "Area-weighted field RMSE; RMS over AoAs per wing, "
                 "then mean across wings"
        )
        fig.suptitle(
            f"{sample_size} sampled wings | {aggregation}\n{fixed_settings}"
        )
        fig.savefig(
            output / f"patch_count_vs_{parameter}_{kind}_heatmaps.png",
            dpi=170
        )
        plt.close(fig)


def read_completed_wing(path, wing_id, configurations, aoas, metrics, references):
    """Reuse only a complete, unique configuration × AoA table for this wing."""
    try:
        saved = pd.read_csv(path, float_precision="round_trip")
        keys = ["patch_count", "leading_edge_fraction", "max_seed_angle_deg", "max_edge_angle_deg", "aoa"]
        expected = {(*config, aoa) for config in configurations for aoa in aoas}
        actual = set(saved[keys].itertuples(index=False, name=None))
        if len(saved) != len(expected) or actual != expected or not saved["Wing_ID"].eq(wing_id).all():
            return None
        valid_status = ("ok", "patch_count_outside_valid_range", "could_not_partition_within_budget")
        if not saved["status"].isin(valid_status).all():
            return None
        ok = saved.loc[saved["status"].eq("ok")]
        if not ok.empty:
            if not np.isfinite(ok[metrics].to_numpy(dtype=float)).all():
                return None
            for column in ("CL", "CD", "CMy"):
                if not np.allclose(ok[f"{column}_CFD"], ok["aoa"].map(references[column]),
                                   rtol=1e-12, atol=1e-14):
                    return None
        return saved
    except (ValueError, KeyError, OSError):
        return None






if __name__ == "__main__":
    PATCH_COUNTS = [4000, 6000, 8000, 10000, 12000]
    LEADING_EDGE_FRACTIONS = [0.04, 0.08, 0.12, 0.16]
    SEED_ANGLES_DEG = [5.0, 10.0, 15.0, 20.0]
    EDGE_ANGLES_DEG = [2.0, 3.0, 4.0, 5.0]
    BASE_PATCH_COUNT = 8000
    SAMPLE_SIZE = 10
    RESUME = True
    REUSE_LEGACY_CSVS = True  # Use only for an interrupted run with the same inputs and settings.
    RANDOM_SEED = 42

    DATASET_PATH = Path("C:/Users/User/Documents/SynologyDrive/INDIANA_data/public_100_wings")
    # DATASET_PATH = Path("Z:/public_100_wings")
    
    MAX_SEED_ANGLE_DEG = 5.0
    MAX_EDGE_ANGLE_DEG = 4.0
    LEADING_EDGE_CHORD_FRACTION = 0.16
    MAX_COARSE_EDGE_LENGTH_M = None  # Centroid-to-centroid distance in metres.
    PRESSURE_REFERENCE_PA = 0.0
    COORDINATE_TOLERANCE_M = 1e-6

    LE_EVALUATION_FRACTION = 0.16
    SAVE_PLOTS = False  # Optional graph and surface plots for every successful configuration.
    SAVE_GRAPH_FILES = False
    SAVE_ABLATION_PLOTS = True
    METRICS = {
        "loads": [
            ("CL_coarse_minus_xml", "ΔCL", 1),
            ("CD_coarse_minus_xml", "ΔCD [drag counts]", 10000),
            ("CMy_coarse_minus_xml", "ΔCm,0", 1),
        ],
        "local_rmse": [
            ("Cp_area_rmse", "Cp RMSE", 1),
            ("Cf_x_area_rmse", "Cf,x RMSE", 1),
            ("Cf_y_area_rmse", "Cf,y RMSE", 1),
        ],
    }
    PLOT_AOAS = (-4.0, 4.0)  # None plots every AoA.
    TARGET_NAMES = ("Cp", "Cf_x", "Cf_y", "Cf_z")

    if SAVE_PLOTS or SAVE_ABLATION_PLOTS:
        import matplotlib
        matplotlib.use("Agg")

    if MAX_COARSE_EDGE_LENGTH_M is not None and (
        not np.isfinite(MAX_COARSE_EDGE_LENGTH_M) or MAX_COARSE_EDGE_LENGTH_M <= 0
    ):
        raise ValueError("MAX_COARSE_EDGE_LENGTH_M must be None or a positive finite distance.")

    # Hold the other settings at baseline for each one-factor sweep.
    baseline = (BASE_PATCH_COUNT, LEADING_EDGE_CHORD_FRACTION, MAX_SEED_ANGLE_DEG, MAX_EDGE_ANGLE_DEG)
    sweeps = {
        "patch_count": PATCH_COUNTS,
        "leading_edge_fraction": LEADING_EDGE_FRACTIONS,
        "max_seed_angle_deg": SEED_ANGLES_DEG,
        "max_edge_angle_deg": EDGE_ANGLES_DEG,
    }
    configurations = dict.fromkeys([baseline])
    for position, levels in enumerate(sweeps.values()):
        for level in levels:
            config = list(baseline)
            config[position] = level
            configurations[tuple(config)] = None

    # Add the full crossed grids. Shared configurations are evaluated once.
    for count in PATCH_COUNTS:
        for seed_angle in SEED_ANGLES_DEG:
            configurations[(count, LEADING_EDGE_CHORD_FRACTION, seed_angle, MAX_EDGE_ANGLE_DEG)] = None
        for le_fraction in LEADING_EDGE_FRACTIONS:
            configurations[(count, le_fraction, MAX_SEED_ANGLE_DEG, MAX_EDGE_ANGLE_DEG)] = None

    here = Path(__file__).resolve().parent
    candidates = (here, *here.parents, Path.cwd())
    repo_root = next((p for p in candidates if (p / "scripts" / "xml_summary.py").is_file()), None)
    if repo_root is None:
        raise FileNotFoundError("Place the script in uav-aid or run it from the repository root.")
    sys.path.insert(0, str(repo_root))
    from scripts.xml_summary import read_xml_file

    study_path = (repo_root / "graphs/custom_graphs_and_mapping/grid_study"
                  / f"cfd_patch_sample_{SAMPLE_SIZE}_seed_{RANDOM_SEED}")
    study_path.mkdir(parents=True, exist_ok=True)
    sample_file = study_path / "sampled_wings.csv"
    if RESUME and sample_file.is_file():
        ids = pd.read_csv(sample_file, dtype={"Wing_ID": "string"})["Wing_ID"]
        sampled_ids = parse_node_ids(ids).tolist()
        if len(sampled_ids) != SAMPLE_SIZE or len(set(sampled_ids)) != SAMPLE_SIZE:
            raise ValueError(f"{sample_file} does not contain {SAMPLE_SIZE} distinct wing IDs.")
    else:
        eligible_ids = []
        for folder in DATASET_PATH.glob("wing_*"):
            suffix = folder.name[5:]
            if not folder.is_dir() or not suffix.isdecimal() or str(int(suffix)) != suffix:
                continue
            if ((folder / f"{folder.name}.xml").is_file()
                    and (folder / f"{folder.name}_cfd_mesh_surface_graph.csv").is_file()
                    and any(folder.glob(f"{folder.name}_aoa_*_field_data.csv"))):
                eligible_ids.append(int(suffix))
        if len(eligible_ids) < SAMPLE_SIZE:
            raise ValueError(f"Found {len(eligible_ids)} eligible wings in {DATASET_PATH}. "
                             f"The requested sample size is {SAMPLE_SIZE}.")
        rng = np.random.default_rng(RANDOM_SEED)
        sampled_ids = sorted(rng.choice(sorted(eligible_ids), size=SAMPLE_SIZE, replace=False).tolist())
        pd.DataFrame({"Wing_ID": sampled_ids}).to_csv(sample_file, index=False)
    metric_columns = [column for items in METRICS.values() for column, _, _ in items]
    print(f"Sampled {SAMPLE_SIZE} wings: {sampled_ids}", flush=True)
    all_results = []

    for ID in sampled_ids:
        folder_path = DATASET_PATH / f"wing_{ID}"
        XML_FILE = folder_path / f"wing_{ID}.xml"
        CFD_MESH_GRAPH_FILE = folder_path / f"wing_{ID}_cfd_mesh_surface_graph.csv"

        case_data = read_xml_file(XML_FILE, output_format="dataframe")
        mac = float(case_data["Geometry"]["MAC"])
        Sref = float(case_data["Geometry"]["Surface"])
        rho = float(case_data["FlightConditions"]["Density"])
        Vinf = float(case_data["FlightConditions"]["Speed"])
        q = 0.5 * rho * Vinf**2
        if not np.all(np.isfinite([mac, Sref, q])) or min(mac, Sref, q) <= 0:
            raise ValueError("MAC, reference area, and dynamic pressure must be positive and finite.")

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

        xml_results = case_data["Results"]
        aoas = xml_results["AoA"]
        cl_values = xml_results["CL"]
        cd_values = xml_results["CD"]
        cm_values = xml_results["Cm_0"]
        if not len(aoas) == len(cl_values) == len(cd_values) == len(cm_values):
            raise ValueError(f"Wing {ID}: XML AoA, CL, CD, and Cm_0 arrays have different lengths.")

        references = pd.DataFrame({"aoa": list(map(float, aoas)), "CL": list(map(float, cl_values)),
                                   "CD": list(map(float, cd_values)), "CMy": list(map(float, cm_values))})
        references = references.set_index("aoa", verify_integrity=True)
        matched_aoas = [aoa for aoa in references.index if aoa in files]
        missing = [aoa for aoa in references.index if aoa not in files]
        if missing:
            print(f"Wing {ID}: skipping XML AoAs with missing field CSVs: {missing}")
        if not matched_aoas:
            raise ValueError(f"Wing {ID}: no XML AoAs with matching field CSVs.")

        save_folder_path = study_path / f"wing_{ID}"
        save_folder_path.mkdir(parents=True, exist_ok=True)
        results_file = save_folder_path / "graph_resolution_study_results.csv"
        metadata_file = save_folder_path / "resume_inputs.json"
        input_paths = [XML_FILE, CFD_MESH_GRAPH_FILE, *(files[aoa] for aoa in matched_aoas)]
        signature = {
            "files": [[str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns]
                      for path in input_paths],
            "settings": [MAX_COARSE_EDGE_LENGTH_M, PRESSURE_REFERENCE_PA, COORDINATE_TOLERANCE_M,
                         LE_EVALUATION_FRACTION],
        }
        saved_signature = None
        if RESUME and metadata_file.is_file():
            try:
                metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
                csv_stat = results_file.stat()
                if metadata["result"] == [csv_stat.st_size, csv_stat.st_mtime_ns]:
                    saved_signature = metadata["inputs"]
            except (ValueError, KeyError, TypeError, OSError):
                pass
        use_legacy = REUSE_LEGACY_CSVS and not metadata_file.exists()
        # Regenerate wing-level artifacts if requested, even if metrics are cached.
        if RESUME and not (SAVE_GRAPH_FILES or SAVE_PLOTS) and results_file.is_file():
            if saved_signature == signature or use_legacy:
                cached = read_completed_wing(results_file, ID, configurations, matched_aoas,
                                             metric_columns, references)
                if cached is not None:
                    if "area_source" not in cached:
                        cached["area_source"] = "recovered_faces"
                    print(f"Wing {ID}: reusing {len(cached)} completed rows.", flush=True)
                    all_results.append(cached)
                    continue

        # Read the CFD surface and the XML reference values once per wing.
        try:
            node_ids, coords, normals, fine_edges, area, plot_triangles, area_source = load_cfd_surface(
                CFD_MESH_GRAPH_FILE,
            )
            growth_by_angle = {
                angle: prepare_patch_growth(coords, normals, fine_edges, angle)
                for angle in {config[3] for config in configurations}
            }
        except (ValueError, KeyError) as error:
            raise ValueError(f"Wing {ID}: {error}") from error
        fine_area_normal = normals * area[:, None]
        geometry = (fine_area_normal, np.cross(coords, fine_area_normal), coords * area[:, None], area)
        cases = []
        for aoa in matched_aoas:
            values = read_cfd_fields(files[aoa], node_ids, coords, COORDINATE_TOLERANCE_M)
            if not np.isfinite(values).all():
                raise ValueError(f"{files[aoa].name} contains invalid field values.")
            values[:, 0] -= PRESSURE_REFERENCE_PA
            cases.append((aoa, references.loc[aoa].to_dict(), values / q))

        results_list = []
        print(f"Wing {ID}: {len(coords):,} CFD nodes, {len(fine_edges):,} edges, {len(cases)} AoAs.")

        for count, le_fraction, seed_angle, edge_angle in configurations:
            growth, component_count, components, chord_fraction = growth_by_angle[edge_angle]
            leading_edge_weights = np.exp(-(chord_fraction / le_fraction)**2)
            leading_edge = chord_fraction <= LE_EVALUATION_FRACTION
            config_name = f"patches_{count}_le_{le_fraction:g}_seed_{seed_angle:g}_edge_{edge_angle:g}"
            print(f"  {config_name}: {component_count} growth components.")
            config_stats = dict(
                patch_count=count, leading_edge_fraction=le_fraction, area_source=area_source,
                max_seed_angle_deg=seed_angle, max_edge_angle_deg=edge_angle,
                growth_components=component_count, growth_edges_blocked=len(fine_edges) - growth.nnz // 2,
            )
            # Keep failed settings in the CSV so the heatmaps show gaps.
            failure = None

            if not component_count <= count <= len(coords):
                failure = "patch_count_outside_valid_range"
            else:
                partition = partition_surface(coords, normals, area, growth, component_count,
                                              components, leading_edge_weights, count, seed_angle)
                if partition is None:
                    failure = "could_not_partition_within_budget"
            if failure:
                print(f"    Skipping: {failure}")
                results_list.extend(dict(Wing_ID=ID, aoa=aoa, status=failure, **config_stats)
                                    for aoa, _, _ in cases)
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
            if SAVE_PLOTS:
                plot_graph(save_folder_path / f"{config_name}_graph.png", ID, patch_coords, edge_index)
                contour_output = save_folder_path / f"{config_name}_contours"
                contour_output.mkdir(exist_ok=True)

            seed_cosine = np.sum(normals * normals[seeds[fine_to_patch]], axis=1)
            max_seed_angle = np.rad2deg(np.arccos(np.clip(seed_cosine.min(), -1, 1)))
            if max_seed_angle > seed_angle + 1e-8:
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
                if SAVE_GRAPH_FILES:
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
                    **config_stats,
                    "status": "ok",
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
                new_row["LE_evaluation_fraction"] = LE_EVALUATION_FRACTION
                new_row["Cp_le_min_dense_csv"] = fields[leading_edge, 0].min()
                new_row["Cp_le_min_reconstructed"] = reconstructed[leading_edge, 0].min()
                results_list.append(new_row)

                if SAVE_PLOTS and len(plot_triangles) and (PLOT_AOAS is None or aoa in PLOT_AOAS):
                    plot_contours(contour_output, ID, coords, plot_triangles,
                                  fields, reconstructed, aoa, TARGET_NAMES)

            if SAVE_GRAPH_FILES:
                np.savez_compressed(
                    save_folder_path / f"wing_{ID}_{config_name}.npz",
                    coords=patch_coords, normals=patch_normals, area=patch_area,
                    edge_index=edge_index, edge_lengths_m=edge_lengths,
                    targets=np.stack(targets), field_names=np.array(TARGET_NAMES),
                    aoa_deg=np.array([aoa for aoa, _, _ in cases]), fine_node_ids=node_ids,
                    fine_to_patch=fine_to_patch, seed_node_ids=node_ids[seeds], area_normal=area_normal,
                    pressure_moment_weight=moment_weight, area_position=area_position,
                    area_source=area_source, q_pa=q, mac_m=mac, sref_m2=Sref, pressure_reference_pa=PRESSURE_REFERENCE_PA,
                )

        if not results_list:
            print(f"Wing {ID}: no requested patch count could be tested.")
            continue

        results_df = pd.DataFrame(results_list)
        temporary_csv = results_file.with_suffix(".csv.tmp")
        results_df.to_csv(temporary_csv, index=False)
        csv_stat = temporary_csv.stat()
        metadata = {"inputs": signature, "result": [csv_stat.st_size, csv_stat.st_mtime_ns]}
        temporary_metadata = metadata_file.with_suffix(".json.tmp")
        temporary_metadata.write_text(json.dumps(metadata), encoding="utf-8")
        temporary_metadata.replace(metadata_file)
        temporary_csv.replace(results_file)
        all_results.append(results_df)

    results_df = pd.concat(all_results, ignore_index=True)
    configuration_columns = list(sweeps)
    for column in metric_columns:
        if column not in results_df:
            results_df[column] = np.nan

    results_df.to_csv(study_path / "all_wing_aoa_results.csv", index=False)
    per_wing, summary = summarize_wings(results_df, configuration_columns, metric_columns)
    per_wing.to_csv(study_path / "per_wing_rms.csv", index=False)
    summary.to_csv(study_path / "mean_per_wing_rms.csv", index=False)
    candidate = summary.loc[
        summary[configuration_columns].eq(pd.Series(baseline, index=configuration_columns)).all(axis=1)
    ]
    candidate.to_csv(study_path / "candidate_summary.csv", index=False)

    # The AoA line plots use the mean signed load error and mean field RMSE at each AoA.
    keys = [*configuration_columns, "aoa"]
    by_aoa = results_df.groupby(keys)[metric_columns]
    mean_by_aoa = by_aoa.mean()
    mean_by_aoa.join(by_aoa.count().add_suffix("_n_wings")).reset_index().to_csv(
        study_path / "mean_by_aoa.csv", index=False,
    )
    mean_by_aoa = mean_by_aoa.reset_index()

    if SAVE_ABLATION_PLOTS:
        for position, (parameter, levels) in enumerate(sweeps.items()):
            selection = np.ones(len(mean_by_aoa), dtype=bool)
            for other_position, other_parameter in enumerate(sweeps):
                if other_position != position:
                    selection &= mean_by_aoa[other_parameter].eq(baseline[other_position])
            plot_ablation_lines(mean_by_aoa.loc[selection], study_path, parameter,
                                levels, METRICS, f"{len(sampled_ids)}/{SAMPLE_SIZE} wings")

        fixed_edge = summary["max_edge_angle_deg"].eq(MAX_EDGE_ANGLE_DEG)
        fixed_le = summary["leading_edge_fraction"].eq(LEADING_EDGE_CHORD_FRACTION)
        fixed_seed = summary["max_seed_angle_deg"].eq(MAX_SEED_ANGLE_DEG)
        plot_interaction_heatmaps(
            summary.loc[fixed_edge & fixed_le], study_path,
            "max_seed_angle_deg", SEED_ANGLES_DEG, PATCH_COUNTS, METRICS, SAMPLE_SIZE,
            f"Leading-edge fraction = {LEADING_EDGE_CHORD_FRACTION:g} | "
            f"Fine-edge cap = {MAX_EDGE_ANGLE_DEG:g}°",
            (BASE_PATCH_COUNT, MAX_SEED_ANGLE_DEG),
        )
        plot_interaction_heatmaps(
            summary.loc[fixed_edge & fixed_seed], study_path,
            "leading_edge_fraction", LEADING_EDGE_FRACTIONS, PATCH_COUNTS, METRICS, SAMPLE_SIZE,
            f"Seed-normal cap = {MAX_SEED_ANGLE_DEG:g}° | "
            f"Fine-edge cap = {MAX_EDGE_ANGLE_DEG:g}°",
            (BASE_PATCH_COUNT, LEADING_EDGE_CHORD_FRACTION),
        )
    print(f"Saved sampled-wing ablation results to {study_path}")
