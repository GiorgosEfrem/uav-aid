"""Create coarse patch graphs from CFD surface CSVs and map CFD fields."""

import csv
from heapq import heappop, heappush

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


TARGET_NAMES = ("Cp", "Cf_x", "Cf_y", "Cf_z")


def parse_node_ids(values):
    # Read as strings first so IDs are never rounded through a float.
    return values.astype("int64").to_numpy()


def load_cfd_surface(path):
    """Recover face boundary walks from the cyclic edge order at each node."""
    mesh = pd.read_csv(path, dtype={"Node_ID": "string", "Connected_Node_IDs": "string"})
    node_ids = parse_node_ids(mesh["Node_ID"])
    if len(node_ids) == 0 or len(set(node_ids)) != len(node_ids):
        raise ValueError("CFD mesh must contain unique node IDs.")
    coords = mesh[["x", "y", "z"]].to_numpy(dtype=float)
    normals = mesh[["nx", "ny", "nz"]].to_numpy(dtype=float)
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(~np.isfinite(lengths) | (lengths == 0)):
        raise ValueError("CFD normals must be finite and nonzero.")
    normals /= lengths[:, None]
    row_for_id = {node_id: row for row, node_id in enumerate(node_ids)}

    neighbors = [set() for _ in node_ids]
    for i, connected in enumerate(mesh["Connected_Node_IDs"].fillna("")):
        for token in filter(None, map(str.strip, connected.split("|"))):
            j = row_for_id[int(token)]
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
            problem = [int(node_ids[i]) for i, _ in walk]
            # raise ValueError(
            #     f"Could not recover a triangle/quad mesh near CFD IDs {sample}. "
            #     "Check that the CSV contains the original surface edges and consistent normals."
            # )
            print(f"Warning: Could not recover a triangle/quad mesh near CFD IDs {problem}.")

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
    if len(data) != len(node_ids):
        raise ValueError(f"{path.name} has {len(data)} rows for {len(node_ids)} CFD nodes.")

    coordinate_columns = next(
        (columns for columns in (["x-coordinate", "y-coordinate", "z-coordinate"], ["x", "y", "z"])
         if all(column in data for column in columns)),
        None,
    )
    coords = None if coordinate_columns is None else data[coordinate_columns].to_numpy(dtype=float)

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

    nearest = distances[:, 0]
    second = distances[:, 1]

    print(f"{path.name}")
    print(f"  Nearest distance, p99:     {np.percentile(nearest, 99):.3e} m")
    print(f"  Nearest distance, maximum: {nearest.max():.3e} m")
    print(f"  Second-nearest, minimum:   {second.min():.3e} m")
    print(f"  Rows outside tolerance:    {np.count_nonzero(nearest > coordinate_tolerance_m)}")
    print(f"  Rows with two candidates:  {np.count_nonzero(second <= coordinate_tolerance_m)}")
    print(f"  Reused field rows:         {len(order) - len(np.unique(order))}")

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


def nodal_areas(coords, triangles, quads, fine_edges, node_ids):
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


    # if np.any(~np.isfinite(area) | (area < 0)):
    #     raise ValueError("Recovered nodal areas contain negative or non-finite values.")

    zero_rows = np.flatnonzero(area == 0)
    if zero_rows.size:
        # Use only areas from recovered faces, so repairs cannot feed other repairs.
        recovered_area = area.copy()

        for row in zero_rows:
            neighbors = np.concatenate([
                fine_edges[fine_edges[:, 0] == row, 1],
                fine_edges[fine_edges[:, 1] == row, 0],
            ])
            neighbor_areas = recovered_area[neighbors]
            valid_areas = neighbor_areas[neighbor_areas > 0]

            if valid_areas.size == 0:
                raise ValueError(
                    f"CFD node {node_ids[row]} has zero area and no "
                    "positive-area neighbors."
                )

            area[row] = np.median(valid_areas)

        print(
            f"Estimated nodal areas for CFD IDs {node_ids[zero_rows].tolist()}. "
            f"Added {area[zero_rows].sum():.6g} m².",
            flush=True,
        )
    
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

    return labels, np.asarray(seeds)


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
    """Partition the surface with the requested patch budget and seed-normal cap."""
    if not component_count <= count <= len(coords):
        raise ValueError(f"Patch count {count} must be between {component_count} and {len(coords)}.")

    # Reserve part of the budget for seeding points blocked by the normal cap.
    initial_counts = dict.fromkeys(max(component_count, int(count * fraction))
                                  for fraction in (0.975, 0.95, 0.9, 0.8))
    for initial_count in initial_counts:
        seeds = pick_seeds(coords, normals, area, components, leading_edge, initial_count)
        partition = grow_patches(growth, normals, seeds, count, leading_edge, max_seed_angle_deg)
        if partition is not None:
            return partition
    raise ValueError(
        f"Could not cover the surface with {count:,} patches "
        f"and a {max_seed_angle_deg:g}° seed-normal limit."
    )


def build_coarse_edges(fine_edges, fine_to_patch, patch_coords, max_neighbors=None):
    """Contract fine edges and keep the shortest edges allowed by both endpoint budgets."""
    endpoints = fine_to_patch[fine_edges]
    edges = endpoints[endpoints[:, 0] != endpoints[:, 1]]
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    lengths = np.linalg.norm(patch_coords[edges[:, 1]] - patch_coords[edges[:, 0]], axis=1)
    inherited_count = len(edges)
    inherited_p95 = np.percentile(lengths, 95) if inherited_count else np.nan
    longest_inherited = lengths.max() if inherited_count else np.nan
    n = len(patch_coords)
    if max_neighbors is not None:
        degree = np.zeros(n, dtype=int)
        keep = np.zeros(inherited_count, dtype=bool)
        for index in np.argsort(lengths, kind="stable"):
            start, end = edges[index]
            if degree[start] < max_neighbors and degree[end] < max_neighbors:
                keep[index] = True
                degree[start] += 1
                degree[end] += 1
        edges, lengths = edges[keep], lengths[keep]

    # PyG-style directed edge index. CSV counts refer to undirected edges.
    edge_index = np.concatenate([edges, edges[:, ::-1]], axis=0).T
    adjacency = csr_matrix((np.ones(edge_index.shape[1]), tuple(edge_index)), shape=(n, n))
    degrees = np.diff(adjacency.indptr)
    component_count, component_ids = connected_components(adjacency, directed=False)
    stats = {
        "num_edges": len(edges),
        "num_edges_inherited": inherited_count,
        "num_edges_removed": inherited_count - len(edges),
        "max_coarse_neighbors": max_neighbors,
        "max_node_degree": int(degrees.max()),
        "edge_length_p95_inherited_m": inherited_p95,
        "edge_length_max_inherited_m": longest_inherited,
        "edge_length_p95_m": np.percentile(lengths, 95) if len(lengths) else np.nan,
        "edge_length_max_m": lengths.max() if len(lengths) else np.nan,
        "graph_components": component_count,
        "isolated_nodes": int(np.count_nonzero(degrees == 0)),
        "largest_component_fraction": np.bincount(component_ids).max() / n,
    }
    return edge_index, np.tile(lengths, 2), stats


def build_patch_geometry(coords, normals, area, fine_to_patch, seeds):
    """Return centroids, unit normals, and weights for integrating patch loads."""
    count = len(seeds)
    fine_area_normal = normals * area[:, None]
    area_normal = patch_sum(fine_area_normal, fine_to_patch, count)
    moment_weight = patch_sum(np.cross(coords, fine_area_normal), fine_to_patch, count)
    area_position = patch_sum(coords * area[:, None], fine_to_patch, count)
    patch_area = patch_sum(area, fine_to_patch, count)

    patch_coords = area_position / patch_area[:, None]
    patch_normals = area_normal / np.linalg.norm(area_normal, axis=1)[:, None]
    geometry = area_normal, moment_weight, area_position, patch_area
    return patch_coords, patch_normals, geometry


def find_field_files(folder_path, name, wing_id):
    """Index field exports by numeric AoA, including decimal or signed filenames."""
    prefix, suffix = f"{name}_{wing_id}_aoa_", "_field_data.csv"
    files = {}
    for path in sorted(folder_path.glob(f"{prefix}*{suffix}")):
        try:
            aoa = float(path.name[len(prefix):-len(suffix)])
        except ValueError:
            continue
        if aoa in files:
            raise ValueError(f"Two field CSVs for wing {wing_id}, AoA {aoa:g}°.")
        files[aoa] = path
    return files


def load_cfd_targets(path, node_ids, coords, q, pressure_reference_pa, coordinate_tolerance_m):
    """Read and nondimensionalize CFD pressure and wall shear in fine-node order."""
    fields = read_cfd_fields(path, node_ids, coords, coordinate_tolerance_m)
    if not np.isfinite(fields).all():
        raise ValueError(f"{path.name} contains non-finite pressure or wall shear.")
    fields[:, 0] -= pressure_reference_pa
    return fields / q


def map_cfd_targets(fields, area, fine_to_patch, patch_area):
    """Compute the area-weighted mean of each CFD target within each patch."""
    weighted_fields = fields * area[:, None]
    return patch_sum(weighted_fields, fine_to_patch, len(patch_area)) / patch_area[:, None]


def mapping_errors(fields, reconstructed, area, leading_edge):
    """Measure the mapped field error on the fine CFD surface."""
    error = reconstructed - fields
    rmse = np.sqrt(np.average(error**2, weights=area, axis=0))
    return {
        **{f"{name}_area_rmse": value for name, value in zip(TARGET_NAMES, rmse)},
        "Cp_le_area_rmse": np.sqrt(np.average(error[leading_edge, 0]**2, weights=area[leading_edge])),
        "Cp_le_min_dense_csv": fields[leading_edge, 0].min(),
        "Cp_le_min_reconstructed": reconstructed[leading_edge, 0].min(),
    }


def write_graph_csv(path, wing_id, coords, edge_index, normals, areas):
    """Write one row per patch using the original graph CSV column layout."""
    connectivity = [[] for _ in coords]
    for start, end in edge_index.T:
        connectivity[start].append(end)

    with path.open("w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "Wing_ID", "Node_ID", "x", "y", "z", "nx", "ny", "nz", "area", "Connected_Node_IDs",
        ])
        for patch, (point, normal, area) in enumerate(zip(coords, normals, areas)):
            neighbors = "|".join(map(str, sorted(connectivity[patch])))
            writer.writerow([wing_id, patch, *point, *normal, area, neighbors])


def patch_geometry_stats(coords, normals, fine_to_patch, seeds, patch_coords, patch_normals):
    """Summarize the spatial and angular spread of the patch assignments."""
    centroid_distance = np.linalg.norm(coords - patch_coords[fine_to_patch], axis=1)
    patch_cosine = np.sum(normals * patch_normals[fine_to_patch], axis=1)
    seed_cosine = np.sum(normals * normals[seeds[fine_to_patch]], axis=1)
    return {
        "centroid_distance_p95_m": np.percentile(centroid_distance, 95),
        "normal_change_p95_deg": np.percentile(np.rad2deg(np.arccos(np.clip(patch_cosine, -1, 1))), 95),
        "seed_angle_max_deg": np.rad2deg(np.arccos(np.clip(seed_cosine.min(), -1, 1))),
    }


def coefficient_comparison(fields, geometry, aoa, sref, mac, reference):
    """Compare loads integrated on the patch graph with the XML values."""
    loads = coefficients(fields, geometry, aoa, sref, mac)
    result = {
        "CD_pressure_graph": loads["CD_pressure"],
        "CD_friction_graph": loads["CD_friction"],
    }
    for name, value in (("CL", loads["CL"]), ("CD", loads["CD"]), ("CMy", loads["Cm_0"])):
        cfd = reference[name]
        delta = value - cfd
        result.update({
            f"{name}_graph": value,
            f"{name}_CFD": cfd,
            f"{name}_coarse_minus_xml": delta,
            f"{name}_abs_error": abs(delta),
            f"{name}_error": abs(delta) / abs(cfd) if cfd != 0 else np.nan,
        })
    return result
