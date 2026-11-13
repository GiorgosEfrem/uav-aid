"""Plot coarse patch connectivity and compare mapped fields with dense CFD."""

import numpy as np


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