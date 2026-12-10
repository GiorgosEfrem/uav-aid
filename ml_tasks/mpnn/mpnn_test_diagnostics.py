"""Evaluate integrated loads and plot selected UAV-AID patch-graph cases."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .mpnn_utils import infer_mpnn_model
from scripts.plot_config import configure_matplotlib


FIELD_LABELS = (r"$C_p$", r"$|\mathbf{C}_f|$")
LOAD_LABELS = {"CL": r"$C_L$", "CD": r"$C_D$", "Cm_0": r"$C_{M,0}$"}
SHEAR_COMPONENTS = ("cf_x", "cf_y", "cf_z")
AOA_TOL = 1e-4


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _columns(names, *required):
    names = list(names)
    return [names.index(name) for name in required]


def _unscale(values, scaler, columns):
    return values[:, columns] * scaler.scale_[columns] + scaler.mean_[columns]


def _fields(values, target_names):
    """Return Cp and the magnitude of the wall-shear coefficient vector."""
    cp_idx, *cf_idx = _columns(target_names, "cp", *SHEAR_COMPONENTS)
    return np.column_stack((values[:, cp_idx], np.linalg.norm(values[:, cf_idx], axis=1)))


def _mac_station(global_row, global_features):
    """Return the semi-span station of the projected planform area centroid.

    The two trapezoids have endpoints y = 0, b_1, b_2 and relative
    chords 1, tr_1, tr_1 * tr_2. The common root-chord factor cancels.
    """
    b1, b2, tr1, tr2 = global_row[_columns(global_features, "b_1", "b_2", "tr_1", "tr_2")]
    if not (0 < b1 < b2 and tr1 > 0 and tr2 > 0):
        raise ValueError(f"Invalid two-trapezoid planform: {(b1, b2, tr1, tr2)}")
    a, b = np.array([0.0, b1]), np.array([b1, b2])
    c0, c1 = np.array([1.0, tr1]), np.array([tr1, tr1 * tr2])
    width = b - a
    area = width * (c0 + c1) / 2
    first_moment = a * area + width**2 * (c0 + 2 * c1) / 6
    return first_moment.sum() / area.sum()


def _save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_aoa_summary(records, columns, labels, path, *, signed):
    aoa = np.array(sorted({row["aoa_deg"] for row in records}))
    groups = defaultdict(list)
    for row in records:
        groups[row["aoa_deg"]].append(row)
    n_wings = [len(groups[angle]) for angle in aoa]

    rmse_limits = {"cp_area_rmse": 0.5, "cf_magnitude_area_rmse": 2.5e-3}
    height = 1.8 * len(columns) + 1.8
    if any(column in rmse_limits for column in columns):
        height *= 0.8
    fig, axes = plt.subplots(
        len(columns) + 1, 1, sharex=True, figsize=(7, height),
        height_ratios=[2] * len(columns) + [1], layout="constrained",
    )
    for ax, column, label in zip(axes, columns, labels):
        samples = [np.array([r[column] for r in groups[angle]]) for angle in aoa]
        q25, median, q75 = np.array([np.percentile(s, [25, 50, 75]) for s in samples]).T
        ax.scatter(np.repeat(aoa, n_wings), np.concatenate(samples),
                   s=12, alpha=0.28, color="C0", label="Individual wings")
        ax.fill_between(aoa, q25, q75, color="C0", alpha=0.2, label="25th–75th percentile")
        ax.plot(aoa, median, "o-", color="C0", ms=3, label="Median")
        if signed:
            ax.axhline(0, color="0.25", linewidth=0.8)
        ax.set_ylabel(label)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
        if column in rmse_limits:
            ax.set_ylim(0, rmse_limits[column])

    axes[0].legend(loc="best", ncol=3)
    axes[-1].plot(aoa, n_wings, "o-", color="0.3", ms=3)
    axes[-1].set_ylabel("Wings")
    axes[-1].yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
    axes[-1].set_xlabel(r"Angle of attack [deg]")
    _save(fig, path)


def _patch_surfaces(coords, nz):
    """Triangulate upper and lower patch centres independently in plan view."""
    surfaces = []
    for sign in (1, -1):
        nodes = np.flatnonzero(sign * nz > 1e-6)
        # If two centroids coincide in plan view, keep the outward one.
        nodes = nodes[np.argsort(-sign * coords[nodes, 2], kind="stable")]
        _, unique = np.unique(coords[nodes, :2], axis=0, return_index=True)
        nodes = nodes[unique]
        xy = coords[nodes, :2]
        mesh = None
        if len(nodes) >= 3 and np.linalg.matrix_rank(xy - xy[0]) == 2:
            mesh = mtri.Triangulation(xy[:, 1], xy[:, 0])
            edges = mesh.edges
            lengths = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
            spacing = np.full(len(nodes), np.inf)
            np.minimum.at(spacing, edges.ravel(), np.repeat(lengths, 2))
            triangles = mesh.triangles
            next_nodes = np.roll(triangles, -1, axis=1)
            triangle_lengths = np.linalg.norm(xy[triangles] - xy[next_nodes], axis=2)
            # Suppress long bridges across holes and gaps in the centroid cloud.
            local_scale = np.maximum(spacing[triangles], spacing[next_nodes])
            mask = (triangle_lengths > 4 * local_scale).any(axis=1)
            if mask.all():
                mesh = None
            else:
                mesh.set_mask(mask)
        surfaces.append((nodes, mesh))
    return surfaces


def _plot_contours(coords, surfaces, truth, pred, label, title, path):
    visible = np.concatenate([nodes for nodes, _ in surfaces])
    if not len(visible):
        raise ValueError(f"{title}: no patch centroids with upper or lower surface normals.")
    low = float(min(truth[visible].min(), pred[visible].min()))
    high = float(max(truth[visible].max(), pred[visible].max()))
    pad = max(abs(low), 1.0) * 1e-8
    common = Normalize(low, high if high > low else low + pad)
    error = pred - truth
    limit = max(np.max(np.abs(error[visible])), 1e-12)
    divergent = Normalize(-limit, limit)
    field_levels = np.linspace(common.vmin, common.vmax, 31)
    error_levels = np.linspace(divergent.vmin, divergent.vmax, 31)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.3), sharex=True, sharey=True,
                             layout="constrained")
    for row, ((nodes, mesh), side) in enumerate(zip(surfaces, ("Upper", "Lower"))):
        for col, (field, name) in enumerate(zip(
            (truth, pred, error), ("Patch truth", "MPNN", "MPNN − truth")
        )):
            ax = axes[row, col]
            cmap = "RdBu_r" if col == 2 else "viridis"
            norm = divergent if col == 2 else common
            levels = error_levels if col == 2 else field_levels
            if mesh is not None:
                ax.tricontourf(mesh, field[nodes], levels=levels, cmap=cmap, norm=norm)
            elif len(nodes):
                ax.scatter(coords[nodes, 1], coords[nodes, 0], c=field[nodes],
                           cmap=cmap, norm=norm, s=7, linewidths=0)
            else:
                ax.text(0.5, 0.5, "No patch centres", ha="center", transform=ax.transAxes)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(False)
            ax.set_title(f"{side} · {name}")
            if row == 1:
                ax.set_xlabel(r"Spanwise $y$ [m]")
            if col == 0:
                ax.set_ylabel(r"Streamwise $x$ [m]")
    axes[0, 0].invert_yaxis()
    field_map = plt.cm.ScalarMappable(norm=common, cmap="viridis")
    error_map = plt.cm.ScalarMappable(norm=divergent, cmap="RdBu_r")
    fig.colorbar(field_map, ax=axes[:, :2], label=label, shrink=0.85)
    fig.colorbar(error_map, ax=axes[:, 2], label=f"Error in {label}", shrink=0.85)
    fig.suptitle(f"{title} · {label}")
    _save(fig, path)


def _section_segments(coords, faces, station, values):
    """Intersect plotting triangles with y = station and interpolate along their edges."""
    y = coords[faces, 1]
    faces = faces[(y.min(axis=1) < station) & (station <= y.max(axis=1))]
    if len(faces) == 0:
        return np.empty((0, 2)), np.empty((0, 2, values.shape[1]))

    next_vertices = np.roll(faces, -1, axis=1)
    y0, y1 = coords[faces, 1], coords[next_vertices, 1]
    crossed = (y0 < station) != (y1 < station)
    a = faces[crossed]
    b = next_vertices[crossed]
    fraction = (station - coords[a, 1]) / (coords[b, 1] - coords[a, 1])
    x = coords[a, 0] + fraction * (coords[b, 0] - coords[a, 0])
    field = values[a] + fraction[:, None] * (values[b] - values[a])
    return x.reshape(-1, 2), field.reshape(-1, 2, values.shape[1])


def _plot_section(coords, surfaces, station, truth, pred, title, path):
    fields = np.column_stack((truth, pred))
    sections = []
    for (nodes, mesh), side in zip(surfaces, ("Upper", "Lower")):
        if mesh is None:
            continue
        faces = nodes[mesh.get_masked_triangles()]
        x, field = _section_segments(coords, faces, station, fields)
        valid = x[:, 0] != x[:, 1]
        if valid.any():
            sections.append((x[valid], field[valid], side))
    if not sections:
        print(f"{title}: no interpolated patch surface crosses y={station:g} m.", flush=True)
        return
    if len(sections) == 1:
        print(f"{title}: only the {sections[0][2].lower()} patch surface crosses "
              f"y={station:g} m.", flush=True)

    x_min = min(x.min() for x, _, _ in sections)
    x_max = max(x.max() for x, _, _ in sections)

    fig, ax = plt.subplots(figsize=(7, 4.6), layout="constrained")
    handles = []
    for x, field, side in sections:
        color = "0.15" if side == "Upper" else "0.60"
        xi = (x - x_min) / (x_max - x_min)
        for i, label in enumerate(("Patch truth", "MPNN")):
            points = np.stack((xi, field[:, :, i]), axis=2)
            linestyle = "-" if i == 0 else "--"
            # Join touching triangle segments so dashes continue across them.
            points = np.where(
                (points[:, 0, 0] > points[:, 1, 0])[:, None, None],
                points[:, ::-1], points,
            )
            points = points[np.argsort(points[:, 0, 0], kind="stable")]
            paths = []
            for segment in points:
                if paths and np.allclose(paths[-1][-1], segment[0], rtol=1e-7, atol=1e-10):
                    paths[-1].append(segment[1])
                else:
                    paths.append(list(segment))
            ax.add_collection(LineCollection(
                paths, colors=color, linewidths=1.5, linestyles=linestyle,
            ))
            handles.append(Line2D(
                [], [], color=color, linewidth=1.5, linestyle=linestyle,
                label=f"{side} · {label}",
            ))
    ax.autoscale()
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_xlabel(r"Chord fraction over sampled section $(x-x_{min})/(x_{max}-x_{min})$")
    ax.set_ylabel(r"$C_p$")
    ax.set_title(f"{title} · Interpolated section at $y={station:.4g}$ m")
    ax.legend(handles=handles, ncol=2)
    _save(fig, path)


@torch.inference_mode()
def plot_mpnn_test_diagnostics(
    model, test_loader, *, node_features, node_targets, global_features, global_targets,
    node_feature_scaler, node_target_scaler, global_feature_scaler, output_dir,
    wing_cases=None, mac_y_overrides=None,
):
    """Write test summaries and optional patch-graph wing plots.

    wing_cases maps wing ID to a sequence of AoAs in degrees. mac_y_overrides
    optionally maps wing ID to a signed y coordinate in metres for the Cp slice.
    All patch coordinates, normals and truth come from the test loader.
    """
    configure_matplotlib()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mac_y_overrides = mac_y_overrides or {}
    cases = {(int(wing), float(angle)) for wing, angles in (wing_cases or {}).items()
             for angle in angles}

    model.eval()
    device = next(model.parameters()).device
    area_idx, = _columns(node_features, "area_hat")
    if cases:
        xyz_idx = _columns(node_features, "x_hat", "y_hat", "z_hat")
        nz_idx, = _columns(node_features, "nz")
        mac_idx, = _columns(global_features, "MAC")
    global_targets = list(global_targets)
    errors = [f"{key}_error" for key in global_targets]
    records, selected, seen = [], {}, set()

    for batch in test_loader:
        x_node = batch.x.to(device)
        x_global = batch.u.to(device)
        node_pred, global_pred = infer_mpnn_model(
            model, x_node, x_global, batch.edge_index.to(device),
            batch.edge_attr.to(device), batch.batch.to(device),
            predict_global_targets=True, node_feature_scaler=node_feature_scaler,
            node_target_scaler=node_target_scaler, global_feature_scaler=global_feature_scaler,
        )
        true = _fields(node_target_scaler.inverse_transform(_numpy(batch.y)), node_targets)
        pred = _fields(node_target_scaler.inverse_transform(_numpy(node_pred)), node_targets)
        scaled_x = _numpy(batch.x)
        area = _unscale(scaled_x, node_feature_scaler, [area_idx]).ravel()
        wing_ids = _numpy(batch.wing_id).ravel()
        angles = _numpy(batch.aoa).ravel()
        ptr = _numpy(batch.ptr)
        global_true = _numpy(batch.y_global).reshape(len(wing_ids), len(global_targets))
        global_pred = np.asarray(global_pred)
        if global_pred.shape != global_true.shape:
            raise ValueError(f"Global prediction shape {global_pred.shape} != {global_true.shape}.")
        if not all(np.isfinite(v).all() for v in (true, pred, global_true, global_pred, area, angles)):
            raise ValueError("Non-finite inputs or outputs in the test batch.")
        if np.any(area <= 0):
            raise ValueError("Inverse-transformed area_hat must be positive for every node.")

        for i, (wing, angle) in enumerate(zip(wing_ids, angles)):
            wing, angle = int(wing), round(float(angle), 5)
            if (wing, angle) in seen:
                raise ValueError(f"Duplicate graph for wing {wing} at AoA {angle:g} deg.")
            seen.add((wing, angle))
            sl = slice(ptr[i], ptr[i + 1])
            rmse = np.sqrt(np.average((pred[sl] - true[sl])**2, weights=area[sl], axis=0))
            load_error = global_pred[i].astype(float) - global_true[i]
            row = {"wing_id": wing, "aoa_deg": angle, "cp_area_rmse": rmse[0],
                   "cf_magnitude_area_rmse": rmse[1]}
            for idx, (key, err) in enumerate(zip(global_targets, load_error)):
                row.update({f"{key}_true": global_true[i, idx],
                            f"{key}_pred": global_pred[i, idx], f"{key}_error": err})
            records.append(row)

            for case in cases:
                if wing == case[0] and abs(angle - case[1]) <= AOA_TOL:
                    if case in selected:
                        raise ValueError(f"Multiple AoAs match requested case {case}.")
                    u = global_feature_scaler.inverse_transform(_numpy(batch.u[i:i + 1]))[0]
                    coords = _unscale(scaled_x[sl], node_feature_scaler, xyz_idx) * u[mac_idx]
                    nz = _unscale(scaled_x[sl], node_feature_scaler, [nz_idx]).ravel()
                    if not (u[mac_idx] > 0 and np.isfinite(coords).all() and np.isfinite(nz).all()):
                        raise ValueError(f"Wing {wing}: invalid patch geometry or MAC.")
                    selected[case] = (true[sl].copy(), pred[sl].copy(), coords, nz, u)

    if not records:
        raise ValueError("The test loader did not yield any graphs.")

    csv_path = output_dir / "test_case_metrics.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda row: (row["wing_id"], row["aoa_deg"])))

    _plot_aoa_summary(records, errors,
                      [r"$\Delta$" + LOAD_LABELS.get(key, key) for key in global_targets],
                      output_dir / "integrated_load_error_vs_aoa.png", signed=True)
    _plot_aoa_summary(records, ["cp_area_rmse", "cf_magnitude_area_rmse"],
                      [label + " RMSE" for label in FIELD_LABELS],
                      output_dir / "surface_field_rmse_vs_aoa.png", signed=False)

    missing = cases - selected.keys()
    if missing:
        inventory = defaultdict(list)
        for wing, angle in sorted(seen):
            inventory[wing].append(angle)
        print(f"Requested cases absent from the test set: {sorted(missing)}. "
              f"See {csv_path} for available wing/AoA pairs.", flush=True)
        for wing in sorted({wing for wing, _ in missing} & inventory.keys()):
            print(f"  Wing {wing} available AoAs: {inventory[wing]}", flush=True)

    for (wing, angle), (truth, pred, coords, nz, u) in sorted(selected.items()):
        surfaces = _patch_surfaces(coords, nz)
        if wing in mac_y_overrides:
            station = float(mac_y_overrides[wing])
        else:
            direction = 1 if coords[:, 1].max() >= -coords[:, 1].min() else -1
            station = direction * _mac_station(u, global_features)
        title = f"Wing {wing} · AoA {angle:g}°"
        prefix = f"wing_{wing}_aoa_{angle:g}"
        for i, field in enumerate(("cp", "cf_magnitude")):
            _plot_contours(coords, surfaces, truth[:, i], pred[:, i], FIELD_LABELS[i],
                           title, output_dir / f"{prefix}_{field}_contours.png")
        _plot_section(coords, surfaces, station, truth[:, 0], pred[:, 0], title,
                      output_dir / f"{prefix}_cp_mac_section.png")
