from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# PLOT SETTINGS
# =============================================================================

UAV_CLASS_ORDER = ["CLASS_I", "CLASS_II", "CLASS_III", "UNKNOWN"]
FLOW_TYPE_ORDER = ["lam", "trans", "turb", "unknown"]

CLASS_STYLE = {
    "CLASS_I": {"marker": "o", "color": "#156082"},
    "CLASS_II": {"marker": "s", "color": "#E97132"},
    "CLASS_III": {"marker": "^", "color": "#196B24"},
}

FLOW_STYLE = {
    "lam": {"marker": "o", "color": "#CC79A7"},
    "trans": {"marker": "^", "color": "#F0E442"},
    "turb": {"marker": "s", "color": "#56B4E9"},
}

# Metrics retained from the original script.
HISTOGRAM_METRICS = [
    ("wingspan", "Wingspan $b$ [m]", "linear"),
    ("surface_area", "Wing planform area $S_w$ [m$^2$]", "linear"),
    ("AR", "Aspect ratio AR [-]", "linear"),
    ("Re", "Reynolds number [-]", "log"),
    ("MAC", "Mean aerodynamic chord MAC [m]", "linear"),
    ("Velocity", "Velocity [m/s]", "linear"),
    ("mean_sweep_span_weighted", "Span-weighted mean sweep angle [deg]", "linear"),
    ("mean_twist_span_weighted", "Span-weighted mean twist angle [deg]", "linear"),
    ("mean_dihedral_span_weighted", "Span-weighted mean dihedral angle [deg]", "linear"),
    ("mean_tr_span_weighted", "Span-weighted mean taper ratio [-]", "linear"),
    ("taper_ratio", "Taper ratio $c_3/c_1$ [-]", "linear"),
]

ECDF_METRICS = [
    ("wingspan", "Wingspan $b$ [m]", "linear"),
    ("surface_area", "Wing planform area $S_w$ [m$^2$]", "log"),
    ("AR", "Aspect ratio AR [-]", "linear"),
    ("Re", "Reynolds number [-]", "log"),
    ("MAC", "Mean aerodynamic chord MAC [m]", "log"),
    ("Velocity", "Velocity [m/s]", "linear"),
    ("mean_sweep_span_weighted", "Span-weighted mean sweep angle [deg]", "linear"),
    ("mean_twist_span_weighted", "Span-weighted mean twist angle [deg]", "linear"),
    ("mean_dihedral_span_weighted", "Span-weighted mean dihedral angle [deg]", "linear"),
    ("mean_tr_span_weighted", "Span-weighted mean taper ratio [-]", "linear"),
]

REQUIRED_COLUMNS = [
    "Wing_ID",
    "b_1",
    "b_2",
    "c_1",
    "c_2",
    "c_3",
    "sweep_1",
    "sweep_2",
    "twist_1",
    "twist_2",
    "dihedral_1",
    "dihedral_2",
    "uav_class",
    "Velocity",
    "Altitude",
    "MAC",
    "Re",
    "flow_type",
]


def configure_matplotlib() -> None:
    """Apply the manuscript plotting style."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.linestyle": ":",
            "grid.linewidth": 0.5,
            "grid.color": "0.78",
            "axes.edgecolor": "0.10",
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def normalize_category_text(value) -> str:
    if pd.isna(value):
        return ""

    text = str(value).strip().upper()
    text = re.sub(r"[^A-Z0-9]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def readable_uav_label(value: str) -> str:
    labels = {
        "CLASS_I": "Class I",
        "CLASS_II": "Class II",
        "CLASS_III": "Class III",
    }
    return labels.get(value, str(value))


def readable_flow_label(value: str) -> str:
    labels = {
        "lam": "Laminar",
        "trans": "Transitional",
        "turb": "Turbulent",
    }
    return labels.get(value, str(value))


def sorted_uav_classes(df: pd.DataFrame) -> list[str]:
    existing = list(df["uav_class"].dropna().unique())
    ordered = [cls for cls in UAV_CLASS_ORDER if cls in existing]
    remaining = sorted(cls for cls in existing if cls not in ordered)
    return ordered + remaining


def sorted_flow_types(df: pd.DataFrame) -> list[str]:
    existing = list(df["flow_type"].dropna().unique())
    ordered = [flow for flow in FLOW_TYPE_ORDER if flow in existing]
    remaining = sorted(flow for flow in existing if flow not in ordered)
    return ordered + remaining



def build_design_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare the single design-space CSV for plotting.

    Input conventions:
    - b_1 is the root-to-kink semi-span distance.
    - b_2 is the full semi-span.
    - wingspan = 2*b_2.
    - full-wing area is computed from the two trapezoidal sections.
    """

    df = raw_df.copy()

    numeric_columns = [
        "b_1",
        "b_2",
        "c_1",
        "c_2",
        "c_3",
        "sweep_1",
        "sweep_2",
        "twist_1",
        "twist_2",
        "dihedral_1",
        "dihedral_2",
        "Velocity",
        "Altitude",
        "MAC",
        "Re",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    
    # df["flow_type"] = df["flow_type"]

    section_1_span = df["b_1"]
    section_2_span = df["b_2"] - df["b_1"]
    valid_sections = (
        (section_1_span >= 0)
        & (section_2_span >= 0)
        & (df["b_2"] > 0)
    )

    df["wingspan"] = 2.0 * df["b_2"]

    semi_area = (
        0.5 * (df["c_1"] + df["c_2"]) * section_1_span
        + 0.5 * (df["c_2"] + df["c_3"]) * section_2_span
    )
    df["surface_area"] = np.where(valid_sections, 2.0 * semi_area, np.nan)

    df["AR"] = df["wingspan"] ** 2 / df["surface_area"]

    span_total = df["b_2"]

    df["mean_sweep_span_weighted"] = np.where(
        valid_sections,
        (
            df["sweep_1"] * section_1_span
            + df["sweep_2"] * section_2_span
        )
        / span_total,
        np.nan,
    )

    df["mean_twist_span_weighted"] = np.where(
        valid_sections,
        (
            df["twist_1"] * section_1_span
            + df["twist_2"] * section_2_span
        )
        / span_total,
        np.nan,
    )

    df["mean_dihedral_span_weighted"] = np.where(
        valid_sections,
        (
            df["dihedral_1"] * section_1_span
            + df["dihedral_2"] * section_2_span
        )
        / span_total,
        np.nan,
    )

    df["mean_tr_span_weighted"] = np.where(
        valid_sections,
        (
            (df["c_2"] / df["c_1"]) * section_1_span
            + (df["c_3"] / df["c_2"]) * section_2_span
        )
        / span_total,
        np.nan,
    )

    df["taper_ratio"] = df["c_3"] / df["c_1"]

    return df


def save_figure(fig, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def positive_geomspace(vmin: float, vmax: float, n: int = 400) -> np.ndarray:
    vmin = float(vmin)
    vmax = float(vmax)

    if vmax <= 0:
        raise ValueError("positive_geomspace requires vmax > 0.")

    if vmin <= 0:
        vmin = max(vmax * 1.0e-4, 1.0e-12)

    return np.geomspace(vmin, vmax, n)


def prepare_xy_dataframe(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    class_col: str,
    xscale: str = "linear",
    yscale: str = "linear",
) -> pd.DataFrame:
    valid = df[[x_col, y_col, class_col]].copy()
    valid[x_col] = pd.to_numeric(valid[x_col], errors="coerce")
    valid[y_col] = pd.to_numeric(valid[y_col], errors="coerce")
    valid = valid.dropna(subset=[x_col, y_col])

    if xscale == "log":
        valid = valid[valid[x_col] > 0]

    if yscale == "log":
        valid = valid[valid[y_col] > 0]

    return valid


def scatter_class_group(
    ax,
    group: pd.DataFrame,
    x_col: str,
    y_col: str,
    uav_class: str,
    marker_size: float = 12.0,
    point_alpha: float = 0.32,
    zorder: int = 3,
) -> None:
    style = CLASS_STYLE.get(uav_class)
    marker = style["marker"]

    kwargs = {
        "x": group[x_col],
        "y": group[y_col],
        "s": marker_size,
        "marker": marker,
        "alpha": point_alpha,
        "label": readable_uav_label(uav_class),
        "rasterized": True,
        "zorder": zorder,
    }

    if marker in {"x", "+", "1", "2", "3", "4"}:
        ax.scatter(**kwargs, color=style["color"], linewidths=0.75)
    else:
        ax.scatter(
            **kwargs,
            facecolors=style["color"],
            edgecolors=style["color"],
            linewidths=0.25,
        )


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_class_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    xscale: str = "linear",
    yscale: str = "linear",
    point_alpha: float = 0.32,
    marker_size: float = 12.0,
    legend_loc: str = "best",
) -> None:
    """Generic UAV-class mapping function retained from the original script."""
    valid = prepare_xy_dataframe(
        df,
        x_col=x_col,
        y_col=y_col,
        class_col="uav_class",
        xscale=xscale,
        yscale=yscale,
    )

    if valid.empty:
        print(f"[warning] No valid values for {x_col} vs {y_col}.")
        return

    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    for uav_class in sorted_uav_classes(valid):
        group = valid[valid["uav_class"] == uav_class]
        scatter_class_group(
            ax=ax,
            group=group,
            x_col=x_col,
            y_col=y_col,
            uav_class=uav_class,
            marker_size=marker_size,
            point_alpha=point_alpha,
        )

    ax.set_xscale(xscale)
    ax.set_yscale(yscale)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc=legend_loc)

    save_figure(fig, output_path)


def plot_flow_type_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    xscale: str = "linear",
    yscale: str = "linear",
    point_alpha: float = 0.40,
    marker_size: float = 14.0,
) -> None:
    """Generic flow-regime mapping function retained from the original script."""
    valid = prepare_xy_dataframe(
        df,
        x_col=x_col,
        y_col=y_col,
        class_col="flow_type",
        xscale=xscale,
        yscale=yscale,
    )

    if valid.empty:
        print(f"[warning] No valid values for {x_col} vs {y_col}.")
        return

    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    for flow_type in sorted_flow_types(valid):
        group = valid[valid["flow_type"] == flow_type]
        style = FLOW_STYLE.get(flow_type)
        marker = style["marker"]

        if marker in {"x", "+", "1", "2", "3", "4"}:
            ax.scatter(
                group[x_col],
                group[y_col],
                s=marker_size,
                marker=marker,
                color=style["color"],
                linewidths=0.60,
                alpha=point_alpha,
                label=readable_flow_label(flow_type),
                rasterized=True,
            )
        else:
            ax.scatter(
                group[x_col],
                group[y_col],
                s=marker_size,
                marker=marker,
                facecolors=style["color"],
                edgecolors=style["color"],
                alpha=point_alpha,
                label=readable_flow_label(flow_type),
                rasterized=True,
            )

    ax.set_xscale(xscale)
    ax.set_yscale(yscale)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="best")

    save_figure(fig, output_path)


def add_ar_isolines(
    ax,
    span_min: float,
    span_max: float,
    area_min: float,
    area_max: float,
    ar_min: float,
    ar_max: float,
) -> None:
    """Add the minimum and maximum aspect-ratio limits."""
    b = positive_geomspace(span_min, span_max, n=700)

    for label, ar in [("min AR", ar_min), ("max AR", ar_max)]:
        if not np.isfinite(ar) or ar <= 0:
            continue

        s = b**2 / ar
        mask = (s >= area_min) & (s <= area_max)

        if mask.sum() < 5:
            continue

        b_visible = b[mask]
        s_visible = s[mask]

        ax.plot(
            b_visible,
            s_visible,
            color="0.45",
            linestyle=":",
            linewidth=1.2,
            zorder=1,
        )

        label_idx = int(0.22 * (len(b_visible) - 1))
        ax.text(
            b_visible[label_idx],
            s_visible[label_idx],
            f"{label} = {ar:.2f}",
            fontsize=9,
            ha="left",
            va="bottom",
            color="0.30",
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.70,
                "pad": 0.18,
            },
            zorder=6,
        )


def add_published_span_area_correlations(
    ax,
    span_min: float,
    span_max: float,
) -> None:
    b = positive_geomspace(span_min, span_max, n=700)
    
    # Verstraete et al. (2015) correlation: S_w = 0.2327 * b^1.591
    s_w = 0.2327 * b ** 1.591
    ax.plot(
        b,
        s_w,
        color="black",
        linestyle="-",
        linewidth=1.8,
        label=r"Verstraete et al.: $S_w=0.2327b^{1.591}$",
        zorder=10,
    )
    
    # Agez et al. (2018) correlation: S_w = 0.3495 * b^1.4298
    s_w = 0.3495 * b ** 1.4298
    ax.plot(
        b,
        s_w,
        color="black",
        linestyle=":",
        linewidth=1.8,
        label=r"Agez: $S_w=0.3495b^{1.4298}$",
        zorder=10,
    )


def plot_span_surface_with_ar_isolines(
    df: pd.DataFrame,
    output_path: Path,
    point_alpha: float = 0.34,
    marker_size: float = 11.0,
) -> None:
    """Reproduce the Chapter 3.3 wingspan-area design-space map."""
    valid = prepare_xy_dataframe(
        df,
        x_col="wingspan",
        y_col="surface_area",
        class_col="uav_class",
        xscale="log",
        yscale="log",
    )

    if valid.empty:
        print("[warning] No valid values for the wingspan-area plot.")
        return

    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    # Use the imposed registry limits shown in the manuscript.
    add_ar_isolines(
        ax,
        span_min=valid["wingspan"].min(),
        span_max=valid["wingspan"].max(),
        area_min=valid["surface_area"].min(),
        area_max=valid["surface_area"].max(),
        ar_min=3.0,
        ar_max=20.0,
    )

    for uav_class in sorted_uav_classes(valid):
        group = valid[valid["uav_class"] == uav_class]
        scatter_class_group(
            ax=ax,
            group=group,
            x_col="wingspan",
            y_col="surface_area",
            uav_class=uav_class,
            marker_size=marker_size,
            point_alpha=point_alpha,
            zorder=3,
        )

    add_published_span_area_correlations(
        ax,
        span_min=valid["wingspan"].min(),
        span_max=valid["wingspan"].max(),
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Wingspan $b$ [m]")
    ax.set_ylabel("Wing planform area $S_w$ [m$^2$]")
    ax.legend(loc="best")

    save_figure(fig, output_path)


def nice_reynolds_levels(re_values: pd.Series) -> list[float]:
    values = pd.to_numeric(re_values, errors="coerce").dropna()
    values = values[values > 0]

    if values.empty:
        return []

    candidates = np.array(
        [2e4, 5e4, 1e5, 2e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2e7, 5e7, 1e8]
    )

    rmin = values.quantile(0.02)
    rmax = values.quantile(0.98)

    selected = candidates[
        (candidates >= 0.75 * rmin)
        & (candidates <= 1.25 * rmax)
    ]

    return selected.tolist()


def add_reynolds_isolines(
    ax,
    mac_min: float,
    mac_max: float,
    vel_min: float,
    vel_max: float,
    effective_nu: float,
    re_levels: list[float],
) -> None:
    """Add constant-Re isolines using Re = V*MAC/nu."""
    mac = positive_geomspace(mac_min, mac_max)

    for re_value in re_levels:
        velocity = re_value * effective_nu / mac
        mask = (velocity >= vel_min) & (velocity <= vel_max)

        if mask.sum() < 5:
            continue

        ax.plot(
            mac[mask],
            velocity[mask],
            color="0.35",
            linestyle=":",
            linewidth=0.85,
            zorder=1,
        )

        ax.text(
            mac[mask][-1],
            velocity[mask][-1],
            f"Re={re_value:.0e}",
            fontsize=8,
            ha="left",
            va="center",
            color="0.25",
        )


def plot_mac_velocity_with_re_isolines(
    df: pd.DataFrame,
    output_path: Path,
    point_alpha: float = 0.34,
    marker_size: float = 11.0,
) -> None:
    """Reproduce the Chapter 3.3 MAC-velocity-Reynolds design-space map."""
    valid = df[["MAC", "Velocity", "Re", "uav_class"]].copy()

    for column in ["MAC", "Velocity", "Re"]:
        valid[column] = pd.to_numeric(valid[column], errors="coerce")

    valid = valid.dropna(subset=["MAC", "Velocity", "Re"])
    valid = valid[
        (valid["MAC"] > 0)
        & (valid["Velocity"] > 0)
        & (valid["Re"] > 0)
    ]

    if valid.empty:
        print("[warning] No valid values for the MAC-velocity-Reynolds plot.")
        return

    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    # nu = V * MAC / Re. Since the registry is defined at sea level, this
    # should be approximately constant and is inferred from the CSV itself.
    effective_nu = (valid["Velocity"] * valid["MAC"] / valid["Re"]).median()
    re_levels = nice_reynolds_levels(valid["Re"])

    if pd.notna(effective_nu) and effective_nu > 0 and re_levels:
        add_reynolds_isolines(
            ax,
            mac_min=valid["MAC"].min(),
            mac_max=valid["MAC"].max(),
            vel_min=valid["Velocity"].min(),
            vel_max=valid["Velocity"].max(),
            effective_nu=float(effective_nu),
            re_levels=re_levels,
        )

    for uav_class in sorted_uav_classes(valid):
        group = valid[valid["uav_class"] == uav_class]
        scatter_class_group(
            ax=ax,
            group=group,
            x_col="MAC",
            y_col="Velocity",
            uav_class=uav_class,
            marker_size=marker_size,
            point_alpha=point_alpha,
            zorder=3,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Mean aerodynamic chord MAC [m]")
    ax.set_ylabel("Velocity [m/s]")
    ax.legend(loc="best")

    save_figure(fig, output_path)


def plot_histograms_grid(
    df: pd.DataFrame,
    output_path: Path,
    bins: int = 35,
) -> None:
    """Plot all retained design-space histograms in one figure."""
    metrics = [
        metric
        for metric in HISTOGRAM_METRICS
        if metric[0] in df.columns
    ]

    ncols = 3
    nrows = int(np.ceil(len(metrics) / ncols))

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(13.5, 3.5 * nrows),
    )
    axes = np.atleast_1d(axes).ravel()

    for ax, (column, xlabel, xscale) in zip(axes, metrics):
        values = pd.to_numeric(df[column], errors="coerce").dropna()

        if xscale == "log":
            values = values[values > 0]

        if values.empty:
            ax.set_visible(False)
            continue

        if xscale == "log":
            bin_edges = np.geomspace(values.min(), values.max(), bins + 1)
        else:
            bin_edges = bins

        ax.hist(
            values,
            bins=bin_edges,
            color="0.72",
            edgecolor="0.05",
            linewidth=0.6,
        )

        p05 = values.quantile(0.05)
        p50 = values.quantile(0.50)
        p95 = values.quantile(0.95)

        ax.axvline(p05, color="0.20", linestyle=":", linewidth=1.0)
        ax.axvline(p50, color="0.05", linestyle="-", linewidth=1.2)
        ax.axvline(p95, color="0.20", linestyle=":", linewidth=1.0)

        ax.set_xscale(xscale)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Number of wings")

    for ax in axes[len(metrics):]:
        ax.set_visible(False)

    save_figure(fig, output_path)


def plot_ecdfs_grid(
    df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot all retained UAV-class ECDFs in one figure."""
    metrics = [
        metric
        for metric in ECDF_METRICS
        if metric[0] in df.columns
    ]

    ncols = 3
    nrows = int(np.ceil(len(metrics) / ncols))

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(13.5, 3.5 * nrows),
    )
    axes = np.atleast_1d(axes).ravel()

    for ax, (column, xlabel, xscale) in zip(axes, metrics):
        valid = df[[column, "uav_class"]].copy()
        valid[column] = pd.to_numeric(valid[column], errors="coerce")
        valid = valid.dropna(subset=[column])

        if xscale == "log":
            valid = valid[valid[column] > 0]

        if valid.empty:
            ax.set_visible(False)
            continue

        for uav_class in sorted_uav_classes(valid):
            values = (
                valid.loc[
                    valid["uav_class"] == uav_class,
                    column,
                ]
                .dropna()
                .sort_values()
            )

            if values.empty:
                continue

            y = np.arange(1, len(values) + 1) / len(values)
            style = CLASS_STYLE.get(uav_class)

            ax.step(
                values,
                y,
                where="post",
                color=style["color"],
                linewidth=1.4,
                label=readable_uav_label(uav_class),
            )

        ax.set_xscale(xscale)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Empirical cumulative probability")
        ax.set_ylim(0.0, 1.02)

    for ax in axes[len(metrics):]:
        ax.set_visible(False)

    # One shared legend is sufficient for all ECDF panels.
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=min(4, len(labels)),
            bbox_to_anchor=(0.5, 1.005),
        )
        fig.subplots_adjust(top=0.95)

    save_figure(fig, output_path)


def plot_class_count_bar(
    df: pd.DataFrame,
    output_path: Path,
) -> None:
    summary = (
        df.groupby("uav_class", dropna=False)
        .size()
        .reset_index(name="wing_count")
    )

    summary["order"] = summary["uav_class"].apply(
        lambda value: (
            UAV_CLASS_ORDER.index(value)
            if value in UAV_CLASS_ORDER
            else len(UAV_CLASS_ORDER)
        )
    )
    summary = summary.sort_values(["order", "uav_class"])

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    y = np.arange(len(summary))

    colors = [
        CLASS_STYLE.get(uav_class)["color"]
        for uav_class in summary["uav_class"]
    ]

    ax.barh(
        y,
        summary["wing_count"],
        color=colors,
        edgecolor="0.05",
        linewidth=0.8,
        alpha=0.80,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(
        [
            readable_uav_label(value)
            for value in summary["uav_class"]
        ]
    )
    ax.invert_yaxis()
    ax.set_xlabel("Number of wings")

    for i, count in enumerate(summary["wing_count"]):
        ax.text(count, i, f" {count}", va="center", ha="left", fontsize=10)

    save_figure(fig, output_path)


def plot_flow_type_count_bar(
    df: pd.DataFrame,
    output_path: Path,
) -> None:
    summary = (
        df.groupby("flow_type", dropna=False)
        .size()
        .reset_index(name="wing_count")
    )

    summary["order"] = summary["flow_type"].apply(
        lambda value: (
            FLOW_TYPE_ORDER.index(value)
            if value in FLOW_TYPE_ORDER
            else len(FLOW_TYPE_ORDER)
        )
    )
    summary = summary.sort_values(["order", "flow_type"])

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    y = np.arange(len(summary))

    colors = [
        FLOW_STYLE.get(flow_type)["color"]
        for flow_type in summary["flow_type"]
    ]

    ax.barh(
        y,
        summary["wing_count"],
        color=colors,
        edgecolor="0.05",
        linewidth=0.8,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(
        [
            readable_flow_label(value)
            for value in summary["flow_type"]
        ]
    )
    ax.invert_yaxis()
    ax.set_xlabel("Number of wings")

    for i, count in enumerate(summary["wing_count"]):
        ax.text(count, i, f" {count}", va="center", ha="left", fontsize=10)

    save_figure(fig, output_path)




# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    # Path to the single CSV containing the complete 10,000-wing registry.
    CSV_PATH = Path("./data/initial_10000_wing_population.csv")
    
    # Directory in which all Chapter 3 design-space figures will be written.
    OUTPUT_DIR = Path("./figures_tables/chapter_33_design_space")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    configure_matplotlib()

    raw_df = pd.read_csv(CSV_PATH)
    design_df = build_design_dataframe(raw_df)
    
    
    # -------------------------------------------------------------------------
    # Chapter 3.3 manuscript figures reproducible from the design-space CSV
    # -------------------------------------------------------------------------

    plot_class_scatter(
        design_df,
        x_col="wingspan",
        y_col="Velocity",
        xlabel="Wingspan $b$ [m]",
        ylabel="Velocity [m/s]",
        output_path=OUTPUT_DIR / "33_map_wingspan_velocity_by_class.png",
    )

    plot_span_surface_with_ar_isolines(
        design_df,
        output_path=OUTPUT_DIR / "33_map_wingspan_surface_with_ar_isolines.png",
    )

    plot_mac_velocity_with_re_isolines(
        design_df,
        output_path=OUTPUT_DIR / "33_map_mac_velocity_with_re_isolines.png",
    )

    # -------------------------------------------------------------------------
    # Additional mapping functions retained from the original script
    # -------------------------------------------------------------------------

    plot_class_scatter(
        design_df,
        x_col="AR",
        y_col="Re",
        xlabel="Aspect ratio AR [-]",
        ylabel="Reynolds number [-]",
        output_path=OUTPUT_DIR / "33_map_ar_reynolds_by_class.png",
        yscale="log",
    )

    plot_class_scatter(
        design_df,
        x_col="wingspan",
        y_col="MAC",
        xlabel="Wingspan $b$ [m]",
        ylabel="Mean aerodynamic chord MAC [m]",
        output_path=OUTPUT_DIR / "33_map_wingspan_mac_by_class.png",
        xscale="log",
        yscale="log",
    )

    plot_class_scatter(
        design_df,
        x_col="surface_area",
        y_col="Velocity",
        xlabel="Wing planform area $S_w$ [m$^2$]",
        ylabel="Velocity [m/s]",
        output_path=OUTPUT_DIR / "33_map_surface_velocity_by_class.png",
        xscale="log",
    )

    plot_class_scatter(
        design_df,
        x_col="MAC",
        y_col="Re",
        xlabel="Mean aerodynamic chord MAC [m]",
        ylabel="Reynolds number [-]",
        output_path=OUTPUT_DIR / "33_map_mac_reynolds_by_class.png",
        xscale="log",
        yscale="log",
    )

    plot_flow_type_scatter(
        design_df,
        x_col="Re",
        y_col="MAC",
        xlabel="Reynolds number [-]",
        ylabel="Mean aerodynamic chord MAC [m]",
        output_path=OUTPUT_DIR / "33_map_re_mac_by_flow_type.png",
        xscale="log",
        yscale="log",
        point_alpha=0.42,
        marker_size=14.0,
    )

    plot_flow_type_scatter(
        design_df,
        x_col="Re",
        y_col="Velocity",
        xlabel="Reynolds number [-]",
        ylabel="Velocity [m/s]",
        output_path=OUTPUT_DIR / "33_map_re_velocity_by_flow_type.png",
        xscale="log",
        point_alpha=0.42,
        marker_size=14.0,
    )

    # -------------------------------------------------------------------------
    # Counts and distributions
    # -------------------------------------------------------------------------

    plot_class_count_bar(
        design_df,
        output_path=OUTPUT_DIR / "33_class_count.png",
    )

    plot_flow_type_count_bar(
        design_df,
        output_path=OUTPUT_DIR / "33_flow_type_count.png",
    )

    # All histograms are now grouped in a single multi-panel figure.
    plot_histograms_grid(
        design_df,
        output_path=OUTPUT_DIR / "33_design_space_histograms.png",
        bins=35,
    )

    # All ECDFs are now grouped in a single multi-panel figure.
    plot_ecdfs_grid(
        design_df,
        output_path=OUTPUT_DIR / "33_design_space_ecdfs_by_class.png",
    )

    print(f"Input CSV: {CSV_PATH}")
    print(f"Wings read: {len(raw_df)}")
    print(f"Figures saved to: {OUTPUT_DIR}")

    print("\nChapter 3.3 manuscript figures:")
    print("  33_map_wingspan_velocity_by_class.png")
    print("  33_map_wingspan_surface_with_ar_isolines.png")
    print("  33_map_mac_velocity_with_re_isolines.png")