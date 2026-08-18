from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# Paths
# =============================================================================

DEFAULT_EFREM_XLSX = "./data/WING_DataFrame_Efrem.xlsx"
DEFAULT_PLIAKOS_XLSX = "./data/WING_DataFrame_Pliakos.xlsx"
DEFAULT_OUTPUT_DIR = "./data/00_design_space_plots"
SCRIPT_REVISION = "v3_published_span_area_correlations"


# =============================================================================
# Styling
# =============================================================================

UAV_CLASS_ORDER = ["CLASS_I", "CLASS_II", "CLASS_III", "UNKNOWN"]
FLOW_TYPE_ORDER = ["lam", "trans", "turb", "unknown"]

# Published fixed-wing UAV wing-area/wingspan correlations.
# Both correlations use wingspan b in metres and wing area S_w in m^2.
PUBLISHED_SPAN_AREA_CORRELATIONS = (
    {
        "author": "Verstraete et al.",
        "coefficient": 0.2327,
        "exponent": 1.591,
        "linestyle": "-",
        "linewidth": 1.8,
        "label": r"Verstraete et al.: $S_w=0.2327b^{1.591}$",
    },
    {
        "author": "Agez",
        "coefficient": 0.3495,
        "exponent": 1.4298,
        "linestyle": ":",
        "linewidth": 2.0,
        "label": r"Agez: $S_w=0.3495b^{1.4298}$",
    },
)

# Canonical mapping of NATO subclasses and common spreadsheet spellings.
# All values are normalized first, so spaces, hyphens and slashes are equivalent.
UAV_CLASS_ALIASES = {
    # Class I: micro, mini and small UAVs.
    "I": "CLASS_I",
    "1": "CLASS_I",
    "CLASS_I": "CLASS_I",
    "CLASS_1": "CLASS_I",
    "CLASS_I_UAV": "CLASS_I",
    "CLASS_1_UAV": "CLASS_I",
    "NATO_CLASS_I": "CLASS_I",
    "NATO_CLASS_1": "CLASS_I",
    "MICRO": "CLASS_I",
    "MICRO_UAV": "CLASS_I",
    "MINI": "CLASS_I",
    "MINI_UAV": "CLASS_I",
    "SMALL": "CLASS_I",
    "SMALL_UAV": "CLASS_I",
    "SMALL_UAS": "CLASS_I",
    "SUAS": "CLASS_I",

    # Class II: tactical UAVs.
    "II": "CLASS_II",
    "2": "CLASS_II",
    "CLASS_II": "CLASS_II",
    "CLASS_2": "CLASS_II",
    "CLASS_II_UAV": "CLASS_II",
    "CLASS_2_UAV": "CLASS_II",
    "NATO_CLASS_II": "CLASS_II",
    "NATO_CLASS_2": "CLASS_II",
    "TACTICAL": "CLASS_II",
    "TACTICAL_UAV": "CLASS_II",

    # Class III: MALE, HALE and strike platforms.
    "III": "CLASS_III",
    "3": "CLASS_III",
    "CLASS_III": "CLASS_III",
    "CLASS_3": "CLASS_III",
    "CLASS_III_UAV": "CLASS_III",
    "CLASS_3_UAV": "CLASS_III",
    "NATO_CLASS_III": "CLASS_III",
    "NATO_CLASS_3": "CLASS_III",
    "MALE": "CLASS_III",
    "MALE_UAV": "CLASS_III",
    "HALE": "CLASS_III",
    "HALE_UAV": "CLASS_III",
    "STRIKE": "CLASS_III",
    "STRIKE_UAV": "CLASS_III",
}

# Okabe-Ito inspired colors: readable and print-friendly.
CLASS_STYLE = {
    "CLASS_I": {
        "marker": "o",
        "color": "#156082",  # blue
    },
    "CLASS_II": {
        "marker": "s",
        "color": "#E97132",  # vermillion
    },
    "CLASS_III": {
        "marker": "^",
        "color": "#196B24",  # green
    },
    "UNKNOWN": {
        "marker": "x",
        "color": "0.20",
    },
}

FLOW_STYLE = {
    "lam": {
        "marker": "o",
        "color": "#CC79A7"
    },
    "trans": {
        "marker": "^",
        "color": "#F0E442",
    },
    "turb": {
        "marker": "s",
        "color": "#56B4E9",
    },
    "unknown": {
        "marker": "x",
        "facecolor": "0.10",
        "edgecolor": "0.10",
    },
}


# =============================================================================
# Labels and cleaning
# =============================================================================


def configure_matplotlib() -> None:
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


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def normalize_category_text(value) -> str:
    """Normalize separators and punctuation without changing category meaning."""
    if pd.isna(value):
        return ""

    text = str(value).strip().upper()
    text = re.sub(r"[^A-Z0-9]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def clean_uav_type(value) -> str:
    """Map raw UAV labels to the three canonical NATO classes."""
    text = normalize_category_text(value)
    if not text or text in {"UNKNOWN", "NAN", "NONE", "N_A", "NA"}:
        return "UNKNOWN"

    mapped = UAV_CLASS_ALIASES.get(text)
    if mapped is not None:
        return mapped

    # Handle descriptive labels such as "Class I - Mini" or "NATO Class III MALE".
    tokens = set(text.split("_"))
    if {"MALE", "HALE", "STRIKE"} & tokens:
        return "CLASS_III"
    if "TACTICAL" in tokens:
        return "CLASS_II"
    if {"MICRO", "MINI", "SMALL", "SUAS"} & tokens:
        return "CLASS_I"

    # Handle strings that still contain a clear class designation.
    if re.search(r"(?:^|_)CLASS_(?:III|3)(?:_|$)", text):
        return "CLASS_III"
    if re.search(r"(?:^|_)CLASS_(?:II|2)(?:_|$)", text):
        return "CLASS_II"
    if re.search(r"(?:^|_)CLASS_(?:I|1)(?:_|$)", text):
        return "CLASS_I"

    # Any genuinely unrecognized value remains explicit rather than silently
    # acquiring the fallback style of a valid class.
    return "UNKNOWN"


def readable_uav_label(value: str) -> str:
    labels = {
        "CLASS_I": "Class I",
        "CLASS_II": "Class II",
        "CLASS_III": "Class III",
        "UNKNOWN": "Unknown / unmapped",
    }
    return labels.get(value, str(value).replace("_", " ").title())


def clean_flow_type(value) -> str:
    if pd.isna(value):
        return "unknown"

    text = str(value).strip().lower()
    if text in {"lam", "laminar"}:
        return "lam"
    if text in {"trans", "transition", "transitional"}:
        return "trans"
    if text in {"turb", "turbulent"}:
        return "turb"
    if not text:
        return "unknown"

    return text


def readable_flow_label(value: str) -> str:
    labels = {
        "lam": "Laminar",
        "trans": "Transitional",
        "turb": "Turbulent",
        "unknown": "Unknown",
    }
    return labels.get(value, str(value))


def sorted_uav_classes(df: pd.DataFrame) -> list[str]:
    if "uav_type" not in df.columns:
        return []

    existing = list(df["uav_type"].dropna().unique())
    ordered = [cls for cls in UAV_CLASS_ORDER if cls in existing]
    remaining = sorted([cls for cls in existing if cls not in ordered])
    return ordered + remaining


def sorted_flow_types(df: pd.DataFrame) -> list[str]:
    if "Flow_Type_clean" not in df.columns:
        return []

    existing = list(df["Flow_Type_clean"].dropna().unique())
    ordered = [ft for ft in FLOW_TYPE_ORDER if ft in existing]
    remaining = sorted([ft for ft in existing if ft not in ordered])
    return ordered + remaining


def get_class_style(cls: str) -> dict:
    return CLASS_STYLE.get(cls, CLASS_STYLE["UNKNOWN"])


def scatter_class_group(
    ax,
    group: pd.DataFrame,
    x_col: str,
    y_col: str,
    cls: str,
    marker_size: float,
    point_alpha: float,
    zorder: int = 3,
) -> None:
    """Plot one UAV class, including unfilled markers, without edgecolor loss."""
    style = get_class_style(cls)
    marker = style["marker"]

    kwargs = dict(
        x=group[x_col],
        y=group[y_col],
        s=marker_size,
        marker=marker,
        alpha=point_alpha,
        label=readable_uav_label(cls),
        rasterized=True,
        zorder=zorder,
    )

    if marker in {"x", "+", "1", "2", "3", "4"}:
        ax.scatter(
            **kwargs,
            color=style["color"],
            linewidths=0.75,
        )
    else:
        ax.scatter(
            **kwargs,
            facecolors=style["color"],
            edgecolors=style["color"],
            linewidths=0.25,
        )


def get_flow_style(flow_type: str) -> dict:
    return FLOW_STYLE.get(flow_type, FLOW_STYLE["unknown"])


def validate_required_columns(df: pd.DataFrame, required_columns: Iterable[str]) -> None:
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise KeyError(
            "The following required columns are missing from the XLSX files:\n"
            f"{missing}\n\n"
            "Available columns are:\n"
            f"{list(df.columns)}"
        )


def save_png(fig, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path.with_suffix(".png"))
    plt.close(fig)


def positive_geomspace(vmin: float, vmax: float, n: int = 400) -> np.ndarray:
    vmin = float(vmin)
    vmax = float(vmax)
    if vmax <= 0:
        raise ValueError("positive_geomspace requires vmax > 0")
    if vmin <= 0:
        vmin = max(vmax * 1.0e-4, 1.0e-12)
    return np.geomspace(vmin, vmax, n)


# =============================================================================
# Data loading and derived design variables
# =============================================================================


def read_wing_xlsx_files(efrem_xlsx: Path, pliakos_xlsx: Path) -> pd.DataFrame:
    efrem = pd.read_excel(efrem_xlsx).copy()
    pliakos = pd.read_excel(pliakos_xlsx).copy()

    efrem["source_file"] = efrem_xlsx.name
    pliakos["source_file"] = pliakos_xlsx.name

    if "wing_id" not in efrem.columns:
        efrem.insert(0, "wing_id", np.arange(1, len(efrem) + 1))

    if "wing_id" not in pliakos.columns:
        pliakos.insert(0, "wing_id", np.arange(5001, 5001 + len(pliakos)))

    return pd.concat([efrem, pliakos], ignore_index=True)


def build_design_dataframe_from_xlsx(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the design-space dataframe from the two WING_DataFrame XLSX files.

    Convention used:
    - span_2 is the semi-span.
    - span_1 is the first-section span from root to kink.
    - section_2_span = span_2 - span_1.
    - wingspan = 2 * span_2.
    - surface_area = 2 * semi-wing area.
    - AR is read from the XLSX file because it is already correct.
    """
    required_columns = [
        "span_1",
        "span_2",
        "chord_1",
        "chord_2",
        "chord_3",
        "sweep_1",
        "sweep_2",
        "twist_1",
        "twist_2",
        "dihedral_1",
        "dihedral_2",
        "uav_type",
        "Velocity",
        "Altitude",
        "MAC",
        "Re",
        "Flow_Type",
    ]
    validate_required_columns(raw_df, required_columns)

    df = raw_df.copy()
    out = pd.DataFrame()

    out["wing_id"] = df["wing_id"]
    out["source_file"] = df.get("source_file", "")

    # Raw geometry.
    for col in [
        "span_1",
        "span_2",
        "chord_1",
        "chord_2",
        "chord_3",
        "sweep_1",
        "sweep_2",
        "twist_1",
        "twist_2",
        "dihedral_1",
        "dihedral_2",
    ]:
        out[col] = safe_numeric(df[col])

    # Operating condition / design metadata.
    out["Velocity"] = safe_numeric(df["Velocity"])
    out["Altitude"] = safe_numeric(df["Altitude"])
    out["MAC"] = safe_numeric(df["MAC"])
    out["Re"] = safe_numeric(df["Re"])

    out["uav_type_raw"] = df["uav_type"]
    out["uav_type"] = df["uav_type"].apply(clean_uav_type)
    out["Flow_Type_raw"] = df["Flow_Type"]
    out["Flow_Type_clean"] = df["Flow_Type"].apply(clean_flow_type)

    # Section geometry.
    out["section_1_span"] = out["span_1"]
    out["section_2_span"] = out["span_2"] - out["span_1"]
    out["invalid_section_span"] = out["section_2_span"] < 0

    valid_sections = (
        (out["section_1_span"] >= 0)
        & (out["section_2_span"] >= 0)
        & (out["span_2"] > 0)
    )

    # Full-span quantities.
    out["wingspan"] = 2.0 * out["span_2"]

    semi_area = (
        0.5 * (out["chord_1"] + out["chord_2"]) * out["section_1_span"]
        + 0.5 * (out["chord_2"] + out["chord_3"]) * out["section_2_span"]
    )
    out["surface_area"] = np.where(valid_sections, 2.0 * semi_area, np.nan)

    # AR is already correct in the XLSX. Compute a diagnostic only.
    if "AR" in df.columns:
        out["AR"] = safe_numeric(df["AR"])
    else:
        out["AR"] = out["wingspan"] ** 2 / out["surface_area"]

    out["AR_from_geometry"] = out["wingspan"] ** 2 / out["surface_area"]
    out["AR_difference_file_minus_geometry"] = out["AR"] - out["AR_from_geometry"]

    span_total = out["span_2"]

    out["mean_sweep_arithmetic"] = out[["sweep_1", "sweep_2"]].mean(axis=1)
    out["mean_sweep_span_weighted"] = np.where(
        valid_sections,
        (
            out["sweep_1"] * out["section_1_span"]
            + out["sweep_2"] * out["section_2_span"]
        )
        / span_total,
        np.nan,
    )
    out["mean_twist_span_weighted"] = np.where(
        valid_sections,
        (
            out["twist_1"] * out["section_1_span"]
            + out["twist_2"] * out["section_2_span"]
        )
        / span_total,
        np.nan,
    )
    out["mean_dihedral_span_weighted"] = np.where(
        valid_sections,
        (
            out["dihedral_1"] * out["section_1_span"]
            + out["dihedral_2"] * out["section_2_span"]
        )
        / span_total,
        np.nan,
    )
    out["mean_tr_span_weighted"] = np.where(
        valid_sections,
        (
            (out["chord_2"] / out["chord_1"]) * out["section_1_span"]
            + (out["chord_3"] / out["chord_2"]) * out["section_2_span"]
        )
        / span_total,
        np.nan,
    )

    out["taper_ratio"] = out["chord_3"] / out["chord_1"]

    out["has_complete_design_metrics"] = out[
        [
            "wingspan",
            "surface_area",
            "AR",
            "Re",
            "MAC",
            "Velocity",
            "mean_sweep_span_weighted",
        ]
    ].notna().all(axis=1)

    return out


# =============================================================================
# Statistics
# =============================================================================


def save_stats(design_df: pd.DataFrame, output_dir: Path) -> None:
    metrics = [
        "wingspan",
        "surface_area",
        "AR",
        "AR_from_geometry",
        "AR_difference_file_minus_geometry",
        "Re",
        "MAC",
        "Velocity",
        "Altitude",
        "mean_sweep_arithmetic",
        "mean_sweep_span_weighted",
        "mean_twist_span_weighted",
        "mean_dihedral_span_weighted",
        "mean_tr_span_weighted",
        "taper_ratio",
    ]
    valid_metrics = [col for col in metrics if col in design_df.columns]

    overall_stats = (
        design_df[valid_metrics]
        .describe(percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
        .T
        .reset_index()
        .rename(columns={"index": "metric"})
    )
    overall_stats.to_csv(output_dir / "04_design_space_stats_overall.csv", index=False)

    class_stats = design_df.groupby("uav_type", dropna=False)[valid_metrics].agg(
        ["count", "min", "mean", "median", "max", "std"]
    )
    class_stats.columns = [f"{metric}_{stat}" for metric, stat in class_stats.columns]
    class_stats.reset_index().to_csv(
        output_dir / "04_design_space_stats_by_uav_type.csv",
        index=False,
    )

    flow_stats = design_df.groupby("Flow_Type_clean", dropna=False)[valid_metrics].agg(
        ["count", "min", "mean", "median", "max", "std"]
    )
    flow_stats.columns = [f"{metric}_{stat}" for metric, stat in flow_stats.columns]
    flow_stats.reset_index().to_csv(
        output_dir / "04_design_space_stats_by_flow_type.csv",
        index=False,
    )

    class_summary = (
        design_df.groupby("uav_type", dropna=False)
        .size()
        .reset_index(name="wing_count")
        .sort_values("uav_type")
    )
    class_summary.to_csv(output_dir / "04_design_space_uav_type_summary.csv", index=False)

    flow_summary = (
        design_df.groupby("Flow_Type_clean", dropna=False)
        .size()
        .reset_index(name="wing_count")
        .sort_values("Flow_Type_clean")
    )
    flow_summary.to_csv(output_dir / "04_design_space_flow_type_summary.csv", index=False)

    if "uav_type_raw" in design_df.columns:
        class_mapping_audit = (
            design_df.assign(
                uav_type_raw_display=design_df["uav_type_raw"].where(
                    design_df["uav_type_raw"].notna(), "<missing>"
                )
            )
            .groupby(["uav_type_raw_display", "uav_type"], dropna=False)
            .size()
            .reset_index(name="wing_count")
            .sort_values(["uav_type", "wing_count"], ascending=[True, False])
        )
        class_mapping_audit.to_csv(
            output_dir / "04_design_space_uav_class_mapping_audit.csv",
            index=False,
        )

    audit_rows = [
        {"quantity": "wings_input", "value": len(design_df)},
        {
            "quantity": "wings_with_complete_key_design_metrics",
            "value": int(design_df["has_complete_design_metrics"].sum()),
        },
        {
            "quantity": "wings_with_invalid_section_span_span2_minus_span1_negative",
            "value": int(design_df["invalid_section_span"].sum()),
        },
    ]

    for cls in sorted_uav_classes(design_df):
        audit_rows.append(
            {
                "quantity": f"wing_count_{readable_uav_label(cls)}",
                "value": int((design_df["uav_type"] == cls).sum()),
            }
        )

    for flow_type in sorted_flow_types(design_df):
        audit_rows.append(
            {
                "quantity": f"flow_type_count_{readable_flow_label(flow_type)}",
                "value": int((design_df["Flow_Type_clean"] == flow_type).sum()),
            }
        )

    pd.DataFrame(audit_rows).to_csv(output_dir / "04_design_space_audit.csv", index=False)


# =============================================================================
# Generic plot helpers
# =============================================================================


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


def plot_class_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    title: str | None = None,
    xscale: str = "linear",
    yscale: str = "linear",
    point_alpha: float = 0.32,
    marker_size: float = 12.0,
    legend_loc: str = "best",
) -> None:
    valid = prepare_xy_dataframe(df, x_col, y_col, "uav_type", xscale, yscale)
    if valid.empty:
        print(f"[warning] No valid values for {x_col} vs {y_col}")
        return

    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    for cls in sorted_uav_classes(valid):
        group = valid[valid["uav_type"] == cls]
        scatter_class_group(
            ax=ax,
            group=group,
            x_col=x_col,
            y_col=y_col,
            cls=cls,
            marker_size=marker_size,
            point_alpha=point_alpha,
        )

    ax.set_xscale(xscale)
    ax.set_yscale(yscale)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if title is not None:
        ax.set_title(title)

    ax.legend(loc=legend_loc)
    save_png(fig, output_path)


def plot_flow_type_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    title: str | None = None,
    xscale: str = "linear",
    yscale: str = "linear",
    point_alpha: float = 0.40,
    marker_size: float = 14.0,
) -> None:
    valid = prepare_xy_dataframe(df, x_col, y_col, "Flow_Type_clean", xscale, yscale)
    if valid.empty:
        print(f"[warning] No valid values for {x_col} vs {y_col}")
        return

    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    for flow_type in sorted_flow_types(valid):
        group = valid[valid["Flow_Type_clean"] == flow_type]
        style = get_flow_style(flow_type)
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

    if title is not None:
        ax.set_title(title)

    ax.legend(loc="best")
    save_png(fig, output_path)


# =============================================================================
# Physical design-space maps with reference isolines
# =============================================================================


def add_ar_isolines(
    ax,
    span_min: float,
    span_max: float,
    area_min: float,
    area_max: float,
    ar_min: float,
    ar_max: float,
) -> None:
    """
    Add only the minimum and maximum aspect-ratio isolines to the
    wingspan-surface plot.

    AR = b^2 / S  ->  S = b^2 / AR
    """

    ar_levels = [
        ("min AR", ar_min),
        ("max AR", ar_max),
    ]

    b = positive_geomspace(span_min, span_max, n=700)

    for label, ar in ar_levels:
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

        # Choose a label position safely inside the visible part of the isoline.
        # Lower fraction keeps the label closer to the lower-left region.
        label_frac = 0.22
        label_idx = int(label_frac * (len(b_visible) - 1))

        x_label = b_visible[label_idx]
        y_label = s_visible[label_idx]

        ax.text(
            x_label,
            y_label,
            f"{label} = {ar:.2f}",
            fontsize=9,
            ha="left",
            va="bottom",
            color="0.30",
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.70,
                pad=0.18,
            ),
            zorder=6,
        )


def add_published_span_area_correlations(
    ax,
    span_min: float,
    span_max: float,
) -> None:
    """Plot published full-wing-area versus wingspan correlations.

    Both relations use wingspan ``b`` in metres and wing planform area
    ``S_w`` in square metres. The curves are evaluated over the complete
    wingspan range of the registry.
    """
    b = positive_geomspace(span_min, span_max, n=700)

    for relation in PUBLISHED_SPAN_AREA_CORRELATIONS:
        s_w = relation["coefficient"] * b ** relation["exponent"]
        ax.plot(
            b,
            s_w,
            color="black",
            linestyle=relation["linestyle"],
            linewidth=relation["linewidth"],
            label=relation["label"],
            zorder=10,
        )


def plot_span_surface_with_ar_isolines(
    df: pd.DataFrame,
    output_path: Path,
    title: str | None = None,
    point_alpha: float = 0.34,
    marker_size: float = 11.0,
) -> None:
    valid = prepare_xy_dataframe(
        df,
        x_col="wingspan",
        y_col="surface_area",
        class_col="uav_type",
        xscale="log",
        yscale="log",
    )
    if valid.empty:
        print("[warning] No valid values for wingspan-surface plot")
        return

    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    ar_values = valid["wingspan"] ** 2 / valid["surface_area"]

    add_ar_isolines(
        ax,
        span_min=valid["wingspan"].min(),
        span_max=valid["wingspan"].max(),
        area_min=valid["surface_area"].min(),
        area_max=valid["surface_area"].max(),
        ar_min=ar_values.min(),
        ar_max=ar_values.max(),
    )

    for cls in sorted_uav_classes(valid):
        group = valid[valid["uav_type"] == cls]
        scatter_class_group(
            ax=ax,
            group=group,
            x_col="wingspan",
            y_col="surface_area",
            cls=cls,
            marker_size=marker_size,
            point_alpha=point_alpha,
            zorder=3,
        )

    # Published surface-area/wingspan trends. They are added after the class
    # scatter calls so their legend entries follow the UAV classes, while the
    # lower z-order keeps the curves behind the data points.
    add_published_span_area_correlations(
        ax,
        span_min=valid["wingspan"].min(),
        span_max=valid["wingspan"].max(),
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Wingspan $b$ [m]")
    ax.set_ylabel("Wing planform area $S_w$ [m$^2$]")

    if title is not None:
        ax.set_title(title)

    ax.legend(loc="best")
    save_png(fig, output_path)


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
    selected = candidates[(candidates >= 0.75 * rmin) & (candidates <= 1.25 * rmax)]
    return selected.tolist()


def add_reynolds_isolines(
    ax,
    mac_min: float,
    mac_max: float,
    vel_min: float,
    vel_max: float,
    effective_mu_over_rho: float,
    re_levels: list[float],
) -> None:
    mac = positive_geomspace(mac_min, mac_max)

    for re_value in re_levels:
        vel = re_value * effective_mu_over_rho / mac
        mask = (vel >= vel_min) & (vel <= vel_max)
        if mask.sum() < 5:
            continue

        ax.plot(
            mac[mask],
            vel[mask],
            color="0.35",
            linestyle=":",
            linewidth=0.85,
            zorder=1,
        )
        ax.text(
            mac[mask][-1],
            vel[mask][-1],
            f"Re={re_value:.0e}",
            fontsize=8,
            ha="left",
            va="center",
            color="0.25",
        )


def plot_mac_velocity_with_re_isolines(
    df: pd.DataFrame,
    output_path: Path,
    title: str | None = None,
    point_alpha: float = 0.34,
    marker_size: float = 11.0,
) -> None:
    valid = df[["MAC", "Velocity", "Re", "uav_type"]].copy()
    valid["MAC"] = pd.to_numeric(valid["MAC"], errors="coerce")
    valid["Velocity"] = pd.to_numeric(valid["Velocity"], errors="coerce")
    valid["Re"] = pd.to_numeric(valid["Re"], errors="coerce")
    valid = valid.dropna(subset=["MAC", "Velocity", "Re"])
    valid = valid[(valid["MAC"] > 0) & (valid["Velocity"] > 0) & (valid["Re"] > 0)]

    if valid.empty:
        print("[warning] No valid values for MAC-velocity-Re plot")
        return

    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    effective_mu_over_rho = (valid["Velocity"] * valid["MAC"] / valid["Re"]).median()
    re_levels = nice_reynolds_levels(valid["Re"])

    if pd.notna(effective_mu_over_rho) and effective_mu_over_rho > 0 and re_levels:
        add_reynolds_isolines(
            ax,
            mac_min=valid["MAC"].min(),
            mac_max=valid["MAC"].max(),
            vel_min=valid["Velocity"].min(),
            vel_max=valid["Velocity"].max(),
            effective_mu_over_rho=float(effective_mu_over_rho),
            re_levels=re_levels,
        )

    for cls in sorted_uav_classes(valid):
        group = valid[valid["uav_type"] == cls]
        scatter_class_group(
            ax=ax,
            group=group,
            x_col="MAC",
            y_col="Velocity",
            cls=cls,
            marker_size=marker_size,
            point_alpha=point_alpha,
            zorder=3,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Mean aerodynamic chord MAC [m]")
    ax.set_ylabel("Velocity [m/s]")

    if title is not None:
        ax.set_title(title)

    ax.legend(loc="best")
    save_png(fig, output_path)


# =============================================================================
# Distribution and count plots
# =============================================================================


def plot_overall_histogram(
    df: pd.DataFrame,
    column: str,
    xlabel: str,
    output_path: Path,
    bins: int = 35,
    xscale: str = "linear",
    title: str | None = None,
) -> None:
    values = pd.to_numeric(df[column], errors="coerce").dropna()
    if xscale == "log":
        values = values[values > 0]
    if values.empty:
        print(f"[warning] No values for histogram: {column}")
        return

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bins_array = np.geomspace(values.min(), values.max(), bins + 1) if xscale == "log" else bins

    ax.hist(values, bins=bins_array, color="0.72", edgecolor="0.05", linewidth=0.7)

    p05 = values.quantile(0.05)
    p50 = values.quantile(0.50)
    p95 = values.quantile(0.95)

    ax.axvline(p05, color="0.20", linestyle=":", linewidth=1.1)
    ax.axvline(p50, color="0.05", linestyle="-", linewidth=1.3)
    ax.axvline(p95, color="0.20", linestyle=":", linewidth=1.1)

    # Add value labels for the percentile lines
    label_y = 0.96
    ax.annotate(
        f"{p05:.2f}",
        xy=(p05, label_y),
        xycoords=("data", "axes fraction"),
        xytext=(-4, 0),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=9,
        color="0.20",
    )
    ax.annotate(
        f"{p50:.2f}",
        xy=(p50, label_y),
        xycoords=("data", "axes fraction"),
        xytext=(4, 0),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=9,
        color="0.05",
    )
    ax.annotate(
        f"{p95:.2f}",
        xy=(p95, label_y),
        xycoords=("data", "axes fraction"),
        xytext=(4, 0),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=9,
        color="0.20",
    )

    ax.set_xscale(xscale)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of wings")

    if title is not None:
        ax.set_title(title)

    save_png(fig, output_path)


def plot_ecdf_by_class(
    df: pd.DataFrame,
    column: str,
    xlabel: str,
    output_path: Path,
    xscale: str = "linear",
    title: str | None = None,
) -> None:
    valid = df[[column, "uav_type"]].copy()
    valid[column] = pd.to_numeric(valid[column], errors="coerce")
    valid = valid.dropna(subset=[column])
    if xscale == "log":
        valid = valid[valid[column] > 0]
    if valid.empty:
        print(f"[warning] No valid values for ECDF: {column}")
        return

    fig, ax = plt.subplots(figsize=(7.2, 4.4))

    for cls in sorted_uav_classes(valid):
        group = valid.loc[valid["uav_type"] == cls, column].dropna().sort_values()
        if group.empty:
            continue

        y = np.arange(1, len(group) + 1) / len(group)
        style = get_class_style(cls)
        ax.step(
            group,
            y,
            where="post",
            color=style["color"],
            linewidth=1.5,
            label=readable_uav_label(cls),
        )

    ax.set_xscale(xscale)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Empirical cumulative probability")
    ax.set_ylim(0, 1.02)

    if title is not None:
        ax.set_title(title)

    ax.legend(loc="best")
    save_png(fig, output_path)


def plot_quantile_strip_by_class(
    df: pd.DataFrame,
    column: str,
    xlabel: str,
    output_path: Path,
    xscale: str = "linear",
    title: str | None = None,
) -> None:
    valid = df[[column, "uav_type"]].copy()
    valid[column] = pd.to_numeric(valid[column], errors="coerce")
    valid = valid.dropna(subset=[column])
    if xscale == "log":
        valid = valid[valid[column] > 0]
    if valid.empty:
        print(f"[warning] No valid values for quantile strip: {column}")
        return

    rows = []
    for cls in sorted_uav_classes(valid):
        values = valid.loc[valid["uav_type"] == cls, column].dropna()
        if values.empty:
            continue

        rows.append(
            {
                "class": cls,
                "p05": values.quantile(0.05),
                "p25": values.quantile(0.25),
                "p50": values.quantile(0.50),
                "p75": values.quantile(0.75),
                "p95": values.quantile(0.95),
                "count": len(values),
            }
        )

    if not rows:
        print(f"[warning] No valid quantile rows for: {column}")
        return

    qdf = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    y_positions = np.arange(len(qdf))

    for i, row in qdf.iterrows():
        style = get_class_style(row["class"])
        ax.hlines(i, row["p05"], row["p95"], color=style["color"], linewidth=1.1, alpha=0.55)
        ax.hlines(i, row["p25"], row["p75"], color=style["color"], linewidth=4.2, alpha=0.90)
        ax.plot(
            row["p50"],
            i,
            marker=style["marker"],
            color=style["color"],
            markersize=5.2,
            markeredgewidth=0.8,
        )

    labels = [
        f"{readable_uav_label(cls)}\n$n={int(n)}$"
        for cls, n in zip(qdf["class"], qdf["count"])
    ]
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.set_xscale(xscale)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", linestyle=":", linewidth=0.5)
    ax.grid(axis="y", visible=False)

    if title is not None:
        ax.set_title(title)

    save_png(fig, output_path)


def plot_class_count_bar(df: pd.DataFrame, output_path: Path, title: str | None = None) -> None:
    summary = df.groupby("uav_type", dropna=False).size().reset_index(name="wing_count")
    summary["order"] = summary["uav_type"].apply(
        lambda x: UAV_CLASS_ORDER.index(x) if x in UAV_CLASS_ORDER else len(UAV_CLASS_ORDER)
    )
    summary = summary.sort_values(["order", "uav_type"])

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    y = np.arange(len(summary))

    colors = [get_class_style(cls)["color"] for cls in summary["uav_type"]]
    ax.barh(y, summary["wing_count"], color=colors, edgecolor="0.05", linewidth=0.8, alpha=0.80)
    ax.set_yticks(y)
    ax.set_yticklabels([readable_uav_label(v) for v in summary["uav_type"]])
    ax.invert_yaxis()
    ax.set_xlabel("Number of wings")

    if title is not None:
        ax.set_title(title)

    for i, count in enumerate(summary["wing_count"]):
        ax.text(count, i, f" {count}", va="center", ha="left", fontsize=10)

    save_png(fig, output_path)


def plot_flow_type_count_bar(df: pd.DataFrame, output_path: Path, title: str | None = None) -> None:
    summary = df.groupby("Flow_Type_clean", dropna=False).size().reset_index(name="wing_count")
    summary["order"] = summary["Flow_Type_clean"].apply(
        lambda x: FLOW_TYPE_ORDER.index(x) if x in FLOW_TYPE_ORDER else len(FLOW_TYPE_ORDER)
    )
    summary = summary.sort_values(["order", "Flow_Type_clean"])
    
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    y = np.arange(len(summary))
    colors = [get_flow_style(cls)["color"] for cls in summary["Flow_Type_clean"]]
    ax.barh(y, 
            summary["wing_count"], 
            color=colors,
            edgecolor="0.05",
            
            linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([readable_flow_label(v) for v in summary["Flow_Type_clean"]])
    ax.invert_yaxis()
    ax.set_xlabel("Number of wings")

    if title is not None:
        ax.set_title(title)

    for i, count in enumerate(summary["wing_count"]):
        ax.text(count, i, f" {count}", va="center", ha="left", fontsize=10)

    save_png(fig, output_path)


# =============================================================================
# Plot orchestration
# =============================================================================


def make_all_plots(
    design_df: pd.DataFrame,
    output_dir: Path,
    bins: int,
    with_titles: bool = False,
    scatter_alpha: float = 0.32,
    scatter_size: float = 12.0,
) -> None:
    # Counts.
    plot_class_count_bar(
        design_df,
        output_path=output_dir / "04_class_count",
        title="Wing count by UAV class" if with_titles else None,
    )
    plot_flow_type_count_bar(
        design_df,
        output_path=output_dir / "04_flow_type_count",
        title="Wing count by flow type" if with_titles else None,
    )

    # Main design-space scatter maps.
    plot_class_scatter(
        design_df,
        x_col="wingspan",
        y_col="Velocity",
        xlabel="Wingspan $b$ [m]",
        ylabel="Velocity [m/s]",
        output_path=output_dir / "04_map_wingspan_velocity_by_class",
        title="Wingspan versus velocity" if with_titles else None,
        point_alpha=scatter_alpha,
        marker_size=scatter_size,
    )

    plot_span_surface_with_ar_isolines(
        design_df,
        output_path=output_dir / "04_map_wingspan_surface_with_ar_isolines",
        title="Wingspan versus wing planform area" if with_titles else None,
        point_alpha=scatter_alpha,
        marker_size=scatter_size,
    )

    plot_mac_velocity_with_re_isolines(
        design_df,
        output_path=output_dir / "04_map_mac_velocity_with_re_isolines",
        title="MAC versus velocity" if with_titles else None,
        point_alpha=scatter_alpha,
        marker_size=scatter_size,
    )

    plot_class_scatter(
        design_df,
        x_col="AR",
        y_col="Re",
        xlabel="Aspect ratio AR [-]",
        ylabel="Reynolds number [-]",
        output_path=output_dir / "04_map_ar_reynolds_by_class",
        title="Aspect ratio versus Reynolds number" if with_titles else None,
        yscale="log",
        point_alpha=scatter_alpha,
        marker_size=scatter_size,
    )
    
    # plot_class_scatter(
    #     design_df,
    #     x_col="mean_sweep_span_weighted",
    #     y_col="AR",
    #     xlabel="Span-weighted mean sweep angle [deg]",
    #     ylabel="Aspect ratio AR [-]",
    #     output_path=output_dir / "04_map_mean_sweep_ar_by_class",
    #     title="Mean sweep versus aspect ratio" if with_titles else None,
    #     point_alpha=max(scatter_alpha, 0.38),
    #     marker_size=scatter_size,
    # )

    plot_class_scatter(
        design_df,
        x_col="wingspan",
        y_col="MAC",
        xlabel="Wingspan $b$ [m]",
        ylabel="Mean aerodynamic chord MAC [m]",
        output_path=output_dir / "04_map_wingspan_mac_by_class",
        title="Wingspan versus MAC" if with_titles else None,
        xscale="log",
        yscale="log",
        point_alpha=scatter_alpha,
        marker_size=scatter_size,
    )

    plot_class_scatter(
        design_df,
        x_col="surface_area",
        y_col="Velocity",
        xlabel="Platform surface area $S$ [m$^2$]",
        ylabel="Velocity [m/s]",
        output_path=output_dir / "04_map_surface_velocity_by_class",
        title="Surface area versus velocity" if with_titles else None,
        xscale="log",
        point_alpha=scatter_alpha,
        marker_size=scatter_size,
    )

    plot_class_scatter(
        design_df,
        x_col="MAC",
        y_col="Re",
        xlabel="Mean aerodynamic chord MAC [m]",
        ylabel="Reynolds number [-]",
        output_path=output_dir / "04_map_mac_reynolds_by_class",
        title="MAC versus Reynolds number" if with_titles else None,
        xscale="log",
        yscale="log",
        point_alpha=scatter_alpha,
        marker_size=scatter_size,
    )

    # Flow-type checks.
    plot_flow_type_scatter(
        design_df,
        x_col="Re",
        y_col="MAC",
        xlabel="Reynolds number [-]",
        ylabel="Mean aerodynamic chord MAC [m]",
        output_path=output_dir / "04_map_re_mac_by_flow_type",
        title="Reynolds number versus MAC by flow type" if with_titles else None,
        xscale="log",
        yscale="log",
        point_alpha=0.42,
        marker_size=14,
    )

    plot_flow_type_scatter(
        design_df,
        x_col="Re",
        y_col="Velocity",
        xlabel="Reynolds number [-]",
        ylabel="Velocity [m/s]",
        output_path=output_dir / "04_map_re_velocity_by_flow_type",
        title="Reynolds number versus velocity by flow type" if with_titles else None,
        xscale="log",
        point_alpha=0.42,
        marker_size=14,
    )

    # Overall histograms.
    hist_metrics = [
        ("wingspan", "Wingspan $b$ [m]", "linear"),
        ("surface_area", "Platform surface area $S$ [m$^2$]", "linear"),
        ("AR", "Aspect ratio AR [-]", "linear"),
        ("Re", "Reynolds number [-]", "log"),
        ("MAC", "Mean aerodynamic chord MAC [m]", "linear"),
        ("Velocity", "Velocity [m/s]", "linear"),
        ("mean_sweep_span_weighted", "Span-weighted mean sweep angle [deg]", "linear"),
        ("mean_twist_span_weighted", "Span-weighted mean twist angle [deg]", "linear"),
        ("mean_dihedral_span_weighted", "Span-weighted mean dihedral angle [deg]", "linear"),
        ("mean_tr_span_weighted", "Span-weighted mean Taper Ratio [-]", "linear"),
        ("taper_ratio", "Taper ratio $c_t/c_r$ [-]", "linear"),
    ]

    for col, xlabel, xscale in hist_metrics:
        if col not in design_df.columns:
            continue
        plot_overall_histogram(
            design_df,
            column=col,
            xlabel=xlabel,
            output_path=output_dir / f"04_hist_{col}",
            bins=bins,
            xscale=xscale,
            title=f"Distribution of {col}" if with_titles else None,
        )

    # ECDFs and quantile strips by class.
    summary_metrics = [
        ("wingspan", "Wingspan $b$ [m]", "linear"),
        ("surface_area", "Platform surface area $S$ [m$^2$]", "log"),
        ("AR", "Aspect ratio AR [-]", "linear"),
        ("Re", "Reynolds number [-]", "log"),
        ("MAC", "Mean aerodynamic chord MAC [m]", "log"),
        ("Velocity", "Velocity [m/s]", "linear"),
        ("mean_sweep_span_weighted", "Span-weighted mean sweep angle [deg]", "linear"),
        ("mean_twist_span_weighted", "Span-weighted mean twist angle [deg]", "linear"),
        ("mean_dihedral_span_weighted", "Span-weighted mean dihedral angle [deg]", "linear"),
        ("mean_tr_span_weighted", "Span-weighted mean taper ratio [-]", "linear"),
    ]

    for col, xlabel, xscale in summary_metrics:
        plot_ecdf_by_class(
            design_df,
            column=col,
            xlabel=xlabel,
            output_path=output_dir / f"04_ecdf_{col}_by_class",
            xscale=xscale,
            title=f"ECDF of {col} by class" if with_titles else None,
        )
        plot_quantile_strip_by_class(
            design_df,
            column=col,
            xlabel=xlabel,
            output_path=output_dir / f"04_quantile_strip_{col}_by_class",
            xscale=xscale,
            title=f"{col} by UAV class" if with_titles else None,
        )


# =============================================================================
# Command line interface
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate scatter-only UAV design-space plots directly from the two "
            "WING_DataFrame XLSX files. No CFD result, AoA, convergence, or field "
            "data are required."
        )
    )

    parser.add_argument(
        "--efrem-xlsx",
        type=str,
        default=DEFAULT_EFREM_XLSX,
        help="Path to WING_DataFrame_Efrem.xlsx. Expected wings 1-5000.",
    )
    parser.add_argument(
        "--pliakos-xlsx",
        type=str,
        default=DEFAULT_PLIAKOS_XLSX,
        help="Path to WING_DataFrame_Pliakos.xlsx. Expected wings 5001-10000.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where PNG plots and CSV summaries will be written.",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=35,
        help="Number of bins for overall histograms.",
    )
    parser.add_argument(
        "--only-complete-design-rows",
        action="store_true",
        help=(
            "Use only wings with complete wingspan, surface, AR, Re, MAC, "
            "velocity and mean sweep."
        ),
    )
    parser.add_argument(
        "--with-titles",
        action="store_true",
        help="Add titles to figures. By default, titles are omitted for manuscript-style figures.",
    )
    parser.add_argument(
        "--scatter-alpha",
        type=float,
        default=0.32,
        help="Alpha value for class scatter points.",
    )
    parser.add_argument(
        "--scatter-size",
        type=float,
        default=12.0,
        help="Marker size for class scatter points.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()

    efrem_xlsx = Path(args.efrem_xlsx)
    pliakos_xlsx = Path(args.pliakos_xlsx)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = read_wing_xlsx_files(efrem_xlsx=efrem_xlsx, pliakos_xlsx=pliakos_xlsx)
    design_df = build_design_dataframe_from_xlsx(raw_df)

    unknown_mask = design_df["uav_type"].eq("UNKNOWN")
    if unknown_mask.any():
        unknown_raw = (
            design_df.loc[unknown_mask, "uav_type_raw"]
            .fillna("<missing>")
            .astype(str)
            .value_counts()
        )
        print("\n[warning] Unmapped UAV class labels were found:")
        print(unknown_raw.to_string())
        print(
            "These rows are retained as 'Unknown / unmapped'. See "
            "04_design_space_uav_class_mapping_audit.csv."
        )

    design_df.to_csv(output_dir / "04_design_space_table_from_xlsx.csv", index=False)

    if args.only_complete_design_rows:
        plot_df = design_df[design_df["has_complete_design_metrics"]].copy()
    else:
        plot_df = design_df.copy()

    save_stats(design_df=plot_df, output_dir=output_dir)

    make_all_plots(
        design_df=plot_df,
        output_dir=output_dir,
        bins=args.bins,
        with_titles=args.with_titles,
        scatter_alpha=args.scatter_alpha,
        scatter_size=args.scatter_size,
    )

    print(f"Script revision: {SCRIPT_REVISION}")
    print(
        "Published span-area curves: "
        "Verstraete et al. (solid) and Agez (dotted)"
    )

    print("\n" + "=" * 80)
    print("05 DESIGN-SPACE PLOTS FROM XLSX — SCATTER ONLY")
    print("=" * 80)

    print(f"\nEfrem XLSX:   {efrem_xlsx}")
    print(f"Pliakos XLSX: {pliakos_xlsx}")
    print(f"\nRaw rows read: {len(raw_df)}")
    print(f"Design rows written: {len(design_df)}")
    print(f"Rows used for plotting: {len(plot_df)}")

    if "has_complete_design_metrics" in design_df.columns:
        print(
            "Wings with complete key design metrics: "
            f"{int(design_df['has_complete_design_metrics'].sum())}"
        )

    print(
        "Rows with invalid section span, where span_2 - span_1 < 0: "
        f"{int(design_df['invalid_section_span'].sum())}"
    )

    print("\nUAV class summary:")
    print(
        plot_df.groupby("uav_type", dropna=False)
        .size()
        .reset_index(name="wing_count")
        .assign(uav_type=lambda d: d["uav_type"].apply(readable_uav_label))
        .to_string(index=False)
    )

    print("\nFlow type summary:")
    print(
        plot_df.groupby("Flow_Type_clean", dropna=False)
        .size()
        .reset_index(name="wing_count")
        .assign(Flow_Type_clean=lambda d: d["Flow_Type_clean"].apply(readable_flow_label))
        .to_string(index=False)
    )

    print("\nSaved outputs in:")
    print(f"  {output_dir}")

    print("\nMain recommended manuscript figures:")
    print("  04_map_wingspan_velocity_by_class.png")
    print("  04_map_wingspan_surface_with_ar_isolines.png")
    print("  04_map_mac_velocity_with_re_isolines.png")
    print("  04_map_ar_reynolds_by_class.png")
    print("  04_quantile_strip_wingspan_by_class.png")
    print("  04_quantile_strip_surface_area_by_class.png")
    print("  04_quantile_strip_AR_by_class.png")
    print("  04_quantile_strip_Re_by_class.png")


if __name__ == "__main__":
    main()
