from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# User paths - edit only these if your folder names change
# =============================================================================

EFREM_XLSX = Path("./data/WING_DataFrame_Efrem.xlsx")
PLIAKOS_XLSX = Path("./data/WING_DataFrame_Pliakos.xlsx")
REGISTRY_CSV = Path("./data/dataset_registry_merged/03_canonical_cases_parsed.csv")

OUTPUT_DIR = Path("./data/dataset_registry_merged/design_space_histograms_initial_vs_processed")

BINS = 35
USE_DENSITY = True
WITH_TITLES = False

UNPROCESSED_STATUSES = {"unprocessed"}
SKIPPED_STATUS = "skipped"


# =============================================================================
# Plot styling
# =============================================================================

def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.linestyle": ":",
            "grid.linewidth": 0.5,
            "grid.color": "0.85",
            "axes.edgecolor": "0.25",
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )


# =============================================================================
# Utilities
# =============================================================================

def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def clean_uav_type(value) -> str:
    if pd.isna(value):
        return "UNKNOWN"

    text = str(value).strip().upper()
    if not text:
        return "UNKNOWN"

    text = (
        text.replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
        .replace("__", "_")
    )

    if text in {"MICRO", "MINI", "MICRO_MINI", "MICRO_MINI_UAV"}:
        return "MICRO_MINI"
    if text in {"TACTICAL", "TACTICAL_UAV"}:
        return "TACTICAL"
    if text in {"MALE", "HALE", "MALE_HALE", "MALE_HALE_UAV"}:
        return "MALE_HALE"

    return text


def validate_required_columns(df: pd.DataFrame, required_columns: list[str], source_name: str) -> None:
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise KeyError(
            f"Missing required columns in {source_name}: {missing}\n\n"
            f"Available columns:\n{list(df.columns)}"
        )


def make_bin_edges(values: pd.Series, bins: int, log_bins: bool) -> np.ndarray | int:
    values = pd.to_numeric(values, errors="coerce").dropna()

    if log_bins:
        values = values[values > 0]

    if values.empty:
        return bins

    if not log_bins:
        return np.linspace(values.min(), values.max(), bins + 1)

    vmin = values.min()
    vmax = values.max()

    if vmin <= 0 or vmax <= 0 or vmin == vmax:
        return bins

    return np.geomspace(vmin, vmax, bins + 1)


# =============================================================================
# Data loading
# =============================================================================

def read_wing_xlsx_files() -> pd.DataFrame:
    efrem = pd.read_excel(EFREM_XLSX).copy()
    pliakos = pd.read_excel(PLIAKOS_XLSX).copy()

    efrem["source_file"] = EFREM_XLSX.name
    pliakos["source_file"] = PLIAKOS_XLSX.name

    if "wing_id" not in efrem.columns:
        efrem.insert(0, "wing_id", np.arange(1, len(efrem) + 1))

    if "wing_id" not in pliakos.columns:
        pliakos.insert(0, "wing_id", np.arange(5001, 5001 + len(pliakos)))

    raw_df = pd.concat([efrem, pliakos], ignore_index=True)

    raw_df["wing_id"] = pd.to_numeric(raw_df["wing_id"], errors="coerce")
    raw_df = raw_df.dropna(subset=["wing_id"]).copy()
    raw_df["wing_id"] = raw_df["wing_id"].astype(int)

    return raw_df


def read_registry_wing_id_sets() -> tuple[set[int], set[int], set[int]]:
    registry_df = pd.read_csv(REGISTRY_CSV)

    validate_required_columns(
        registry_df,
        required_columns=["wing_id", "folder_status"],
        source_name=str(REGISTRY_CSV),
    )

    registry_df["wing_id"] = pd.to_numeric(registry_df["wing_id"], errors="coerce")
    registry_df = registry_df.dropna(subset=["wing_id"]).copy()
    registry_df["wing_id"] = registry_df["wing_id"].astype(int)

    status = registry_df["folder_status"].astype(str).str.strip().str.lower()

    processed_df = registry_df[~status.isin(UNPROCESSED_STATUSES)].copy()
    skipped_df = registry_df[status == SKIPPED_STATUS].copy()
    unprocessed_df = registry_df[status.isin(UNPROCESSED_STATUSES)].copy()

    return (
        set(processed_df["wing_id"].tolist()),
        set(skipped_df["wing_id"].tolist()),
        set(unprocessed_df["wing_id"].tolist()),
    )


# =============================================================================
# Design-space table
# =============================================================================

def build_design_dataframe_from_xlsx(raw_df: pd.DataFrame) -> pd.DataFrame:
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

    validate_required_columns(raw_df, required_columns, source_name="WING_DataFrame XLSX files")

    df = raw_df.copy()
    out = pd.DataFrame()

    out["wing_id"] = df["wing_id"]
    out["source_file"] = df.get("source_file", "")

    geometry_columns = [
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
    ]

    for col in geometry_columns:
        out[col] = safe_numeric(df[col])

    out["Velocity"] = safe_numeric(df["Velocity"])
    out["Altitude"] = safe_numeric(df["Altitude"])
    out["MAC"] = safe_numeric(df["MAC"])
    out["Re"] = safe_numeric(df["Re"])
    out["uav_type"] = df["uav_type"].apply(clean_uav_type)
    out["Flow_Type"] = df["Flow_Type"]

    out["section_1_span"] = out["span_1"]
    out["section_2_span"] = out["span_2"] - out["span_1"]
    out["invalid_section_span"] = out["section_2_span"] < 0

    valid_sections = (
        (out["section_1_span"] >= 0)
        & (out["section_2_span"] >= 0)
        & (out["span_2"] > 0)
    )

    out["wingspan"] = 2.0 * out["span_2"]

    semi_area = (
        0.5 * (out["chord_1"] + out["chord_2"]) * out["section_1_span"]
        + 0.5 * (out["chord_2"] + out["chord_3"]) * out["section_2_span"]
    )
    out["surface_area"] = np.where(valid_sections, 2.0 * semi_area, np.nan)

    if "AR" in df.columns:
        out["AR"] = safe_numeric(df["AR"])
    else:
        out["AR"] = out["wingspan"] ** 2 / out["surface_area"]

    out["AR_from_geometry"] = out["wingspan"] ** 2 / out["surface_area"]

    span_total = out["span_2"]

    out["mean_sweep_span_weighted"] = np.where(
        valid_sections,
        (
            out["sweep_1"] * out["section_1_span"]
            + out["sweep_2"] * out["section_2_span"]
        ) / span_total,
        np.nan,
    )

    out["mean_twist_span_weighted"] = np.where(
        valid_sections,
        (
            out["twist_1"] * out["section_1_span"]
            + out["twist_2"] * out["section_2_span"]
        ) / span_total,
        np.nan,
    )

    out["mean_dihedral_span_weighted"] = np.where(
        valid_sections,
        (
            out["dihedral_1"] * out["section_1_span"]
            + out["dihedral_2"] * out["section_2_span"]
        ) / span_total,
        np.nan,
    )

    section_1_taper = out["chord_2"] / out["chord_1"]
    section_2_taper = out["chord_3"] / out["chord_2"]

    out["mean_tr_span_weighted"] = np.where(
        valid_sections,
        (
            section_1_taper * out["section_1_span"]
            + section_2_taper * out["section_2_span"]
        ) / span_total,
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
            "mean_tr_span_weighted",
        ]
    ].notna().all(axis=1)

    return out


# =============================================================================
# Metrics and stats
# =============================================================================

def comparison_metrics() -> list[dict]:
    return [
        {"column": "wingspan", "xlabel": "Wingspan $b$ [m]", "log_bins": False, "xscale": "linear"},
        {"column": "surface_area", "xlabel": "Planform surface area $S$ [m$^2$]", "log_bins": False, "xscale": "linear"},
        {"column": "AR", "xlabel": "Aspect ratio AR [-]", "log_bins": False, "xscale": "linear"},
        {"column": "Re", "xlabel": "Reynolds number [-]", "log_bins": False, "xscale": "linear"},
        {"column": "MAC", "xlabel": "MAC [m]", "log_bins": False, "xscale": "linear"},
        {"column": "Velocity", "xlabel": "Velocity [m/s]", "log_bins": False, "xscale": "linear"},
        {"column": "mean_sweep_span_weighted", "xlabel": "Mean sweep [deg]", "log_bins": False, "xscale": "linear"},
        {"column": "mean_twist_span_weighted", "xlabel": "Mean twist [deg]", "log_bins": False, "xscale": "linear"},
        {"column": "mean_dihedral_span_weighted", "xlabel": "Mean dihedral [deg]", "log_bins": False, "xscale": "linear"},
        {"column": "mean_tr_span_weighted", "xlabel": "Mean weighted taper ratio [-]", "log_bins": False, "xscale": "linear"},
    ]


def compute_comparison_stats(initial_df: pd.DataFrame, processed_df: pd.DataFrame, skipped_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for metric in comparison_metrics():
        col = metric["column"]

        for label, df in [
            ("initial_design_space", initial_df),
            ("processed_cases", processed_df),
            ("skipped_cases", skipped_df),
        ]:
            values = pd.to_numeric(df[col], errors="coerce").dropna()

            row = {
                "metric": col,
                "dataset": label,
                "count": len(values),
                "mean": values.mean() if len(values) else np.nan,
                "std": values.std() if len(values) else np.nan,
                "min": values.min() if len(values) else np.nan,
                "p05": values.quantile(0.05) if len(values) else np.nan,
                "p25": values.quantile(0.25) if len(values) else np.nan,
                "median": values.quantile(0.50) if len(values) else np.nan,
                "p75": values.quantile(0.75) if len(values) else np.nan,
                "p95": values.quantile(0.95) if len(values) else np.nan,
                "max": values.max() if len(values) else np.nan,
            }
            rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# Plotting
# =============================================================================

def plot_hist_initial_vs_processed(
    initial_df: pd.DataFrame,
    processed_df: pd.DataFrame,
    skipped_df: pd.DataFrame,
    column: str,
    xlabel: str,
    output_path: Path,
    log_bins: bool = False,
    xscale: str = "linear",
    include_skipped: bool = False,
) -> None:
    initial_values = pd.to_numeric(initial_df[column], errors="coerce").dropna()
    processed_values = pd.to_numeric(processed_df[column], errors="coerce").dropna()
    skipped_values = pd.to_numeric(skipped_df[column], errors="coerce").dropna()

    if log_bins or xscale == "log":
        initial_values = initial_values[initial_values > 0]
        processed_values = processed_values[processed_values > 0]
        skipped_values = skipped_values[skipped_values > 0]

    if initial_values.empty or processed_values.empty:
        print(f"[warning] Missing values for {column}")
        return

    bin_edges = make_bin_edges(initial_values, bins=BINS, log_bins=log_bins)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))

    if USE_DENSITY:
        initial_weights = np.ones(len(initial_values)) / len(initial_values)
        processed_weights = np.ones(len(processed_values)) / len(processed_values)
        skipped_weights = np.ones(len(skipped_values)) / len(skipped_values) if len(skipped_values) else None
        ylabel = "Relative frequency"
    else:
        initial_weights = None
        processed_weights = None
        skipped_weights = None
        ylabel = "Frequency"

    ax.hist(
        initial_values,
        bins=bin_edges,
        weights=initial_weights,
        color="0.78",
        edgecolor="0.20",
        linewidth=0.7,
        alpha=0.85,
        label=f"Initial design space, n={len(initial_values)}",
    )

    ax.hist(
        processed_values,
        bins=bin_edges,
        weights=processed_weights,
        histtype="step",
        color="red",
        linewidth=1.7,
        label=f"Processed cases, n={len(processed_values)}",
    )

    if include_skipped and len(skipped_values) > 0:
        ax.hist(
            skipped_values,
            bins=bin_edges,
            weights=skipped_weights,
            histtype="step",
            color="blue",
            linewidth=1.5,
            label=f"Skipped cases, n={len(skipped_values)}",
        )

    ax.axvline(initial_values.median(), color="0.30", linestyle=":", linewidth=1.1)
    ax.axvline(processed_values.median(), color="red", linestyle="--", linewidth=1.1)
    if include_skipped and len(skipped_values) > 0:
        ax.axvline(skipped_values.median(), color="blue", linestyle="-.", linewidth=1.1)

    ax.set_xscale(xscale)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if WITH_TITLES:
        ax.set_title(f"Initial vs processed distribution: {column}")

    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path.with_suffix(".png"))
    plt.close(fig)


def plot_all_histograms(initial_df: pd.DataFrame, processed_df: pd.DataFrame, skipped_df: pd.DataFrame) -> None:
    for metric in comparison_metrics():
        col = metric["column"]
        include_skipped = col == "mean_sweep_span_weighted"

        plot_hist_initial_vs_processed(
            initial_df=initial_df,
            processed_df=processed_df,
            skipped_df=skipped_df,
            column=col,
            xlabel=metric["xlabel"],
            output_path=OUTPUT_DIR / f"hist_initial_vs_processed_{col}",
            log_bins=metric["log_bins"],
            xscale=metric["xscale"],
            include_skipped=include_skipped,
        )

    compute_comparison_stats(initial_df, processed_df, skipped_df).to_csv(
        OUTPUT_DIR / "hist_initial_vs_processed_stats.csv",
        index=False,
    )


def plot_combined_panel(initial_df: pd.DataFrame, processed_df: pd.DataFrame) -> None:
    panel_metrics = [
        ("MAC", "MAC [m]"),
        ("surface_area", "Planform surface area $S$ [m$^2$]"),
        ("AR", "Aspect ratio AR [-]"),
        ("wingspan", "Wingspan $b$ [m]"),
        ("Re", "Reynolds number [-]"),
        ("mean_tr_span_weighted", "Mean weighted taper ratio [-]"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2))
    axes = axes.ravel()

    for ax, (col, xlabel) in zip(axes, panel_metrics):
        initial_values = pd.to_numeric(initial_df[col], errors="coerce").dropna()
        processed_values = pd.to_numeric(processed_df[col], errors="coerce").dropna()

        if initial_values.empty or processed_values.empty:
            ax.set_visible(False)
            continue

        bin_edges = make_bin_edges(initial_values, bins=BINS, log_bins=False)

        if USE_DENSITY:
            initial_weights = np.ones(len(initial_values)) / len(initial_values)
            processed_weights = np.ones(len(processed_values)) / len(processed_values)
        else:
            initial_weights = None
            processed_weights = None

        ax.hist(
            initial_values,
            bins=bin_edges,
            weights=initial_weights,
            color="0.78",
            edgecolor="0.20",
            linewidth=0.6,
            alpha=0.85,
        )
        ax.hist(
            processed_values,
            bins=bin_edges,
            weights=processed_weights,
            histtype="step",
            color="red",
            linewidth=1.5,
        )

        ax.axvline(initial_values.median(), color="0.30", linestyle=":", linewidth=1.0)
        ax.axvline(processed_values.median(), color="red", linestyle="--", linewidth=1.0)

        ax.set_xlabel(xlabel)
        ax.set_ylabel("Relative frequency" if USE_DENSITY else "Frequency")

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="0.78", edgecolor="0.20", alpha=0.85),
        plt.Line2D([0], [0], color="red", linewidth=1.5),
    ]
    labels = [
        f"Initial design space, n={len(initial_df)}",
        f"Processed cases, n={len(processed_df)}",
    ]

    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig((OUTPUT_DIR / "hist_initial_vs_processed_combined_panel").with_suffix(".png"))
    plt.close(fig)


# =============================================================================
# Main workflow
# =============================================================================

def run_design_space_initial_vs_processed() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    raw_df = read_wing_xlsx_files()
    initial_design_df = build_design_dataframe_from_xlsx(raw_df)

    processed_wing_ids, skipped_wing_ids, unprocessed_wing_ids = read_registry_wing_id_sets()

    initial_design_df["is_processed_case"] = initial_design_df["wing_id"].isin(processed_wing_ids)
    initial_design_df["is_skipped_case"] = initial_design_df["wing_id"].isin(skipped_wing_ids)
    initial_design_df["is_unprocessed_case"] = initial_design_df["wing_id"].isin(unprocessed_wing_ids)

    processed_design_df = initial_design_df[initial_design_df["is_processed_case"]].copy()
    skipped_design_df = initial_design_df[initial_design_df["is_skipped_case"]].copy()

    initial_design_df.to_csv(OUTPUT_DIR / "initial_design_space_table.csv", index=False)
    processed_design_df.to_csv(OUTPUT_DIR / "processed_cases_design_space_table.csv", index=False)
    skipped_design_df.to_csv(OUTPUT_DIR / "skipped_cases_design_space_table.csv", index=False)

    plot_all_histograms(initial_design_df, processed_design_df, skipped_design_df)
    plot_combined_panel(initial_design_df, processed_design_df)

    audit_rows = [
        {"quantity": "initial_design_space_wings", "value": len(initial_design_df)},
        {"quantity": "processed_case_wings_found_in_registry", "value": len(processed_wing_ids)},
        {"quantity": "processed_case_wings_matched_to_xlsx", "value": len(processed_design_df)},
        {"quantity": "processed_case_wings_missing_from_xlsx", "value": len(processed_wing_ids - set(initial_design_df["wing_id"]))},
        {"quantity": "skipped_case_wings_found_in_registry", "value": len(skipped_wing_ids)},
        {"quantity": "skipped_case_wings_matched_to_xlsx", "value": len(skipped_design_df)},
        {"quantity": "skipped_case_wings_missing_from_xlsx", "value": len(skipped_wing_ids - set(initial_design_df["wing_id"]))},
        {"quantity": "unprocessed_case_wings_found_in_registry", "value": len(unprocessed_wing_ids)},
        {"quantity": "initial_wings_not_processed", "value": len(initial_design_df) - len(processed_design_df)},
        {"quantity": "invalid_section_span_count", "value": int(initial_design_df["invalid_section_span"].sum())},
    ]
    pd.DataFrame(audit_rows).to_csv(OUTPUT_DIR / "hist_initial_vs_processed_audit.csv", index=False)

    print("\n" + "=" * 80)
    print("05 DESIGN-SPACE HISTOGRAMS: INITIAL VS PROCESSED")
    print("=" * 80)
    print(f"\nInitial design-space rows: {len(initial_design_df)}")
    print(f"Processed wing IDs in registry: {len(processed_wing_ids)}")
    print(f"Processed wing IDs matched to XLSX: {len(processed_design_df)}")
    print(f"Skipped wing IDs in registry: {len(skipped_wing_ids)}")
    print(f"Skipped wing IDs matched to XLSX: {len(skipped_design_df)}")
    print("\nSaved outputs in:")
    print(f"  {OUTPUT_DIR}")


if __name__ == "__main__":
    run_design_space_initial_vs_processed()