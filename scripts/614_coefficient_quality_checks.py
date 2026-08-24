from __future__ import annotations

from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# FILTER SETTINGS
# =============================================================================

MEAN_YPLUS_LIMIT = 1.0

LOWER_HARD_CL_LIMIT = -2.0
UPPER_HARD_CL_LIMIT = 3.0

LOWER_HARD_CD_LIMIT = -0.005
UPPER_HARD_CD_LIMIT = 1.0

IQR_K = 3.0
MIN_IQR_GROUP_SIZE = 20

IQR_COLUMNS = ["CL", "CD", "Cm_c4"]


# =============================================================================
# PLOT SETTINGS
# =============================================================================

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

def str_to_bool_series(series: pd.Series) -> pd.Series:
    """Convert common text/numeric boolean representations to bool."""
    if series.dtype == bool:
        return series.fillna(False)

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(
            {
                "true": True,
                "false": False,
                "1": True,
                "0": False,
                "yes": True,
                "no": False,
                "y": True,
                "n": False,
                "converged": True,
            }
        )
        .fillna(False)
        .astype(bool)
    )


def prepare_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Prepare the columns required for the coefficient-quality diagnostics."""
    df = raw_df.copy()

    numeric_columns = [
        "AoA",
        "CL",
        "CD",
        "Cm_c4",
        "mean_y_plus",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["Wing_ID"] = pd.to_numeric(df["Wing_ID"], errors="coerce")

    df["has_required_targets"] = (
        df[["CL", "CD", "Cm_c4"]]
        .notna()
        .all(axis=1)
    )

    df["converged"] = str_to_bool_series(df["ConvergedAoAFlag"])

    df["mean_yplus_compliant"] = (
        df["mean_y_plus"] <= MEAN_YPLUS_LIMIT
    )

    return df


def add_hard_outlier_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the hard coefficient limits used in the filtering script.

    Hard outlier:
    - CL < -2 or CL > 3
    - CD < -0.005 or CD > 1

    Cm_c4 has no hard threshold.
    """
    flagged = df.copy()

    flagged["outlier_hard_CL"] = (
        (flagged["CL"] < LOWER_HARD_CL_LIMIT)
        | (flagged["CL"] > UPPER_HARD_CL_LIMIT)
    )

    flagged["outlier_hard_CD"] = (
        (flagged["CD"] < LOWER_HARD_CD_LIMIT)
        | (flagged["CD"] > UPPER_HARD_CD_LIMIT)
    )

    flagged["outlier_hard"] = (
        flagged["outlier_hard_CL"]
        | flagged["outlier_hard_CD"]
    )

    return flagged


def add_iqr_outlier_flags(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate and apply conservative per-AoA 3-IQR filters.

    The IQR limits are calculated independently at each AoA using the supplied
    population. A coefficient is screened only when at least 20 valid values
    are available and the calculated IQR is finite and greater than zero.
    """
    flagged = df.copy()

    component_flags = [
        f"outlier_iqr_{column}"
        for column in IQR_COLUMNS
    ]

    for flag_column in component_flags:
        flagged[flag_column] = False

    threshold_rows = []

    for aoa, group in flagged.groupby("AoA", dropna=False, sort=True):
        threshold_row = {
            "AoA": aoa,
            "group_rows": int(len(group)),
            "minimum_group_size": int(MIN_IQR_GROUP_SIZE),
            "iqr_k": float(IQR_K),
        }

        any_rule_applied = False

        for column in IQR_COLUMNS:
            values = pd.to_numeric(
                group[column],
                errors="coerce",
            )
            valid_values = values.dropna()
            valid_count = int(len(valid_values))

            threshold_row[f"{column}_valid_rows"] = valid_count
            threshold_row[f"{column}_q1"] = math.nan
            threshold_row[f"{column}_q3"] = math.nan
            threshold_row[f"{column}_iqr"] = math.nan
            threshold_row[f"{column}_lower_limit"] = math.nan
            threshold_row[f"{column}_upper_limit"] = math.nan
            threshold_row[f"{column}_iqr_applied"] = False

            if pd.isna(aoa) or valid_count < MIN_IQR_GROUP_SIZE:
                continue

            q1 = float(valid_values.quantile(0.25))
            q3 = float(valid_values.quantile(0.75))
            iqr = q3 - q1

            if not np.isfinite(iqr) or iqr <= 0.0:
                continue

            lower = q1 - IQR_K * iqr
            upper = q3 + IQR_K * iqr

            threshold_row[f"{column}_q1"] = q1
            threshold_row[f"{column}_q3"] = q3
            threshold_row[f"{column}_iqr"] = iqr
            threshold_row[f"{column}_lower_limit"] = lower
            threshold_row[f"{column}_upper_limit"] = upper
            threshold_row[f"{column}_iqr_applied"] = True

            any_rule_applied = True

            column_flag = (
                (values < lower)
                | (values > upper)
            )

            flagged.loc[
                group.index,
                f"outlier_iqr_{column}",
            ] = column_flag.fillna(False)

        threshold_row["any_iqr_rule_applied"] = any_rule_applied
        threshold_rows.append(threshold_row)

    flagged["outlier_iqr"] = (
        flagged[component_flags]
        .any(axis=1)
    )

    thresholds = (
        pd.DataFrame(threshold_rows)
        .sort_values("AoA", na_position="last")
        .reset_index(drop=True)
    )

    return flagged, thresholds


def build_outlier_summary(
    df: pd.DataFrame,
    population_name: str,
) -> pd.DataFrame:
    """Count hard, IQR, and union outliers within one population."""
    hard = df["outlier_hard"].fillna(False).astype(bool)
    iqr = df["outlier_iqr"].fillna(False).astype(bool)
    union = hard | iqr

    total_rows = len(df)
    total_wings = df["Wing_ID"].nunique()

    rows = []

    for label, flag in [
        ("Hard threshold outliers", hard),
        ("Per-AoA 3-IQR outliers", iqr),
        ("Union of the above", union),
    ]:
        flagged = df.loc[flag]

        cfd_count = int(flag.sum())
        wing_count = int(flagged["Wing_ID"].nunique())

        rows.append(
            {
                "Population": population_name,
                "Diagnostic": label,
                "CFD Count": cfd_count,
                "CFD percentage": (
                    round(100.0 * cfd_count / total_rows, 2)
                    if total_rows
                    else math.nan
                ),
                "Unique wings count": wing_count,
                "Unique wings percentage": (
                    round(100.0 * wing_count / total_wings, 2)
                    if total_wings
                    else math.nan
                ),
            }
        )

    return pd.DataFrame(rows)


def build_outliers_by_aoa(df: pd.DataFrame) -> pd.DataFrame:
    """Build hard-only, IQR-only, and joint outlier counts at each AoA."""
    rows = []

    for aoa, group in df.groupby("AoA", dropna=False, sort=True):
        hard = group["outlier_hard"].fillna(False).astype(bool)
        iqr = group["outlier_iqr"].fillna(False).astype(bool)

        hard_only = hard & ~iqr
        iqr_only = iqr & ~hard
        both = hard & iqr
        union = hard | iqr

        rows.append(
            {
                "AoA": aoa,
                "hard_only": int(hard_only.sum()),
                "iqr_only": int(iqr_only.sum()),
                "hard_and_iqr": int(both.sum()),
                "total_outliers": int(union.sum()),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("AoA", na_position="last")
        .reset_index(drop=True)
    )


def build_hard_combinations_by_aoa(df: pd.DataFrame) -> pd.DataFrame:
    """Build mutually exclusive CL/CD hard-outlier combinations at each AoA."""
    rows = []

    for aoa, group in df.groupby("AoA", dropna=False, sort=True):
        cl = group["outlier_hard_CL"].fillna(False).astype(bool)
        cd = group["outlier_hard_CD"].fillna(False).astype(bool)

        cl_only = cl & ~cd
        cd_only = ~cl & cd
        cl_and_cd = cl & cd
        union = cl | cd

        rows.append(
            {
                "AoA": aoa,
                "CL_only": int(cl_only.sum()),
                "CD_only": int(cd_only.sum()),
                "CL_and_CD": int(cl_and_cd.sum()),
                "hard_union_outliers": int(union.sum()),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("AoA", na_position="last")
        .reset_index(drop=True)
    )


def save_figure(fig, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_coefficient_outliers_by_aoa(
    summary: pd.DataFrame,
    population_label: str,
    output_path: Path,
) -> None:
    """Plot hard-only, IQR-only, and jointly flagged rows by AoA."""
    df = summary.dropna(subset=["AoA"]).copy()

    if df.empty:
        return

    x = df["AoA"].to_numpy(dtype=float)
    hard_only = df["hard_only"].to_numpy(dtype=float)
    iqr_only = df["iqr_only"].to_numpy(dtype=float)
    both = df["hard_and_iqr"].to_numpy(dtype=float)
    totals = df["total_outliers"].to_numpy(dtype=float)

    n_hard_only = int(hard_only.sum())
    n_iqr_only = int(iqr_only.sum())
    n_both = int(both.sum())

    if len(x) > 1:
        spacing = np.diff(np.sort(np.unique(x)))
        spacing = spacing[spacing > 0]
        width = (
            0.72 * float(spacing.min())
            if len(spacing)
            else 0.72
        )
    else:
        width = 0.72

    fig, ax = plt.subplots(figsize=(8.4, 4.6))

    ax.bar(
        x,
        hard_only,
        width=width,
        color="0.45",
        edgecolor="0.10",
        linewidth=0.7,
        label=f"Hard threshold only - {n_hard_only} rows",
    )

    ax.bar(
        x,
        iqr_only,
        width=width,
        bottom=hard_only,
        color="0.75",
        edgecolor="0.10",
        linewidth=0.7,
        label=f"Per-AoA 3-IQR only - {n_iqr_only} rows",
    )

    ax.bar(
        x,
        both,
        width=width,
        bottom=hard_only + iqr_only,
        color="0.92",
        edgecolor="0.10",
        linewidth=0.7,
        hatch="///",
        label=f"Flagged by both - {n_both} rows",
    )

    ymax = max(float(totals.max()), 1.0)

    for aoa, total in zip(x, totals):
        if total <= 0:
            continue

        ax.text(
            aoa,
            total + 0.015 * ymax,
            f"{int(total)}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_ylim(0.0, ymax * 1.14)
    ax.set_xlabel("Angle of Attack [deg]")
    ax.set_ylabel("Number of coefficient-outlier CFD rows")
    ax.set_title(
        f"Coefficient outliers by AoA - {population_label}"
    )
    ax.legend(loc="best")
    ax.grid(axis="y")

    save_figure(fig, output_path)


def plot_hard_outlier_combinations_by_aoa(
    summary: pd.DataFrame,
    population_label: str,
    output_path: Path,
) -> None:
    """Plot CL-only, CD-only, and joint hard-threshold violations by AoA."""
    df = summary.dropna(subset=["AoA"]).copy()

    if df.empty:
        return

    x = df["AoA"].to_numpy(dtype=float)

    cl_only = df["CL_only"].to_numpy(dtype=float)
    cd_only = df["CD_only"].to_numpy(dtype=float)
    cl_and_cd = df["CL_and_CD"].to_numpy(dtype=float)
    totals = df["hard_union_outliers"].to_numpy(dtype=float)

    n_cl_only = int(cl_only.sum())
    n_cd_only = int(cd_only.sum())
    n_both = int(cl_and_cd.sum())

    if len(x) > 1:
        spacing = np.diff(np.sort(np.unique(x)))
        spacing = spacing[spacing > 0]
        width = (
            0.72 * float(spacing.min())
            if len(spacing)
            else 0.72
        )
    else:
        width = 0.72

    fig, ax = plt.subplots(figsize=(8.4, 4.6))

    ax.bar(
        x,
        cl_only,
        width=width,
        color="0.35",
        edgecolor="0.10",
        linewidth=0.7,
        label=rf"$C_L$ only, n={n_cl_only}",
    )

    ax.bar(
        x,
        cd_only,
        width=width,
        bottom=cl_only,
        color="0.65",
        edgecolor="0.10",
        linewidth=0.7,
        label=rf"$C_D$ only, n={n_cd_only}",
    )

    ax.bar(
        x,
        cl_and_cd,
        width=width,
        bottom=cl_only + cd_only,
        color="0.88",
        edgecolor="0.10",
        linewidth=0.7,
        hatch="///",
        label=rf"$C_L+C_D$, n={n_both}",
    )

    ymax = max(float(totals.max()), 1.0)

    for aoa, total in zip(x, totals):
        if total <= 0:
            continue

        ax.text(
            aoa,
            total + 0.015 * ymax,
            f"{int(total)}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_ylim(0.0, ymax * 1.18)
    ax.set_xlabel("Angle of Attack [deg]")
    ax.set_ylabel("Number of hard-outlier CFD rows")
    ax.set_title(
        f"Hard coefficient-outlier combinations by AoA - {population_label}"
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=3,
    )

    ax.grid(axis="y")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    
    CSV_PATH = Path("./data/5572_processed_database.csv")    # This is not available in the public release.
    OUTPUT_DIR = Path("./figures_tables/chapter_614")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    configure_matplotlib()
    
    raw_df = pd.read_csv(CSV_PATH)
    df = prepare_dataframe(raw_df)

    # -------------------------------------------------------------------------
    # Population 1:
    # Processed aerodynamic rows before convergence and y+ filtering.
    # -------------------------------------------------------------------------
    
    processed_population = (
        df[df["has_required_targets"]]
        .copy()
        .reset_index(drop=True)
    )

    processed_population = add_hard_outlier_flags(
        processed_population
    )

    processed_population, processed_iqr_thresholds = (
        add_iqr_outlier_flags(processed_population)
    )

    # -------------------------------------------------------------------------
    # Population 2:
    # Required targets + converged + mean-y+ compliant.
    # -------------------------------------------------------------------------

    filtered_population = (
        df[
            df["has_required_targets"]
            & df["converged"]
            & df["mean_yplus_compliant"]
        ]
        .copy()
        .reset_index(drop=True)
    )

    filtered_population = add_hard_outlier_flags(
        filtered_population
    )

    filtered_population, filtered_iqr_thresholds = (
        add_iqr_outlier_flags(filtered_population)
    )

    # -------------------------------------------------------------------------
    # Tables
    # -------------------------------------------------------------------------

    processed_summary = build_outlier_summary(
        processed_population,
        population_name="Processed cases before convergence and y+ filtering",
    )

    filtered_summary = build_outlier_summary(
        filtered_population,
        population_name="Converged and mean-y+ compliant cases",
    )

    processed_summary.to_csv(
        OUTPUT_DIR / "614_coefficient_outlier_summary_in_processed.csv",
        index=False,
    )

    filtered_summary.to_csv(
        OUTPUT_DIR / "614_coefficient_outlier_summary_in_filtered.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Figure data
    # -------------------------------------------------------------------------

    processed_outliers_by_aoa = build_outliers_by_aoa(
        processed_population
    )

    filtered_outliers_by_aoa = build_outliers_by_aoa(
        filtered_population
    )

    processed_hard_combinations = build_hard_combinations_by_aoa(
        processed_population
    )

    filtered_hard_combinations = build_hard_combinations_by_aoa(
        filtered_population
    )

    # -------------------------------------------------------------------------
    # Figures - processed population
    # -------------------------------------------------------------------------

    plot_coefficient_outliers_by_aoa(
        processed_outliers_by_aoa,
        population_label="processed population",
        output_path=(
            OUTPUT_DIR
            / "614_coefficient_outliers_by_aoa_in_processed.png"
        ),
    )

    plot_hard_outlier_combinations_by_aoa(
        processed_hard_combinations,
        population_label="processed population",
        output_path=(
            OUTPUT_DIR
            / "614_hard_outlier_combinations_by_aoa_in_processed.png"
        ),
    )

    # -------------------------------------------------------------------------
    # Figures - converged + mean-y+ compliant population
    # -------------------------------------------------------------------------

    plot_coefficient_outliers_by_aoa(
        filtered_outliers_by_aoa,
        population_label="converged and mean-y+ compliant population",
        output_path=(
            OUTPUT_DIR
            / "614_coefficient_outliers_by_aoa_in_filtered.png"
        ),
    )

    plot_hard_outlier_combinations_by_aoa(
        filtered_hard_combinations,
        population_label="converged and mean-y+ compliant population",
        output_path=(
            OUTPUT_DIR
            / "614_hard_outlier_combinations_by_aoa_in_filtered.png"
        ),
    )

    print(f"Input CSV: {CSV_PATH}")
    print(f"Processed aerodynamic rows: {len(processed_population):,}")
    print(
        "Converged + mean-y+ compliant rows: "
        f"{len(filtered_population):,}"
    )
    print(f"Outputs saved to: {OUTPUT_DIR}")