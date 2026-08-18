"""
Patch-style simplified Script 06 template.
This version is focused on the requested change:
use percentile-envelope plots instead of box plots for aerodynamic targets.

The script assumes the same filtered-data logic already discussed:
- start from all AoA rows in 03_canonical_aoa_points.csv
- filter by required targets, convergence, y+ thresholds, and outlier rules
- generate filtered aerodynamic summaries and plots
- generate Chapter 6.4 y+ and Chapter 6.5 coefficient-diagnostic tables

Important filtering interpretation:
- max_y_plus > 2 is reported only as a diagnostic quality flag.
- max_y_plus is NOT used to remove AoA rows.
- z-score filtering is removed; coefficient outliers use hard thresholds and
  conservative per-AoA IQR thresholds only.
- IQR thresholds are calculated independently at each AoA from rows that already
  have the required targets, are converged, and satisfy mean_y_plus <= 1.
- filtering is applied row-by-row at AoA/CFD level; the script never removes a whole wing because one AoA is bad.
"""

from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
DATA_DIR = Path("./data")
INPUT_DIR = DATA_DIR / "dataset_registry_merged"
OUTPUT_DIR = INPUT_DIR / "06_quality_metrics_filtered"
PLOTS_DIR = OUTPUT_DIR / "plots"

AOA_CSV = INPUT_DIR / "03_canonical_aoa_points.csv"

# -----------------------------------------------------------------------------
# Settings
# -----------------------------------------------------------------------------
MEAN_YPLUS_LIMIT = 1.0
MAX_YPLUS_LIMIT = 2.0
LOWER_HARD_CL_LIMIT = -2.0
UPPER_HARD_CL_LIMIT = 3.0
LOWER_HARD_CD_LIMIT = -0.005
UPPER_HARD_CD_LIMIT = 1.0


# Conservative per-AoA IQR filter. The 3.0-IQR rule is less likely than the
# conventional 1.5-IQR rule to remove physically valid aerodynamic tails.
IQR_K = 3.0
MIN_IQR_GROUP_SIZE = 20

TARGET_PLOT_SPECS = [
    ("CL", "C$_L$ [-]", "01_filtered_CL_envelope_by_aoa.png"),
    ("CD", "C$_D$ [-]", "02_filtered_CD_envelope_by_aoa.png"),
    ("Cm_c4", "C$_m$ [-]", "03_filtered_Cm_c4_envelope_by_aoa.png"),
    ("L_over_D", "L/D [-]", "04_filtered_LD_envelope_by_aoa.png"),
]

# -----------------------------------------------------------------------------
# Styling
# -----------------------------------------------------------------------------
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
            "grid.color": "0.78",
            "axes.edgecolor": "0.10",
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )


def save_png(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_csv_and_verify(df: pd.DataFrame, filename: str) -> Path:
    """Save a CSV and fail clearly if it was not created."""
    path = OUTPUT_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

    if not path.is_file():
        raise RuntimeError(f"CSV output was not created: {path.resolve()}")

    return path

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def str_to_bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False})
        .fillna(False)
    )


def safe_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def compute_iqr_flags_by_aoa(
    df: pd.DataFrame,
    cols: list[str],
    k: float,
    min_group_size: int = MIN_IQR_GROUP_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate conservative IQR outlier flags independently at each AoA.

    Parameters
    ----------
    df
        Active coefficient-filter scope. It should already contain only rows
        with the required targets, converged solutions, and acceptable mean y+.
    cols
        Aerodynamic coefficient columns to screen independently.
    k
        Tukey-fence multiplier. This script uses 3.0 for conservative removal.
    min_group_size
        Minimum number of valid rows required at an AoA before an IQR rule is
        applied. Smaller groups are retained and recorded in the audit table.

    Returns
    -------
    flags_df
        Per-row, per-coefficient IQR flags retaining the original dataframe
        indices, plus an ``outlier_iqr`` union flag.
    thresholds_df
        Per-AoA quartiles, IQR limits, sample sizes, and rule-application flags.
    """
    flag_columns = [f"outlier_iqr_{col}" for col in cols]
    flags_df = pd.DataFrame(False, index=df.index, columns=flag_columns, dtype=bool)
    threshold_rows: list[dict] = []

    if df.empty:
        flags_df["outlier_iqr"] = False
        return flags_df, pd.DataFrame()

    for aoa, group in df.groupby("AoA", dropna=False, sort=True):
        threshold_row: dict[str, object] = {
            "AoA": aoa,
            "group_rows": int(len(group)),
            "minimum_group_size": int(min_group_size),
            "iqr_k": float(k),
        }
        any_rule_applied = False

        for col in cols:
            values = pd.to_numeric(group[col], errors="coerce")
            valid_values = values.dropna()
            valid_count = int(len(valid_values))

            threshold_row[f"{col}_valid_rows"] = valid_count
            threshold_row[f"{col}_q1"] = math.nan
            threshold_row[f"{col}_q3"] = math.nan
            threshold_row[f"{col}_iqr"] = math.nan
            threshold_row[f"{col}_lower_limit"] = math.nan
            threshold_row[f"{col}_upper_limit"] = math.nan
            threshold_row[f"{col}_iqr_applied"] = False

            if pd.isna(aoa) or valid_count < min_group_size:
                continue

            q1 = float(valid_values.quantile(0.25))
            q3 = float(valid_values.quantile(0.75))
            iqr = q3 - q1

            # A zero or invalid IQR cannot define a useful statistical fence.
            # Keep these rows and expose the condition in the threshold table.
            if not np.isfinite(iqr) or iqr <= 0.0:
                continue

            lower = q1 - k * iqr
            upper = q3 + k * iqr

            threshold_row[f"{col}_q1"] = q1
            threshold_row[f"{col}_q3"] = q3
            threshold_row[f"{col}_iqr"] = iqr
            threshold_row[f"{col}_lower_limit"] = lower
            threshold_row[f"{col}_upper_limit"] = upper
            threshold_row[f"{col}_iqr_applied"] = True
            any_rule_applied = True

            col_flag = (values < lower) | (values > upper)
            flags_df.loc[group.index, f"outlier_iqr_{col}"] = col_flag.fillna(False)

        threshold_row["any_iqr_rule_applied"] = bool(any_rule_applied)
        threshold_rows.append(threshold_row)

    flags_df["outlier_iqr"] = flags_df[flag_columns].any(axis=1)
    thresholds_df = (
        pd.DataFrame(threshold_rows)
        .sort_values("AoA", na_position="last")
        .reset_index(drop=True)
    )

    return flags_df, thresholds_df

# -----------------------------------------------------------------------------
# Load + filter
# -----------------------------------------------------------------------------
def load_aoa_data() -> pd.DataFrame:
    df = pd.read_csv(AOA_CSV)
    df = safe_numeric(df, ["AoA", "CL", "CD", "Cm_c4", "mean_y_plus", "max_y_plus"])

    if "wing_id" in df.columns:
        df["wing_id"] = pd.to_numeric(df["wing_id"], errors="coerce")

    if "aoa_converged" in df.columns:
        df["aoa_converged_bool"] = str_to_bool_series(df["aoa_converged"])
    elif "Convergence" in df.columns:
        df["aoa_converged_bool"] = str_to_bool_series(df["Convergence"])
    else:
        df["aoa_converged_bool"] = False

    return df


def build_filtered_dataset(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    work = df.copy()

    work["has_required_targets"] = work[["CL", "CD", "Cm_c4"]].notna().all(axis=1)
    work["passes_convergence"] = work["aoa_converged_bool"] == True
    work["passes_mean_yplus"] = work["mean_y_plus"] <= MEAN_YPLUS_LIMIT

    # y+ exceedance flags used in the Chapter 6.4 diagnostic tables.
    # Only the mean-y+ criterion is used for filtering.
    work["mean_yplus_gt_limit_diagnostic"] = work["mean_y_plus"] > MEAN_YPLUS_LIMIT
    work["max_yplus_gt_limit_diagnostic"] = work["max_y_plus"] > MAX_YPLUS_LIMIT
    work["yplus_exceedance_union_diagnostic"] = (
        work["mean_yplus_gt_limit_diagnostic"]
        | work["max_yplus_gt_limit_diagnostic"]
    )

    # max_y_plus is retained as a diagnostic only. It is NOT used for filtering.
    work["passes_max_yplus"] = work["max_y_plus"] <= MAX_YPLUS_LIMIT
    work["passes_yplus"] = work["passes_mean_yplus"]

    # Global hard limits remain independent of AoA. Separate component flags
    # make the filtering auditable in the per-AoA outlier table.
    work["outlier_hard_CL"] = (
        (work["CL"] < LOWER_HARD_CL_LIMIT)
        | (work["CL"] > UPPER_HARD_CL_LIMIT)
    )

    work["outlier_hard_CD"] = (
        (work["CD"] < LOWER_HARD_CD_LIMIT)
        | (work["CD"] > UPPER_HARD_CD_LIMIT)
    )

    # Cm_c4 is deliberately excluded from hard-threshold filtering because
    # the moment-reference calculation is not yet considered sufficiently certain.
    work["outlier_hard"] = (
        work["outlier_hard_CL"]
        | work["outlier_hard_CD"]
    )

    # Calculate IQR thresholds only from rows already eligible on the required
    # target, convergence, and mean-y+ criteria. This prevents failed or poor
    # quality solutions from influencing the quartiles.
    work["iqr_scope_eligible"] = (
        work["has_required_targets"]
        & work["passes_convergence"]
        & work["passes_mean_yplus"]
    )
    iqr_scope = work.loc[work["iqr_scope_eligible"]].copy()

    target_cols = ["CL", "CD", "Cm_c4"]
    iqr_flags_df, iqr_thresholds_df = compute_iqr_flags_by_aoa(
        iqr_scope,
        target_cols,
        k=IQR_K,
        min_group_size=MIN_IQR_GROUP_SIZE,
    )

    iqr_component_columns = [f"outlier_iqr_{col}" for col in target_cols]
    for col in iqr_component_columns + ["outlier_iqr"]:
        work[col] = False

    if not iqr_flags_df.empty:
        work.loc[iqr_flags_df.index, iqr_flags_df.columns] = iqr_flags_df

    # Separate diagnostic IQR flags for the original aerodynamic rows.
    # These flags are used only for the original-row outlier table/plot and do
    # not change which rows are retained in the final filtered dataset.
    original_iqr_scope = work.loc[work["has_required_targets"]].copy()
    original_iqr_flags_df, original_iqr_thresholds_df = compute_iqr_flags_by_aoa(
        original_iqr_scope,
        target_cols,
        k=IQR_K,
        min_group_size=MIN_IQR_GROUP_SIZE,
    )

    for col in iqr_component_columns + ["outlier_iqr"]:
        diagnostic_col = f"{col}_original"
        work[diagnostic_col] = False
        if not original_iqr_flags_df.empty:
            work.loc[
                original_iqr_flags_df.index, diagnostic_col
            ] = original_iqr_flags_df[col]

    if not original_iqr_thresholds_df.empty:
        original_iqr_applied_map = original_iqr_thresholds_df.set_index("AoA")[
            "any_iqr_rule_applied"
        ]
        work["iqr_rule_applied_at_aoa_original"] = (
            work["AoA"].map(original_iqr_applied_map).fillna(False).astype(bool)
        )
    else:
        work["iqr_rule_applied_at_aoa_original"] = False

    # Record whether at least one valid IQR rule existed at each AoA.
    if not iqr_thresholds_df.empty:
        iqr_applied_map = iqr_thresholds_df.set_index("AoA")[
            "any_iqr_rule_applied"
        ]
        work["iqr_rule_applied_at_aoa"] = (
            work["AoA"].map(iqr_applied_map).fillna(False).astype(bool)
        )
    else:
        work["iqr_rule_applied_at_aoa"] = False

    work["coefficient_outlier"] = work[["outlier_hard", "outlier_iqr"]].any(axis=1)

    # Row-wise filtering only: a bad AoA row is removed, but the wing is not removed.
    # Any other valid AoA rows from the same wing remain available for analysis.
    filtered = work[
        work["has_required_targets"]
        & work["passes_convergence"]
        & work["passes_yplus"]
        & (~work["coefficient_outlier"])
    ].copy()

    filtered["L_over_D"] = np.where(filtered["CD"] != 0, filtered["CL"] / filtered["CD"], np.nan)
    filtered = filtered.replace([np.inf, -np.inf], np.nan)

    return work, filtered, iqr_thresholds_df

# -----------------------------------------------------------------------------
# Tables
# -----------------------------------------------------------------------------
def make_filter_audit(work: pd.DataFrame, filtered: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(step: int, quantity: str, subdf: pd.DataFrame, note: str) -> None:
        rows.append(
            {
                "step": step,
                "quantity": quantity,
                "aoa_rows": int(len(subdf)),
                "unique_wings": int(subdf["wing_id"].nunique()) if "wing_id" in subdf.columns else math.nan,
                "percent_of_input_rows": 100.0 * len(subdf) / len(work) if len(work) else math.nan,
                "note": note,
            }
        )

    add(0, "raw_aoa_rows_in_input", work, "All rows in 03_canonical_aoa_points.csv.")
    add(1, "rows_with_required_targets", work[work["has_required_targets"]], "Rows with non-missing CL, CD and Cm_c4.")
    add(2, "rows_with_required_targets_and_converged", work[work["has_required_targets"] & work["passes_convergence"]], "AoA-level convergence filter.")
    add(3, "rows_with_convergence_and_mean_yplus_pass", work[work["has_required_targets"] & work["passes_convergence"] & work["passes_yplus"]], f"mean_y_plus <= {MEAN_YPLUS_LIMIT}. max_y_plus is diagnostic only and is not used for filtering.")
    add(
        4,
        "coefficient_outlier_rows_removed_from_current_subset",
        work[
            work["has_required_targets"]
            & work["passes_convergence"]
            & work["passes_yplus"]
            & work["coefficient_outlier"]
        ],
        (
            "Union of global hard-threshold and conservative per-AoA "
            f"{IQR_K:g}-IQR coefficient filters. IQR thresholds are calculated "
            "only from converged rows satisfying the mean-y+ criterion. "
            "Z-score filtering is not used."
        ),
    )
    add(5, "final_filtered_aerodynamic_rows", filtered, "Rows used for all Script 06 aerodynamic distributions and polar metrics.")
    add(10, "hard_outlier_rows_in_scope", work[work["outlier_hard"]], "Diagnostic count before final filtering.")
    add(
        11,
        "per_aoa_iqr_outlier_rows_in_scope",
        work[work["outlier_iqr"]],
        (
            f"Rows outside the per-AoA {IQR_K:g}-IQR limits in the active "
            "coefficient-filter scope."
        ),
    )
    add(12, "max_yplus_gt_2_rows_diagnostic_not_removed", work[work["max_yplus_gt_limit_diagnostic"]], f"Diagnostic only: max_y_plus > {MAX_YPLUS_LIMIT}. These rows are not removed for this reason.")

    return pd.DataFrame(rows)


def make_yplus_exceedance_table(
    population: pd.DataFrame,
    population_name: str,
) -> pd.DataFrame:
    """Create one of the two Chapter 6.4 y+ exceedance tables.

    Percentages are calculated within the supplied population:
    - for ``all_original_rows``, the denominators are all raw CFD rows and all
      unique wings represented by those rows;
    - for ``converged_rows``, the denominators are only converged CFD rows and
      the unique wings represented by those converged rows.

    Missing y+ values are not counted as exceedances, but they remain in the
    denominator because the manuscript tables refer to the complete population.
    """
    total_cfds = int(len(population))
    total_wings = (
        int(population["wing_id"].nunique())
        if "wing_id" in population.columns
        else 0
    )

    mean_flag = population["mean_yplus_gt_limit_diagnostic"].fillna(False)
    max_flag = population["max_yplus_gt_limit_diagnostic"].fillna(False)
    union_flag = population["yplus_exceedance_union_diagnostic"].fillna(False)

    if population_name == "all_original_rows":
        labels = [
            f"mean_y_plus > {MEAN_YPLUS_LIMIT:g} in original rows",
            f"max_y_plus > {MAX_YPLUS_LIMIT:g} in original rows",
            "Union of the above in original rows",
        ]
    elif population_name == "converged_rows":
        labels = [
            f"mean_y_plus > {MEAN_YPLUS_LIMIT:g} in converged rows",
            f"max_y_plus > {MAX_YPLUS_LIMIT:g} in converged rows",
            "Union of the above in converged rows",
        ]
    else:
        raise ValueError(f"Unknown population_name: {population_name}")

    rows = []
    for label, flag in zip(labels, [mean_flag, max_flag, union_flag]):
        flagged = population.loc[flag]
        cfd_count = int(flag.sum())
        wing_count = (
            int(flagged["wing_id"].nunique())
            if "wing_id" in flagged.columns
            else 0
        )

        rows.append(
            {
                "quantity": label,
                "CFD_count": cfd_count,
                "CFD_percentage": round(100.0 * cfd_count / total_cfds, 2)
                if total_cfds
                else math.nan,
                "unique_wing_count": wing_count,
                "unique_wing_percentage": round(
                    100.0 * wing_count / total_wings, 2
                )
                if total_wings
                else math.nan,
            }
        )

    return pd.DataFrame(rows)


def make_coefficient_outlier_table(
    population: pd.DataFrame,
    population_name: str,
) -> pd.DataFrame:
    """Create a Chapter 6.5 coefficient-outlier diagnostic table.

    The three rows are evaluated on exactly the same supplied population, so
    the union count is always greater than or equal to either individual count.

    Percentage denominators are population-specific:
    - ``original_rows``: all original CFD rows and all wings represented there;
    - ``filtered_scope``: rows that have the required targets, converged, and
      satisfy the mean-y+ criterion, together with the wings represented by
      those rows.

    This function is diagnostic only. The active coefficient filtering remains
    the union of the hard-threshold and IQR flags.
    """
    total_cfds = int(len(population))
    total_wings = (
        int(population["wing_id"].nunique())
        if "wing_id" in population.columns
        else 0
    )

    hard_flag = population["outlier_hard"].fillna(False).astype(bool)
    iqr_flag = population["outlier_iqr"].fillna(False).astype(bool)
    union_flag = hard_flag | iqr_flag

    if population_name == "original_rows":
        labels = [
            "Hard threshold outliers in original rows",
            "Per-AoA IQR outliers in the active eligible scope",
            "Union of hard outliers and active-scope per-AoA IQR outliers",
        ]
    elif population_name == "filtered_scope":
        labels = [
            "Hard threshold outliers in converged and mean-y+ filtered rows",
            f"Per-AoA {IQR_K:g}-IQR outliers in converged and mean-y+ filtered rows",
            "Union of the above in converged and mean-y+ filtered rows",
        ]
    else:
        raise ValueError(f"Unknown population_name: {population_name}")

    rows = []
    for label, flag in zip(labels, [hard_flag, iqr_flag, union_flag]):
        flagged = population.loc[flag]
        cfd_count = int(flag.sum())
        wing_count = (
            int(flagged["wing_id"].nunique())
            if "wing_id" in flagged.columns
            else 0
        )

        rows.append(
            {
                "diagnostic": label,
                "CFD_count": cfd_count,
                "CFD_percentage": (
                    round(100.0 * cfd_count / total_cfds, 2)
                    if total_cfds
                    else math.nan
                ),
                "unique_wing_count": wing_count,
                "unique_wing_percentage": (
                    round(100.0 * wing_count / total_wings, 2)
                    if total_wings
                    else math.nan
                ),
                "population_CFD_count": total_cfds,
                "population_unique_wing_count": total_wings,
            }
        )

    return pd.DataFrame(rows)


def make_outliers_by_aoa_table(work: pd.DataFrame) -> pd.DataFrame:
    """Summarize coefficient outliers at each AoA in the original rows.

    The population contains all original rows with non-missing CL, CD and Cm_c4,
    before convergence and mean-y+ filtering. The IQR flags used here are a
    diagnostic original-row calculation and do not alter the active filter.
    """
    required_columns = {
        "AoA",
        "wing_id",
        "has_required_targets",
        "outlier_hard",
        "outlier_iqr_original",
        "iqr_rule_applied_at_aoa_original",
    }
    if not required_columns.issubset(work.columns):
        return pd.DataFrame()

    scope = work.loc[work["has_required_targets"]].copy()
    if scope.empty:
        return pd.DataFrame()

    rows: list[dict] = []
    for aoa, group in scope.groupby("AoA", dropna=False, sort=True):
        hard = group["outlier_hard"].fillna(False).astype(bool)
        iqr = group["outlier_iqr_original"].fillna(False).astype(bool)
        union = hard | iqr

        hard_only = hard & ~iqr
        iqr_only = iqr & ~hard
        both = hard & iqr

        row = {
            "AoA": aoa,
            "original_rows": int(len(group)),
            "original_unique_wings": int(group["wing_id"].nunique()),
            "iqr_rule_applied": bool(
                group["iqr_rule_applied_at_aoa_original"].fillna(False).any()
            ),
            "hard_CL_outliers": int(group["outlier_hard_CL"].fillna(False).sum()),
            "hard_CD_outliers": int(group["outlier_hard_CD"].fillna(False).sum()),
            "hard_union_outliers": int(hard.sum()),
            "iqr_CL_outliers": int(
                group["outlier_iqr_CL_original"].fillna(False).sum()
            ),
            "iqr_CD_outliers": int(
                group["outlier_iqr_CD_original"].fillna(False).sum()
            ),
            "iqr_union_outliers": int(iqr.sum()),
            "hard_only_outliers": int(hard_only.sum()),
            "iqr_only_outliers": int(iqr_only.sum()),
            "hard_and_iqr_outliers": int(both.sum()),
            "total_coefficient_outliers": int(union.sum()),
            "unique_wings_with_any_outlier": int(
                group.loc[union, "wing_id"].nunique()
            ),
            "rows_retained_after_coefficient_filter": int((~union).sum()),
        }
        row["coefficient_outlier_percentage"] = (
            100.0 * row["total_coefficient_outliers"] / row["original_rows"]
            if row["original_rows"]
            else math.nan
        )
        rows.append(row)

    return (
        pd.DataFrame(rows)
        .sort_values("AoA", na_position="last")
        .reset_index(drop=True)
    )



def make_hard_outlier_combinations_by_aoa(
    work: pd.DataFrame,
) -> pd.DataFrame:
    """
    Count mutually exclusive CL/CD hard-outlier combinations at each AoA.

    The population contains all original rows with valid CL and CD values,
    before convergence, mean-y+ and coefficient-outlier filtering.

    Cm_c4 is excluded from hard-threshold filtering.
    """
    required_columns = {
        "AoA",
        "wing_id",
        "iqr_scope_eligible",
        "outlier_hard_CL",
        "outlier_hard_CD",
    }

    if not required_columns.issubset(work.columns):
        return pd.DataFrame()

    # Original aerodynamic rows before convergence and y+ filtering.
    # Valid CL and CD are required because these are the coefficients
    # used by the hard-threshold classification.
    scope = work.loc[
        work[["CL", "CD"]].notna().all(axis=1)
    ].copy()

    if scope.empty:
        return pd.DataFrame()

    rows = []

    for aoa, group in scope.groupby(
        "AoA",
        dropna=False,
        sort=True,
    ):
        cl = (
            group["outlier_hard_CL"]
            .fillna(False)
            .astype(bool)
        )

        cd = (
            group["outlier_hard_CD"]
            .fillna(False)
            .astype(bool)
        )

        # Three mutually exclusive combinations.
        cl_only = cl & ~cd
        cd_only = ~cl & cd
        cl_and_cd = cl & cd

        hard_union = cl | cd

        row = {
            "AoA": aoa,
            "eligible_rows": int(len(group)),
            "eligible_unique_wings": int(
                group["wing_id"].nunique()
            ),

            "CL_only": int(cl_only.sum()),
            "CD_only": int(cd_only.sum()),
            "CL_and_CD": int(cl_and_cd.sum()),

            "hard_union_outliers": int(hard_union.sum()),
            "unique_wings_with_hard_outlier": int(
                group.loc[hard_union, "wing_id"].nunique()
            ),
            "rows_retained_by_hard_limits": int(
                (~hard_union).sum()
            ),
        }

        row["hard_outlier_percentage"] = (
            100.0
            * row["hard_union_outliers"]
            / row["eligible_rows"]
            if row["eligible_rows"]
            else math.nan
        )

        combination_sum = (
            row["CL_only"]
            + row["CD_only"]
            + row["CL_and_CD"]
        )

        if combination_sum != row["hard_union_outliers"]:
            raise RuntimeError(
                "Hard-outlier combination count mismatch "
                f"at AoA={aoa}: "
                f"{combination_sum} != "
                f"{row['hard_union_outliers']}"
            )

        rows.append(row)

    return (
        pd.DataFrame(rows)
        .sort_values("AoA", na_position="last")
        .reset_index(drop=True)
    )
    





def make_aoa_aerodynamic_summary(filtered: pd.DataFrame) -> pd.DataFrame:
    if filtered.empty:
        return pd.DataFrame()

    def q(s: pd.Series, p: float):
        s = pd.to_numeric(s, errors="coerce").dropna()
        if s.empty:
            return math.nan
        return float(s.quantile(p))

    rows = []
    for aoa, group in filtered.groupby("AoA"):
        row = {"AoA": aoa, "count": len(group), "unique_wings": group["wing_id"].nunique()}
        for col in ["CL", "CD", "Cm_c4", "L_over_D"]:
            vals = pd.to_numeric(group[col], errors="coerce").dropna()
            row[f"{col}_mean"] = vals.mean() if not vals.empty else math.nan
            row[f"{col}_std"] = vals.std() if len(vals) > 1 else math.nan
            row[f"{col}_p05"] = q(vals, 0.05)
            row[f"{col}_p25"] = q(vals, 0.25)
            row[f"{col}_median"] = q(vals, 0.50)
            row[f"{col}_p75"] = q(vals, 0.75)
            row[f"{col}_p95"] = q(vals, 0.95)
        rows.append(row)

    return pd.DataFrame(rows).sort_values("AoA").reset_index(drop=True)


def make_polar_metrics(filtered: pd.DataFrame) -> pd.DataFrame:
    if filtered.empty:
        return pd.DataFrame()

    rows = []
    for wing_id, group in filtered.groupby("wing_id"):
        g = group.sort_values("AoA").copy()
        if g.empty:
            continue

        row = {"wing_id": wing_id, "n_rows": len(g)}

        idx_clmax = g["CL"].idxmax()
        row["CL_max"] = g.loc[idx_clmax, "CL"]
        row["AoA_at_CL_max"] = g.loc[idx_clmax, "AoA"]

        idx_cdmin = g["CD"].idxmin()
        row["CD_min"] = g.loc[idx_cdmin, "CD"]
        row["AoA_at_CD_min"] = g.loc[idx_cdmin, "AoA"]

        if "L_over_D" in g.columns and g["L_over_D"].notna().any():
            idx_ldmax = g["L_over_D"].idxmax()
            row["L_D_max"] = g.loc[idx_ldmax, "L_over_D"]
            row["AoA_at_L_D_max"] = g.loc[idx_ldmax, "AoA"]
        else:
            row["L_D_max"] = math.nan
            row["AoA_at_L_D_max"] = math.nan

        lin = g[(g["AoA"] >= -2) & (g["AoA"] <= 8)].dropna(subset=["AoA", "CL", "Cm_c4"])
        if len(lin) >= 2:
            cl_coef = np.polyfit(lin["AoA"], lin["CL"], 1)
            row["CL_alpha_per_deg"] = cl_coef[0]
            row["CL_alpha_per_rad"] = cl_coef[0] * (180.0 / np.pi)

            cmcl = lin.dropna(subset=["CL", "Cm_c4"])
            if len(cmcl) >= 2:
                cmcl_coef = np.polyfit(cmcl["CL"], cmcl["Cm_c4"], 1)
                row["dCm_c4_dCL"] = cmcl_coef[0]
            else:
                row["dCm_c4_dCL"] = math.nan
        else:
            row["CL_alpha_per_deg"] = math.nan
            row["CL_alpha_per_rad"] = math.nan
            row["dCm_c4_dCL"] = math.nan

        clmax_idx = int(g["CL"].idxmax())
        post_peak = g[g.index > clmax_idx]
        if not post_peak.empty:
            row["post_peak_CL_drop"] = float(g.loc[clmax_idx, "CL"] - post_peak["CL"].min())
        else:
            row["post_peak_CL_drop"] = 0.0

        rows.append(row)

    return pd.DataFrame(rows).sort_values("wing_id").reset_index(drop=True)



# -----------------------------------------------------------------------------
# Plots
# -----------------------------------------------------------------------------


def plot_outliers_by_aoa(outliers_by_aoa_df: pd.DataFrame) -> None:
    """Plot coefficient outliers at each AoA using the original rows."""
    if outliers_by_aoa_df.empty:
        return

    df = outliers_by_aoa_df.dropna(subset=["AoA"]).sort_values("AoA").copy()
    if df.empty:
        return

    x = pd.to_numeric(df["AoA"], errors="coerce").to_numpy(dtype=float)
    hard_only = pd.to_numeric(
        df["hard_only_outliers"], errors="coerce"
    ).fillna(0).to_numpy(dtype=float)
    iqr_only = pd.to_numeric(
        df["iqr_only_outliers"], errors="coerce"
    ).fillna(0).to_numpy(dtype=float)
    both = pd.to_numeric(
        df["hard_and_iqr_outliers"], errors="coerce"
    ).fillna(0).to_numpy(dtype=float)
    totals = hard_only + iqr_only + both

    if len(x) > 1:
        positive_spacing = np.diff(np.sort(np.unique(x)))
        positive_spacing = positive_spacing[positive_spacing > 0]
        width = 0.72 * float(positive_spacing.min()) if len(positive_spacing) else 0.72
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
        label=f"Hard threshold only - {int(hard_only.sum())} rows",
    )
    ax.bar(
        x,
        iqr_only,
        width=width,
        bottom=hard_only,
        color="0.75",
        edgecolor="0.10",
        linewidth=0.7,
        label=rf"Per-AoA {IQR_K:g}-IQR only - {int(iqr_only.sum())} rows",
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
        label=f"Flagged by both - {int(both.sum())} rows",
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
    ax.set_ylabel("Number of removed CFD rows")
    ax.set_title("Coefficient outliers in original rows at each AoA")
    ax.legend(loc="best")
    ax.grid(axis="y")

    save_png(fig, PLOTS_DIR / "05_coefficient_outlier_rows_by_aoa.png")



def plot_hard_outlier_combinations_by_aoa(
    hard_combinations_df: pd.DataFrame,
) -> None:
    """
    Plot mutually exclusive hard-outlier coefficient combinations
    as stacked bars at each AoA.
    """
    if hard_combinations_df.empty:
        return

    df = (
        hard_combinations_df
        .dropna(subset=["AoA"])
        .sort_values("AoA")
        .copy()
    )

    if df.empty:
        return

    x = pd.to_numeric(
        df["AoA"],
        errors="coerce",
    ).to_numpy(dtype=float)

    category_specs = [
        (
            "CL_only",
            r"$C_L$ only",
            "0.35",
            "",
        ),
        (
            "CD_only",
            r"$C_D$ only",
            "0.65",
            "",
        ),
        (
            "CL_and_CD",
            r"$C_L+C_D$",
            "0.88",
            "///",
        ),
    ]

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

    fig, ax = plt.subplots(figsize=(9.2, 5.0))

    bottom = np.zeros(len(df), dtype=float)

    for column, label, color, hatch in category_specs:
        values = (
            pd.to_numeric(
                df[column],
                errors="coerce",
            )
            .fillna(0)
            .to_numpy(dtype=float)
        )

        total_count = int(values.sum())

        ax.bar(
            x,
            values,
            width=width,
            bottom=bottom,
            color=color,
            edgecolor="0.10",
            linewidth=0.7,
            hatch=hatch,
            label=f"{label}, n={total_count}",
        )

        bottom += values

    totals = (
        pd.to_numeric(
            df["hard_union_outliers"],
            errors="coerce",
        )
        .fillna(0)
        .to_numpy(dtype=float)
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
        "Hard coefficient-outlier combinations by AoA"
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.24),
        ncol=3,
        fontsize=8.5,
        handlelength=1.5,
        handletextpad=0.45,
        columnspacing=1.0,
        frameon=True,
    )

    ax.grid(axis="y")

    save_png(
        fig,
        PLOTS_DIR
        / "06_hard_outlier_combinations_by_aoa.png",
    )
    
    
    
def plot_percentile_envelope(summary_df: pd.DataFrame, metric: str, ylabel: str, filename: str) -> None:
    if summary_df.empty:
        return

    df = summary_df[["AoA", f"{metric}_p05", f"{metric}_p25", f"{metric}_median", f"{metric}_p75", f"{metric}_p95"]].dropna(subset=["AoA"]).sort_values("AoA")
    if df.empty:
        return

    x = df["AoA"].to_numpy(dtype=float)
    p05 = df[f"{metric}_p05"].to_numpy(dtype=float)
    p25 = df[f"{metric}_p25"].to_numpy(dtype=float)
    p50 = df[f"{metric}_median"].to_numpy(dtype=float)
    p75 = df[f"{metric}_p75"].to_numpy(dtype=float)
    p95 = df[f"{metric}_p95"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))

    ax.fill_between(x, p05, p95, color="0.88", label="5–95%")
    ax.fill_between(x, p25, p75, color="0.75", label="25–75%")
    ax.plot(x, p50, color="0.10", marker="o", markersize=2.6, linewidth=1.2, label="median")

    ax.set_xlabel("Angle of Attack [deg]")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Filtered {ylabel} across AoA")
    ax.legend(loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_png(fig, PLOTS_DIR / filename)



# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def run_filtered_quality_analysis() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    aoa_df = load_aoa_data()
    work_df, filtered_df, _ = build_filtered_dataset(aoa_df)

    # Compact manuscript/audit outputs.
    filter_audit_df = make_filter_audit(work_df, filtered_df)
    yplus_all_cfds_df = make_yplus_exceedance_table(
        work_df, population_name="all_original_rows"
    )
    converged_population_df = work_df.loc[
        work_df["has_required_targets"] & work_df["passes_convergence"]
    ].copy()
    yplus_converged_cfds_df = make_yplus_exceedance_table(
        converged_population_df, population_name="converged_rows"
    )
    coefficient_outliers_original_df = make_coefficient_outlier_table(
        work_df, population_name="original_rows"
    )
    outliers_by_aoa_df = make_outliers_by_aoa_table(work_df)
    hard_outlier_combinations_by_aoa_df = (
        make_hard_outlier_combinations_by_aoa(work_df)
    )
    aoa_summary_df = make_aoa_aerodynamic_summary(filtered_df)

    # Keep the two detailed datasets that are useful downstream in Script 07.
    polar_metrics_df = make_polar_metrics(filtered_df)

    csv_paths = [
        save_csv_and_verify(filtered_df, "06_filtered_aoa_rows.csv"),
        save_csv_and_verify(filter_audit_df, "06_filter_audit.csv"),
        save_csv_and_verify(yplus_all_cfds_df, "06_yplus_table_all_cfds.csv"),
        save_csv_and_verify(
            yplus_converged_cfds_df, "06_yplus_table_converged_cfds.csv"
        ),
        save_csv_and_verify(
            coefficient_outliers_original_df,
            "06_coefficient_outlier_table_original_rows.csv",
        ),
        save_csv_and_verify(
            outliers_by_aoa_df, "06_coefficient_outliers_by_aoa.csv"
        ),
        save_csv_and_verify(
            aoa_summary_df, "06_filtered_aoa_aerodynamic_summary.csv"
        ),
        save_csv_and_verify(
            polar_metrics_df, "06_filtered_polar_metrics_by_wing.csv"
        ),
    ]

    plot_outliers_by_aoa(outliers_by_aoa_df)
    plot_hard_outlier_combinations_by_aoa(
        hard_outlier_combinations_by_aoa_df
    )

    for metric, ylabel, filename in TARGET_PLOT_SPECS:
        plot_percentile_envelope(aoa_summary_df, metric, ylabel, filename)

    print("\nCSV files created:")
    for path in csv_paths:
        print(f"  {path.resolve()}")

    print("\nPlots saved to:")
    print(f"  {PLOTS_DIR.resolve()}")

    print("\nFilter audit")
    print(filter_audit_df.to_string(index=False))
    print("\nCoefficient outliers by AoA in original rows")
    print(outliers_by_aoa_df.to_string(index=False))

if __name__ == "__main__":
    run_filtered_quality_analysis()