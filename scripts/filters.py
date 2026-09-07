from __future__ import annotations

from pathlib import Path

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
# FILTER FUNCTIONS
# =============================================================================

def filter_convergence(df: pd.DataFrame) -> pd.DataFrame:
    """Retain only converged wing-AoA solutions."""
    converged = df["ConvergedAoAFlag"].astype(bool)
    return df.loc[converged].copy()


def filter_mean_yplus(df: pd.DataFrame) -> pd.DataFrame:
    """Retain only rows satisfying mean y+ <= 1."""
    mean_yplus = pd.to_numeric(df["mean_y_plus"], errors="coerce")
    return df.loc[mean_yplus <= MEAN_YPLUS_LIMIT].copy()


def hard_outlier_mask(df: pd.DataFrame) -> pd.Series:
    """Identify rows violating the global CL/CD hard limits."""
    cl = pd.to_numeric(df["CL"], errors="coerce")
    cd = pd.to_numeric(df["CD"], errors="coerce")

    cl_outlier = (
        (cl < LOWER_HARD_CL_LIMIT)
        | (cl > UPPER_HARD_CL_LIMIT)
    )

    cd_outlier = (
        (cd < LOWER_HARD_CD_LIMIT)
        | (cd > UPPER_HARD_CD_LIMIT)
    )

    return cl_outlier | cd_outlier


def iqr_outlier_mask(df: pd.DataFrame) -> pd.Series:
    """
    Identify per-AoA coefficient outliers using a conservative 3-IQR rule.

    The rule is applied independently to CL, CD, and Cm_c4 at each AoA.
    AoA groups with fewer than 20 valid values, or with zero IQR, are left
    unfiltered for that coefficient.
    """
    outlier = pd.Series(False, index=df.index, dtype=bool)

    for _, group in df.groupby("AoA", sort=True):
        for column in IQR_COLUMNS:
            values = pd.to_numeric(group[column], errors="coerce")
            valid = values.dropna()

            if len(valid) < MIN_IQR_GROUP_SIZE:
                continue

            q1 = valid.quantile(0.25)
            q3 = valid.quantile(0.75)
            iqr = q3 - q1

            if not np.isfinite(iqr) or iqr <= 0.0:
                continue

            lower = q1 - IQR_K * iqr
            upper = q3 + IQR_K * iqr

            outlier.loc[group.index] |= (
                (values < lower)
                | (values > upper)
            ).fillna(False)

    return outlier


def filter_coefficient_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows flagged by either the hard limits or the per-AoA IQR rule."""
    hard_outlier = hard_outlier_mask(df)
    iqr_outlier = iqr_outlier_mask(df)

    return df.loc[~(hard_outlier | iqr_outlier)].copy()





# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":

    INPUT_CSV = Path("./data/processed_dataset.csv")   # This is not publicly available
    OUTPUT_CSV = Path("./data/processed_filtered_dataset.csv")   # This is not publicly available

    # 1. Load all processed wing-AoA solutions
    df = pd.read_csv(INPUT_CSV)
    n_initial = len(df)

    # 2. Remove non-converged AoA solutions
    df = filter_convergence(df)
    n_converged = len(df)

    # 3. Remove mean-y+ non-compliant solutions
    df = filter_mean_yplus(df)
    n_yplus = len(df)

    # 4. Remove hard-threshold and per-AoA 3-IQR coefficient outliers
    df = filter_coefficient_outliers(df)
    n_filtered = len(df)

    # 5. Save the curated aerodynamic dataset
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"Processed rows:              {n_initial:,}")
    print(f"After convergence filter:    {n_converged:,}")
    print(f"After mean-y+ filter:        {n_yplus:,}")
    print(f"After coefficient filter:    {n_filtered:,}")
    print(f"Filtered CSV saved to:       {OUTPUT_CSV}")
