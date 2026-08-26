"""
Select the 1,000-wing public aerodynamic-polar subset.

The script reads the processed wing-AoA dataset, applies the Chapter 6
filters from filters.py, identifies wings with sufficient retained AoA
coverage, and applies deterministic farthest-point / maximin sampling.

The sampling itself is independent of CSV row order. Whenever two wings are
equivalent under an extremum or maximin tie, the smaller Wing_ID is selected.

Input
-----
processed_dataset.csv

Selection variables
-------------------
- 11 planform variables
- 24 B-GAN latent variables
- Velocity
- log10(Re)

Outputs
-------
1) public_1000_ids.csv
2) uav_aid_1000_wing_polars.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# USER SETTINGS
# =============================================================================

N_PUBLIC_WINGS = 1000
MIN_USABLE_AOAS = 8


# =============================================================================
# DESIGN-SPACE VARIABLES
# =============================================================================

PLANFORM_COLS = [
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
]

LATENT_COLS = [f"lv_{station}{dim}" for station in (1, 2, 3) for dim in range(1, 9)]

OPERATING_COLS = [
    "Velocity",
    "log10_Re",
]

SELECTION_FEATURES = PLANFORM_COLS + LATENT_COLS + OPERATING_COLS



# =============================================================================
# PUBLIC RELEASE COLUMN ORDER
# =============================================================================

PUBLIC_RELEASE_COLUMNS = [
    "Wing_ID",
    "AoA",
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
    "lv_11",
    "lv_12",
    "lv_13",
    "lv_14",
    "lv_15",
    "lv_16",
    "lv_17",
    "lv_18",
    "lv_21",
    "lv_22",
    "lv_23",
    "lv_24",
    "lv_25",
    "lv_26",
    "lv_27",
    "lv_28",
    "lv_31",
    "lv_32",
    "lv_33",
    "lv_34",
    "lv_35",
    "lv_36",
    "lv_37",
    "lv_38",
    "MAC",
    "RefSurface",
    "Wingspan",
    "FullPlanformSurface",
    "AR",
    "Velocity",
    "Altitude",
    "Density",
    "Temperature",
    "Pressure",
    "DynamicViscosity",
    "KinematicViscosity",
    "Re",
    "Ma",
    "SimulationTime",
    "Iterations",
    "ForceConvergenceResidual_x",
    "ForceConvergenceResidual_z",
    "HalfWingForce_x",
    "HalfWingForce_z",
    "HalfWing_Lift",
    "HalfWing_Drag",
    "CL",
    "CD",
    "Cm_0",
    "Cm_c4",
    "mean_y_plus",
    "max_y_plus",
    "ConvergedAoAFlag",
    "UAVClass",
]


# =============================================================================
# HELPERS
# =============================================================================


def minmax_normalize(X: np.ndarray) -> np.ndarray:
    
    """Scale each feature independently to [0, 1]."""
    xmin = np.nanmin(X, axis=0)
    xmax = np.nanmax(X, axis=0)

    span = xmax - xmin
    span[span == 0.0] = 1.0

    return (X - xmin) / span


def smallest_wing_id_index(candidate_indices: np.ndarray, 
                           wing_ids: np.ndarray) -> int:
    
    """Return the candidate index associated with the smallest Wing_ID."""
    candidate_ids = wing_ids[candidate_indices]

    return int(candidate_indices[np.argmin(candidate_ids)])


def farthest_point_sample(X: np.ndarray,
                          wing_ids: np.ndarray,
                          n_select: int) -> list:
    
    """
    Deterministic farthest-point / maximin sampling.

    The geometric selection logic is unchanged:
    1. retain extrema of every normalized feature;
    2. repeatedly select the point with the largest minimum squared distance
       from the already selected population.

    Wing_ID is used only to resolve exact ties. Therefore the result does not
    depend on the order in which rows happen to appear in the input CSV.
    """
    n_points = X.shape[0]

    if n_select > n_points:
        raise ValueError(f"Requested {n_select} wings, but only {n_points} eligible wings are available.")
    
    # -------------------------------------------------------------------------
    # 1. Feature extrema
    # -------------------------------------------------------------------------
    extrema = []
    
    for feature_index in range(X.shape[1]):
        values = X[:, feature_index]

        min_value = np.min(values)
        max_value = np.max(values)

        min_candidates = np.flatnonzero(values == min_value)
        max_candidates = np.flatnonzero(values == max_value)

        extrema.append(
            smallest_wing_id_index(
                min_candidates,
                wing_ids,
            )
        )
        extrema.append(
            smallest_wing_id_index(
                max_candidates,
                wing_ids,
            )
        )
    
    # Remove repeated extrema and order them by Wing_ID.
    selected = sorted(
        set(extrema),
        key=lambda index: wing_ids[index],
    )

    if len(selected) >= n_select:
        return selected[:n_select]

    # -------------------------------------------------------------------------
    # 2. Farthest-point / maximin sampling
    # -------------------------------------------------------------------------
    selected_mask = np.zeros(
        n_points,
        dtype=bool,
    )
    selected_mask[selected] = True

    min_dist2 = np.full(
        n_points,
        np.inf,
        dtype=float,
    )

    for index in selected:
        d2 = np.sum(
            (X - X[index])**2,
            axis=1,
        )
        min_dist2 = np.minimum(
            min_dist2,
            d2,
        )

    min_dist2[selected_mask] = -np.inf

    while len(selected) < n_select:

        max_min_dist2 = np.max(min_dist2)

        tied_candidates = np.flatnonzero(min_dist2 == max_min_dist2)

        next_index = smallest_wing_id_index(
            tied_candidates,
            wing_ids,
        )

        selected.append(next_index)
        selected_mask[next_index] = True

        d2 = np.sum(
            (X - X[next_index])**2,
            axis=1,
        )

        min_dist2 = np.minimum(min_dist2, d2)

        min_dist2[selected_mask] = -np.inf

    return selected


def modify_features(parent: pd.DataFrame) -> pd.DataFrame:
    
    """Add derived variables used for selection and auditing."""
    parent = parent.copy()

    parent["log10_Re"] = np.where(
        parent["Re"] > 0.0,
        np.log10(parent["Re"]),
        np.nan,
    )

    parent["taper_ratio"] = parent["c_3"] / parent["c_1"]

    return parent


def build_eligible_population(df_filtered: pd.DataFrame) -> pd.DataFrame:
    
    """
    Build one row per eligible wing.

    A wing is eligible when at least MIN_USABLE_AOAS remain after filtering.
    """

    # Count retained AoA values for each wing.
    aoa_counts = (
        df_filtered
        .groupby("Wing_ID")["AoA"]
        .nunique()
        .rename("n_usable_aoas")
    )

    eligible_ids = aoa_counts[aoa_counts >= MIN_USABLE_AOAS].index
    
    # Keep only eligible wings.
    eligible = df_filtered[df_filtered["Wing_ID"].isin(eligible_ids)].copy()

    # One row per wing for design-space sampling.
    eligible = (
        eligible
        .sort_values(["Wing_ID", "AoA"])
        .drop_duplicates(
            subset="Wing_ID",
            keep="first",
        )
        .reset_index(drop=True)
    )

    # Add retained-AoA count.
    eligible["n_usable_aoas"] = eligible["Wing_ID"].map(aoa_counts)

    # Add derived selection variables.
    eligible = modify_features(eligible)

    return eligible


def build_public_release(df_filtered: pd.DataFrame,
                         selected: pd.DataFrame) -> pd.DataFrame:
    
    """Return all retained AoA rows belonging to the selected 1,000 wings."""
    selected_ids = set(
        selected["Wing_ID"]
        .astype(int)
        .tolist()
    )

    release = df_filtered.loc[
        df_filtered["Wing_ID"]
        .astype(int)
        .isin(selected_ids)
    ].copy()

    release["Wing_ID"] = pd.to_numeric(
        release["Wing_ID"],
        errors="raise",
    ).astype(int)

    release["AoA"] = pd.to_numeric(
        release["AoA"],
        errors="raise",
    )

    release = (
        release
        .sort_values(
            ["Wing_ID", "AoA"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    return release[PUBLIC_RELEASE_COLUMNS].copy()


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    from filters import (
        filter_convergence,
        filter_mean_yplus,
        filter_coefficient_outliers,
    )

    INPUT_CSV = Path("./data/processed_dataset.csv")   #  This is not publicly available
    
    OUTPUT_IDS_CSV = Path("./data/public_1000_ids.csv")
    RELEASE_CSV = Path("./data/uav_aid_1000_wing_polars.csv")

    # -------------------------------------------------------------------------
    # 1. Load all processed wing-AoA solutions
    # -------------------------------------------------------------------------
    df_processed = pd.read_csv(INPUT_CSV)
    
    # Make sure these are numerics
    df_processed["Wing_ID"] = pd.to_numeric(df_processed["Wing_ID"], 
                                            errors="raise").astype(int)
    df_processed["AoA"] = pd.to_numeric(df_processed["AoA"], errors="coerce")

    # -------------------------------------------------------------------------
    # 2. Apply the Chapter 6 filtering functions
    # -------------------------------------------------------------------------
    df_converged = filter_convergence(df_processed)

    df_yplus_compliant = filter_mean_yplus(df_converged)

    df_filtered = filter_coefficient_outliers(df_yplus_compliant)

    # -------------------------------------------------------------------------
    # 3. Build the eligible wing-level sampling population
    # -------------------------------------------------------------------------
    eligible = build_eligible_population(df_filtered)

    # -------------------------------------------------------------------------
    # 4. Normalize the full eligible population and select 1,000 wings
    # -------------------------------------------------------------------------
    X = eligible[SELECTION_FEATURES].to_numpy(dtype=float)

    X_norm = minmax_normalize(X)

    wing_ids = eligible["Wing_ID"].to_numpy(dtype=int)

    selected_idx = farthest_point_sample(
        X=X_norm,
        wing_ids=wing_ids,
        n_select=N_PUBLIC_WINGS,
    )

    selected = eligible.iloc[selected_idx].copy().reset_index(drop=True)

    # -------------------------------------------------------------------------
    # 5. Save the selected Wing_ID values
    # -------------------------------------------------------------------------
    selected_ids = (
        selected[["Wing_ID"]]
        .copy()
        .sort_values("Wing_ID", kind="mergesort")
        .reset_index(drop=True)
    )

    OUTPUT_IDS_CSV.parent.mkdir(parents=True, exist_ok=True)

    selected_ids.to_csv(OUTPUT_IDS_CSV, index=False)

    # -------------------------------------------------------------------------
    # 6. Build and save the public aerodynamic-polar release
    # -------------------------------------------------------------------------
    release = build_public_release(
        df_filtered,
        selected,
    )

    RELEASE_CSV.parent.mkdir(parents=True, exist_ok=True)
    release.to_csv(RELEASE_CSV, index=False)

    # -------------------------------------------------------------------------
    # 7. Console summary
    # -------------------------------------------------------------------------
    print("\nPUBLIC 1,000-WING SELECTION")
    print("=" * 60)

    print(f"Processed wing-AoA rows:       {len(df_processed):,}")
    print(f"After convergence filter:      {len(df_converged):,}")
    print(f"After mean-y+ filter:          {len(df_yplus_compliant):,}")
    print(f"After coefficient filter:      {len(df_filtered):,}")
    
    print(f"\nWings with >= {MIN_USABLE_AOAS} usable AoAs: {len(eligible):,}")
    print(f"Selected public wings:         {len(selected):,}")
    print(f"Public wing-AoA rows:          {len(release):,}")
    
    print(f"\nSaved selected IDs:\n{OUTPUT_IDS_CSV.resolve()}")
    print(f"\nSaved public polar dataset:\n{RELEASE_CSV.resolve()}")