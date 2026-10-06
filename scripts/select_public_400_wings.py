"""
Select an additional 200-wing subset from the remaining wings of the
public 1,000-wing release.

The previously selected 200 full-CFD wings are read from public_200_ids.csv
and excluded. The same deterministic farthest-point / maximin sampling is
then applied to the remaining 800 wings.

Normalization is performed using the original 1,000-wing parent population
so that the feature-space metric remains identical to that used for the
first 100-wing selection.

Input
-----
1) uav_aid_1000_wing_polars.csv
2) public_200_ids.csv

Selection variables
-------------------
- 11 planform variables
- 24 B-GAN latent variables
- Velocity
- log10(Re)

Outputs
-------
1) public_additional_200_ids.csv
2) public_additional_200_wing_coverage_audit.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

from select_public_1000_wings import (
    minmax_normalize,
    farthest_point_sample,
    modify_features,
)


# =============================================================================
# USER SETTINGS
# =============================================================================

N_ADDITIONAL_WINGS = 200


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
# HELPERS
# =============================================================================

def build_parent_population(public1000: pd.DataFrame) -> pd.DataFrame:
    """
    Build one row per wing from the public 1,000-wing polar dataset.

    The smallest-AoA row is retained for each Wing_ID because all quantities
    used for design-space selection are wing-level quantities.
    """

    parent = (
        public1000
        .sort_values(["Wing_ID", "AoA"], kind="mergesort")
        .drop_duplicates(subset="Wing_ID", keep="first")
        .reset_index(drop=True)
    )

    parent = modify_features(parent)
    parent.drop(parent.loc[parent["Wing_ID"].isin([21, 49, 397, 4278, 5604, 53, 660, 1685, 3652, 5004, 5771])].index, inplace=True)
    return parent


def make_coverage_audit(parent: pd.DataFrame,
                        selected: pd.DataFrame) -> pd.DataFrame:

    """
    Compare simple ranges in the selected subset against the supplied parent.
    """

    audit_variables = [
        "Wingspan",
        "FullPlanformSurface",
        "AR",
        "taper_ratio",
        "sweep_1",
        "sweep_2",
        "twist_1",
        "twist_2",
        "dihedral_1",
        "dihedral_2",
        "Velocity",
        "Re",
    ]

    rows = []

    for column in audit_variables:

        parent_values = pd.to_numeric(parent[column], errors="coerce").dropna()

        selected_values = pd.to_numeric(selected[column], errors="coerce").dropna()

        parent_range = (
            parent_values.max() - parent_values.min()
            if not parent_values.empty
            else np.nan
        )

        selected_range = (
            selected_values.max() - selected_values.min()
            if not selected_values.empty
            else np.nan
        )

        if np.isfinite(parent_range) and parent_range > 0.0 and np.isfinite(selected_range):
            range_fraction = selected_range / parent_range
        else:
            range_fraction = np.nan

        rows.append(
            {
                "variable": column,
                "parent_min": (
                    parent_values.min()
                    if not parent_values.empty
                    else np.nan
                ),
                "parent_max": (
                    parent_values.max()
                    if not parent_values.empty
                    else np.nan
                ),
                "selected_min": (
                    selected_values.min()
                    if not selected_values.empty
                    else np.nan
                ),
                "selected_max": (
                    selected_values.max()
                    if not selected_values.empty
                    else np.nan
                ),
                "selected_to_parent_range_fraction": range_fraction,
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    INPUT_CSV = Path("./data/uav_aid_1000_wing_polars.csv")
    EXISTING_200_IDS_CSV = Path("./data/public_200_ids.csv")

    OUTPUT_CSV = Path("./data/public_400_ids.csv")
    COVERAGE_AUDIT_CSV = Path("./data/public_400_wing_coverage_audit.csv")

    # -------------------------------------------------------------------------
    # 1. Load public 1,000-wing dataset
    # -------------------------------------------------------------------------

    public1000 = pd.read_csv(INPUT_CSV)

    public1000["Wing_ID"] = pd.to_numeric(public1000["Wing_ID"], errors="raise").astype(int)
    public1000["AoA"] = pd.to_numeric(public1000["AoA"], errors="coerce")

    # -------------------------------------------------------------------------
    # 2. Build one design-space point per wing
    # -------------------------------------------------------------------------

    parent = build_parent_population(public1000)

    if parent["Wing_ID"].duplicated().any():
        raise ValueError("Parent population contains duplicate Wing_ID values.")
    
    # -------------------------------------------------------------------------
    # 3. Load previously selected 200 Wing_ID values
    # -------------------------------------------------------------------------

    existing_ids_df = pd.read_csv(EXISTING_200_IDS_CSV)

    existing_ids = pd.to_numeric(existing_ids_df["Wing_ID"], errors="raise").astype(int)

    if existing_ids.duplicated().any():
        duplicate_ids = sorted(existing_ids[existing_ids.duplicated()].unique())

        raise ValueError(f"public_200_ids.csv contains duplicate Wing_ID values: {duplicate_ids[:10]}")

    existing_ids = set(existing_ids)

    if len(existing_ids) != 200:
        raise ValueError(f"Expected 200 existing Wing_ID values, found {len(existing_ids):,}.")

    parent_ids = set(parent["Wing_ID"])

    missing_ids = existing_ids - parent_ids

    if missing_ids:
        raise ValueError(
            f"{len(missing_ids)} existing Wing_ID values are not present "
            f"in the 1,000-wing parent population. "
            f"First IDs: {sorted(missing_ids)[:10]}"
        )

    # -------------------------------------------------------------------------
    # 4. Remove the previously selected 200 wings
    # -------------------------------------------------------------------------

    remaining = (
        parent.loc[~parent["Wing_ID"].isin(existing_ids)]
        .copy()
        .reset_index(drop=True)
    )

    if len(remaining) > 800:
        raise ValueError(f"Expected less than 800 wings, found {len(remaining):,}.")
    
    
    # -------------------------------------------------------------------------
    # 5. Normalize using the ORIGINAL 1,000-wing population
    # -------------------------------------------------------------------------
    #
    # This keeps the feature scaling identical to the original 100-wing
    # selection rather than redefining the metric using only the remaining 800.
    # -------------------------------------------------------------------------

    X_parent = parent[SELECTION_FEATURES].to_numpy(dtype=float)
    X_remaining = remaining[SELECTION_FEATURES].to_numpy(dtype=float)

    feature_min = X_parent.min(axis=0)
    feature_max = X_parent.max(axis=0)

    feature_range = feature_max - feature_min

    if np.any(feature_range == 0.0):
        constant_features = np.asarray(SELECTION_FEATURES)[
            feature_range == 0.0
        ]

        raise ValueError(f"Cannot min-max normalize constant selection features: {constant_features.tolist()}")

    X_remaining_norm = (X_remaining - feature_min) / feature_range

    # -------------------------------------------------------------------------
    # 6. Select another 200 from the remaining 800
    # -------------------------------------------------------------------------

    remaining_ids = remaining["Wing_ID"].to_numpy(dtype=int)

    selected_idx = farthest_point_sample(
        X=X_remaining_norm,
        wing_ids=remaining_ids,
        n_select=N_ADDITIONAL_WINGS,
    )

    selected = (
        remaining.iloc[selected_idx]
        .copy()
        .reset_index(drop=True)
    )

    # -------------------------------------------------------------------------
    # 7. Verify that there is no overlap with the original 200
    # -------------------------------------------------------------------------

    selected_id_set = set(selected["Wing_ID"])

    overlap = selected_id_set & existing_ids

    if overlap:
        raise RuntimeError(f"Unexpected overlap with the original 200-wing subset: {sorted(overlap)}")

    # -------------------------------------------------------------------------
    # 8. Combine original 200 + newly selected 200 and save all 400 Wing_IDs
    # -------------------------------------------------------------------------

    new_selected_ids = set(selected["Wing_ID"].astype(int))

    combined_ids = existing_ids | new_selected_ids

    if len(combined_ids) != 400:
        raise ValueError(f"Expected 400 unique Wing_ID values after combining the two subsets, found {len(combined_ids):,}.")

    selected_400_ids = pd.DataFrame({"Wing_ID": sorted(combined_ids)}).reset_index(drop=True)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    selected_400_ids.to_csv(OUTPUT_CSV, index=False)

    # -------------------------------------------------------------------------
    # 9. Coverage audit
    # -------------------------------------------------------------------------
    #
    # Here the coverage is compared against the 900-wing candidate population.
    # -------------------------------------------------------------------------

    coverage_audit = make_coverage_audit(
        parent=remaining,
        selected=selected,
    )

    coverage_audit.to_csv(COVERAGE_AUDIT_CSV, index=False)

    # -------------------------------------------------------------------------
    # 10. Console summary
    # -------------------------------------------------------------------------

    print("\nEXPANDED 400-WING SELECTION")
    print("=" * 60)

    print(f"Original public population:     {len(parent):,}")
    print(f"Previously selected wings:      {len(existing_ids):,}")
    print(f"Remaining candidate population: {len(remaining):,}")
    print(f"Newly selected wings:           {len(selected):,}")
    print(f"Combined selected population:   {len(selected_400_ids):,}")

    print(f"\nSaved combined 400 IDs:\n{OUTPUT_CSV.resolve()}")