"""
Select a nested 100-wing full-CFD subset from the public 1,000-wing release.

The script reads the public 1,000-wing aerodynamic-polar dataset, reduces it
to one row per Wing_ID, and applies the same deterministic farthest-point /
maximin sampling used for the 1,000-wing selection.

The sampling is independent of CSV row order. Whenever multiple wings are
equivalent under an extremum or maximin tie, the smaller Wing_ID is selected.

Input
-----
uav_aid_1000_wing_polars.csv

Selection variables
-------------------
- 11 planform variables
- 24 B-GAN latent variables
- Velocity
- log10(Re)

Outputs
-------
1) public_100_ids.csv
2) public_100_wing_coverage_audit.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

from select_public_1000_wings import (minmax_normalize, 
                                      farthest_point_sample,
                                      modify_features)

# =============================================================================
# USER SETTINGS
# =============================================================================

N_PUBLIC_FULL_CFD_WINGS = 100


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
    "dihedral_2"
]

LATENT_COLS = [f"lv_{station}{dim}" for station in (1, 2, 3) for dim in range(1, 9)]

OPERATING_COLS = [
    "Velocity",
    "log10_Re"
]

SELECTION_FEATURES = PLANFORM_COLS + LATENT_COLS + OPERATING_COLS



# =============================================================================
# HELPERS
# =============================================================================

def build_parent_population(public1000: pd.DataFrame) -> pd.DataFrame:
    
    """
    Build one row per wing from the public 1,000-wing polar dataset.

    The smallest-AoA row is retained for each Wing_ID. Since all geometry and
    operating variables used for selection are wing-level quantities, this
    gives one design-space point per wing.
    """
    parent = (
        public1000
        .sort_values(["Wing_ID", "AoA"], kind="mergesort")
        .drop_duplicates(subset="Wing_ID", keep="first")
        .reset_index(drop=True)
    )
    
    parent = modify_features(parent)

    return parent


def make_coverage_audit(parent: pd.DataFrame,
                        selected: pd.DataFrame) -> pd.DataFrame:
    
    """Compare simple ranges in the 100-wing subset against the 1,000-wing parent."""
    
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

    OUTPUT_CSV = Path("./data/public_100_ids.csv")
    COVERAGE_AUDIT_CSV = Path("./data/public_100_wing_coverage_audit.csv")

    # -------------------------------------------------------------------------
    # 1. Load the public 1,000-wing aerodynamic-polar dataset
    # -------------------------------------------------------------------------
    public1000 = pd.read_csv(INPUT_CSV)

    public1000["Wing_ID"] = pd.to_numeric(public1000["Wing_ID"], 
                                          errors="raise").astype(int)
    public1000["AoA"] = pd.to_numeric(public1000["AoA"], 
                                      errors="coerce")

    # -------------------------------------------------------------------------
    # 2. Build one design-space row per public wing
    # -------------------------------------------------------------------------
    parent = build_parent_population(public1000)


    # -------------------------------------------------------------------------
    # 3. Normalize the full 1,000-wing parent population
    # -------------------------------------------------------------------------
    X = parent[SELECTION_FEATURES].to_numpy(dtype=float)

    X_norm = minmax_normalize(X)

    wing_ids = parent["Wing_ID"].to_numpy(dtype=int)

    # -------------------------------------------------------------------------
    # 4. Select the nested 100-wing subset
    # -------------------------------------------------------------------------
    selected_idx = farthest_point_sample(
        X=X_norm,
        wing_ids=wing_ids,
        n_select=N_PUBLIC_FULL_CFD_WINGS,
    )

    selected = parent.iloc[selected_idx].copy().reset_index(drop=True)

    # -------------------------------------------------------------------------
    # 5. Save selected Wing_ID values
    # -------------------------------------------------------------------------
    selected_ids = (selected[["Wing_ID"]]
                    .copy()
                    .sort_values("Wing_ID", kind="mergesort")
                    .reset_index(drop=True)
                    )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    selected_ids.to_csv(OUTPUT_CSV, index=False)

    # -------------------------------------------------------------------------
    # 6. Save coverage audit
    # -------------------------------------------------------------------------
    coverage_audit = make_coverage_audit(
        parent=parent,
        selected=selected,
    )

    coverage_audit.to_csv(COVERAGE_AUDIT_CSV, index=False)

    # -------------------------------------------------------------------------
    # 7. Console summary
    # -------------------------------------------------------------------------
    print("\nPUBLIC 100-WING FULL-CFD SELECTION")
    print("=" * 60)

    print(f"Public 1,000-wing parent population: {len(parent):,}")

    print(f"Selected full-CFD wings: {len(selected):,}")

    print("\nUAV class counts - 1,000-wing parent")
    print(parent["UAVClass"]
          .value_counts(dropna=False)
          .sort_index()
          .to_string()
          )

    print("\nUAV class counts - selected 100")
    print(selected["UAVClass"]
          .value_counts(dropna=False)
          .sort_index()
          .to_string()
          )

    print("\nCoverage audit")
    print(coverage_audit[["variable", "selected_to_parent_range_fraction"]].to_string(index=False))

    print(f"\nSaved selected IDs:\n{OUTPUT_CSV.resolve()}")

    print(f"\nSaved coverage audit:\n{COVERAGE_AUDIT_CSV.resolve()}")