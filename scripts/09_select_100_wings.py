"""
Select a nested 100-wing full-CFD subset from the frozen 1,000-wing public release.

This script uses the frozen 1,000-wing subset as its parent population and
applies the same deterministic farthest-point / maximin strategy used for the
1,000-wing release. No UAV-class stratification is applied in this version.

Inputs
------
1) 08_public_1000_wing_ids.csv
2) 03_canonical_cases_parsed.csv

Selection variables
-------------------
- 11 planform variables
- 24 B-GAN latent variables
- Velocity
- log10(Re)

Outputs
-------
1) 09_public_100_wing_ids.csv
2) 09_public_100_coverage_audit.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd


# =============================================================================
# USER SETTINGS
# =============================================================================
DATA_DIR = Path("./data")
INPUT_DIR = DATA_DIR / "dataset_registry_merged"

PUBLIC1000_DIR = INPUT_DIR / "08_public_release_selection"
PUBLIC1000_IDS_CSV = PUBLIC1000_DIR / "08_public_1000_wing_ids.csv"

CASES_CSV = INPUT_DIR / "03_canonical_cases_parsed.csv"

OUTPUT_DIR = INPUT_DIR / "09_public_100_cfd_selection"
OUTPUT_CSV = OUTPUT_DIR / "09_public_100_wing_ids.csv"
COVERAGE_AUDIT_CSV = OUTPUT_DIR / "09_public_100_coverage_audit.csv"

N_PUBLIC_FULL_CFD_WINGS = 100
KEY_COLS = ["dataset_uid", "wing_id"]


# =============================================================================
# DESIGN-SPACE VARIABLES
# =============================================================================
PLANFORM_COLS = [
    "span_1_xml",
    "span_2_xml",
    "chord_1_xml",
    "chord_2_xml",
    "chord_3_xml",
    "sweep_1_xml",
    "sweep_2_xml",
    "twist_1_xml",
    "twist_2_xml",
    "dihedral_1_xml",
    "dihedral_2_xml",
]

LATENT_COLS = [
    f"lv_{station}{dim}"
    for station in (1, 2, 3)
    for dim in range(1, 9)
]

SELECTION_FEATURES = PLANFORM_COLS + LATENT_COLS + [
    "Velocity_xml",
    "log10_Re",
]


# =============================================================================
# HELPERS
# =============================================================================
def require_columns(df: pd.DataFrame, required: list[str], path: Path) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing required columns in:\n{path}\n\n"
            f"Missing:\n{missing}\n\n"
            f"Available columns:\n{df.columns.tolist()}"
        )


def minmax_normalize(X: np.ndarray) -> np.ndarray:
    xmin = np.nanmin(X, axis=0)
    xmax = np.nanmax(X, axis=0)
    span = xmax - xmin
    span[span == 0.0] = 1.0
    return (X - xmin) / span


def farthest_point_sample(X: np.ndarray, n_select: int) -> list[int]:
    """Deterministic farthest-point / maximin sampling."""
    n_points = X.shape[0]

    if n_select > n_points:
        raise ValueError(
            f"Requested {n_select} wings, but only {n_points} parent wings "
            "are available."
        )

    extrema = np.unique(
        np.concatenate(
            [
                np.argmin(X, axis=0),
                np.argmax(X, axis=0),
            ]
        )
    ).astype(int)

    selected = extrema.tolist()

    if len(selected) >= n_select:
        return selected[:n_select]

    selected_mask = np.zeros(n_points, dtype=bool)
    selected_mask[selected] = True

    min_dist2 = np.full(n_points, np.inf, dtype=float)

    for idx in selected:
        d2 = np.sum((X - X[idx]) ** 2, axis=1)
        min_dist2 = np.minimum(min_dist2, d2)

    min_dist2[selected_mask] = -np.inf

    while len(selected) < n_select:
        next_idx = int(np.argmax(min_dist2))

        selected.append(next_idx)
        selected_mask[next_idx] = True

        d2 = np.sum((X - X[next_idx]) ** 2, axis=1)
        min_dist2 = np.minimum(min_dist2, d2)
        min_dist2[selected_mask] = -np.inf

    return selected


def assign_uav_class(full_span: pd.Series) -> pd.Series:
    return pd.cut(
        full_span,
        bins=[2.0, 8.0, 18.0, 20.0000001],
        labels=["Class I", "Class II", "Class III"],
        right=False,
        include_lowest=True,
    ).astype("string")


def build_parent_population(
    public1000_ids: pd.DataFrame,
    cases: pd.DataFrame,
) -> pd.DataFrame:
    """Merge the frozen 1,000-wing subset with full design-space data."""

    duplicate_ids = public1000_ids.duplicated(KEY_COLS, keep=False)
    if duplicate_ids.any():
        example = public1000_ids.loc[duplicate_ids, KEY_COLS].head(10)
        raise RuntimeError(
            "The frozen 1,000-wing ID file contains duplicate wing keys.\n"
            f"Example:\n{example.to_string(index=False)}"
        )

    if len(public1000_ids) != 1000:
        raise RuntimeError(
            "Expected exactly 1,000 rows in the frozen public-wing ID file, "
            f"but found {len(public1000_ids)}."
        )

    case_duplicates = cases.duplicated(KEY_COLS, keep=False)
    if case_duplicates.any():
        example = cases.loc[case_duplicates, KEY_COLS].head(10)
        raise RuntimeError(
            "03_canonical_cases_parsed.csv contains duplicate wing keys.\n"
            f"Example:\n{example.to_string(index=False)}"
        )

    parent = public1000_ids[KEY_COLS].merge(
        cases,
        on=KEY_COLS,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    missing_cases = parent["_merge"] != "both"
    if missing_cases.any():
        example = parent.loc[missing_cases, KEY_COLS].head(10)
        raise RuntimeError(
            f"{int(missing_cases.sum())} frozen 1,000-wing IDs were not found "
            "in 03_canonical_cases_parsed.csv.\n"
            f"Example:\n{example.to_string(index=False)}"
        )

    parent = parent.drop(columns="_merge")

    parent["Wingspan"] = 2.0 * parent["span_2_xml"]
    parent["RefSurface"] = parent["Surface_xml"]
    parent["FullPlanformSurface"] = 2.0 * parent["Surface_xml"]

    parent["AR"] = np.where(
        parent["FullPlanformSurface"] > 0.0,
        parent["Wingspan"] ** 2 / parent["FullPlanformSurface"],
        np.nan,
    )

    parent["taper_ratio"] = (
        parent["chord_3_xml"] / parent["chord_1_xml"]
    )

    parent["log10_Re"] = np.where(
        parent["Re_xml"] > 0.0,
        np.log10(parent["Re_xml"]),
        np.nan,
    )

    parent["UAVClass"] = assign_uav_class(parent["Wingspan"])

    return parent


def make_coverage_audit(
    parent: pd.DataFrame,
    selected: pd.DataFrame,
) -> pd.DataFrame:
    """Compare simple ranges in the 100-wing subset against the 1,000-wing parent."""

    audit_variables = [
        "Wingspan",
        "FullPlanformSurface",
        "AR",
        "taper_ratio",
        "sweep_1_xml",
        "sweep_2_xml",
        "twist_1_xml",
        "twist_2_xml",
        "dihedral_1_xml",
        "dihedral_2_xml",
        "Velocity_xml",
        "Re_xml",
    ]

    rows = []

    for col in audit_variables:
        p = pd.to_numeric(parent[col], errors="coerce").dropna()
        s = pd.to_numeric(selected[col], errors="coerce").dropna()

        parent_range = p.max() - p.min() if not p.empty else np.nan
        selected_range = s.max() - s.min() if not s.empty else np.nan

        if (
            np.isfinite(parent_range)
            and parent_range > 0.0
            and np.isfinite(selected_range)
        ):
            range_fraction = selected_range / parent_range
        else:
            range_fraction = np.nan

        rows.append(
            {
                "variable": col,
                "parent_min": p.min() if not p.empty else np.nan,
                "parent_max": p.max() if not p.empty else np.nan,
                "selected_min": s.min() if not s.empty else np.nan,
                "selected_max": s.max() if not s.empty else np.nan,
                "selected_to_parent_range_fraction": range_fraction,
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    public1000_ids = pd.read_csv(PUBLIC1000_IDS_CSV)
    cases = pd.read_csv(CASES_CSV)

    require_columns(
        public1000_ids,
        KEY_COLS,
        PUBLIC1000_IDS_CSV,
    )

    require_columns(
        cases,
        KEY_COLS
        + PLANFORM_COLS
        + LATENT_COLS
        + [
            "Velocity_xml",
            "Re_xml",
            "Surface_xml",
        ],
        CASES_CSV,
    )

    public1000_ids["wing_id"] = pd.to_numeric(
        public1000_ids["wing_id"],
        errors="raise",
    ).astype(int)

    cases["wing_id"] = pd.to_numeric(
        cases["wing_id"],
        errors="raise",
    ).astype(int)

    public1000_ids["dataset_uid"] = (
        public1000_ids["dataset_uid"].astype(str)
    )
    cases["dataset_uid"] = cases["dataset_uid"].astype(str)

    numeric_case_cols = (
        PLANFORM_COLS
        + LATENT_COLS
        + [
            "Velocity_xml",
            "Re_xml",
            "Surface_xml",
        ]
    )

    for col in numeric_case_cols:
        cases[col] = pd.to_numeric(cases[col], errors="coerce")

    parent = build_parent_population(public1000_ids, cases)

    missing_feature_mask = parent[SELECTION_FEATURES].isna().any(axis=1)
    n_missing = int(missing_feature_mask.sum())

    if n_missing > 0:
        example = parent.loc[
            missing_feature_mask,
            KEY_COLS + SELECTION_FEATURES,
        ].head(10)

        raise RuntimeError(
            f"{n_missing} of the frozen 1,000 wings have missing variables "
            "required for the 100-wing maximin selection.\n"
            "Resolve these rows first rather than silently changing the "
            "1,000-wing parent population.\n\n"
            f"Example:\n{example.to_string(index=False)}"
        )

    # Normalize on the full frozen 1,000-wing parent population.
    X = parent[SELECTION_FEATURES].to_numpy(dtype=float)
    X_norm = minmax_normalize(X)

    # No class stratification in this version.
    selected_idx = farthest_point_sample(
        X_norm,
        N_PUBLIC_FULL_CFD_WINGS,
    )

    selected = (
        parent.iloc[selected_idx]
        .copy()
        .reset_index(drop=True)
    )

    selected.insert(
        0,
        "selection_order",
        np.arange(1, len(selected) + 1),
    )

    output_cols = [
        "selection_order",
        "dataset_uid",
        "wing_id",
        "UAVClass",
        "Wingspan",
        "RefSurface",
        "FullPlanformSurface",
        "AR",
        "taper_ratio",
        "Velocity_xml",
        "Re_xml",
    ]

    selected_ids = selected[output_cols].copy().rename(
        columns={
            "wing_id": "Wing_ID",
            "Velocity_xml": "Velocity",
            "Re_xml": "ReynoldsNumber",
        }
    )

    # Sort output by Wing_ID while preserving maximin selection_order.
    selected_ids = selected_ids.sort_values(
        "Wing_ID",
        ascending=True,
        kind="mergesort",
    ).reset_index(drop=True)

    selected_ids.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    coverage_audit = make_coverage_audit(
        parent=parent,
        selected=selected,
    )

    coverage_audit.to_csv(
        COVERAGE_AUDIT_CSV,
        index=False,
    )

    print("\nPUBLIC 100-WING FULL-CFD SELECTION")
    print("=" * 60)
    print(f"Frozen 1,000-wing parent population: {len(parent):,}")
    print(f"Selected full-CFD wings: {len(selected):,}")
    print("Class stratification applied: NO")

    print("\nUAV class counts - 1,000-wing parent")
    print(
        parent["UAVClass"]
        .value_counts(dropna=False)
        .sort_index()
        .to_string()
    )

    print("\nUAV class percentages - 1,000-wing parent")
    print(
        (
            100.0
            * parent["UAVClass"]
            .value_counts(normalize=True, dropna=False)
            .sort_index()
        )
        .round(2)
        .to_string()
    )

    print("\nUAV class counts - selected 100")
    print(
        selected["UAVClass"]
        .value_counts(dropna=False)
        .sort_index()
        .to_string()
    )

    print("\nUAV class percentages - selected 100")
    print(
        (
            100.0
            * selected["UAVClass"]
            .value_counts(normalize=True, dropna=False)
            .sort_index()
        )
        .round(2)
        .to_string()
    )

    print("\nCoverage audit")
    print(
        coverage_audit[
            [
                "variable",
                "selected_to_parent_range_fraction",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved frozen 100-wing ID file:\n{OUTPUT_CSV.resolve()}")
    print(f"\nSaved coverage-audit file:\n{COVERAGE_AUDIT_CSV.resolve()}")


if __name__ == "__main__":
    main()
