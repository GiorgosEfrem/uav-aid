from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# PLOT SETTINGS
# =============================================================================

HISTOGRAM_METRICS = [
    ("MAC", "Mean aerodynamic chord MAC [m]"),
    ("surface_area", "Wing planform area $S_w$ [m$^2$]"),
    ("AR", "Aspect ratio AR [-]"),
    ("wingspan", "Wingspan $b$ [m]"),
    ("Re", "Reynolds number [-]"),
    ("mean_tr_span_weighted", "Span-weighted mean taper ratio [-]"),
]

REQUIRED_COLUMNS = [
    "Wing_ID",
    "b_1",
    "b_2",
    "c_1",
    "c_2",
    "c_3",
    "MAC",
    "Re",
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

def reduce_to_one_row_per_wing(
    raw_df: pd.DataFrame,
    source_name: str,
) -> pd.DataFrame:
    """
    Reduce an input table to one row per wing.

    The public polar CSV contains multiple AoA rows for each Wing_ID. Geometry
    and operating-condition quantities must therefore be de-duplicated before
    comparing wing-level distributions; otherwise wings with longer retained
    polars would be over-weighted in the histograms.
    """

    df = raw_df.copy()
    df["Wing_ID"] = pd.to_numeric(df["Wing_ID"], errors="coerce")
    df = df.dropna(subset=["Wing_ID"]).copy()
    df["Wing_ID"] = df["Wing_ID"].astype(int)

    # Check that the quantities used in the comparison are constant within
    # each Wing_ID before retaining a single representative row.
    static_columns = [column for column in REQUIRED_COLUMNS if column != "Wing_ID"]
    variation = (
        df.groupby("Wing_ID", sort=False)[static_columns]
        .nunique(dropna=False)
        .gt(1)
    )
    inconsistent_wings = variation.any(axis=1)

    if inconsistent_wings.any():
        bad_ids = inconsistent_wings[inconsistent_wings].index.tolist()
        preview = bad_ids[:10]
        raise ValueError(
            f"{source_name} contains wing-level quantities that vary across AoA "
            f"rows for {len(bad_ids)} Wing_ID values. First IDs: {preview}"
        )

    sort_columns = ["Wing_ID"]
    if "AoA" in df.columns:
        sort_columns.append("AoA")

    return (
        df.sort_values(sort_columns)
        .drop_duplicates(subset="Wing_ID", keep="first")
        .reset_index(drop=True)
    )



def build_design_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate the wing-level quantities used in the comparison figure.

    Input conventions follow Script 33:
    - b_1 is the root-to-kink semi-span distance.
    - b_2 is the full semi-span.
    - wingspan = 2*b_2.
    - full-wing area is calculated from the two trapezoidal sections.
    """
    df = raw_df.copy()

    numeric_columns = [
        "b_1",
        "b_2",
        "c_1",
        "c_2",
        "c_3",
        "MAC",
        "Re",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    section_1_span = df["b_1"]
    section_2_span = df["b_2"] - df["b_1"]

    valid_sections = (
        (section_1_span >= 0)
        & (section_2_span >= 0)
        & (df["b_2"] > 0)
        & (df["c_1"] > 0)
        & (df["c_2"] > 0)
        & (df["c_3"] > 0)
    )

    df["wingspan"] = 2.0 * df["b_2"]

    semi_area = (
        0.5 * (df["c_1"] + df["c_2"]) * section_1_span
        + 0.5 * (df["c_2"] + df["c_3"]) * section_2_span
    )
    df["surface_area"] = np.where(valid_sections, 2.0 * semi_area, np.nan)

    df["AR"] = np.where(
        valid_sections & (df["surface_area"] > 0),
        df["wingspan"] ** 2 / df["surface_area"],
        np.nan,
    )

    span_total = df["b_2"]
    section_1_taper = df["c_2"] / df["c_1"]
    section_2_taper = df["c_3"] / df["c_2"]

    df["mean_tr_span_weighted"] = np.where(
        valid_sections,
        (
            section_1_taper * section_1_span
            + section_2_taper * section_2_span
        )
        / span_total,
        np.nan,
    )

    return df



def make_bin_edges(values: pd.Series, bins: int) -> np.ndarray:
    values = pd.to_numeric(values, errors="coerce").dropna()

    if values.empty:
        raise ValueError("Cannot create histogram bins from an empty series.")

    vmin = float(values.min())
    vmax = float(values.max())

    if np.isclose(vmin, vmax):
        delta = max(abs(vmin) * 0.05, 1.0e-6)
        vmin -= delta
        vmax += delta

    return np.linspace(vmin, vmax, bins + 1)



def save_figure(fig, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================


def plot_design_space_histograms(
    initial_df: pd.DataFrame,
    public_df: pd.DataFrame,
    full_cfd_df: pd.DataFrame,
    output_path: Path,
    bins: int = 35,
) -> None:
    """Compare the initial registry with the 1,000- and 100-wing public subsets."""
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2))
    axes = axes.ravel()

    for ax, (column, xlabel) in zip(axes, HISTOGRAM_METRICS):
        initial_values = pd.to_numeric(
            initial_df[column], errors="coerce"
        ).dropna()
        public_values = pd.to_numeric(
            public_df[column], errors="coerce"
        ).dropna()
        full_cfd_values = pd.to_numeric(
            full_cfd_df[column], errors="coerce"
        ).dropna()

        if initial_values.empty or public_values.empty or full_cfd_values.empty:
            ax.set_visible(False)
            print(f"[warning] No valid values for {column}.")
            continue

        bin_edges = make_bin_edges(initial_values, bins=bins)

        # Relative-frequency weighting makes the 10,000-, 1,000-, and
        # 100-wing populations directly comparable despite their different sizes.
        initial_weights = np.ones(len(initial_values)) / len(initial_values)
        public_weights = np.ones(len(public_values)) / len(public_values)
        full_cfd_weights = np.ones(len(full_cfd_values)) / len(full_cfd_values)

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
            public_values,
            bins=bin_edges,
            weights=public_weights,
            histtype="step",
            color="red",
            linewidth=1.5,
        )
        ax.hist(
            full_cfd_values,
            bins=bin_edges,
            weights=full_cfd_weights,
            histtype="step",
            color="blue",
            linewidth=1.5,
        )

        ax.axvline(
            initial_values.median(),
            color="0.30",
            linestyle=":",
            linewidth=1.0,
        )
        ax.axvline(
            public_values.median(),
            color="red",
            linestyle="--",
            linewidth=1.0,
        )
        ax.axvline(
            full_cfd_values.median(),
            color="blue",
            linestyle="--",
            linewidth=1.0,
        )

        ax.set_xlabel(xlabel)
        ax.set_ylabel("Relative frequency")

        if column == "Re":
            ax.ticklabel_format(
                axis="x",
                style="sci",
                scilimits=(0, 0),
                useMathText=True,
            )

    handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor="0.78",
            edgecolor="0.20",
            alpha=0.85,
        ),
        plt.Line2D([0], [0], color="red", linewidth=1.5),
        plt.Line2D([0], [0], color="blue", linewidth=1.5),
    ]
    labels = [
        f"Initial design space, n={len(initial_df):,}",
        f"Public aerodynamic-polar subset, n={len(public_df):,}",
        f"Public full-CFD subset, n={len(full_cfd_df):,}",
    ]

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.995),
    )

    save_figure(fig, output_path)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    # The script intentionally depends only on these three public/repository files.
    INITIAL_POPULATION_CSV = Path(
        "./data/initial_10000_wing_population.csv"
    )
    PUBLIC_POLARS_CSV = Path(
        "./data/uav_aid_1000_wing_polars.csv"
    )
    PUBLIC_100_IDS_CSV = Path(
        "./data/public_100_ids.csv"
    )

    OUTPUT_DIR = Path("./plots/chapter_611")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH = OUTPUT_DIR / "611_registry_vs_public_subsets_histograms.png"

    configure_matplotlib()

    initial_raw = pd.read_csv(INITIAL_POPULATION_CSV)
    public_polars_raw = pd.read_csv(PUBLIC_POLARS_CSV)
    public_100_ids_raw = pd.read_csv(PUBLIC_100_IDS_CSV)

    public_100_ids = pd.to_numeric(
        public_100_ids_raw["Wing_ID"],
        errors="coerce",
    ).dropna().astype(int)

    if public_100_ids.duplicated().any():
        duplicate_ids = sorted(
            public_100_ids[public_100_ids.duplicated()].unique().tolist()
        )
        raise ValueError(
            f"{PUBLIC_100_IDS_CSV.name} contains duplicate Wing_ID values: "
            f"{duplicate_ids[:10]}"
        )

    public_100_ids = public_100_ids.tolist()

    # The initial registry should already contain one row per wing. The same
    # reduction is nevertheless applied to both inputs as a consistency check.
    initial_wings = reduce_to_one_row_per_wing(
        initial_raw,
        source_name=INITIAL_POPULATION_CSV.name,
    )
    public_wings = reduce_to_one_row_per_wing(
        public_polars_raw,
        source_name=PUBLIC_POLARS_CSV.name,
    )

    initial_design_df = build_design_dataframe(initial_wings)
    public_design_df = build_design_dataframe(public_wings)

    # The 100-wing full-CFD release is expected to be nested within the
    # 1,000-wing polar release. Match geometry from the public polar table
    # first, with the initial registry retained as a fallback lookup.
    geometry_lookup = (
        pd.concat(
            [public_design_df, initial_design_df],
            ignore_index=True,
            sort=False,
        )
        .drop_duplicates(subset="Wing_ID", keep="first")
        .set_index("Wing_ID")
    )

    missing_100_ids = [
        wing_id
        for wing_id in public_100_ids
        if wing_id not in geometry_lookup.index
    ]
    if missing_100_ids:
        raise ValueError(
            f"{len(missing_100_ids)} Wing_ID values from "
            f"{PUBLIC_100_IDS_CSV.name} could not be matched to either "
            f"{PUBLIC_POLARS_CSV.name} or {INITIAL_POPULATION_CSV.name}. "
            f"First IDs: {missing_100_ids[:10]}"
        )

    full_cfd_design_df = (
        geometry_lookup.loc[public_100_ids]
        .reset_index()
    )

    initial_ids = set(initial_design_df["Wing_ID"])
    public_ids = set(public_design_df["Wing_ID"])
    full_cfd_ids = set(full_cfd_design_df["Wing_ID"])
    missing_public_ids = public_ids - initial_ids

    if missing_public_ids:
        preview = sorted(missing_public_ids)[:10]
        print(
            f"[warning] {len(missing_public_ids)} public Wing_ID values are not "
            f"present in the initial registry. First IDs: {preview}"
        )

    full_cfd_not_in_public = full_cfd_ids - public_ids
    if full_cfd_not_in_public:
        preview = sorted(full_cfd_not_in_public)[:10]
        print(
            f"[warning] {len(full_cfd_not_in_public)} full-CFD Wing_ID values "
            f"are not present in the 1,000-wing polar subset. First IDs: {preview}"
        )

    plot_design_space_histograms(
        initial_design_df,
        public_design_df,
        full_cfd_design_df,
        output_path=OUTPUT_PATH,
        bins=35,
    )

    print(f"Initial population CSV: {INITIAL_POPULATION_CSV}")
    print(f"Initial wings:          {len(initial_design_df):,}")
    print(f"Public polar CSV:       {PUBLIC_POLARS_CSV}")
    print(f"Public unique wings:    {len(public_design_df):,}")
    print(f"Public 100 IDs CSV:     {PUBLIC_100_IDS_CSV}")
    print(f"Public full-CFD wings:  {len(full_cfd_design_df):,}")
    print(f"Figure saved to:        {OUTPUT_PATH}")