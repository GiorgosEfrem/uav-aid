from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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

def prepare_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Prepare AoA, y+, and convergence quantities used in the diagnostics."""
    df = raw_df.copy()

    numeric_columns = [
        "AoA",
        "mean_y_plus",
        "max_y_plus",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    convergence_text = (
        df["ConvergedAoAFlag"]
        .astype(str)
        .str.strip()
        .str.lower()
    )
    df["converged"] = convergence_text.isin(
        ["true", "1", "yes", "y", "converged"]
    )

    return df


def build_threshold_by_aoa(df: pd.DataFrame) -> pd.DataFrame:
    """Count mean- and max-y+ threshold exceedances at each AoA."""
    valid = df.dropna(subset=["AoA"]).copy()

    valid["mean_y_plus_gt_1"] = valid["mean_y_plus"] > 1.0
    valid["max_y_plus_gt_2"] = valid["max_y_plus"] > 2.0

    summary = (
        valid.groupby("AoA", as_index=False)
        .agg(
            mean_y_plus_gt_1=("mean_y_plus_gt_1", "sum"),
            max_y_plus_gt_2=("max_y_plus_gt_2", "sum"),
        )
        .sort_values("AoA")
        .reset_index(drop=True)
    )

    return summary


def save_figure(fig, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_yplus_threshold_exceedance_by_aoa(
    df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot y+ threshold exceedance counts using all available CFD records."""
    summary = build_threshold_by_aoa(df)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))

    width = 0.36

    ax.bar(
        summary["AoA"] - width / 2,
        summary["mean_y_plus_gt_1"],
        width=width,
        color="0.70",
        edgecolor="0.05",
        linewidth=0.8,
        label="mean y+ > 1",
    )

    ax.bar(
        summary["AoA"] + width / 2,
        summary["max_y_plus_gt_2"],
        width=width,
        color="0.85",
        edgecolor="0.05",
        linewidth=0.8,
        label="max y+ > 2",
    )

    ax.set_title("y+ threshold exceedance per AoA")
    ax.set_xlabel("Angle of Attack [deg]")
    ax.set_ylabel("Number of AoA cases")
    ax.set_xticks(np.arange(-4, 23, 2))
    ax.set_xlim(-5, 23)
    ax.legend(loc="upper left")

    save_figure(fig, output_path)


def plot_yplus_boxplot_by_aoa(
    df: pd.DataFrame,
    column: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    """Plot the converged-case y+ distribution at each available AoA."""
    valid = (
        df[df["converged"]]
        .dropna(subset=["AoA", column])
        .copy()
    )

    aoa_values = sorted(valid["AoA"].unique())

    data = [
        valid.loc[valid["AoA"] == aoa, column].to_numpy()
        for aoa in aoa_values
    ]

    fig, ax = plt.subplots(figsize=(8.0, 4.8))

    ax.boxplot(
        data,
        positions=aoa_values,
        widths=0.8,
        patch_artist=True,
        showfliers=False,
        boxprops={
            "facecolor": "0.75",
            "edgecolor": "0.25",
            "linewidth": 0.9,
        },
        medianprops={
            "color": "red",
            "linewidth": 1.2,
        },
        whiskerprops={
            "color": "0.25",
            "linewidth": 0.9,
        },
        capprops={
            "color": "0.25",
            "linewidth": 0.9,
        },
    )

    ax.set_title(title)
    ax.set_xlabel("Angle of Attack [deg]")
    ax.set_ylabel(ylabel)
    ax.set_xticks(np.arange(-4, 23, 2))
    ax.set_xlim(-5, 23)

    save_figure(fig, output_path)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    # CSV_PATH = Path("./data/5572_processed_database.csv")    # Not available in the public release
    
    # We can use the public wing-AoA CSV as a demo
    CSV_PATH = Path("./data/uav_aid_1000_wing_polars.csv")
    
    OUTPUT_DIR = Path("./figures_tables/chapter_613")
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    configure_matplotlib()

    raw_df = pd.read_csv(CSV_PATH)
    df = prepare_dataframe(raw_df)

    # -------------------------------------------------------------------------
    # Chapter 6.1.3 figures
    # -------------------------------------------------------------------------

    plot_yplus_boxplot_by_aoa(
        df,
        column="mean_y_plus",
        ylabel="Mean y+ [-]",
        title="Distribution of mean y+ across AoA",
        output_path=OUTPUT_DIR / "613_box_mean_yplus_by_aoa_in_public.png",
    )
    
    plot_yplus_boxplot_by_aoa(
        df,
        column="max_y_plus",
        ylabel="Max y+ [-]",
        title="Distribution of max y+ across AoA",
        output_path=OUTPUT_DIR / "613_box_max_yplus_by_aoa_in_public.png",
    )
    
    # plot_yplus_threshold_exceedance_by_aoa(
    #     df,
    #     output_path=OUTPUT_DIR / "613_yplus_threshold_exceedance_by_aoa_in_processed.png",
    # )
        
    print(f"Input CSV: {CSV_PATH}")
    print(f"Wing-AoA rows read: {len(raw_df):,}")
    print(f"Outputs saved to: {OUTPUT_DIR}")