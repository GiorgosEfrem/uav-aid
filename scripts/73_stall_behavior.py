from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# SETTINGS
# =============================================================================

STALL_MIN_AOA = 4.0
HISTOGRAM_BINS = 32


# =============================================================================
# PLOT SETTINGS
# =============================================================================

def configure_matplotlib() -> None:
    """Apply the manuscript plotting style."""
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
            "grid.color": "0.80",
            "axes.edgecolor": "0.15",
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def prepare_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Prepare the public 1,000-wing polar dataset."""
    df = raw_df.copy()

    for column in ["Wing_ID", "AoA", "CL"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = df.dropna(
        subset=["Wing_ID", "AoA", "CL"]
    ).copy()

    df["Wing_ID"] = df["Wing_ID"].astype(int)

    return df


def detect_stall(group: pd.DataFrame) -> bool:
    """
    Detect stall from the retained CL polar.

    Stall is identified for alpha >= 4 deg when the local CL-alpha slope
    between two successive AoA points becomes negative.
    """
    g = (
        group[["AoA", "CL"]]
        .sort_values("AoA")
        .drop_duplicates(subset="AoA", keep="first")
        .reset_index(drop=True)
    )

    if len(g) < 2:
        return False

    delta_alpha = g["AoA"].diff()
    delta_cl = g["CL"].diff()

    stall = (
        (g["AoA"] >= STALL_MIN_AOA)
        & (delta_alpha > 0.0)
        & ((delta_cl / delta_alpha) < 0.0)
    )

    return bool(stall.any())


def build_wing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate CLmax and stall status for each public wing."""
    rows = []

    for wing_id, group in df.groupby("Wing_ID", sort=True):
        g = group.sort_values("AoA").copy()

        cl_max_index = g["CL"].idxmax()

        rows.append(
            {
                "Wing_ID": int(wing_id),
                "stall_detected": detect_stall(g),
                "CL_max": float(
                    g.loc[cl_max_index, "CL"]
                ),
            }
        )

    return pd.DataFrame(rows)


def save_figure(fig, output_path: Path) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    fig.tight_layout()
    fig.savefig(
        output_path,
        bbox_inches="tight",
    )
    plt.close(fig)


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_clmax_by_stall_status(
    wing_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot CLmax distributions for wings with and without detected stall."""
    no_stall = wing_df.loc[
        ~wing_df["stall_detected"],
        "CL_max",
    ].dropna()

    detected = wing_df.loc[
        wing_df["stall_detected"],
        "CL_max",
    ].dropna()

    if no_stall.empty or detected.empty:
        return

    combined = pd.concat(
        [no_stall, detected],
        ignore_index=True,
    )

    bin_edges = np.linspace(
        float(combined.min()),
        float(combined.max()),
        HISTOGRAM_BINS + 1,
    )

    fig, ax = plt.subplots(
        figsize=(7.4, 4.5)
    )

    ax.hist(
        no_stall,
        bins=bin_edges,
        density=True,
        color="tab:blue",
        alpha=0.45,
        edgecolor="0.25",
        linewidth=0.8,
        hatch="//",
        label="No detected stall",
    )

    ax.hist(
        detected,
        bins=bin_edges,
        density=True,
        color="tab:orange",
        alpha=0.45,
        edgecolor="0.25",
        linewidth=0.8,
        hatch="\\\\",
        label="Detected stall",
    )

    ax.set_xlabel(
        r"Maximum observed $C_L$ [-]"
    )
    ax.set_ylabel("Probability density")
    ax.set_title(
        r"$C_{L,\max}$ distribution "
        "by stall-detection status"
    )
    ax.legend(loc="upper left")

    save_figure(fig, output_path)


def plot_median_lift_polars_by_stall_status(
    df: pd.DataFrame,
    wing_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot median CL polar and interquartile range for both stall groups."""
    plot_df = df.merge(
        wing_df[["Wing_ID", "stall_detected"]],
        on="Wing_ID",
        how="inner",
    )

    fig, ax = plt.subplots(
        figsize=(7.4, 4.5)
    )

    plot_specs = [
        (
            False,
            "No detected stall",
            "tab:blue",
            "-",
            "o",
        ),
        (
            True,
            "Detected stall",
            "tab:orange",
            "--",
            "s",
        ),
    ]

    for flag, label, color, linestyle, marker in plot_specs:
        group = plot_df.loc[
            plot_df["stall_detected"] == flag
        ]

        summary = (
            group.groupby("AoA")["CL"]
            .agg(
                median="median",
                p25=lambda s: s.quantile(0.25),
                p75=lambda s: s.quantile(0.75),
            )
            .reset_index()
            .sort_values("AoA")
        )

        if summary.empty:
            continue

        ax.fill_between(
            summary["AoA"],
            summary["p25"],
            summary["p75"],
            color=color,
            alpha=0.16,
        )

        ax.plot(
            summary["AoA"],
            summary["median"],
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=3.5,
            linewidth=1.5,
            label=label,
        )

    ax.set_xlabel(
        "Angle of attack [deg]"
    )
    ax.set_ylabel(r"$C_L$ [-]")
    ax.set_title(
        "Median lift polars "
        "by stall-detection status"
    )
    ax.legend(loc="upper left")

    save_figure(fig, output_path)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    INPUT_CSV = Path("./data/uav_aid_1000_wing_polars.csv")

    OUTPUT_DIR = Path("./figures_tables/chapter_73")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    configure_matplotlib()

    # -------------------------------------------------------------------------
    # 1. Load the public 1,000-wing aerodynamic-polar dataset
    # -------------------------------------------------------------------------
    df = prepare_dataframe(pd.read_csv(INPUT_CSV))

    # -------------------------------------------------------------------------
    # 2. Determine stall status and CLmax for each wing
    # -------------------------------------------------------------------------
    wing_df = build_wing_summary(df)

    # -------------------------------------------------------------------------
    # 3. Produce the Section 7.3 figures
    # -------------------------------------------------------------------------
    plot_clmax_by_stall_status(
        wing_df,
        OUTPUT_DIR / "73_CLmax_distribution_by_stall_status_in_public.png",
    )

    plot_median_lift_polars_by_stall_status(
        df,
        wing_df,
        OUTPUT_DIR / "73_stall_detected_vs_not_detected_in_public.png",
    )

    print(f"Public wing-AoA rows: {len(df):,}")
    print(f"Public wings:         {len(wing_df):,}")
    print(f"Outputs saved to:     {OUTPUT_DIR}")