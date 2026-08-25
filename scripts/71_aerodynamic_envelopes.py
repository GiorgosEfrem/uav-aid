from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# PLOT SETTINGS
# =============================================================================

PLOT_SPECS = [
    (
        "CL",
        r"$C_L$ [-]",
        "Global Lift-coefficient envelope",
        "71_CL_envelope_vs_AoA_public.png",
    ),
    (
        "CD",
        r"$C_D$ [-]",
        "Global Drag-coefficient envelope",
        "71_CD_envelope_vs_AoA_public.png",
    ),
    (
        "L_over_D",
        r"$L/D$ [-]",
        "Global Aerodynamic-efficiency envelope",
        "71_L_over_D_envelope_vs_AoA_public.png",
    ),
    (
        "Cm_c4",
        r"$C_{M,c/4}$ [-]",
        "Global Pitching-moment envelope",
        "71_CM_c4_envelope_vs_AoA_public.png",
    ),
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

def prepare_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Prepare the aerodynamic quantities used in the global envelopes."""
    df = raw_df.copy()

    numeric_columns = [
        "AoA",
        "CL",
        "CD",
        "Cm_c4",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["Wing_ID"] = pd.to_numeric(df["Wing_ID"], errors="coerce")

    df["L_over_D"] = np.where(
        df["CD"] != 0.0,
        df["CL"] / df["CD"],
        np.nan,
    )

    df = df.replace([np.inf, -np.inf], np.nan)

    return df


def build_aerodynamic_envelope_table(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate per-AoA counts and aerodynamic percentile envelopes."""
    rows = []

    for aoa, group in df.groupby("AoA", sort=True):
        row = {
            "AoA_deg": aoa,
            "rows": len(group),
            "unique_wings": group["Wing_ID"].nunique(),
        }

        for column in ["CL", "CD", "Cm_c4", "L_over_D"]:
            values = pd.to_numeric(
                group[column],
                errors="coerce",
            ).dropna()

            row[f"{column}_p05"] = values.quantile(0.05)
            row[f"{column}_p25"] = values.quantile(0.25)
            row[f"{column}_median"] = values.quantile(0.50)
            row[f"{column}_p75"] = values.quantile(0.75)
            row[f"{column}_p95"] = values.quantile(0.95)

        rows.append(row)

    return pd.DataFrame(rows)


def build_median_table(envelope_df: pd.DataFrame) -> pd.DataFrame:
    """Create the compact per-AoA table used in the manuscript."""
    return envelope_df[
        [
            "AoA_deg",
            "rows",
            "unique_wings",
            "CL_median",
            "CD_median",
            "Cm_c4_median",
            "L_over_D_median",
        ]
    ].copy()


def save_figure(fig, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_aerodynamic_envelope(
    envelope_df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    """Plot median, interquartile range, and 5th-95th percentile envelope."""
    x = envelope_df["AoA_deg"].to_numpy(dtype=float)

    p05 = envelope_df[f"{metric}_p05"].to_numpy(dtype=float)
    p25 = envelope_df[f"{metric}_p25"].to_numpy(dtype=float)
    median = envelope_df[f"{metric}_median"].to_numpy(dtype=float)
    p75 = envelope_df[f"{metric}_p75"].to_numpy(dtype=float)
    p95 = envelope_df[f"{metric}_p95"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    ax.fill_between(
        x,
        p05,
        p95,
        color="0.87",
        label="5th–95th percentile",
    )

    ax.fill_between(
        x,
        p25,
        p75,
        color="0.67",
        label="Interquartile range",
    )

    ax.plot(
        x,
        median,
        color="0.15",
        marker="o",
        markersize=3.5,
        linewidth=1.5,
        label="Median",
    )

    ax.set_title(title)
    ax.set_xlabel("Angle of attack [deg]")
    ax.set_ylabel(ylabel)
    ax.legend(loc="best")

    save_figure(fig, output_path)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    
    
    # from filters import (filter_convergence, 
    #                      filter_mean_yplus, 
    #                      filter_coefficient_outliers)
    
    # INPUT_CSV = Path("./data/processed_filtered_database.csv")   # This is not publicly available
    INPUT_CSV = Path("./data/uav_aid_1000_wing_polars.csv")
    
    OUTPUT_DIR = Path("./figures_tables/chapter_71")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    configure_matplotlib()

    # -------------------------------------------------------------------------
    # 1. Load wing-AoA data
    # -------------------------------------------------------------------------
    
    # # 1. Load all processed wing-AoA solutions
    # df_processed = pd.read_csv(INPUT_CSV)
    
    # # 2. Remove non-converged AoA solutions
    # df_converged = filter_convergence(df_processed)
    
    # # 3. Remove mean-y+ non-compliant solutions
    # df_yplus_compliant = filter_mean_yplus(df_converged)
    
    # # 4. Remove hard-threshold and per-AoA 3-IQR coefficient outliers
    # df_filtered = filter_coefficient_outliers(df_yplus_compliant)
    
    # df = prepare_dataframe(df_filtered)
    
    raw_df = pd.read_csv(INPUT_CSV)
    df = prepare_dataframe(raw_df)

    # -------------------------------------------------------------------------
    # 2. Calculate global per-AoA aerodynamic envelopes
    # -------------------------------------------------------------------------
    envelope_df = build_aerodynamic_envelope_table(df)
    median_df = build_median_table(envelope_df)

    # -------------------------------------------------------------------------
    # 3. Save the Chapter 7.1 tables
    # -------------------------------------------------------------------------
    envelope_df.to_csv(
        OUTPUT_DIR / "71_aerodynamic_envelopes_public.csv",
        index=False,
    )

    median_df.to_csv(
        OUTPUT_DIR / "71_aerodynamic_medians_public.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # 4. Plot CL, CD, L/D, and CM,c/4 envelopes
    # -------------------------------------------------------------------------
    for metric, ylabel, title, filename in PLOT_SPECS:
        plot_aerodynamic_envelope(
            envelope_df,
            metric=metric,
            ylabel=ylabel,
            title=title,
            output_path=OUTPUT_DIR / filename,
        )

    print(f"Input CSV: {INPUT_CSV}")
    print(f"Filtered wing-AoA rows: {len(df):,}")
    print(f"Outputs saved to: {OUTPUT_DIR}")