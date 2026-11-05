from __future__ import annotations

from pathlib import Path
from plot_config import configure_matplotlib
from scipy.stats import spearmanr

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# SETTINGS
# =============================================================================

LINEAR_AOA_MIN = -4.0
LINEAR_AOA_MAX = 8.0
MIN_LINEAR_POINTS = 4

N_QUANTILE_BINS = 10



# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def prepare_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Prepare the public 1,000-wing aerodynamic-polar dataset."""
    df = raw_df.copy()

    numeric_columns = [
        "Wing_ID",
        "AoA",
        "CL",
        "CD",
        "AR",
        "Re",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    df = df.dropna(subset=["Wing_ID", "AoA", "CL", "CD"]).copy()

    df["Wing_ID"] = df["Wing_ID"].astype(int)

    df["L_over_D"] = np.where(
        df["CD"] != 0.0,
        df["CL"] / df["CD"],
        np.nan,
    )

    df = df.replace([np.inf, -np.inf], np.nan)

    return df


def fit_lift_curve_slope(group: pd.DataFrame) -> float:
    """Calculate CL-alpha over the retained -4 to 8 deg linear range."""
    linear = group[(group["AoA"] >= LINEAR_AOA_MIN)
                   & (group["AoA"] <= LINEAR_AOA_MAX)
    ].dropna(subset=["AoA", "CL"])

    if (
        len(linear) < MIN_LINEAR_POINTS
        or linear["AoA"].nunique() < 2
    ):
        return np.nan

    slope, _ = np.polyfit(
        linear["AoA"].to_numpy(dtype=float),
        linear["CL"].to_numpy(dtype=float),
        1,
    )

    return float(slope * 180.0 / np.pi)


def build_wing_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Create one summary row per wing with the metrics used in Section 7.4."""
    rows = []

    for wing_id, group in df.groupby("Wing_ID", sort=True):
        g = group.sort_values("AoA").copy()
        
        cd_min_index = g["CD"].idxmin()
        valid_ld = g.dropna(subset=["L_over_D"])

        rows.append(
            {
                "Wing_ID": int(wing_id),
                "AR": float(g["AR"].iloc[0]) if "AR" in g.columns else np.nan,
                "Re": float(g["Re"].iloc[0]) if "Re" in g.columns else np.nan,
                "CD_min": float(g.loc[cd_min_index, "CD"]),
                "L_D_max": (
                    float(valid_ld["L_over_D"].max())
                    if not valid_ld.empty
                    else np.nan
                ),
                "CL_alpha_per_rad": fit_lift_curve_slope(g),
            }
        )

    return pd.DataFrame(rows)


def build_quantile_binned_summary(
    wing_df: pd.DataFrame,
    x_column: str,
    y_column: str,
    relationship_name: str,
    n_bins: int = N_QUANTILE_BINS,
) -> pd.DataFrame:
    
    """
    Build quantile-binned statistics for one x-y relationship.
    """
    data = (
        wing_df[[x_column, y_column]]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
        .copy()
    )

    if data.empty:
        return pd.DataFrame()

    data = data[
        np.isfinite(data[x_column])
        & np.isfinite(data[y_column])
    ].copy()

    if x_column == "Re":
        data = data[data[x_column] > 0.0].copy()

    if data.empty:
        return pd.DataFrame()

    if len(data) < n_bins:
        n_bins = max(1, len(data))

    data["quantile_bin"] = pd.qcut(
        data[x_column],
        q=n_bins,
        labels=False,
        duplicates="drop",
    )

    rows = []

    for bin_id, group in data.groupby("quantile_bin", sort=True):
        x = group[x_column]
        y = group[y_column]

        rows.append(
            {
                "relationship": relationship_name,
                "x_column": x_column,
                "y_column": y_column,
                "bin_index": int(bin_id),
                "count": int(len(group)),
                "x_min": x.min(),
                "x_p05": x.quantile(0.05),
                "x_p25": x.quantile(0.25),
                "x_median": x.quantile(0.50),
                "x_p75": x.quantile(0.75),
                "x_p95": x.quantile(0.95),
                "x_max": x.max(),
                "y_min": y.min(),
                "y_p05": y.quantile(0.05),
                "y_p25": y.quantile(0.25),
                "y_median": y.quantile(0.50),
                "y_p75": y.quantile(0.75),
                "y_p95": y.quantile(0.95),
                "y_max": y.max(),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("x_median")
        .reset_index(drop=True)
    )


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



def build_spearman_associations(
    wing_df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate Spearman associations for the three plotted relationships."""
    relationships = [
        (
            "Lift-curve slope versus aspect ratio",
            "AR",
            "CL_alpha_per_rad",
            "positive",
        ),
        (
            "Maximum L/D versus aspect ratio",
            "AR",
            "L_D_max",
            "positive",
        ),
        (
            "Minimum drag versus Reynolds number",
            "Re",
            "CD_min",
            "negative",
        ),
    ]

    rows = []

    for relationship, x_column, y_column, expected_direction in relationships:
        data = (
            wing_df[[x_column, y_column]]
            .apply(pd.to_numeric, errors="coerce")
            .dropna()
        )

        data = data[
            np.isfinite(data[x_column])
            & np.isfinite(data[y_column])
        ]

        if len(data) >= 2:
            rho, p_value = spearmanr(
                data[x_column],
                data[y_column],
            )

            rho = float(rho)
            p_value = float(p_value)
        else:
            rho = np.nan
            p_value = np.nan

        if expected_direction == "positive":
            expected_observed = bool(
                np.isfinite(rho) and rho > 0.0
            )
        else:
            expected_observed = bool(
                np.isfinite(rho) and rho < 0.0
            )

        rows.append(
            {
                "relationship": relationship,
                "x_variable": x_column,
                "y_variable": y_column,
                "count": int(len(data)),
                "spearman_rho": rho,
                "p_value": p_value,
                "expected_direction": expected_direction,
                "expected_direction_observed": expected_observed,
                "interpretation_note": (
                    "Association only; the constrained design space "
                    "contains dependencies between variables."
                ),
            }
        )

    return pd.DataFrame(rows)

# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_quantile_envelope(
    summary_df: pd.DataFrame,
    x_label: str,
    y_label: str,
    title: str,
    output_path: Path,
    log_x: bool = False,
) -> None:
    """Plot median, interquartile range, and 5th-95th percentile envelope."""
    if summary_df.empty:
        return

    x = summary_df["x_median"].to_numpy(dtype=float)

    y_p05 = summary_df["y_p05"].to_numpy(dtype=float)
    y_p25 = summary_df["y_p25"].to_numpy(dtype=float)
    y_median = summary_df["y_median"].to_numpy(dtype=float)
    y_p75 = summary_df["y_p75"].to_numpy(dtype=float)
    y_p95 = summary_df["y_p95"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    ax.fill_between(
        x,
        y_p05,
        y_p95,
        color="0.87",
        label="5th–95th percentile",
    )

    ax.fill_between(
        x,
        y_p25,
        y_p75,
        color="0.67",
        label="Interquartile range",
    )

    ax.plot(
        x,
        y_median,
        color="0.15",
        marker="o",
        markersize=3.5,
        linewidth=1.5,
        label="Median",
    )

    if log_x:
        ax.set_xscale("log")

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.legend(loc="best")

    save_figure(fig, output_path)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    
    # INPUT_CSV = Path("./data/processed_5572_wing_polars.csv")     # This is not available in the public release
    
    INPUT_CSV = Path("./data/uav_aid_1000_wing_polars.csv")
    
    OUTPUT_DIR = Path("./figures_tables/chapter_74")
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    configure_matplotlib()

    # -------------------------------------------------------------------------
    # 1. Load the public 1,000-wing aerodynamic-polar dataset
    # -------------------------------------------------------------------------
    raw_df = pd.read_csv(INPUT_CSV)
    df = prepare_dataframe(raw_df)

    # -------------------------------------------------------------------------
    # 2. Calculate one summary row per wing
    # -------------------------------------------------------------------------
    wing_df = build_wing_metrics(df)

    # -------------------------------------------------------------------------
    # 3. Build quantile-binned trend tables
    # -------------------------------------------------------------------------
    cdmin_re_summary = build_quantile_binned_summary(
        wing_df=wing_df,
        x_column="Re",
        y_column="CD_min",
        relationship_name="CD_min_vs_Re",
    )

    clalpha_ar_summary = build_quantile_binned_summary(
        wing_df=wing_df,
        x_column="AR",
        y_column="CL_alpha_per_rad",
        relationship_name="CL_alpha_vs_AR",
    )

    ldmax_ar_summary = build_quantile_binned_summary(
        wing_df=wing_df,
        x_column="AR",
        y_column="L_D_max",
        relationship_name="L_D_max_vs_AR",
    )

    trend_df = pd.concat(
        [
            cdmin_re_summary,
            clalpha_ar_summary,
            ldmax_ar_summary,
        ],
        ignore_index=True,
    )

    trend_df.to_csv(
        OUTPUT_DIR / "74_aero_design_trends_in_public.csv",
        index=False,
    )
    
    association_df = build_spearman_associations(wing_df)

    association_df.to_csv(OUTPUT_DIR / "74_spearman_associations_in_public.csv", 
                          index=False
                          )
    # -------------------------------------------------------------------------
    # 4. Produce the Chapter 7.4 figures
    # -------------------------------------------------------------------------
    plot_quantile_envelope(
        cdmin_re_summary,
        x_label="Reynolds number [-]",
        y_label=r"$C_{D,\min}$ [-]",
        title="Minimum drag versus Reynolds number",
        output_path=OUTPUT_DIR / "74_CDmin_vs_Re_in_public.png",
        log_x=True,
    )

    plot_quantile_envelope(
        clalpha_ar_summary,
        x_label="Aspect ratio [-]",
        y_label=r"$C_{L\alpha}$ [rad$^{-1}$]",
        title="Lift-curve slope versus aspect ratio",
        output_path=OUTPUT_DIR / "74_CLalpha_vs_AR_in_public.png",
        log_x=False,
    )

    plot_quantile_envelope(
        ldmax_ar_summary,
        x_label="Aspect ratio [-]",
        y_label=r"$(L/D)_{max}$ [-]",
        title="Maximum L/D versus aspect ratio",
        output_path=OUTPUT_DIR / "74_LDmax_vs_AR_in_public.png",
        log_x=False,
    )

    print(f"Input CSV: {INPUT_CSV}")
    print(f"Public wing-AoA rows: {len(df):,}")
    print(f"Public wings: {len(wing_df):,}")
    print(f"Outputs saved to: {OUTPUT_DIR}")