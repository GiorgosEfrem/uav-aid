from __future__ import annotations

from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# ANALYSIS SETTINGS
# =============================================================================

LINEAR_AOA_MIN = -4.0
LINEAR_AOA_MAX = 8.0
MIN_LINEAR_POINTS = 4

ZERO_LIFT_CFD_MIN_AOA = -4.0
ZERO_LIFT_SEARCH_MAX_AOA = 8.0
ZERO_LIFT_EXTRAPOLATION_MIN_AOA = -6.0
ZERO_LIFT_EXTRAPOLATION_FIT_MAX_AOA = 4.0
ZERO_LIFT_EXTRAPOLATION_MIN_POINTS = 3
ZERO_LIFT_EXTRAPOLATION_MIN_R2 = 0.98

DRAG_POLAR_AOA_MIN = -2.0
DRAG_POLAR_AOA_MAX = 10.0
MIN_DRAG_POLAR_POINTS = 4

ZERO_MOMENT_CFD_MIN_AOA = -4.0
ZERO_MOMENT_SEARCH_MAX_AOA = 8.0

ZERO_MOMENT_EXTRAPOLATION_MIN_AOA = -6.0
ZERO_MOMENT_EXTRAPOLATION_FIT_MAX_AOA = 4.0
ZERO_MOMENT_EXTRAPOLATION_MIN_POINTS = 3
ZERO_MOMENT_EXTRAPOLATION_MIN_R2 = 0.98
ZERO_MOMENT_MIN_ABS_SLOPE = 1.0e-5

HELMHOLD_DIEDERICH_K = 0.915
TWO_PI_LIFT_SLOPE = 2.0 * np.pi

HISTOGRAM_BINS = 32
ZERO_LIFT_BIN_WIDTH = 0.25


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

def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return the coefficient of determination."""
    if len(y_true) < 2:
        return np.nan

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot <= 0:
        return np.nan

    return float(1.0 - ss_res / ss_tot)


def fit_line(x: pd.Series, y: pd.Series) -> dict:
    """Fit y = slope*x + intercept."""
    data = pd.DataFrame(
        {
            "x": pd.to_numeric(x, errors="coerce"),
            "y": pd.to_numeric(y, errors="coerce"),
        }
    ).dropna()

    if len(data) < 2 or data["x"].nunique() < 2:
        return {
            "slope": np.nan,
            "intercept": np.nan,
            "r2": np.nan,
            "n": len(data),
        }

    x_values = data["x"].to_numpy(dtype=float)
    y_values = data["y"].to_numpy(dtype=float)

    slope, intercept = np.polyfit(x_values, y_values, 1)
    prediction = slope * x_values + intercept

    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": r_squared(y_values, prediction),
        "n": len(data),
    }


def estimate_zero_lift_aoa(group: pd.DataFrame) -> dict:
    """
    Estimate zero-lift AoA.

    1. Interpolate between adjacent CFD points that bracket CL = 0.
    2. If no crossing is present, permit limited extrapolation only over
       -6 <= alpha_0L < -4 deg using the low-AoA linear trend.
    """
    data = (
        group[["AoA", "CL"]]
        .dropna()
        .sort_values("AoA")
        .drop_duplicates(subset="AoA", keep="first")
        .reset_index(drop=True)
    )

    result = {
        "zero_lift_AoA_deg": np.nan,
        "zero_lift_method": "unavailable",
    }

    interpolation_data = data[
        (data["AoA"] >= ZERO_LIFT_CFD_MIN_AOA)
        & (data["AoA"] <= ZERO_LIFT_SEARCH_MAX_AOA)
    ].reset_index(drop=True)

    exact_zero = interpolation_data[
        np.isclose(interpolation_data["CL"], 0.0, atol=1.0e-12)
    ]

    if not exact_zero.empty:
        result["zero_lift_AoA_deg"] = float(exact_zero.iloc[0]["AoA"])
        result["zero_lift_method"] = "interpolated"
        return result

    for i in range(len(interpolation_data) - 1):
        alpha_1 = float(interpolation_data.loc[i, "AoA"])
        alpha_2 = float(interpolation_data.loc[i + 1, "AoA"])
        cl_1 = float(interpolation_data.loc[i, "CL"])
        cl_2 = float(interpolation_data.loc[i + 1, "CL"])

        if cl_1 * cl_2 < 0.0:
            alpha_zero = (
                alpha_1
                - cl_1 * (alpha_2 - alpha_1) / (cl_2 - cl_1)
            )

            result["zero_lift_AoA_deg"] = float(alpha_zero)
            result["zero_lift_method"] = "interpolated"
            return result

    fit_data = data[
        (data["AoA"] >= ZERO_LIFT_CFD_MIN_AOA)
        & (data["AoA"] <= ZERO_LIFT_EXTRAPOLATION_FIT_MAX_AOA)
    ].copy()

    has_minus_four = np.isclose(
        fit_data["AoA"],
        ZERO_LIFT_CFD_MIN_AOA,
        atol=1.0e-8,
    ).any()

    if (
        len(fit_data) < ZERO_LIFT_EXTRAPOLATION_MIN_POINTS
        or not has_minus_four
    ):
        return result

    fit = fit_line(fit_data["AoA"], fit_data["CL"])

    if (
        not np.isfinite(fit["slope"])
        or not np.isfinite(fit["intercept"])
        or not np.isfinite(fit["r2"])
        or fit["slope"] <= 0.0
        or fit["r2"] < ZERO_LIFT_EXTRAPOLATION_MIN_R2
    ):
        return result

    cl_at_minus_four = float(
        fit_data.loc[
            np.isclose(
                fit_data["AoA"],
                ZERO_LIFT_CFD_MIN_AOA,
                atol=1.0e-8,
            ),
            "CL",
        ].mean()
    )

    if cl_at_minus_four <= 0.0:
        return result

    alpha_zero = -fit["intercept"] / fit["slope"]

    if (
        ZERO_LIFT_EXTRAPOLATION_MIN_AOA
        <= alpha_zero
        < ZERO_LIFT_CFD_MIN_AOA
    ):
        result["zero_lift_AoA_deg"] = float(alpha_zero)
        result["zero_lift_method"] = "limited_extrapolation"

    return result


def estimate_zero_moment_aoa(group: pd.DataFrame) -> dict:
    """
    Estimate zero-moment AoA.

    1. Interpolate between adjacent retained CFD points that bracket Cm_c4 = 0.
    2. If no crossing is available, permit limited extrapolation only over
       -6 <= alpha_Cm0 < -4 deg from the low-AoA linear trend.
    """
    data = (
        group[["AoA", "Cm_c4"]]
        .dropna()
        .sort_values("AoA")
        .drop_duplicates(subset="AoA", keep="first")
        .reset_index(drop=True)
    )

    result = {
        "zero_moment_AoA_deg": np.nan,
        "zero_moment_method": "unavailable",
        "lower_AoA_deg": np.nan,
        "upper_AoA_deg": np.nan,
    }

    # -------------------------------------------------------------------------
    # Interpolation between retained CFD points
    # -------------------------------------------------------------------------
    interpolation_data = data[
        (data["AoA"] >= ZERO_MOMENT_CFD_MIN_AOA)
        & (data["AoA"] <= ZERO_MOMENT_SEARCH_MAX_AOA)
    ].reset_index(drop=True)

    exact_zero = interpolation_data[
        np.isclose(interpolation_data["Cm_c4"], 0.0, atol=1.0e-12)
    ]

    if not exact_zero.empty:
        alpha_zero = float(exact_zero.iloc[0]["AoA"])

        result.update(
            {
                "zero_moment_AoA_deg": alpha_zero,
                "zero_moment_method": "interpolated",
                "lower_AoA_deg": alpha_zero,
                "upper_AoA_deg": alpha_zero,
            }
        )
        return result

    for i in range(len(interpolation_data) - 1):
        alpha_1 = float(interpolation_data.loc[i, "AoA"])
        alpha_2 = float(interpolation_data.loc[i + 1, "AoA"])

        cm_1 = float(interpolation_data.loc[i, "Cm_c4"])
        cm_2 = float(interpolation_data.loc[i + 1, "Cm_c4"])

        if cm_1 * cm_2 < 0.0:
            alpha_zero = (
                alpha_1
                - cm_1 * (alpha_2 - alpha_1) / (cm_2 - cm_1)
            )

            result.update(
                {
                    "zero_moment_AoA_deg": float(alpha_zero),
                    "zero_moment_method": "interpolated",
                    "lower_AoA_deg": alpha_1,
                    "upper_AoA_deg": alpha_2,
                }
            )
            return result

    # -------------------------------------------------------------------------
    # Limited extrapolation below -4 deg
    # -------------------------------------------------------------------------
    fit_data = data[
        (data["AoA"] >= ZERO_MOMENT_CFD_MIN_AOA)
        & (data["AoA"] <= ZERO_MOMENT_EXTRAPOLATION_FIT_MAX_AOA)
    ].copy()

    has_minus_four = np.isclose(
        fit_data["AoA"],
        ZERO_MOMENT_CFD_MIN_AOA,
        atol=1.0e-8,
    ).any()

    if (
        len(fit_data) < ZERO_MOMENT_EXTRAPOLATION_MIN_POINTS
        or not has_minus_four
    ):
        return result

    fit = fit_line(
        fit_data["AoA"],
        fit_data["Cm_c4"],
    )

    if (
        not np.isfinite(fit["slope"])
        or not np.isfinite(fit["intercept"])
        or not np.isfinite(fit["r2"])
        or abs(fit["slope"]) < ZERO_MOMENT_MIN_ABS_SLOPE
        or fit["r2"] < ZERO_MOMENT_EXTRAPOLATION_MIN_R2
    ):
        return result

    alpha_zero = -fit["intercept"] / fit["slope"]

    if (
        ZERO_MOMENT_EXTRAPOLATION_MIN_AOA
        <= alpha_zero
        < ZERO_MOMENT_CFD_MIN_AOA
    ):
        result.update(
            {
                "zero_moment_AoA_deg": float(alpha_zero),
                "zero_moment_method": "limited_extrapolation",
            }
        )

    return result


def prepare_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Prepare the filtered wing-AoA dataset for polar analysis."""
    df = raw_df.copy()

    numeric_columns = [
        "Wing_ID",
        "AoA",
        "CL",
        "CD",
        "Cm_c4",
        "AR",
        "MAC",
        "Re",
        "Velocity",
        "b_1",
        "b_2",
        "sweep_1",
        "sweep_2",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(
        subset=["Wing_ID", "AoA", "CL", "CD", "Cm_c4"]
    ).copy()

    df["Wing_ID"] = df["Wing_ID"].astype(int)

    df["L_over_D"] = np.where(
        df["CD"] != 0.0,
        df["CL"] / df["CD"],
        np.nan,
    )

    df = df.replace([np.inf, -np.inf], np.nan)

    return df


def make_polar_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate the principal aerodynamic characteristics of each retained polar.

    The output intentionally retains interpretable quantities describing:
    - lift behavior,
    - drag behavior and the CL-CD polar,
    - pitching-moment behavior and trim,
    - aerodynamic efficiency,
    - principal geometry/operating quantities,
    - CFD/theoretical lift-curve-slope comparison.
    """
    rows = []

    for wing_id, group in df.groupby("Wing_ID", sort=True):
        g = group.sort_values("AoA").copy()

        row = {
            "Wing_ID": int(wing_id),
            "filtered_aoa_count": int(len(g)),
            "filtered_aoa_min_deg": float(g["AoA"].min()),
            "filtered_aoa_max_deg": float(g["AoA"].max()),
        }

        # =====================================================================
        # LIFT CHARACTERISTICS
        # =====================================================================

        cl_max_index = g["CL"].idxmax()

        row["CL_max"] = float(g.loc[cl_max_index, "CL"])
        row["AoA_at_CL_max_deg"] = float(
            g.loc[cl_max_index, "AoA"]
        )

        # Linear lift range.
        linear_region = g[
            (g["AoA"] >= LINEAR_AOA_MIN)
            & (g["AoA"] <= LINEAR_AOA_MAX)
        ].copy()

        if len(linear_region) >= MIN_LINEAR_POINTS:
            cl_fit = fit_line(
                linear_region["AoA"],
                linear_region["CL"],
            )
        else:
            cl_fit = {
                "slope": np.nan,
                "intercept": np.nan,
                "r2": np.nan,
                "n": len(linear_region),
            }

        row["CL_alpha_per_rad"] = (
            cl_fit["slope"] * 180.0 / np.pi
            if np.isfinite(cl_fit["slope"])
            else np.nan
        )

        row["CL_linear_R2"] = cl_fit["r2"]

        zero_lift = estimate_zero_lift_aoa(g)

        row["zero_lift_AoA_deg"] = (
            zero_lift["zero_lift_AoA_deg"]
        )
        row["zero_lift_method"] = (
            zero_lift["zero_lift_method"]
        )

        # =====================================================================
        # DRAG CHARACTERISTICS
        # =====================================================================

        cd_min_index = g["CD"].idxmin()

        row["CD_min"] = float(
            g.loc[cd_min_index, "CD"]
        )
        row["AoA_at_CD_min_deg"] = float(
            g.loc[cd_min_index, "AoA"]
        )

        # CL corresponding to the actual minimum-drag CFD point.
        row["CL_at_CDmin"] = float(
            g.loc[cd_min_index, "CL"]
        )

        # Parabolic drag polar:
        #
        #     CD = CD0 + k CL^2
        #
        drag_region = g[
            (g["AoA"] >= DRAG_POLAR_AOA_MIN)
            & (g["AoA"] <= DRAG_POLAR_AOA_MAX)
        ].dropna(subset=["CL", "CD"])

        if len(drag_region) >= MIN_DRAG_POLAR_POINTS:
            drag_fit = fit_line(
                drag_region["CL"] ** 2,
                drag_region["CD"],
            )
        else:
            drag_fit = {
                "slope": np.nan,
                "intercept": np.nan,
                "r2": np.nan,
                "n": len(drag_region),
            }

        row["drag_polar_k"] = drag_fit["slope"]
        row["CD0_drag_polar"] = drag_fit["intercept"]
        row["drag_polar_R2"] = drag_fit["r2"]

        # =====================================================================
        # PITCHING-MOMENT CHARACTERISTICS
        # =====================================================================

        if len(linear_region) >= MIN_LINEAR_POINTS:

            # Cm versus AoA.
            cm_aoa_fit = fit_line(
                linear_region["AoA"],
                linear_region["Cm_c4"],
            )

            # Cm versus CL.
            cm_cl_fit = fit_line(
                linear_region["CL"],
                linear_region["Cm_c4"],
            )

        else:
            cm_aoa_fit = {
                "slope": np.nan,
                "intercept": np.nan,
                "r2": np.nan,
                "n": len(linear_region),
            }

            cm_cl_fit = cm_aoa_fit.copy()

        row["dCm_c4_dAoA_per_deg"] = (
            cm_aoa_fit["slope"]
        )
        row["Cm_c4_at_AoA0"] = (
            cm_aoa_fit["intercept"]
        )
        row["Cm_AoA_linear_R2"] = (
            cm_aoa_fit["r2"]
        )

        row["dCm_c4_dCL"] = (
            cm_cl_fit["slope"]
        )
        row["Cm_CL_linear_R2"] = (
            cm_cl_fit["r2"]
        )

        # ---------------------------------------------------------------------
        # Zero-moment AoA and corresponding CL
        # ---------------------------------------------------------------------

        zero_moment = estimate_zero_moment_aoa(g)

        zero_moment_aoa = (
            zero_moment["zero_moment_AoA_deg"]
        )

        row["zero_moment_AoA_deg"] = (
            zero_moment_aoa
        )
        row["zero_moment_method"] = (
            zero_moment["zero_moment_method"]
        )

        row["CL_at_zero_moment"] = np.nan

        if zero_moment["zero_moment_method"] == "interpolated":

            lower_aoa = zero_moment["lower_AoA_deg"]
            upper_aoa = zero_moment["upper_AoA_deg"]

            lower_row = g[
                np.isclose(g["AoA"], lower_aoa)
            ]
            upper_row = g[
                np.isclose(g["AoA"], upper_aoa)
            ]

            if not lower_row.empty and not upper_row.empty:

                cl_lower = float(
                    lower_row.iloc[0]["CL"]
                )
                cl_upper = float(
                    upper_row.iloc[0]["CL"]
                )

                if np.isclose(lower_aoa, upper_aoa):
                    row["CL_at_zero_moment"] = cl_lower

                else:
                    row["CL_at_zero_moment"] = (
                        cl_lower
                        + (
                            (zero_moment_aoa - lower_aoa)
                            / (upper_aoa - lower_aoa)
                        )
                        * (cl_upper - cl_lower)
                    )

        elif (
            zero_moment["zero_moment_method"]
            == "limited_extrapolation"
            and np.isfinite(cl_fit["slope"])
            and np.isfinite(cl_fit["intercept"])
            and np.isfinite(cl_fit["r2"])
            and cl_fit["r2"]
            >= ZERO_MOMENT_EXTRAPOLATION_MIN_R2
        ):
            row["CL_at_zero_moment"] = (
                cl_fit["slope"] * zero_moment_aoa
                + cl_fit["intercept"]
            )

        # =====================================================================
        # AERODYNAMIC EFFICIENCY
        # =====================================================================

        valid_ld = g.dropna(subset=["L_over_D"])

        if not valid_ld.empty:
            ld_max_index = valid_ld["L_over_D"].idxmax()

            row["L_D_max"] = float(
                valid_ld.loc[ld_max_index, "L_over_D"]
            )
            row["AoA_at_L_D_max_deg"] = float(
                valid_ld.loc[ld_max_index, "AoA"]
            )

        else:
            row["L_D_max"] = np.nan
            row["AoA_at_L_D_max_deg"] = np.nan

        # =====================================================================
        # GEOMETRY AND OPERATING CONDITION
        # =====================================================================

        first = g.iloc[0]

        row["AR"] = first.get("AR", np.nan)
        row["MAC"] = first.get("MAC", np.nan)
        row["Re"] = first.get("Re", np.nan)
        row["Velocity"] = first.get("Velocity", np.nan)

        if "Wingspan" in g.columns:
            row["Wingspan"] = first.get(
                "Wingspan",
                np.nan,
            )

        elif "b_2" in g.columns:
            row["Wingspan"] = (
                2.0 * first.get("b_2", np.nan)
            )

        else:
            row["Wingspan"] = np.nan

        # Span-weighted mean sweep.
        if all(
            column in g.columns
            for column in [
                "b_1",
                "b_2",
                "sweep_1",
                "sweep_2",
            ]
        ):
            b_1 = first["b_1"]
            b_2 = first["b_2"]

            if (
                np.isfinite(b_1)
                and np.isfinite(b_2)
                and b_2 > 0
                and b_2 >= b_1
            ):
                section_1_span = b_1
                section_2_span = b_2 - b_1

                row["mean_sweep_span_weighted"] = (
                    first["sweep_1"] * section_1_span
                    + first["sweep_2"] * section_2_span
                ) / b_2

            else:
                row["mean_sweep_span_weighted"] = np.nan

        else:
            row["mean_sweep_span_weighted"] = np.nan

        rows.append(row)

    polar_df = pd.DataFrame(rows)

    # =========================================================================
    # HELMBOLD-DIEDERICH LIFT-CURVE SLOPE
    # =========================================================================

    ar = pd.to_numeric(
        polar_df["AR"],
        errors="coerce",
    )

    sweep_deg = pd.to_numeric(
        polar_df["mean_sweep_span_weighted"],
        errors="coerce",
    )

    sweep_rad = np.deg2rad(sweep_deg)

    valid = (
        ar.notna()
        & (ar > 0.0)
        & sweep_deg.notna()
    )

    denominator = (
        2.0
        + np.sqrt(
            4.0
            + (ar / HELMHOLD_DIEDERICH_K) ** 2
            * (1.0 + np.tan(sweep_rad) ** 2)
        )
    )

    polar_df["CL_alpha_HD_per_rad"] = np.nan

    polar_df.loc[
        valid,
        "CL_alpha_HD_per_rad",
    ] = (
        2.0
        * np.pi
        * ar[valid]
        / denominator[valid]
    )

    polar_df["CL_alpha_CFD_to_HD_ratio"] = (
        polar_df["CL_alpha_per_rad"]
        / polar_df["CL_alpha_HD_per_rad"]
    )

    # =========================================================================
    # FINAL COLUMN ORDER
    # =========================================================================

    output_columns = [
        "Wing_ID",
        "filtered_aoa_count",
        "filtered_aoa_min_deg",
        "filtered_aoa_max_deg",

        "CL_max",
        "AoA_at_CL_max_deg",
        "CL_alpha_per_rad",
        "CL_linear_R2",
        "zero_lift_AoA_deg",
        "zero_lift_method",
        "CL_at_zero_moment",
        "CL_at_CDmin",

        "CD_min",
        "AoA_at_CD_min_deg",
        "drag_polar_k",
        "CD0_drag_polar",
        "drag_polar_R2",

        "dCm_c4_dAoA_per_deg",
        "Cm_c4_at_AoA0",
        "Cm_AoA_linear_R2",
        "dCm_c4_dCL",
        "Cm_CL_linear_R2",
        "zero_moment_AoA_deg",
        "zero_moment_method",

        "L_D_max",
        "AoA_at_L_D_max_deg",

        "AR",
        "MAC",
        "Re",
        "Velocity",
        "Wingspan",
        "mean_sweep_span_weighted",

        "CL_alpha_HD_per_rad",
        "CL_alpha_CFD_to_HD_ratio",
    ]

    return (
        polar_df[output_columns]
        .sort_values("Wing_ID")
        .reset_index(drop=True)
    )


def make_distribution_summary(polar_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize the four quantities displayed in the Section 7.2 figures."""
    metrics = [
        "CL_alpha_per_rad",
        "zero_lift_AoA_deg",
        "CD_min",
        "L_D_max",
    ]

    rows = []

    for metric in metrics:
        values = pd.to_numeric(
            polar_df[metric],
            errors="coerce",
        ).dropna()

        rows.append(
            {
                "metric": metric,
                "count": int(len(values)),
                "mean": values.mean(),
                "std": values.std(),
                "min": values.min(),
                "p05": values.quantile(0.05),
                "p25": values.quantile(0.25),
                "median": values.quantile(0.50),
                "p75": values.quantile(0.75),
                "p95": values.quantile(0.95),
                "max": values.max(),
            }
        )

    return pd.DataFrame(rows)


def save_figure(fig, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_cl_alpha_distribution(
    polar_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Compare CFD-derived and Helmbold-Diederich lift-curve slopes."""
    comparison = polar_df[
        ["CL_alpha_per_rad", "CL_alpha_HD_per_rad"]
    ].dropna()

    if comparison.empty:
        return

    cfd = comparison["CL_alpha_per_rad"]
    theory = comparison["CL_alpha_HD_per_rad"]

    combined = pd.concat([cfd, theory], ignore_index=True)

    x_min = max(0.0, float(combined.min()) - 0.2)
    x_max = max(float(combined.max()), TWO_PI_LIFT_SLOPE) + 0.2

    bins = np.linspace(
        x_min,
        x_max,
        HISTOGRAM_BINS + 1,
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.4))

    ax.hist(
        cfd,
        bins=bins,
        weights=np.ones(len(cfd)) / len(cfd),
        color="0.80",
        edgecolor="0.35",
        linewidth=0.7,
        label="CFD-derived",
    )

    ax.hist(
        theory,
        bins=bins,
        weights=np.ones(len(theory)) / len(theory),
        histtype="step",
        color="red",
        linewidth=1.7,
        label=(
            "Helmbold–Diederich theory "
            rf"($k={HELMHOLD_DIEDERICH_K:.1f}$)"
        ),
    )

    cfd_median = float(cfd.median())
    theory_median = float(theory.median())

    ax.axvline(
        cfd_median,
        color="0.25",
        linestyle=":",
        linewidth=1.3,
        label=f"CFD median = {cfd_median:.2f}",
    )

    ax.axvline(
        theory_median,
        color="red",
        linestyle="--",
        linewidth=1.3,
        label=f"Theory median = {theory_median:.2f}",
    )

    ax.axvline(
        TWO_PI_LIFT_SLOPE,
        color="black",
        linestyle="-.",
        linewidth=1.3,
        label=r"Ideal 2D slope: $2\pi$ rad$^{-1}$",
    )

    ax.set_xlim(x_min, x_max)
    ax.set_xlabel(r"$C_{L\alpha}$ [rad$^{-1}$]")
    ax.set_ylabel("Relative frequency")
    ax.set_title("Lift-curve slope distribution")
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        fontsize=8.5,
        handlelength=1.5,
        handletextpad=0.45,
        labelspacing=0.25,
        borderpad=0.35,
        borderaxespad=0.0,
        frameon=True,
        framealpha=0.88,
        facecolor="white",
        edgecolor="0.65",
    )

    save_figure(fig, output_path)


def plot_zero_lift_distribution(
    polar_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot interpolated and limited-extrapolation zero-lift angles."""
    interpolated = polar_df.loc[
        polar_df["zero_lift_method"] == "interpolated",
        "zero_lift_AoA_deg",
    ].dropna()

    extrapolated = polar_df.loc[
        polar_df["zero_lift_method"] == "limited_extrapolation",
        "zero_lift_AoA_deg",
    ].dropna()

    if interpolated.empty and extrapolated.empty:
        return

    all_values = pd.concat(
        [interpolated, extrapolated],
        ignore_index=True,
    )

    displayed_max = max(
        4.0,
        math.ceil(float(all_values.max()) * 2.0) / 2.0 + 0.5,
    )
    displayed_max = min(
        displayed_max,
        ZERO_LIFT_SEARCH_MAX_AOA,
    )

    bins = np.arange(
        ZERO_LIFT_EXTRAPOLATION_MIN_AOA,
        displayed_max + ZERO_LIFT_BIN_WIDTH,
        ZERO_LIFT_BIN_WIDTH,
    )

    fig, ax = plt.subplots(figsize=(7.0, 4.2))

    ax.hist(
        [interpolated, extrapolated],
        bins=bins,
        stacked=True,
        color=["0.72", "0.90"],
        edgecolor="0.30",
        linewidth=0.65,
        label=[
            f"Interpolated from CFD points, n={len(interpolated)}",
            (
                "Limited extrapolation "
                r"($-6^\circ \leq \alpha_{0L} < -4^\circ$), "
                f"n={len(extrapolated)}"
            ),
        ],
    )

    median = float(all_values.median())

    ax.axvline(
        median,
        color="0.15",
        linestyle=":",
        linewidth=1.4,
        label=f"Overall median = {median:.3f}°",
    )

    ax.axvline(
        ZERO_LIFT_CFD_MIN_AOA,
        color="0.15",
        linestyle="--",
        linewidth=1.2,
        label=r"Minimum simulated AoA: $-4^\circ$",
    )

    ax.set_xlim(
        ZERO_LIFT_EXTRAPOLATION_MIN_AOA,
        displayed_max,
    )
    ax.set_xlabel("Zero-lift angle of attack [deg]")
    ax.set_ylabel("Number of wings")
    ax.set_title("Zero-lift angle distribution")
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        fontsize=8.5,
        handlelength=1.5,
        handletextpad=0.45,
        labelspacing=0.25,
        borderpad=0.35,
        borderaxespad=0.0,
        frameon=True,
        framealpha=0.88,
        facecolor="white",
        edgecolor="0.65",
    )

    save_figure(fig, output_path)


def plot_cd_min_distribution(
    polar_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot the central 99% of the minimum-drag distribution."""
    values = pd.to_numeric(
        polar_df["CD_min"],
        errors="coerce",
    ).dropna()

    values = values[values > 0.0]

    if values.empty:
        return

    display_limit = float(values.quantile(0.99))
    displayed = values[values <= display_limit]
    upper_tail_count = int((values > display_limit).sum())

    median = float(values.median())
    p05 = float(values.quantile(0.05))
    p95 = float(values.quantile(0.95))

    fig, ax = plt.subplots(figsize=(7.0, 4.2))

    ax.hist(
        displayed,
        bins=HISTOGRAM_BINS,
        color="0.80",
        edgecolor="0.35",
        linewidth=0.7,
    )

    ax.axvline(
        median,
        color="0.20",
        linestyle=":",
        linewidth=1.4,
        label=f"Median = {median:.4f}",
    )

    ax.axvline(
        p05,
        color="0.45",
        linestyle="--",
        linewidth=1.0,
        label=f"5th–95th percentile = \n({p05:.4f}–{p95:.4f})",
    )

    ax.axvline(
        p95,
        color="0.45",
        linestyle="--",
        linewidth=1.0,
    )

    ax.text(
        0.98,
        0.94,
        (
            f"Displayed: $C_{{D,\\min}} \\leq$ {display_limit:.4f}\n"
            f"Upper-tail cases: {upper_tail_count} "
            f"({100.0 * upper_tail_count / len(values):.1f}%)"
        ),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox={
            "facecolor": "0.97",
            "edgecolor": "0.55",
            "alpha": 0.95,
            "boxstyle": "round,pad=0.3",
        },
    )

    ax.set_xlim(0.0, display_limit)
    ax.set_xlabel(r"$C_{D,\min}$ [-]")
    ax.set_ylabel("Number of wings")
    ax.set_title("Minimum drag-coefficient distribution")
    ax.legend(loc="best")

    save_figure(fig, output_path)


def plot_ld_max_distribution(
    polar_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot the maximum aerodynamic-efficiency distribution."""
    values = pd.to_numeric(
        polar_df["L_D_max"],
        errors="coerce",
    ).dropna()

    if values.empty:
        return

    median = float(values.median())

    fig, ax = plt.subplots(figsize=(7.0, 4.2))

    ax.hist(
        values,
        bins=HISTOGRAM_BINS,
        color="0.80",
        edgecolor="0.35",
        linewidth=0.7,
    )

    ax.axvline(
        median,
        color="0.20",
        linestyle=":",
        linewidth=1.4,
        label=f"Median = {median:.3f}",
    )

    ax.set_xlim(0, 40)
    ax.set_xticks(np.arange(0, 41, 5))
    ax.set_xlabel(r"$(L/D)_{max}$ [-]")
    ax.set_ylabel("Number of wings")
    ax.set_title("Maximum aerodynamic-efficiency distribution")
    ax.legend(loc="upper right")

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
    
    OUTPUT_DIR = Path("./figures_tables/chapter_72")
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
    
    
    # 2. Calculate one set of aerodynamic characteristics per wing
    polar_df = make_polar_metrics(df)

    # 3. Save the compact per-wing table
    polar_df.to_csv(
        OUTPUT_DIR / "72_polar_metrics_public.csv",
        index=False,
    )

    # 4. Save the distribution-summary table used by the figures
    summary_df = make_distribution_summary(polar_df)

    summary_df.to_csv(
        OUTPUT_DIR / "72_polar_distribution_summary_public.csv",
        index=False,
    )

    # 5. Produce the four Chapter 7.2 figures
    plot_cl_alpha_distribution(
        polar_df,
        OUTPUT_DIR / "72_hist_CL_alpha_public.png",
    )

    plot_zero_lift_distribution(
        polar_df,
        OUTPUT_DIR / "72_hist_zero_lift_AoA_public.png",
    )

    plot_cd_min_distribution(
        polar_df,
        OUTPUT_DIR / "72_hist_CD_min_public.png",
    )

    plot_ld_max_distribution(
        polar_df,
        OUTPUT_DIR / "72_hist_L_D_max_public.png",
    )

    print(f"Input CSV: {INPUT_CSV}")
    print(f"Filtered wing-AoA rows: {len(df):,}")
    print(f"Unique wings: {len(polar_df):,}")
    print(f"Outputs saved to: {OUTPUT_DIR}")