from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys
import os
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from plot_config import configure_matplotlib

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[1]
print(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT))

from airfoil_bgan.latent_to_coordinates import load_trained_bgan, latent_to_coords, resample_coordinates



# =============================================================================
# SETTINGS
# =============================================================================

N_COMMON_X = 201

LATENT_COLUMNS = [f"z_{i}" for i in range(1, 9)]

STATION_LATENT_COLUMNS = {
    "centerline": [f"lv_1{i}" for i in range(1, 9)],
    "kink": [f"lv_2{i}" for i in range(1, 9)],
    "tip": [f"lv_3{i}" for i in range(1, 9)],
}

DESCRIPTOR_COLUMNS = [
    "absolute_camber_area",
    "camber_at_70c",
    "camber_at_90c",
    "leading_edge_radius_approx",
    "max_abs_camber",
    "max_camber",
    "max_thickness",
    "min_camber",
    "reflex_strength",
    "signed_camber_area",
    "thickness_area",
    "trailing_edge_angle_deg",
    "trailing_edge_thickness",
    "x_at_max_camber",
    "x_at_max_thickness",
    "x_at_min_camber",
]

CLUSTER_FEATURES = [
    "max_thickness",
    "x_at_max_thickness",
    "max_camber",
    "x_at_max_camber",
    "min_camber",
    "leading_edge_radius_approx",
    "trailing_edge_angle_deg",
    "signed_camber_area",
    "reflex_strength",
]


# =============================================================================
# AIRFOIL DESCRIPTORS
# =============================================================================

def leading_edge_radius(x, y_upper, y_lower):
    half_thickness = 0.5 * (y_upper - y_lower)
    i = np.where((x > 0.0) & (x <= 0.04))[0][:3]

    p1 = np.array([x[i[0]], half_thickness[i[0]]])
    p2 = np.array([x[i[1]], half_thickness[i[1]]])
    p3 = np.array([x[i[2]], half_thickness[i[2]]])

    a = np.linalg.norm(p2 - p3)
    b = np.linalg.norm(p1 - p3)
    c = np.linalg.norm(p1 - p2)
    twice_area = abs((p2[0] - p1[0]) * (p3[1] - p1[1])
                     - (p2[1] - p1[1]) * (p3[0] - p1[0]))

    return a * b * c / (2.0 * twice_area)


def calculate_descriptors(x, y_upper, y_lower):
    thickness = y_upper - y_lower
    camber = 0.5 * (y_upper + y_lower)

    i_tmax = np.argmax(thickness)
    i_cmax = np.argmax(camber)
    i_cmin = np.argmin(camber)

    camber_70 = np.interp(0.70, x, camber)
    camber_90 = np.interp(0.90, x, camber)

    upper_te_slope = np.polyfit(x[-8:], y_upper[-8:], 1)[0]
    lower_te_slope = np.polyfit(x[-8:], y_lower[-8:], 1)[0]

    return {
        "absolute_camber_area": np.trapz(np.abs(camber), x),
        "camber_at_70c": camber_70,
        "camber_at_90c": camber_90,
        "leading_edge_radius_approx": leading_edge_radius(x, y_upper, y_lower),
        "max_abs_camber": np.max(np.abs(camber)),
        "max_camber": camber[i_cmax],
        "max_thickness": thickness[i_tmax],
        "min_camber": camber[i_cmin],
        "reflex_strength": camber_90 - camber_70,
        "signed_camber_area": np.trapz(camber, x),
        "thickness_area": np.trapz(thickness, x),
        "trailing_edge_angle_deg": np.degrees(np.arctan(upper_te_slope) - np.arctan(lower_te_slope)),
        "trailing_edge_thickness": thickness[-1],
        "x_at_max_camber": x[i_cmax],
        "x_at_max_thickness": x[i_tmax],
        "x_at_min_camber": x[i_cmin],
    }


# =============================================================================
# AIRFOILS
# =============================================================================

def build_airfoil_registry(wing_df):
    frames = []

    for station, source_columns in STATION_LATENT_COLUMNS.items():
        station_df = wing_df[["Wing_ID"] + source_columns].copy()
        station_df.columns = ["Wing_ID"] + LATENT_COLUMNS
        station_df["station"] = station
        frames.append(station_df)

    return pd.concat(frames, ignore_index=True)


def decode_airfoils(airfoil_df, bgan, noise_vectors, x_common):
    descriptors = []
    y_upper_all = []
    y_lower_all = []

    for i, row in enumerate(airfoil_df.itertuples(index=False)):
        latent_vector = np.array(
            [getattr(row, latent) for latent in LATENT_COLUMNS],
            dtype=float,
        )

        coordinates = latent_to_coords(latent_vector, bgan, noise_vectors)
        _, y_upper, y_lower = resample_coordinates(coordinates, x_common)

        record = {
            "Wing_ID": row.Wing_ID,
            "station": row.station,
            "shape_index": i,
        }
        record.update({latent: getattr(row, latent) for latent in LATENT_COLUMNS})
        record.update(calculate_descriptors(x_common, y_upper, y_lower))

        descriptors.append(record)
        y_upper_all.append(y_upper)
        y_lower_all.append(y_lower)

        if (i + 1) % 500 == 0:
            print(f"Decoded {i + 1:,}/{len(airfoil_df):,} airfoils.")

    return (
        pd.DataFrame(descriptors),
        np.asarray(y_upper_all),
        np.asarray(y_lower_all),
    )


# =============================================================================
# UIUC AIRFOILS
# =============================================================================

def read_uiuc_airfoil(path):
    rows = []

    with path.open("r", encoding="utf-8", errors="ignore") as file:
        for line in file:
            parts = line.replace(",", " ").split()

            try:
                rows.append([float(parts[0]), float(parts[1])])
            except (ValueError, IndexError):
                continue

    coordinates = np.asarray(rows)

    trailing_edge = 0.5 * (coordinates[0] + coordinates[-1])
    leading_edge = coordinates[
        np.argmax(np.linalg.norm(coordinates - trailing_edge, axis=1))
    ]

    chord_vector = trailing_edge - leading_edge
    chord = np.linalg.norm(chord_vector)
    angle = np.arctan2(chord_vector[1], chord_vector[0])

    rotation = np.array(
        [
            [np.cos(angle), np.sin(angle)],
            [-np.sin(angle), np.cos(angle)],
        ]
    )

    return ((coordinates - leading_edge) @ rotation.T) / chord


def load_uiuc_airfoils(uiuc_dir, x_common):
    descriptors = []
    y_upper_all = []
    y_lower_all = []

    files = sorted(uiuc_dir.rglob("*.dat"))

    for i, path in enumerate(files):
        try:
            coordinates = read_uiuc_airfoil(path)
            _, y_upper, y_lower = resample_coordinates(coordinates, x_common)
        except Exception:
            continue

        record = {
            "airfoil_id": path.stem,
            "shape_index": len(y_upper_all),
        }
        record.update(calculate_descriptors(x_common, y_upper, y_lower))

        descriptors.append(record)
        y_upper_all.append(y_upper)
        y_lower_all.append(y_lower)

    return (
        pd.DataFrame(descriptors),
        np.asarray(y_upper_all),
        np.asarray(y_lower_all),
    )


# =============================================================================
# ANALYSIS
# =============================================================================

def latent_descriptor_associations(descriptor_df):
    rows = []

    for latent in LATENT_COLUMNS:
        for descriptor in DESCRIPTOR_COLUMNS:
            rho, _ = spearmanr(descriptor_df[latent], descriptor_df[descriptor])

            rows.append(
                {
                    "latent": latent,
                    "descriptor": descriptor,
                    "rho": rho,
                }
            )

    return pd.DataFrame(rows)


def cluster_model_selection(descriptor_df, seed):
    X = StandardScaler().fit_transform(descriptor_df[CLUSTER_FEATURES])

    rows = []

    for n_clusters in range(3, 9):
        labels = KMeans(n_clusters=n_clusters, n_init=30, random_state=seed).fit_predict(X)

        rows.append(
            {
                "n_clusters": n_clusters,
                "silhouette_score": silhouette_score(X, labels),
            }
        )

    return pd.DataFrame(rows)


def match_clusters(indiana_df, uiuc_df, n_clusters, seed):
    scaler = StandardScaler().fit(
        pd.concat([indiana_df[CLUSTER_FEATURES], uiuc_df[CLUSTER_FEATURES]], ignore_index=True)
    )

    X_indiana = scaler.transform(indiana_df[CLUSTER_FEATURES])
    X_uiuc = scaler.transform(uiuc_df[CLUSTER_FEATURES])

    indiana_model = KMeans(
        n_clusters=n_clusters,
        n_init=50,
        random_state=seed
    )
    uiuc_model = KMeans(
        n_clusters=n_clusters,
        n_init=50,
        random_state=seed
    )

    indiana = indiana_df.copy()
    uiuc = uiuc_df.copy()

    indiana["cluster_id"] = indiana_model.fit_predict(X_indiana)
    uiuc_raw = uiuc_model.fit_predict(X_uiuc)

    distances = np.linalg.norm(
        indiana_model.cluster_centers_[:, None, :] - uiuc_model.cluster_centers_[None, :, :],
        axis=2
    )

    indiana_ids, uiuc_ids = linear_sum_assignment(distances)
    mapping = dict(zip(uiuc_ids, indiana_ids))

    uiuc["cluster_id"] = [mapping[label] for label in uiuc_raw]

    return indiana, uiuc


def cluster_medoids(clustered_df, n_clusters):
    X = StandardScaler().fit_transform(clustered_df[CLUSTER_FEATURES])
    medoids = {}

    for cluster_id in range(n_clusters):
        mask = clustered_df["cluster_id"].to_numpy() == cluster_id
        cluster_X = X[mask]
        cluster_rows = clustered_df.loc[mask]

        center = cluster_X.mean(axis=0)
        i = np.argmin(np.linalg.norm(cluster_X - center, axis=1))

        medoids[cluster_id] = int(cluster_rows.iloc[i]["shape_index"])

    return medoids


def coordinate_centroids(clustered_df, y_upper, y_lower, n_clusters):
    centroids = {}

    for cluster_id in range(n_clusters):
        indices = clustered_df.loc[
            clustered_df["cluster_id"] == cluster_id,
            "shape_index",
        ].astype(int).to_numpy()

        sequences = np.concatenate(
            [y_upper[indices, ::-1], y_lower[indices, 1:]],
            axis=1,
        )

        centroids[cluster_id] = np.median(sequences, axis=0)

    return centroids


# =============================================================================
# PLOTS
# =============================================================================

def plot_descriptor_distributions(df, filepath="32_descriptor_distributions_by_station.png"):
    specs = [
        ("max_thickness", r"Maximum thickness $t_{max}/c$"),
        ("max_camber", r"Maximum camber $m_{max}/c$"),
        ("x_at_max_thickness", "Location of maximum thickness"),
        ("reflex_strength", "Aft-camber reflex indicator"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    
    linetypes = [
        ("centerline", "-"),
        ("kink", "--"),
        ("tip", ":")
    ]
    for ax, (column, xlabel) in zip(axes.ravel(), specs):
        bins = np.linspace(
            df[column].quantile(0.005),
            df[column].quantile(0.995),
            31,
        )

        for station, linestyle in linetypes:
            hist, edges = np.histogram(
                df.loc[df["station"] == station, column],
                bins=bins,
                density=True,
            )

            ax.plot(
                0.5 * (edges[:-1] + edges[1:]),
                hist,
                linestyle=linestyle,
                linewidth=1.3,
                label=station,
            )

        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3)
    
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    fig.savefig(filepath, bbox_inches="tight")
    plt.close(fig)


def plot_latent_marginals(df, filepath="32_actual_latent_marginals.png"):
    fig, axes = plt.subplots(4, 2, figsize=(9.5, 11.5))
    bins = np.linspace(0, 1, 21)
    linetypes = [
        ("centerline", "-"),
        ("kink", "--"),
        ("tip", ":"),
    ]
    
    for ax, latent in zip(axes.ravel(), LATENT_COLUMNS):
        for station, linestyle in linetypes:
            hist, edges = np.histogram(
                df.loc[df["station"] == station, latent],
                bins=bins,
                density=True,
            )

            ax.plot(
                0.5 * (edges[:-1] + edges[1:]),
                hist,
                linestyle=linestyle,
                linewidth=1.2,
                label=station,
            )

        ax.axhline(1.0, linestyle="-.", linewidth=0.8)
        ax.set_xlim(0, 1)
        ax.set_title(latent)
        ax.set_xlabel("Latent value")
        ax.set_ylabel("Density")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3)
    
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(filepath, bbox_inches="tight")
    plt.close(fig)


def plot_latent_descriptor_heatmap(associations, filepath="32_latent_descriptor_heatmap.png"):
    pivot = associations.pivot(
        index="latent",
        columns="descriptor",
        values="rho",
    ).reindex(LATENT_COLUMNS)

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.grid(False)

    image = ax.imshow(
        pivot.to_numpy(),
        aspect="auto",
        vmin=-1,
        vmax=1,
    )

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(
                j,
                i,
                f"{pivot.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=6,
            )

    fig.colorbar(image, ax=ax, label="Spearman correlation")
    ax.set_title("Latent–descriptor associations for all generated airfoils")
    fig.tight_layout()

    fig.savefig(filepath, bbox_inches="tight")
    plt.close(fig)
    

def plot_cluster_selection(model_df, filepath="32_cluster_model_selection.png"):
    fig, ax = plt.subplots(figsize=(7, 4.5))

    ax.plot(
        model_df["n_clusters"],
        model_df["silhouette_score"],
        marker="o",
    )

    ax.set_xlabel("Number of clusters")
    ax.set_ylabel("Silhouette score")
    ax.set_title("Airfoil cluster-count selection")
    fig.tight_layout()

    fig.savefig(filepath, bbox_inches="tight")
    plt.close(fig)


def plot_matched_medoids(
    indiana_medoids,
    uiuc_medoids,
    x,
    indiana_y_upper,
    indiana_y_lower,
    uiuc_y_upper,
    uiuc_y_lower,
    filepath="32_matched_cluster_medoid_airfoil_shapes.png"
):
    fig, axes = plt.subplots(
        N_CLUSTERS,
        1,
        figsize=(8.5, 14),
        sharex=True,
        sharey=True,
    )

    for cluster_id, ax in enumerate(axes):
        i = indiana_medoids[cluster_id]
        j = uiuc_medoids[cluster_id]

        ax.fill_between(x, indiana_y_upper[i], uiuc_y_upper[j], color="0.85")
        ax.fill_between(x, indiana_y_lower[i], uiuc_y_lower[j], color="0.85")

        ax.plot(
            x,
            indiana_y_upper[i],
            color="0.10",
            linewidth=1.4,
            label="INDIANA medoid",
        )
        ax.plot(x, indiana_y_lower[i], color="0.10", linewidth=1.4)

        ax.plot(
            x,
            uiuc_y_upper[j],
            color="0.35",
            linestyle="--",
            linewidth=1.4,
            label="UIUC medoid",
        )
        ax.plot(
            x,
            uiuc_y_lower[j],
            color="0.35",
            linestyle="--",
            linewidth=1.4,
        )

        ax.axhline(0.0, color="0.70", linewidth=0.7)
        ax.set_ylabel("$y/c$")
        ax.set_title(f"Matched cluster {cluster_id}")
        ax.set_aspect("equal", adjustable="box")

    axes[-1].set_xlabel("$x/c$")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2)
    
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    fig.savefig(filepath, bbox_inches="tight")
    plt.close(fig)


def plot_coordinate_distribution(
    indiana_y_upper,
    indiana_y_lower,
    uiuc_y_upper,
    uiuc_y_lower,
    filepath="32_y_coordinate_distribution_indiana_vs_uiuc.png",
):
    indiana_y = np.concatenate(
        [indiana_y_upper.ravel(), indiana_y_lower.ravel()]
    )
    uiuc_y = np.concatenate(
        [uiuc_y_upper.ravel(), uiuc_y_lower.ravel()]
    )

    combined = np.concatenate([indiana_y, uiuc_y])

    bins = np.linspace(
        np.quantile(combined, 0.001),
        np.quantile(combined, 0.999),
        81,
    )

    uiuc_density, edges = np.histogram(
        uiuc_y,
        bins=bins,
        density=True,
    )

    fig, ax = plt.subplots(figsize=(7.6, 4.8))

    ax.hist(
        indiana_y,
        bins=bins,
        density=True,
        facecolor="0.82",
        edgecolor="0.20",
        linewidth=0.9,
        alpha=0.55,
        label=f"INDIANA, {len(indiana_y):,} coordinate values",
    )

    ax.plot(
        0.5 * (edges[:-1] + edges[1:]),
        uiuc_density,
        color="red",
        linestyle="--",
        linewidth=1.7,
        label=f"UIUC, {len(uiuc_y):,} coordinate values",
    )

    ax.axvline(
        np.median(indiana_y),
        color="0.15",
        linewidth=1.0,
        label=f"INDIANA median $y/c$ = {np.median(indiana_y):.4f}",
    )
    ax.axvline(
        np.median(uiuc_y),
        color="red",
        linestyle="--",
        linewidth=1.0,
        label=f"UIUC median $y/c$ = {np.median(uiuc_y):.4f}",
    )

    ax.set_xlabel("Airfoil ordinate $y/c$")
    ax.set_ylabel("Probability density")
    ax.set_title("Distribution of airfoil ordinate coordinates")
    ax.legend()
    
    fig.tight_layout()
    
    fig.savefig(filepath, bbox_inches="tight")
    plt.close(fig)
    


def plot_centroid_differences(indiana_centroids, uiuc_centroids, filepath="32_matched_cluster_centroid_differences.png"):
    styles = [
        ("-", "o"),
        ("--", "s"),
        ("-.", "^"),
        (":", "D"),
        ((0, (5, 2, 1, 2)), "h"),
    ]

    fig, ax = plt.subplots(figsize=(9.2, 5.6))

    for cluster_id, (linestyle, marker) in enumerate(styles):
        difference = (
            uiuc_centroids[cluster_id]
            - indiana_centroids[cluster_id]
        )

        ax.plot(
            np.arange(len(difference)),
            difference,
            linestyle=linestyle,
            marker=marker,
            markevery=24,
            markersize=4,
            linewidth=1.3,
            color="0.15",
            markerfacecolor="white",
            markeredgecolor="0.15",
            label=f"Cluster {cluster_id}",
        )

    ax.axhline(0.0, color="0.50", linewidth=1.0)
    ax.set_xlabel("Airfoil coordinate-point index")
    ax.set_ylabel(
        r"$\Delta y/c=(y/c)_{\mathrm{UIUC}}-(y/c)_{\mathrm{INDIANA}}$"
    )
    ax.set_title("Local differences between matched cluster centroids")
    ax.legend()
    
    fig.tight_layout()

    fig.savefig(filepath, bbox_inches="tight")
    plt.close(fig)
    


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    
    
    CSV_PATH = Path("./data/initial_10000_wing_population.csv")
    BGAN_MODEL_DIR = Path("./airfoil_bgan/bgan_8_0")
    UIUC_DIR = Path("./data/coord_seligFmt")
    OUTPUT_DIR = Path("./figures_tables/chapter_32")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    wing_df = pd.read_csv(CSV_PATH)
    airfoil_df = build_airfoil_registry(wing_df)

    x_common = 0.5 * (
        1.0 - np.cos(np.linspace(0.0, np.pi, N_COMMON_X))
    )

    plot_latent_marginals(airfoil_df, filepath=OUTPUT_DIR / "32_actual_latent_marginals.png")

    bgan, noise_vectors = load_trained_bgan(BGAN_MODEL_DIR)

    indiana_df, indiana_y_upper, indiana_y_lower = decode_airfoils(
        airfoil_df,
        bgan,
        noise_vectors,
        x_common,
    )

    plot_descriptor_distributions(indiana_df, filepath=OUTPUT_DIR / "32_descriptor_distributions_by_station.png")

    associations = latent_descriptor_associations(indiana_df)
    plot_latent_descriptor_heatmap(associations, filepath=OUTPUT_DIR / "32_latent_descriptor_heatmap.png")
    
    
    N_CLUSTERS = 5
    RANDOM_SEED = 42

    model_selection = cluster_model_selection(indiana_df, RANDOM_SEED)
    plot_cluster_selection(model_selection, filepath=OUTPUT_DIR / "32_cluster_model_selection.png")

    uiuc_df, uiuc_y_upper, uiuc_y_lower = load_uiuc_airfoils(UIUC_DIR, x_common)

    indiana_clustered, uiuc_clustered = match_clusters(
        indiana_df,
        uiuc_df,
        N_CLUSTERS,
        RANDOM_SEED
    )

    plot_matched_medoids(
        cluster_medoids(indiana_clustered, N_CLUSTERS),
        cluster_medoids(uiuc_clustered, N_CLUSTERS),
        x_common,
        indiana_y_upper,
        indiana_y_lower,
        uiuc_y_upper,
        uiuc_y_lower,
        filepath=OUTPUT_DIR / "32_matched_cluster_medoid_airfoil_shapes.png"
    )

    plot_coordinate_distribution(
        indiana_y_upper,
        indiana_y_lower,
        uiuc_y_upper,
        uiuc_y_lower,
        filepath=OUTPUT_DIR / "32_y_coordinate_distribution_indiana_vs_uiuc.png"
    )

    plot_centroid_differences(
        coordinate_centroids(
            indiana_clustered,
            indiana_y_upper,
            indiana_y_lower,
            N_CLUSTERS),
        coordinate_centroids(
            uiuc_clustered,
            uiuc_y_upper,
            uiuc_y_lower,
            N_CLUSTERS),
        filepath=OUTPUT_DIR / "32_matched_cluster_centroid_differences.png"
    )

    print(f"Figures saved to: {OUTPUT_DIR}")