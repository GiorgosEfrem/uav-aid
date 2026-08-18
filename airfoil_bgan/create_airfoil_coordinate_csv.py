import numpy as np
import pandas as pd
from pathlib import Path
from gan import GAN
from scipy.interpolate import PchipInterpolator



# =============================================================================
# B-GAN MODEL LOADING
# =============================================================================

def load_trained_bgan(model_dir: str):
    
    model_dir = Path(model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(
            f"GAN model directory not found: {model_dir.resolve()}"
        )
    
    gan = GAN(
        latent_dim=8,
        noise_dim=0,
        n_points=192,
        bezier_degree=31,
    )
    
    gan.restore(directory=str(model_dir))
    noise_vectors = np.empty((1, 0), dtype=float)
    
    return gan, noise_vectors




# =============================================================================
# INFER B-GAN (latent --> coordinates)
# =============================================================================

def latent_to_coordinates(
    latent_vector: np.ndarray,
    gan_model,
    noise_vectors: np.ndarray,
) -> np.ndarray:
    
    latent = np.asarray(latent_vector, dtype=float).reshape(1, -1)

    if not np.all(np.isfinite(latent)):
        raise ValueError("Latent vector contains non-finite values.")

    generated = np.asarray(gan_model.synthesize(latent, noise_vectors), 
                           dtype=float)
    generated = np.squeeze(generated)
    
    if generated.ndim != 2 or generated.shape[1] != 2:
        raise ValueError(f"Unexpected GAN output shape: {generated.shape}")
    
    x = generated[:, 0]
    y = generated[:, 1]
    x_range = np.ptp(x)

    if not np.isfinite(x_range) or x_range <= 0:
        raise ValueError("Invalid generated chordwise extent.")

    x = (x - np.min(x)) / x_range
    
    return np.column_stack((x, y))




# =============================================================================
# Airfoil curve splitting and resampling
# =============================================================================

def _remove_duplicate_x(x: np.ndarray, y: np.ndarray):
    
    order = np.argsort(x)
    x = np.asarray(x, dtype=float)[order]
    y = np.asarray(y, dtype=float)[order]

    unique_x, inverse = np.unique(x, return_inverse=True)
    y_sum = np.zeros(len(unique_x), dtype=float)
    count = np.zeros(len(unique_x), dtype=float)

    np.add.at(y_sum, inverse, y)
    np.add.at(count, inverse, 1.0)

    return unique_x, y_sum / count


def _split_airfoil_curve(coordinates: np.ndarray):
    
    coordinates = np.asarray(coordinates, dtype=float)
    if len(coordinates) < 10:
        raise ValueError("Too few airfoil coordinates.")

    leading_edge_index = int(np.argmin(coordinates[:, 0]))
    if leading_edge_index <= 1 or leading_edge_index >= len(coordinates) - 2:
        raise ValueError("Leading edge is too close to an array endpoint.")
    
    branch_a = coordinates[: leading_edge_index + 1]
    branch_b = coordinates[leading_edge_index:]

    if np.nanmean(branch_a[:, 1]) >= np.nanmean(branch_b[:, 1]):
        return branch_a, branch_b
    
    return branch_b, branch_a



def resample_coordinates(coordinates: np.ndarray,
                         x_common: np.ndarray):
    
    upper, lower = _split_airfoil_curve(coordinates)
    xu, yu = _remove_duplicate_x(upper[:, 0], upper[:, 1])
    xl, yl = _remove_duplicate_x(lower[:, 0], lower[:, 1])
    
    if len(xu) < 4 or len(xl) < 4:
        raise ValueError("Insufficient unique points on one or both surfaces.")

    # Explicitly add endpoint values if tiny numerical shifts omit x=0 or x=1.
    def extend_surface(x: np.ndarray, y: np.ndarray):
        if x[0] > 0.0:
            x = np.insert(x, 0, 0.0)
            y = np.insert(y, 0, y[0])
        if x[-1] < 1.0:
            x = np.append(x, 1.0)
            y = np.append(y, y[-1])
        return x, y

    xu, yu = extend_surface(xu, yu)
    xl, yl = extend_surface(xl, yl)

    upper_interp = PchipInterpolator(xu, yu, extrapolate=False)
    lower_interp = PchipInterpolator(xl, yl, extrapolate=False)

    y_upper = upper_interp(x_common)
    y_lower = lower_interp(x_common)

    if not np.all(np.isfinite(y_upper)) or not np.all(np.isfinite(y_lower)):
        raise ValueError("Non-finite values after surface interpolation.")

    # Ensure upper/lower naming is physically consistent on the common grid.
    if np.nanmean(y_upper - y_lower) < 0:
        y_upper, y_lower = y_lower, y_upper

    return x_common, y_upper, y_lower






if __name__ == "__main__":
    
    BGAN_MODEL_DIR = r"airfoil_bgan\bgan_8_0"
    bgan, noise_vectors = load_trained_bgan(BGAN_MODEL_DIR)
    
    DATASET_DIR = r"data\uav_aid_1000_wing_polars.csv"        
    dataset = pd.read_csv(DATASET_DIR)
    
    x_common = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 201)))
    
    airfoil_data = []
    
    for wing_id in dataset['Wing_ID'].unique():
        wing_data = dataset[dataset['Wing_ID'] == wing_id].iloc[0]
        
        for airfoil_id in [1, 2, 3]:
            latent_vector = np.array(wing_data[[f"lv_{airfoil_id}{i}" 
                                                for i in range(1, 9)]].values.flatten(),
                                     dtype=float)
                    
            coordinates = latent_to_coordinates(latent_vector,
                                                bgan,
                                                noise_vectors)
            x, yu, yl = resample_coordinates(coordinates, 
                                             x_common)
            
            upper_coordinates = np.column_stack((
                x[::-1],
                yu[::-1]
            ))

            lower_coordinates = np.column_stack((
                x[1:],
                yl[1:]
            ))

            airfoil_coordinates = np.vstack((
                upper_coordinates,
                lower_coordinates
            ))
            
            airfoil_df = pd.DataFrame({
                "Wing_ID": wing_id,
                "Airfoil_ID": airfoil_id,
                "x": airfoil_coordinates[:, 0],
                "y": airfoil_coordinates[:, 1],
            })

            airfoil_data.append(airfoil_df)
            
    
    # =========================================================================
    # Combine all airfoils
    # =========================================================================

    airfoil_coordinates_df = pd.concat(
        airfoil_data,
        ignore_index=True
    )

    # =========================================================================
    # Save
    # =========================================================================

    output_csv_path = Path(
        r"data\uav_aid_1000_wing_airfoils.csv"
    )

    airfoil_coordinates_df.to_csv(
        output_csv_path,
        index=False
    )