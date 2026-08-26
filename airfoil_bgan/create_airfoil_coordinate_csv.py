import numpy as np
import pandas as pd
from pathlib import Path

from latent_to_coordinates import latent_to_coords, load_trained_bgan, resample_coordinates

    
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
                
        coordinates = latent_to_coords(latent_vector,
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

output_csv_path = Path(r"data\uav_aid_1000_wing_airfoils.csv")
airfoil_coordinates_df.to_csv(output_csv_path, index=False)