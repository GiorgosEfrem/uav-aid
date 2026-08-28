import numpy as np
import pandas as pd

from scipy.stats import qmc, weibull_min

from geometry_definitions import calculate_AR, calculate_MAC
from physics import atmosphere


def sample_variables(sampler, n_samples):
    
    sample = sampler.random(n_samples)
    
    #### DESIGN SPACE x sample array ####
    span_2 = 1 + sample[:, 1] * (10 - 1)
    span_1 = 0.2 * span_2 + sample[:, 0] * (0.7 * span_2 - 0.2 * span_2)
    
    chord_0 = 0.2 + sample[:, 2] * 9.8
    chord_1 = 0.3 * chord_0 + sample[:, 3] * (0.7 * chord_0)
    chord_2 = 0.3 * chord_1 + sample[:, 4] * (0.7 * chord_1)
    
    sweep_1 = sample[:, 5] * 60
    
    sweep_2 = sweep_1 + (-30 + sample[:, 6] * 60)
    sweep_2 = np.clip(sweep_2, 0, 60)
    
    twist_1 = -5 + sample[:, 7] * 10
    twist_2 = -7 + sample[:, 8] * 14
    
    dihedral_1 = -10 + sample[:, 9] * 20
    dihedral_2 = -10 + sample[:, 10] * 20
    
    # 1st airfoil
    latent_vector_11 = sample[:, 11]
    latent_vector_12 = sample[:, 12]
    latent_vector_13 = sample[:, 13]
    latent_vector_14 = sample[:, 14]
    latent_vector_15 = sample[:, 15]
    latent_vector_16 = sample[:, 16]
    latent_vector_17 = sample[:, 17]
    latent_vector_18 = sample[:, 18]
    
    # 2nd airfoil
    latent_vector_21 = sample[:, 19]
    latent_vector_22 = sample[:, 20]
    latent_vector_23 = sample[:, 21]
    latent_vector_24 = sample[:, 22]
    latent_vector_25 = sample[:, 23]
    latent_vector_26 = sample[:, 24]
    latent_vector_27 = sample[:, 25]
    latent_vector_28 = sample[:, 26]
    
    # 3rd airfoil
    latent_vector_31 = sample[:, 27]
    latent_vector_32 = sample[:, 28]
    latent_vector_33 = sample[:, 29]
    latent_vector_34 = sample[:, 30]
    latent_vector_35 = sample[:, 31]
    latent_vector_36 = sample[:, 32]
    latent_vector_37 = sample[:, 33]
    latent_vector_38 = sample[:, 34]
    
    return np.array([span_1, span_2, 
                     chord_0, chord_1, chord_2, 
                     sweep_1, sweep_2,
                     twist_1, twist_2, 
                     dihedral_1, dihedral_2, 
                     latent_vector_11, latent_vector_12, latent_vector_13, latent_vector_14, latent_vector_15, latent_vector_16, latent_vector_17, latent_vector_18,
                     latent_vector_21, latent_vector_22, latent_vector_23, latent_vector_24, latent_vector_25, latent_vector_26, latent_vector_27, latent_vector_28,
                     latent_vector_31, latent_vector_32, latent_vector_33, latent_vector_34, latent_vector_35, latent_vector_36, latent_vector_37, latent_vector_38
                     ]).T



def geometry_sampling(n_samples):
    
    sampler = qmc.LatinHypercube(d=35, seed=42)
    
    bins = np.linspace(3, 20, 21)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    weibull_probs = weibull_min.pdf(bin_centers, 1.771, scale=9.03)   # k and scale parameters are adjusted to match the AR distribution from Verstraete et al. (2020)
    target_bin_counts = (weibull_probs / np.sum(weibull_probs) * n_samples).astype(int)
    
    while target_bin_counts.sum() < n_samples:
        target_bin_counts[np.argmax(weibull_probs)] += 1  # Increment the bin with the highest probability until we reach n_samples
    
    AR_bin_counts = np.zeros_like(target_bin_counts)
    
    accepted_samples = []
    cut_off_bin_full = []
    cut_off_AR_range = []
    sampling_counter = 0
    
    while sum(AR_bin_counts) < n_samples:
        samples = sample_variables(sampler, int(n_samples * 1.5))
        ARs = calculate_AR(samples)
        
        for sample, AR in zip(samples, ARs):
            if 3 <= AR <= 20:
                bin_index = np.digitize(AR, bins) - 1
                if (bin_index >= 0) and (bin_index <len(AR_bin_counts)) and (AR_bin_counts[bin_index] < target_bin_counts[bin_index]):
                    accepted_samples.append(sample)
                    AR_bin_counts[bin_index] += 1
                else:
                    cut_off_bin_full.append(sample)
            else:
                cut_off_AR_range.append(sample)
        
        sampling_counter += 1
        
    accepted_samples_np = np.array(accepted_samples)
    accepted_ars = calculate_AR(accepted_samples_np)
    
    return accepted_samples_np, accepted_ars



def velocity_sampling(Vmin, Vmax, n_samples):
    
    mean = (Vmin + Vmax) / 2
    std_dev = (Vmax - Vmin) / 6  # Assuming 99.7% of values fall within ±3 standard deviations
    
    samples_in_range = []
    
    while len(samples_in_range) < n_samples:
        
        # Generate more samples than required to account for filtering
        additional_samples = np.random.normal(loc=mean, scale=std_dev, size=n_samples)
        
        # Filter samples to only those within the specified range
        filtered_samples = additional_samples[(additional_samples >= Vmin) & (additional_samples <= Vmax)]
        
        # Append the valid samples to the list
        samples_in_range.extend(filtered_samples)
        
    return np.array(samples_in_range[:n_samples])










if __name__ == "__main__":
    n_samples = 10000
    wing_samples_np, ARs = geometry_sampling(n_samples)
    
    
    column_names = [
        'b_1', 'b_2', 
        'c_1', 'c_2', 'c_3', 
        'sweep_1', 'sweep_2', 
        'twist_1', 'twist_2', 
        'dihedral_1', 'dihedral_2', 
        'lv_11', 'lv_12', 'lv_13', 'lv_14', 'lv_15', 'lv_16', 'lv_17', 'lv_18', 
        'lv_21', 'lv_22', 'lv_23', 'lv_24', 'lv_25', 'lv_26', 'lv_27', 'lv_28', 
        'lv_31', 'lv_32', 'lv_33', 'lv_34', 'lv_35', 'lv_36', 'lv_37', 'lv_38'
    ]
    
    wing_samples_df = pd.DataFrame(wing_samples_np, columns=column_names)
    
    # Split wing samples into classes based on b_2 values
    conditions = [
        (wing_samples_df["b_2"] >= 9),
        (wing_samples_df["b_2"] >= 4) & (wing_samples_df["b_2"] < 9),
        (wing_samples_df["b_2"] < 4)
    ]
    
    choices = ['CLASS_III', 'CLASS_II', 'CLASS_I']
    wing_samples_df['UAVClass'] = np.select(conditions, choices)

    # 2. Convert to a Categorical column with your specific, required order
    wing_samples_df['UAVClass'] = pd.Categorical(
        wing_samples_df['UAVClass'], 
        categories=['CLASS_III', 'CLASS_II', 'CLASS_I'], 
        ordered=True
    )
    
    # 3. Sort by the categorical column using a stable sort.
    # kind='stable' ensures the original relative row order within each group is perfectly preserved.
    wing_samples_df = wing_samples_df.sort_values(by='UAVClass', kind='stable').reset_index(drop=True)
    
    # 4. Reset the index to start from 1
    wing_samples_df.index = range(1, len(wing_samples_df) + 1)
    wing_samples_df.index.name = "Wing_ID"

    # Sample velocities for each class based on the specified ranges 
    V_III = velocity_sampling(Vmin=27, Vmax=103, n_samples=wing_samples_df[wing_samples_df['UAVClass'] == "CLASS_III"].shape[0])
    V_II = velocity_sampling(Vmin=20, Vmax=42, n_samples=wing_samples_df[wing_samples_df['UAVClass'] == "CLASS_II"].shape[0])
    V_I = velocity_sampling(Vmin=6, Vmax=42, n_samples=wing_samples_df[wing_samples_df['UAVClass'] == "CLASS_I"].shape[0])
    V_sample = np.concatenate([V_III, V_II, V_I])
    
    wing_samples_df["Velocity"] = V_sample
    wing_samples_df["Altitude"] = np.zeros_like(V_sample)
    
    # Calculate MAC
    mac = calculate_MAC(wing_samples_np)
    wing_samples_df["MAC"] = mac
    
    # Calculate air properties at sea level
    air_at_sea_level = atmosphere(Altitude=0.)
    wing_samples_df["Density"] = air_at_sea_level.density()
    wing_samples_df["Temperature"] = air_at_sea_level.temperature()
    wing_samples_df["Pressure"] = air_at_sea_level.pressure()
    wing_samples_df["DynamicViscosity"] = air_at_sea_level.dynamic_viscosity()
    wing_samples_df["KinematicViscosity"] = air_at_sea_level.kinematic_viscosity()
    wing_samples_df["SpeedOfSound"] = air_at_sea_level.speed_of_sound()
    
    # Calculate Reynolds number
    wing_samples_df["Re"] = (wing_samples_df["Velocity"] * wing_samples_df["MAC"]) / wing_samples_df["KinematicViscosity"]
    
    # Calculate Mach number
    wing_samples_df["Mach"] = wing_samples_df["Velocity"] / wing_samples_df["SpeedOfSound"]
    
    
    # Assign flow type based on Reynolds number
    flow_conditions = [
        (wing_samples_df["Re"] >= 1250000),
        (wing_samples_df["Re"] < 1250000) & (wing_samples_df["Re"] >= 350000),
        (wing_samples_df["Re"] < 350000)
    ]
    
    flow_categories = ["turb", "trans", "lam"]
    wing_samples_df["flow_type"] = np.select(flow_conditions, flow_categories)
    
    
    print('DataFrame info:')
    print(f'\n\tColumns: {wing_samples_df.columns}')
    print(f"\n\tNumber of Wing_IDs: {len(wing_samples_df)}")
    print(f"\n{wing_samples_df}")
    