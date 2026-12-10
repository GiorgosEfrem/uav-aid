import pandas as pd
import numpy as np
import gc
import argparse


from pathlib import Path
from common_utils import set_seed


# Downcast 64 bit data types to 32 bit to save memory
def downcast_dtypes(df):
    float_cols = df.select_dtypes(include=['float64']).columns
    int_cols = df.select_dtypes(include=['int64']).columns
    df[float_cols] = df[float_cols].astype(np.float32)
    df[int_cols] = df[int_cols].astype(np.int32)
    return df



if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Feature engineering for UAV-AID dataset.")
    parser.add_argument("--n_samples", 
                        type=int, 
                        default=100, 
                        choices=[100, 200, 400, 500], 
                        help="Number of samples to process.")
    parser.add_argument("--graph_type", 
                        type=str, 
                        default="patch", 
                        choices=["custom", "cfd", "patch"], 
                        help="Type of graph data to process.")
    parser.add_argument("--seed",
                        type=int, 
                        default=42, 
                        help="Random seed for reproducibility.")
    
    args = parser.parse_args()
    N_SAMPLES = args.n_samples
    GRAPH_TYPE = args.graph_type
    SEED = args.seed
    set_seed(SEED)
    
    # Insert the path to the directory containing the compiled Parquet files for the specified number of samples.
    COMPILED_DATA_PATH = Path(f"/mnt/uavirc_a/groups/uavirc/Efrem/uav_aid_{N_SAMPLES}/")
    
    AERO_DATASET_PATH = Path("data/")
    
    
    #### Load wing geometry database with high level aero characteristics ####
    print("\n1. Loading already filtered UAV-AID aero database...", flush=True)
    uav_aid_public_ids = pd.read_csv(AERO_DATASET_PATH / f"public_{N_SAMPLES}_ids.csv")
    uav_aid_1000 = pd.read_csv(AERO_DATASET_PATH / "uav_aid_1000_wing_polars.csv")
    
    # Filter the N_SAMPLES available IDs from the full dataset
    aero_public_df = uav_aid_1000[uav_aid_1000['Wing_ID'].isin(uav_aid_public_ids['Wing_ID'])]
    aero_public_df = downcast_dtypes(aero_public_df)
    gc.collect()
    
    print('\nAero DataFrame info:', flush=True)
    print(f'\tColumns: {aero_public_df.columns}', flush=True)
    print(f'\tNumber of rows:{len(aero_public_df)}', flush=True)
    print(f"\tNumber of Unique Wing_IDs: {len(aero_public_df['Wing_ID'].unique())}", flush=True)
    print("Done", flush=True)
    
    
    #### Load the graph data ####
    print('\n2. Loading graph info from Parquet file...', flush=True)
    graph_data_df = pd.read_parquet(COMPILED_DATA_PATH / f'compiled_{N_SAMPLES}_{GRAPH_TYPE}_graphs.parquet')
    graph_data_df = downcast_dtypes(graph_data_df)
    gc.collect()
    
    print('\nGraph DataFrame info:', flush=True)
    print(f'\tColumns: {graph_data_df.columns}', flush=True)
    print(f'\tNumber of rows:{len(graph_data_df)}', flush=True)
    print(f"\tNumber of Unique Wing_IDs: {len(graph_data_df['Wing_ID'].unique())}", flush=True)
    print("Done", flush=True)
    

    #### Load the field data ####
    print('\n3. Loading field-data from Parquet files...', flush=True)
    if GRAPH_TYPE == "custom":
        field_data_df = pd.read_parquet(COMPILED_DATA_PATH / f'compiled_{N_SAMPLES}_mapped_field_data.parquet')
    elif GRAPH_TYPE =="cfd":
        field_data_df = pd.read_parquet(COMPILED_DATA_PATH / f'compiled_{N_SAMPLES}_cfd_field_data.parquet')
    elif GRAPH_TYPE == "patch":
        field_data_df = pd.read_parquet(COMPILED_DATA_PATH / f'compiled_{N_SAMPLES}_mapped_patch_field_data.parquet')
    else:
        raise ValueError(f"Invalid GRAPH_TYPE: {GRAPH_TYPE}. Must be 'custom', 'cfd', or 'patch'.")
    field_data_df.columns = ['Wing_ID', 'AoA', 'Node_ID', 'p', 'twx', 'twy', 'twz']
    field_data_df = downcast_dtypes(field_data_df)
    gc.collect()
    
    print('\nField-Data DataFrame info:', flush=True)
    print(f'\tColumns: {field_data_df.columns}', flush=True)
    print(f'\tNumber of rows: {len(field_data_df)}', flush=True)
    print(f'\tNumber of unique Wing IDs: {len(field_data_df["Wing_ID"].unique())}', flush=True)
    print("Done", flush=True)
    
    
    # The Curated Aero dataset is filtered beforehand and some AoAs may have been discarded
    # So we need to make sure that the [Wing_ID, AoA] pairs are consistent between the aero and field-data datasets
    print("\n4. Getting the intersection between the IDs from the UAV-AID dataframe and the field data DataFrame...", flush=True)
    # Get unique (Wing_ID, AoA) pairs from each dataset
    unique_aero = aero_public_df[['Wing_ID', 'AoA']].drop_duplicates()
    print(f"\tFound {len(unique_aero)} (Wing_ID, AoA) pairs present in the UAV-AID Aero dataset.", flush=True)
    
    unique_field = field_data_df[['Wing_ID', 'AoA']].drop_duplicates()
    print(f"\tFound {len(unique_field)} (Wing_ID, AoA) pairs present in the field-data DataFrame.", flush=True)
    
    # Find the intersection using an inner merge
    valid_pairs_df = unique_field.merge(unique_aero, on=['Wing_ID', 'AoA'], how='inner')
    print(f"\tFound {len(valid_pairs_df)} valid (Wing_ID, AoA) pairs present in both datasets.", flush=True)
    
    print("\n\tConsistent [Wing_ID, AoA] pairs between the UAV-AID Aero DataFrame and the field-data DataFrame...", flush=True)
    
    # Cleanup temporary dataframes
    del unique_aero, unique_field
    gc.collect()
    
    # Filter the original dataframes using the validated pairs
    field_data_df = field_data_df.merge(valid_pairs_df, on=['Wing_ID', 'AoA'], how='inner')
    aero_public_df = aero_public_df.merge(valid_pairs_df, on=['Wing_ID', 'AoA'], how='inner')

    # Cleanup temporary dataframes
    del valid_pairs_df
    gc.collect()
    
    # Check if the unique Wing_IDs in the filtered  DataFrames match the length of the N_SAMPLES ID set
    assert len(field_data_df['Wing_ID'].unique()) == N_SAMPLES, f"Field-Data DataFrame does not contain the expected number of unique Wing_IDs! ({len(field_data_df['Wing_ID'].unique())})"
    assert len(aero_public_df['Wing_ID'].unique()) == N_SAMPLES, f"Aero DataFrame does not contain the expected number of unique Wing_IDs!` ({len(aero_public_df['Wing_ID'].unique())})"
    print("Done", flush=True)
    
    
    
    #### Merge DataFrames ####
    print("\n5. Merging graph and field-data...", flush=True)
    # Merge on Wing_ID and Node_ID — graph data gets repeated for every AoA
    graph_fields_merged = pd.merge(
        field_data_df,          # AoA-dependent
        graph_data_df,          # AoA-independent
        on=['Wing_ID', 'Node_ID'],      # merge on common keys
        how='left'                      # keep all field data rows
    )
    del graph_data_df, field_data_df
    gc.collect()
    
    print("\nMerged Graph-Fields DataFrame info:", flush=True)
    print(f'\tShape: {graph_fields_merged.shape}', flush=True)
    print(f"\tNumber of Unique Wing_IDs: {len(graph_fields_merged['Wing_ID'].unique())}", flush=True)
    print(f'\tColumns: {graph_fields_merged.columns}', flush=True)
    print('\nMERGED DATA HEAD:', flush=True)
    print(graph_fields_merged.head(), flush=True)
    print('\nMERGED DATA TAIL:', flush=True)
    print(graph_fields_merged.tail(), flush=True)
    print("Done", flush=True)
    
    
    
    print("\n6. Checking for NaNs...", flush=True)
    nan_counts = graph_fields_merged.isna().sum()
    total_nans = nan_counts.sum()
    if total_nans == 0:
        print("\tNo NaNs found in graph-fields merged df.", flush=True)
    else:
        print("\tNaNs detected in graph-fields merged df!", flush=True)
        print(nan_counts[nan_counts > 0])
    print("Done", flush=True)



    print("\n7. Global feature engineering...", flush=True)
    # --- 1. AoA & Aero Feature Engineering (Small df, safe to compute normally) ---
    aero_public_df['AoA_squared'] = aero_public_df['AoA']**2
    
    aero_public_df['sin_AoA'] = np.sin(np.deg2rad(aero_public_df['AoA']))
    aero_public_df['cos_AoA'] = np.cos(np.deg2rad(aero_public_df['AoA']))
    
    aero_public_df['sin_2AoA'] = np.sin(2 * np.deg2rad(aero_public_df['AoA']))
    aero_public_df['cos_2AoA'] = np.cos(2 * np.deg2rad(aero_public_df['AoA']))
    
    aero_public_df['sin_AoA_squared'] = aero_public_df['sin_AoA']**2
    aero_public_df['cos_AoA_squared'] = aero_public_df['cos_AoA']**2
    
    aero_public_df['q'] = 0.5 * aero_public_df["Density"] * (aero_public_df['Velocity']**2)
    aero_public_df['ln_Re'] = np.log(aero_public_df['Re'])
    
    aero_public_df["tr_1"] = aero_public_df["c_2"] / aero_public_df["c_1"]
    aero_public_df["tr_2"] = aero_public_df["c_3"] / aero_public_df["c_2"]
    
    
    # --- 2. Map variables instead of merging (Prevents massive memory duplication) ---
    print("\tMapping global parameters for non dimensionalization...", flush=True)
    mac_map = aero_public_df.drop_duplicates('Wing_ID').set_index('Wing_ID')['MAC'].to_dict()
    q_map = aero_public_df.drop_duplicates('Wing_ID').set_index('Wing_ID')['q'].to_dict()
    lnRe_map = aero_public_df.drop_duplicates('Wing_ID').set_index('Wing_ID')['ln_Re'].to_dict()
    Re_map = aero_public_df.drop_duplicates('Wing_ID').set_index('Wing_ID')['Re'].to_dict()
    
    # Create temporary 32-bit Series for calculations
    mac_series = graph_fields_merged['Wing_ID'].map(mac_map).astype(np.float32)
    q_series = graph_fields_merged['Wing_ID'].map(q_map).astype(np.float32)
    graph_fields_merged['ln_Re'] = graph_fields_merged['Wing_ID'].map(lnRe_map).astype(np.float32)
    graph_fields_merged["Re"] = graph_fields_merged['Wing_ID'].map(Re_map).astype(np.float32)
    
    del mac_map, q_map, lnRe_map, Re_map
    gc.collect()
    
    
    
    print("\n8. Node feature engineering...", flush=True)
    # --- 3. Non-dimensionalize IN PLACE (Drop old columns immediately to save RAM) ---
    print("\tCalculating normalized coordinates...", flush=True)
    graph_fields_merged['x_hat'] = (graph_fields_merged['x'] / mac_series).astype(np.float32)
    graph_fields_merged.drop(columns=['x'], inplace=True)

    graph_fields_merged['y_hat'] = (graph_fields_merged['y'] / mac_series).astype(np.float32)
    graph_fields_merged.drop(columns=['y'], inplace=True)

    graph_fields_merged['z_hat'] = (graph_fields_merged['z'] / mac_series).astype(np.float32)
    graph_fields_merged.drop(columns=['z'], inplace=True)

    graph_fields_merged['area_hat'] = (graph_fields_merged['area'] / (mac_series**2)).astype(np.float32)
    graph_fields_merged.drop(columns=['area'], inplace=True)
    
    del mac_series
    gc.collect()
    
    print("\tCalculating normalized flow field targets...", flush=True)
    graph_fields_merged['cp'] = (graph_fields_merged['p'] / q_series).astype(np.float32)
    graph_fields_merged.drop(columns=['p'], inplace=True)
    
    graph_fields_merged['cf_x'] = (graph_fields_merged['twx'] / (q_series)).astype(np.float32)
    graph_fields_merged.drop(columns=['twx'], inplace=True)

    graph_fields_merged['cf_y'] = (graph_fields_merged['twy'] / (q_series)).astype(np.float32)
    graph_fields_merged.drop(columns=['twy'], inplace=True)

    graph_fields_merged['cf_z'] = (graph_fields_merged['twz'] / (q_series)).astype(np.float32)
    graph_fields_merged.drop(columns=['twz'], inplace=True)
    
    # Free the temporary mapping series
    del q_series
    gc.collect()
    
    
    # --- 4. Create additional relative node flow features ---
    print("\tCalculating extra node features...", flush=True)
    aoa_rad = np.deg2rad(graph_fields_merged['AoA'].values).astype(np.float32)
    Ux = np.cos(aoa_rad).astype(np.float32)
    Uy = np.zeros_like(Ux, dtype=np.float32)  # There is no lateral flow component
    Uz = np.sin(aoa_rad).astype(np.float32)
    
    graph_fields_merged['sin_AoA'] = Uz.astype(np.float32)
    graph_fields_merged['cos_AoA'] = Ux.astype(np.float32)
    
    nx = graph_fields_merged['nx'].values
    ny = graph_fields_merged['ny'].values
    nz = graph_fields_merged['nz'].values
    
    Un = (nx * Ux) + (ny * Uy) + (nz * Uz)
    Un = np.clip(Un, -1.0, 1.0)  # Ensure values are within [-1, 1] to avoid NaNs in arccos
    
    graph_fields_merged['Un'] = Un.astype(np.float32)
    graph_fields_merged['alpha_eff'] = np.rad2deg(np.arccos(Un)).astype(np.float32)
    
    # Tangential projection of the unit freestream vector
    graph_fields_merged['Ut_x'] = (Ux - Un * nx).astype(np.float32)
    graph_fields_merged['Ut_y'] = (Uy - Un * ny).astype(np.float32)
    graph_fields_merged['Ut_z'] = (Uz - Un * nz).astype(np.float32)
    
    del aoa_rad, Ux, Uy, Uz, nx, ny, nz, Un
    gc.collect()
    print("Done", flush=True)
    
    # Downcast the newly engineered features before saving
    aero_public_df = downcast_dtypes(aero_public_df)
    graph_fields_merged = downcast_dtypes(graph_fields_merged)
    gc.collect()
    
    
    print("\n9. Saving engineered features to Parquet...", flush=True)
    aero_public_df.to_parquet(COMPILED_DATA_PATH / f"aero_data_engineered_{N_SAMPLES}.parquet", index=False)
    graph_fields_merged.to_parquet(COMPILED_DATA_PATH / f"{GRAPH_TYPE}_graph_fields_data_engineered_{N_SAMPLES}.parquet", index=False)
    print("\nFiles saved successfully!", flush=True)
    