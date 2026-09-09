import pandas as pd
import numpy as np
import gc

from pathlib import Path
from sklearn.model_selection import train_test_split



# Downcast 64 bit data types to 32 bit to save memory
def downcast_dtypes(df):
    float_cols = df.select_dtypes(include=['float64']).columns
    int_cols = df.select_dtypes(include=['int64']).columns
    df[float_cols] = df[float_cols].astype(np.float32)
    df[int_cols] = df[int_cols].astype(np.int32)
    return df


# --- MEMORY OPTIMIZATION 2: Batch-write to CSV to prevent memory spikes ---
def save_to_csv_in_batches(df, ids, filename, batch_size=50):
    """Writes a DataFrame to CSV in chunks based on Wing_IDs to avoid OOM errors."""
    header_written = False
    
    for i in range(0, len(ids), batch_size):
        # Get a small batch of IDs
        batch_ids = ids[i:i+batch_size]
        
        # Filter the dataframe for just this batch
        chunk = df[df['Wing_ID'].isin(batch_ids)]
        
        # Append to CSV (write header only on the first pass)
        chunk.to_csv(filename, mode='a' if header_written else 'w', 
                     header=not header_written, index=False)
        
        header_written = True
        
        # Free memory immediately
        del chunk
        gc.collect()





if __name__ == "__main__":
    
    
    SPLITS_PATH = Path("ml_tasks/inr/model_files/data_splits")
    if not SPLITS_PATH.exists():
        SPLITS_PATH.mkdir(parents=True, exist_ok=True)

    SEED = 42
    TRAIN_PERCENTAGE = 0.7
    VAL_PERCENTAGE = 0.2
    TEST_PERCENTAGE = 0.1

    
    
    #### Load wing geometry database with high level aero characteristics ####
    print("\n1. Loading already filtered UAV-AID aero database...", flush=True)
    uav_aid_ids = pd.read_csv("data/public_100_ids.csv")
    uav_aid_1000 = pd.read_csv("data/uav_aid_1000_wing_polars.csv")
    
    # Filter the 100 available IDs from the full dataset
    aero_100_df = uav_aid_1000[uav_aid_1000['Wing_ID'].isin(uav_aid_ids['Wing_ID'])]
    aero_100_df = downcast_dtypes(aero_100_df)
    gc.collect()
    
    print('Aero DataFrame info:', flush=True)
    print(f'\tColumns: {aero_100_df.columns}', flush=True)
    print(f'\tNumber of rows:{len(aero_100_df)}', flush=True)
    print(f"\tNumber of Unique Wing_IDs: {len(aero_100_df['Wing_ID'].unique())}", flush=True)
    print("Done", flush=True)


    #### Load the graph data ####
    print('\n2. Loading graph info from CSV file...', flush=True)
    graph_data_df = pd.read_csv('data/compiled_graph_info.csv')
    graph_data_df = downcast_dtypes(graph_data_df)
    gc.collect()
    
    print('Graph DataFrame info:', flush=True)
    print(f'\tColumns: {graph_data_df.columns}', flush=True)
    print(f'\tNumber of rows:{len(graph_data_df)}', flush=True)
    print(f"\tNumber of Unique Wing_IDs: {len(graph_data_df['Wing_ID'].unique())}", flush=True)
    print("Done", flush=True)
    

    #### Load the field data ####
    print('\n3. Loading field-data from CSV files...', flush=True)
    field_data_df = pd.read_csv('data/compiled_field_data.csv')
    field_data_df.columns = ['Wing_ID', 'AoA', 'Node_ID', 'p', 'twx', 'twy', 'twz']
    field_data_df = downcast_dtypes(field_data_df)
    gc.collect()
    
    print('Field-Data DataFrame info:', flush=True)
    print(f'\tColumns: {field_data_df.columns}', flush=True)
    print(f'\tNumber of rows: {len(field_data_df)}', flush=True)
    print(f'\tNumber of unique Wing IDs: {len(field_data_df["Wing_ID"].unique())}', flush=True)
    print("Done", flush=True)
    

    # The Curated Aero dataset is filtered beforehand and some AoAs may have been discarded
    # So we need to make sure that the [Wing_ID, AoA] pairs are consistent between the aero and field-data datasets
    print("\n4. Getting the intersection between the IDs from the UAV-AID dataframe and the field data DataFrame...", flush=True)
    # Get unique (Wing_ID, AoA) pairs from each dataset
    pairs_aero = set(aero_100_df[['Wing_ID', 'AoA']].apply(tuple, axis=1))
    print(f"\tFound {len(pairs_aero)} (Wing_ID, AoA) pairs present in the UAV-AID Aero dataset.", flush=True)

    pairs_field_data = set(field_data_df[['Wing_ID', 'AoA']].apply(tuple, axis=1))
    print(f"\tFound {len(pairs_field_data)} (Wing_ID, AoA) pairs present in the field-data DataFrame.", flush=True)
    
    valid_pairs = pairs_field_data & pairs_aero
    print(f"\tFound {len(valid_pairs)} valid (Wing_ID, AoA) pairs present in both datasets.", flush=True)
    
    print("\n\tConsistent [Wing_ID, AoA] pairs between the UAV-AID Aero DataFrame and the field-data DataFrame...", flush=True)
    valid_pairs_df = pd.DataFrame(valid_pairs, columns=['Wing_ID', 'AoA'])
    field_data_df = field_data_df.merge(valid_pairs_df, on=['Wing_ID', 'AoA'])
    aero_100_df = aero_100_df.merge(valid_pairs_df, on=['Wing_ID', 'AoA'])
    
    
    # Check if the unique Wing_IDs in the filtered  DataFrames match the length of the 100 ID set
    assert len(field_data_df['Wing_ID'].unique()) == 100, "Field-Data DataFrame does not contain the expected number of unique Wing_IDs!"
    assert len(aero_100_df['Wing_ID'].unique()) == 100, "Aero DataFrame does not contain the expected number of unique Wing_IDs!"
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
    
    print("Merged Graph-Fields DataFrame info:", flush=True)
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



    print("\n7. Feature Engineering...", flush=True)
    # --- 1. AoA & Aero Feature Engineering (Small df, safe to compute normally) ---
    aero_100_df['AoA_squared'] = aero_100_df['AoA']**2
    aero_100_df['sin_AoA'] = np.sin(np.deg2rad(aero_100_df['AoA']))
    aero_100_df['cos_AoA'] = np.cos(np.deg2rad(aero_100_df['AoA']))
    aero_100_df['sin_AoA_squared'] = aero_100_df['sin_AoA']**2
    aero_100_df['cos_AoA_squared'] = aero_100_df['cos_AoA']**2

    aero_100_df['q'] = 0.5 * aero_100_df["Density"] * (aero_100_df['Speed']**2)
    aero_100_df['ln_Re'] = np.log(aero_100_df['ReynoldsNumber'])


    # --- 2. Map variables instead of merging (Prevents massive memory duplication) ---
    print("\tMapping MAC and q...", flush=True)
    mac_map = aero_100_df.drop_duplicates('Wing_ID').set_index('Wing_ID')['MAC'].to_dict()
    q_map = aero_100_df.drop_duplicates('Wing_ID').set_index('Wing_ID')['q'].to_dict()
    
    # Create temporary 32-bit Series for calculations
    mac_series = graph_fields_merged['Wing_ID'].map(mac_map).astype(np.float32)
    q_series = graph_fields_merged['Wing_ID'].map(q_map).astype(np.float32)
    
    del mac_map, q_map
    gc.collect()
    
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
    
    print("\tCalculating flow fields...", flush=True)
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


    # --- 4. Create additional relative nodal flow features ---
    print("\tCalculating nodal flow features...", flush=True)
    aoa_rad = np.deg2rad(graph_fields_merged['AoA'].values).astype(np.float32)
    Ux = np.cos(aoa_rad).astype(np.float32)
    Uy = np.zeros_like(aoa_rad, dtype=np.float32)
    Uz = np.sin(aoa_rad).astype(np.float32)

    nx = graph_fields_merged['nx'].values
    ny = graph_fields_merged['ny'].values
    nz = graph_fields_merged['nz'].values
    
    Un = (nx * Ux) + (ny * Uy) + (nz * Uz)
    graph_fields_merged['Un'] = Un.astype(np.float32)
    graph_fields_merged['alpha_eff'] = np.rad2deg(np.arccos(Un)).astype(np.float32)
    
    del aoa_rad, Ux, Uy, Uz, nx, ny, nz, Un
    gc.collect()
    print("Done", flush=True)
    
    
    # Downcast the newly engineered features before saving
    aero_100_df = downcast_dtypes(aero_100_df)
    graph_fields_merged = downcast_dtypes(graph_fields_merged)
    gc.collect()
    
    
    
    #### Split graphs into train and val sets ####
    print("\n8. Splitting into train, val, and test sets...", flush=True)
    # Get UAV-AIDs unique wing IDs because we want to split the data based on unique wings, not individual rows
    # This ensures that the same wing does not appear in both training and validation/test sets, which could lead to data leakage and overfitting.
    total_IDs = aero_100_df['Wing_ID'].unique()
    
    train_ids, val_test_ids = train_test_split(
       total_IDs, 
        test_size=(1-TRAIN_PERCENTAGE), 
        random_state=SEED
    )
    val_ids, test_ids = train_test_split(
        val_test_ids, 
        test_size=TEST_PERCENTAGE/(TEST_PERCENTAGE+VAL_PERCENTAGE), 
        random_state=SEED
    )
    
    # Now, we can create the actual train, validation, and test DataFrames by filtering the original DataFrame based on the split wing IDs.
    aero_train_df = aero_100_df[aero_100_df['Wing_ID'].isin(train_ids)]
    aero_val_df   = aero_100_df[aero_100_df['Wing_ID'].isin(val_ids)]
    aero_test_df  = aero_100_df[aero_100_df['Wing_ID'].isin(test_ids)]
    
    graph_fields_train_df = graph_fields_merged[graph_fields_merged['Wing_ID'].isin(train_ids)]
    graph_fields_val_df   = graph_fields_merged[graph_fields_merged['Wing_ID'].isin(val_ids)]
    graph_fields_test_df  = graph_fields_merged[graph_fields_merged['Wing_ID'].isin(test_ids)]
    print("Done", flush=True)
    
    
    #### Save sets to CSV ####
    print("\n5. Saving sets to CSV...", flush=True)
    aero_train_df.to_csv(SPLITS_PATH / f"aero_train_data_{int(100*TRAIN_PERCENTAGE)}.csv", index=False)
    aero_val_df.to_csv(SPLITS_PATH   / f"aero_val_data_{int(100*VAL_PERCENTAGE)}.csv", index=False)
    aero_test_df.to_csv(SPLITS_PATH  / f"aero_test_data_{int(100*TEST_PERCENTAGE)}.csv", index=False)
    
    graph_fields_train_df.to_csv(SPLITS_PATH / f"graph_fields_train_data_{int(100*TRAIN_PERCENTAGE)}.csv", index=False)
    graph_fields_val_df.to_csv(SPLITS_PATH   / f"graph_fields_val_data_{int(100*VAL_PERCENTAGE)}.csv", index=False)
    graph_fields_test_df.to_csv(SPLITS_PATH  / f"graph_fields_test_data_{int(100*TEST_PERCENTAGE)}.csv", index=False)
    print("Done", flush=True)
    
    
    
    # print("\nSaving Train sets to CSV...", flush=True)
    # save_to_csv_in_batches(aero_100_df, train_ids, f'{base}s{WING_ID_SAMPLE_SIZE}/train_aero_data_{WING_ID_SAMPLE_SIZE}.csv')
    # save_to_csv_in_batches(graph_fields_merged, train_ids, f'{base}s{WING_ID_SAMPLE_SIZE}/train_field_data_{WING_ID_SAMPLE_SIZE}.csv')

    # print("Saving Val sets to CSV...", flush=True)
    # save_to_csv_in_batches(aero_100_df, val_ids, f'{base}s{WING_ID_SAMPLE_SIZE}/val_aero_data_{WING_ID_SAMPLE_SIZE}.csv')
    # save_to_csv_in_batches(graph_fields_merged, val_ids, f'{base}s{WING_ID_SAMPLE_SIZE}/val_field_data_{WING_ID_SAMPLE_SIZE}.csv')
    
    # print("Saving Test sets to CSV...", flush=True)
    # save_to_csv_in_batches(aero_100_df, test_ids, f'{base}s{WING_ID_SAMPLE_SIZE}/test_aero_data_{WING_ID_SAMPLE_SIZE}.csv')
    # save_to_csv_in_batches(graph_fields_merged, test_ids, f'{base}s{WING_ID_SAMPLE_SIZE}/test_field_data_{WING_ID_SAMPLE_SIZE}.csv')
    
    # Final cleanup
    del aero_100_df, graph_fields_merged
    gc.collect()
    
    print("\nFiles saved successfully!", flush=True)
    