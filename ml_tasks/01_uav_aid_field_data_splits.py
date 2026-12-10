import pandas as pd
import gc
import argparse

from pathlib import Path
from sklearn.model_selection import train_test_split
from common_utils import set_seed



if __name__ == "__main__":
    
    dataset_sizes = (100, 200, 400, 500)
    parser = argparse.ArgumentParser(description="Split UAV-AID field data into train, validation, and test sets.")
    parser.add_argument("--n_samples", 
                        type=int, 
                        default=100, 
                        choices=dataset_sizes, 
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
    
    if N_SAMPLES not in dataset_sizes:
        raise ValueError(f"Invalid number of samples: {N_SAMPLES}. Must be one of {dataset_sizes}.")
    
    # Insert the path to the directory containing the compiled Parquet files for the specified number of samples.
    COMPILED_DATA_PATH = Path(f"/mnt/uavirc_a/groups/uavirc/Efrem/uav_aid_{N_SAMPLES}/")
    
    SPLITS_PATH = Path(f"/mnt/uavirc_a/groups/uavirc/Efrem/uav_aid_{N_SAMPLES}/data_splits")
    SPLITS_PATH.mkdir(parents=True, exist_ok=True)
    
    
    TRAIN_PERCENTAGE = 0.7
    VAL_PERCENTAGE = 0.2
    TEST_PERCENTAGE = 0.1
    
    
    print("\nRead feature-engineered Parquet files...", flush=True)
    aero_public_df = pd.read_parquet(COMPILED_DATA_PATH / f"aero_data_engineered_{N_SAMPLES}.parquet")
    print('\nEngineered Aero DataFrame info:', flush=True)
    print(f'\tColumns: {aero_public_df.columns}', flush=True)
    print(f'\tNumber of rows:{len(aero_public_df)}', flush=True)
    print(f"\tNumber of Unique Wing_IDs: {len(aero_public_df['Wing_ID'].unique())}", flush=True)
    
    graph_fields_merged = pd.read_parquet(COMPILED_DATA_PATH / f"{GRAPH_TYPE}_graph_fields_data_engineered_{N_SAMPLES}.parquet")
    print('\nEngineered Graph DataFrame info:', flush=True)
    print(f'\tColumns: {graph_fields_merged.columns}', flush=True)
    print(f'\tNumber of rows:{len(graph_fields_merged)}', flush=True)
    print(f"\tNumber of Unique Wing_IDs: {len(graph_fields_merged['Wing_ID'].unique())}", flush=True)
    print("\nDone", flush=True)
    
    
    #### Split graphs into train and val sets ####
    print("\nSplitting into train, val, and test sets...", flush=True)
    # Get UAV-AIDs unique wing IDs because we want to split the data based on unique wings, not individual rows
    # This ensures that the same wing does not appear in both training and validation/test sets, which could lead to data leakage and overfitting.
    total_ids = aero_public_df['Wing_ID'].unique()
    
    if len(total_ids) != N_SAMPLES:
        raise ValueError(f"Expected {N_SAMPLES} unique wings, found {len(total_ids)}.")

    n_train = round(TRAIN_PERCENTAGE * len(total_ids))
    n_test = round(TEST_PERCENTAGE * len(total_ids))
    
    size_index = dataset_sizes.index(N_SAMPLES)
    
    if size_index == 0:
        # Preserve the original 100-wing split for the same seed and input order.
        train_ids, val_test_ids = train_test_split(
            total_ids, train_size=n_train, random_state=SEED
        )
        val_ids, test_ids = train_test_split(
            val_test_ids, test_size=n_test, random_state=SEED
        )
        
    else:
        previous_size = dataset_sizes[size_index - 1]
        previous_data_path = COMPILED_DATA_PATH.parent / f"uav_aid_{previous_size}"
        previous_split_dir = previous_data_path / "data_splits"
        previous_ids = pd.Index(pd.read_parquet(
            previous_data_path / f"aero_data_engineered_{previous_size}.parquet",
            columns=["Wing_ID"],
        )["Wing_ID"].unique())
        
        current_ids = pd.Index(total_ids)
        
        previous_splits = {}
        for name, fraction in (
            ("train", TRAIN_PERCENTAGE),
            ("val", VAL_PERCENTAGE),
            ("test", TEST_PERCENTAGE),
        ):
            count = round(fraction * previous_size)
            split_path = previous_split_dir / f"{name}_ids_{count}.csv"
            if not split_path.is_file():
                raise FileNotFoundError(
                    f"Missing {split_path}. Generate the {previous_size}-wing "
                    f"split first with --n_samples {previous_size}."
                )
            
            ids = pd.Index(pd.read_csv(split_path)["Wing_ID"])
            previous_splits[name] = ids
        
        previous_assignments = previous_splits["train"].append(
            [previous_splits["val"], previous_splits["test"]]
        )
        if not previous_assignments.is_unique:
            raise ValueError(f"Overlapping wing IDs in the splits under {previous_split_dir}.")
        
        # Retain every previous assignment and split only the newly added wings.
        new_ids = current_ids.difference(previous_ids)
        new_development_ids, new_test_ids = train_test_split(
            new_ids.to_numpy(),
            test_size=n_test - len(previous_splits["test"]),
            random_state=SEED,
        )
        
        new_train_ids, new_val_ids = train_test_split(
            new_development_ids,
            train_size=n_train - len(previous_splits["train"]),
            random_state=SEED,
        )
        
        train_ids = previous_splits["train"].append(pd.Index(new_train_ids))
        val_ids = previous_splits["val"].append(pd.Index(new_val_ids))
        test_ids = previous_splits["test"].append(pd.Index(new_test_ids))
    
    print(f"\tTraining set: {len(train_ids)} wings ({len(train_ids)/len(total_ids):.2%})", flush=True)
    print(f"\tValidation set: {len(val_ids)} wings ({len(val_ids)/len(total_ids):.2%})", flush=True)
    print(f"\tTest set: {len(test_ids)} wings ({len(test_ids)/len(total_ids):.2%})", flush=True)

    # Create the actual train, validation, and test DataFrames by filtering the original DataFrame based on the split wing IDs.
    aero_train_df = aero_public_df[aero_public_df['Wing_ID'].isin(train_ids)]
    aero_val_df   = aero_public_df[aero_public_df['Wing_ID'].isin(val_ids)]
    aero_test_df  = aero_public_df[aero_public_df['Wing_ID'].isin(test_ids)]
    
    graph_fields_train_df = graph_fields_merged[graph_fields_merged['Wing_ID'].isin(train_ids)]
    graph_fields_val_df   = graph_fields_merged[graph_fields_merged['Wing_ID'].isin(val_ids)]
    graph_fields_test_df  = graph_fields_merged[graph_fields_merged['Wing_ID'].isin(test_ids)]
    print("Done", flush=True)
    
    
    
    print("\nSaving ID splits to CSV...", flush=True)
    pd.DataFrame(train_ids, columns=['Wing_ID']).to_csv(SPLITS_PATH / f"train_ids_{int(N_SAMPLES*TRAIN_PERCENTAGE)}.csv", index=False)
    pd.DataFrame(val_ids, columns=['Wing_ID']).to_csv(SPLITS_PATH   / f"val_ids_{int(N_SAMPLES*VAL_PERCENTAGE)}.csv", index=False)
    pd.DataFrame(test_ids, columns=['Wing_ID']).to_csv(SPLITS_PATH  / f"test_ids_{int(N_SAMPLES*TEST_PERCENTAGE)}.csv", index=False)
    print("Done", flush=True)
    
    
    print("\nSaving splits to Parquet...", flush=True)
    aero_train_df.to_parquet(SPLITS_PATH / f"aero_train_data_{int(N_SAMPLES*TRAIN_PERCENTAGE)}.parquet", index=False)
    aero_val_df.to_parquet(SPLITS_PATH   / f"aero_val_data_{int(N_SAMPLES*VAL_PERCENTAGE)}.parquet", index=False)
    aero_test_df.to_parquet(SPLITS_PATH  / f"aero_test_data_{int(N_SAMPLES*TEST_PERCENTAGE)}.parquet", index=False)
    
    graph_fields_train_df.to_parquet(SPLITS_PATH / f"{GRAPH_TYPE}_graph_fields_train_data_{int(N_SAMPLES*TRAIN_PERCENTAGE)}.parquet", index=False)
    graph_fields_val_df.to_parquet(SPLITS_PATH   / f"{GRAPH_TYPE}_graph_fields_val_data_{int(N_SAMPLES*VAL_PERCENTAGE)}.parquet", index=False)
    graph_fields_test_df.to_parquet(SPLITS_PATH  / f"{GRAPH_TYPE}_graph_fields_test_data_{int(N_SAMPLES*TEST_PERCENTAGE)}.parquet", index=False)
    print("Done", flush=True)
    
    del aero_public_df, graph_fields_merged
    gc.collect()
    
    print("\nFiles saved successfully!", flush=True)
    