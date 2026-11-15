"""Create five nested 80/20 train/validation folds from the existing 90% development data.

The original 10% test set is kept untouched for final evaluation.
For each fold, train and validation wing IDs remain nested across 100/200/400.
Outputs are saved in each dataset's data_splits/folds/ directory.
"""


from pathlib import Path
import numpy as np
import pandas as pd
import shutil
import argparse

from common_utils import set_seed

BASE_PATH = Path("/mnt/uavirc_a/groups/uavirc/Efrem")
DATASET_SIZES = [100, 200, 400]
N_FOLDS = 5

parser = argparse.ArgumentParser(description="Create nested train/validation folds for UAV-AID datasets.")

parser.add_argument("--seed",
                    type=int,
                    default=42,
                    choices=[42, 37, 11],
                    help="Random seed for reproducibility.")
parser.add_argument("--graph_type",
                    type=str,
                    default="patch",
                    choices=["custom", "cfd", "patch"],
                    help="Type of graph data to process.")

SEED = parser.parse_args().seed
GRAPH_TYPE = parser.parse_args().graph_type

rng = np.random.default_rng(SEED)
previous_ids = np.array([], dtype=int)
test_ids = np.array([], dtype=int)
val_folds = [np.array([], dtype=int) for _ in range(N_FOLDS)]


for n in DATASET_SIZES:
    
    set_seed(SEED)
    DATA_PATH = BASE_PATH / f"uav_aid_{n}"
    OUTPUT_PATH = DATA_PATH / "data_splits" / f"{GRAPH_TYPE}_folds_{SEED}"
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    
    # Get the complete wing population from the unsplit engineered Aero data.
    aero_df = pd.read_parquet(DATA_PATH / f"aero_data_engineered_{n}.parquet")
    total_ids = aero_df["Wing_ID"].unique()
    
    # Extend the held-out test set using only newly added wings.
    assert np.isin(previous_ids, total_ids).all(), "Dataset populations are not nested."
    new_ids = np.setdiff1d(total_ids, previous_ids)
    shuffled_ids = rng.permutation(new_ids)
    n_new_test = round(0.1 * n) - len(test_ids)
    test_ids = np.concatenate([test_ids, shuffled_ids[:n_new_test]])
    
    
    # Split the remaining new wings across the 5 validation folds.
    new_val_folds = np.array_split(shuffled_ids[n_new_test:], N_FOLDS)
    cv_ids = total_ids[~np.isin(total_ids, test_ids)]

    pd.DataFrame({"Wing_ID": test_ids}).to_csv(
        OUTPUT_PATH / f"test_ids_{len(test_ids)}.csv", index=False
    )

    for fold in range(N_FOLDS):
        val_folds[fold] = np.concatenate([val_folds[fold], new_val_folds[fold]])
        val_ids = val_folds[fold]
        train_ids = cv_ids[~np.isin(cv_ids, val_ids)]

        pd.DataFrame({"Wing_ID": train_ids}).to_csv(
            OUTPUT_PATH / f"train_ids_{len(train_ids)}_fold_{fold}.csv", index=False
        )
        pd.DataFrame({"Wing_ID": val_ids}).to_csv(
            OUTPUT_PATH / f"val_ids_{len(val_ids)}_fold_{fold}.csv", index=False
        )

    # Export Parquets using only the feature-engineered datasets.
    for prefix, df in [
        ("aero", aero_df),
        (f"{GRAPH_TYPE}_graph_fields", pd.read_parquet(DATA_PATH / f"{GRAPH_TYPE}_graph_fields_data_engineered_{n}.parquet")),
    ]:
        df.loc[df["Wing_ID"].isin(test_ids)].to_parquet(
            OUTPUT_PATH / f"{prefix}_test_data_{len(test_ids)}.parquet", index=False
        )
        
        for fold in range(N_FOLDS):
            val_mask = df["Wing_ID"].isin(val_folds[fold])
            train_mask = ~val_mask & ~df["Wing_ID"].isin(test_ids)
            n_train = len(cv_ids) - len(val_folds[fold])
            n_val = len(val_folds[fold])

            df.loc[train_mask].to_parquet(
                OUTPUT_PATH / f"{prefix}_train_data_{n_train}_fold_{fold}.parquet",
                index=False,
            )
            df.loc[val_mask].to_parquet(
                OUTPUT_PATH / f"{prefix}_val_data_{n_val}_fold_{fold}.parquet",
                index=False,
            )
            
        del df
        
    previous_ids = total_ids
    print(f"Done: {n} wings | {len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test | seed {SEED}", flush=True)
