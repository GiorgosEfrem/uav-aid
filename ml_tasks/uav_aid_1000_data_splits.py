import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split


UAV_AID_1000_DATASET = Path("data/uav_aid_1000_wing_polars.csv")
SPLITS_PATH = Path("ml_tasks/mlp/model_files/data_splits")
if not SPLITS_PATH.exists():
    SPLITS_PATH.mkdir(parents=True, exist_ok=True)

SEED = 42
TRAIN_PERCENTAGE = 0.7
VAL_PERCENTAGE = 0.2
TEST_PERCENTAGE = 0.1


#### Load UAV-AID database ####
print("\n1. Loading uav-aid curated aerodynamics database", flush=True)
uav_aid_df = pd.read_csv(UAV_AID_1000_DATASET)
print('DataFrame info:', flush=True)
print(f'\tColumns: {uav_aid_df.columns}', flush=True)
print(f'\tNumber of rows:{len(uav_aid_df)}', flush=True)
print(f"\tNumber of Unique Wing_IDs: {len(uav_aid_df['Wing_ID'].unique())}", flush=True)
print("Done", flush=True)


#### Check for NaNs ####
print("\n2. Checking for NaNs in uav_aid_df...", flush=True)
nan_counts = uav_aid_df.isna().sum()
total_nans = nan_counts.sum()
if total_nans == 0:
    print("\tNo NaNs found in uav_aid_df.", flush=True)
else:
    print("\tNaNs detected in uav_aid_df!", flush=True)
    print(nan_counts[nan_counts > 0])
print("Done", flush=True)


#### Feature Engineering ####
print("\n3. Feature Engineering...", flush=True)
uav_aid_df['AoA_squared'] = uav_aid_df['AoA']**2

uav_aid_df['sin_AoA'] = np.sin(np.deg2rad(uav_aid_df['AoA']))
uav_aid_df['cos_AoA'] = np.cos(np.deg2rad(uav_aid_df['AoA']))

uav_aid_df['sin_2AoA'] = np.sin(2 * np.deg2rad(uav_aid_df['AoA']))
uav_aid_df['cos_2AoA'] = np.cos(2 * np.deg2rad(uav_aid_df['AoA']))

uav_aid_df['sin_AoA_squared'] = uav_aid_df['sin_AoA']**2
uav_aid_df['cos_AoA_squared'] = uav_aid_df['cos_AoA']**2

uav_aid_df['q'] = 0.5 * uav_aid_df['Density'] * (uav_aid_df['Velocity']**2)
uav_aid_df['ln_Re'] = np.log(uav_aid_df['Re'])

uav_aid_df["tr_1"] = uav_aid_df["c_2"] / uav_aid_df["c_1"]
uav_aid_df["tr_2"] = uav_aid_df["c_3"] / uav_aid_df["c_2"]
print("Done", flush=True)


#### Split into train, val and test sets ####
print("\n4. Splitting into train, val, and test sets...", flush=True)
# Get UAV-AIDs unique wing IDs because we want to split the data based on unique wings, not individual rows
# This ensures that the same wing does not appear in both training and validation/test sets, which could lead to data leakage and overfitting.
uav_aid_ids = uav_aid_df['Wing_ID'].unique()

# Splitting the unique wing IDs into training, validation, and test sets based on the specified percentages
uav_aid_train_ids, uav_aid_val_test_ids = train_test_split(uav_aid_ids, test_size=(1-TRAIN_PERCENTAGE), random_state=SEED)
uav_aid_val_ids, uav_aid_test_ids = train_test_split(uav_aid_val_test_ids, test_size=TEST_PERCENTAGE/(TEST_PERCENTAGE+VAL_PERCENTAGE), random_state=SEED)

# Now, we can create the actual train, validation, and test DataFrames by filtering the original DataFrame based on the split wing IDs.
uav_aid_train_df = uav_aid_df[uav_aid_df['Wing_ID'].isin(uav_aid_train_ids)]
uav_aid_val_df = uav_aid_df[uav_aid_df['Wing_ID'].isin(uav_aid_val_ids)]
uav_aid_test_df = uav_aid_df[uav_aid_df['Wing_ID'].isin(uav_aid_test_ids)]
print("Done", flush=True)


#### Save sets to CSV ####
print("\n5. Saving sets to CSV...", flush=True)
uav_aid_train_df.to_csv(SPLITS_PATH / f"train_data_{int(1000*TRAIN_PERCENTAGE)}.csv", index=False)
uav_aid_val_df.to_csv(SPLITS_PATH   / f"val_data_{int(1000*VAL_PERCENTAGE)}.csv", index=False)
uav_aid_test_df.to_csv(SPLITS_PATH  / f"test_data_{int(1000*TEST_PERCENTAGE)}.csv", index=False)
print("Done", flush=True)
