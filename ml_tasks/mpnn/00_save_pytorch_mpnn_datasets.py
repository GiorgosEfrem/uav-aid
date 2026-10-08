import pandas as pd
import numpy as np
import time
import pickle
import sys

from pathlib import Path

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from sklearn.preprocessing import StandardScaler

import torch

from mpnn_dataset import MPNN_DataSet

from ml_tasks.common_utils import set_seed


NUM_SAMPLES = 400
SEED = 42
set_seed(SEED)

MODEL_FOLDER_PATH = Path("/home/e/egiorgosm/uav-aid/ml_tasks/mpnn/model_files")
MODEL_FOLDER_PATH.mkdir(parents=True, exist_ok=True)

TRAINED_MODEL_FOLDER_PATH = MODEL_FOLDER_PATH / f"model_{NUM_SAMPLES}"
TRAINED_MODEL_FOLDER_PATH.mkdir(parents=True, exist_ok=True)

DATASETS_PATH = Path(f"/mnt/uavirc_a/groups/uavirc/Efrem/uav_aid_{NUM_SAMPLES}/data_splits/")



########################################### DATA LOADING ###########################################
print("\n1. Loading datasets...", flush=True)
train_aero_df = pd.read_parquet(DATASETS_PATH / f"aero_train_data_{int(round(NUM_SAMPLES * 0.7))}.parquet")
train_field_df = pd.read_parquet(DATASETS_PATH / f"custom_graph_fields_train_data_{int(round(NUM_SAMPLES * 0.7))}.parquet")

val_aero_df = pd.read_parquet(DATASETS_PATH / f"aero_val_data_{int(round(NUM_SAMPLES * 0.2))}.parquet")
val_field_df = pd.read_parquet(DATASETS_PATH / f"custom_graph_fields_val_data_{int(round(NUM_SAMPLES * 0.2))}.parquet")

test_aero_df = pd.read_parquet(DATASETS_PATH / f"aero_test_data_{int(round(NUM_SAMPLES * 0.1))}.parquet")
test_field_df = pd.read_parquet(DATASETS_PATH / f"custom_graph_fields_test_data_{int(round(NUM_SAMPLES * 0.1))}.parquet")
print("Done", flush=True)

print(test_field_df.head(), flush=True)


########################################### FEATURE - TARGET SPLIT ###########################################
#### Split into features and targets ####
print("\n2. Spiting sets into features and targets...", flush=True)
node_features = [
    'x_hat', 'y_hat', 'z_hat', 
    'nx', 'ny', 'nz', 
    'area_hat', 
    'Un', 'alpha_eff',
    'Ut_x', 'Ut_y', 'Ut_z',
    'sin_AoA', 'cos_AoA',
    'ln_Re'
]

node_targets = ['cp', 'cf_x', 'cf_y', 'cf_z']

edge_features = [
    'rel_x', 'rel_y', 'rel_z', 
    "edge_length",
    'dir_x', 'dir_y', 'dir_z', 
    'normal_dot'
]

global_features = [
    'b_1', 'b_2', 
    'c_1', 'c_2', 'c_3', 
    'sweep_1', 'sweep_2', 
    'twist_1', 'twist_2', 
    'dihedral_1', 'dihedral_2', 
    'MAC', 'AR', 'RefSurface', 
    'AoA', 'AoA_squared', 'sin_AoA', 'cos_AoA', 'sin_AoA_squared', 'cos_AoA_squared',
    'Velocity', 'Re', 'ln_Re', 'Ma', 'q',
    'lv_11', 'lv_12', 'lv_13', 'lv_14', 'lv_15', 'lv_16', 'lv_17', 'lv_18', 
    'lv_21', 'lv_22', 'lv_23', 'lv_24', 'lv_25', 'lv_26', 'lv_27', 'lv_28',
    'lv_31', 'lv_32', 'lv_33', 'lv_34', 'lv_35', 'lv_36', 'lv_37', 'lv_38',
]

global_targets = ['CL', 'CD', 'Cm_0']


X_train_node, y_train_node = train_field_df[node_features], train_field_df[node_targets]
X_val_node, y_val_node = val_field_df[node_features], val_field_df[node_targets]
X_test_node, y_test_node = test_field_df[node_features], test_field_df[node_targets]

X_train_global, y_train_global = train_aero_df[global_features], train_aero_df[global_targets]
X_val_global, y_val_global = val_aero_df[global_features], val_aero_df[global_targets]
X_test_global, y_test_global = test_aero_df[global_features], test_aero_df[global_targets]
print("Done", flush=True)


print("\n3. Saving feature and target list names in pkl files...", flush=True)
node_features_path = MODEL_FOLDER_PATH / 'node_features.pkl'
with open(node_features_path, 'wb') as file:
    pickle.dump(node_features, file)

node_targets_path = MODEL_FOLDER_PATH / 'node_targets.pkl'
with open(node_targets_path, 'wb') as file:
    pickle.dump(node_targets, file)

edge_features_path = MODEL_FOLDER_PATH / 'edge_features.pkl'
with open(edge_features_path, 'wb') as file:
    pickle.dump(edge_features, file)

global_features_path = MODEL_FOLDER_PATH / 'global_features.pkl'
with open(global_features_path, 'wb') as file:
    pickle.dump(global_features, file)
    
global_targets_path = MODEL_FOLDER_PATH / 'global_targets.pkl'
with open(global_targets_path, 'wb') as file:
    pickle.dump(global_targets, file)
print("Done", flush=True)



########################################### Clip extreme Cf outliers ###########################################
print("\n4. Clipping extreme CFD outliers in node targets...")
print("Train Max Cp:", np.abs(y_train_node['cp']).max())
print("Val Max Cp:", np.abs(y_val_node['cp']).max())
print("Test Max Cp:", np.abs(y_test_node['cp']).max())

print("Train Max Cf_x:", np.abs(y_train_node['cf_x']).max())
print("Val Max Cf_x:", np.abs(y_val_node['cf_x']).max())
print("Test Max Cf_x:", np.abs(y_test_node['cf_x']).max())

print("Train Max Cf_y:", np.abs(y_train_node['cf_y']).max())
print("Val Max Cf_y:", np.abs(y_val_node['cf_y']).max())
print("Test Max Cf_y:", np.abs(y_test_node['cf_y']).max())

print("Train Max Cf_z:", np.abs(y_train_node['cf_z']).max())
print("Val Max Cf_z:", np.abs(y_val_node['cf_z']).max())
print("Test Max Cf_z:", np.abs(y_test_node['cf_z']).max())

for col in ['cp', 'cf_x', 'cf_y', 'cf_z']:
    # Find the 99.9th percentile of the absolute values to use as a safe physical limit
    limit = np.percentile(np.abs(y_train_node[col]), 99.9)
    
    # Clip train and test sets to this limit
    y_train_node[col] = np.clip(y_train_node[col], -limit, limit)
    y_val_node[col] = np.clip(y_val_node[col], -limit, limit)
    y_test_node[col] = np.clip(y_test_node[col], -limit, limit)
    
    print(f"Clipped {col} to +/- {limit:.4f}")
print("Done", flush=True)




########################################### FEATURE - TARGET SCALING ###########################################
print("\n5. Scaling features and targets...", flush=True)
#### Node-level ####
node_feature_scaler = StandardScaler()
X_train_node_scaled = node_feature_scaler.fit_transform(X_train_node)
X_val_node_scaled = node_feature_scaler.transform(X_val_node)
X_test_node_scaled  = node_feature_scaler.transform(X_test_node)

node_target_scaler  = StandardScaler()
y_train_node_scaled = node_target_scaler.fit_transform(y_train_node)
y_val_node_scaled = node_target_scaler.transform(y_val_node)
y_test_node_scaled  = node_target_scaler.transform(y_test_node)

#### Globals ####
global_feature_scaler = StandardScaler()
X_train_global_scaled = global_feature_scaler.fit_transform(X_train_global)
X_val_global_scaled = global_feature_scaler.transform(X_val_global)
X_test_global_scaled  = global_feature_scaler.transform(X_test_global)
# No need to scale global targets
print("Done", flush=True)


print("\n6. Saving scalers for latter use...", flush=True)
node_feature_scaler_path = TRAINED_MODEL_FOLDER_PATH / 'node_feature_scaler.pth'
torch.save(node_feature_scaler, node_feature_scaler_path)

node_target_scaler_path = TRAINED_MODEL_FOLDER_PATH / 'node_target_scaler.pth'
torch.save(node_target_scaler, node_target_scaler_path)

global_feature_scaler_path = TRAINED_MODEL_FOLDER_PATH / 'global_feature_scaler.pth'
torch.save(global_feature_scaler, global_feature_scaler_path)
print("Done", flush=True)



########################################### BUILD TENSORS ###########################################
print("\n7. Build feature/target tensors", flush=True)
# Node-level
X_train_node_tensor = torch.tensor(X_train_node_scaled, dtype=torch.float32)
X_val_node_tensor = torch.tensor(X_val_node_scaled, dtype=torch.float32)
X_test_node_tensor  = torch.tensor(X_test_node_scaled, dtype=torch.float32)

y_train_node_tensor = torch.tensor(y_train_node_scaled, dtype=torch.float32)
y_val_node_tensor = torch.tensor(y_val_node_scaled, dtype=torch.float32)
y_test_node_tensor  = torch.tensor(y_test_node_scaled, dtype=torch.float32)

# Globals
X_train_global_tensor = torch.tensor(X_train_global_scaled, dtype=torch.float32)
X_val_global_tensor = torch.tensor(X_val_global_scaled, dtype=torch.float32)
X_test_global_tensor  = torch.tensor(X_test_global_scaled, dtype=torch.float32)

y_train_global_tensor = torch.tensor(y_train_global.to_numpy(), dtype=torch.float32)
y_val_global_tensor = torch.tensor(y_val_global.to_numpy(), dtype=torch.float32)
y_test_global_tensor  = torch.tensor(y_test_global.to_numpy(), dtype=torch.float32)
print("Done", flush=True)



########################################### BUILD TORCH DATASETS ###########################################
print("\n8. Building Torch datasets...", flush=True)
dataset_timer = time.time()
train_dataset = MPNN_DataSet(
    df_fields=train_field_df,
    df_aero=train_aero_df,
    X_node_tensor=X_train_node_tensor, y_node_tensor=y_train_node_tensor,
    X_global_tensor=X_train_global_tensor, y_global_tensor=y_train_global_tensor,
    node_features=node_features, node_targets=node_targets,
    edge_features=edge_features,
    global_features=global_features, global_targets=global_targets,
)

val_dataset = MPNN_DataSet(
    df_fields=val_field_df,
    df_aero=val_aero_df,
    X_node_tensor=X_val_node_tensor, y_node_tensor=y_val_node_tensor,
    X_global_tensor=X_val_global_tensor, y_global_tensor=y_val_global_tensor,
    node_features=node_features, node_targets=node_targets,
    edge_features=edge_features,
    global_features=global_features, global_targets=global_targets,
)

test_dataset = MPNN_DataSet(
    df_fields=test_field_df,
    df_aero=test_aero_df,
    X_node_tensor=X_test_node_tensor, y_node_tensor=y_test_node_tensor,
    X_global_tensor=X_test_global_tensor, y_global_tensor=y_test_global_tensor,
    node_features=node_features, node_targets=node_targets,
    edge_features=edge_features,
    global_features=global_features, global_targets=global_targets,
)

time_taken_to_create_datasets = time.time() - dataset_timer
print(f"[TIMER] Time taken to create datasets: {time_taken_to_create_datasets:.2f} sec", flush=True)
print("Done", flush=True)


print("\n9. Scale edge attributes...", flush=True)
edge_feature_scaler = StandardScaler()

# Fit using one graph per training wing.
# partial_fit avoids concatenating all training edges into another array.
seen_wings = set()

for graph_idx, (wing_id, _) in enumerate(train_dataset.keys):
    if wing_id in seen_wings:
        continue
    
    edge_attr = train_dataset[graph_idx].edge_attr.numpy()
    edge_feature_scaler.partial_fit(edge_attr)
    seen_wings.add(wing_id)

# Apply the same training statistics to all three datasets.
for dataset in (train_dataset, val_dataset, test_dataset):
    edge_attr = dataset._data.edge_attr
    
    edge_mean = torch.as_tensor(
        edge_feature_scaler.mean_,
        dtype=edge_attr.dtype,
        device=edge_attr.device
    )
    
    edge_scale = torch.as_tensor(
        edge_feature_scaler.scale_,
        dtype=edge_attr.dtype,
        device=edge_attr.device
    )
    
    # StandardScaler transformation, performed in place to save memory.
    edge_attr.sub_(edge_mean).div_(edge_scale)
    
    # Clear cached graph objects after updating collated storage.
    dataset._data_list = None
    
edge_feature_scaler_path = TRAINED_MODEL_FOLDER_PATH / 'edge_feature_scaler.pth'
torch.save(edge_feature_scaler, edge_feature_scaler_path)
print("Done", flush=True)



print("\n10. Saving Torch datasets...", flush=True)
torch.save(
    (train_dataset.data, train_dataset.slices),
    DATASETS_PATH / f"train_mpnn_{int(round(NUM_SAMPLES * 0.7))}_custom_dataset.pt",
    pickle_protocol=4,
)

torch.save(
    (val_dataset.data, val_dataset.slices),
    DATASETS_PATH / f"val_mpnn_{int(round(NUM_SAMPLES * 0.2))}_custom_dataset.pt",
    pickle_protocol=4,
)

torch.save(
    (test_dataset.data, test_dataset.slices),
    DATASETS_PATH / f"test_mpnn_{int(round(NUM_SAMPLES * 0.1))}_custom_dataset.pt",
    pickle_protocol=4,
)

print("Done", flush=True)