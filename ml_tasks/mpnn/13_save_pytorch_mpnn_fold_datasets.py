import pandas as pd
import time
import pickle as pkl
import sys
import torch
import gc
import argparse

from sklearn.preprocessing import StandardScaler
from pathlib import Path

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from mpnn_dataset import MPNN_DataSet
from ml_tasks.common_utils import set_seed


NUM_SAMPLES = [100, 200, 400]

parser = argparse.ArgumentParser(description="Save PyTorch MPNN datasets for UAV-AID datasets.")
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

set_seed(SEED)

MODEL_FOLDER_PATH = Path("/home/e/egiorgosm/uav-aid/ml_tasks/mpnn/model_files/")

# Read feature and target names
print("\n1. Loading feature and target names...", flush=True)
with open(MODEL_FOLDER_PATH / "node_features.pkl", "rb") as f:
    node_features = pkl.load(f)
with open(MODEL_FOLDER_PATH / "node_targets.pkl", "rb") as f:
    node_targets = pkl.load(f)
with open(MODEL_FOLDER_PATH / "edge_features.pkl", "rb") as f:
    edge_features = pkl.load(f)
with open(MODEL_FOLDER_PATH / "global_features.pkl", "rb") as f:
    global_features = pkl.load(f)
with open(MODEL_FOLDER_PATH / "global_targets.pkl", "rb") as f:
    global_targets = pkl.load(f)
print("Done", flush=True)




for n in NUM_SAMPLES:
    
    DATASETS_PATH = Path(f"/mnt/uavirc_a/groups/uavirc/Efrem/uav_aid_{n}/data_splits/{GRAPH_TYPE}_folds_{SEED}/")
    
    
    test_aero_df = pd.read_parquet(DATASETS_PATH / f"aero_test_data_{int(round(n * 0.1))}.parquet")
    test_field_df = pd.read_parquet(DATASETS_PATH / f"{GRAPH_TYPE}_graph_fields_test_data_{int(round(n * 0.1))}.parquet")
    
    X_test_node, y_test_node = test_field_df[node_features], test_field_df[node_targets]
    X_test_global, y_test_global = test_aero_df[global_features], test_aero_df[global_targets]
    
    
    
    for i in range(5):
        
        ########################################### DATA LOADING ###########################################
        print(f"\n1. Loading fold {i} datasets...", flush=True)
        train_aero_df = pd.read_parquet(DATASETS_PATH / f"aero_train_data_{int(round(n * 0.9 * 0.8))}_fold_{i}.parquet")
        train_field_df = pd.read_parquet(DATASETS_PATH / f"{GRAPH_TYPE}_graph_fields_train_data_{int(round(n * 0.9 * 0.8))}_fold_{i}.parquet")
        
        val_aero_df = pd.read_parquet(DATASETS_PATH / f"aero_val_data_{int(round(n * 0.9 * 0.2))}_fold_{i}.parquet")
        val_field_df = pd.read_parquet(DATASETS_PATH / f"{GRAPH_TYPE}_graph_fields_val_data_{int(round(n * 0.9 * 0.2))}_fold_{i}.parquet")
        print("Done", flush=True)
        
        
        ########################################### FEATURE - TARGET SPLIT ###########################################
        print(f"\n2. Splitting fold {i} to features and targets...", flush=True)
        X_train_node, y_train_node = train_field_df[node_features], train_field_df[node_targets]
        X_val_node, y_val_node = val_field_df[node_features], val_field_df[node_targets]
        
        X_train_global, y_train_global = train_aero_df[global_features], train_aero_df[global_targets]
        X_val_global, y_val_global = val_aero_df[global_features], val_aero_df[global_targets]
        print("Done", flush=True)


        ########################################### FEATURE - TARGET SCALING ###########################################
        print(f"\n3. Scaling features and targets for fold {i}...", flush=True)
        #### Node-level ####
        node_feature_scaler = StandardScaler()
        X_train_node_scaled = node_feature_scaler.fit_transform(X_train_node)
        X_val_node_scaled  = node_feature_scaler.transform(X_val_node)
        X_test_node_scaled = node_feature_scaler.transform(X_test_node)
        
        node_target_scaler  = StandardScaler()
        y_train_node_scaled = node_target_scaler.fit_transform(y_train_node)
        y_val_node_scaled  = node_target_scaler.transform(y_val_node)
        y_test_node_scaled  = node_target_scaler.transform(y_test_node)
        
        #### Globals ####
        global_feature_scaler = StandardScaler()
        X_train_global_scaled = global_feature_scaler.fit_transform(X_train_global)
        X_val_global_scaled  = global_feature_scaler.transform(X_val_global)
        X_test_global_scaled = global_feature_scaler.transform(X_test_global)
        # No need to scale global targets
        print("Done", flush=True)
        
        del X_train_node, X_val_node
        del y_train_node, y_val_node
        del X_train_global, X_val_global
        gc.collect()
        
        
        ########################################### BUILD TENSORS ###########################################
        print("\n4. Build feature/target tensors", flush=True)
        # Node-level
        X_train_node_tensor = torch.tensor(X_train_node_scaled, dtype=torch.float32)
        X_val_node_tensor  = torch.tensor(X_val_node_scaled, dtype=torch.float32)
        X_test_node_tensor  = torch.tensor(X_test_node_scaled, dtype=torch.float32)
        
        y_train_node_tensor = torch.tensor(y_train_node_scaled, dtype=torch.float32)
        y_val_node_tensor  = torch.tensor(y_val_node_scaled, dtype=torch.float32)
        y_test_node_tensor  = torch.tensor(y_test_node_scaled, dtype=torch.float32)

        # Globals
        X_train_global_tensor = torch.tensor(X_train_global_scaled, dtype=torch.float32)
        X_val_global_tensor  = torch.tensor(X_val_global_scaled, dtype=torch.float32)
        X_test_global_tensor  = torch.tensor(X_test_global_scaled, dtype=torch.float32)
        
        y_train_global_tensor = torch.tensor(y_train_global.to_numpy(), dtype=torch.float32)
        y_val_global_tensor  = torch.tensor(y_val_global.to_numpy(), dtype=torch.float32)
        y_test_global_tensor  = torch.tensor(y_test_global.to_numpy(), dtype=torch.float32)
        print("Done", flush=True)
        
        del X_train_node_scaled, X_val_node_scaled, X_test_node_scaled
        del y_train_node_scaled, y_val_node_scaled, y_test_node_scaled
        del X_train_global_scaled, X_val_global_scaled, X_test_global_scaled
        del y_train_global, y_val_global
        gc.collect()
        
        
        ########################################### BUILD TORCH DATASETS ###########################################
        print("\n5. Building Torch datasets...", flush=True)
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
        
        del train_aero_df, train_field_df
        del val_aero_df, val_field_df
        
        del X_train_node_tensor, X_val_node_tensor, X_test_node_tensor
        del y_train_node_tensor, y_val_node_tensor, y_test_node_tensor
        del X_train_global_tensor, X_val_global_tensor, X_test_global_tensor
        del y_train_global_tensor, y_val_global_tensor, y_test_global_tensor
        gc.collect()
        
        
        # Fit using one graph per training wing.
        # partial_fit avoids concatenating all training edges into another array.
        print("\n6. Scale edge attributes...", flush=True)
        edge_feature_scaler = StandardScaler()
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
        print("Done", flush=True)



        print("\n7. Saving Torch datasets...", flush=True)
        torch.save(
            (train_dataset.data, train_dataset.slices),
            DATASETS_PATH / f"train_mpnn_{int(round(n * 0.9 * 0.8))}_{GRAPH_TYPE}_dataset_fold_{i}.pt",
            pickle_protocol=4,
        )
        
        torch.save(
            (val_dataset.data, val_dataset.slices),
            DATASETS_PATH / f"val_mpnn_{int(round(n * 0.9 * 0.2))}_{GRAPH_TYPE}_dataset_fold_{i}.pt",
            pickle_protocol=4,
        )
        
        torch.save(
            (test_dataset.data, test_dataset.slices),
            DATASETS_PATH / f"test_mpnn_{int(round(n * 0.1))}_{GRAPH_TYPE}_dataset_fold_{i}.pt",
            pickle_protocol=4,
        )
        print("Done", flush=True)
        
        del train_dataset, val_dataset, test_dataset
        gc.collect()