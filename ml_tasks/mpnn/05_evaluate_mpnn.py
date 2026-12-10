import pickle as pkl
import json
import sys
import argparse
import numpy as np
import os

import torch
from torch_geometric.loader import DataLoader
from torch_geometric.data import InMemoryDataset

from pathlib import Path

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from mpnn_model import MPNN_model
from mpnn_plots import plot_pred_vs_truth_mpnn
from mpnn_utils import get_CLmax_CDmin_mpnn
from mpnn_test_diagnostics import plot_mpnn_test_diagnostics

from ml_tasks.common_utils import set_seed
from ml_tasks.common_plots import (
    plot_clmax_density_heatmap, 
    plot_cdmin_density_heatmap
)


import time



parser = argparse.ArgumentParser(description="Evaluate MPNN model on UAV-AID datasets.")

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
NUM_SAMPLES = args.n_samples
GRAPH_TYPE = args.graph_type
SEED = args.seed
set_seed(SEED)

DEVICE ='cuda' if torch.cuda.is_available() else 'cpu'
print(f"\nUsing device: {DEVICE}", flush=True)


MODEL_FOLDER_PATH = Path("ml_tasks/mpnn/model_files")

TRAINED_MODEL_FOLDER_PATH = MODEL_FOLDER_PATH / f"model_{NUM_SAMPLES}_{GRAPH_TYPE}"

DATASETS_PATH = Path(f"/mnt/uavirc_a/groups/uavirc/Efrem/uav_aid_{NUM_SAMPLES}/data_splits/datasets/")

HYPERPARAMETERS_FILE = MODEL_FOLDER_PATH / "mpnn_hyperparameters.json"
with open(HYPERPARAMETERS_FILE, "r") as f:
    hp = json.load(f)

PLOT_PATH = TRAINED_MODEL_FOLDER_PATH / "figures"

POLAR_PATH = TRAINED_MODEL_FOLDER_PATH / "polars"
POLAR_PATH.mkdir(parents=True, exist_ok=True)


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


# Load scalers
print("\n2. Loading scalers...", flush=True)
with open(TRAINED_MODEL_FOLDER_PATH / "node_feature_scaler.pth", "rb") as f:
    node_feature_scaler = torch.load(f, map_location=DEVICE, weights_only=False)
with open(TRAINED_MODEL_FOLDER_PATH / "node_target_scaler.pth", "rb") as f:
    node_target_scaler = torch.load(f, map_location=DEVICE, weights_only=False)
with open(TRAINED_MODEL_FOLDER_PATH / "edge_feature_scaler.pth", "rb") as f:
    edge_feature_scaler = torch.load(f, map_location=DEVICE, weights_only=False)
with open(TRAINED_MODEL_FOLDER_PATH / "global_feature_scaler.pth", "rb") as f:
    global_feature_scaler = torch.load(f, map_location=DEVICE, weights_only=False)
print("Done", flush=True)


# Load Datasets
print("\n3. Loading Datasets...", flush=True)
train_data, train_slices = torch.load(
    DATASETS_PATH / f"train_mpnn_{int(round(NUM_SAMPLES * 0.7))}_{GRAPH_TYPE}_dataset.pt",
    weights_only=False,
)
train_dataset = InMemoryDataset()
train_dataset.data = train_data
train_dataset.slices = train_slices

val_data, val_slices = torch.load(
    DATASETS_PATH / f"val_mpnn_{int(round(NUM_SAMPLES * 0.2))}_{GRAPH_TYPE}_dataset.pt",
    weights_only=False,
)
val_dataset = InMemoryDataset()
val_dataset.data = val_data
val_dataset.slices = val_slices

test_data, test_slices = torch.load(
    DATASETS_PATH / f"test_mpnn_{int(round(NUM_SAMPLES * 0.1))}_{GRAPH_TYPE}_dataset.pt",
    weights_only=False,
)
test_dataset = InMemoryDataset()
test_dataset.data = test_data
test_dataset.slices = test_slices
print("Done", flush=True)



print("\n4. Creating graph dataloaders...", flush=True)
train_loader = DataLoader(
    train_dataset, 
    batch_size=hp["batch_size"],
    shuffle=True
)

val_loader = DataLoader(
    val_dataset, 
    batch_size=hp["batch_size"],
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=hp["batch_size"],
    shuffle=False
)
print("Done", flush=True)


################################## LOAD THE TRAINED MODEL ##################################
print("\n5. Loading the model...", flush=True)
model = MPNN_model(
    node_features=node_features,
    node_encoder_dims=[hp[f"node_encoder_dim_{i}"] 
                        for i in range(hp["node_encoder_layers"])],
    
    edge_features=edge_features,
    edge_encoder_dims=[hp[f"edge_encoder_dim_{i}"] 
                        for i in range(hp["edge_encoder_layers"])],
    
    global_features=global_features,
    
    mpnn_depth=hp["mpnn_depth"],
    message_hidden_dim=hp["message_hidden_dim"],
    update_hidden_dim=hp["update_hidden_dim"],
    aggr=hp["aggregation_function"],
    dropout_rate=hp["dropout_rate"],
    
    node_decoder_dims=[hp[f"node_decoder_dim_{i}"] 
                        for i in range(hp["node_decoder_layers"])],
    node_targets=node_targets
).to(DEVICE)

trained_model_state = torch.load(TRAINED_MODEL_FOLDER_PATH / "trained_model_state.pth", 
                                 map_location=DEVICE, 
                                 weights_only=True)
model.load_state_dict(trained_model_state)
model.eval()
print("Done", flush=True)




################################## TEST & PLOTS ##################################
with torch.no_grad():
    
    # PREDICTIONS VS TRUTH
    plot_pred_vs_truth_mpnn(
        model=model,
        data_loader=train_loader,
        node_target_names=node_targets,
        global_target_names=global_targets,
        node_feature_scaler=node_feature_scaler,
        node_target_scaler=node_target_scaler,
        global_feature_scaler=global_feature_scaler,
        save_path_node=PLOT_PATH / "train_node_pred_vs_truth.png",
        save_path_global=PLOT_PATH / "train_global_pred_vs_truth.png"
    )
    
    plot_pred_vs_truth_mpnn(
        model=model,
        data_loader=val_loader,
        node_target_names=node_targets,
        global_target_names=global_targets,
        node_feature_scaler=node_feature_scaler,
        node_target_scaler=node_target_scaler,
        global_feature_scaler=global_feature_scaler,
        save_path_node=PLOT_PATH / "val_node_pred_vs_truth.png",
        save_path_global=PLOT_PATH / "val_global_pred_vs_truth.png"
    )
    
    plot_pred_vs_truth_mpnn(
        model=model,
        data_loader=test_loader,
        node_target_names=node_targets,
        global_target_names=global_targets,
        node_feature_scaler=node_feature_scaler,
        node_target_scaler=node_target_scaler,
        global_feature_scaler=global_feature_scaler,
        save_path_node=PLOT_PATH / "test_node_pred_vs_truth.png",
        save_path_global=PLOT_PATH / "test_global_pred_vs_truth.png"
    )
    
    
    # CLmax and CDmin DENSITY HEATMAPS
    AoA_grid_deg = np.arange(-5.0, 22.0, 1.0)
    
    (aoa_true_clmax_all,
     aoa_true_cdmin_all,
     cl_true_all,
     cd_true_all,
     aoa_pred_clmax_all,
     aoa_pred_cdmin_all,
     cl_pred_all,
     cd_pred_all
     ) = get_CLmax_CDmin_mpnn(
        model=model,
        dataset=test_dataset,
        node_feature_scaler=node_feature_scaler,
        node_target_scaler=node_target_scaler,
        global_feature_scaler=global_feature_scaler,
        node_features=node_features,
        global_features=global_features,
        device=DEVICE,
        aoa_grid_deg=AoA_grid_deg
    )
    
    plot_clmax_density_heatmap(
            aoa_true=aoa_true_clmax_all,
            cl_true=cl_true_all,
            aoa_pred=aoa_pred_clmax_all,
            cl_pred=cl_pred_all,
            save_path=os.path.join(PLOT_PATH, f"clmax_aoa_kde_test.png"),
            xlim=(10., 25.),
            levels=15
        )
    
    plot_cdmin_density_heatmap(
        aoa_true=aoa_true_cdmin_all,
        cd_true=cd_true_all,
        aoa_pred=aoa_pred_cdmin_all,
        cd_pred=cd_pred_all,
        save_path=os.path.join(PLOT_PATH, f"cdmin_aoa_kde_test.png"),
        xlim=(-8., 6.),
        levels=15
    )
    
    plot_mpnn_test_diagnostics(
        model,
        test_loader,
        node_features=node_features,
        node_targets=node_targets,
        global_features=global_features,
        global_targets=global_targets,
        node_feature_scaler=node_feature_scaler,
        node_target_scaler=node_target_scaler,
        global_feature_scaler=global_feature_scaler,
        output_dir=PLOT_PATH / "test_diagnostics",
        wing_cases=None
    )