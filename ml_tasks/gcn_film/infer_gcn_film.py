import os
import sys
import pandas as pd
import pickle as pkl
import json
import torch
from pathlib import Path

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


from gcn_film_model import Wing_GCN_FiLM

from ml_tasks.gcn.gcn_utils import infer_gcn_model
from ml_tasks.gcn.gcn_dataset import WingGCNDataSet

from ml_tasks.common_plots import plot_field_residuals





if __name__ == "__main__":
    
    
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_FOLDER_PATH = Path("/home/e/egiorgosm/uav-aid/ml_tasks/gcn/model_files")
    
    HYPERPARAMETERS_FILE = MODEL_FOLDER_PATH / "gcn_hyperparameters.json"
    MODEL_FILE = MODEL_FOLDER_PATH / "trained_model_state.pth"
    
    DATASET_SPLITS_PATH = Path("/mnt/uavirc_a/groups/uavirc/Efrem/uav_aid_100/data_splits/")
    
    # Read hyperparameters
    with open(HYPERPARAMETERS_FILE) as f:
        hp = json.load(f)
    
    # Read feature and target names
    with open(os.path.join(MODEL_FOLDER_PATH, "node_features.pkl"), "rb") as f:
        node_features = pkl.load(f)
    with open(os.path.join(MODEL_FOLDER_PATH, "node_targets.pkl"), "rb") as f:
        node_targets = pkl.load(f)
    with open(os.path.join(MODEL_FOLDER_PATH, "global_features.pkl"), "rb") as f:
        global_features = pkl.load(f)
    with open(os.path.join(MODEL_FOLDER_PATH, "global_targets.pkl"), "rb") as f:
        global_targets = pkl.load(f)
    
    # Load scalers
    node_feature_scaler = torch.load(os.path.join(MODEL_FOLDER_PATH, "node_feature_scaler.pth"), map_location=DEVICE)
    node_target_scaler = torch.load(os.path.join(MODEL_FOLDER_PATH, "node_target_scaler.pth"), map_location=DEVICE)
    global_feature_scaler = torch.load(os.path.join(MODEL_FOLDER_PATH, "global_feature_scaler.pth"), map_location=DEVICE)
    
    # Load the model
    model = Wing_GCN_FiLM(
        node_feature_dim=len(node_features), node_target_dim=len(node_targets),
        node_encoder_dims=[hp[f"node_encoder_dim_{i}"] for i in range(hp["node_encoder_layers"])],
        gnn_depth=hp["gnn_depth"], dropout_rate=hp["dropout_rate"],
        node_decoder_dims=[hp[f"node_decoder_dim_{i}"] for i in range(hp["node_decoder_layers"])],
        hype_feature_dim=len(global_features),
        hype_hidden_dims=[hp[f"hype_hidden_dim_{i}"] for i in range(hp["hype_hidden_layers"])],
    ).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_FOLDER_PATH / "trained_model_state.pth",
                                     map_location=DEVICE, weights_only=True))
    model.eval()
    
    
    # Load test dataframe
    test_aero_df = pd.read_parquet(os.path.join(DATASET_SPLITS_PATH, "aero_test_data_10.parquet"))
    test_field_df = pd.read_parquet(os.path.join(DATASET_SPLITS_PATH, "graph_fields_test_data_10.parquet"))
    
    # Split into features and targets
    X_test_node, y_test_node = test_field_df[node_features], test_field_df[node_targets]
    X_test_global, y_test_global = test_aero_df[global_features], test_aero_df[global_targets]
    
    # Scale features and targets
    X_test_node_scaled = node_feature_scaler.transform(X_test_node)
    y_test_node_scaled = node_target_scaler.transform(y_test_node)
    X_test_global_scaled = global_feature_scaler.transform(X_test_global)
    
    # Create tensors
    X_test_node_tensor = torch.tensor(X_test_node_scaled, dtype=torch.float32, device=DEVICE)
    y_test_node_tensor = torch.tensor(y_test_node_scaled, dtype=torch.float32, device=DEVICE)
    X_test_global_tensor = torch.tensor(X_test_global_scaled, dtype=torch.float32, device=DEVICE)
    y_test_global_tensor = torch.tensor(y_test_global, dtype=torch.float32, device=DEVICE)
    
    # Create the dataset
    test_dataset = WingGCNDataSet(
        df_fields=test_field_df,
        df_aero=test_aero_df,
        X_node_tensor=X_test_node_tensor,
        y_node_tensor=y_test_node_tensor,
        X_global_tensor=X_test_global_tensor,
        y_global_tensor=y_test_global_tensor,
        node_features=node_features,
        node_targets=node_targets,
        global_features=global_features,
        global_targets=global_targets
    )
    
    
    # aoa_node_feaature_indices = {
    #     "Un" : node_features.index("Un"),
    #     "alpha_eff": node_features.index("alpha_eff"),
    # }
    
    # aoa_global_feature_indices = {
    #     "AoA":             global_features.index("AoA"),
    #     "AoA_squared":     global_features.index("AoA_squared"),
    #     "sin_AoA":         global_features.index("sin_AoA"),
    #     "cos_AoA":         global_features.index("cos_AoA"),
    #     "sin_AoA_squared": global_features.index("sin_AoA_squared"),
    #     "cos_AoA_squared": global_features.index("cos_AoA_squared")
    # }
    
    # aoa_sweep = np.arange(-4., 24., 1.)
    
    # all_existing = []
    # all_sweeps = []
    
    with torch.no_grad():
        
        for i, graph_data in enumerate(test_dataset):
            x = graph_data.x.to(DEVICE)
            u = graph_data.u.to(DEVICE)
            edge_index = graph_data.edge_index.to(DEVICE)
            y_node = graph_data.y.to(DEVICE)
            y_global = graph_data.y_global.to(DEVICE)
            batch_idx = torch.zeros(x.size(0), dtype=torch.long, device=DEVICE)
            
            node_pred_unsc, global_pred_unsc = infer_gcn_model(
                model, x, u, edge_index, batch_idx,
                node_feature_scaler,
                node_target_scaler,
                global_feature_scaler
            )
            
            
            
    
    
    