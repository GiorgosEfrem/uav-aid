import sys
import torch
import numpy as np
from collections import defaultdict

from gcn.gcn_model import Wing_GCN_FiLM

from pathlib import Path

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from ml_tasks.common_utils import encode_aoa_scaled, integrate_fields


####################################################################
# --------------------------- LOAD MODEL ------------------------- #
####################################################################
def load_gcn_model(
    device: torch.device,
    model_pth_path: str, 
    node_features: list,
    node_targets: list,
    node_encoder_dims: list,
    
    gnn_depth: int,
    dropout_rate: float,
    
    node_decoder_dims: list,
    
    global_features: list,
    hype_hidden_dims: list
):
    
    model = Wing_GCN_FiLM(
        node_feature_dim=len(node_features),
        node_target_dim=len(node_targets),
        node_encoder_dims=node_encoder_dims,
        
        gnn_depth=gnn_depth,
        dropout_rate=dropout_rate,
        
        node_decoder_dims=node_decoder_dims,
        
        hype_feature_dim=len(global_features),
        hype_hidden_dims=hype_hidden_dims
    ).to(device)
    
    state = torch.load(model_pth_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    
    return model



####################################################################
# --------------------------- INFER MODEL ------------------------ #
####################################################################
def infer_gcn_model(model, x_node, x_global, edge_index, batch_idx, 
                    node_feature_scaler,
                    node_target_scaler,
                    global_feature_scaler):
    
    x_node_mean = torch.tensor(node_feature_scaler.mean_, dtype=torch.float32, device=x_node.device)
    x_node_std  = torch.tensor(node_feature_scaler.scale_, dtype=torch.float32, device=x_node.device)
    
    y_node_mean = torch.tensor(node_target_scaler.mean_, dtype=torch.float32, device=x_node.device)
    y_node_std  = torch.tensor(node_target_scaler.scale_, dtype=torch.float32, device=x_node.device)
    
    x_global_mean = torch.tensor(global_feature_scaler.mean_, dtype=torch.float32, device=x_node.device)
    x_global_std  = torch.tensor(global_feature_scaler.scale_, dtype=torch.float32, device=x_node.device)
    
    with torch.no_grad():
        node_pred = model(x_node, x_global, edge_index, batch_idx)
        
        global_pred_unsc = integrate_fields(
            x_node, x_node_mean, x_node_std,
            node_pred, y_node_mean, y_node_std,
            x_global, x_global_mean, x_global_std,
            batch_idx)
        
        node_pred_unsc = node_target_scaler.inverse_transform(node_pred.detach().numpy())
        global_pred_unsc = global_pred_unsc.detach().numpy()
    
    return node_pred_unsc, global_pred_unsc




####################################################################
# --------------------------- GET CL_max ------------------------- #
####################################################################
def get_CLmax_gcn(
    model,
    dataset,
    node_feature_scaler,
    node_target_scaler,
    global_feature_scaler,        # your x_global scaler
    device,
    aoa_node_feature_indices,     # same dict you use in training
    aoa_glob_feature_indices,     # same dict you use in training

    aoa_grid_deg=None,            # extended AoA grid for prediction
):
    
    """
    True   : taken from actual dataset AoAs per wing (same as before).
    Pred   : inferred over aoa_grid_deg by swapping AoA features in x_global,
             then taking the max CL across that grid (up to 30 deg).
    """
    
    if aoa_grid_deg is None:
        # dense grid that reaches 30 deg (tweak to taste)
        aoa_grid_deg = np.arange(0.0, 31.0, 1.0)

    model.eval()
    
    # scaler stats as tensors (match your training code)
    x_node_mean = torch.as_tensor(node_feature_scaler.mean_,  device=device, dtype=torch.float32)
    x_node_std  = torch.as_tensor(node_feature_scaler.scale_, device=device, dtype=torch.float32)
    x_global_mean = torch.as_tensor(global_feature_scaler.mean_,  device=device, dtype=torch.float32)
    x_global_std  = torch.as_tensor(global_feature_scaler.scale_, device=device, dtype=torch.float32)
    
    aoa_true_all, cl_true_all = [], []
    aoa_pred_all, cl_pred_all = [], []

    # group per wing
    grouped = defaultdict(list)  # this is just a fancy version of a dictionary placeholder
    for sample in dataset:
        grouped[int(sample.wing_id.item())].append(sample)
        
    for _, graphs_per_wid in grouped.items():
        # ---------- TRUE from real AoAs ----------
        aoas_true, cl_true_vals = [], []
        for graph in graphs_per_wid:
            aoas_true.append(float(graph.aoa.item()))
            cl_true_vals.append(float(graph.y_global.to(device)[0, 0].item()))
            
        aoas_true = np.asarray(aoas_true)
        cl_true_vals = np.asarray(cl_true_vals)
        
        idx_cl_max_true = int(np.argmax(cl_true_vals))
        aoa_true_all.append(aoas_true[idx_cl_max_true])
        cl_true_all.append(cl_true_vals[idx_cl_max_true])
        
        # ---------- PRED over extended AoA grid ----------
        # take one representative graph of this wing (same geometry/features except AoA terms)
        graph0 = graphs_per_wid[0]
        xn_base = graph0.x.to(device)
        edge_index = graph0.edge_index.to(device)
        batch_idx = torch.zeros(xn_base.size(0), 
                                dtype=torch.long, 
                                device=device)
        
        xg_base = graph0.u.to(device)  # scaled features
        cl_preds = []
        
        for aoa_deg in aoa_grid_deg:
            aoa_vec = torch.full((1,), float(aoa_deg), device=device, dtype=xg_base.dtype)
            
            # reuse your encoder (identical to training)
            xn_mod, xg_mod = encode_aoa_scaled(
                aoa_deg=aoa_vec,
                aoa_global_feature_indices=aoa_glob_feature_indices,
                xg_base_scaled=xg_base.clone(),
                g_mean=x_global_mean, g_std=x_global_std,
                aoa_nodal_feature_indices=aoa_node_feature_indices,
                xn_base_scaled=xn_base.clone(),
                n_mean=x_node_mean, n_std=x_node_std,
                batch_index=None
            )
            
            _, global_pred = infer_gcn_model(
                model,
                x_node=xn_mod, x_global=xg_mod, 
                edge_index=edge_index, batch_idx=batch_idx,
                node_feature_scaler=node_feature_scaler,
                node_target_scaler=node_target_scaler,
                global_feature_scaler=global_feature_scaler
            )
            
            cl_preds.append(float(global_pred[0, 0].item()))
        
        cl_preds = np.asarray(cl_preds)
        idx_cl_max_pred = int(np.argmax(cl_preds))
        aoa_pred_all.append(float(aoa_grid_deg[idx_cl_max_pred]))
        cl_pred_all.append(float(cl_preds[idx_cl_max_pred]))
        
    return (
        np.asarray(aoa_true_all),
        np.asarray(cl_true_all),
        np.asarray(aoa_pred_all),
        np.asarray(cl_pred_all),
    )