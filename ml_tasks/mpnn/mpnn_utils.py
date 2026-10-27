import sys
import torch
import numpy as np
# import pickle as pkl
from collections import defaultdict
from pathlib import Path

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from ml_tasks.common_utils import encode_aoa_scaled, integrate_fields





####################################################################
# --------------------------- INFER MODEL ------------------------ #
####################################################################
@torch.inference_mode()
def infer_mpnn_model(model, 
                     x_node, x_global, 
                     edge_idx, edge_attr, 
                     batch_idx, 
                     predict_global_targets: bool=False,
                     node_feature_scaler=None, 
                     node_target_scaler=None,
                     global_feature_scaler=None):
    
    with torch.no_grad():
        model.eval()
        
        node_pred = model(x_node, x_global, edge_idx, edge_attr, batch_idx)
        
        if predict_global_targets:
            x_node_mean = torch.tensor(node_feature_scaler.mean_, dtype=torch.float32, device=x_node.device)
            x_node_std  = torch.tensor(node_feature_scaler.scale_, dtype=torch.float32, device=x_node.device)
            
            y_node_mean = torch.tensor(node_target_scaler.mean_, dtype=torch.float32, device=x_node.device)
            y_node_std  = torch.tensor(node_target_scaler.scale_, dtype=torch.float32, device=x_node.device)
            
            x_global_mean = torch.tensor(global_feature_scaler.mean_, dtype=torch.float32, device=x_node.device)
            x_global_std  = torch.tensor(global_feature_scaler.scale_, dtype=torch.float32, device=x_node.device)
            
            global_pred = integrate_fields(
                x_node, x_node_mean, x_node_std,
                node_pred, y_node_mean, y_node_std,
                x_global, x_global_mean, x_global_std,
                batch_idx
            )
            
            global_pred = global_pred.detach().cpu().numpy()
        
        else:
            global_pred = None
        
    return node_pred, global_pred




####################################################################
# --------------------------- GET CL_max ------------------------- #
####################################################################
def get_CLmax_mpnn(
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
        edge_attr = graph0.edge_attr.to(device)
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
            
            _, global_pred = infer_mpnn_model(
                model,
                x_node=xn_mod, x_global=xg_mod, 
                edge_idx=edge_index, edge_attr=edge_attr, 
                batch_idx=batch_idx,
                predict_global_targets=True,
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