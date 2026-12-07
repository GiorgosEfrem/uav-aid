import sys
import torch
import numpy as np
# import pickle as pkl
from collections import defaultdict
from pathlib import Path

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from ml_tasks.common_utils import integrate_fields


# ENCODE AoA FEATURES IN BOTH node AND GLOBAL FEATURE VECTORS
def encode_aoa_scaled_mpnn(
    aoa_deg: torch.Tensor,
    global_features: dict,
    xg_base_scaled: torch.Tensor,
    g_mean: torch.Tensor, g_std: torch.Tensor,
    node_features: dict,
    xn_base_scaled: torch.Tensor,
    n_mean: torch.Tensor, n_std: torch.Tensor,
    batch_index: torch.Tensor = None):
    
    """
    Update AoA-related *global* encodings and AoA-dependent *node* features (Un, alpha_eff)
    in the *scaled* feature spaces.

    Parameters
    ----------
    aoa_deg          : [B] tensor of AoA in degrees, one per graph in batch.
    xg_base_scaled   : [B, Fg] global features (already scaled).
    idx_*            : integer indices of AoA-related global features and node Un/alpha_eff.
    g_mean, g_std    : [Fg] tensors with global feature scaling statistics.
    xn_base_scaled   : [N, Fn] node features (already scaled) for concatenated graphs.
    n_mean, n_std    : [Fn] tensors with node feature scaling statistics.
    batch_index      : [N] tensor with graph index per node; if None, assumes a single
                       graph and broadcasts a single AoA to all nodes.

    Returns
    -------
    xg : [B, Fg] updated global features (scaled).
    xn : [N, Fn] updated node features (scaled).
    """
    
    g_idx_AoA = global_features.index("AoA")
    g_idx_cosAoA = global_features.index("cos_AoA")
    g_idx_sin2AoA = global_features.index("sin_2AoA")
    g_idx_sinAoA_squared = global_features.index("sin_AoA_squared") 
    
    # --------- Global features (per-graph AoA) ---------
    # Ensure 1D vector [B]
    aoa_deg = aoa_deg.view(-1)
    aoa_rad = torch.deg2rad(aoa_deg).to(xg_base_scaled.device)
    
    xg = xg_base_scaled.clone()
    
    # unscaled encodings (per graph)
    g_AoA_u = aoa_deg
    g_cosAoA_u = torch.cos(aoa_rad)
    g_sin2AoA_u = torch.sin(2 * aoa_rad)
    g_sin_AoA_squared_u = torch.sin(aoa_rad) ** 2
    
    # write back in scaled space
    xg[:, g_idx_AoA] = (g_AoA_u - g_mean[g_idx_AoA]) / g_std[g_idx_AoA]
    xg[:, g_idx_cosAoA] = (g_cosAoA_u - g_mean[g_idx_cosAoA]) / g_std[g_idx_cosAoA]
    xg[:, g_idx_sin2AoA] = (g_sin2AoA_u - g_mean[g_idx_sin2AoA]) / g_std[g_idx_sin2AoA]
    xg[:, g_idx_sinAoA_squared] = (g_sin_AoA_squared_u - g_mean[g_idx_sinAoA_squared]) / g_std[g_idx_sinAoA_squared]
    
    
    # --------- node features (Un, alpha_eff) ----------
    n_idx_Un = node_features.index("Un")
    n_idx_alpha_eff = node_features.index("alpha_eff")
    n_idx_Utx = node_features.index("Ut_x")
    n_idx_Uty = node_features.index("Ut_y")
    n_idx_Utz = node_features.index("Ut_z")
    n_idx_sinAoA = node_features.index("sin_AoA")
    n_idx_cosAoA = node_features.index("cos_AoA")
    
    xn = xn_base_scaled.clone()
    
    # unscale nx, ny, nz from node features
    n_idx_nx, n_idx_ny, n_idx_nz = node_features.index("nx"), node_features.index("ny"), node_features.index("nz")
    nx = (xn_base_scaled[:, n_idx_nx] * n_std[n_idx_nx]) + n_mean[n_idx_nx]  # [N]
    ny = (xn_base_scaled[:, n_idx_ny] * n_std[n_idx_ny]) + n_mean[n_idx_ny]  # [N]
    nz = (xn_base_scaled[:, n_idx_nz] * n_std[n_idx_nz]) + n_mean[n_idx_nz]  # [N]
    
    # AoA per node:
    if batch_index is None:
        # single graph case (e.g. plotting / AoA sweep per wing)
        # use the single AoA for all nodes
        assert aoa_rad.numel() == 1, "batch_index=None assumes a single AoA value."
        aoa_node_rad = aoa_rad[0].expand(xn.size(0))  # [N]
    else:
        # batched case: map per-graph AoA to each node via batch_index
        # aoa_rad: [B], batch_index: [N] with values in [0, B-1]
        aoa_node_rad = aoa_rad[batch_index]          # [N]
    
    # Freestream direction for each node
    Ux = torch.cos(aoa_node_rad)                    # [N]
    Uy = torch.zeros_like(aoa_node_rad)             # [N] (assuming no sideslip)
    Uz = torch.sin(aoa_node_rad)                    # [N]
    
    # normal velocity component
    Un = nx * Ux + ny * Uy + nz * Uz              # [N]
    Un = torch.clamp(Un, -1.0, 1.0)  # Ensure values are within [-1, 1] to avoid NaNs in arccos
    
    alpha_eff = torch.rad2deg(torch.acos(Un))  # [N], degrees
    
    Utx = Ux - Un * nx                                # [N]
    Uty = Uy - Un * ny                                # [N]
    Utz = Uz - Un * nz                                # [N]
    
    n_sin_AoA = Uz
    n_cos_AoA = Ux
    
    # write back in scaled space
    xn[:, n_idx_Un] = (Un - n_mean[n_idx_Un]) / n_std[n_idx_Un]
    xn[:, n_idx_alpha_eff] = (alpha_eff - n_mean[n_idx_alpha_eff]) / n_std[n_idx_alpha_eff]
    xn[:, n_idx_Utx] = (Utx - n_mean[n_idx_Utx]) / n_std[n_idx_Utx]
    xn[:, n_idx_Uty] = (Uty - n_mean[n_idx_Uty]) / n_std[n_idx_Uty]
    xn[:, n_idx_Utz] = (Utz - n_mean[n_idx_Utz]) / n_std[n_idx_Utz]
    xn[:, n_idx_sinAoA] = (n_sin_AoA - n_mean[n_idx_sinAoA]) / n_std[n_idx_sinAoA]
    xn[:, n_idx_cosAoA] = (n_cos_AoA - n_mean[n_idx_cosAoA]) / n_std[n_idx_cosAoA]
    
    return xn, xg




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
def get_CLmax_CDmin_mpnn(
    model,
    dataset,
    node_feature_scaler,
    node_target_scaler,
    global_feature_scaler,
    device,
    node_features, 
    global_features,  
    aoa_grid_deg=None,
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
    
    aoa_true_clmax_all, aoa_true_cdmin_all, cl_true_all, cd_true_all = [], [], [], []
    aoa_pred_clmax_all, aoa_pred_cdmin_all, cl_pred_all, cd_pred_all = [], [], [], []
    
    # group per wing
    grouped = defaultdict(list)  # this is just a fancy version of a dictionary placeholder
    for sample in dataset:
        grouped[int(sample.wing_id.item())].append(sample)
        
    for _, graphs_per_wid in grouped.items():
        # ---------- TRUE from real AoAs ----------
        aoas_true, cl_true_vals, cd_true_vals = [], [], []
        for graph in graphs_per_wid:
            aoas_true.append(float(graph.aoa.item()))
            cl_true_vals.append(float(graph.y_global.to(device)[0, 0].item()))
            cd_true_vals.append(float(graph.y_global.to(device)[0, 1].item()))
            
        aoas_true = np.asarray(aoas_true)
        cl_true_vals = np.asarray(cl_true_vals)
        cd_true_vals = np.asarray(cd_true_vals)
        
        idx_cl_max_true = int(np.argmax(cl_true_vals))
        idx_cd_min_true = int(np.argmin(cd_true_vals))
        
        aoa_true_clmax_all.append(aoas_true[idx_cl_max_true])
        aoa_true_cdmin_all.append(aoas_true[idx_cd_min_true])
        cl_true_all.append(cl_true_vals[idx_cl_max_true])
        cd_true_all.append(cd_true_vals[idx_cd_min_true])
        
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
        cd_preds = []
        for aoa_deg in aoa_grid_deg:
            aoa_vec = torch.full((1,), float(aoa_deg), device=device, dtype=xg_base.dtype)
            
            # reuse your encoder (identical to training)
            xn_mod, xg_mod = encode_aoa_scaled_mpnn(
                aoa_deg=aoa_vec,
                global_features=global_features,
                xg_base_scaled=xg_base.clone(),
                g_mean=x_global_mean, g_std=x_global_std,
                node_features=node_features,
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
            cd_preds.append(float(global_pred[0, 1].item()))
        
        cl_preds = np.asarray(cl_preds)
        cd_preds = np.asarray(cd_preds)
        idx_cl_max_pred = int(np.argmax(cl_preds))
        idx_cd_min_pred = int(np.argmin(cd_preds))
        
        aoa_pred_clmax_all.append(float(aoa_grid_deg[idx_cl_max_pred]))
        aoa_pred_cdmin_all.append(float(aoa_grid_deg[idx_cd_min_pred]))
        cl_pred_all.append(float(cl_preds[idx_cl_max_pred]))
        cd_pred_all.append(float(cd_preds[idx_cd_min_pred]))
        
    return (
        np.asarray(aoa_true_clmax_all),
        np.asarray(aoa_true_cdmin_all),
        np.asarray(cl_true_all),
        np.asarray(cd_true_all),
        np.asarray(aoa_pred_clmax_all),
        np.asarray(aoa_pred_cdmin_all),
        np.asarray(cl_pred_all),
        np.asarray(cd_pred_all),
    )

