import torch
import numpy as np
import json
import random
import pickle as pkl
from torch_scatter import scatter_add



def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)



def to_float(x):
    return float(x.detach().cpu().item() if torch.is_tensor(x) else x)



def load_hyperparameters(hp_file_path):
    with open(hp_file_path) as f:
        best_hp = json.load(f)
    return best_hp



####################################################################
# --------------------------- COMPUTE R2 ------------------------- #
####################################################################
def init_r2_acc(device, n_global=3, n_nodal=4):
    if n_global == 0:
        acc = {
        "node_micro": {
            "n": torch.zeros(n_nodal, device=device),
            "sum_y": torch.zeros(n_nodal, device=device),
            "sum_y2": torch.zeros(n_nodal, device=device),
            "sum_yhat2": torch.zeros(n_nodal, device=device),
            "sum_y_yhat": torch.zeros(n_nodal, device=device),
            },
        "node_macro": {
            "sum_r2": torch.zeros(n_nodal, device=device),
            "count": torch.zeros(1, device=device),
            } 
        }
        
    else:
        acc = {
            "global": {
                "n": torch.zeros(1, device=device),
                "sum_y": torch.zeros(n_global, device=device),
                "sum_y2": torch.zeros(n_global, device=device),
                "sum_yhat2": torch.zeros(n_global, device=device),
                "sum_y_yhat": torch.zeros(n_global, device=device),
                },
            "node_micro": {
                "n": torch.zeros(n_nodal, device=device),
                "sum_y": torch.zeros(n_nodal, device=device),
                "sum_y2": torch.zeros(n_nodal, device=device),
                "sum_yhat2": torch.zeros(n_nodal, device=device),
                "sum_y_yhat": torch.zeros(n_nodal, device=device),
                },
            "node_macro": {
                "sum_r2": torch.zeros(n_nodal, device=device),
                "count": torch.zeros(1, device=device),
                } 
            }
    return acc


@torch.no_grad()
def update_r2_acc(acc, 
                  y_global_pred, y_global_true, 
                  y_nodal_pred, y_nodal_true,
                  batch_index):
    
    if (acc.get("global") is not None) and (y_global_true is not None) and (y_global_pred is not None):    
        # Global micro
        acc["global"]["n"] += y_global_true.size(0)
        acc["global"]["sum_y"] += y_global_true.sum(dim=0)
        acc["global"]["sum_y2"] += (y_global_true**2).sum(dim=0)
        acc["global"]["sum_yhat2"] += (y_global_pred**2).sum(dim=0)
        acc["global"]["sum_y_yhat"] += (y_global_true * y_global_pred).sum(dim=0)
        
    # Node micro
    for j in (0, 1, 2, 3):
        y = y_nodal_true[:, j]
        yhat = y_nodal_pred[:, j]
        
        acc["node_micro"]["n"][j] += y.numel()
        acc["node_micro"]["sum_y"][j] += y.sum()
        acc["node_micro"]["sum_y2"][j] += (y * y).sum()
        acc["node_micro"]["sum_yhat2"][j] += (yhat * yhat).sum()
        acc["node_micro"]["sum_y_yhat"][j] += (y * yhat).sum()
    
    # Node macro
    G = int(batch_index.max().item()) + 1
    ones = torch.ones_like(batch_index, dtype=torch.float32)
    
    per_head_r2_list = []
    for j in (0, 1, 2, 3):
        y = y_nodal_true[:, j]
        yhat = y_nodal_pred[:, j]
        
        sum_y = scatter_add(y, batch_index, dim=0, dim_size=G)
        sum_y2 = scatter_add(y * y, batch_index, dim=0, dim_size=G)
        sum_yhat2 = scatter_add(yhat * yhat, batch_index, dim=0, dim_size=G)
        sum_y_yhat = scatter_add(y * yhat, batch_index, dim=0, dim_size=G)
        n_g = scatter_add(ones, batch_index, dim=0, dim_size=G)
        
        mean_y = sum_y / torch.clamp(n_g, 1.0)
        sst_g = sum_y2 - n_g * mean_y**2
        sse_g = sum_y2 + sum_yhat2 - 2.0 * sum_y_yhat
        
        valid = sst_g > 0
        r2_g = torch.zeros_like(sst_g)
        r2_g[valid] = 1.0 - (sse_g[valid] / sst_g[valid])
        
        per_head_r2_list.append(r2_g.mean())
    
    acc["node_macro"]["sum_r2"] += torch.stack(per_head_r2_list)
    acc["node_macro"]["count"] += 1.0
    


@torch.no_grad()
def finalize_r2(acc):
    
    if acc.get("global") is not None:
        # Global
        n = torch.clamp_min(acc["global"]["n"], 1.0)
        sum_y = acc["global"]["sum_y"]
        sst = acc["global"]["sum_y2"] - n * (sum_y / n)**2
        sse = acc["global"]["sum_y2"] + acc["global"]["sum_yhat2"] - 2.0 * acc["global"]["sum_y_yhat"]
        r2_global = torch.where(sst > 0, 1.0 - (sse / sst), torch.zeros_like(sst))
        r2_cl, r2_cd, r2_cm = [x.item() for x in r2_global]
    
    # Node micro
    n_n = torch.clamp_min(acc["node_micro"]["n"], 1.0)       # [2]
    sum_y_n = acc["node_micro"]["sum_y"]
    sst_n = acc["node_micro"]["sum_y2"] - n_n * (sum_y_n / n_n)**2
    sse_n = acc["node_micro"]["sum_y2"] + acc["node_micro"]["sum_yhat2"] - 2.0 * acc["node_micro"]["sum_y_yhat"]
    r2_node_micro = torch.where(sst_n > 0, 1.0 - (sse_n / sst_n), torch.zeros_like(sst_n))
    r2_p_micro, r2_cfx_micro, r2_cfy_micro, r2_cfz_micro = [x.item() for x in r2_node_micro]
    
    # Node macro
    c = torch.clamp_min(acc["node_macro"]["count"], 1.0)
    r2_node_macro = acc["node_macro"]["sum_r2"] / c  # [2]
    r2_p_macro, r2_cfx_macro, r2_cfy_macro, r2_cfz_macro = [x.item() for x in r2_node_macro]
    
    
    return {
        "global": {"CL":r2_cl, "CD": r2_cd, "CM": r2_cm} if acc.get("global") is not None else None,
        "node_micro": {"cp": r2_p_micro, "cf_x": r2_cfx_micro, "cf_y": r2_cfy_micro, "cf_z": r2_cfz_micro},
        "node_macro": {"cp": r2_p_macro, "cf_x": r2_cfx_macro, "cf_y": r2_cfy_macro, "cf_z": r2_cfz_macro},
        }




####################################################################
# ------------------- GEOMETRIC LEARNING UTILS ------------------- #
####################################################################

# ENCODE AoA FEATURES IN BOTH NODAL AND GLOBAL FEATURE VECTORS
def encode_aoa_scaled(
    aoa_deg: torch.Tensor,
    aoa_global_feature_indices: dict,
    xg_base_scaled: torch.Tensor,
    g_mean: torch.Tensor, g_std: torch.Tensor,
    aoa_nodal_feature_indices: dict,
    xn_base_scaled: torch.Tensor,
    n_mean: torch.Tensor, n_std: torch.Tensor,
    batch_index: torch.Tensor = None):
    
    """
    Update AoA-related *global* encodings and AoA-dependent *nodal* features (Un, alpha_eff)
    in the *scaled* feature spaces.

    Parameters
    ----------
    aoa_deg          : [B] tensor of AoA in degrees, one per graph in batch.
    xg_base_scaled   : [B, Fg] global features (already scaled).
    idx_*            : integer indices of AoA-related global features and nodal Un/alpha_eff.
    g_mean, g_std    : [Fg] tensors with global feature scaling statistics.
    xn_base_scaled   : [N, Fn] nodal features (already scaled) for concatenated graphs.
    n_mean, n_std    : [Fn] tensors with nodal feature scaling statistics.
    batch_index      : [N] tensor with graph index per node; if None, assumes a single
                       graph and broadcasts a single AoA to all nodes.

    Returns
    -------
    xg : [B, Fg] updated global features (scaled).
    xn : [N, Fn] updated nodal features (scaled).
    """
    
    idx_AoA     = aoa_global_feature_indices["AoA"]
    idx_AoA2    = aoa_global_feature_indices["AoA_squared"]
    idx_sinAoA  = aoa_global_feature_indices["sin_AoA"]
    idx_cosAoA  = aoa_global_feature_indices["cos_AoA"]
    idx_sinAoA2 = aoa_global_feature_indices["sin_AoA_squared"]
    idx_cosAoA2 = aoa_global_feature_indices["cos_AoA_squared"]
    
    # --------- Global features (per-graph AoA) ---------
    # Ensure 1D vector [B]
    aoa_deg = aoa_deg.view(-1)
    aoa_rad = torch.deg2rad(aoa_deg).to(xg_base_scaled.device)

    xg = xg_base_scaled.clone()
    
    # unscaled encodings (per graph)
    AoA_u     = aoa_deg
    AoA2_u    = aoa_deg ** 2
    sinAoA_u  = torch.sin(aoa_rad)
    cosAoA_u  = torch.cos(aoa_rad)
    sinAoA2_u = sinAoA_u ** 2
    cosAoA2_u = cosAoA_u ** 2

    # write back in scaled space
    xg[:, idx_AoA]        = (AoA_u     - g_mean[idx_AoA])        / g_std[idx_AoA]
    xg[:, idx_AoA2]       = (AoA2_u    - g_mean[idx_AoA2])       / g_std[idx_AoA2]
    xg[:, idx_sinAoA]     = (sinAoA_u  - g_mean[idx_sinAoA])     / g_std[idx_sinAoA]
    xg[:, idx_cosAoA]     = (cosAoA_u  - g_mean[idx_cosAoA])     / g_std[idx_cosAoA]
    xg[:, idx_sinAoA2]    = (sinAoA2_u - g_mean[idx_sinAoA2])    / g_std[idx_sinAoA2]
    xg[:, idx_cosAoA2]    = (cosAoA2_u - g_mean[idx_cosAoA2])    / g_std[idx_cosAoA2]
    
    # --------- Nodal features (Un, alpha_eff) ----------
    idx_alpha_eff = aoa_nodal_feature_indices["alpha_eff"]
    idx_Un        = aoa_nodal_feature_indices["Un"]
    
    xn = xn_base_scaled.clone()
    if xn.size(dim=1) == 9:
        # unscale nx, ny, nz from node features
        idx_nx, idx_ny, idx_nz = 3, 4, 5  # consistent with your node_features order
        nx = (xn_base_scaled[:, idx_nx] * n_std[idx_nx]) + n_mean[idx_nx]  # [N]
        ny = (xn_base_scaled[:, idx_ny] * n_std[idx_ny]) + n_mean[idx_ny]  # [N]
        nz = (xn_base_scaled[:, idx_nz] * n_std[idx_nz]) + n_mean[idx_nz]  # [N]
        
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
        Un_u = nx * Ux + ny * Uy + nz * Uz              # [N]
        
        # clamp for numerical safety before acos
        Un_clamped = torch.clamp(Un_u, -1.0 + 1e-7, 1.0 - 1e-7)
        alpha_eff_u = torch.rad2deg(torch.acos(Un_clamped))  # [N], degrees
        
        # write back in scaled space
        xn[:, idx_Un]        = (Un_u        - n_mean[idx_Un])        / n_std[idx_Un]
        xn[:, idx_alpha_eff] = (alpha_eff_u - n_mean[idx_alpha_eff]) / n_std[idx_alpha_eff]
            
    return xn, xg



# LOAD FEATURE AND TARGET LISTS
def load_geom_feature_target_lists(
    node_features_file_path,
    global_features_file_path,
    node_targets_file_path,
    global_targets_file_path
):
    with open(node_features_file_path, "rb") as f:
        node_features = pkl.load(f)
    with open(global_features_file_path, "rb") as f:
        global_features = pkl.load(f)
    with open(node_targets_file_path, "rb") as f:
        node_targets = pkl.load(f)
    with open(global_targets_file_path, "rb") as f:
        global_targets = pkl.load(f)  
    return node_features, node_targets, global_features, global_targets



# LOAD SCALERS
def load_geom_scalers(node_feature_scaler_path,
                      global_feature_scaler_path, 
                      node_target_scaler_path):
    node_feature_scaler = torch.load(node_feature_scaler_path)
    node_target_scaler = torch.load(node_target_scaler_path)
    global_feature_scaler = torch.load(global_feature_scaler_path)
    return node_feature_scaler, node_target_scaler, global_feature_scaler



# INTEGRATE PRESSURE AND SHEAR STRESS INTO LIFT, DRAG AND PITCHING MOMENT
def integrate_fields(x_nodal, x_node_mean, x_node_std,
                     y_nodal, y_node_mean, y_node_std,
                     x_global, x_global_mean, x_global_std,
                     batch_index):
    
    x_nodal_unsc = (x_nodal * x_node_std) + x_node_mean
    y_nodal_unsc = (y_nodal * y_node_std) + y_node_mean
    x_global_unsc = (x_global * x_global_std) + x_global_mean
    
    
    coords_hat = x_nodal_unsc[:, 0:3]
    normals = x_nodal_unsc[:, 3:6]
    local_area_hat = x_nodal_unsc[:, 6:7]
    
    # check if indices are valid
    max_idx = batch_index.max().item()
    num_graphs = x_global.shape[0]
    if max_idx >= num_graphs:
        raise IndexError(f"batch_index max index ({max_idx}) exceeds x_global size ({num_graphs})")
    
    c_ref_graph = x_global_unsc[:, 11:12]
    s_ref_graph = x_global_unsc[:, 13:14]
    aoa_deg_graph = x_global_unsc[:, 14:15]
    
    c_ref_node = c_ref_graph[batch_index]
    s_ref_node = s_ref_graph[batch_index]
    
    
    local_area = local_area_hat * c_ref_node**2
    
    cp  = y_nodal_unsc[:, 0:1]     # [N, 1]
    cf_vec = y_nodal_unsc[:, 1:4]  # [N, 3] (cfx, cfy, cfz)
    
    # 3. Compute Body Frame Force Coefficients (dCF = Force / (q * Sref))
    # Pressure acts against the normal
    dCF_body = (-cp * normals + cf_vec) * (local_area / s_ref_node)
    
    # Sum forces per graph
    num_graphs = x_global_unsc.shape[0]
    CF_total = torch.zeros(num_graphs, 3, device=x_nodal.device, dtype=x_nodal.dtype)
    CF_total.index_add_(0, batch_index, dCF_body)
    
    # Differential moment coefficient contribution
    dcm = torch.cross(coords_hat, dCF_body, dim=1)  # [N, 3]
    
    CMy = torch.zeros(num_graphs, device=x_nodal.device, dtype=x_nodal.dtype)
    CMy.index_add_(0, batch_index, dcm[:, 1])
    
    # AoA per graph for body->wind transformation
    alpha = torch.deg2rad(aoa_deg_graph.squeeze(1))   # [B]
    cos_a = torch.cos(alpha)
    sin_a = torch.sin(alpha)
    
    CD = CF_total[:, 0] * cos_a + CF_total[:, 2] * sin_a
    CL = -CF_total[:, 0] * sin_a + CF_total[:, 2] * cos_a
    
    return torch.cat([CL.unsqueeze(1), 
                      CD.unsqueeze(1),
                      CMy.unsqueeze(1)], dim=1)
