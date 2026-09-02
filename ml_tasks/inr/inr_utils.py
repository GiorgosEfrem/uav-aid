import torch
import numpy as np
import pickle as pkl
from collections import defaultdict

from inr.inr_model import WingINR





####################################################################
# - ENCODE AoA FEATURES IN BOTH NODAL AND GLOBAL FEATURE VECTORS - #
####################################################################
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



####################################################################
# ----------------- LOAD FEATURE AND TARGET LISTS ---------------- #
####################################################################
def load_inr_feature_target_lists(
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



####################################################################
# -------------------------- LOAD SCALERS ------------------------ #
####################################################################
def load_inr_scalers(node_feature_scaler_path,
                     global_feature_scaler_path, 
                     node_target_scaler_path):
    node_feature_scaler = torch.load(node_feature_scaler_path)
    node_target_scaler = torch.load(node_target_scaler_path)
    global_feature_scaler = torch.load(global_feature_scaler_path)
    return node_feature_scaler, node_target_scaler, global_feature_scaler


####################################################################
# --------------------------- LOAD MODEL ------------------------- #
####################################################################
def load_inr_model(
    device: torch.device,
    model_pth_path: str, 
    node_features: list,
    global_features: list,
    inr_hidden_dims: list, 
    inr_dropout: float,
    use_fourier: bool,
    num_fourier_features: int,
    sigmas: list,
    hype_hidden_dims: list
):
    
    model = WingINR(
        node_feature_dim=len(node_features),
        inr_hidden_dims=inr_hidden_dims,
        inr_dropout=inr_dropout,
        use_fourier=use_fourier,
        num_fourier_features=num_fourier_features,
        sigmas=sigmas,
        hype_feature_dim=len(global_features),
        hype_hidden_dims=hype_hidden_dims
    ).to(device)
    
    state = torch.load(model_pth_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    
    return model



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
    



def infer_inr_model(model, x_nodal, x_global, batch_idx, 
                    node_feature_scaler,
                    node_target_scaler,
                    global_feature_scaler):
    
    x_node_mean = torch.tensor(node_feature_scaler.mean_, dtype=torch.float32, device=x_nodal.device)
    x_node_std  = torch.tensor(node_feature_scaler.scale_, dtype=torch.float32, device=x_nodal.device)
    y_node_mean = torch.tensor(node_target_scaler.mean_, dtype=torch.float32, device=x_nodal.device)
    y_node_std  = torch.tensor(node_target_scaler.scale_, dtype=torch.float32, device=x_nodal.device)
    x_global_mean = torch.tensor(global_feature_scaler.mean_, dtype=torch.float32, device=x_nodal.device)
    x_global_std  = torch.tensor(global_feature_scaler.scale_, dtype=torch.float32, device=x_nodal.device)
    
    with torch.no_grad():
        node_pred = model(x_nodal, x_global, batch_idx)
        
        global_pred_unsc = integrate_fields(x_nodal, x_node_mean, x_node_std,
                                            node_pred, y_node_mean, y_node_std,
                                            x_global, x_global_mean, x_global_std,
                                            batch_idx)
        
        node_pred_unsc = node_target_scaler.inverse_transform(node_pred.detach().cpu().numpy())
        global_pred_unsc = global_pred_unsc.detach().cpu().numpy()
    
    return node_pred_unsc, global_pred_unsc





def get_CLmax_inr(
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
        
    for _, clouds_per_wid in grouped.items():
        # ---------- TRUE from real AoAs ----------
        aoas_true, cl_true_vals = [], []
        for cloud in clouds_per_wid:
            aoas_true.append(float(cloud.aoa.item()))
            cl_true_vals.append(float(cloud.y_global.to(device)[0, 0].item()))
            
        aoas_true = np.asarray(aoas_true)
        cl_true_vals = np.asarray(cl_true_vals)
        
        idx_cl_max_true = int(np.argmax(cl_true_vals))
        aoa_true_all.append(aoas_true[idx_cl_max_true])
        cl_true_all.append(cl_true_vals[idx_cl_max_true])
        
        # ---------- PRED over extended AoA grid ----------
        # take one representative graph of this wing (same geometry/features except AoA terms)
        cloud0 = clouds_per_wid[0]
        xn_base = cloud0.x.to(device)
        batch_idx = torch.zeros(xn_base.size(0), 
                                dtype=torch.long, 
                                device=device)
        
        xg_base = cloud0.u.to(device)  # scaled features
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
            
            _, global_pred = infer_inr_model(
                model,
                x_nodal=xn_mod, x_global=xg_mod, batch_idx=batch_idx,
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