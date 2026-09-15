import sys
import torch
import numpy as np
from collections import defaultdict

from inr.inr_model import WingINR

from pathlib import Path

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from common_utils import encode_aoa_scaled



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
                    node_feature_scaler, node_target_scaler,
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