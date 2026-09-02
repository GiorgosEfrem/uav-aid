import torch
import numpy as np
import random
from torch_scatter import scatter_add




def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)




def to_float(x):
    return float(x.detach().cpu().item() if torch.is_tensor(x) else x)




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