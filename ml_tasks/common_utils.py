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
# ----------------------- CALCULATE LOCAL Re --------------------- #
####################################################################
def calculate_local_Re(node_df,
                       aero_df, 
                       span_is_projected=True,
                       x_le_root=0.0):
    
    aero = aero_df.set_index(['Wing_ID', 'AoA'], verify_integrity=True)
    re_x = np.empty(len(node_df), dtype=np.float32)
    
    for (wing_id, aoa), idx, in node_df.groupby(['Wing_ID', 'AoA'], sort=False).indices.items():
        row = aero.loc[(wing_id, aoa)]
        
        # Actual section lengths: b_2 is the TOTAL semispan.
        spans = np.array(
            [row["b_1"], row["b_2"] - row["b_1"]],
            dtype=float,
        )
        chords = row[["c_1", "c_2", "c_3"]].to_numpy(dtype=float)
        sweep = np.deg2rad(
            row[["sweep_1", "sweep_2"]].to_numpy(dtype=float)
        )
        twist = np.deg2rad(
            [0.0, row["twist_1"], row["twist_2"]]
        )
    
        # Convert section span to its y projection if necessary.
        if span_is_projected:
            dy = spans
        else:
            dihedral = np.deg2rad(
                row[["dihedral_1", "dihedral_2"]].to_numpy(dtype=float)
            )
            dy = spans * np.cos(dihedral)

        y_stations = np.r_[0.0, np.cumsum(dy)]
        
        # Quarter-chord x positions at root, kink, and tip.
        x_c4 = (
            x_le_root
            + 0.25 * chords[0]
            + np.r_[0.0, np.cumsum(spans * np.tan(sweep))]
        )
        
        # Twist about c/4 changes the leading-edge x position.
        chord_x = chords * np.cos(twist)
        x_le_stations = x_c4 - 0.25 * chord_x

        nodes = node_df.iloc[idx]
        x = nodes["x"].to_numpy(dtype=float)
        y = np.abs(nodes["y"].to_numpy(dtype=float))

        # Prevent np.interp from silently accepting out-of-span nodes.
        if y.max() > y_stations[-1] + 1e-5 * y_stations[-1]:
            raise ValueError(
                f"Wing {wing_id}: node y exceeds the reconstructed "
                "semispan. Check span convention and geometry settings."
            )
            
        x_le = np.interp(y, y_stations, x_le_stations)
        local_chord_x = np.interp(y, y_stations, chord_x)
        dx = x - x_le
        # Detect substantial geometry mismatch before clipping.
        if np.any(
            (dx < -0.02 * local_chord_x)
            | (dx > 1.02 * local_chord_x)
        ):
            raise ValueError(
                f"Wing {wing_id}: nodes fall outside the reconstructed "
                "chord. Check origin, twist, and LE/TE blending."
            )

        # Small negative distances may occur around a twisted rounded LE.
        dx = np.maximum(dx, 0.0)

        re_x[idx] = (
            row["Velocity"] * dx / row["KinematicViscosity"]
        ).astype(np.float32)

    return re_x



####################################################################
# --------------------------- COMPUTE R2 ------------------------- #
####################################################################
def init_r2_acc(device, n_node=4, n_global=3):
    
    if isinstance(n_node, int) and n_global is None:
        acc = {
        "node_micro": {
            "n": torch.zeros(n_node, device=device),
            "sum_y": torch.zeros(n_node, device=device),
            "sum_y2": torch.zeros(n_node, device=device),
            "sum_yhat2": torch.zeros(n_node, device=device),
            "sum_y_yhat": torch.zeros(n_node, device=device),
            },
        "node_macro": {
            "sum_r2": torch.zeros(n_node, device=device),
            "count": torch.zeros(n_node, device=device)
            }
        }
        
    elif isinstance(n_global, int) and n_node is None:
        acc = {
        "global": {
            "n": torch.zeros(1, device=device),
            "sum_y": torch.zeros(n_global, device=device),
            "sum_y2": torch.zeros(n_global, device=device),
            "sum_yhat2": torch.zeros(n_global, device=device),
            "sum_y_yhat": torch.zeros(n_global, device=device),
            },
        }
        
    elif isinstance(n_global, int) and isinstance(n_node, int):
        acc = {
            "global": {
                "n": torch.zeros(1, device=device),
                "sum_y": torch.zeros(n_global, device=device),
                "sum_y2": torch.zeros(n_global, device=device),
                "sum_yhat2": torch.zeros(n_global, device=device),
                "sum_y_yhat": torch.zeros(n_global, device=device),
                },
            "node_micro": {
                "n": torch.zeros(n_node, device=device),
                "sum_y": torch.zeros(n_node, device=device),
                "sum_y2": torch.zeros(n_node, device=device),
                "sum_yhat2": torch.zeros(n_node, device=device),
                "sum_y_yhat": torch.zeros(n_node, device=device),
                },
            "node_macro": {
                "sum_r2": torch.zeros(n_node, device=device),
                "count": torch.zeros(n_node, device=device)
                } 
            }
    
    else:
        raise ValueError("n_global and n_node must be integers or None.")
    
    return acc


@torch.no_grad()
def update_r2_acc(acc, 
                  y_node_pred, y_node_true,
                  y_global_pred, y_global_true, 
                  batch_index):
    
    if (acc.get("global") is not None) and (y_global_true is not None) and (y_global_pred is not None):    
        # Global micro
        acc["global"]["n"] += y_global_true.size(0)
        acc["global"]["sum_y"] += y_global_true.sum(dim=0)
        acc["global"]["sum_y2"] += (y_global_true**2).sum(dim=0)
        acc["global"]["sum_yhat2"] += (y_global_pred**2).sum(dim=0)
        acc["global"]["sum_y_yhat"] += (y_global_true * y_global_pred).sum(dim=0)
        
    # Node micro
    if (acc.get("node_micro") is not None) and (y_node_true is not None) and (y_node_pred is not None):
        for j in (0, 1, 2, 3):
            y = y_node_true[:, j]
            yhat = y_node_pred[:, j]
            
            acc["node_micro"]["n"][j] += y.numel()
            acc["node_micro"]["sum_y"][j] += y.sum()
            acc["node_micro"]["sum_y2"][j] += (y * y).sum()
            acc["node_micro"]["sum_yhat2"][j] += (yhat * yhat).sum()
            acc["node_micro"]["sum_y_yhat"][j] += (y * yhat).sum()
        
        # Node macro
        G = int(batch_index.max().item()) + 1
        ones = torch.ones_like(batch_index, dtype=torch.float32)

        for j in range(y_node_true.size(1)):

            y = y_node_true[:, j]
            yhat = y_node_pred[:, j]

            n_g = scatter_add(
                ones,
                batch_index,
                dim=0,
                dim_size=G
            )

            sum_y = scatter_add(
                y,
                batch_index,
                dim=0,
                dim_size=G
            )

            mean_y = sum_y / n_g

            # More numerically stable than:
            # sum(y²) - n * mean²
            sst_g = scatter_add(
                (y - mean_y[batch_index]) ** 2,
                batch_index,
                dim=0,
                dim_size=G
            )

            sse_g = scatter_add(
                (y - yhat) ** 2,
                batch_index,
                dim=0,
                dim_size=G
            )

            valid = sst_g > 0

            r2_g = 1.0 - sse_g[valid] / sst_g[valid]

            acc["node_macro"]["sum_r2"][j] += r2_g.sum()
            acc["node_macro"]["count"][j] += valid.sum()
        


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
    if acc.get("node_micro") is not None:
        n_n = torch.clamp_min(acc["node_micro"]["n"], 1.0)       # [2]
        sum_y_n = acc["node_micro"]["sum_y"]
        sst_n = acc["node_micro"]["sum_y2"] - n_n * (sum_y_n / n_n)**2
        sse_n = acc["node_micro"]["sum_y2"] + acc["node_micro"]["sum_yhat2"] - 2.0 * acc["node_micro"]["sum_y_yhat"]
        r2_node_micro = torch.where(sst_n > 0, 1.0 - (sse_n / sst_n), torch.zeros_like(sst_n))
        r2_p_micro, r2_cfx_micro, r2_cfy_micro, r2_cfz_micro = [x.item() for x in r2_node_micro]
        
        # Node macro
        count = torch.clamp_min(acc["node_macro"]["count"], 1.0)
        r2_node_macro = acc["node_macro"]["sum_r2"] / count  # [2]
        r2_p_macro, r2_cfx_macro, r2_cfy_macro, r2_cfz_macro = [x.item() for x in r2_node_macro]
    
    return {
        "global": {"CL":r2_cl, "CD": r2_cd, "CM": r2_cm} if acc.get("global") is not None else None,
        "node_micro": {"cp": r2_p_micro, "cf_x": r2_cfx_micro, "cf_y": r2_cfy_micro, "cf_z": r2_cfz_micro},
        "node_macro": {"cp": r2_p_macro, "cf_x": r2_cfx_macro, "cf_y": r2_cfy_macro, "cf_z": r2_cfz_macro}
        }




####################################################################
# ------------------- GEOMETRIC LEARNING UTILS ------------------- #
####################################################################

# ENCODE AoA FEATURES IN BOTH node AND GLOBAL FEATURE VECTORS
def encode_aoa_scaled(
    aoa_deg: torch.Tensor,
    aoa_global_feature_indices: dict,
    xg_base_scaled: torch.Tensor,
    g_mean: torch.Tensor, g_std: torch.Tensor,
    aoa_node_feature_indices: dict,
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
    
    # --------- node features (Un, alpha_eff) ----------
    idx_alpha_eff = aoa_node_feature_indices["alpha_eff"]
    idx_Un        = aoa_node_feature_indices["Un"]
    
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



# INTEGRATE PRESSURE AND SHEAR STRESS INTO LIFT, DRAG AND PITCHING MOMENT
def integrate_fields(x_node, x_node_mean, x_node_std,
                     y_node, y_node_mean, y_node_std,
                     x_global, x_global_mean, x_global_std,
                     batch_index):
    
    x_node_unsc = (x_node * x_node_std) + x_node_mean
    y_node_unsc = (y_node * y_node_std) + y_node_mean
    x_global_unsc = (x_global * x_global_std) + x_global_mean
    
    
    coords_hat = x_node_unsc[:, 0:3]
    normals = x_node_unsc[:, 3:6]
    local_area_hat = x_node_unsc[:, 6:7]
    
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
    
    cp  = y_node_unsc[:, 0:1]     # [N, 1]
    cf_vec = y_node_unsc[:, 1:4]  # [N, 3] (cfx, cfy, cfz)
    
    # 3. Compute Body Frame Force Coefficients (dCF = Force / (q * Sref))
    # Pressure acts against the normal
    dCF_body = (-cp * normals + cf_vec) * (local_area / s_ref_node)
    
    # Sum forces per graph
    num_graphs = x_global_unsc.shape[0]
    CF_total = torch.zeros(num_graphs, 3, device=x_node.device, dtype=x_node.dtype)
    CF_total.index_add_(0, batch_index, dCF_body)
    
    # Differential moment coefficient contribution
    dcm = torch.cross(coords_hat, dCF_body, dim=1)  # [N, 3]
    
    CMy = torch.zeros(num_graphs, device=x_node.device, dtype=x_node.dtype)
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
