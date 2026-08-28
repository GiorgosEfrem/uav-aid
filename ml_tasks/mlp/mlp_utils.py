import numpy as np
import torch
import pickle as pkl
import json
import pandas as pd
from mlp_model import WingMLP



def encode_aoa_features(X, aoa_grid_deg, aoa_feature_indices):
    """
    Encode AoA features in the tensor for MLP inference.
    """
    X[:, aoa_feature_indices["AoA"]] = aoa_grid_deg
    X[:, aoa_feature_indices["AoA_squared"]] = aoa_grid_deg**2
    
    aoa_rad = np.radians(aoa_grid_deg)
    X[:, aoa_feature_indices["sin_AoA"]] = np.sin(aoa_rad)
    X[:, aoa_feature_indices["cos_AoA"]] = np.cos(aoa_rad)
    X[:, aoa_feature_indices["sin_AoA_squared"]] = np.sin(aoa_rad)**2
    X[:, aoa_feature_indices["cos_AoA_squared"]] = np.cos(aoa_rad)**2
    
    return X



def load_feature_target_lists(features_file_path,
                              targets_file_path):
    with open(features_file_path, "rb") as f:
        features = pkl.load(f)
    with open(targets_file_path, "rb") as f:
        targets = pkl.load(f)
    return features, targets



def load_hyperparameters(hp_file_path):
    with open(hp_file_path) as f:
        best_hp = json.load(f)
    return best_hp        



def load_scalers(feature_scaler_path, target_scaler_path):
    feature_scaler = torch.load(feature_scaler_path)
    target_scaler = torch.load(target_scaler_path)
    return feature_scaler, target_scaler



def load_model(device: torch.device,
               model_pth_path: str, 
               features: list,
               hidden_dims: list, 
               targets: list, 
               dropout: float,
               layernorm: list):
    
    model = WingMLP(features, 
                    hidden_dims, 
                    targets, 
                    dropout, 
                    layernorm).to(device)
    
    state = torch.load(model_pth_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    
    return model



def infer_model(model, x, target_scaler):
    with torch.no_grad():
        y = model(x)
        y = y.detach().numpy()
        y = pd.DataFrame(y, columns=target_scaler.feature_names_in_)
        y_unsc = target_scaler.inverse_transform(y)
    return y_unsc[:, 0], y_unsc[:, 1], y_unsc[:, 2]




def get_CLmax_mlp(
    model,
    df,
    features,
    aoa_feature_indices,
    feature_scaler,
    target_scaler,
    device,
    aoa_grid_deg=None,
):
    
    """
    True   : taken from actual dataset AoAs per wing (same as before).
    Pred   : inferred over aoa_grid_deg by swapping AoA features in x_global,
             then taking the max CL across that grid (up to 30 deg).
    """
    
  
    model.eval()
    
    aoa_true_all, cl_true_all = [], []
    aoa_pred_all, cl_pred_all = [], []
    
    for wing_id, group in df.groupby("Wing_ID", sort=True):

        group = group.sort_values("AoA").drop_duplicates(subset="AoA", 
                                                         keep="first").copy()

        if len(group) < 2:
            continue

        # =============================================================
        # CHECK WHETHER TRUE CFD POLAR SHOWS STALL
        # =============================================================
        delta_aoa = group["AoA"].diff()
        delta_cl = group["CL"].diff()

        cl_slope = delta_cl / delta_aoa

        stall_mask = (
            (group["AoA"] >= 4.0)
            & (delta_aoa > 0.0)
            & (cl_slope < 0.0)
        )

        # Ignore wings for which stall was not observed
        if not stall_mask.any():
            continue

        # =============================================================
        # TRUE CLmax
        # =============================================================
        idx_max_true = group["CL"].idxmax()

        aoa_true_all.append(float(group.loc[idx_max_true, "AoA"]))
        cl_true_all.append(float(group.loc[idx_max_true, "CL"]))

        # =============================================================
        # PREDICT OVER USER-SPECIFIED AoA RANGE
        # =============================================================
        rep_row_vals = group.iloc[0][features].values.copy()

        X_grid_unsc = np.tile(rep_row_vals, 
                              (len(aoa_grid_deg), 1))
        
        X_grid_unsc = encode_aoa_features(X_grid_unsc, aoa_grid_deg, aoa_feature_indices)
        
        # =============================================================
        # SCALE
        # =============================================================
        X_grid_unsc = pd.DataFrame(X_grid_unsc, columns=features)
        X_grid_scaled = feature_scaler.transform(X_grid_unsc)

        X_tensor = torch.tensor(X_grid_scaled, dtype=torch.float32, device=device)

        # =============================================================
        # INFERENCE
        # =============================================================
        cl_preds, _, _ = infer_model(model, X_tensor, target_scaler)

        i_pred = np.argmax(cl_preds)

        aoa_pred_all.append(float(aoa_grid_deg[i_pred]))
        cl_pred_all.append(float(cl_preds[i_pred]))

    return (
        np.asarray(aoa_true_all),
        np.asarray(cl_true_all),
        np.asarray(aoa_pred_all),
        np.asarray(cl_pred_all)
    )






def get_CDmin_mlp(
    model,
    df,
    features,
    aoa_feature_indices,
    feature_scaler,
    target_scaler,
    device,
    aoa_grid_deg=None,
):   
    
    model.eval()
    
    aoa_true_all, cd_true_all = [], []
    aoa_pred_all, cd_pred_all = [], []
    
    
    for wing_id, group in df.groupby("Wing_ID", sort=True):

        group = group.sort_values("AoA").drop_duplicates(subset="AoA", 
                                                         keep="first").copy()
        
        if len(group) < 2:
            continue
        
        # =============================================================
        # TRUE CDmin
        # =============================================================
        idx_min_true = group["CD"].idxmin()

        aoa_true_all.append(float(group.loc[idx_min_true, "AoA"]))
        cd_true_all.append(float(group.loc[idx_min_true, "CD"]))
        
        # =============================================================
        # PREDICT OVER USER-SPECIFIED AoA RANGE
        # =============================================================
        rep_row_vals = group.iloc[0][features].values.copy()
        
        X_grid_unsc = np.tile(rep_row_vals, 
                              (len(aoa_grid_deg), 1))
        
        X_grid_unsc = encode_aoa_features(X_grid_unsc, aoa_grid_deg, aoa_feature_indices)
        
        # =============================================================
        # SCALE
        # =============================================================
        X_grid_unsc = pd.DataFrame(X_grid_unsc, columns=features)
        X_grid_scaled = feature_scaler.transform(X_grid_unsc)

        X_tensor = torch.tensor(X_grid_scaled, dtype=torch.float32, device=device)

        # =============================================================
        # INFERENCE
        # =============================================================
        _, cd_preds, _ = infer_model(model, X_tensor, target_scaler)

        i_pred = np.argmin(cd_preds)

        aoa_pred_all.append(float(aoa_grid_deg[i_pred]))
        cd_pred_all.append(float(cd_preds[i_pred]))
        
    return (
        np.asarray(aoa_true_all),
        np.asarray(cd_true_all),
        np.asarray(aoa_pred_all),
        np.asarray(cd_pred_all)
    )
        