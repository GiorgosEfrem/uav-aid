import os
import sys
import json
import pickle as pkl
import numpy as np
import pandas as pd
import torch
from pathlib import Path

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from mlp_model import WingMLP
from mlp_utils import encode_aoa_features, infer_model
from mlp_plots import plot_mlp_polars




def infer_from_test_set(
    model,
    wing_df,
    features,
    feature_scaler,
    target_scaler,
    device,
    aoa_feature_indices,
    aoa_sweep
):
    # 1. INFERENCE ON EXISTING DATASET POINTS
    wid = wing_df['Wing_ID'].iloc[0]
    
    # Grab true values directly from the dataframe
    aoa_list = wing_df['AoA'].values
    CL_t = wing_df['CL'].values
    CD_t = wing_df['CD'].values
    CM0_t = wing_df['Cm_0'].values  
    
    # Extract features, scale, and predict all existing points at once
    X_group_vals = wing_df[features].values
    X_group_vals = pd.DataFrame(X_group_vals, columns=feature_scaler.feature_names_in_)
    X_group_scaled = feature_scaler.transform(X_group_vals)
    X_tensor = torch.tensor(X_group_scaled, dtype=torch.float32, device=device)
    
    # Forward pass
    CL_p, CD_p, CM0_p = infer_model(model, X_tensor, target_scaler)
    
    # 2. SWEEP / EXTRAPOLATION ON DENSE GRID
    rep_row_vals = wing_df.iloc[0][features].values.copy()

    n_sweep = len(aoa_sweep)
    X_sweep = np.tile(rep_row_vals, (n_sweep, 1))
    
    X_sweep = encode_aoa_features(X_sweep, aoa_sweep, aoa_feature_indices)
    
    X_sweep = pd.DataFrame(X_sweep, columns=feature_scaler.feature_names_in_)
    X_sweep_scaled = feature_scaler.transform(X_sweep)
    X_sweep_tensor = torch.tensor(X_sweep_scaled, dtype=torch.float32, device=device)
    
    # Forward pass
    CL_s, CD_s, CM0_s = infer_model(model, X_sweep_tensor, target_scaler)
    
    # Sort existing points by original AoA
    sort_idx = np.argsort(aoa_list)
    aoa_sorted = aoa_list[sort_idx]
    CL_t = CL_t[sort_idx]; CD_t = CD_t[sort_idx]; CM0_t = CM0_t[sort_idx]
    CL_p = CL_p[sort_idx]; CD_p = CD_p[sort_idx]; CM0_p = CM0_p[sort_idx]
    
    return (
        wid, 
        aoa_sorted, 
        np.array([CL_t, CL_p]), 
        np.array([CD_t, CD_p]), 
        np.array([CM0_t, CM0_p]),
        np.array([CL_s, CD_s, CM0_s])
    )
    










if __name__ == "__main__":
    
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_FOLDER_PATH = Path("ml_tasks/mlp/model_files")
    
    test_data_file = os.path.join(MODEL_FOLDER_PATH, "data_splits/test_data_100.csv")
    hyperparameters_file = os.path.join(MODEL_FOLDER_PATH, "mlp_hyperparameters.json")
    model_pth_path = os.path.join(MODEL_FOLDER_PATH, "trained_model_state.pth")
    
    with open(hyperparameters_file) as f:
        hp = json.load(f)
    
    with open(os.path.join(MODEL_FOLDER_PATH, "features.pkl"), "rb") as f:
        features = pkl.load(f)
    with open(os.path.join(MODEL_FOLDER_PATH, "targets.pkl"), "rb") as f:
        targets = pkl.load(f)
    
    feature_scaler = torch.load(os.path.join(MODEL_FOLDER_PATH, "feature_scaler.pth"), map_location=DEVICE)
    target_scaler = torch.load(os.path.join(MODEL_FOLDER_PATH, "target_scaler.pth"), map_location=DEVICE)
    
    
    model = WingMLP(features, 
                    hidden_dims=[hp[f"hidden_dim_{i}"] for i in range(hp["num_hidden_dims"])], 
                    targets=targets, 
                    dropout=hp["dropout"], 
                    layernorm=[hp[f"layernorm_{i}"] for i in range(hp["num_hidden_dims"])]
                    ).to(DEVICE)
    
    state = torch.load(model_pth_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()

    
    # Load test dataframe
    test_df = pd.read_csv(test_data_file)
    
    aoa_feature_indices = {
        "AoA":             features.index("AoA"),
        "AoA_squared":     features.index("AoA_squared"),
        "sin_AoA":         features.index("sin_AoA"),
        "cos_AoA":         features.index("cos_AoA"),
        "sin_AoA_squared": features.index("sin_AoA_squared"),
        "cos_AoA_squared": features.index("cos_AoA_squared")
    }
    
    aoa_sweep = np.arange(-4., 24., 1.)
    
    all_existing = []
    all_sweeps = []
    
    # Use groupby to loop through distinct wings rather than single rows
    for wid, wing_df in test_df.groupby("Wing_ID"):
        print(f"Processing Wing_ID: {wid}")
        
        # Unpack the 6 returned values (including the newly returned sweep variables)
        wing_id, aoa, CLs, CDs, CMs, sweeps = infer_from_test_set(
            model=model,
            wing_df=wing_df,  # Passing the specific wing dataframe
            features=features,
            feature_scaler=feature_scaler,
            target_scaler=target_scaler,
            device=DEVICE,
            aoa_feature_indices=aoa_feature_indices,
            aoa_sweep=aoa_sweep
        )
        
        # 1. Unpack existing points (True vs. Pred)
        CL_true,  CL_pred  = CLs[0], CLs[1]
        CD_true,  CD_pred  = CDs[0], CDs[1]
        CM0_true, CM0_pred = CMs[0], CMs[1]
        
        # 2. Unpack dense sweep predictions
        CL_sweep, CD_sweep, CM0_sweep = sweeps[0], sweeps[1], sweeps[2]
        
        df_existing = pd.DataFrame({
            'Wing_ID': wid,
            'AoA': aoa,
            'CL_true': CL_true,
            'CL_pred': CL_pred,
            'CD_true': CD_true,
            'CD_pred': CD_pred,
            'CM0_true': CM0_true,
            'CM0_pred': CM0_pred,
            'existing_truth': True
        })
        
        df_sweep = pd.DataFrame({
            'Wing_ID': wid,
            'AoA': aoa_sweep,
            'CL_true': None,
            'CL_pred': CL_sweep,
            'CD_true': None,
            'CD_pred': CD_sweep,
            'CM0_true': None,
            'CM0_pred': CM0_sweep,
            'existing_truth': False
        })
        
        all_existing.append(df_existing)
        all_sweeps.append(df_sweep)
    
    # Combine all individual wing DataFrames
    df_all_existing = pd.concat(all_existing, ignore_index=True)
    df_all_sweeps = pd.concat(all_sweeps, ignore_index=True)

    df_merged = pd.merge(
        df_all_existing,
        df_all_sweeps,
        on=['Wing_ID', 'AoA'],
        how='outer',
        suffixes=('_test', '_sweep')
    )
    
    # Consolidate predictions (prefer existing prediction; fill with sweep prediction if missing)
    df_merged['CL_pred']  = df_merged['CL_pred_test'].combine_first(df_merged['CL_pred_sweep'])
    df_merged['CD_pred']  = df_merged['CD_pred_test'].combine_first(df_merged['CD_pred_sweep'])
    df_merged['CM0_pred'] = df_merged['CM0_pred_test'].combine_first(df_merged['CM0_pred_sweep'])
    
    # Consolidate true targets and compute final sweep_status
    df_merged['CL_true'] = df_merged['CL_true_test']
    df_merged['CD_true'] = df_merged['CD_true_test']
    df_merged['CM0_true'] = df_merged['CM0_true_test']
    df_merged['existing_truth'] = df_merged['existing_truth_test'].fillna(False)  # True for purely synthetic sweep points
    
    
    
    keep_columns = [
        'Wing_ID', 
        'AoA', 
        'CL_true', 'CL_pred', 
        'CD_true', 'CD_pred', 
        'CM0_true', 'CM0_pred', 
        'existing_truth'
    ]
    df_merged = df_merged[keep_columns]
    
    df_merged.to_csv(os.path.join(MODEL_FOLDER_PATH, "mlp_test_inference_results.csv"), index=False)
    
    