import pandas as pd
import numpy as np
import time
import pickle
import json
import os
import sys

from pathlib import Path

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from sklearn.preprocessing import StandardScaler

import torch
from torch.utils.data import DataLoader

from mlp_model import WingMLP
from mlp_dataset import MLP_Dataset
from mlp_training_function import train_mlp

from ml_tasks.common_utils import set_seed, to_float
from mlp_plots import (plot_losses, 
                       plot_r2_scores,
                       plot_pred_vs_truth_mlp, 
                       plot_clmax_density_heatmap,
                       plot_cdmin_density_heatmap,
                       plot_mlp_polars)
from mlp_utils import get_CLmax_mlp, get_CDmin_mlp




if __name__ == "__main__":
    
    SEED = 42
    set_seed(SEED)
    
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {DEVICE}", flush=True)
    
    NUM_WORKERS = 4 if torch.cuda.is_available() else 0
    EPOCHS = 120
    
    MODEL_FOLDER_PATH = Path("ml_tasks/mlp/model_files")
    DATASETS_PATH = MODEL_FOLDER_PATH / "data_splits"
    
    HYPERPARAMETERS_FILE = MODEL_FOLDER_PATH / "mlp_hyperparameters.json"
    with open(HYPERPARAMETERS_FILE, "r") as f:
        hyperparams = json.load(f)
    
    PLOT_PATH = MODEL_FOLDER_PATH / "figures"
    if os.path.exists(PLOT_PATH) == False:
        os.mkdir(PLOT_PATH)
    
    POLAR_PATH = MODEL_FOLDER_PATH / "polars"
    if os.path.exists(POLAR_PATH) == False:
        os.mkdir(POLAR_PATH)
        
    
    
    ########################################### DATA LOADING ###########################################
    print("\n1. Loading datasets...", flush=True)
    train_df = pd.read_csv(os.path.join(DATASETS_PATH, "train_data_700.csv"))
    val_df = pd.read_csv(os.path.join(DATASETS_PATH, "val_data_200.csv"))
    test_df = pd.read_csv(os.path.join(DATASETS_PATH, "test_data_100.csv"))
    print("Done", flush=True)
    
    
    
    ########################################### FEATURE - TARGET SPLIT ###########################################
    #### Split into features and targets ####
    print("\n2. Spiting sets into features and targets...", flush=True)
    features = [
        'b_1', 'b_2', 
        'c_1', 'c_2', 'c_3', 
        'sweep_1', 'sweep_2', 
        'twist_1', 'twist_2', 
        'dihedral_1', 'dihedral_2',
        'lv_11', 'lv_12', 'lv_13', 'lv_14', 'lv_15', 'lv_16', 'lv_17', 'lv_18',
        'lv_21', 'lv_22', 'lv_23', 'lv_24', 'lv_25', 'lv_26', 'lv_27', 'lv_28',
        'lv_31', 'lv_32', 'lv_33', 'lv_34', 'lv_35', 'lv_36', 'lv_37', 'lv_38', 
        'MAC', 'AR', 'RefSurface', 
        'AoA', 'AoA_squared', 'sin_AoA', 'cos_AoA', 'sin_AoA_squared', 'cos_AoA_squared',
        'Velocity', 'Re', 'ln_Re', 'Ma', 'q'
    ]
    
    targets = ['CL', 'CD', 'Cm_0']
    
    X_train, y_train = train_df[features], train_df[targets]
    X_val, y_val = val_df[features], val_df[targets]
    X_test, y_test = test_df[features], test_df[targets]
    print("Done", flush=True)
    
    
    print("\n3. Saving feature and target list names in pkl files...", flush=True)
    features_path = os.path.join(MODEL_FOLDER_PATH, 'features.pkl')
    with open(features_path, 'wb') as file:
        pickle.dump(features, file)
        
    targets_path = os.path.join(MODEL_FOLDER_PATH, 'targets.pkl')
    with open(targets_path, 'wb') as file:
        pickle.dump(targets, file)
    print("Done", flush=True)
    
    
    
    ########################################### FEATURE - TARGET SCALING ###########################################
    print("\n4. Scaling features and targets...", flush=True)
    feature_scaler = StandardScaler()
    X_train_scaled = feature_scaler.fit_transform(X_train)
    X_val_scaled   = feature_scaler.transform(X_val)
    X_test_scaled  = feature_scaler.transform(X_test)
    
    target_scaler  = StandardScaler()
    y_train_scaled = target_scaler.fit_transform(y_train)
    y_val_scaled   = target_scaler.transform(y_val)
    y_test_scaled  = target_scaler.transform(y_test)
    print("Done", flush=True)
    
    
    print("\n5. Saving scalers for latter use...", flush=True)
    feature_scaler_path = os.path.join(MODEL_FOLDER_PATH, 'feature_scaler.pth')
    torch.save(feature_scaler, feature_scaler_path)
    
    target_scaler_path = os.path.join(MODEL_FOLDER_PATH, 'target_scaler.pth')
    torch.save(target_scaler, target_scaler_path)
    
    x_mean = torch.tensor(feature_scaler.mean_, dtype=torch.float32, device=DEVICE)
    x_std = torch.tensor(feature_scaler.scale_, dtype=torch.float32, device=DEVICE)
    
    y_mean = torch.tensor(target_scaler.mean_, dtype=torch.float32, device=DEVICE)
    y_std = torch.tensor(target_scaler.scale_, dtype=torch.float32, device=DEVICE)
    print("Done", flush=True)
    
    
    ########################################### BUILD TENSORS ###########################################
    print("\n6. Build feature/target tensors on DEVICE...", flush=True)
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32, device=DEVICE)
    X_val_tensor   = torch.tensor(X_val_scaled, dtype=torch.float32, device=DEVICE)
    X_test_tensor  = torch.tensor(X_test_scaled, dtype=torch.float32, device=DEVICE)

    y_train_tensor = torch.tensor(y_train_scaled, dtype=torch.float32, device=DEVICE)
    y_val_tensor   = torch.tensor(y_val_scaled, dtype=torch.float32, device=DEVICE)
    y_test_tensor  = torch.tensor(y_test_scaled, dtype=torch.float32, device=DEVICE)
    print("Done", flush=True)
    
    
    ########################################### BUILD TORCH DATASETS ###########################################
    print("\n7. Building Torch datasets...", flush=True)
    train_dataset = MLP_Dataset(feat_df=train_df, x=X_train_tensor, y=y_train_tensor)
    val_dataset = MLP_Dataset(feat_df=val_df, x=X_val_tensor, y=y_val_tensor)
    test_dataset = MLP_Dataset(feat_df=test_df, x=X_test_tensor, y=y_test_tensor)
    print("Done", flush=True)
    
    
    
    ########################################### BUILD DATALOADERS ###########################################
    print("\n8. Creating mlp dataloaders...", flush=True)
    train_loader = DataLoader(train_dataset, 
                              batch_size=hyperparams["batch_size"],
                              shuffle=True)
    val_loader = DataLoader(val_dataset,
                            batch_size=hyperparams["batch_size"],
                            shuffle=False)
    test_loader = DataLoader(test_dataset,
                            batch_size=hyperparams["batch_size"],
                            shuffle=False)
    print("Done", flush=True)
    
    
    
    ################################## INITIALIZE THE MODEL ##################################
    print("\n9. Initializing the model, optimizer and scheduler...", flush=True)
    model = WingMLP(
        features=features,
        hidden_dims=[hyperparams[f"hidden_dim_{i}"] for i in range(hyperparams["num_hidden_dims"])],
        targets=targets,
        dropout=hyperparams["dropout"],
        layernorm=[bool(hyperparams[f"layernorm_{i}"]) for i in range(hyperparams["num_hidden_dims"])],
    ).to(DEVICE)
    
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=hyperparams["learning_rate"], 
        weight_decay=hyperparams["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        factor=0.5, 
        patience=5
    )
    print("Done", flush=True)
    
    
    
    ################################## TRAIN THE MODEL ##################################
    train_time_start = time.time()
    print("\n10. Training the model....", flush=True)
    
    aoa_feature_indices = {
        "AoA":             features.index("AoA"),
        "AoA_squared":     features.index("AoA_squared"),
        "sin_AoA":         features.index("sin_AoA"),
        "cos_AoA":         features.index("cos_AoA"),
        "sin_AoA_squared": features.index("sin_AoA_squared"),
        "cos_AoA_squared": features.index("cos_AoA_squared")
    }
    
    history = {
        "train_total_loss": [],
        
        "val_total_loss": [],
        
        "train_loss": {"CL": [], "CD": [], "CM0": []},
        "train_r2":  {"CL": [], "CD": [], "CM0": []},
        
        "val_loss":   {"CL": [], "CD": [], "CM0": []},
        "val_r2":    {"CL": [], "CD": [], "CM0": []}
    }
    
    
    best_val_loss = float('inf')
    best_model_state = None
    
    
    for epoch in range(1, EPOCHS + 1):
        
        epoch_start_time = time.time()
        print(f"\n=== Epoch {epoch}/{EPOCHS} ===", flush=True)
                
        # === TRAIN ===
        with torch.enable_grad():
            model.train()
            
            (train_epoch_loss,
            train_epoch_per_target_loss,
            train_epoch_r2) = train_mlp(
                model=model,
                dataloader=train_loader,
                optimizer=optimizer,
                scheduler=None,
                device= DEVICE,
                is_training_enabled=True,
                target_lambdas=torch.tensor([hyperparams['lambda_cl'], 
                                             hyperparams['lambda_cd'], 
                                             hyperparams['lambda_cm']], 
                                            dtype=torch.float32, device=DEVICE)
            )
        
        
        # === VALIDATION ===
        model.eval()
        
        (val_epoch_loss,
        val_epoch_per_target_loss,
        val_epoch_r2) = train_mlp(
            model=model,
            dataloader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device= DEVICE,
            is_training_enabled=False,
            target_lambdas=torch.tensor([hyperparams['lambda_cl'], 
                                         hyperparams['lambda_cd'], 
                                         hyperparams['lambda_cm']], 
                                        dtype=torch.float32, device=DEVICE)
        )
        
        # === Check for best model ===
        if val_epoch_loss < best_val_loss:
            best_val_loss = val_epoch_loss
            
            best_model_state = model.state_dict()
            best_model_path = os.path.join(MODEL_FOLDER_PATH, f'trained_model_state.pth')
            torch.save(best_model_state, best_model_path)
            
            best_metrics = {
                "epoch": epoch,
                "train_loss":    float(train_epoch_loss),
                "train_loss_CL": float(train_epoch_per_target_loss[0]),
                "train_loss_CD": float(train_epoch_per_target_loss[1]),
                "train_loss_CM": float(train_epoch_per_target_loss[2]),
                
                "val_loss":    float(val_epoch_loss),
                "val_loss_CL": float(val_epoch_per_target_loss[0]),
                "val_loss_CD": float(val_epoch_per_target_loss[1]),
                "val_loss_CM": float(val_epoch_per_target_loss[2]),
                
                "train_r2_CL": float(train_epoch_r2[0]),
                "train_r2_CD": float(train_epoch_r2[1]),
                "train_r2_CM": float(train_epoch_r2[2]),
                
                "val_r2_CL": float(val_epoch_r2[0]),
                "val_r2_CD": float(val_epoch_r2[1]),
                "val_r2_CM": float(val_epoch_r2[2])
            }
            
            best_metrics_path = os.path.join(MODEL_FOLDER_PATH, f'trained_state_results.json')
            with open(best_metrics_path, "w") as f:
                json.dump(best_metrics, f, indent=4)
                
                
        
        print(f"--- Training ---", flush=True)
        print(f"Train Total Loss     : {train_epoch_loss:.6f}", flush=True)
        print(f"Train per target loss: CL={train_epoch_per_target_loss[0]:.6f}, CD={train_epoch_per_target_loss[1]:.6f}, CM={train_epoch_per_target_loss[2]:.6f}")
        print(f"--- Validation ---", flush=True)
        print(f"Val Total Loss       : {val_epoch_loss:.6f}", flush=True)
        print(f"Val per target loss: CL={val_epoch_per_target_loss[0]:.6f}, CD={val_epoch_per_target_loss[1]:.6f}, CM={val_epoch_per_target_loss[2]:.6f}")
        print(flush=True)
        
        
        print(f"--- R2 Scores ---", flush=True)
        print(f"Train R² : CL={train_epoch_r2[0]:.3f}, CD={train_epoch_r2[1]:.3f}, CM0={train_epoch_r2[2]:.3f}")
        print(f"Val   R² : CL={val_epoch_r2[0]:.3f}, CD={val_epoch_r2[1]:.3f}, CM0={val_epoch_r2[2]:.3f}")
        
        # === Scalar losses ===
        history["train_total_loss"].append(to_float(train_epoch_loss))
        
        history["val_total_loss"].append(to_float(val_epoch_loss))
        
        # === MSE per target ===
        history["train_loss"]["CL"].append(to_float(train_epoch_per_target_loss[0]))
        history["train_loss"]["CD"].append(to_float(train_epoch_per_target_loss[1]))
        history["train_loss"]["CM0"].append(to_float(train_epoch_per_target_loss[2]))
        
        history["val_loss"]["CL"].append(to_float(val_epoch_per_target_loss[0]))
        history["val_loss"]["CD"].append(to_float(val_epoch_per_target_loss[1]))
        history["val_loss"]["CM0"].append(to_float(val_epoch_per_target_loss[2]))        
        
        # === R2 per target ===
        history["train_r2"]["CL"].append(train_epoch_r2[0])
        history["train_r2"]["CD"].append(train_epoch_r2[1])
        history["train_r2"]["CM0"].append(train_epoch_r2[2])
        
        history["val_r2"]["CL"].append(val_epoch_r2[0])
        history["val_r2"]["CD"].append(val_epoch_r2[1])
        history["val_r2"]["CM0"].append(val_epoch_r2[2])
        
        epoch_time_taken = time.time() - epoch_start_time
        print(f"Time to execute epoch: {epoch_time_taken:.2f} sec", flush=True)
        
    print("\nTraining complete!", flush=True)
    print(f"\n[TIMER] Training took: {time.time() - train_time_start:.2f} sec", flush=True)
    
    
    
    hist_path = os.path.join(MODEL_FOLDER_PATH, f'training_history.json')
    with open(hist_path, "w") as f:
        json.dump({
            k: {kk: [to_float(x) for x in vv] for kk, vv in v.items()} if isinstance(v, dict)
            else [to_float(x) for x in v]
            for k, v in history.items()
        }, f, indent=2)
    print("Saved history to:", hist_path)
    
    
    
    
    
    ################################## PLOTS ##################################
  
        
    ################################## LOSSES ##################################
    plot_losses(
        train_losses=[history["train_loss"]["CL"], history["train_loss"]["CD"], history["train_loss"]["CM0"]],
        val_losses=[history["val_loss"]["CL"], history["val_loss"]["CD"], history["val_loss"]["CM0"]],
        target_names=["CL", "CD", "CM0"],
        save_path=os.path.join(PLOT_PATH, "loss_history.png")
    )
    
    ################################## R2 ##################################
    plot_r2_scores(
        train_r2_scores=[history["train_r2"]["CL"], history["train_r2"]["CD"], history["train_r2"]["CM0"]],
        val_r2_scores=[history["val_r2"]["CL"], history["val_r2"]["CD"], history["val_r2"]["CM0"]],
        target_names=["CL", "CD", "CM0"],
        save_path=os.path.join(PLOT_PATH, "R2_history.png")
    )
    
    ################################## PRED vs TRUTH ##################################
    plot_pred_vs_truth_mlp(
        model=model,
        data_loader=train_loader,
        target_names=["CL", "CD", "CM0"],
        y_mean=y_mean, y_std=y_std,
        save_path=os.path.join(PLOT_PATH, f"train_pred_vs_truth.png")
    )
    
    plot_pred_vs_truth_mlp(
        model=model,
        data_loader=val_loader,
        target_names=["CL", "CD", "CM0"],
        y_mean=y_mean, y_std=y_std,
        save_path=os.path.join(PLOT_PATH, f"val_pred_vs_truth.png")
    )
    
    plot_pred_vs_truth_mlp(
        model=model,
        data_loader=test_loader,
        target_names=["CL", "CD", "CM0"],
        y_mean=y_mean, y_std=y_std,
        save_path=os.path.join(PLOT_PATH, f"test_pred_vs_truth.png")
    )
    
    
    ################################## CLMAX DENSITY HEATMAP ##################################
    AoA_grid_deg = np.arange(7.0, 23.0, 1.0)
    
    # Get CL_max for density plots
    (aoa_true_all,
        cl_true_all,
        aoa_pred_all,
        cl_pred_all) = get_CLmax_mlp(
        model=model,
        df=train_df,
        features=features,
        aoa_feature_indices=aoa_feature_indices,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        device=DEVICE,
        aoa_grid_deg=AoA_grid_deg
    )
    
    plot_clmax_density_heatmap(
        aoa_true=aoa_true_all,
        cl_true=cl_true_all,
        aoa_pred=aoa_pred_all,
        cl_pred=cl_pred_all,
        save_path=os.path.join(PLOT_PATH, "clmax_aoa_kde_train.png"),
        xlim=(5., 24.),
        levels=15
    )
    
    
    (aoa_true_all,
        cl_true_all,
        aoa_pred_all,
        cl_pred_all) = get_CLmax_mlp(
            model=model,
            df=val_df,
            features=features,
            aoa_feature_indices=aoa_feature_indices,
            feature_scaler=feature_scaler,
            target_scaler=target_scaler,
            device=DEVICE,
            aoa_grid_deg=AoA_grid_deg
        )
    
    plot_clmax_density_heatmap(
        aoa_true=aoa_true_all,
        cl_true=cl_true_all,
        aoa_pred=aoa_pred_all,
        cl_pred=cl_pred_all,
        save_path=os.path.join(PLOT_PATH, "clmax_aoa_kde_val.png"),
        xlim=(5., 24.),
        levels=15
    )
    
    (aoa_true_all,
        cl_true_all,
        aoa_pred_all,
        cl_pred_all) = get_CLmax_mlp(
        model=model,
        df=test_df,
        features=features,
        aoa_feature_indices=aoa_feature_indices,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        device=DEVICE,
        aoa_grid_deg=AoA_grid_deg
    )
    
    plot_clmax_density_heatmap(
        aoa_true=aoa_true_all,
        cl_true=cl_true_all,
        aoa_pred=aoa_pred_all,
        cl_pred=cl_pred_all,
        save_path=os.path.join(PLOT_PATH, "clmax_aoa_kde_test.png"),
        xlim=(5., 24.),
        levels=15
    )
    
    
    ################################## CDMIN DENSITY HEATMAP ##################################
    AoA_grid_deg = np.arange(-4.0, 4.0, 1.0)
    
    # Get CL_max for density plots
    (aoa_true_all,
        cd_true_all,
        aoa_pred_all,
        cd_pred_all) = get_CDmin_mlp(
        model=model,
        df=train_df,
        features=features,
        aoa_feature_indices=aoa_feature_indices,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        device=DEVICE,
        aoa_grid_deg=AoA_grid_deg
    )
    
    plot_cdmin_density_heatmap(
        aoa_true=aoa_true_all,
        cd_true=cd_true_all,
        aoa_pred=aoa_pred_all,
        cd_pred=cd_pred_all,
        save_path=os.path.join(PLOT_PATH, "CDmin_aoa_kde_train.png"),
        xlim=(-6., 6.),
        levels=15
    )
    
    
    (aoa_true_all,
        cd_true_all,
        aoa_pred_all,
        cd_pred_all) = get_CDmin_mlp(
            model=model,
            df=val_df,
            features=features,
            aoa_feature_indices=aoa_feature_indices,
            feature_scaler=feature_scaler,
            target_scaler=target_scaler,
            device=DEVICE,
            aoa_grid_deg=AoA_grid_deg
        )
    
    plot_cdmin_density_heatmap(
        aoa_true=aoa_true_all,
        cd_true=cd_true_all,
        aoa_pred=aoa_pred_all,
        cd_pred=cd_pred_all,
        save_path=os.path.join(PLOT_PATH, "CDmin_aoa_kde_val.png"),
        xlim=(-6., 6.),
        levels=15
    )
    
    (aoa_true_all,
        cd_true_all,
        aoa_pred_all,
        cd_pred_all) = get_CDmin_mlp(
        model=model,
        df=test_df,
        features=features,
        aoa_feature_indices=aoa_feature_indices,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        device=DEVICE,
        aoa_grid_deg=AoA_grid_deg
    )
    
    plot_cdmin_density_heatmap(
        aoa_true=aoa_true_all,
        cd_true=cd_true_all,
        aoa_pred=aoa_pred_all,
        cd_pred=cd_pred_all,
        save_path=os.path.join(PLOT_PATH, "CDmin_aoa_kde_test.png"),
        xlim=(-6., 6.),
        levels=15
    )
    
    
    
    # polar_df = test_df[test_df["Wing_ID"].isin([8, 942, 1160, 5161])]
    # polar_df.to_csv(os.path.join(POLAR_PATH, "test_polars.csv"), index=False)
    
    
    # plot_mlp_polars(
    #     model,
    #     polar_df,
    #     features,
    #     feature_scaler,
    #     target_scaler,
    #     DEVICE,
    #     aoa_feature_indices,
    #     np.arange(-6., 26., 1.),
    #     POLAR_PATH
    # )
    
    