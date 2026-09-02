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
from torch_geometric.loader import DataLoader

from inr_model import WingINR
from inr_dataset import WingINRDataset
from inr_training_function import train_inr
from inr_plots import plot_predictions_vs_truth_inr
from inr_utils import get_CLmax_inr

from ml_tasks.common_utils import (set_seed, 
                                   to_float,
                                   init_r2_acc,
                                   finalize_r2)

from inr_plots import plot_predictions_vs_truth_inr

from ml_tasks.mlp.mlp_plots import plot_losses, plot_r2_scores



if __name__ == "__main__":
    
    SEED = 42
    set_seed(SEED)
    
    DEVICE ='cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {DEVICE}", flush=True)
    
    NUM_WORKERS = 4 if torch.cuda.is_available() else 0
    EPOCHS = 100
    
    MODEL_FOLDER_PATH = Path("ml_tasks/inr/model_files")
    if os.path.exists(MODEL_FOLDER_PATH) == False:
        os.mkdir(MODEL_FOLDER_PATH)
        
    DATASETS_PATH = MODEL_FOLDER_PATH / "data_splits"
    
    HYPERPARAMETERS_FILE = MODEL_FOLDER_PATH / "inr_hyperparameters.json"
    with open(HYPERPARAMETERS_FILE, "r") as f:
        hyperparams = json.load(f)
    
    PLOT_PATH = MODEL_FOLDER_PATH / "figures"
    if os.path.exists(PLOT_PATH) == False:
        os.mkdir(PLOT_PATH)
    
    POLAR_PATH = MODEL_FOLDER_PATH / "polars"
    if os.path.exists(POLAR_PATH) == False:
        os.mkdir(POLAR_PATH)
    
    
    sigma_choices = {
        "smooth": [0.5],
        "stall_light": [0.5, 1.5],
        "stall_heavy": [0.2, 1.0, 3.0], 
        "multi": [0.1, 0.5, 2.0]
    }
    
    
    ########################################### DATA LOADING ###########################################
    print("\n1. Loading datasets...", flush=True)
    train_aero_df = pd.read_csv(os.path.join(DATASETS_PATH, "aero_train_data_70.csv"))
    train_field_df = pd.read_csv(os.path.join(DATASETS_PATH, "graph_fields_train_data_70.csv"))
    
    val_aero_df = pd.read_csv(os.path.join(DATASETS_PATH, "aero_val_data_20.csv"))
    val_field_df = pd.read_csv(os.path.join(DATASETS_PATH, "graph_fields_val_data_20.csv"))
    
    test_aero_df = pd.read_csv(os.path.join(DATASETS_PATH, "aero_test_data_10.csv"))
    test_field_df = pd.read_csv(os.path.join(DATASETS_PATH, "graph_fields_test_data_10.csv"))
    print("Done", flush=True)
    
    
    
    
    ########################################### FEATURE - TARGET SPLIT ###########################################
    #### Split into features and targets ####
    print("\n2. Spiting sets into features and targets...", flush=True)
    global_features = [
        'b_1', 'b_2', 
        'c_1', 'c_2', 'c_3', 
        'sweep_1', 'sweep_2', 
        'twist_1', 'twist_2', 
        'dihedral_1', 'dihedral_2', 
        'MAC', 'AR', 'RefSurface', 
        'AoA', 'AoA_squared', 'sin_AoA', 'cos_AoA', 'sin_AoA_squared', 'cos_AoA_squared',
        'Velocity', 'Re', 'ln_Re', 'Ma', 'q'
    ]
    
    global_targets = ['CL', 'CD', 'Cm_0']
    
    node_features = ['x_hat', 'y_hat', 'z_hat', 
                     'nx', 'ny', 'nz', 
                     'area_hat', 'Un', 'alpha_eff']
    node_targets = ['cp', 'cf_x', 'cf_y', 'cf_z']
    
    
    X_train_node, y_train_node = train_field_df[node_features], train_field_df[node_targets]
    X_val_node, y_val_node = val_field_df[node_features], val_field_df[node_targets]
    X_test_node, y_test_node = test_field_df[node_features], test_field_df[node_targets]
    
    X_train_global, y_train_global = train_aero_df[global_features], train_aero_df[global_targets]
    X_val_global, y_val_global = val_aero_df[global_features], val_aero_df[global_targets]
    X_test_global, y_test_global = test_aero_df[global_features], test_aero_df[global_targets]
    print("Done", flush=True)
    
    
    print("\n3. Saving feature and target list names in pkl files...", flush=True)
    node_features_path = os.path.join(MODEL_FOLDER_PATH, 'node_features.pkl')
    with open(node_features_path, 'wb') as file:
        pickle.dump(node_features, file)
    
    node_targets_path = os.path.join(MODEL_FOLDER_PATH, 'node_targets.pkl')
    with open(node_targets_path, 'wb') as file:
        pickle.dump(node_targets, file)
    
    global_features_path = os.path.join(MODEL_FOLDER_PATH, 'global_features.pkl')
    with open(global_features_path, 'wb') as file:
        pickle.dump(global_features, file)
        
    global_targets_path = os.path.join(MODEL_FOLDER_PATH, 'global_targets.pkl')
    with open(global_targets_path, 'wb') as file:
        pickle.dump(global_targets, file)
    print("Done", flush=True)
    
    
    
    ########################################### Clip extreme Cf outliers###########################################
    print("\n4. Clipping extreme CFD outliers in nodal targets...")
    print("Train Max Cp:", np.abs(y_train_node['cp']).max())
    print("Val Max Cp:", np.abs(y_val_node['cp']).max())
    
    print("Train Max Cf_x:", np.abs(y_train_node['cf_x']).max())
    print("Val Max Cf_x:", np.abs(y_val_node['cf_x']).max())
    
    print("Train Max Cf_y:", np.abs(y_train_node['cf_y']).max())
    print("Val Max Cf_y:", np.abs(y_val_node['cf_y']).max())
    
    print("Train Max Cf_z:", np.abs(y_train_node['cf_z']).max())
    print("Val Max Cf_z:", np.abs(y_val_node['cf_z']).max())
    
    for col in ['cp', 'cf_x', 'cf_y', 'cf_z']:
        # Find the 99.9th percentile of the absolute values to use as a safe physical limit
        limit = np.percentile(np.abs(y_train_node[col]), 99.9)
        
        # Clip train, val, and test sets to this limit
        y_train_node[col] = np.clip(y_train_node[col], -limit, limit)
        y_val_node[col]   = np.clip(y_val_node[col], -limit, limit)
        y_test_node[col]  = np.clip(y_test_node[col], -limit, limit)
        
        print(f"  Clipped {col} to +/- {limit:.4f}")
    
    
    
    ########################################### FEATURE - TARGET SCALING ###########################################
    print("\n5. Scaling features and targets...", flush=True)
    # Nodals
    node_feature_scaler = StandardScaler()
    X_train_node_scaled = node_feature_scaler.fit_transform(X_train_node)
    X_val_node_scaled   = node_feature_scaler.transform(X_val_node)
    X_test_node_scaled  = node_feature_scaler.transform(X_test_node)
    
    node_target_scaler  = StandardScaler()
    y_train_node_scaled = node_target_scaler.fit_transform(y_train_node)
    y_val_node_scaled   = node_target_scaler.transform(y_val_node)
    y_test_node_scaled  = node_target_scaler.transform(y_test_node)
    
    # Globals
    global_feature_scaler = StandardScaler()
    X_train_global_scaled = global_feature_scaler.fit_transform(X_train_global)
    X_val_global_scaled   = global_feature_scaler.transform(X_val_global)
    X_test_global_scaled  = global_feature_scaler.transform(X_test_global)
    # No need to scale global targets
    print("Done", flush=True)
    
    
    print("\n6. Saving scalers for latter use...", flush=True)
    node_feature_scaler_path = os.path.join(MODEL_FOLDER_PATH, 'node_feature_scaler.pth')
    torch.save(node_feature_scaler, node_feature_scaler_path)
    
    node_target_scaler_path = os.path.join(MODEL_FOLDER_PATH, 'node_target_scaler.pth')
    torch.save(node_target_scaler, node_target_scaler_path)
    
    global_feature_scaler_path = os.path.join(MODEL_FOLDER_PATH, 'global_feature_scaler.pth')
    torch.save(global_feature_scaler, global_feature_scaler_path)
    
    
    # Move mean and std from each scaler to device for latter use
    x_node_mean = torch.tensor(node_feature_scaler.mean_, dtype=torch.float32, device=DEVICE)
    x_node_std = torch.tensor(node_feature_scaler.scale_, dtype=torch.float32, device=DEVICE)
    
    y_node_mean = torch.tensor(node_target_scaler.mean_, dtype=torch.float32, device=DEVICE)
    y_node_std = torch.tensor(node_target_scaler.scale_, dtype=torch.float32, device=DEVICE)
    
    x_global_mean = torch.tensor(global_feature_scaler.mean_, dtype=torch.float32, device=DEVICE)
    x_global_std = torch.tensor(global_feature_scaler.scale_, dtype=torch.float32, device=DEVICE)
    print("Done", flush=True)
    
    
    
    
    ########################################### BUILD TENSORS ###########################################
    print("\n7. Build feature/target tensors on DEVICE...", flush=True)
    # Node-level
    X_train_node_tensor = torch.tensor(X_train_node_scaled, dtype=torch.float32, device=DEVICE)
    X_val_node_tensor   = torch.tensor(X_val_node_scaled, dtype=torch.float32, device=DEVICE)
    X_test_node_tensor  = torch.tensor(X_test_node_scaled, dtype=torch.float32, device=DEVICE)
    
    y_train_node_tensor = torch.tensor(y_train_node_scaled, dtype=torch.float32, device=DEVICE)
    y_val_node_tensor   = torch.tensor(y_val_node_scaled, dtype=torch.float32, device=DEVICE)
    y_test_node_tensor  = torch.tensor(y_test_node_scaled, dtype=torch.float32, device=DEVICE)
    
    # Globals
    X_train_global_tensor = torch.tensor(X_train_global_scaled, dtype=torch.float32, device=DEVICE)
    X_val_global_tensor   = torch.tensor(X_val_global_scaled, dtype=torch.float32, device=DEVICE)
    X_test_global_tensor  = torch.tensor(X_test_global_scaled, dtype=torch.float32, device=DEVICE)
    
    y_train_global_tensor = torch.tensor(y_train_global.to_numpy(), dtype=torch.float32, device=DEVICE)
    y_val_global_tensor   = torch.tensor(y_val_global.to_numpy(), dtype=torch.float32, device=DEVICE)
    y_test_global_tensor  = torch.tensor(y_test_global.to_numpy(), dtype=torch.float32, device=DEVICE)
    print("Done", flush=True)
    
    
    
    ########################################### BUILD TORCH DATASETS ###########################################
    print("\n8. Building Torch datasets...", flush=True)
    dataset_timer = time.time()
    train_cloud_dataset = WingINRDataset(
        df_fields=train_field_df,
        df_aero=train_aero_df,
        X_node_tensor=X_train_node_tensor, y_node_tensor=y_train_node_tensor,
        X_global_tensor=X_train_global_tensor, y_global_tensor=y_train_global_tensor,
        node_features=node_features, node_targets=node_targets,
        global_features=global_features, global_targets=global_targets,
    ).to(DEVICE)
    
    val_cloud_dataset = WingINRDataset(
        df_fields=val_field_df,
        df_aero=val_aero_df,
        X_global_tensor=X_val_global_tensor, y_global_tensor=y_val_global_tensor,
        X_node_tensor=X_val_node_tensor, y_node_tensor=y_val_node_tensor,
        global_features=global_features, global_targets=global_targets,
        node_features=node_features, node_targets=node_targets,
    ).to(DEVICE)
    
    test_cloud_dataset = WingINRDataset(
        df_fields=test_field_df,
        df_aero=test_aero_df,
        X_global_tensor=X_test_global_tensor, y_global_tensor=y_test_global_tensor,
        X_node_tensor=X_test_node_tensor, y_node_tensor=y_test_node_tensor,
        global_features=global_features, global_targets=global_targets,
        node_features=node_features, node_targets=node_targets,
    ).to(DEVICE)
    time_taken_to_create_datasets = time.time() - dataset_timer
    print(f"[TIMER] Time taken to create dataloaders: {time_taken_to_create_datasets:.2f} sec", flush=True)
    print("Done", flush=True)
    
    
    
    ########################################### BUILD DATALOADERS ###########################################
    print("\n9. Creating cloud dataloaders...", flush=True)
    train_loader = DataLoader(train_cloud_dataset, 
                              batch_size=hyperparams["batch_size"],
                              shuffle=True)
    val_loader = DataLoader(val_cloud_dataset,
                            batch_size=hyperparams["batch_size"],
                            shuffle=False)
    test_loader = DataLoader(test_cloud_dataset,
                            batch_size=hyperparams["batch_size"],
                            shuffle=False)
    print("Done", flush=True)
    
    
    
    ################################## INITIALIZE THE MODEL ##################################
    print("\n7. Initializing the model, optimizer and scheduler...", flush=True)
    model = WingINR(
        node_feature_dim=len(node_features), node_target_dim=len(node_targets),
        inr_hidden_dims=[hyperparams[f"inr_hidden_dim_{i}"] for i in range(hyperparams["inr_num_hidden_layers"])],
        use_fourier=True,
        num_fourier_features=hyperparams["num_fourier_feat"],
        sigmas=sigma_choices[hyperparams["sigma_profile"]],
        hype_feature_dim=len(global_features),
        hype_hidden_dims=[hyperparams[f"hype_hidden_dim_{i}"] for i in range(hyperparams["hype_num_hidden_layers"])],
        hype_dropout=hyperparams["hype_dropout"],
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
    print("\nTraining the model....", flush=True)
     
    history = {
        "train_total_loss": [],
        "val_total_loss": [],
        
        "train_loss": {"cp": [], "cf_x": [], "cf_y": [], "cf_z": []},
        "train_r2":  {"cp": [], "cf_x": [], "cf_y": [], "cf_z": []},
        
        "val_loss":   {"cp": [], "cf_x": [], "cf_y": [], "cf_z": []},
        "val_r2":    {"cp": [], "cf_x": [], "cf_y": [], "cf_z": []}
        }
    
    
    best_val_loss = float('inf')
    best_model_state = None
    
    # torch.autograd.set_detect_anomaly(True)
    for epoch in range(1, EPOCHS + 1):
        
        epoch_start_time = time.time()
        print(f"\n=== Epoch {epoch}/{EPOCHS} ===", flush=True)
        
        # Initialize r2 accumulators
        train_r2_acc = init_r2_acc(DEVICE, n_nodal=len(node_targets))
        val_r2_acc = init_r2_acc(DEVICE, n_nodal=len(node_targets))
        
        # === TRAIN ===
        with torch.enable_grad():
            model.train()
            
            (train_epoch_loss,
            train_epoch_per_target_loss) = train_inr(
                model=model,
                dataloader=train_loader,
                optimizer=optimizer,
                scheduler=None,
                device= DEVICE,
                is_training_enabled=True,
                lambdas_nodal=torch.tensor([hyperparams["lambda_cp"],
                                            hyperparams["lambda_cfx"],
                                            hyperparams["lambda_cfy"],
                                            hyperparams["lambda_cfz"]], dtype=torch.float32, device=DEVICE),
                collect_metrics=True,
                r2_acc=train_r2_acc
            )
        
        
        # === VALIDATION ===
        model.eval()
        
        (val_epoch_loss,
        val_epoch_per_target_loss) = train_inr(
            model=model,
            dataloader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device= DEVICE,
            is_training_enabled=False,
            lambdas_nodal=torch.tensor([hyperparams["lambda_cp"],
                                        hyperparams["lambda_cfx"],
                                        hyperparams["lambda_cfy"],
                                        hyperparams["lambda_cfz"]], dtype=torch.float32, device=DEVICE),
            collect_metrics=True,
            r2_acc=val_r2_acc
        )
        
        # Finalize R2 per epoch
        r2_train = finalize_r2(train_r2_acc)
        r2_val = finalize_r2(val_r2_acc)
        
        # === Check for best model ===
        if val_epoch_loss < best_val_loss:
            best_val_loss = val_epoch_loss
            
            best_model_state = model.state_dict()
            best_model_path = os.path.join(MODEL_FOLDER_PATH, f'trained_model_state.pth')
            torch.save(best_model_state, best_model_path)
            
            best_metrics = {
                "epoch": epoch,
                
                "train_loss_cp" : float(train_epoch_per_target_loss[0]),
                "train_loss_cfx": float(train_epoch_per_target_loss[1]),
                "train_loss_cfy": float(train_epoch_per_target_loss[2]),
                "train_loss_cfz": float(train_epoch_per_target_loss[3]),
                
                "val_loss_cp" : float(val_epoch_per_target_loss[0]),
                "val_loss_cfx": float(val_epoch_per_target_loss[1]),
                "val_loss_cfy": float(val_epoch_per_target_loss[2]),
                "val_loss_cfz": float(val_epoch_per_target_loss[3]),
                
                "train_r2_cp"  : float(r2_train['node_micro']['cp']),
                "train_r2_cfx" : float(r2_train['node_micro']['cf_x']),
                "train_r2_cfy" : float(r2_train['node_micro']['cf_y']),
                "train_r2_cfz" : float(r2_train['node_micro']['cf_z']),
                
                "val_r2_cp"  : float(r2_val['node_micro']['cp']),
                "val_r2_cfx" : float(r2_val['node_micro']['cf_x']),
                "val_r2_cfy" : float(r2_val['node_micro']['cf_y']),
                "val_r2_cfz" : float(r2_val['node_micro']['cf_z']),
            }
            
            best_metrics_path = os.path.join(MODEL_FOLDER_PATH, f'trained_state_results.json')
            with open(best_metrics_path, "w") as f:
                json.dump(best_metrics, f, indent=4)
            
        
        
        print(f"--- Training ---", flush=True)
        print(f"Train Total Loss     : {train_epoch_loss:.6f}", flush=True)
        print(f"Train per target loss: cp={train_epoch_per_target_loss[0]:.6f}, cf_x={train_epoch_per_target_loss[1]:.6f}, cf_y={train_epoch_per_target_loss[2]:.6f}, cf_z={train_epoch_per_target_loss[3]:.6f}")
        
        print(f"--- Validation ---", flush=True)
        print(f"Val Total Loss     : {val_epoch_loss:.6f}", flush=True)
        print(f"Val per target loss: cp={val_epoch_per_target_loss[0]:.6f}, cf_x={val_epoch_per_target_loss[1]:.6f}, cf_y={val_epoch_per_target_loss[2]:.6f}, cf_z={val_epoch_per_target_loss[3]:.6f}")
        print(flush=True)
        
        print(f"--- R2 Scores ---", flush=True)
        print(f"Train R² (Node)  : cp={r2_train['node_micro']['cp']:.3f}, cf_x={r2_train['node_micro']['cf_x']:.3f}, cf_y={r2_train['node_micro']['cf_y']:.3f}, cf_z={r2_train['node_micro']['cf_z']:.3f}")
        print(f"Val   R² (Node)  : cp={r2_val['node_micro']['cp']:.3f}, cf_x={r2_val['node_micro']['cf_x']:.3f}, cf_y={r2_val['node_micro']['cf_y']:.3f}, cf_z={r2_val['node_micro']['cf_z']:.3f}")
        
        
        # === Scalar losses ===
        history["train_total_loss"].append(to_float(train_epoch_loss))
        history["val_total_loss"].append(to_float(val_epoch_loss))
        
        # === MSE per target ===
        history["train_loss"]["cp"].append(to_float(train_epoch_per_target_loss[0]))
        history["train_loss"]["cf_x"].append(to_float(train_epoch_per_target_loss[1]))
        history["train_loss"]["cf_y"].append(to_float(train_epoch_per_target_loss[2]))
        history["train_loss"]["cf_z"].append(to_float(train_epoch_per_target_loss[3]))
        
        history["val_loss"]["cp"].append(to_float(val_epoch_per_target_loss[0]))
        history["val_loss"]["cf_x"].append(to_float(val_epoch_per_target_loss[1]))
        history["val_loss"]["cf_y"].append(to_float(val_epoch_per_target_loss[2]))
        history["val_loss"]["cf_z"].append(to_float(val_epoch_per_target_loss[3]))
        
        # === R2 per target ===
        history["train_r2"]["cp"].append(r2_train["node_micro"]["cp"])
        history["train_r2"]["cf_x"].append(r2_train["node_micro"]["cf_x"])
        history["train_r2"]["cf_y"].append(r2_train["node_micro"]["cf_y"])
        history["train_r2"]["cf_z"].append(r2_train["node_micro"]["cf_z"])

        history["val_r2"]["cp"].append(r2_val["node_micro"]["cp"])
        history["val_r2"]["cf_x"].append(r2_val["node_micro"]["cf_x"])
        history["val_r2"]["cf_y"].append(r2_val["node_micro"]["cf_y"])
        history["val_r2"]["cf_z"].append(r2_val["node_micro"]["cf_z"])
        
        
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
        train_target_losses=[history["train_loss"]["cp"], 
                                history["train_loss"]["cf_x"], 
                                history["train_loss"]["cf_y"], 
                                history["train_loss"]["cf_z"]],
        val_target_losses=[history["val_loss"]["cp"], 
                            history["val_loss"]["cf_x"], 
                            history["val_loss"]["cf_y"], 
                            history["val_loss"]["cf_z"]],
        target_names=["cp", "cf_x", "cf_y", "cf_z"],
        save_path=os.path.join(PLOT_PATH, "loss_history.png")
    )
    
    

    ################################## R2 ##################################
    plot_r2_scores(
        train_r2_scores=[history["train_r2"]["cp"], history["train_r2"]["cf_x"], history["train_r2"]["cf_y"], history["train_r2"]["cf_z"]],
        val_r2_scores=[history["val_r2"]["cp"], history["val_r2"]["cf_x"], history["val_r2"]["cf_y"], history["val_r2"]["cf_z"]],
        target_names=["cp", "cf_x", "cf_y", "cf_z"],
        save_path=os.path.join(PLOT_PATH, "nodal_target_R2.png")
    )
    
    ################################## PREDICTIONS VS TRUTH ##################################
    plot_predictions_vs_truth_inr(
        model=model,
        data_loader=train_loader,
        dataset_split_name='train',
        nodal_target_names=node_targets,
        global_target_names=global_targets,
        node_feature_scaler=node_feature_scaler, node_target_scaler=node_target_scaler,
        global_feature_scaler=global_feature_scaler,
        save_path=PLOT_PATH
    )
    
    plot_predictions_vs_truth_inr(
        model=model,
        data_loader=val_loader,
        dataset_split_name='val',
        nodal_target_names=node_targets,
        global_target_names=global_targets,
        node_feature_scaler=node_feature_scaler, node_target_scaler=node_target_scaler,
        global_feature_scaler=global_feature_scaler,
        save_path=PLOT_PATH
    )
    
    plot_predictions_vs_truth_inr(
        model=model,
        data_loader=test_loader,
        dataset_split_name='test',
        nodal_target_names=node_targets,
        global_target_names=global_targets,
        node_feature_scaler=node_feature_scaler, node_target_scaler=node_target_scaler,
        global_feature_scaler=global_feature_scaler,
        save_path=PLOT_PATH
    )
    
    
    
    
    # ################################## CL MAX HEATMAP ##################################
    # aoa_glob_feature_indices = {
    #     "AoA":             global_features.index("AoA"),
    #     "AoA_squared":     global_features.index("AoA_squared"),
    #     "sin_AoA":         global_features.index("sin_AoA"),
    #     "cos_AoA":         global_features.index("cos_AoA"),
    #     "sin_AoA_squared": global_features.index("sin_AoA_squared"),
    #     "cos_AoA_squared": global_features.index("cos_AoA_squared")
    # }
    
    # aoa_node_feature_indices = {
    #     "alpha_eff": node_features.index("alpha_eff"),
    #     "Un":        node_features.index("Un")
    # }
    
    
    
    # (aoa_true_all,
    #  cl_true_all,
    #  aoa_pred_all,
    #  cl_pred_all) = get_CLmax_inr(
    #      model=model,
    #      dataset=train_cloud_dataset,
    #      node_feature_scaler=node_feature_scaler,
    #      node_target_scaler=node_target_scaler,
    #      global_feature_scaler=global_feature_scaler,
    #      device=DEVICE,
    #      aoa_node_feature_indices=aoa_node_feature_indices,
    #      aoa_glob_feature_indices=aoa_glob_feature_indices,
    #      aoa_grid_deg=np.arange(0.0, 30.0, 1.0)
    #     )
    
    # plot_clmax_density_heatmap(
    #     aoa_true=aoa_true_all,
    #     cl_true=cl_true_all,
    #     aoa_pred=aoa_pred_all,
    #     cl_pred=cl_pred_all,
    #     save_dir=PLOT_PATH,
    #     fname="clmax_aoa_kde_train.png",
    #     xlim=(10., 32.),
    #     levels=15
    # )
    
    # (aoa_true_all,
    #  cl_true_all,
    #  aoa_pred_all,
    #  cl_pred_all) = get_CLmax_inr(
    #      model=model,
    #      dataset=val_cloud_dataset,
    #      node_feature_scaler=node_feature_scaler,
    #      node_target_scaler=node_target_scaler,
    #      global_feature_scaler=global_feature_scaler,
    #      device=DEVICE,
    #      aoa_node_feature_indices=aoa_node_feature_indices,
    #      aoa_glob_feature_indices=aoa_glob_feature_indices,
    #      aoa_grid_deg=np.arange(0.0, 30.0, 1.0)
    #     )
    
    # plot_clmax_density_heatmap(
    #     aoa_true=aoa_true_all,
    #     cl_true=cl_true_all,
    #     aoa_pred=aoa_pred_all,
    #     cl_pred=cl_pred_all,
    #     save_dir=PLOT_PATH,
    #     fname="clmax_aoa_kde_val.png",
    #     xlim=(10., 32.),
    #     levels=15
    # )
    
    
    # (aoa_true_all,
    #  cl_true_all,
    #  aoa_pred_all,
    #  cl_pred_all) = get_CLmax_inr(
    #      model=model,
    #      dataset=test_cloud_dataset,
    #      node_feature_scaler=node_feature_scaler,
    #      node_target_scaler=node_target_scaler,
    #      global_feature_scaler=global_feature_scaler,
    #      device=DEVICE,
    #      aoa_node_feature_indices=aoa_node_feature_indices,
    #      aoa_glob_feature_indices=aoa_glob_feature_indices,
    #      aoa_grid_deg=np.arange(0.0, 30.0, 1.0)
    #     )
    
    # plot_clmax_density_heatmap(
    #     aoa_true=aoa_true_all,
    #     cl_true=cl_true_all,
    #     aoa_pred=aoa_pred_all,
    #     cl_pred=cl_pred_all,
    #     save_dir=PLOT_PATH,
    #     fname="clmax_aoa_kde_test.png",
    #     xlim=(10., 32.),
    #     levels=15
    # )
     
     