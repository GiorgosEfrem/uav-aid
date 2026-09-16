import pandas as pd
import numpy as np
import time
import pickle
import json
import os
import sys

from sklearn.preprocessing import StandardScaler

import torch
from torch_geometric.loader import DataLoader

from gcn_dataset import WingGCNDataSet
from gcn_model import Wing_GCN_FiLM
from gcn_training_function import train_gcn

import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner, PatientPruner


# Get the current script's directory
script_running_path = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_running_path)

# Define the name of the common directory
common_directory_name = "src"

# Traverse upwards to locate the common directory
current_path = script_running_path
while common_directory_name not in os.path.basename(current_path):
    parent_path = os.path.dirname(current_path)
    if parent_path == current_path:  # Root directory reached
        raise RuntimeError(f"Common directory '{common_directory_name}' not found in the path.")
    current_path = parent_path

# Set the common directory path
common_directory = current_path
sys.path.append(common_directory)


from common_gnn_utils.gnn_utils import (set_seed, 
                                        init_r2_acc,
                                        finalize_r2)


def check_if_nans_exist_in(df):
    assert not df.isna().any().any(), f"NaNs in {df.name}!"




if __name__ == "__main__":
    
    SEED = 42
    set_seed(SEED)
    
    DEVICE ='cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {DEVICE}", flush=True)
    
    EPOCHS = 100
    NUM_WORKERS = 4 if torch.cuda.is_available() else 0
    USE_COLLOC = False
    COLLOC_AOA_OFFSET = (2., 4., 6., 8.)
    MAX_COLLOC_AOA = 30.0

    DATASETS_PATH = "/mnt/uavirc_a/groups/uavirc/Efrem/data/fraction_0.50"
    # DATASETS_PATH = "/home/e/egiorgosm/AeroGraph/data/fraction_0.50"
    # DATASETS_PATH = "C:\\Users\\User\\OneDrive\\Documents\\VScode Projects\\AeroGraph\\data\\fraction_0.05"
    BASE_PATH = "/mnt/uavirc_a/groups/uavirc/Efrem/data/fraction_0.50/models/gcn/opt"
    # BASE_PATH = "/home/e/egiorgosm/AeroGraph/data/fraction_0.50/models/gcn/opt"
    # BASE_PATH = "C:\\Users\\User\\OneDrive\\Documents\\VScode Projects\\AeroGraph\\data\\fraction_0.05\\models\\gcn\\opt"
    NEW_MODEL_FOLDER = f"gcn_v1_e150_lossNorm"
    
    if os.path.exists(BASE_PATH) == False:
        os.mkdir(BASE_PATH)
    
    MODEL_PATH = os.path.join(BASE_PATH, NEW_MODEL_FOLDER)
    if os.path.exists(MODEL_PATH) == False:
        os.mkdir(MODEL_PATH)
    
    ########################################### DATA LOADING ###########################################
    print("\n1. Loading datasets...", flush=True)
    train_aero_df = pd.read_csv(os.path.join(DATASETS_PATH, "train_aero_data_350.csv"))
    train_field_df = pd.read_csv(os.path.join(DATASETS_PATH, "train_field_data_350.csv"))
    
    val_aero_df = pd.read_csv(os.path.join(DATASETS_PATH, "val_aero_data_100.csv"))
    val_field_df = pd.read_csv(os.path.join(DATASETS_PATH, "val_field_data_100.csv"))
    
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
        'MAC', 'AR', 'Surface', 
        'AoA', 'AoA_squared', 'sin_AoA', 'cos_AoA', 'sin_AoA_squared', 'cos_AoA_squared',
        'Speed', 'ReynoldsNumber', 'ln_Re', 'MachNumber', 'q', 'CL_max_3D'
    ]
    global_targets = ['CL', 'CD', 'Cm_0']
    
    node_features = ['x_hat', 'y_hat', 'z_hat', 
                     'nx', 'ny', 'nz', 
                     'area_hat', 'Un', 'alpha_eff']
    node_targets = ['cp', 'cf_x', 'cf_y', 'cf_z']
    
    X_train_node, y_train_node = train_field_df[node_features], train_field_df[node_targets]
    X_val_node, y_val_node = val_field_df[node_features], val_field_df[node_targets]
    
    X_train_global, y_train_global = train_aero_df[global_features], train_aero_df[global_targets]
    X_val_global, y_val_global = val_aero_df[global_features], val_aero_df[global_targets]
    
    check_if_nans_exist_in(X_train_node)
    check_if_nans_exist_in(X_val_node)
    check_if_nans_exist_in(y_train_node)
    check_if_nans_exist_in(y_val_node)
    
    check_if_nans_exist_in(X_train_global)
    check_if_nans_exist_in(X_val_global)
    check_if_nans_exist_in(y_train_global)
    check_if_nans_exist_in(y_val_global)
    
    print("Done", flush=True)
    
    
    print("\nSaving feature and target list names in pkl files...", flush=True)
    node_features_path = os.path.join(MODEL_PATH, 'node_graph_features.pkl')
    with open(node_features_path, 'wb') as file:
        pickle.dump(node_features, file)
    
    node_targets_path = os.path.join(MODEL_PATH, 'node_graph_targets.pkl')
    with open(node_targets_path, 'wb') as file:
        pickle.dump(node_targets, file)
    
    global_features_path = os.path.join(MODEL_PATH, 'global_graph_features.pkl')
    with open(global_features_path, 'wb') as file:
        pickle.dump(global_features, file)
        
    global_targets_path = os.path.join(MODEL_PATH, 'global_graph_targets.pkl')
    with open(global_targets_path, 'wb') as file:
        pickle.dump(global_targets, file)
    print("Done", flush=True)
    
    
    
    
    ########################################### Clip extreme Cf outliers###########################################
    print("Train Max Cp:", np.abs(y_train_node['cp']).max())
    print("Val Max Cp:", np.abs(y_val_node['cp']).max())
    
    print("Train Max Cf_x:", np.abs(y_train_node['cf_x']).max())
    print("Val Max Cf_x:", np.abs(y_val_node['cf_x']).max())
    
    print("Train Max Cf_y:", np.abs(y_train_node['cf_y']).max())
    print("Val Max Cf_y:", np.abs(y_val_node['cf_y']).max())
    
    print("Train Max Cf_z:", np.abs(y_train_node['cf_z']).max())
    print("Val Max Cf_z:", np.abs(y_val_node['cf_z']).max())
    
    print("Clipping extreme CFD outliers in nodal targets...")
    for col in ['cp', 'cf_x', 'cf_y', 'cf_z']:
        # Find the 99.9th percentile of the absolute values to use as a safe physical limit
        limit = np.percentile(np.abs(y_train_node[col]), 99.9)
        
        # Clip train, val, and test sets to this limit
        y_train_node[col] = np.clip(y_train_node[col], -limit, limit)
        y_val_node[col]   = np.clip(y_val_node[col], -limit, limit)
        
        print(f"  Clipped {col} to +/- {limit:.4f}")
    
    
    
    
    ########################################### FEATURE - TARGET SCALING ###########################################
    print("\n3. Scaling features and targets...", flush=True)
    #### Nodals ####
    node_feature_scaler = StandardScaler()
    X_train_node_scaled = node_feature_scaler.fit_transform(X_train_node)
    X_val_node_scaled   = node_feature_scaler.transform(X_val_node)
    
    node_target_scaler  = StandardScaler()
    y_train_node_scaled = node_target_scaler.fit_transform(y_train_node)
    y_val_node_scaled   = node_target_scaler.transform(y_val_node)
    
    #### Globals ####
    global_feature_scaler = StandardScaler()
    X_train_global_scaled = global_feature_scaler.fit_transform(X_train_global)
    X_val_global_scaled   = global_feature_scaler.transform(X_val_global)
    # No need to scale global targets
    print("Done", flush=True)
    
    
    print("\nSaving scalers for latter use...", flush=True)
    node_feature_scaler_path = os.path.join(MODEL_PATH, 'node_feature_scaler.pth')
    torch.save(node_feature_scaler, node_feature_scaler_path)
    
    node_target_scaler_path = os.path.join(MODEL_PATH, 'node_target_scaler.pth')
    torch.save(node_target_scaler, node_target_scaler_path)
    
    global_feature_scaler_path = os.path.join(MODEL_PATH, 'global_feature_scaler.pth')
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
    print("\n4. Build feature/target tensors on DEVICE...", flush=True)
    #### Node-level ####
    X_train_node_tensor = torch.tensor(X_train_node_scaled, dtype=torch.float32, device=DEVICE)
    y_train_node_tensor = torch.tensor(y_train_node_scaled, dtype=torch.float32, device=DEVICE)
    
    X_val_node_tensor   = torch.tensor(X_val_node_scaled, dtype=torch.float32, device=DEVICE)
    y_val_node_tensor   = torch.tensor(y_val_node_scaled, dtype=torch.float32, device=DEVICE)
    
    #### Globals ####
    X_train_global_tensor = torch.tensor(X_train_global_scaled, dtype=torch.float32, device=DEVICE)
    y_train_global_tensor = torch.tensor(y_train_global.to_numpy(), dtype=torch.float32, device=DEVICE)
    
    X_val_global_tensor   = torch.tensor(X_val_global_scaled, dtype=torch.float32, device=DEVICE)
    y_val_global_tensor   = torch.tensor(y_val_global.to_numpy(), dtype=torch.float32, device=DEVICE)
    print("Done", flush=True)
    
    
    
    ########################################### BUILD TORCH DATASETS ###########################################
    print("\n5. Building Torch datasets...", flush=True)
    dataset_timer = time.time()
    train_graph_dataset = WingGCNDataSet(
        df_fields=train_field_df,
        df_aero=train_aero_df,
        X_node_tensor=X_train_node_tensor, y_node_tensor=y_train_node_tensor,
        X_global_tensor=X_train_global_tensor, y_global_tensor=y_train_global_tensor,
        node_features=node_features, node_targets=node_targets,
        global_features=global_features, global_targets=global_targets,
    ).to(DEVICE)
    
    val_graph_dataset = WingGCNDataSet(
        df_fields=val_field_df,
        df_aero=val_aero_df,
        X_node_tensor=X_val_node_tensor, y_node_tensor=y_val_node_tensor,
        X_global_tensor=X_val_global_tensor, y_global_tensor=y_val_global_tensor,
        node_features=node_features, node_targets=node_targets,
        global_features=global_features, global_targets=global_targets,
    ).to(DEVICE)
    
    time_taken_to_create_datasets = time.time() - dataset_timer
    print(f"[TIMER] Time taken to create dataloaders: {time_taken_to_create_datasets:.2f} sec", flush=True)
    print("Done", flush=True)



    ################################## OPTUNA OBJECTIVE ##################################
    def objective(trial,
                  node_features=node_features, node_targets=node_targets,
                  global_features=global_features, global_targets=global_targets,
                  train_dataset=train_graph_dataset, val_dataset=val_graph_dataset
                  ):
        
        #### OPTIMIZATION CONSTANTS ####
        loss_mode = None
        loss_kappa = 0.0
        LAMBDAS_GLOBAL = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device=DEVICE)
        LAMBDAS_NODAL = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=DEVICE)
        LAMBDA_CL_SOFT = 0.0
        
        #### OPTIMIZATION PARAMETERS ####
        # Coordinate Gauss-Fourier encoding
        node_encoder_num_layers = trial.suggest_int("node_enncoder_layers", 1, 3)
        node_encoder_dims = [trial.suggest_int(f"node_encoder_dim_{i}", 32, 320)
                             for i in range(node_encoder_num_layers)]
        
        global_encoder_num_layers = trial.suggest_int("global_enncoder_layers", 1, 3)
        global_encoder_dims = [trial.suggest_int(f"global_encoder_dim_{i}", 32, 320)
                               for i in range(global_encoder_num_layers)]
        
        gnn_depth = trial.suggest_int("gnn_depth", 2, 7)
        dropout_rate = trial.suggest_float("dropout_rate", 0.05, 0.3)

        node_decoder_num_layers = trial.suggest_int("node_decoder_layers", 1, 3)
        node_decoder_dims = [trial.suggest_int(f"node_decoder_dim_{i}", 32, 320)
                             for i in range(node_decoder_num_layers)]
        
        # Adam stuff
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 8e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 7e-4, log=True)
        batch_size = trial.suggest_categorical("batch_size", [50, 100, 150, 200])
        

        ########################################### BUILD DATALOADERS ###########################################
        print("\n6. Creating cloud dataloaders...", flush=True)
        train_loader = DataLoader(train_dataset, 
                                batch_size=batch_size,
                                shuffle=True)
        val_loader = DataLoader(val_dataset,
                                batch_size=batch_size,
                                shuffle=False)
        print("Done", flush=True)
        
        
        ################################## INITIALIZE THE MODEL ##################################    
        print("\n7. Initializing the model, optimizer and scheduler...", flush=True)
        model = Wing_GCN_FiLM(
            node_feature_dim=len(node_features), node_target_dim=len(node_targets),
            global_feature_dim=len(global_features),
            
            node_encoder_dims=node_encoder_dims,
            global_encoder_dims=global_encoder_dims,
            
            gnn_depth=gnn_depth,
            dropout_rate=dropout_rate,
            
            node_decoder_dims=node_decoder_dims,
        ).to(DEVICE)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
        print("Done", flush=True)


        ################################## TRAIN THE MODEL ##################################
        train_time_start = time.time()
        print("\nTraining the model....", flush=True)
        
        best_metrics = {
            "train_loss": None,
            "mse_train_cp": None, 
            "mse_train_cf_x": None,
            "mse_train_cf_y": None,
            "mse_train_cf_z": None,  
            "mse_train_CL": None,
            "mse_train_CD": None,
            "mse_train_CM": None,
            
            "val_loss": None,
            "mse_val_cf_x": None,
            "mse_val_cf_y": None,
            "mse_val_cf_z": None,
            "mse_val_CL": None,
            "mse_val_CD": None,
            "mse_val_CM": None,
            
            "r2_train_cp": None, 
            "r2_train_cf_x": None,
            "r2_train_cf_y": None,
            "r2_train_cf_z": None,  
            "r2_train_CL": None,
            "r2_train_CD": None,
            "r2_train_CM": None,
            
            "r2_val_cf_x": None,
            "r2_val_cf_y": None,
            "r2_val_cf_z": None,
            "r2_val_CL": None,
            "r2_val_CD": None,
            "r2_val_CM": None,
            }
        
        best_val_loss = float('inf')
        
        cl_max_3D_feat_idx = global_features.index("CL_max_3D")

        for epoch in range(1, EPOCHS + 1):
            
            epoch_start_time = time.time()
            print(f"\n=== Epoch {epoch}/{EPOCHS} ===", flush=True)
            
            # Initialize r2 accumulators
            train_r2_acc = init_r2_acc(DEVICE, 
                                    n_global=len(global_targets),
                                    n_nodal=len(node_targets))
            val_r2_acc = init_r2_acc(DEVICE,
                                    n_global=len(global_targets),
                                    n_nodal=len(node_targets))
            
            # === TRAIN ===
            with torch.enable_grad():
                model.train()
                
                (train_epoch_loss,
                train_epoch_node_data_loss, 
                train_epoch_global_data_loss,  
                train_epoch_soft_cl_loss,
                train_epoch_per_nodal_target_loss,
                train_epoch_per_global_target_loss) = train_gcn(
                    model=model,
                    dataloader=train_loader,
                    optimizer=optimizer,
                    scheduler=None,
                    device= DEVICE,
                    is_training_enabled=True,
                    lambdas_nodal=LAMBDAS_NODAL, lambdas_global=LAMBDAS_GLOBAL, lambda_cl_soft=LAMBDA_CL_SOFT,
                    loss_mode=loss_mode,
                    loss_kappa=loss_kappa,
                    x_node_mean=x_node_mean, x_node_std=x_node_std,
                    y_node_mean=y_node_mean, y_node_std=y_node_std,
                    x_global_mean=x_global_mean, x_global_std=x_global_std,
                    cl_max_3D_feat_idx=cl_max_3D_feat_idx,
                    collect_metrics=True,
                    r2_acc=train_r2_acc
                    )
            
            
            # === VALIDATION ===
            model.eval()
            with torch.no_grad():
                (val_epoch_loss,
                val_epoch_node_data_loss, 
                val_epoch_global_data_loss,  
                val_epoch_soft_cl_loss,
                val_epoch_per_nodal_target_loss,
                val_epoch_per_global_target_loss) = train_gcn(
                    model=model,
                    dataloader=val_loader,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    device= DEVICE,
                    is_training_enabled=False,
                    lambdas_nodal=LAMBDAS_NODAL, lambdas_global=LAMBDAS_GLOBAL, lambda_cl_soft=LAMBDA_CL_SOFT,
                    loss_mode=loss_mode,
                    loss_kappa=loss_kappa,
                    x_node_mean=x_node_mean, x_node_std=x_node_std,
                    y_node_mean=y_node_mean, y_node_std=y_node_std,
                    x_global_mean=x_global_mean, x_global_std=x_global_std,
                    cl_max_3D_feat_idx=cl_max_3D_feat_idx,
                    collect_metrics=True,
                    r2_acc=val_r2_acc
                    )
            
            
            # Finalize R2 per epoch
            r2_train = finalize_r2(train_r2_acc)
            r2_val = finalize_r2(val_r2_acc)
            
            print(f"--- Training ---", flush=True)
            print(f"Train Total Loss       : {train_epoch_loss:.6f}", flush=True)
            print(f"Train Node Data Loss   : {train_epoch_node_data_loss:.6f}", flush=True)
            print(f"Train Soft CL Loss     : {train_epoch_soft_cl_loss:.6f}", flush=True)
            print(f"Train Global Data Loss : {train_epoch_global_data_loss:.6f}", flush=True)
            
            print(f"--- Validation ---", flush=True)
            print(f"Val Total Loss       : {val_epoch_loss:.6f}", flush=True)
            print(f"Val Node Data Loss   : {val_epoch_node_data_loss:.6f}", flush=True)
            print(f"Val Soft CL Loss     : {val_epoch_soft_cl_loss:.6f}", flush=True)
            print(f"Val Global Data Loss : {val_epoch_global_data_loss:.6f}", flush=True)
            
            print(f"--- R2 Scores ---", flush=True)
            print(f"Train R² (Node)  : cp={r2_train['node_micro']['cp']:.3f}, cf_x={r2_train['node_micro']['cf_x']:.3f}, cf_y={r2_train['node_micro']['cf_y']:.3f}, cf_z={r2_train['node_micro']['cf_z']:.3f}", flush=True)
            print(f"Train R² (Global): CL={r2_train['global']['CL']:.3f}, CD={r2_train['global']['CD']:.3f}, CM={r2_train['global']['CM']:.3f}", flush=True)
            print(f"Val   R² (Node)  : cp={r2_val['node_micro']['cp']:.3f}, cf_x={r2_val['node_micro']['cf_x']:.3f}, cf_y={r2_val['node_micro']['cf_y']:.3f}, cf_z={r2_val['node_micro']['cf_z']:.3f}", flush=True)
            print(f"Val   R² (Global): CL={r2_val['global']['CL']:.3f}, CD={r2_val['global']['CD']:.3f}, CM={r2_val['global']['CM']:.3f}", flush=True)
            
            # Report to Optuna
            trial.report(val_epoch_loss, step=epoch-1)
            
            if trial.should_prune():
                trial.set_user_attr("pruned_epoch", epoch)
                raise optuna.TrialPruned()
            
            if val_epoch_loss < best_val_loss:
                best_val_loss = val_epoch_loss
                best_epoch = epoch
                
                # Save best model state_dict
                best_model_path = os.path.join(MODEL_PATH, 'best_gcn_model.pth')
                torch.save(model.state_dict(), best_model_path)
                trial.set_user_attr("model_path", best_model_path)
                
                # Save best metrics at that point
                best_metrics["train_loss"] = train_epoch_loss                
                best_metrics["mse_train_CL"] = train_epoch_per_global_target_loss[0]
                best_metrics["mse_train_CD"] = train_epoch_per_global_target_loss[1]
                best_metrics["mse_train_CM"] = train_epoch_per_global_target_loss[2]
                best_metrics["mse_train_cp"]  =  train_epoch_per_nodal_target_loss[0]
                best_metrics["mse_train_cf_x"] = train_epoch_per_nodal_target_loss[1]
                best_metrics["mse_train_cf_y"] = train_epoch_per_nodal_target_loss[2]
                best_metrics["mse_train_cf_z"] = train_epoch_per_nodal_target_loss[3]
                
                best_metrics["r2_train_CL"] = r2_train['global']['CL']
                best_metrics["r2_train_CD"] = r2_train['global']['CD']
                best_metrics["r2_train_CM"] = r2_train['global']['CM']
                best_metrics["r2_train_cp"]  = r2_train['node_micro']['cp']
                best_metrics["r2_train_cf_x"] = r2_train['node_micro']['cf_x']
                best_metrics["r2_train_cf_y"] = r2_train['node_micro']['cf_y']
                best_metrics["r2_train_cf_z"] = r2_train['node_micro']['cf_z']
                
                
                
                best_metrics["val_loss"] = val_epoch_loss
                best_metrics["mse_val_CL"] = val_epoch_per_global_target_loss[0]
                best_metrics["mse_val_CD"] = val_epoch_per_global_target_loss[1]
                best_metrics["mse_val_CM"] = val_epoch_per_global_target_loss[2]
                best_metrics["mse_val_cp"]  =  val_epoch_per_nodal_target_loss[0]
                best_metrics["mse_val_cf_x"] = val_epoch_per_nodal_target_loss[1]
                best_metrics["mse_val_cf_y"] = val_epoch_per_nodal_target_loss[2]
                best_metrics["mse_val_cf_z"] = val_epoch_per_nodal_target_loss[3]
                
                best_metrics["r2_val_CL"] = r2_val['global']['CL']
                best_metrics["r2_val_CD"] = r2_val['global']['CD']
                best_metrics["r2_val_CM"] = r2_val['global']['CM']
                best_metrics["r2_val_cp"]  = r2_val['node_micro']['cp']
                best_metrics["r2_val_cf_x"] = r2_val['node_micro']['cf_x']
                best_metrics["r2_val_cf_y"] = r2_val['node_micro']['cf_y']
                best_metrics["r2_val_cf_z"] = r2_val['node_micro']['cf_z']
                
                best_epoch = epoch
                
            epoch_time_taken = time.time() - epoch_start_time
            print(f"Time to execute epoch: {epoch_time_taken:.2f} sec", flush=True)
            
        print("\nTraining complete!", flush=True)
        print(f"\n[TIMER] Training took: {time.time() - train_time_start:.2f} sec", flush=True)
        
        trial.set_user_attr("train_loss", float(best_metrics["train_loss"]))
        trial.set_user_attr("mse_train_CL", float(best_metrics["mse_train_CL"]))
        trial.set_user_attr("mse_train_CD", float(best_metrics["mse_train_CD"]))
        trial.set_user_attr("mse_train_CM", float(best_metrics["mse_train_CM"]))
        trial.set_user_attr("mse_train_cp",  float(best_metrics["mse_train_cp"]))
        trial.set_user_attr("mse_train_cf_x", float(best_metrics["mse_train_cf_x"]))
        trial.set_user_attr("mse_train_cf_y", float(best_metrics["mse_train_cf_y"]))
        trial.set_user_attr("mse_train_cf_z", float(best_metrics["mse_train_cf_z"]))
        
        trial.set_user_attr("r2_train_CL", float(best_metrics["r2_train_CL"]))
        trial.set_user_attr("r2_train_CD", float(best_metrics["r2_train_CD"]))
        trial.set_user_attr("r2_train_CM", float(best_metrics["r2_train_CM"]))
        trial.set_user_attr("r2_train_cp",  float(best_metrics["r2_train_cp"]))
        trial.set_user_attr("r2_train_cf_x", float(best_metrics["r2_train_cf_x"]))
        trial.set_user_attr("r2_train_cf_y", float(best_metrics["r2_train_cf_y"]))
        trial.set_user_attr("r2_train_cf_z", float(best_metrics["r2_train_cf_z"]))

        
        
        trial.set_user_attr("val_loss", float(best_metrics["val_loss"]))
        trial.set_user_attr("mse_val_CL", float(best_metrics["mse_val_CL"]))
        trial.set_user_attr("mse_val_CD", float(best_metrics["mse_val_CD"]))
        trial.set_user_attr("mse_val_CM", float(best_metrics["mse_val_CM"]))
        trial.set_user_attr("mse_val_cp",  float(best_metrics["mse_val_cp"]))
        trial.set_user_attr("mse_val_cf_x", float(best_metrics["mse_val_cf_x"]))
        trial.set_user_attr("mse_val_cf_y", float(best_metrics["mse_val_cf_y"]))
        trial.set_user_attr("mse_val_cf_z", float(best_metrics["mse_val_cf_z"]))
        
        trial.set_user_attr("r2_val_CL", float(best_metrics["r2_val_CL"]))
        trial.set_user_attr("r2_val_CD", float(best_metrics["r2_val_CD"]))
        trial.set_user_attr("r2_val_CM", float(best_metrics["r2_val_CM"]))
        trial.set_user_attr("r2_val_cp",  float(best_metrics["r2_val_cp"]))
        trial.set_user_attr("r2_val_cf_x", float(best_metrics["r2_val_cf_x"]))
        trial.set_user_attr("r2_val_cf_y", float(best_metrics["r2_val_cf_y"]))
        trial.set_user_attr("r2_val_cf_z", float(best_metrics["r2_val_cf_z"]))
        
        trial.set_user_attr("best_epoch", best_epoch)
        
        return best_val_loss
    
    
    
    
    
    
    
    
    ################################## OPTUNA OPTIMIZATION ##################################
    storage_path = os.path.join('sqlite:///' + MODEL_PATH, 'optuna_gcn_study.db')
    study_name = NEW_MODEL_FOLDER
    
    os.environ.setdefault("OPTUNA_SQLITE_JOURNAL_MODE", "WAL")
    os.environ.setdefault("OPTUNA_SQLITE_BUSY_TIMEOUT",  "30000")
    
    TOTAL_TARGET_TRIALS = 750
    EXPLORATION_TRIALS = 500
    
    
    sampler = TPESampler(
        n_startup_trials=EXPLORATION_TRIALS, 
        multivariate=True,
        group=True)  # Explore more
    
    base_pruner = MedianPruner(
        n_startup_trials=EXPLORATION_TRIALS,
        n_warmup_steps=15,   # Do not prune before epoch 15
        interval_steps=5,   # Check every 5 epochs
        n_min_trials=10,   # require enough peer trials at that step
    )
    
    pruner = PatientPruner(
        wrapped_pruner=base_pruner,
        patience=5,
        min_delta=1e-4,
    )
    
    try:
        # If it already exists, load and resume
        study = optuna.load_study(study_name=study_name, 
                                  storage=storage_path,
                                  sampler=sampler,
                                  pruner=pruner
                                  )
        print(f"[Resume] Loaded existing study '{study_name}' with {len(study.trials)} trials.")
    except KeyError:
        # Otherwise create it (and allow future reuse)
        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
            pruner=pruner,
            study_name=study_name,
            storage=storage_path,
            load_if_exists=True,   # <- important
        )
        print(f"[New] Created study '{study_name}'.")
    
    
    
    remaining = max(0, TOTAL_TARGET_TRIALS - len(study.trials))
    print(f"Running {remaining} more trials (target {TOTAL_TARGET_TRIALS}).")

    study.optimize(
        objective,
        n_trials=remaining,
        catch=(RuntimeError, torch.cuda.OutOfMemoryError),
    )

    print("Best_Trial:")
    print(study.best_trial.params)
    
    
    best_params_path = os.path.join(MODEL_PATH, 'best_hyperparameters_gcn.json')
    with open(best_params_path, 'w') as f:
        json.dump(study.best_trial.params, f, indent=4)
    
    
    # Create a DataFrame from trial results
    records = []
    for trial in study.trials:
        row = trial.params.copy()  # hyperparameters
        row.update(trial.user_attrs)  # losses and R² values
        row["trial_number"] = trial.number
        row["value"] = trial.value  # objective value (val_loss)
        records.append(row)

    df = pd.DataFrame(records)
    
    # Save to CSV
    df.to_csv(os.path.join(MODEL_PATH, 'optuna_gcn_results.csv'), index=False)
    print("Saved Optuna results")


