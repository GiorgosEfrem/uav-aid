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

from gcn_model import Wing_GCN_vanilla
from gcn_dataset import WingGCNDataSet
from gcn_training_function import train_gcn

from ml_tasks.common_utils import (set_seed,
                                   init_r2_acc,
                                   finalize_r2)

import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner, PatientPruner




SEED = 42
set_seed(SEED)

DEVICE ='cuda' if torch.cuda.is_available() else 'cpu'
print(f"\nUsing device: {DEVICE}", flush=True)

NUM_WORKERS = 4 if torch.cuda.is_available() else 0
EPOCHS = 80

MODEL_FOLDER_PATH = Path("ml_tasks/inr/model_files/optimization")
if MODEL_FOLDER_PATH is not None:
    os.makedirs(MODEL_FOLDER_PATH, exist_ok=True)
    
DATASETS_PATH = Path("ml_tasks/inr/model_files/data_splits")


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
node_features = ['x_hat', 'y_hat', 'z_hat', 
                'nx', 'ny', 'nz', 
                'area_hat', 'Un', 'alpha_eff']

node_targets = ['cp', 'cf_x', 'cf_y', 'cf_z']

global_features = [
    'b_1', 'b_2', 
    'c_1', 'c_2', 'c_3', 
    'sweep_1', 'sweep_2', 
    'twist_1', 'twist_2', 
    'dihedral_1', 'dihedral_2', 
    'MAC', 'AR', 'RefSurface', 
    'AoA', 'AoA_squared', 'sin_AoA', 'cos_AoA', 'sin_AoA_squared', 'cos_AoA_squared',
    'Velocity', 'Re', 'ln_Re', 'Ma', 'q',
    'lv_11', 'lv_12', 'lv_13', 'lv_14', 'lv_15', 'lv_16', 'lv_17', 'lv_18', 
    'lv_21', 'lv_22', 'lv_23', 'lv_24', 'lv_25', 'lv_26', 'lv_27', 'lv_28',
    'lv_31', 'lv_32', 'lv_33', 'lv_34', 'lv_35', 'lv_36', 'lv_37', 'lv_38'
]

global_targets = ['CL', 'CD', 'Cm_0']


X_train_node, y_train_node = train_field_df[node_features], train_field_df[node_targets]
X_val_node, y_val_node = val_field_df[node_features], val_field_df[node_targets]

X_train_global, y_train_global = train_aero_df[global_features], train_aero_df[global_targets]
X_val_global, y_val_global = val_aero_df[global_features], val_aero_df[global_targets]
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
print("\n4. Clipping extreme CFD outliers in node targets...")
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
    
    print(f"Clipped {col} to +/- {limit:.4f}")
print("Done", flush=True)




########################################### FEATURE - TARGET SCALING ###########################################
print("\n5. Scaling features and targets...", flush=True)
# nodes
node_feature_scaler = StandardScaler()
X_train_node_scaled = node_feature_scaler.fit_transform(X_train_node)
X_val_node_scaled   = node_feature_scaler.transform(X_val_node)

node_target_scaler  = StandardScaler()
y_train_node_scaled = node_target_scaler.fit_transform(y_train_node)
y_val_node_scaled   = node_target_scaler.transform(y_val_node)

# Globals
global_feature_scaler = StandardScaler()
X_train_global_scaled = global_feature_scaler.fit_transform(X_train_global)
X_val_global_scaled   = global_feature_scaler.transform(X_val_global)
# No need to scale global targets
print("Done", flush=True)


print("\n6. Saving scalers for latter use...", flush=True)
node_feature_scaler_path = os.path.join(MODEL_FOLDER_PATH, 'node_feature_scaler.pth')
torch.save(node_feature_scaler, node_feature_scaler_path)

node_target_scaler_path = os.path.join(MODEL_FOLDER_PATH, 'node_target_scaler.pth')
torch.save(node_target_scaler, node_target_scaler_path)

global_feature_scaler_path = os.path.join(MODEL_FOLDER_PATH, 'global_feature_scaler.pth')
torch.save(global_feature_scaler, global_feature_scaler_path)
print("Done", flush=True)




########################################### BUILD TENSORS ###########################################
print("\n7. Build feature/target tensors on DEVICE...", flush=True)
# Node-level
X_train_node_tensor = torch.tensor(X_train_node_scaled, dtype=torch.float32)
X_val_node_tensor   = torch.tensor(X_val_node_scaled, dtype=torch.float32)

y_train_node_tensor = torch.tensor(y_train_node_scaled, dtype=torch.float32)
y_val_node_tensor   = torch.tensor(y_val_node_scaled, dtype=torch.float32)

# Globals
X_train_global_tensor = torch.tensor(X_train_global_scaled, dtype=torch.float32)
X_val_global_tensor   = torch.tensor(X_val_global_scaled, dtype=torch.float32)

y_train_global_tensor = torch.tensor(y_train_global.to_numpy(), dtype=torch.float32)
y_val_global_tensor   = torch.tensor(y_val_global.to_numpy(), dtype=torch.float32)
print("Done", flush=True)



########################################### BUILD TORCH DATASETS ###########################################
print("\n8. Building Torch datasets...", flush=True)
dataset_timer = time.time()
train_dataset = WingGCNDataSet(
    df_fields=train_field_df, df_aero=train_aero_df,
    X_node_tensor=X_train_node_tensor, y_node_tensor=y_train_node_tensor,
    X_global_tensor=X_train_global_tensor, y_global_tensor=y_train_global_tensor,
    node_features=node_features, node_targets=node_targets,
    global_features=global_features, global_targets=global_targets
)

val_dataset = WingGCNDataSet(
    df_fields=val_field_df, df_aero=val_aero_df,
    X_node_tensor=X_val_node_tensor, y_node_tensor=y_val_node_tensor,
    X_global_tensor=X_val_global_tensor, y_global_tensor=y_val_global_tensor,
    node_features=node_features, node_targets=node_targets,
    global_features=global_features, global_targets=global_targets
)
time_taken_to_create_datasets = time.time() - dataset_timer
print(f"[TIMER] Time taken to create dataloaders: {time_taken_to_create_datasets:.2f} sec", flush=True)
print("Done", flush=True)




################################## OPTUNA OBJECTIVE ##################################
def objective(
    trial,
    node_features=node_features, node_targets=node_targets,
    global_features=global_features, global_targets=global_targets,
    train_dataset=train_dataset, val_dataset=val_dataset):
        
        #### OPTIMIZATION CONSTANTS ####
        LAMBDAS_NODE = torch.tensor([1.0, 1.0, 1.0, 1.0], 
                                    dtype=torch.float32)
        
        #### OPTIMIZATION PARAMETERS ####
        encoder_num_layers = trial.suggest_int("encoder_layers", 1, 3)
        encoder_dims = [trial.suggest_int(f"encoder_dim_{i}", 32, 320)
                        for i in range(encoder_num_layers)]
        
        gnn_depth = trial.suggest_int("gnn_depth", 2, 7)
        dropout_rate = trial.suggest_float("dropout_rate", 0.05, 0.3)
        
        decoder_num_layers = trial.suggest_int("decoder_layers", 1, 3)
        decoder_dims = [trial.suggest_int(f"decoder_dim_{i}", 32, 320)
                        for i in range(decoder_num_layers)]
        
        #### ADAM PARAMETERS ####
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 8e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 7e-4, log=True)
        batch_size = trial.suggest_categorical("batch_size", [50, 100, 150, 200])
        
        #### SCHEDULER PARAMETERS ####
        scheduler_factor = trial.suggest_float("scheduler_factor", 0.1, 0.8)
        
        ########################################### BUILD DATALOADERS ###########################################
        print("\n6. Creating cloud dataloaders...", flush=True)
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size,
            shuffle=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False
        )
        print("Done", flush=True)
        
        
        ################################## INITIALIZE THE MODEL ##################################    
        print("\n7. Initializing the model, optimizer and scheduler...", flush=True)
        model = Wing_GCN_vanilla(
            node_feature_dim=len(node_features), 
            node_target_dim=len(node_targets),
            global_feature_dim=len(global_features),
            encoder_dims=encoder_dims,
            gnn_depth=gnn_depth,
            dropout_rate=dropout_rate,
            decoder_dims=decoder_dims,
        ).to(DEVICE)
        
        optimizer = torch.optim.Adam(
            model.parameters(), 
            lr=learning_rate, 
            weight_decay=weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            factor=scheduler_factor, 
            patience=5
        )
        print("Done", flush=True)
        
        
        ################################## TRAIN THE MODEL ##################################
        train_time_start = time.time()
        print("\nTraining the model....", flush=True)
        
        best_metrics = {
            "epoch": None,
            
            "train_total_loss": None,
            "train_loss_cp": None, 
            "train_loss_cf_x": None,
            "train_loss_cf_y": None,
            "train_loss_cf_z": None,  
            
            "val_total_loss": None,
            "val_loss_cp": None, 
            "val_loss_cf_x": None,
            "val_loss_cf_y": None,
            "val_loss_cf_z": None,
            
            "train_r2_cp": None, 
            "train_r2_cf_x": None,
            "train_r2_cf_y": None,
            "train_r2_cf_z": None,  
            
            "val_r2_cp": None, 
            "val_r2_cf_x": None,
            "val_r2_cf_y": None,
            "val_r2_cf_z": None,
        }
        
        best_val_loss = float('inf')
        for epoch in range(1, EPOCHS + 1):
            
            epoch_start_time = time.time()
            print(f"\n=== Epoch {epoch}/{EPOCHS} ===", flush=True)
            
            # Initialize r2 accumulators
            train_r2_acc = init_r2_acc(
                DEVICE, 
                n_node=len(node_targets),
                n_global=None
            )
            val_r2_acc = init_r2_acc(
                DEVICE,
                n_node=len(node_targets),
                n_global=None
            )
                                    
            
            # === TRAIN ===
            with torch.enable_grad():
                model.train()
                (train_epoch_loss,
                 train_epoch_per_target_loss) = train_gcn(
                     model=model,
                     dataloader=train_loader,
                     optimizer=optimizer,
                     scheduler=None,
                     device= DEVICE,
                     is_training_enabled=True,
                     lambdas=LAMBDAS_NODE,
                     collect_metrics=True,
                     r2_acc=train_r2_acc
                )
            
            # === VALIDATION ===
            with torch.no_grad():
                model.eval()
                (val_epoch_loss,
                 val_epoch_per_target_loss) = train_gcn(
                    model=model,
                    dataloader=val_loader,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    device=DEVICE,
                    is_training_enabled=False,
                    lambdas=LAMBDAS_NODE,
                    collect_metrics=True,
                    r2_acc=val_r2_acc
                )
            
            # Finalize R2 per epoch
            r2_train = finalize_r2(train_r2_acc)
            r2_val = finalize_r2(val_r2_acc)
            
        
        print(f"--- Training ---", flush=True)
        print(f"Train Total Loss       : {train_epoch_loss:.6f}", flush=True)
        print(f"Train per target loss: cp={train_epoch_per_target_loss[0]:.6f}, cf_x={train_epoch_per_target_loss[1]:.6f}, cf_y={train_epoch_per_target_loss[2]:.6f}, cf_z={train_epoch_per_target_loss[3]:.6f}")
        
        print(f"--- Validation ---", flush=True)
        print(f"Val Total Loss       : {val_epoch_loss:.6f}", flush=True)
        print(f"Val per target loss: cp={val_epoch_per_target_loss[0]:.6f}, cf_x={val_epoch_per_target_loss[1]:.6f}, cf_y={val_epoch_per_target_loss[2]:.6f}, cf_z={val_epoch_per_target_loss[3]:.6f}")
        
        print(f"--- R2 Scores ---", flush=True)
        print(f"Train R² (Node)  : cp={r2_train['node_micro']['cp']:.3f}, cf_x={r2_train['node_micro']['cf_x']:.3f}, cf_y={r2_train['node_micro']['cf_y']:.3f}, cf_z={r2_train['node_micro']['cf_z']:.3f}", flush=True)
        print(f"Val   R² (Node)  : cp={r2_val['node_micro']['cp']:.3f}, cf_x={r2_val['node_micro']['cf_x']:.3f}, cf_y={r2_val['node_micro']['cf_y']:.3f}, cf_z={r2_val['node_micro']['cf_z']:.3f}", flush=True)
        
        
        # Report to Optuna
        trial.report(val_epoch_loss, step=epoch-1)
        
        if trial.should_prune():
            trial.set_user_attr("pruned_epoch", epoch)
            raise optuna.TrialPruned()
        
        if val_epoch_loss < best_val_loss:
            best_val_loss = val_epoch_loss
            best_epoch = epoch
            
            # Save best model state_dict
            optimal_model_path = os.path.join(MODEL_FOLDER_PATH, 'optimal_inr_model.pth')
            torch.save(model.state_dict(), optimal_model_path)
            
            # Save best metrics at that point
            best_metrics["train_total_loss"] = train_epoch_loss                
            best_metrics["train_loss_cp"]   = train_epoch_per_target_loss[0]
            best_metrics["train_loss_cf_x"] = train_epoch_per_target_loss[1]
            best_metrics["train_loss_cf_y"] = train_epoch_per_target_loss[2]
            best_metrics["train_loss_cf_z"] = train_epoch_per_target_loss[3]
            
            best_metrics["train_r2_cp"]  = r2_train['node_micro']['cp']
            best_metrics["train_r2_cf_x"] = r2_train['node_micro']['cf_x']
            best_metrics["train_r2_cf_y"] = r2_train['node_micro']['cf_y']
            best_metrics["train_r2_cf_z"] = r2_train['node_micro']['cf_z']
            
            best_metrics["val_total_loss"] = val_epoch_loss
            best_metrics["val_loss_cp"]   = val_epoch_per_target_loss[0]
            best_metrics["val_loss_cf_x"] = val_epoch_per_target_loss[1]
            best_metrics["val_loss_cf_y"] = val_epoch_per_target_loss[2]
            best_metrics["val_loss_cf_z"] = val_epoch_per_target_loss[3]                
            
            best_metrics["val_r2_cp"]  = r2_val['node_micro']['cp']
            best_metrics["val_r2_cf_x"] = r2_val['node_micro']['cf_x']
            best_metrics["val_r2_cf_y"] = r2_val['node_micro']['cf_y']
            best_metrics["val_r2_cf_z"] = r2_val['node_micro']['cf_z']
            
            
        epoch_time_taken = time.time() - epoch_start_time
        print(f"Time to execute epoch: {epoch_time_taken:.2f} sec", flush=True)
        
        print("\nTraining complete!", flush=True)
        print(f"\n[TIMER] Training took: {time.time() - train_time_start:.2f} sec", flush=True)
        
        trial.set_user_attr("train_total_loss", float(best_metrics["train_total_loss"]))
        trial.set_user_attr("train_loss_cp",   float(best_metrics["train_loss_cp"]))
        trial.set_user_attr("train_loss_cf_x", float(best_metrics["train_loss_cf_x"]))
        trial.set_user_attr("train_loss_cf_y", float(best_metrics["train_loss_cf_y"]))
        trial.set_user_attr("train_loss_cf_z", float(best_metrics["train_loss_cf_z"]))
        
        trial.set_user_attr("train_r2_cp",   float(best_metrics["train_r2_cp"]))
        trial.set_user_attr("train_r2_cf_x", float(best_metrics["train_r2_cf_x"]))
        trial.set_user_attr("train_r2_cf_y", float(best_metrics["train_r2_cf_y"]))
        trial.set_user_attr("train_r2_cf_z", float(best_metrics["train_r2_cf_z"]))

        
        trial.set_user_attr("val_total_loss", float(best_metrics["val_total_loss"]))
        trial.set_user_attr("val_loss_cp",   float(best_metrics["val_loss_cp"]))
        trial.set_user_attr("val_loss_cf_x", float(best_metrics["val_loss_cf_x"]))
        trial.set_user_attr("val_loss_cf_y", float(best_metrics["val_loss_cf_y"]))
        trial.set_user_attr("val_loss_cf_z", float(best_metrics["val_loss_cf_z"]))
        
        trial.set_user_attr("val_r2_cp",   float(best_metrics["val_r2_cp"]))
        trial.set_user_attr("val_r2_cf_x", float(best_metrics["val_r2_cf_x"]))
        trial.set_user_attr("val_r2_cf_y", float(best_metrics["val_r2_cf_y"]))
        trial.set_user_attr("val_r2_cf_z", float(best_metrics["val_r2_cf_z"]))
        
        trial.set_user_attr("best_epoch", best_epoch)
        
        return best_val_loss


    
    
    
    
    
    



################################## OPTUNA OPTIMIZATION ##################################
optuna_file = os.path.join(os.path.join("sqlite:///", MODEL_FOLDER_PATH), "optuna_gcn_study.db")
study_name = "base_GCN_hyperparameter_optimization"

os.environ.setdefault("OPTUNA_SQLITE_JOURNAL_MODE", "WAL")
os.environ.setdefault("OPTUNA_SQLITE_BUSY_TIMEOUT",  "30000")



TOTAL_TARGET_TRIALS = 800
EXPLORATION_TRIALS = 50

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
    study = optuna.load_study(
        study_name=study_name, 
        storage=optuna_file,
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
        storage=optuna_file,
        load_if_exists=True
    )
    print(f"[New] Created study '{study_name}'.")



remaining = max(0, TOTAL_TARGET_TRIALS - len(study.trials))
print(f"Running {remaining} more trials (target {TOTAL_TARGET_TRIALS}).")

study.optimize(
    objective,
    n_trials=remaining,
    catch=(RuntimeError, torch.cuda.OutOfMemoryError),
    show_progress_bar=True
)

print("Best_Trial:")
print(study.best_trial.params)


best_params_path = os.path.join(MODEL_FOLDER_PATH, 'optimal_gcn_hyperparameters.json')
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
df.to_csv(os.path.join(MODEL_FOLDER_PATH, 'optimization_results.csv'), index=False)
print("Saved Optuna results")


