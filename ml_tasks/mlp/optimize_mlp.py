import pandas as pd
import time
import pickle
import json
import os
import sys

from pathlib import Path
from sklearn.preprocessing import StandardScaler

import torch
from torch.utils.data import DataLoader

import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner, PatientPruner

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from mlp_dataset import MLP_Dataset
from mlp_model import WingMLP
from mlp_training_function import train_mlp
from ml_tasks.common_utils import set_seed




SEED = 42
set_seed(SEED)

DEVICE ='cuda' if torch.cuda.is_available() else 'cpu'
print(f"\nUsing device: {DEVICE}", flush=True)

NUM_WORKERS = 4 if torch.cuda.is_available() else 0
EPOCHS = 120

MODEL_FOLDER_PATH = Path("ml_tasks/mlp/model_files/optimization")    
if MODEL_FOLDER_PATH is not None:
    os.makedirs(MODEL_FOLDER_PATH, exist_ok=True)
    
DATASETS_PATH = Path("ml_tasks/mlp/model_files/data_splits")



########################################### DATA LOADING ###########################################
print("\n1. Loading datasets...", flush=True)
train_df = pd.read_csv(os.path.join(DATASETS_PATH, "train_data_700.csv"))
val_df = pd.read_csv(os.path.join(DATASETS_PATH, "val_data_200.csv"))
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
print("Done", flush=True)


print("\nSaving feature and target list names in pkl files...", flush=True)
features_path = os.path.join(MODEL_FOLDER_PATH, 'features.pkl')
with open(features_path, 'wb') as file:
    pickle.dump(features, file)
    
targets_path = os.path.join(MODEL_FOLDER_PATH, 'targets.pkl')
with open(targets_path, 'wb') as file:
    pickle.dump(targets, file)
print("Done", flush=True)



########################################### FEATURE - TARGET SCALING ###########################################
print("\n3. Scaling features and targets...", flush=True)
feature_scaler = StandardScaler()
X_train_scaled = feature_scaler.fit_transform(X_train)
X_val_scaled   = feature_scaler.transform(X_val)

target_scaler  = StandardScaler()
y_train_scaled = target_scaler.fit_transform(y_train)
y_val_scaled   = target_scaler.transform(y_val)
print("Done", flush=True)


print("\nSaving scalers for latter use...", flush=True)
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
print("\n4. Build feature/target tensors on DEVICE...", flush=True)
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32, device=DEVICE)
X_val_tensor   = torch.tensor(X_val_scaled, dtype=torch.float32, device=DEVICE)

y_train_tensor = torch.tensor(y_train_scaled, dtype=torch.float32, device=DEVICE)
y_val_tensor   = torch.tensor(y_val_scaled, dtype=torch.float32, device=DEVICE)
print("Done", flush=True)



########################################### BUILD TORCH DATASETS ###########################################
print("\n5. Building Torch datasets...", flush=True)
train_dataset = MLP_Dataset(feat_df=train_df, x=X_train_tensor, y=y_train_tensor)
val_dataset = MLP_Dataset(feat_df=val_df, x=X_val_tensor, y=y_val_tensor)
print("Done", flush=True)



################################## OPTUNA OBJECTIVE ##################################
def objective(trial, 
                features=features, targets=targets, 
                train_dataset=train_dataset, val_dataset=val_dataset):
    
    
    #### OPTIMIZATION CONSTANTS ####
    LAMBDA_COEFFS = torch.tensor([1.0, 1.0, 1.0], device=DEVICE, dtype=torch.float32)
    
    #### OPTIMIZATION PARAMETERS ####
    num_hidden_dims = trial.suggest_int("num_hidden_dims", 2, 3)
    hidden_dims = [trial.suggest_int(f"hidden_dim_{i}", 64, 400) for i in range(num_hidden_dims)]
    dropout = trial.suggest_float("dropout", 0.0, 0.3)
    
    # Adam stuff
    batch_size = trial.suggest_categorical("batch_size", [50, 100, 150])
    learning_rate = trial.suggest_float("learning_rate", 5e-4, 8e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 3e-3, log=True)
    
    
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
    model = WingMLP(
        features=features,
        hidden_dims=hidden_dims,
        targets=targets,
        dropout=dropout,
        layernorm=[False for _ in range(num_hidden_dims)]
    ).to(DEVICE)
    
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=learning_rate, 
        weight_decay=weight_decay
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
    
    best_metrics = {
        "epoch": None,
        
        "train_total_loss": None,
        "train_loss_CL": None,
        "train_loss_CD": None,
        "train_loss_CM": None,
        
        "val_total_loss": None,
        "val_loss_CL": None,
        "val_loss_CD": None,
        "val_loss_CM": None,
        
        "train_r2_CL": None,
        "train_r2_CD": None,
        "train_r2_CM": None,
        
        "val_r2_CL": None,
        "val_r2_CD": None,
        "val_r2_CM": None
    }
    
    
    best_val_loss = float('inf')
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
                target_lambdas=LAMBDA_COEFFS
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
            target_lambdas=LAMBDA_COEFFS
        )
        
        print(f"--- Training ---", flush=True)
        print(f"Train Total Loss  : {train_epoch_loss:.6f}", flush=True)
        print(f"Train per target loss: CL={train_epoch_per_target_loss[0]:.6f}, CD={train_epoch_per_target_loss[1]:.6f}, CM={train_epoch_per_target_loss[2]:.6f}")
        
        print(f"--- Validation ---", flush=True)
        print(f"Val Total Loss  : {val_epoch_loss:.6f}", flush=True)
        print(f"Val per target loss: CL={val_epoch_per_target_loss[0]:.6f}, CD={val_epoch_per_target_loss[1]:.6f}, CM={val_epoch_per_target_loss[2]:.6f}")
        print(flush=True)
        
        print(f"--- R2 Scores ---", flush=True)
        print(f"Train R²: CL={train_epoch_r2[0]:.3f}, CD={train_epoch_r2[1]:.3f}, CM={train_epoch_r2[2]:.3f}")
        print(f"Val   R²: CL={val_epoch_r2[0]:.3f}, CD={val_epoch_r2[1]:.3f}, CM={val_epoch_r2[2]:.3f}")
        
        
        # Report to Optuna
        trial.report(val_epoch_loss, step=epoch-1)
        
        if trial.should_prune():
            trial.set_user_attr("pruned_epoch", epoch)
            raise optuna.TrialPruned()
        
        if val_epoch_loss < best_val_loss:
            best_val_loss = val_epoch_loss
            best_epoch = epoch
            
            # Save best model state_dict
            optimal_model_path = os.path.join(MODEL_FOLDER_PATH, 'optimal_mlp_model.pth')
            torch.save(model.state_dict(), optimal_model_path)
            
            # Save best metrics at that point
            best_metrics["train_total_loss"] = train_epoch_loss               
            best_metrics["train_loss_CL"] = train_epoch_per_target_loss[0]
            best_metrics["train_loss_CD"] = train_epoch_per_target_loss[1]
            best_metrics["train_loss_CM"] = train_epoch_per_target_loss[2]
                            
            best_metrics["train_r2_CL"] = train_epoch_r2[0]
            best_metrics["train_r2_CD"] = train_epoch_r2[1]
            best_metrics["train_r2_CM"] = train_epoch_r2[2]
            
            
            best_metrics["val_total_loss"] = val_epoch_loss
            best_metrics["val_loss_CL"] = val_epoch_per_target_loss[0]
            best_metrics["val_loss_CD"] = val_epoch_per_target_loss[1]
            best_metrics["val_loss_CM"] = val_epoch_per_target_loss[2]
            
            best_metrics["val_r2_CL"] = val_epoch_r2[0]
            best_metrics["val_r2_CD"] = val_epoch_r2[1]
            best_metrics["val_r2_CM"] = val_epoch_r2[2]
            
            
        epoch_time_taken = time.time() - epoch_start_time
        print(f"Time to execute epoch: {epoch_time_taken:.2f} sec", flush=True)
    
    print("\nTraining complete!", flush=True)
    print(f"\n[TIMER] Training took: {time.time() - train_time_start:.2f} sec", flush=True)
    
    trial.set_user_attr("train_total_loss", float(best_metrics["train_total_loss"]))
    trial.set_user_attr("train_loss_CL", float(best_metrics["train_loss_CL"]))
    trial.set_user_attr("train_loss_CD", float(best_metrics["train_loss_CD"]))
    trial.set_user_attr("train_loss_CM", float(best_metrics["train_loss_CM"]))
    
    trial.set_user_attr("train_r2_CL", float(best_metrics["train_r2_CL"]))
    trial.set_user_attr("train_r2_CD", float(best_metrics["train_r2_CD"]))
    trial.set_user_attr("train_r2_CM", float(best_metrics["train_r2_CM"]))
    
    trial.set_user_attr("val_total_loss", float(best_metrics["val_total_loss"]))
    trial.set_user_attr("val_loss_CL", float(best_metrics["val_loss_CL"]))
    trial.set_user_attr("val_loss_CD", float(best_metrics["val_loss_CD"]))
    trial.set_user_attr("val_loss_CM", float(best_metrics["val_loss_CM"]))
    
    trial.set_user_attr("val_r2_CL", float(best_metrics["val_r2_CL"]))
    trial.set_user_attr("val_r2_CD", float(best_metrics["val_r2_CD"]))
    trial.set_user_attr("val_r2_CM", float(best_metrics["val_r2_CM"]))
    
    trial.set_user_attr("best_epoch", best_epoch)
    
    
    return best_val_loss
    





################################## OPTIMIZATION ##################################
optuna_file = os.path.join(os.path.join("sqlite:///", MODEL_FOLDER_PATH), "optuna_mlp_study.db")
study_name = "base_mlp_hyperparameter_optimization"

os.environ.setdefault("OPTUNA_SQLITE_JOURNAL_MODE", "WAL")
os.environ.setdefault("OPTUNA_SQLITE_BUSY_TIMEOUT",  "30000")


TOTAL_TARGET_TRIALS = 550
EXPLORATION_TRIALS = 50

sampler = TPESampler(
    n_startup_trials=EXPLORATION_TRIALS, 
    multivariate=True,
    group=True
)  # Explore more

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


optimal_params_path = os.path.join(MODEL_FOLDER_PATH, 'optimal_mlp_hyperparameters.json')
with open(optimal_params_path, 'w') as f:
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
