import pandas as pd
import time
import pickle
import json
import os
import sys

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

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
EPOCHS = 100
N_FOLDS = 5

MODEL_FOLDER_PATH = Path("/home/e/egiorgosm/uav-aid/ml_tasks/mlp/model_files/optimization")    
if MODEL_FOLDER_PATH is not None:
    os.makedirs(MODEL_FOLDER_PATH, exist_ok=True)
    
DATASETS_PATH = Path("/home/e/egiorgosm/uav-aid/ml_tasks/mlp/model_files/data_splits")



########################################### DATA LOADING ###########################################
print("\nLoading datasets...", flush=True)
train_df = pd.read_csv(os.path.join(DATASETS_PATH, "train_data_700.csv"))
val_df = pd.read_csv(os.path.join(DATASETS_PATH, "val_data_200.csv"))

# Combine into one dataset for k-fold splitting
combined_df = pd.concat([train_df, val_df], ignore_index=True)

# Create GroupKFold splits based on "Wing_ID"
group_kfold = GroupKFold(n_splits=N_FOLDS)
folds_IDs = list(group_kfold.split(combined_df, groups=combined_df["Wing_ID"]))
print("Done", flush=True)



########################################### FEATURE - TARGET SPLIT ###########################################
#### Split into features and targets ####
print("\nDefining features and targets...", flush=True)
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
print("Done", flush=True)



################################## OPTUNA OBJECTIVE ##################################
def objective(trial, combined_df=combined_df, folds=folds_IDs,
              features=features, targets=targets):
    
    
    #### OPTIMIZATION CONSTANTS ####
    LAMBDA_COEFFS = torch.tensor([1.0, 1.0, 1.0], device=DEVICE, dtype=torch.float32)
    
    #### OPTIMIZATION PARAMETERS ####
    num_hidden_dims = trial.suggest_int("num_hidden_dims", 2, 4)
    hidden_dims = [trial.suggest_int(f"hidden_dim_{i}", 16, 256) for i in range(num_hidden_dims)]
    dropout = trial.suggest_float("dropout", 0.0, 0.3)
    
    #### ADAM PARAMETERS ####
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64, 128])
    learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
    
    #### SCHEDULER PARAMETERS ####
    scheduler_factor = trial.suggest_float("scheduler_factor", 0.1, 0.8)
    
    
    #### K-FOLD ENVIRONMENT SETUP ####
    train_time_start = time.time()
    
    models = []
    optimizers = []
    schedulers = []
    train_loaders = []
    val_loaders = []
    
    # Initialize N-FOLD isolated environments
    for fold, (train_idx, val_idx) in enumerate(folds, start=1):
        set_seed(SEED + fold)  # Each fold has a different seed for reproducibility
        
        # Split the combined DataFrame into training and validation sets for this fold
        fold_train_df = combined_df.iloc[train_idx].reset_index(drop=True)
        fold_val_df = combined_df.iloc[val_idx].reset_index(drop=True)
        
        # Split into features and targets
        X_train, y_train = fold_train_df[features], fold_train_df[targets]
        X_val,   y_val   = fold_val_df[features],   fold_val_df[targets]

        # Scale using only the training data of this fold
        feature_scaler = StandardScaler()
        X_train_scaled = feature_scaler.fit_transform(X_train)
        X_val_scaled   = feature_scaler.transform(X_val)
        
        target_scaler = StandardScaler()
        y_train_scaled = target_scaler.fit_transform(y_train)
        y_val_scaled   = target_scaler.transform(y_val)
        
        # Make into Tensors
        X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32, device=DEVICE)
        X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32, device=DEVICE)
        
        y_train_tensor = torch.tensor(y_train_scaled, dtype=torch.float32, device=DEVICE)
        y_val_tensor = torch.tensor(y_val_scaled, dtype=torch.float32, device=DEVICE)
        
        # Create Datasets
        train_dataset = MLP_Dataset(
            feat_df=fold_train_df,
            x=X_train_tensor, 
            y=y_train_tensor
        )
        
        val_dataset = MLP_Dataset(
            feat_df=fold_val_df,
            x=X_val_tensor, 
            y=y_val_tensor
        )
        
        # Build Dataloaders
        train_loader = DataLoader(train_dataset, 
                                  batch_size=batch_size,
                                  shuffle=True)
        train_loaders.append(train_loader)
        
        val_loader = DataLoader(val_dataset,
                                batch_size=batch_size,
                                shuffle=False)
        val_loaders.append(val_loader)
        
        # Initialize the model for fold
        model = WingMLP(
            features=features,
            hidden_dims=hidden_dims,
            targets=targets,
            dropout=dropout,
            layernorm=[False for _ in range(num_hidden_dims)]
        ).to(DEVICE)
        
        # Initialize the optimizer and scheduler for fold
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
        
        models.append(model)
        optimizers.append(optimizer)
        schedulers.append(scheduler)
        
        
    #### CONCURRENT EPOCH TRAINING ACROSS FOLDS ####    
    best_mean_val_loss = float('inf')
    best_epoch = None
    best_mean_metrics = {}
    
    try:
            
        for epoch in range(1, EPOCHS + 1):
            epoch_start_time = time.time()
            print(f"\n=== Epoch {epoch}/{EPOCHS} ===", flush=True)
            
            epoch_train_losses = []
            epoch_train_CL_losses = []
            epoch_train_CD_losses = []
            epoch_train_CM_losses = []
            
            epoch_val_losses = []
            epoch_val_CL_losses = []
            epoch_val_CD_losses = []
            epoch_val_CM_losses = []
            
            epoch_train_r2_CL = []
            epoch_train_r2_CD = []
            epoch_train_r2_CM = []
            
            epoch_val_r2_CL = []
            epoch_val_r2_CD = []
            epoch_val_r2_CM = []
            
            for k in range(N_FOLDS):
                
                print(f"\n--- Fold {k + 1}/{N_FOLDS} ---", flush=True)    
                # === TRAIN ===
                models[k].train()
                with torch.enable_grad():
                    
                    (train_epoch_loss,
                    train_epoch_per_target_loss,
                    train_epoch_r2) = train_mlp(
                        model=models[k],
                        dataloader=train_loaders[k],
                        optimizer=optimizers[k],
                        scheduler=None,
                        device= DEVICE,
                        is_training_enabled=True,
                        target_lambdas=LAMBDA_COEFFS
                    )
                    
                # === VALIDATION ===
                models[k].eval()
                
                (val_epoch_loss,
                val_epoch_per_target_loss,
                val_epoch_r2) = train_mlp(
                    model=models[k],
                    dataloader=val_loaders[k],
                    optimizer=optimizers[k],
                    scheduler=schedulers[k],
                    device= DEVICE,
                    is_training_enabled=False,
                    target_lambdas=LAMBDA_COEFFS
                )
                
                epoch_train_losses.append(train_epoch_loss)
                epoch_train_CL_losses.append(train_epoch_per_target_loss[0])
                epoch_train_CD_losses.append(train_epoch_per_target_loss[1])
                epoch_train_CM_losses.append(train_epoch_per_target_loss[2])
                
                epoch_val_losses.append(val_epoch_loss)
                epoch_val_CL_losses.append(val_epoch_per_target_loss[0])
                epoch_val_CD_losses.append(val_epoch_per_target_loss[1])
                epoch_val_CM_losses.append(val_epoch_per_target_loss[2])
                
                epoch_train_r2_CL.append(train_epoch_r2[0])
                epoch_train_r2_CD.append(train_epoch_r2[1])
                epoch_train_r2_CM.append(train_epoch_r2[2])
                
                epoch_val_r2_CL.append(val_epoch_r2[0])
                epoch_val_r2_CD.append(val_epoch_r2[1])
                epoch_val_r2_CM.append(val_epoch_r2[2])
            
            # Calculate average metrics across folds for this epoch
            mean_train_loss = sum(epoch_train_losses) / N_FOLDS
            mean_train_CL_loss = sum(epoch_train_CL_losses) / N_FOLDS
            mean_train_CD_loss = sum(epoch_train_CD_losses) / N_FOLDS
            mean_train_CM_loss = sum(epoch_train_CM_losses) / N_FOLDS
            
            mean_val_loss = sum(epoch_val_losses) / N_FOLDS
            mean_val_CL_loss = sum(epoch_val_CL_losses) / N_FOLDS
            mean_val_CD_loss = sum(epoch_val_CD_losses) / N_FOLDS
            mean_val_CM_loss = sum(epoch_val_CM_losses) / N_FOLDS
            
            mean_train_r2_CL = sum(epoch_train_r2_CL) / N_FOLDS
            mean_train_r2_CD = sum(epoch_train_r2_CD) / N_FOLDS
            mean_train_r2_CM = sum(epoch_train_r2_CM) / N_FOLDS
            
            mean_val_r2_CL = sum(epoch_val_r2_CL) / N_FOLDS
            mean_val_r2_CD = sum(epoch_val_r2_CD) / N_FOLDS
            mean_val_r2_CM = sum(epoch_val_r2_CM) / N_FOLDS
            
            
            print(f"--- Training ---", flush=True)
            print(f"Mean train Total Loss  : {mean_train_loss:.6f}", flush=True)
            print(f"Mean train per target loss: CL={mean_train_CL_loss:.6f}, CD={mean_train_CD_loss:.6f}, CM={mean_train_CM_loss:.6f}")
            print(flush=True)
            
            print(f"--- Validation ---", flush=True)
            print(f"Mean val Total Loss  : {mean_val_loss:.6f}", flush=True)
            print(f"Mean val per target loss: CL={mean_val_CL_loss:.6f}, CD={mean_val_CD_loss:.6f}, CM={mean_val_CM_loss:.6f}")
            print(flush=True)
            
            print(f"--- R2 Scores ---", flush=True)
            print(f"Mean train R²: CL={mean_train_r2_CL:.3f}, CD={mean_train_r2_CD:.3f}, CM={mean_train_r2_CM:.3f}")
            print(f"Mean val   R²: CL={mean_val_r2_CL:.3f}, CD={mean_val_r2_CD:.3f}, CM={mean_val_r2_CM:.3f}")
                
            
            # Each fold/epoch gets a unique step while preserving epoch pruning.
            trial.report(mean_val_loss, step=epoch-1)
            
            if trial.should_prune():
                trial.set_user_attr("pruned_epoch", epoch)
                raise optuna.TrialPruned()
            
            
            if mean_val_loss < best_mean_val_loss:
                best_mean_val_loss = mean_val_loss
                best_epoch = epoch
                
                best_mean_metrics = {
                    "train_total_loss": mean_train_loss,
                    "train_loss_CL": mean_train_CL_loss,
                    "train_loss_CD": mean_train_CD_loss,
                    "train_loss_CM": mean_train_CM_loss,
                    
                    "train_r2_CL": mean_train_r2_CL,
                    "train_r2_CD": mean_train_r2_CD,
                    "train_r2_CM": mean_train_r2_CM,
                    
                    "val_total_loss": mean_val_loss,
                    "val_loss_CL": mean_val_CL_loss,
                    "val_loss_CD": mean_val_CD_loss,
                    "val_loss_CM": mean_val_CM_loss,
                    
                    "val_r2_CL": mean_val_r2_CL,
                    "val_r2_CD": mean_val_r2_CD,
                    "val_r2_CM": mean_val_r2_CM
                }
                
                
            epoch_time_taken = time.time() - epoch_start_time
            print(f"Time to execute epoch: {epoch_time_taken:.2f} sec", flush=True)
        
        for metric, value in best_mean_metrics.items():
            trial.set_user_attr(f"mean_{metric}", float(value))
        
        trial.set_user_attr("best_epoch", best_epoch)
        
        print("\nCross-validation complete!", flush=True)

        print("Best mean validation loss: " f"{best_mean_val_loss:.6f}", flush=True)

        print(f"Best epoch: {best_epoch}", flush=True)

        print(f"[TIMER] Trial took: {time.time() - train_time_start:.2f} sec", flush=True)

        return best_mean_val_loss
    
    finally:
        
        del models, optimizers, schedulers, train_loaders, val_loaders
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
    
    
    





################################## OPTIMIZATION ##################################
optuna_db_path = MODEL_FOLDER_PATH / "optuna_mlp_study.db"
optuna_file = f"sqlite:///{optuna_db_path}"
study_name = "base_mlp_kfold_hyperparameter_optimization"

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
