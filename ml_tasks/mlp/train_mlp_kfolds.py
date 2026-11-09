import pandas as pd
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
from sklearn.model_selection import GroupKFold

import torch
from torch.utils.data import DataLoader

from mlp_model import WingMLP
from mlp_dataset import MLP_Dataset
from mlp_training_function import train_mlp

from ml_tasks.common_utils import set_seed, to_float
from ml_tasks.common_plots import plot_losses, plot_r2_scores



SEED = 42
set_seed(SEED)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"\nUsing device: {DEVICE}", flush=True)

NUM_WORKERS = 4 if torch.cuda.is_available() else 0
EPOCHS = 120
N_FOLDS = 5

MODEL_FOLDER_PATH = Path("ml_tasks/mlp/model_files")
DATASETS_PATH = MODEL_FOLDER_PATH / "data_splits"

HYPERPARAMETERS_FILE = MODEL_FOLDER_PATH / "mlp_hyperparameters.json"
with open(HYPERPARAMETERS_FILE, "r") as f:
    hp = json.load(f)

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

# Create GroupKFold splits based on "Wing_ID"
train_val_df = pd.concat([train_df, val_df], ignore_index=True)
group_kfold = GroupKFold(n_splits=N_FOLDS)
folds_wing_IDs = list(group_kfold.split(train_val_df, groups=train_val_df["Wing_ID"]))
print("Done", flush=True)



########################################### FEATURE - TARGET SPLIT ###########################################
#### features and targets ####
print("\n2. Spiting sets into features and targets...", flush=True)
features = [
    'b_1', 'b_2', 
    'c_1', 'tr_1', 'tr_2', 
    'sweep_1', 'sweep_2', 
    'twist_1', 'twist_2', 
    'dihedral_1', 'dihedral_2',
    'lv_11', 'lv_12', 'lv_13', 'lv_14', 'lv_15', 'lv_16', 'lv_17', 'lv_18',
    'lv_21', 'lv_22', 'lv_23', 'lv_24', 'lv_25', 'lv_26', 'lv_27', 'lv_28',
    'lv_31', 'lv_32', 'lv_33', 'lv_34', 'lv_35', 'lv_36', 'lv_37', 'lv_38', 
    'MAC', 'AR', 'RefSurface', 
    'AoA', 'cos_AoA', 'sin_2AoA', 'sin_AoA_squared', 
    'Re', 
    #'lnRe', 
    'Ma',
    'Velocity', 
    # 'q'
]

targets = ['CL', 'CD', 'Cm_0']
print("Done", flush=True)


print("\n3. Saving feature and target list names in pkl files...", flush=True)
features_path = os.path.join(MODEL_FOLDER_PATH, 'features.pkl')
with open(features_path, 'wb') as file:
    pickle.dump(features, file)
    
targets_path = os.path.join(MODEL_FOLDER_PATH, 'targets.pkl')
with open(targets_path, 'wb') as file:
    pickle.dump(targets, file)
print("Done", flush=True)



models = []
optimizers = []
schedulers = []
train_loaders = []
val_loaders = []

# Initialize K-Fold isolated environments
for fold, (train_idx, val_idx) in enumerate(folds_wing_IDs, start=1):
    
    set_seed(SEED + fold)  # Each fold has a different seed for reproducibility
    
    # Split the combined DataFrame into training and validation sets for this fold
    fold_train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    fold_val_df = train_val_df.iloc[val_idx].reset_index(drop=True)
    
    # Split into features and targets
    X_train, y_train = fold_train_df[features].values, fold_train_df[targets].values
    X_val, y_val = fold_val_df[features].values, fold_val_df[targets].values
    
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
                              batch_size=hp["batch_size"],
                              shuffle=True)
    
    val_loader = DataLoader(val_dataset,
                            batch_size=hp["batch_size"],
                            shuffle=False)
    
    train_loaders.append(train_loader)
    val_loaders.append(val_loader)
    
    # Initialize the model, optimizer, and scheduler for this fold
    model = WingMLP(
        features=features,
        hidden_dims=[hp[f"hidden_dim_{i}"] for i in range(hp["num_hidden_dims"])],
        targets=targets,
        dropout=hp["dropout"],
        layernorm=[bool(hp[f"layernorm_{i}"]) for i in range(hp["num_hidden_dims"])],
    ).to(DEVICE)
    
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=hp["learning_rate"], 
        weight_decay=hp["weight_decay"]
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        factor=hp["scheduler_factor"], 
        patience=5
    )
    
    models.append(model)
    optimizers.append(optimizer)
    schedulers.append(scheduler)




################################## TRAIN THE MODEL ##################################
train_time_start = time.time()
print("\n10. Training the model....", flush=True)

history = {
    "mean_train_total_loss": [],
    "mean_val_total_loss":   [],
    
    "mean_train_loss": {"CL": [], "CD": [], "CM0": []},
    "mean_train_r2":   {"CL": [], "CD": [], "CM0": []},
    
    "mean_val_loss":   {"CL": [], "CD": [], "CM0": []},
    "mean_val_r2":     {"CL": [], "CD": [], "CM0": []}
}


best_mean_val_loss = float('inf')
best_epoch = None


for epoch in range(1, EPOCHS + 1):
    epoch_start_time = time.time()
    print(f"\n=== Epoch {epoch}/{EPOCHS} ===", flush=True)
    
    epoch_folds_train_losses = []
    epoch_folds_train_CL_losses = []
    epoch_folds_train_CD_losses = []
    epoch_folds_train_CM_losses = []
    
    epoch_folds_val_losses = []
    epoch_folds_val_CL_losses = []
    epoch_folds_val_CD_losses = []
    epoch_folds_val_CM_losses = []
    
    epoch_folds_train_r2_CL = []
    epoch_folds_train_r2_CD = []
    epoch_folds_train_r2_CM = []
    
    epoch_folds_val_r2_CL = []
    epoch_folds_val_r2_CD = []
    epoch_folds_val_r2_CM = []
    
    
    for k in range(N_FOLDS):
        
        print(f"\n\t--- Fold {k}/{N_FOLDS - 1} ---", flush=True)
    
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
                 target_lambdas=torch.tensor([hp['lambda_cl'], 
                                              hp['lambda_cd'], 
                                              hp['lambda_cm']], 
                                             dtype=torch.float32, 
                                             device=DEVICE)
            )
        
        # === VALIDATION ===
        models[k].eval()
        with torch.no_grad():
            
            (val_epoch_loss,
             val_epoch_per_target_loss,
             val_epoch_r2) = train_mlp(
                 model=models[k],
                 dataloader=val_loaders[k],
                 optimizer=optimizers[k],
                 scheduler=schedulers[k],
                 device= DEVICE,
                 is_training_enabled=False,
                 target_lambdas=torch.tensor([hp['lambda_cl'], 
                                              hp['lambda_cd'], 
                                              hp['lambda_cm']], 
                                             dtype=torch.float32, 
                                             device=DEVICE)
            )
        
        
        print(f"\t{k} - train Loss  : {train_epoch_loss:.6f}", flush=True)
        print(f"\t{k} - train per target loss: CL={train_epoch_per_target_loss[0]:.6f}, CD={train_epoch_per_target_loss[1]:.6f}, CM={train_epoch_per_target_loss[2]:.6f}")
        
        print(f"\t{k} - val Loss  : {val_epoch_loss:.6f}", flush=True)
        print(f"\t{k} - val per target loss: CL={val_epoch_per_target_loss[0]:.6f}, CD={val_epoch_per_target_loss[1]:.6f}, CM={val_epoch_per_target_loss[2]:.6f}")
        
        print(f"\t{k} - train R²: CL={train_epoch_r2[0]:.3f}, CD={train_epoch_r2[1]:.3f}, CM={train_epoch_r2[2]:.3f}")
        print(f"\t{k} - val   R²: CL={val_epoch_r2[0]:.3f}, CD={val_epoch_r2[1]:.3f}, CM={val_epoch_r2[2]:.3f}")
        
        
        # Append the results of this fold to the epoch lists
        epoch_folds_train_losses.append(train_epoch_loss)
        epoch_folds_train_CL_losses.append(train_epoch_per_target_loss[0])
        epoch_folds_train_CD_losses.append(train_epoch_per_target_loss[1])
        epoch_folds_train_CM_losses.append(train_epoch_per_target_loss[2])
        
        epoch_folds_val_losses.append(val_epoch_loss)
        epoch_folds_val_CL_losses.append(val_epoch_per_target_loss[0])
        epoch_folds_val_CD_losses.append(val_epoch_per_target_loss[1])
        epoch_folds_val_CM_losses.append(val_epoch_per_target_loss[2])
        
        epoch_folds_train_r2_CL.append(train_epoch_r2[0])
        epoch_folds_train_r2_CD.append(train_epoch_r2[1])
        epoch_folds_train_r2_CM.append(train_epoch_r2[2])
        
        epoch_folds_val_r2_CL.append(val_epoch_r2[0])
        epoch_folds_val_r2_CD.append(val_epoch_r2[1])
        epoch_folds_val_r2_CM.append(val_epoch_r2[2])
    
    
    # Calculate average metrics across folds for this epoch
    epoch_mean_train_loss = sum(epoch_folds_train_losses) / N_FOLDS
    epoch_mean_train_CL_loss = sum(epoch_folds_train_CL_losses) / N_FOLDS
    epoch_mean_train_CD_loss = sum(epoch_folds_train_CD_losses) / N_FOLDS
    epoch_mean_train_CM_loss = sum(epoch_folds_train_CM_losses) / N_FOLDS
    
    epoch_mean_val_loss = sum(epoch_folds_val_losses) / N_FOLDS
    epoch_mean_val_CL_loss = sum(epoch_folds_val_CL_losses) / N_FOLDS
    epoch_mean_val_CD_loss = sum(epoch_folds_val_CD_losses) / N_FOLDS
    epoch_mean_val_CM_loss = sum(epoch_folds_val_CM_losses) / N_FOLDS
    
    epoch_mean_train_r2_CL = sum(epoch_folds_train_r2_CL) / N_FOLDS
    epoch_mean_train_r2_CD = sum(epoch_folds_train_r2_CD) / N_FOLDS
    epoch_mean_train_r2_CM = sum(epoch_folds_train_r2_CM) / N_FOLDS
    
    epoch_mean_val_r2_CL = sum(epoch_folds_val_r2_CL) / N_FOLDS
    epoch_mean_val_r2_CD = sum(epoch_folds_val_r2_CD) / N_FOLDS
    epoch_mean_val_r2_CM = sum(epoch_folds_val_r2_CM) / N_FOLDS
    
    
    print(f"\n--- Training ---", flush=True)
    print(f"Mean train Loss  : {epoch_mean_train_loss:.6f}", flush=True)
    print(f"Mean train per target loss: CL={epoch_mean_train_CL_loss:.6f}, CD={epoch_mean_train_CD_loss:.6f}, CM={epoch_mean_train_CM_loss:.6f}")
    
    print(f"\n--- Validation ---", flush=True)
    print(f"Mean val Loss  : {epoch_mean_val_loss:.6f}", flush=True)
    print(f"Mean val per target loss: CL={epoch_mean_val_CL_loss:.6f}, CD={epoch_mean_val_CD_loss:.6f}, CM={epoch_mean_val_CM_loss:.6f}")
    
    print(f"\n--- R2 Scores ---", flush=True)
    print(f"Mean train R²: CL={epoch_mean_train_r2_CL:.3f}, CD={epoch_mean_train_r2_CD:.3f}, CM={epoch_mean_train_r2_CM:.3f}")
    print(f"Mean val   R²: CL={epoch_mean_val_r2_CL:.3f}, CD={epoch_mean_val_r2_CD:.3f}, CM={epoch_mean_val_r2_CM:.3f}")
    
    
    # === Check for best model ===
    if epoch_mean_val_loss < best_mean_val_loss:
        best_mean_val_loss = epoch_mean_val_loss
        best_epoch = epoch
        
        best_mean_metrics = {
            "epoch": epoch,
            
            "mean_train_loss":    float(epoch_mean_train_loss),
            "mean_train_loss_CL": float(epoch_mean_train_CL_loss),
            "mean_train_loss_CD": float(epoch_mean_train_CD_loss),
            "mean_train_loss_CM": float(epoch_mean_train_CM_loss),
            
            "mean_val_loss":    float(epoch_mean_val_loss),
            "mean_val_loss_CL": float(epoch_mean_val_CL_loss),
            "mean_val_loss_CD": float(epoch_mean_val_CD_loss),
            "mean_val_loss_CM": float(epoch_mean_val_CM_loss),
            
            "mean_train_r2_CL": float(epoch_mean_train_r2_CL),
            "mean_train_r2_CD": float(epoch_mean_train_r2_CD),
            "mean_train_r2_CM": float(epoch_mean_train_r2_CM),
            
            "mean_val_r2_CL": float(epoch_mean_val_r2_CL),
            "mean_val_r2_CD": float(epoch_mean_val_r2_CD),
            "mean_val_r2_CM": float(epoch_mean_val_r2_CM)
        }
    
    
    # === Scalar losses ===
    history["mean_train_total_loss"].append(to_float(epoch_mean_train_loss))
    history["mean_val_total_loss"].append(to_float(epoch_mean_val_loss))
    
    # === MSE per target ===
    history["mean_train_loss"]["CL"].append(to_float(epoch_mean_train_CL_loss))
    history["mean_train_loss"]["CD"].append(to_float(epoch_mean_train_CD_loss))
    history["mean_train_loss"]["CM0"].append(to_float(epoch_mean_train_CM_loss))
    
    history["mean_val_loss"]["CL"].append(to_float(epoch_mean_val_CL_loss))
    history["mean_val_loss"]["CD"].append(to_float(epoch_mean_val_CD_loss))
    history["mean_val_loss"]["CM0"].append(to_float(epoch_mean_val_CM_loss))        
    
    # === R2 per target ===
    history["mean_train_r2"]["CL"].append(to_float(epoch_mean_train_r2_CL))
    history["mean_train_r2"]["CD"].append(to_float(epoch_mean_train_r2_CD))
    history["mean_train_r2"]["CM0"].append(to_float(epoch_mean_train_r2_CM))
    
    history["mean_val_r2"]["CL"].append(to_float(epoch_mean_val_r2_CL))
    history["mean_val_r2"]["CD"].append(to_float(epoch_mean_val_r2_CD))
    history["mean_val_r2"]["CM0"].append(to_float(epoch_mean_val_r2_CM))
    
    
    epoch_time_taken = time.time() - epoch_start_time
    print(f"Time to execute epoch: {epoch_time_taken:.2f} sec", flush=True)

print("\nTraining complete!", flush=True)
print(f"\n[TIMER] Training took: {time.time() - train_time_start:.2f} sec", flush=True)


best_metrics_path = MODEL_FOLDER_PATH / 'trained_state_mean_metrics.json'
with open(best_metrics_path, "w") as f:
    json.dump(best_mean_metrics, f, indent=4)
    
hist_path = os.path.join(MODEL_FOLDER_PATH, f'training_history.json')
with open(hist_path, "w") as f:
    json.dump({
        k: {kk: [to_float(x) for x in vv] for kk, vv in v.items()} if isinstance(v, dict)
        else [to_float(x) for x in v]
        for k, v in history.items()
    }, f, indent=2)
print("Saved history to:", hist_path)


# Clear up memory
del models, optimizers, schedulers, train_loaders, val_loaders

if torch.cuda.is_available():
    torch.cuda.empty_cache()






################################## PLOTS ##################################
with torch.no_grad():
        
    # LOSSES
    plot_losses(
        train_losses=[history["mean_train_loss"]["CL"], 
                      history["mean_train_loss"]["CD"], 
                      history["mean_train_loss"]["CM0"]],
        val_losses=[history["mean_val_loss"]["CL"], 
                    history["mean_val_loss"]["CD"], 
                    history["mean_val_loss"]["CM0"]],
        target_names=["mean_CL", "mean_CD", "mean_CM0"],
        save_path=os.path.join(PLOT_PATH, "loss_history.png")
    )
    
    # R2
    plot_r2_scores(
        train_r2_scores=[history["mean_train_r2"]["CL"], 
                         history["mean_train_r2"]["CD"], 
                         history["mean_train_r2"]["CM0"]],
        val_r2_scores=[history["mean_val_r2"]["CL"], 
                       history["mean_val_r2"]["CD"], 
                       history["mean_val_r2"]["CM0"]],
        target_names=["mean_CL", "mean_CD", "mean_CM0"],
        save_path=os.path.join(PLOT_PATH, "R2_history.png")
    )