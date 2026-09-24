import time
import pickle as pkl
import json
import os
import sys

from pathlib import Path

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import torch
from torch_geometric.loader import DataLoader

from gcn_model import Wing_GCN_vanilla
from gcn_training_function import train_gcn

from ml_tasks.common_utils import (set_seed,
                                   to_float,
                                   init_r2_acc,
                                   finalize_r2)

from ml_tasks.common_plots import plot_losses, plot_r2_scores
from gcn_plots import plot_node_pred_vs_truth_gcn, plot_global_pred_vs_truth_gcn




SEED = 42
set_seed(SEED)

DEVICE ='cuda' if torch.cuda.is_available() else 'cpu'
print(f"\nUsing device: {DEVICE}", flush=True)

NUM_WORKERS = 4 if torch.cuda.is_available() else 0
EPOCHS = 120

MODEL_FOLDER_PATH = Path("/home/e/egiorgosm/uav-aid/ml_tasks/gcn/model_files")
if os.path.exists(MODEL_FOLDER_PATH) == False:
    os.mkdir(MODEL_FOLDER_PATH)

DATASETS_PATH = Path("/mnt/uavirc_a/groups/uavirc/Efrem/uav_aid_100/data_splits/")

HYPERPARAMETERS_FILE = MODEL_FOLDER_PATH / "gcn_hyperparameters.json"
with open(HYPERPARAMETERS_FILE, "r") as f:
    hp = json.load(f)

PLOT_PATH = MODEL_FOLDER_PATH / "figures"
if os.path.exists(PLOT_PATH) == False:
    os.mkdir(PLOT_PATH)

# POLAR_PATH = MODEL_FOLDER_PATH / "polars"
# if os.path.exists(POLAR_PATH) == False:
#     os.mkdir(POLAR_PATH)


# Read feature and target names
print("\n1. Loading feature and target names...", flush=True)
with open(os.path.join(MODEL_FOLDER_PATH, "node_features.pkl"), "rb") as f:
    node_features = pkl.load(f)
with open(os.path.join(MODEL_FOLDER_PATH, "node_targets.pkl"), "rb") as f:
    node_targets = pkl.load(f)
with open(os.path.join(MODEL_FOLDER_PATH, "global_features.pkl"), "rb") as f:
    global_features = pkl.load(f)
with open(os.path.join(MODEL_FOLDER_PATH, "global_targets.pkl"), "rb") as f:
    global_targets = pkl.load(f)
print("Done", flush=True)

# Load scalers
print("\n2. Loading scalers...", flush=True)
node_feature_scaler = torch.load(os.path.join(MODEL_FOLDER_PATH, "node_feature_scaler.pth"), map_location=DEVICE)
node_target_scaler = torch.load(os.path.join(MODEL_FOLDER_PATH, "node_target_scaler.pth"), map_location=DEVICE)
global_feature_scaler = torch.load(os.path.join(MODEL_FOLDER_PATH, "global_feature_scaler.pth"), map_location=DEVICE)
print("Done", flush=True)

# Load Datasets
print("\n3. Loading Datasets...", flush=True)
train_dataset = torch.load(os.path.join(DATASETS_PATH, "train_gcn_custom_dataset.pt"), map_location=DEVICE)
val_dataset = torch.load(os.path.join(DATASETS_PATH, "val_gcn_custom_dataset.pt"), map_location=DEVICE)
test_dataset = torch.load(os.path.join(DATASETS_PATH, "test_gcn_custom_dataset.pt"), map_location=DEVICE)
print("Done", flush=True)

########################################### BUILD DATALOADERS ###########################################
print("\n4. Creating graph dataloaders...", flush=True)
train_loader = DataLoader(
    train_dataset, 
    batch_size=hp["batch_size"],
    shuffle=True
)

val_loader = DataLoader(
    val_dataset, 
    batch_size=hp["batch_size"],
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=hp["batch_size"],
    shuffle=False
)
print("Done", flush=True)



################################## INITIALIZE THE MODEL ##################################
print("\n5. Initializing the model, optimizer and scheduler...", flush=True)
model = Wing_GCN_vanilla(
    node_feature_dim=len(node_features),
    node_target_dim=len(node_targets),
    global_feature_dim=len(global_features),
    encoder_dims=[hp[f"encoder_hidden_dim_{i}"] for i in range(hp["encoder_hidden_layers"])],
    gnn_depth=hp["gnn_depth"],
    dropout_rate=hp["dropout_rate"],
    decoder_dims=[hp[f"decoder_hidden_dim_{i}"] for i in range(hp["decoder_hidden_layers"])]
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
print("Done", flush=True)




################################## TRAIN THE MODEL ##################################
train_time_start = time.time()
print("\n6. Training the model....", flush=True)

history = {
    "train_total_loss": [],
    "val_total_loss": [],
    
    "train_loss": {"cp": [], "cf_x": [], "cf_y": [], "cf_z": []},
    "train_r2": {"cp": [], "cf_x": [], "cf_y": [], "cf_z": []},
    
    "val_loss": {"cp": [], "cf_x": [], "cf_y": [], "cf_z": []},
    "val_r2": {"cp": [], "cf_x": [], "cf_y": [], "cf_z": []},
    
}



best_val_loss = float('inf')
best_model_state = None

for epoch in range(1, EPOCHS + 1):
    
    epoch_start_time = time.time()
    print(f"\n=== Epoch {epoch}/{EPOCHS} ===", flush=True)
    
    # Initialize r2 accumulators
    train_r2_acc = init_r2_acc(DEVICE, n_global=None, n_node=len(node_targets))
    val_r2_acc = init_r2_acc(DEVICE, n_global=None, n_node=len(node_targets))
    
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
            lambdas=torch.tensor([hp["lambda_cp"],
                                  hp["lambda_cfx"],
                                  hp["lambda_cfy"],
                                  hp["lambda_cfz"]], dtype=torch.float32),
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
            lambdas=torch.tensor([hp["lambda_cp"],
                                hp["lambda_cfx"],
                                hp["lambda_cfy"],
                                hp["lambda_cfz"]], dtype=torch.float32),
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
            
            "train_total_loss" : float(train_epoch_loss),
            "train_loss_cp" : float(train_epoch_per_target_loss[0]),
            "train_loss_cfx": float(train_epoch_per_target_loss[1]),
            "train_loss_cfy": float(train_epoch_per_target_loss[2]),
            "train_loss_cfz": float(train_epoch_per_target_loss[3]),
            
            "val_total_loss" : float(val_epoch_loss),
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
model.load_state_dict(best_model_state)
model.eval()
with torch.no_grad():
    # LOSSES
    plot_losses(
        train_losses=[history["train_loss"]["cp"], 
                      history["train_loss"]["cf_x"], 
                      history["train_loss"]["cf_y"], 
                      history["train_loss"]["cf_z"]],
        val_losses=[history["val_loss"]["cp"], 
                    history["val_loss"]["cf_x"], 
                    history["val_loss"]["cf_y"], 
                    history["val_loss"]["cf_z"]],
        target_names=["cp", "cf_x", "cf_y", "cf_z"],
        save_path=os.path.join(PLOT_PATH, "loss_history.png")
    )


    # R2
    plot_r2_scores(
        train_r2_scores=[history["train_r2"]["cp"], 
                         history["train_r2"]["cf_x"], 
                         history["train_r2"]["cf_y"], 
                         history["train_r2"]["cf_z"]],
        val_r2_scores=[history["val_r2"]["cp"], 
                       history["val_r2"]["cf_x"], 
                       history["val_r2"]["cf_y"], 
                       history["val_r2"]["cf_z"]],
        target_names=["cp", "cf_x", "cf_y", "cf_z"],
        save_path=os.path.join(PLOT_PATH, "node_target_R2.png")
    )
    
    
    
    # # PREDICTIONS VS TRUTH
    # plot_node_pred_vs_truth_gcn(
    #     model=model,
    #     data_loader=train_loader,
    #     target_names=node_targets,
    #     target_scaler=node_target_scaler,
    #     save_path=os.path.join(PLOT_PATH, "train_node_pred_vs_truth.png")
    # )

    # plot_global_pred_vs_truth_gcn(
    #     model=model,
    #     data_loader=train_loader,
    #     global_target_names=global_targets,
    #     node_feature_scaler=node_feature_scaler,
    #     node_target_scaler=node_target_scaler,
    #     global_feature_scaler=global_feature_scaler,
    #     save_path=os.path.join(PLOT_PATH, "train_global_pred_vs_truth.png")
    # )



    # plot_node_pred_vs_truth_gcn(
    #     model=model,
    #     data_loader=val_loader,
    #     target_names=node_targets,
    #     target_scaler=node_target_scaler,
    #     save_path=os.path.join(PLOT_PATH, "val_node_pred_vs_truth.png")
    # )

    # plot_global_pred_vs_truth_gcn(
    #     model=model,
    #     data_loader=val_loader,
    #     global_target_names=global_targets,
    #     node_feature_scaler=node_feature_scaler,
    #     node_target_scaler=node_target_scaler,
    #     global_feature_scaler=global_feature_scaler,
    #     save_path=os.path.join(PLOT_PATH, "val_global_pred_vs_truth.png")
    # )



    # plot_node_pred_vs_truth_gcn(
    #     model=model,
    #     data_loader=test_loader,
    #     target_names=node_targets,
    #     target_scaler=node_target_scaler,
    #     save_path=os.path.join(PLOT_PATH, "test_node_pred_vs_truth.png")
    # )

    # plot_global_pred_vs_truth_gcn(
    #     model=model,
    #     data_loader=test_loader,
    #     global_target_names=global_targets,
    #     node_feature_scaler=node_feature_scaler,
    #     node_target_scaler=node_target_scaler,
    #     global_feature_scaler=global_feature_scaler,
    #     save_path=os.path.join(PLOT_PATH, "test_global_pred_vs_truth.png")
    # )