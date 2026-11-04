import time
import pickle as pkl
import json
import sys

import torch
from torch_geometric.loader import DataLoader
from torch_geometric.data import InMemoryDataset

from pathlib import Path

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from mpnn_model import MPNN_model
from mpnn_training_function import train_mpnn
from mpnn_utils import infer_mpnn_model
from mpnn_plots import plot_node_pred_vs_truth_mpnn, plot_global_pred_vs_truth_mpnn

from ml_tasks.common_utils import (set_seed,
                                   to_float,
                                   init_r2_acc,
                                   update_r2_acc,
                                   finalize_r2)
from ml_tasks.common_plots import plot_losses, plot_r2_scores
from ml_tasks.loss_functions import MSE_node_loss, MSE_edge_loss



NUM_SAMPLES = 100    # 100, 200, 400, 500
SEED = 42
set_seed(SEED)

DEVICE ='cuda' if torch.cuda.is_available() else 'cpu'
print(f"\nUsing device: {DEVICE}", flush=True)

EPOCHS = 120

MODEL_FOLDER_PATH = Path("/home/e/egiorgosm/uav-aid/ml_tasks/mpnn/model_files")
MODEL_FOLDER_PATH.mkdir(parents=True, exist_ok=True)

TRAINED_MODEL_FOLDER_PATH = MODEL_FOLDER_PATH / f"model_{NUM_SAMPLES}"
TRAINED_MODEL_FOLDER_PATH.mkdir(parents=True, exist_ok=True)

DATASETS_PATH = Path(f"/mnt/uavirc_a/groups/uavirc/Efrem/uav_aid_{NUM_SAMPLES}/data_splits/")

HYPERPARAMETERS_FILE = MODEL_FOLDER_PATH / "mpnn_hyperparameters.json"
with open(HYPERPARAMETERS_FILE, "r") as f:
    hp = json.load(f)

PLOT_PATH = TRAINED_MODEL_FOLDER_PATH / "figures"
PLOT_PATH.mkdir(parents=True, exist_ok=True)

# POLAR_PATH = TRAINED_MODEL_FOLDER_PATH / "polars"
# POLAR_PATH.mkdir(parents=True, exist_ok=True)


# Read feature and target names
print("\n1. Loading feature and target names...", flush=True)
with open(MODEL_FOLDER_PATH / "node_features.pkl", "rb") as f:
    node_features = pkl.load(f)
with open(MODEL_FOLDER_PATH / "node_targets.pkl", "rb") as f:
    node_targets = pkl.load(f)
with open(MODEL_FOLDER_PATH / "edge_features.pkl", "rb") as f:
    edge_features = pkl.load(f)
with open(MODEL_FOLDER_PATH / "global_features.pkl", "rb") as f:
    global_features = pkl.load(f)
with open(MODEL_FOLDER_PATH / "global_targets.pkl", "rb") as f:
    global_targets = pkl.load(f)
print("Done", flush=True)


# Load Datasets
print("\n2. Loading Datasets...", flush=True)
train_data, train_slices = torch.load(
    DATASETS_PATH / f"train_mpnn_{int(round(NUM_SAMPLES * 0.7))}_custom_dataset.pt",
    weights_only=False,
)
train_dataset = InMemoryDataset()
train_dataset.data = train_data
train_dataset.slices = train_slices

val_data, val_slices = torch.load(
    DATASETS_PATH / f"val_mpnn_{int(round(NUM_SAMPLES * 0.2))}_custom_dataset.pt",
    weights_only=False,
)
val_dataset = InMemoryDataset()
val_dataset.data = val_data
val_dataset.slices = val_slices

test_data, test_slices = torch.load(
    DATASETS_PATH / f"test_mpnn_{int(round(NUM_SAMPLES * 0.1))}_custom_dataset.pt",
    weights_only=False,
)
test_dataset = InMemoryDataset()
test_dataset.data = test_data
test_dataset.slices = test_slices
print("Done", flush=True)


print("\n3. Creating graph dataloaders...", flush=True)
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
print("\n4. Initializing the model, optimizer and scheduler...", flush=True)
model = MPNN_model(
    node_features=node_features,
    node_encoder_dims=[hp[f"node_encoder_dim_{i}"] 
                        for i in range(hp["node_encoder_layers"])],
    
    edge_features=edge_features,
    edge_encoder_dims=[hp[f"edge_encoder_dim_{i}"] 
                        for i in range(hp["edge_encoder_layers"])],
    
    global_features=global_features,
    
    mpnn_depth=hp["mpnn_depth"],
    message_hidden_dim=hp["message_hidden_dim"],
    update_hidden_dim=hp["update_hidden_dim"],
    aggr=hp["aggregation_function"],
    dropout_rate=hp["dropout_rate"],
    
    node_decoder_dims=[hp[f"node_decoder_dim_{i}"] 
                        for i in range(hp["node_decoder_layers"])],
    node_targets=node_targets
).to(DEVICE)


optimizer = torch.optim.Adam(
    model.parameters(), 
    lr=hp.get("learning_rate"), 
    weight_decay=hp.get("weight_decay")
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 
    factor=hp["scheduler_factor"], 
    patience=5
)
print("Done", flush=True)




################################## TRAIN THE MODEL ##################################
train_time_start = time.time()
print("\n5. Training the model....", flush=True)

history = {
    "train_total_loss": [],
    "train_node_loss": [],
    "train_edge_loss": [],
    
    "val_total_loss": [],
    "val_node_loss": [],
    "val_edge_loss": [],
    
    "train_loss": { "cp": [], "cf_x": [], "cf_y": [], "cf_z": []},
    "train_r2": { "cp": [], "cf_x": [], "cf_y": [], "cf_z": []},
    
    "val_loss": {"cp": [], "cf_x": [], "cf_y": [], "cf_z": []},
    "val_r2": {"cp": [], "cf_x": [], "cf_y": [], "cf_z": []}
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
         train_node_loss,
         train_edge_loss,
         train_epoch_per_target_loss) = train_mpnn(
             model=model,
             dataloader=train_loader,
             optimizer=optimizer,
             scheduler=None,
             device= DEVICE,
             is_training_enabled=True,
             lambda_node=hp["lambda_node"],
             lambda_edge=hp["lambda_edge"],
             lambdas=torch.tensor([hp["lambda_cp"],
                                   hp["lambda_cfx"],
                                   hp["lambda_cfy"],
                                   hp["lambda_cfz"]], 
                                  dtype=torch.float32),
             collect_metrics=True,
             r2_acc=train_r2_acc
        )
    
    
    # === VALIDATION ===
    with torch.no_grad():
        model.eval()
        
        (val_epoch_loss,
         val_node_loss,
         val_edge_loss,
         val_epoch_per_target_loss) = train_mpnn(
             model=model,
             dataloader=val_loader,
             optimizer=optimizer,
             scheduler=scheduler,
             device= DEVICE,
             is_training_enabled=False,
             lambda_node=hp["lambda_node"],
             lambda_edge=hp["lambda_edge"],
             lambdas=torch.tensor([hp["lambda_cp"],
                                   hp["lambda_cfx"],
                                   hp["lambda_cfy"],
                                   hp["lambda_cfz"]], 
                                  dtype=torch.float32),
             collect_metrics=True,
             r2_acc=val_r2_acc
        )
    
    # Finalize R2 per epoch
    r2_train = finalize_r2(train_r2_acc)
    r2_val = finalize_r2(val_r2_acc)
    
    
    # === Check for best model ===
    if val_epoch_loss < best_val_loss:    
        best_val_loss = val_epoch_loss
        
        best_metrics = {
            "epoch": epoch,
            
            "train_total_loss" : float(train_epoch_loss),
            "train_node_loss" : float(train_node_loss),
            "train_edge_loss" : float(train_edge_loss),
            "train_loss_cp" : float(train_epoch_per_target_loss[0]),
            "train_loss_cfx": float(train_epoch_per_target_loss[1]),
            "train_loss_cfy": float(train_epoch_per_target_loss[2]),
            "train_loss_cfz": float(train_epoch_per_target_loss[3]),
            
            "val_total_loss" : float(val_epoch_loss),
            "val_node_loss" : float(val_node_loss),
            "val_edge_loss" : float(val_edge_loss),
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
        
        best_model_state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }
        
    
    print(f"--- Training ---", flush=True)
    print(f"Train Total Loss     : {train_epoch_loss:.6f}", flush=True)
    print(f"Train Node Loss      : {train_node_loss:.6f}", flush=True)
    print(f"Train Edge Loss      : {train_edge_loss:.6f}", flush=True)
    print(f"Train per target loss: cp={train_epoch_per_target_loss[0]:.6f}, cf_x={train_epoch_per_target_loss[1]:.6f}, cf_y={train_epoch_per_target_loss[2]:.6f}, cf_z={train_epoch_per_target_loss[3]:.6f}")
    
    print(f"--- Validation ---", flush=True)
    print(f"Val Total Loss     : {val_epoch_loss:.6f}", flush=True)
    print(f"Val Node Loss      : {val_node_loss:.6f}", flush=True)
    print(f"Val Edge Loss      : {val_edge_loss:.6f}", flush=True)
    print(f"Val per target loss: cp={val_epoch_per_target_loss[0]:.6f}, cf_x={val_epoch_per_target_loss[1]:.6f}, cf_y={val_epoch_per_target_loss[2]:.6f}, cf_z={val_epoch_per_target_loss[3]:.6f}")
    print(flush=True)
    
    print(f"--- R2 Scores ---", flush=True)
    print(f"Train R² (Node)  : cp={r2_train['node_micro']['cp']:.3f}, cf_x={r2_train['node_micro']['cf_x']:.3f}, cf_y={r2_train['node_micro']['cf_y']:.3f}, cf_z={r2_train['node_micro']['cf_z']:.3f}")
    print(f"Val   R² (Node)  : cp={r2_val['node_micro']['cp']:.3f}, cf_x={r2_val['node_micro']['cf_x']:.3f}, cf_y={r2_val['node_micro']['cf_y']:.3f}, cf_z={r2_val['node_micro']['cf_z']:.3f}") 
    
    # === Scalar losses ===
    history["train_total_loss"].append(to_float(train_epoch_loss))
    history["train_node_loss"].append(to_float(train_node_loss))
    history["train_edge_loss"].append(to_float(train_edge_loss))
    
    history["val_total_loss"].append(to_float(val_epoch_loss))
    history["val_node_loss"].append(to_float(val_node_loss))
    history["val_edge_loss"].append(to_float(val_edge_loss))
        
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


print("\nSaving best model state!", flush=True)
best_model_path = TRAINED_MODEL_FOLDER_PATH / 'trained_model_state.pth'
torch.save(best_model_state, best_model_path)
print("Done", flush=True)    

history_path = TRAINED_MODEL_FOLDER_PATH / 'training_history.json'
with open(history_path, "w") as f:
    json.dump({
        k: {kk: [to_float(x) for x in vv] for kk, vv in v.items()} if isinstance(v, dict)
        else [to_float(x) for x in v]
        for k, v in history.items()
    }, f, indent=2)
print("Saved history to:", history_path)








################################## TEST & PLOTS ##################################
model.load_state_dict(best_model_state)
model.eval()

# INFER ON TEST SET
with torch.inference_mode():
    
    # Initialize r2 accumulators
    test_r2_acc = init_r2_acc(DEVICE, n_global=None, n_node=len(node_targets))
    
    test_loss = 0.0
    test_node_loss = 0.0
    test_edge_loss = 0.0
    test_per_target_loss = 0.0
    test_graph_count = 0
    
    for batch_data in test_loader:
        
        x_node = batch_data.x.to(DEVICE)
        x_global = batch_data.u.to(DEVICE)
        y_true = batch_data.y.to(DEVICE)
        edge_idx = batch_data.edge_index.to(DEVICE)
        edge_attr = batch_data.edge_attr.to(DEVICE)
        batch_idx = batch_data.batch.to(DEVICE)
        n_graphs = batch_data.num_graphs
        
        # Forward pass the batch
        node_pred, _ = infer_mpnn_model(
            model, 
            x_node, x_global, 
            edge_idx, edge_attr, 
            batch_idx,
            predict_global_targets=False
        )
        
        # Compute R2
        update_r2_acc(test_r2_acc,
                      y_global_pred=None, y_global_true=None,
                      y_node_pred=node_pred.detach(), y_node_true=y_true,
                      batch_index=batch_idx)
        
        # Compute losses
        (node_loss_batch, 
         node_per_target_loss_batch) = MSE_node_loss(
            y_pred=node_pred, 
            y_true=y_true,
            weights=torch.tensor([hp["lambda_cp"],
                                  hp["lambda_cfx"],
                                  hp["lambda_cfy"],
                                  hp["lambda_cfz"]], 
                                 dtype=torch.float32,
                                 device=DEVICE),
            batch_idx=batch_idx
        )
        (edge_loss_batch, 
         edge_per_target_loss_batch) = MSE_edge_loss(
            y_pred=node_pred, 
            y_true=y_true,
            edge_index=edge_idx, batch_idx=batch_idx,
            weights=torch.tensor([hp["lambda_cp"],
                                  hp["lambda_cfx"],
                                  hp["lambda_cfy"],
                                  hp["lambda_cfz"]], 
                                 dtype=torch.float32,
                                 device=DEVICE)
        )
        total_loss_batch = (hp["lambda_node"] *  node_loss_batch) + (hp["lambda_edge"] * edge_loss_batch)
        
        test_loss += total_loss_batch.item() * n_graphs
        test_node_loss += node_loss_batch.item() * n_graphs
        test_edge_loss += edge_loss_batch.item() * n_graphs
        test_per_target_loss += (
            (node_per_target_loss_batch + edge_per_target_loss_batch)
        ).detach().cpu().numpy() * n_graphs
        test_graph_count += n_graphs
    
    test_loss /= test_graph_count
    test_node_loss /= test_graph_count
    test_edge_loss /= test_graph_count
    test_per_target_loss /= test_graph_count
    
    test_r2 = finalize_r2(test_r2_acc)
    
    best_metrics["test_total_loss"] = float(test_loss)
    best_metrics["test_node_loss"] = float(test_node_loss)
    best_metrics["test_edge_loss"] = float(test_edge_loss)
    best_metrics["test_loss_cp"] = float(test_per_target_loss[0])
    best_metrics["test_loss_cfx"] = float(test_per_target_loss[1])
    best_metrics["test_loss_cfy"] = float(test_per_target_loss[2])
    best_metrics["test_loss_cfz"] = float(test_per_target_loss[3])
    best_metrics["test_r2_cp"] = float(test_r2["node_micro"]["cp"])
    best_metrics["test_r2_cfx"] = float(test_r2["node_micro"]["cf_x"])
    best_metrics["test_r2_cfy"] = float(test_r2["node_micro"]["cf_y"])
    best_metrics["test_r2_cfz"] = float(test_r2["node_micro"]["cf_z"])
    
    best_metrics_path = TRAINED_MODEL_FOLDER_PATH / 'trained_state_results.json'
    with open(best_metrics_path, "w") as f:
        json.dump(best_metrics, f, indent=4)


# PLOTS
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
        save_path=PLOT_PATH / "loss_history.png"
    )
    
    plot_losses(
        train_losses=[history["train_node_loss"], 
                      history["train_edge_loss"]],
        val_losses=[history["val_node_loss"], 
                    history["val_edge_loss"]],
        target_names=["node_loss", "edge_loss"],
        save_path=PLOT_PATH / "node_edge_loss_history.png"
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
        save_path=PLOT_PATH / "node_target_R2.png"
    )
    
    
    # # PREDICTIONS VS TRUTH
    # plot_node_pred_vs_truth_mpnn(
    #     model=model,
    #     data_loader=train_loader,
    #     target_names=node_targets,
    #     target_scaler=node_target_scaler,   
    #     save_path=PLOT_PATH / "train_node_pred_vs_truth.png"
    # )

    # plot_global_pred_vs_truth_mpnn(
    #     model=model,
    #     data_loader=train_loader,
    #     global_target_names=global_targets,
    #     node_feature_scaler=node_feature_scaler,
    #     node_target_scaler=node_target_scaler,
    #     global_feature_scaler=global_feature_scaler,
    #     save_path=PLOT_PATH / "train_global_pred_vs_truth.png"
    # )



    # plot_node_pred_vs_truth_mpnn(
    #     model=model,
    #     data_loader=val_loader,
    #     target_names=node_targets,
    #     target_scaler=node_target_scaler,
    #     save_path=PLOT_PATH / "val_node_pred_vs_truth.png"
    # )

    # plot_global_pred_vs_truth_mpnn(
    #     model=model,
    #     data_loader=val_loader,
    #     global_target_names=global_targets,
    #     node_feature_scaler=node_feature_scaler,
    #     node_target_scaler=node_target_scaler,
    #     global_feature_scaler=global_feature_scaler,
    #     save_path=PLOT_PATH / "val_global_pred_vs_truth.png"
    # )



    # plot_node_pred_vs_truth_mpnn(
    #     model=model,
    #     data_loader=test_loader,
    #     target_names=node_targets,
    #     target_scaler=node_target_scaler,
    #     save_path=PLOT_PATH / "test_node_pred_vs_truth.png"
    # )

    # plot_global_pred_vs_truth_mpnn(
    #     model=model,
    #     data_loader=test_loader,
    #     global_target_names=global_targets,
    #     node_feature_scaler=node_feature_scaler,
    #     node_target_scaler=node_target_scaler,
    #     global_feature_scaler=global_feature_scaler,
    #     save_path=PLOT_PATH / "test_global_pred_vs_truth.png"
    # )