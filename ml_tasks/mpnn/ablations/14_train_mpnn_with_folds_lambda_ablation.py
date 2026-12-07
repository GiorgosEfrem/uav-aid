import time
import pandas as pd
import pickle as pkl
import json
import sys
import gc
import argparse

import torch
from torch_geometric.loader import DataLoader
from torch_geometric.data import InMemoryDataset

from pathlib import Path

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from ml_tasks.mpnn.mpnn_model import MPNN_model
from ml_tasks.mpnn.mpnn_training_function import train_mpnn
from ml_tasks.mpnn.mpnn_utils import infer_mpnn_model

from ml_tasks.common_utils import (set_seed,
                                   init_r2_acc,
                                   update_r2_acc,
                                   finalize_r2)

from ml_tasks.loss_functions import MSE_node_loss, MSE_edge_loss



NUM_SAMPLES = [100]

parser = argparse.ArgumentParser(description="Train MPNN models on UAV-AID datasets with nested folds.")
parser.add_argument("--seed",
                    type=int,
                    default=42,
                    choices=[42, 37, 11],
                    help="Random seed for reproducibility.")
parser.add_argument("--graph_type",
                    type=str,
                    default="patch",
                    choices=["custom", "cfd", "patch"],
                    help="Type of graph data to process.")
parser.add_argument("--lambda_node",
                    default=1.0,
                    type=float,
                    help="Weight for the node loss in the total loss function.")
parser.add_argument("--lambda_edge",
                    default=1.0,
                    type=float,
                    help="Weight for the edge loss in the total loss function.")
parser.add_argument("--lambda_cp",
                    default=1.0,
                    type=float,
                    help="Weight for the node loss in the total loss function.")
parser.add_argument("--lambda_cf",
                    default=1.0,
                    type=float,
                    help="Weight for the edge loss in the total loss function.")


args = parser.parse_args()
SEED = args.seed
GRAPH_TYPE = args.graph_type
LAMBDA_NODE = args.lambda_node
LAMBDA_EDGE = args.lambda_edge
LAMBDA_CP = args.lambda_cp
LAMBDA_CF = args.lambda_cf


DEVICE ='cuda' if torch.cuda.is_available() else 'cpu'
print(f"\nUsing device: {DEVICE}", flush=True)

EPOCHS = 90

MODEL_FOLDER_PATH = Path("/home/e/egiorgosm/uav-aid/ml_tasks/mpnn/model_files")
MODEL_FOLDER_PATH.mkdir(parents=True, exist_ok=True)

for num_samples in NUM_SAMPLES:
    
    TRAINED_MODEL_FOLDER_PATH = MODEL_FOLDER_PATH / f"{GRAPH_TYPE}_model_{num_samples}_folds_{SEED}_node_{LAMBDA_NODE}_edge_{LAMBDA_EDGE}_cp_{LAMBDA_CP}_cf_{LAMBDA_CF}"
    TRAINED_MODEL_FOLDER_PATH.mkdir(parents=True, exist_ok=True)
    
    DATASETS_PATH = Path(f"/mnt/uavirc_a/groups/uavirc/Efrem/uav_aid_{num_samples}/data_splits/{GRAPH_TYPE}_folds_{SEED}/")

    HYPERPARAMETERS_FILE = MODEL_FOLDER_PATH / "mpnn_hyperparameters.json"
    with open(HYPERPARAMETERS_FILE, "r") as f:
        hp = json.load(f)


    # Read feature and target names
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


    fold_results = []

    for k in range(5):
        
        set_seed(SEED)
        
        print(f"\n=== {num_samples} wings | Fold {k+1}/{5} ===", flush=True)
        fold_start_time = time.time()
        
        # Load Datasets
        train_data, train_slices = torch.load(
            DATASETS_PATH / f"train_mpnn_{int(round(num_samples * 0.8 * 0.9))}_{GRAPH_TYPE}_dataset_fold_{k}.pt",
            weights_only=False,
        )
        train_dataset = InMemoryDataset()
        train_dataset.data = train_data
        train_dataset.slices = train_slices

        val_data, val_slices = torch.load(
            DATASETS_PATH / f"val_mpnn_{int(round(num_samples * 0.2 * 0.9))}_{GRAPH_TYPE}_dataset_fold_{k}.pt",
            weights_only=False,
        )
        val_dataset = InMemoryDataset()
        val_dataset.data = val_data
        val_dataset.slices = val_slices
        
        # Create DataLoaders for training and testing
        train_loader = DataLoader(train_dataset, batch_size=hp["batch_size"], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=hp["batch_size"], shuffle=False)
        
        
        # Initializing the model, optimizer, and scheduler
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
        
        
        best_val_loss = float('inf')
        
        # Train for a fixed number of epochs; the test fold is never used for model selection.
        for epoch in range(1, EPOCHS + 1):
            
            print(f"\n=== Epoch {epoch}/{EPOCHS} ===", flush=True)
            epoch_start_time = time.time()
            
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
                    lambda_node=LAMBDA_NODE,
                    lambda_edge=LAMBDA_EDGE,
                    lambdas=torch.tensor([LAMBDA_CP,
                                          LAMBDA_CF,
                                          LAMBDA_CF,
                                          LAMBDA_CF], 
                                          dtype=torch.float32),
                    collect_metrics=True,
                    r2_acc=train_r2_acc
                )
            
            # === TEST ===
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
                    lambda_node=LAMBDA_NODE,
                    lambda_edge=LAMBDA_EDGE,
                    lambdas=torch.tensor([LAMBDA_CP,
                                          LAMBDA_CF,
                                          LAMBDA_CF,
                                          LAMBDA_CF], 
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
                
                best_metrics_fold = {
                    "fold": k,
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
            
            
            print(f"--- Training (fold {k}) ---", flush=True)
            print(f"Train Total Loss     : {train_epoch_loss:.6f}", flush=True)
            print(f"Train Node Loss      : {train_node_loss:.6f}", flush=True)
            print(f"Train Edge Loss      : {train_edge_loss:.6f}", flush=True)
            print(f"Train per target loss: cp={train_epoch_per_target_loss[0]:.6f}, cf_x={train_epoch_per_target_loss[1]:.6f}, cf_y={train_epoch_per_target_loss[2]:.6f}, cf_z={train_epoch_per_target_loss[3]:.6f}")
            
            print(f"--- Validation (fold {k}) ---", flush=True)
            print(f"Val Total Loss     : {val_epoch_loss:.6f}", flush=True)
            print(f"Val Node Loss      : {val_node_loss:.6f}", flush=True)
            print(f"Val Edge Loss      : {val_edge_loss:.6f}", flush=True)
            print(f"Val per target loss: cp={val_epoch_per_target_loss[0]:.6f}, cf_x={val_epoch_per_target_loss[1]:.6f}, cf_y={val_epoch_per_target_loss[2]:.6f}, cf_z={val_epoch_per_target_loss[3]:.6f}")
            print(flush=True)
            
            print(f"--- R2 Scores (fold {k}) ---", flush=True)
            print(f"Train R² (Node)  : cp={r2_train['node_micro']['cp']:.3f}, cf_x={r2_train['node_micro']['cf_x']:.3f}, cf_y={r2_train['node_micro']['cf_y']:.3f}, cf_z={r2_train['node_micro']['cf_z']:.3f}")
            print(f"Val   R² (Node)  : cp={r2_val['node_micro']['cp']:.3f}, cf_x={r2_val['node_micro']['cf_x']:.3f}, cf_y={r2_val['node_micro']['cf_y']:.3f}, cf_z={r2_val['node_micro']['cf_z']:.3f}") 
            
            epoch_time_taken = time.time() - epoch_start_time
            print(f"Time to execute epoch: {epoch_time_taken:.2f} sec", flush=True)
            
        
        print(f"\nFold {k} Training complete!", flush=True)
        print(f"\n[TIMER] Fold training took: {time.time() - fold_start_time:.2f} sec", flush=True)
        
        
        # We have different test datasets for each fold because the data had to be scaled based on a Standard scaler fitted on the training set of each fold.
        test_data, test_slices = torch.load(
            DATASETS_PATH / f"test_mpnn_{int(round(num_samples * 0.1))}_{GRAPH_TYPE}_dataset_fold_{k}.pt",
            weights_only=False,
        )
        test_dataset = InMemoryDataset()
        test_dataset.data = test_data
        test_dataset.slices = test_slices
        
        test_loader = DataLoader(test_dataset, batch_size=hp["batch_size"], shuffle=False)
        
        
        # INFER ON TEST SET
        model.load_state_dict(best_model_state)
        model.eval()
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
                    weights=torch.tensor([LAMBDA_CP,
                                          LAMBDA_CF,
                                          LAMBDA_CF,
                                          LAMBDA_CF],
                                          dtype=torch.float32,
                                          device=DEVICE),
                    batch_idx=batch_idx
                )
                (edge_loss_batch, 
                 edge_per_target_loss_batch) = MSE_edge_loss(
                    y_pred=node_pred, 
                    y_true=y_true,
                    edge_index=edge_idx, batch_idx=batch_idx,
                    weights=torch.tensor([LAMBDA_CP,
                                          LAMBDA_CF,
                                          LAMBDA_CF,
                                          LAMBDA_CF], 
                                          dtype=torch.float32,
                                          device=DEVICE)
                )
                total_loss_batch = (LAMBDA_NODE *  node_loss_batch) + (LAMBDA_EDGE * edge_loss_batch)
                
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
            
            best_metrics_fold["test_total_loss"] = float(test_loss)
            best_metrics_fold["test_node_loss"] = float(test_node_loss)
            best_metrics_fold["test_edge_loss"] = float(test_edge_loss)
            best_metrics_fold["test_loss_cp"] = float(test_per_target_loss[0])
            best_metrics_fold["test_loss_cfx"] = float(test_per_target_loss[1])
            best_metrics_fold["test_loss_cfy"] = float(test_per_target_loss[2])
            best_metrics_fold["test_loss_cfz"] = float(test_per_target_loss[3])
            best_metrics_fold["test_r2_cp"] = float(test_r2["node_micro"]["cp"])
            best_metrics_fold["test_r2_cfx"] = float(test_r2["node_micro"]["cf_x"])
            best_metrics_fold["test_r2_cfy"] = float(test_r2["node_micro"]["cf_y"])
            best_metrics_fold["test_r2_cfz"] = float(test_r2["node_micro"]["cf_z"])
            
        
        # Save best model state for this fold
        fold_results.append(best_metrics_fold)
        
        # Clear GPU memory
        del model, optimizer, scheduler, train_loader, val_loader, test_loader
        del train_dataset, val_dataset, test_dataset
        del train_data, val_data, test_data
        del best_model_state
        gc.collect()
        torch.cuda.empty_cache()



    # Report mean test metrics over the five folds
    results_df = pd.DataFrame(fold_results)
    results_df.to_csv(
        TRAINED_MODEL_FOLDER_PATH / f"5fold_results_seed_{SEED}.csv",
        index=False
    )

    mean_results_df = results_df.drop(columns="fold").mean()
    mean_results_df.to_csv(
        TRAINED_MODEL_FOLDER_PATH / f"5fold_mean_results_seed_{SEED}.csv",
        index=False
    )

    print(f"\n=== Mean test metrics | {num_samples} wings | seed {SEED} ===")
    print(f"{'Target':<8} {'Mean loss':>14} {'Mean R2':>12}")

    print(f"{'cp':<8} {mean_results_df['test_loss_cp']:>14.6f} {mean_results_df['test_r2_cp']:>12.4f}")
    print(f"{'cf_x':<8} {mean_results_df['test_loss_cfx']:>14.6f} {mean_results_df['test_r2_cfx']:>12.4f}")
    print(f"{'cf_y':<8} {mean_results_df['test_loss_cfy']:>14.6f} {mean_results_df['test_r2_cfy']:>12.4f}")
    print(f"{'cf_z':<8} {mean_results_df['test_loss_cfz']:>14.6f} {mean_results_df['test_r2_cfz']:>12.4f}")
