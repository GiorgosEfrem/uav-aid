import pandas as pd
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
from torch_geometric.data import InMemoryDataset

from mpnn_model import MPNN_model
from mpnn_training_function import train_mpnn

from ml_tasks.common_utils import (set_seed,
                                   init_r2_acc,
                                   finalize_r2)

import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner, PatientPruner




################################## OPTUNA OBJECTIVE ##################################
def objective(
    trial,
    node_features, node_targets,
    edge_features,
    global_features,
    train_dataset, val_dataset,
    seed):
        
        set_seed(seed)
        
        #### OPTIMIZATION CONSTANTS ####
        LAMBDAS_NODE = torch.tensor([1.0, 1.0, 1.0, 1.0], 
                                    dtype=torch.float32)
        AGGR = "add"  # Aggregation method for message passing
        
        #### OPTIMIZATION PARAMETERS ####
        node_encoder_num_layers = trial.suggest_int("node_encoder_layers", 1, 3)
        node_encoder_dims = [trial.suggest_categorical(f"node_encoder_dim_{i}", [32, 64, 96, 128, 192, 256])
                             for i in range(node_encoder_num_layers)]
        
        edge_encoder_num_layers = trial.suggest_int("edge_encoder_layers", 1, 3)
        edge_encoder_dims = [trial.suggest_categorical(f"edge_encoder_dim_{i}", [32, 64, 96, 128, 192, 256])
                             for i in range(edge_encoder_num_layers)]
        
        mpnn_depth = trial.suggest_int("mpnn_depth", 2, 6)
        message_hidden_dim = trial.suggest_categorical("message_hidden_dim", [32, 64, 96, 128, 192, 256])
        update_hidden_dim = trial.suggest_categorical("update_hidden_dim", [32, 64, 96, 128, 192, 256])
        
        dropout_rate = trial.suggest_categorical("dropout_rate", [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3])
        
        node_decoder_num_layers = trial.suggest_int("node_decoder_layers", 1, 3)
        node_decoder_dims = [trial.suggest_categorical(f"node_decoder_dim_{i}", [32, 64, 96, 128, 192, 256])
                             for i in range(node_decoder_num_layers)]
        
        #### ADAM PARAMETERS ####
        learning_rate = trial.suggest_float("learning_rate", 3e-5, 3e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-7, 1e-3, log=True)
        batch_size = trial.suggest_categorical("batch_size", [4, 8, 16, 32])
        
        #### SCHEDULER PARAMETERS ####
        scheduler_factor = trial.suggest_float("scheduler_factor", 0.1, 0.8)
        
        
        ########################################### BUILD DATALOADERS ###########################################
        print("\nCreating dataloaders...", flush=True)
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
        print("\nInitializing the model, optimizer and scheduler...", flush=True)
        model = MPNN_model(
            node_features=node_features,
            node_encoder_dims=node_encoder_dims,
            
            edge_features=edge_features,
            edge_encoder_dims=edge_encoder_dims,
            
            global_features=global_features,
            
            mpnn_depth=mpnn_depth,
            message_hidden_dim=message_hidden_dim,
            update_hidden_dim=update_hidden_dim,
            aggr=AGGR,
            dropout_rate=dropout_rate,
            
            node_decoder_dims=node_decoder_dims,
            node_targets=node_targets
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
            "train_node_loss": None,
            "train_edge_loss": None,
            "train_loss_cp": None, 
            "train_loss_cf_x": None,
            "train_loss_cf_y": None,
            "train_loss_cf_z": None,
            "train_r2_cp": None, 
            "train_r2_cf_x": None,
            "train_r2_cf_y": None,
            "train_r2_cf_z": None,  
            
            "val_total_loss": None,
            "val_node_loss": None,
            "val_edge_loss": None,
            "val_loss_cp": None, 
            "val_loss_cf_x": None,
            "val_loss_cf_y": None,
            "val_loss_cf_z": None,
            "val_r2_cp": None, 
            "val_r2_cf_x": None,
            "val_r2_cf_y": None,
            "val_r2_cf_z": None,
        }
        
        best_val_loss = float('inf')
        best_epoch = None
        
        try:
            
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
                        lambdas=LAMBDAS_NODE,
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
                        device=DEVICE,
                        is_training_enabled=False,
                        lambda_node=LAMBDA_NODE,
                        lambda_edge=LAMBDA_EDGE,
                        lambdas=LAMBDAS_NODE,
                        collect_metrics=True,
                        r2_acc=val_r2_acc
                    )
                
                # Finalize R2 per epoch
                r2_train = finalize_r2(train_r2_acc)
                r2_val = finalize_r2(val_r2_acc)
                
                
                print(f"--- Training ---", flush=True)
                print(f"Train Total Loss    : {train_epoch_loss:.6f}", flush=True)
                print(f"Train Node Loss     : {train_node_loss:.6f}", flush=True)
                print(f"Train Edge Loss     : {train_edge_loss:.6f}", flush=True)
                print(f"Train per target loss: cp={train_epoch_per_target_loss[0]:.6f}, cf_x={train_epoch_per_target_loss[1]:.6f}, cf_y={train_epoch_per_target_loss[2]:.6f}, cf_z={train_epoch_per_target_loss[3]:.6f}")
                
                print(f"--- Validation ---", flush=True)
                print(f"Val Total Loss    : {val_epoch_loss:.6f}", flush=True)
                print(f"Val Node Loss     : {val_node_loss:.6f}", flush=True)
                print(f"Val Edge Loss     : {val_edge_loss:.6f}", flush=True)
                print(f"Val per target loss: cp={val_epoch_per_target_loss[0]:.6f}, cf_x={val_epoch_per_target_loss[1]:.6f}, cf_y={val_epoch_per_target_loss[2]:.6f}, cf_z={val_epoch_per_target_loss[3]:.6f}")
                
                print(f"--- R2 Scores ---", flush=True)
                print(f"Train R² (Node)  : cp={r2_train['node_micro']['cp']:.3f}, cf_x={r2_train['node_micro']['cf_x']:.3f}, cf_y={r2_train['node_micro']['cf_y']:.3f}, cf_z={r2_train['node_micro']['cf_z']:.3f}", flush=True)
                print(f"Val   R² (Node)  : cp={r2_val['node_micro']['cp']:.3f}, cf_x={r2_val['node_micro']['cf_x']:.3f}, cf_y={r2_val['node_micro']['cf_y']:.3f}, cf_z={r2_val['node_micro']['cf_z']:.3f}", flush=True)
                
                epoch_time_taken = time.time() - epoch_start_time
                print(f"Time taken to execute epoch: {epoch_time_taken:.2f} sec", flush=True)
                
                
                # Report to Optuna
                trial.report(val_epoch_loss, step=epoch-1)
                
                if trial.should_prune():
                    trial.set_user_attr("pruned_epoch", epoch)
                    raise optuna.TrialPruned()
                
                if val_epoch_loss < best_val_loss:
                    best_val_loss = val_epoch_loss
                    best_epoch = epoch
                    
                    # Save best metrics at that point
                    best_metrics = {
                        "epoch": epoch,
                        
                        "train_total_loss": train_epoch_loss,
                        "train_node_loss" : train_node_loss,
                        "train_edge_loss" : train_edge_loss,
                        "train_loss_cp": train_epoch_per_target_loss[0],
                        "train_loss_cf_x": train_epoch_per_target_loss[1],
                        "train_loss_cf_y": train_epoch_per_target_loss[2],
                        "train_loss_cf_z": train_epoch_per_target_loss[3],
                        "train_r2_cp": r2_train['node_micro']['cp'],
                        "train_r2_cf_x": r2_train['node_micro']['cf_x'],
                        "train_r2_cf_y": r2_train['node_micro']['cf_y'],
                        "train_r2_cf_z": r2_train['node_micro']['cf_z'],
                        
                        "val_total_loss": val_epoch_loss,
                        "val_node_loss" : val_node_loss,
                        "val_edge_loss" : val_edge_loss,
                        "val_loss_cp": val_epoch_per_target_loss[0],
                        "val_loss_cf_x": val_epoch_per_target_loss[1],
                        "val_loss_cf_y": val_epoch_per_target_loss[2],
                        "val_loss_cf_z": val_epoch_per_target_loss[3],
                        "val_r2_cp": r2_val['node_micro']['cp'],
                        "val_r2_cf_x": r2_val['node_micro']['cf_x'],
                        "val_r2_cf_y": r2_val['node_micro']['cf_y'],
                        "val_r2_cf_z": r2_val['node_micro']['cf_z'],
                    }
                    
                
                for metric, value in best_metrics.items():
                    trial.set_user_attr(metric, float(value))
            
            print("\nTraining complete!", flush=True)    
            print(f"Best epoch: {best_epoch}", flush=True)
            print(f"[TIMER] Trial took: {time.time() - train_time_start:.2f} sec", flush=True)
            
            return best_val_loss
        
        finally:
            
            del model, optimizer, scheduler, train_loader, val_loader
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


    
    
    
    
    
    



################################## OPTUNA OPTIMIZATION ##################################
if __name__ == "__main__":
    
    NUM_SAMPLES = 200
    SEED = 42
    
    DEVICE ='cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {DEVICE}", flush=True)

    EPOCHS = 120

    MODEL_FOLDER_PATH = REPO_ROOT / "ml_tasks/mpnn/model_files"
    MODEL_FOLDER_PATH.mkdir(parents=True, exist_ok=True)
    
    OPTIMIZATION_FOLDER_PATH = MODEL_FOLDER_PATH / "optimization"
    OPTIMIZATION_FOLDER_PATH.mkdir(parents=True, exist_ok=True)
        
    DATASETS_PATH = Path(f"/mnt/uavirc_a/groups/uavirc/Efrem/uav_aid_{NUM_SAMPLES}/data_splits")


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

    # Load scalers
    print("\n2. Loading scalers...", flush=True)
    node_feature_scaler = torch.load(
        MODEL_FOLDER_PATH / f"model_{NUM_SAMPLES}" / "node_feature_scaler.pth",
        weights_only=False
    )
    node_target_scaler = torch.load(
        MODEL_FOLDER_PATH / f"model_{NUM_SAMPLES}" / "node_target_scaler.pth",
        weights_only=False
    )
    edge_feature_scaler = torch.load(
        MODEL_FOLDER_PATH / f"model_{NUM_SAMPLES}" / "edge_feature_scaler.pth",
        weights_only=False
    )
    global_feature_scaler = torch.load(
        MODEL_FOLDER_PATH / f"model_{NUM_SAMPLES}" / "global_feature_scaler.pth",
        weights_only=False
    )
    print("Done", flush=True)
    
    # Load Datasets
    print("\n3. Loading Datasets...", flush=True)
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


    
    

    optuna_file = "sqlite:///" + str(OPTIMIZATION_FOLDER_PATH / "optuna_mpnn_study.db")
    study_name = "base_MPNN_hyperparameter_optimization"

    os.environ.setdefault("OPTUNA_SQLITE_JOURNAL_MODE", "WAL")
    os.environ.setdefault("OPTUNA_SQLITE_BUSY_TIMEOUT",  "30000")
    
    
    TOTAL_TARGET_TRIALS = 200
    EXPLORATION_TRIALS = 25

    sampler = TPESampler(
        seed=SEED,
        n_startup_trials=EXPLORATION_TRIALS, 
        multivariate=True,
        group=True)  # Explore more
    
    base_pruner = MedianPruner(
        n_startup_trials=EXPLORATION_TRIALS,
        n_warmup_steps=20,   # Do not prune before epoch 20
        interval_steps=5,   # Check every 5 epochs
        n_min_trials=5,   # require enough peer trials at that step
    )

    pruner = PatientPruner(
        wrapped_pruner=base_pruner,
        patience=8,
        min_delta=1e-5,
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
        lambda trial: objective(
            trial,
            node_features=node_features,
            node_targets=node_targets,
            global_features=global_features,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            seed=SEED),
        n_trials=remaining,
        show_progress_bar=True,
        catch=torch.cuda.OutOfMemoryError
    )

    print("Best_Trial:")
    print(study.best_trial.params)


    optimal_params_path = OPTIMIZATION_FOLDER_PATH / 'optimal_mpnn_hyperparameters.json'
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
    df.to_csv(OPTIMIZATION_FOLDER_PATH / 'optimization_results.csv', index=False)
    print("Saved Optuna results")


