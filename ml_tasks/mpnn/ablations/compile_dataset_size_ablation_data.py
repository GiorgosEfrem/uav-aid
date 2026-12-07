from pathlib import Path

import pandas as pd



N_SAMPLES = [100, 200, 400]

SEEDS = [42, 37, 11]

GRAPH_TYPE = "patch"

MODEL_FILES_PATH = Path("/home/e/egiorgosm/uav-aid/ml_tasks/mpnn/model_files/")


mean_results = []
for n_samples in N_SAMPLES:
    
    mean_seed_results_over_folds = []    
    for seed in SEEDS:  
        
        results_file = MODEL_FILES_PATH / f"{GRAPH_TYPE}_model_{n_samples}_folds_{seed}" / f"5fold_results_seed_{seed}.csv"
        if not results_file.exists():
            print(f"Results file does not exist: {results_file}")
            continue
        
        results_df = pd.read_csv(results_file)
        
        # Average across folds for each seed
        seed_means = results_df[
            [   "train_r2_cp", "train_r2_cfx", "train_r2_cfy", "train_r2_cfz",
                "train_loss_cp", "train_loss_cfx", "train_loss_cfy", "train_loss_cfz",
                "train_node_loss", "train_edge_loss", "train_total_loss",
                
                "val_r2_cp", "val_r2_cfx", "val_r2_cfy", "val_r2_cfz",
                "val_loss_cp", "val_loss_cfx", "val_loss_cfy", "val_loss_cfz",
                "val_node_loss", "val_edge_loss", "val_total_loss"
            ]
        ].mean()

        mean_seed_results_over_folds.append(seed_means)
        
    # Average across seeds
    mean_results_over_seeds = pd.DataFrame(mean_seed_results_over_folds).mean()    
    
    # Add sample size
    mean_results_over_seeds["n_samples"] = n_samples
    
    mean_results.append(mean_results_over_seeds)


# Final dataframe
mean_results_df = pd.DataFrame(mean_results)

# Change the order of columns to have n_samples first
# Put n_samples first
mean_results_df = mean_results_df[
    ["n_samples"] + [col for col in mean_results_df.columns if col != "n_samples"]
]

print(mean_results_df)
mean_results_df.to_csv(MODEL_FILES_PATH / "ablations" / f"{GRAPH_TYPE}_model_dataset_size_ablation_results.csv", index=False)