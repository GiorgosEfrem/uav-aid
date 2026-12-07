from pathlib import Path

import pandas as pd



# LAMBDA_NODE = [0.5, 1.0, 1.5, 2.0]

# LAMBDA_EDGE = [1.5, 1.0, 0.5, 0.0]
lambda_node = 1.0
lambda_edge = 1.0
LAMBDA_CP = [0.5, 1.0, 1.5]
LAMBDA_CF = [1.5, 1.0, 0.5]

GRAPH_TYPE = "patch"
SEED = 42
N_SAMPLES = 100

MODEL_FILES_PATH = Path("/home/e/egiorgosm/uav-aid/ml_tasks/mpnn/model_files/")


mean_results = []
# for idx, lambda_node in enumerate(LAMBDA_NODE):
for idx, lambda_cp in enumerate(LAMBDA_CP):
    
    # lambda_edge = LAMBDA_EDGE[idx]
    lambda_cf = LAMBDA_CF[idx]
        
    results_file = (MODEL_FILES_PATH / 
                    f"{GRAPH_TYPE}_model_{N_SAMPLES}_folds_{SEED}_node_{lambda_node}_edge_{lambda_edge}_cp_{lambda_cp}_cf_{lambda_cf}" /
                    f"5fold_results_seed_{SEED}.csv")
    if not results_file.exists():
        print(f"Results file does not exist: {results_file}")
        continue
    
    results_df = pd.read_csv(results_file)
    
    # Average across folds
    means = results_df[
        [   "train_r2_cp", "train_r2_cfx", "train_r2_cfy", "train_r2_cfz",
            "train_loss_cp", "train_loss_cfx", "train_loss_cfy", "train_loss_cfz",
            "train_node_loss", "train_edge_loss", "train_total_loss",
            
            "val_r2_cp", "val_r2_cfx", "val_r2_cfy", "val_r2_cfz",
            "val_loss_cp", "val_loss_cfx", "val_loss_cfy", "val_loss_cfz",
            "val_node_loss", "val_edge_loss", "val_total_loss"
        ]
    ].mean()
    
    mean_results.append(means)
    mean_results[-1]["lambda_node"] = lambda_node
    mean_results[-1]["lambda_edge"] = lambda_edge


# Final dataframe
mean_results_df = pd.DataFrame(mean_results)

mean_results_df = mean_results_df[["lambda_node", "lambda_edge"] + [col for col in mean_results_df.columns if col not in ["lambda_node", "lambda_edge"]]]

mean_results_df.to_csv(MODEL_FILES_PATH / "ablations" / f"{GRAPH_TYPE}_model_lambdas_cp_cf_ablation_results.csv", index=False)