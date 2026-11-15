from pathlib import Path

import pandas as pd



N_SAMPLES = [100, 200, 400]

SEEDS = [42, 37, 11]

GRAPH_TYPE = "patch"

MODEL_FILES_PATH = Path("/home/e/egiorgosm/uav-aid/ml_tasks/mpnn/model_files/")

mean_results = []
for seed in SEEDS:
    
    for n_samples in N_SAMPLES:
        
        results_file = MODEL_FILES_PATH / f"{GRAPH_TYPE}_model_{n_samples}_folds_{seed}" / f"5fold_results_seed_{seed}.csv"
        if not results_file.exists():
            print(f"Results file does not exist: {results_file}")
            continue
        
        results_df = pd.read_csv(results_file)
        
        # R2 scores
        mean_test_r2_cp = results_df["test_r2_cp"].mean()
        mean_test_r2_cfx = results_df["test_r2_cfx"].mean()
        mean_test_r2_cfy = results_df["test_r2_cfy"].mean()
        mean_test_r2_cfz = results_df["test_r2_cfz"].mean()
        
        # Losses
        mean_test_loss_cp = results_df["test_loss_cp"].mean()
        mean_test_loss_cfx = results_df["test_loss_cfx"].mean()
        mean_test_loss_cfy = results_df["test_loss_cfy"].mean()
        mean_test_loss_cfz = results_df["test_loss_cfz"].mean()
        
        # Total losses
        mean_test_node_loss = results_df["test_node_loss"].mean()
        mean_test_edge_loss = results_df["test_edge_loss"].mean()
        mean_test_total_loss = results_df["test_total_loss"].mean()
        
        mean_results.append({
            "seed": seed,
            "n_samples": n_samples,
            "mean_test_r2_cp": mean_test_r2_cp,
            "mean_test_r2_cfx": mean_test_r2_cfx,
            "mean_test_r2_cfy": mean_test_r2_cfy,
            "mean_test_r2_cfz": mean_test_r2_cfz,
            "mean_test_loss_cp": mean_test_loss_cp,
            "mean_test_loss_cfx": mean_test_loss_cfx,
            "mean_test_loss_cfy": mean_test_loss_cfy,
            "mean_test_loss_cfz": mean_test_loss_cfz,
            "mean_test_node_loss": mean_test_node_loss,
            "mean_test_edge_loss": mean_test_edge_loss,
            "mean_test_total_loss": mean_test_total_loss
        })


# Save the mean results to a CSV file
mean_results_df = pd.DataFrame(mean_results)

print(mean_results_df)

# Average the results across seeds for each n_samples
mean_results_df = mean_results_df.groupby("n_samples")

print(mean_results_df)

mean_results_df = mean_results_df.mean()



mean_results_df.reset_index()



mean_results_df.to_csv(MODEL_FILES_PATH / f"{GRAPH_TYPE}_model_dataset_size_ablation_results.csv", index=False)