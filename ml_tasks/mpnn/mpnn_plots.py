import numpy as np
import torch
import matplotlib.pyplot as plt
import sys
from pathlib import Path

from mpnn_utils import infer_mpnn_model

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.plot_config import configure_matplotlib

configure_matplotlib()

def plot_pred_vs_truth_mpnn(
    model,
    data_loader,
    node_target_names,
    global_target_names,
    node_feature_scaler,
    node_target_scaler,
    global_feature_scaler,
    save_path_node=None,
    save_path_global=None):
    
    model.eval()
    
    node_true_unsc = []
    node_pred_unsc = []
    
    global_true_list = []
    global_pred_list = []
    
    with torch.no_grad():
        device = next(model.parameters()).device
        
        for batch_data in data_loader:
            x_node = batch_data.x.to(device)
            x_global = batch_data.u.to(device)
            y_true = batch_data.y.to(device)
            y_global = batch_data.y_global.to(device)
            edge_idx = batch_data.edge_index.to(device)
            edge_attr = batch_data.edge_attr.to(device)
            batch_idx  = batch_data.batch.to(device)
            
            # Forward pass
            node_pred_batch, global_pred_batch = infer_mpnn_model(
                model,
                x_node, x_global, 
                edge_idx, edge_attr, 
                batch_idx,
                predict_global_targets=True,
                node_feature_scaler=node_feature_scaler,
                node_target_scaler=node_target_scaler,
                global_feature_scaler=global_feature_scaler
            )
            
            node_true_unsc.append(node_target_scaler.inverse_transform(y_true.detach().cpu().numpy()))
            node_pred_unsc.append(node_target_scaler.inverse_transform(node_pred_batch.detach().cpu().numpy()))
            
            global_true_list.append(y_global.detach().cpu().numpy())
            global_pred_list.append(global_pred_batch)
            
    # concatenate along batch dimension
    node_true = np.concatenate(node_true_unsc, axis=0)
    node_pred = np.concatenate(node_pred_unsc, axis=0)
    
    global_pred = np.concatenate(global_pred_list, axis=0)
    global_true = np.concatenate(global_true_list, axis=0)
    
    
    
    #### node targets pred vs truth plots ####
    node_num_targets = len(node_target_names)
    fig, axes = plt.subplots(
        1,
        node_num_targets,
        figsize=(5 * node_num_targets, 4),
        squeeze=False,
    )
    
    axes = axes[0]  # 1D list
    
    for i, ax in enumerate(axes):
        x = node_true[:, i]
        y = node_pred[:, i]
        
        # R² for this target
        ss_res = np.sum((y - x) ** 2)
        ss_tot = np.sum((x - x.mean()) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        
        lo = float(min(x.min(), y.min()))
        hi = float(max(x.max(), y.max()))
        
        ax.scatter(x, y, 
                   s=8, 
                   alpha=0.4, 
                   label="Predictions")
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.0, label="Ideal Fit")
        
        ax.set_xlabel("True value [-]")
        ax.set_ylabel("Predicted value [-]")
        if node_target_names[i] == "cp":
            title = f"$c_p$: (R² = {r2:.3f})"
        elif node_target_names[i] == "cf_x":
            title = f"$c_{{f_x}}$: (R² = {r2:.3f})"
        elif node_target_names[i] == "cf_y":
            title = f"$c_{{f_y}}$: (R² = {r2:.3f})"
        elif node_target_names[i] == "cf_z":
            title = f"$c_{{f_z}}$: (R² = {r2:.3f})"
        
        ax.set_title(title)
        
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
    
    fig.tight_layout()
    fig.savefig(save_path_node, dpi=300, bbox_inches="tight")
    plt.close(fig)
    
    
    
    
    #### Global targets pred vs truth plots ####
    num_global_targets = len(global_target_names)
    fig, axes = plt.subplots(
        1,
        num_global_targets,
        figsize=(5 * num_global_targets, 4),
        squeeze=False,
    )
    
    axes = axes[0]  # 1D list
    
    for i, ax in enumerate(axes):
        x = global_true[:, i]
        y = global_pred[:, i]
        
        # R² for this target
        ss_res = np.sum((y - x) ** 2)
        ss_tot = np.sum((x - x.mean()) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        
        lo = float(min(x.min(), y.min()))
        hi = float(max(x.max(), y.max()))
        
        ax.scatter(x, y, s=8, alpha=0.4, label="Predictions")
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.0, label="Ideal Fit")
        
        ax.set_xlabel("True value [-]")
        ax.set_ylabel("Predicted value [-]")
        if global_target_names[i] == "CL":
            title = f"$C_L$: (R² = {r2:.3f})"
        elif global_target_names[i] == "CD":
            title = f"$C_D$: (R² = {r2:.3f})"
        elif global_target_names[i] == "Cm_0":
            title = f"$C_{{M,0}}$: (R² = {r2:.3f})"
            
        ax.set_title(title)
        
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        
    fig.tight_layout()
    fig.savefig(save_path_global, dpi=300, bbox_inches="tight")
    plt.close(fig)
