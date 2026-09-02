import os
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

from inr_utils import infer_inr_model

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.plot_config import configure_matplotlib

configure_matplotlib()


def plot_predictions_vs_truth_inr(
    model,
    data_loader,
    dataset_split_name,
    nodal_target_names,
    global_target_names,
    node_feature_scaler, node_target_scaler,
    global_feature_scaler,
    save_path=None,
    gui=False,
):
    model.eval()
    nodal_true = []
    nodal_pred = []
    
    global_true = []
    global_pred = []
    

    with torch.no_grad():
        device = next(model.parameters()).device
        for batch_data in data_loader:
            x_nodal = batch_data.x.to(device)
            y_nodal = batch_data.y.to(device)
            x_global = batch_data.u.to(device)
            y_global = batch_data.y_global.to(device)
            batch_idx  = batch_data.batch.to(device)
            
            # Forward pass
            node_pred_unsc, global_pred_unsc = infer_inr_model(
                model,
                x_nodal, x_global, batch_idx,
                node_feature_scaler,
                node_target_scaler,
                global_feature_scaler
            ) 
            
            nodal_true.append(node_target_scaler.inverse_transform(y_nodal.detach().cpu().numpy()))
            nodal_pred.append(node_pred_unsc)
            
            global_true.append(y_global.detach().cpu().numpy())
            global_pred.append(global_pred_unsc)
            
    # concatenate along batch dimension
    nodal_true = np.concatenate(nodal_true, axis=0)
    nodal_pred = np.concatenate(nodal_pred, axis=0)
    
    global_true = np.concatenate(global_true, axis=0)
    global_pred = np.concatenate(global_pred, axis=0)
    
    # Nodal targets pred vs truth plots
    num_nodal_targets = len(nodal_target_names)
    fig_n, axes_n = plt.subplots(
        1,
        num_nodal_targets,
        figsize=(5 * num_nodal_targets, 4),
        squeeze=False,
    )
    fig_n.suptitle(f"{dataset_split_name}: Nodal Predictions vs Truth")
    axes_n = axes_n[0]  # 1D list
    
    for i, ax in enumerate(axes_n):
        x = nodal_true[:, i]
        y = nodal_pred[:, i]
        
        # R² for this target
        ss_res = np.sum((y - x) ** 2)
        ss_tot = np.sum((x - x.mean()) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        
        lo = float(min(x.min(), y.min()))
        hi = float(max(x.max(), y.max()))
        
        ax.scatter(x, y, s=8, alpha=0.4, label="Predictions")
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.0, label="Ideal Fit")
        
        ax.set_xlabel("True value")
        ax.set_ylabel("Predicted value")
        if nodal_target_names[i] == "cp":
            title = f"$c_p$: (R² = {r2:.3f})"
        elif nodal_target_names[i] == "cf_x":
            title = f"$c_{{f_x}}$: (R² = {r2:.3f})"
        elif nodal_target_names[i] == "cf_y":
            title = f"$c_{{f_y}}$: (R² = {r2:.3f})"
        elif nodal_target_names[i] == "cf_z":
            title = f"$c_{{f_z}}$: (R² = {r2:.3f})"
            
        ax.set_title(title)
        
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=7)

    fig_n.tight_layout()
    if save_path is not None:
        fig_n.savefig(os.path.join(save_path, f'nodal_preds_vs_truth_{dataset_split_name}.png'), dpi=300, bbox_inches="tight")
    if gui:
        plt.show()
    plt.close(fig_n)
    
    
    # Global targets pred vs truth plots
    num_global_targets = len(global_target_names)
    fig_g, axes_g = plt.subplots(
        1,
        num_global_targets,
        figsize=(5 * num_global_targets, 4),
        squeeze=False,
    )
    fig_g.suptitle(f"{dataset_split_name}: Global Predictions vs Truth")
    axes_g = axes_g[0]  # 1D list
    
    for i, ax in enumerate(axes_g):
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
        
        ax.set_xlabel("True value")
        ax.set_ylabel("Predicted value")
        if global_target_names[i] == "CL":
            title = f"$C_L$: (R² = {r2:.3f})"
        elif global_target_names[i] == "CD":
            title = f"$C_D$: (R² = {r2:.3f})"
        elif global_target_names[i] == "Cm_0":
            title = f"$C_M$: (R² = {r2:.3f})"
            
        ax.set_title(title)
        
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=7)

    fig_g.tight_layout()
    if save_path is not None:
        fig_g.savefig(os.path.join(save_path, f'global_preds_vs_truth_{dataset_split_name}.png'), dpi=300, bbox_inches="tight")
    if gui:
        plt.show()
    plt.close(fig_g)






