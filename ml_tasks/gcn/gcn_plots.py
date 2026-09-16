import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

from gcn_utils import infer_gcn_model

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.plot_config import configure_matplotlib

configure_matplotlib()



def plot_nodal_pred_vs_truth_gcn(
    model,
    data_loader,
    target_names,
    target_scaler,
    save_path=None
):
    model.eval()
    
    true = []
    pred = []
    
    with torch.no_grad():
        device = next(model.parameters()).device
        for batch_data in data_loader:
            x = batch_data.x.to(device)
            y = batch_data.y.to(device)
            u = batch_data.u.to(device)
            edge_idx = batch_data.edge_index.to(device)
            batch_idx  = batch_data.batch.to(device)
            
            node_pred = model(x, u, edge_idx, batch_idx)
            
            true.append(target_scaler.inverse_transform(y.detach().cpu().numpy()))
            pred.append(target_scaler.inverse_transform(node_pred.detach().cpu().numpy()))
            
    # concatenate along batch dimension
    true = np.concatenate(true, axis=0)
    pred = np.concatenate(pred, axis=0)
    
    # Nodal targets pred vs truth plots
    num_targets = len(target_names)
    fig, axes = plt.subplots(
        1,
        num_targets,
        figsize=(5 * num_targets, 4),
        squeeze=False,
    )
    
    axes = axes[0]  # 1D list
    
    for i, ax in enumerate(axes):
        x = true[:, i]
        y = pred[:, i]
        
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
        if target_names[i] == "cp":
            title = f"$c_p$: (R² = {r2:.3f})"
        elif target_names[i] == "cf_x":
            title = f"$c_{{f_x}}$: (R² = {r2:.3f})"
        elif target_names[i] == "cf_y":
            title = f"$c_{{f_y}}$: (R² = {r2:.3f})"
        elif target_names[i] == "cf_z":
            title = f"$c_{{f_z}}$: (R² = {r2:.3f})"
        
        ax.set_title(title)
        
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
    
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)




def plot_global_pred_vs_truth_gcn(
    model,
    data_loader,
    global_target_names,
    node_feature_scaler, node_target_scaler,
    global_feature_scaler,
    save_path=None):
    
    model.eval()    
    
    global_true = []
    global_pred = []
    
    with torch.no_grad():
        device = next(model.parameters()).device
        for batch_data in data_loader:
            x = batch_data.x.to(device)
            u = batch_data.u.to(device)
            y_global = batch_data.y_global.to(device)
            edge_idx = batch_data.edge_index.to(device)
            batch_idx  = batch_data.batch.to(device)
            
            # Forward pass
            _, global_pred_unsc = infer_gcn_model(
                model,
                x, u, edge_idx, batch_idx,
                node_feature_scaler,
                node_target_scaler,
                global_feature_scaler
            ) 
                        
            global_true.append(y_global.detach().cpu().numpy())
            global_pred.append(global_pred_unsc)
            
    # concatenate along batch dimension
    global_true = np.concatenate(global_true, axis=0)
    global_pred = np.concatenate(global_pred, axis=0)
    
    
    # Global targets pred vs truth plots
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
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
