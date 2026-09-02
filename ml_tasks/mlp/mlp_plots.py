import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import numpy as np
import pandas as pd
import seaborn as sns
import torch


# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from mlp_utils import infer_model, encode_aoa_features
from scripts.plot_config import configure_matplotlib

configure_matplotlib()



def plot_losses(train_losses=None, 
                val_losses=None, 
                target_names=["CL", "CD", "CM0"], 
                save_path=None):

    
    # Determine number of epochs
    all_series = [train_losses, val_losses]
    max_len = next((len(series[0]) for series in all_series if series), 0)
    epochs = range(1, max_len + 1)
    num_targets = len(target_names)

    colors = plt.get_cmap("tab10")(np.arange(num_targets))
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))  

    # --- Per-target losses (left plot) ---
    for i, name in enumerate(target_names):
        if name == "CL":
            name = r"$C_L$"
        elif name == "CD":
            name = r"$C_D$"
        elif name == "CM0" or name == "Cm_0":
            name = r"$C_{M_0}$"
        elif name == "cp":
            name = r"$C_{p}$"
        elif name == "cf_x":
            name = r"$C_{f, x}$"
        elif name == "cf_y":
            name = r"$C_{f, y}$"
        elif name == "cf_z":
            name = r"$C_{f, z}$"
            
        if train_losses:
            ax[0].plot(epochs, train_losses[i], 
                       label=f'Train {name}', 
                       linestyle='dashed', 
                       color=colors[i])
        if val_losses:
            ax[0].plot(epochs, val_losses[i], 
                       label=f'Val {name}', 
                       color=colors[i])

    ax[0].set_xlabel('Epoch [-]')
    ax[0].set_ylabel('Target Loss [-]')
    ax[0].set_title('Training & Validation Losses per Target')
    ax[0].grid(True)


    # --- Legend ---
    lines1, labels1 = ax[0].get_legend_handles_labels()
    # lines2, labels2 = ax2.get_legend_handles_labels()
    # ax[0].legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    ax[0].legend(lines1, labels1, loc='upper right')
    
    # --- Total loss subplot (right plot) ---
    if train_losses:
        total_train = np.sum(train_losses, axis=0)
        ax[1].plot(epochs, total_train, 
                   label='Total train loss', 
                   linestyle='dashed', 
                   color='black')
    if val_losses:
        total_val = np.sum(val_losses, axis=0)
        ax[1].plot(epochs, total_val, 
                   label='Total val loss', 
                   color='black')

    ax[1].set_xlabel('Epoch [-]')
    ax[1].set_ylabel('Total Loss [-]')
    ax[1].set_title('Total Training & Validation Losses')
    ax[1].legend()
    ax[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    
    


def plot_r2_scores(train_r2_scores=None, 
                   val_r2_scores=None, 
                   target_names=["CL", "CD", "CM0"],
                   save_path=None):

    # Determine number of epochs from the first non-empty list
    max_len = len(train_r2_scores[0]) if train_r2_scores and train_r2_scores[0] else None

    x_epochs = range(1, max_len + 1)
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = plt.get_cmap("tab10")(np.arange(len(target_names)))
    
    for i, name in enumerate(target_names):
        
        if name == "CL":
            name = r"$C_L$"
        elif name == "CD":
            name = r"$C_D$"
        elif name == "CM0" or name == "Cm_0":
            name = r"$C_{M_0}$"
        elif name == "cp":
            name = r"$C_{p}$"
        elif name == "cf_x":
            name = r"$C_{f, x}$"
        elif name == "cf_y":
            name = r"$C_{f, y}$"
        elif name == "cf_z":
            name = r"$C_{f, z}$"
        
        ax.plot(x_epochs, train_r2_scores[i], 
                label=f'Train {name}', 
                linestyle='dashed', 
                color=colors[i])
        
        ax.plot(x_epochs, val_r2_scores[i], 
                label=f'Validation {name}', 
                linestyle='solid', 
                color=colors[i])
    
    ax.set_xlabel('Epoch [-]')
    ax.set_ylabel(r'$R^2$ Score [-]')
    ax.set_title('Training & Validation $R^2$ Scores')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    




def plot_pred_vs_truth_mlp(
    model,
    data_loader,
    target_names,
    y_mean, y_std,
    save_path=None,
):
    
    model.eval()
    
    true = []
    pred = []
    
    with torch.no_grad():
        device = next(model.parameters()).device
        for x, y_true, _, _ in data_loader:
            
            x.to(device)
            y_true.to(device)
            
            # Forward pass
            y_pred = model(x)
            
            # Unscale predictions and truth
            y_true_unsc = (y_true * y_std) + y_mean
            y_pred_unsc = (y_pred * y_std) + y_mean
            
            #  Append to lists
            true.append(y_true_unsc.detach().cpu().numpy())
            pred.append(y_pred_unsc.detach().cpu().numpy())
            
    true_cat = np.concatenate(true, axis=0)
    pred_cat = np.concatenate(pred, axis=0)
    
    
    # Global targets pred vs truth plots
    num_targets = len(target_names)
    fig, axes = plt.subplots(
        1,
        num_targets,
        figsize=(5 * num_targets, 4),
        squeeze=False,
    )
    axes = axes[0]  # 1D list
    
    for i, ax in enumerate(axes):
        x = true_cat[:, i]
        y = pred_cat[:, i]
        
        # R² for this target
        ss_res = np.sum((y - x)**2)
        ss_tot = np.sum((x - x.mean())**2)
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
        if target_names[i] == "CL":
            title = f"$C_L$: (R² = {r2:.3f})"
        elif target_names[i] == "CD":
            title = f"$C_D$: (R² = {r2:.3f})"
        elif target_names[i] == "CM0" or target_names[i] == "Cm_0":
            title = f"$C_{{M_0}}$: (R² = {r2:.3f})"
            
        ax.set_title(title)
        
        ax.grid(True, alpha=0.3)
        ax.legend()
        
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)





def plot_clmax_density_heatmap(
    aoa_true: np.ndarray,
    cl_true:  np.ndarray,
    aoa_pred: np.ndarray,
    cl_pred:  np.ndarray,
    save_path: str,
    xlim=(10, 32),                # AoA axis to match your sample
    levels=15,
    dpi=300
):
    
    """
    One axes, two KDEs: (AoA_CLmax, CLmax) for TRUE (blue) and PRED (red).
    Saves both .png and .svg. Mirrors the 'philosophy' of your provided figure.
    """
    

    fig, ax = plt.subplots(figsize=(8, 6))

    # True density
    sns.kdeplot(x=aoa_true, y=cl_true,
                cmap="Blues", 
                fill=True, 
                alpha=0.6, 
                levels=levels, 
                ax=ax,
                warn_singular=False)
    # Pred density
    sns.kdeplot(x=aoa_pred, y=cl_pred,
                cmap="Reds", 
                fill=True, 
                alpha=0.5, 
                levels=levels, 
                ax=ax,
                warn_singular=False)

    # Labels/limits/grid/legend (same vibe as example)
    ax.set_xlim(*xlim)
    ax.set_xlabel(r"Angle of Attack at $C_L^{\max}$, $\alpha$ [deg]")
    ax.set_ylabel(r"Maximum Lift Coefficient, $C_L^{\max}$ [-]")
    ax.tick_params(axis='both')
    ax.grid(True, alpha=0.4)

    legend_handles = [
        Patch(facecolor='navy', alpha=0.4, label=r"True $C_L^{\max}$ Density"),
        Patch(facecolor='darkred', alpha=0.4, label=r"Predicted $C_L^{\max}$ Density"),
    ]
    ax.legend(handles=legend_handles, 
              frameon=True,
              loc='upper left', 
              facecolor='white', 
              edgecolor='black')

    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi)
    plt.close(fig)
    



def plot_cdmin_density_heatmap(
    aoa_true: np.ndarray,
    cd_true:  np.ndarray,
    aoa_pred: np.ndarray,
    cd_pred:  np.ndarray,
    save_path: str,
    xlim=(-4, 6),                # AoA axis to match your sample
    levels=15,
    dpi=300
):
    
    """
    One axes, two KDEs: (AoA_CDmin, CDmin) for TRUE (blue) and PRED (red).
    Saves both .png and .svg. Mirrors the 'philosophy' of your provided figure.
    """
    

    fig, ax = plt.subplots(figsize=(8, 6))

    # True density
    sns.kdeplot(x=aoa_true, y=cd_true,
                cmap="Blues", 
                fill=True, 
                alpha=0.6, 
                levels=levels, 
                ax=ax,
                warn_singular=False)
    # Pred density
    sns.kdeplot(x=aoa_pred, y=cd_pred,
                cmap="Reds", 
                fill=True, 
                alpha=0.5, 
                levels=levels, 
                ax=ax,
                warn_singular=False)

    # Labels/limits/grid/legend (same vibe as example)
    ax.set_xlim(*xlim)
    ax.set_xlabel(r"Angle of Attack at $C_D^{\min}$, $\alpha$ [deg]")
    ax.set_ylabel(r"Minimum Drag Coefficient, $C_D^{\min}$ [-]")
    ax.tick_params(axis='both')
    ax.grid(True, alpha=0.4)

    legend_handles = [
        Patch(facecolor='navy', alpha=0.4, label=r"True $C_D^{\min}$ Density"),
        Patch(facecolor='darkred', alpha=0.4, label=r"Predicted $C_D^{\min}$ Density"),
    ]
    ax.legend(handles=legend_handles, 
              frameon=True,
              loc='upper left', 
              facecolor='white', 
              edgecolor='black')

    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi)
    plt.close(fig)
    
    
    
    


def plot_mlp_polars(
    model,
    df_unscaled,
    features,
    feature_scaler,
    target_scaler,
    device,
    aoa_feature_indices,
    aoa_sweep,
    output_path
):

    # 1. Identify base features (everything except AoA terms) to isolate wings
    aoa_idx = list(aoa_feature_indices.values())
    base_features = [features[i] for i in range(len(features)) if i not in aoa_idx]
    
    # Group by the base feature columns
    grouped = df_unscaled.groupby(base_features)
    
    # Use enumerate to create a unique ID for each distinct wing
    for wid, (_, group) in enumerate(grouped):
        
        # 1. INFERENCE ON EXISTING DATASET POINTS
        wid = group['Wing_ID'].iloc[0]
        
        # Grab true values directly from the dataframe
        aoa_list = group['AoA'].values
        CL_t = group['CL'].values
        CD_t = group['CD'].values
        CM0_t = group['Cm_0'].values  # Based on your targets list
        
        # Extract features, scale, and predict all existing points at once
        X_group_vals = group[features].values
        X_group_vals = pd.DataFrame(X_group_vals, columns=feature_scaler.feature_names_in_)
        X_group_scaled = feature_scaler.transform(X_group_vals)
        X_tensor = torch.tensor(X_group_scaled, dtype=torch.float32, device=device)
        
        # Forward pass
        CL_p, CD_p, CM0_p = infer_model(model, X_tensor, target_scaler)
        
        # 2. SWEEP / EXTRAPOLATION ON DENSE GRID
        # Extract ONE representative row
        rep_row_vals = group.iloc[0][features].values.copy()

        # Tile it to create a 2D matrix matching the size of our AoA sweep
        n_sweep = len(aoa_sweep)
        X_sweep = np.tile(rep_row_vals, (n_sweep, 1))

        # Use feature_indices to inject the sweep AoAs directly        
        X_sweep = encode_aoa_features(X_sweep, aoa_sweep, aoa_feature_indices)
        
        # Scale and Predict
        X_sweep = pd.DataFrame(
            X_sweep,
            columns=feature_scaler.feature_names_in_
        )
        X_sweep_scaled = feature_scaler.transform(X_sweep)
        X_sweep_tensor = torch.tensor(X_sweep_scaled, dtype=torch.float32, device=device)
        
        # Forward pass
        CL_s, CD_s, CM0_s = infer_model(model, X_sweep_tensor, target_scaler)
        
        # 3. SORTING & PLOTTING
        # Sort existing points by original AoA for clean line plots
        sort_idx = np.argsort(aoa_list)
        aoa_sorted = aoa_list[sort_idx]
        CL_t = CL_t[sort_idx]; CD_t = CD_t[sort_idx]; CM0_t = CM0_t[sort_idx]
        CL_p = CL_p[sort_idx]; CD_p = CD_p[sort_idx]; CM0_p = CM0_p[sort_idx]
        
        fig, ax = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle(f"Wing Configuration ID: {wid}")

        # CL vs AoA
        ax[0].scatter(aoa_sorted, CL_t, label="True $C_L$", alpha=0.6)
        ax[0].plot(aoa_sorted, CL_p, label="Pred $C_L$", color="orange", linewidth=2)
        ax[0].plot(aoa_sweep, CL_s, linestyle="--", label="Sweep $C_L$", color="green")
        ax[0].set_title(r"$C_L$ vs AoA")
        ax[0].set_xlabel("AoA [deg]")
        ax[0].set_ylabel(r"$C_L$ [-]")
        ax[0].legend()
        ax[0].grid(True)

        # CD vs CL (polar)
        ax[1].scatter(aoa_sorted, CD_t, label="True $C_D$", alpha=0.6)
        ax[1].plot(aoa_sorted, CD_p, label="Pred $C_D$", color="orange", linewidth=2)
        ax[1].plot(aoa_sweep, CD_s, linestyle="--", label="Sweep $C_D$", color="green")
        ax[1].set_title(r"$C_D$ vs AoA")
        ax[1].set_xlabel("AoA [deg]")
        ax[1].set_ylabel(r"$C_D$ [-]")
        ax[1].legend()
        ax[1].grid(True)

        # CM0 vs AoA
        ax[2].scatter(aoa_sorted, CM0_t, label="True $C_{M_0}$", alpha=0.6)
        ax[2].plot(aoa_sorted, CM0_p, label="Pred $C_{M_0}$", color="orange", linewidth=2)
        ax[2].plot(aoa_sweep, CM0_s, linestyle="--", label="Sweep $C_{M_0}$", color="green")
        ax[2].set_title(r"$C_{M_0}$ vs AoA")
        ax[2].set_xlabel("AoA [deg]")
        ax[2].set_ylabel(r"$C_{M_0}$ [-]")
        ax[2].legend()
        ax[2].grid(True)

        plt.tight_layout()
        fig.savefig(os.path.join(output_path, f"Wing_{wid}_polar.png"), dpi=200)
        plt.close(fig)


