import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import numpy as np
import seaborn as sns

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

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






def plot_field_residuals(coords, normals, residuals, wing_id, aoa, save_path):
    
    """Four panels, each with lower and upper surface views and one colorbar."""
    
    labels = [r"$c_p$", r"$c_{f_x}$", r"$c_{f_y}$", r"$c_{f_z}$"]
    fig = plt.figure(figsize=(16, 12), layout="constrained")
    panels = fig.subfigures(2, 2)
    limits = np.column_stack((coords.min(axis=0), coords.max(axis=0)))
    center = limits.mean(axis=1)
    spans = np.maximum(limits[:, 1] - limits[:, 0], 0.01)
    sides = [
        (normals[:, 2] < 0, -65, "Pressure side (lower)"),
        (normals[:, 2] >= 0, 65, "Suction side (upper)"),
    ]
    for j, panel in enumerate(panels.flat):
        # One symmetric scale for both sides; separate scale per field/pair.
        limit = float(np.abs(residuals[:, j]).max())
        norm = matplotlib.colors.Normalize(vmin=-max(limit, 1.e-12), vmax=max(limit, 1.e-12))
        panel.suptitle(labels[j], fontsize=15)
        axes = panel.subplots(1, 2, subplot_kw={"projection": "3d"})
        for ax, (mask, elevation, title) in zip(axes, sides):
            ax.scatter(
                *coords[mask].T, c=residuals[mask, j], cmap="coolwarm", norm=norm,
                s=2.0, linewidths=0, depthshade=False,
            )
            ax.set_xlim(center[0] - spans[0] / 2, center[0] + spans[0] / 2)
            ax.set_ylim(center[1] - spans[1] / 2, center[1] + spans[1] / 2)
            ax.set_zlim(center[2] - spans[2] / 2, center[2] + spans[2] / 2)
            ax.set_box_aspect(spans, zoom=0.72)
            ax.set_proj_type("ortho")
            ax.view_init(elev=elevation, azim=-60)
            ax.set_axis_off()
            ax.set_title(title, fontsize=10)
        panel.colorbar(
            matplotlib.cm.ScalarMappable(norm=norm, cmap="coolwarm"), ax=list(axes),
            orientation="horizontal", shrink=0.75, pad=0.01,
            label="Prediction − CFD [−]",
        )
    fig.suptitle(f"Wing {wing_id} | AoA = {aoa:g}° | Field residuals", fontsize=17)
    fig.savefig(save_path, dpi=250)
    plt.close(fig)