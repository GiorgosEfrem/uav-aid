import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
from pathlib import Path


def plot_tessellation_error_slices(
    results_df,
    fixed_tess_u_per_m,
    fixed_tess_w,
    save_path=None,
):
    
    error_columns = [
        ("CL_error", r"$C_L$"),
        ("CD_error", r"$C_D$"),
        ("CMy_error", r"$C_{M_y}$"),
    ]
    
    aoas = sorted(results_df["aoa"].unique())
    
    # Same AoA colors in every subplot
    cmap = plt.cm.viridis
    colors = cmap(np.linspace(0.05, 0.95, len(aoas)))
    aoa_colors = dict(zip(aoas, colors))
    
    
    # ------------------------------------------------------------------
    # Top row:
    # vary tess_w at fixed tess_u_per_m
    # ------------------------------------------------------------------
    top_data = (
        results_df[
            results_df["tess_u_per_m"] == fixed_tess_u_per_m
        ]
        .sort_values(["aoa", "tess_w"])
    )
    
    
    # ------------------------------------------------------------------
    # Bottom row:
    # vary tess_u_per_m at fixed tess_w
    # ------------------------------------------------------------------
    bottom_data = (
        results_df[
            results_df["tess_w"] == fixed_tess_w
        ]
        .sort_values(["aoa", "tess_u_per_m"])
    )
    
    
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13, 7),
        sharey="col",
    )
    
    
    for j, (error_column, coeff_label) in enumerate(error_columns):
        
        # ==============================================================
        # TOP ROW: tess_w variation
        # ==============================================================
        ax = axes[0, j]
        
        for aoa in aoas:
            
            aoa_data = top_data[
                top_data["aoa"] == aoa
            ]
            
            ax.plot(
                aoa_data["tess_w"],
                100.0 * aoa_data[error_column],
                marker="o",
                linewidth=1.2,
                markersize=4,
                color=aoa_colors[aoa],
            )
        
        
        # Average across AoA
        mean_data = (
            top_data
            .groupby("tess_w", as_index=False)[error_column]
            .mean()
            .sort_values("tess_w")
        )
        
        ax.plot(
            mean_data["tess_w"],
            100.0 * mean_data[error_column],
            marker="o",
            linewidth=2.0,
            linestyle="--",
            color="black",
        )
        
        ax.set_title(
            rf"{coeff_label} error, "
            rf"$tess_{{u/m}}={fixed_tess_u_per_m}$"
        )
        
        ax.set_xlabel(r"$tess_w$")
        ax.set_ylabel("Relative error [%]")
        ax.grid(True, linestyle=":", linewidth=0.7)
        
        ax.set_xticks(
            sorted(top_data["tess_w"].unique())
        )
        
        
        # ==============================================================
        # BOTTOM ROW: tess_u_per_m variation
        # ==============================================================
        ax = axes[1, j]
        
        for aoa in aoas:
            
            aoa_data = bottom_data[
                bottom_data["aoa"] == aoa
            ]
            
            ax.plot(
                aoa_data["tess_u_per_m"],
                100.0 * aoa_data[error_column],
                marker="o",
                linewidth=1.2,
                markersize=4,
                color=aoa_colors[aoa],
            )
        
        
        # Average across AoA
        mean_data = (
            bottom_data
            .groupby("tess_u_per_m", as_index=False)[error_column]
            .mean()
            .sort_values("tess_u_per_m")
        )
        
        ax.plot(
            mean_data["tess_u_per_m"],
            100.0 * mean_data[error_column],
            marker="o",
            linewidth=2.0,
            linestyle="--",
            color="black",
        )
        
        ax.set_title(
            rf"{coeff_label} error, "
            rf"$tess_w={fixed_tess_w}$"
        )
        
        ax.set_xlabel(r"$tess_{u/m}$")
        ax.set_ylabel("Relative error [%]")
        ax.grid(True, linestyle=":", linewidth=0.7)
        
        ax.set_xticks(
            sorted(bottom_data["tess_u_per_m"].unique())
        )
    
    
    # ------------------------------------------------------------------
    # Common legend
    # ------------------------------------------------------------------
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=aoa_colors[aoa],
            marker="o",
            linewidth=1.2,
            markersize=4,
            label=rf"$\alpha={aoa}^\circ$",
        )
        for aoa in aoas
    ]
    
    legend_handles.append(
        Line2D(
            [0],
            [0],
            color="black",
            marker="o",
            linestyle="--",
            linewidth=2.0,
            label="AoA average",
        )
    )
    
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=min(len(legend_handles), 8),
        frameon=False,
    )
    
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    
    
    if save_path is not None:
        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight",
        )
    
    plt.show()
    
    return fig







def plot_tessellation_error_heatmaps(
    results_df,
    annotate=True,
    save_path=None,
):
    
    error_columns = [
        ("CL_error", r"$C_L$"),
        ("CD_error", r"$C_D$"),
        ("CMy_error", r"$C_{M_y}$"),
    ]
    
    mean_errors = (
        results_df
        .groupby(["tess_w", "tess_u_per_m"], as_index=False)
        [["CL_error", "CD_error", "CMy_error"]]
        .mean()
    )
    
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14, 4.5),
    )
    
    for ax, (error_column, coeff_label) in zip(axes, error_columns):
        
        heatmap = (
            mean_errors
            .pivot(
                index="tess_u_per_m",
                columns="tess_w",
                values=error_column,
            )
            .sort_index(axis=0)
            .sort_index(axis=1)
        )
        
        heatmap_percent = 100.0 * heatmap
        
        im = ax.imshow(
            heatmap_percent.values,
            origin="lower",
            aspect="auto",
            cmap="coolwarm",
        )
        
        ax.set_xticks(np.arange(len(heatmap.columns)))
        ax.set_xticklabels(heatmap.columns)
        
        ax.set_yticks(np.arange(len(heatmap.index)))
        ax.set_yticklabels(heatmap.index)
        
        ax.set_xlabel(r"$tess_w$")
        ax.set_ylabel(r"$tess_{u/m}$")
        ax.set_title(rf"Mean {coeff_label} error")
        
        if annotate:
            for i in range(len(heatmap.index)):
                for j in range(len(heatmap.columns)):
                    
                    value = heatmap_percent.iloc[i, j]
                    
                    ax.text(
                        j,
                        i,
                        f"{value:.2f}%",
                        ha="center",
                        va="center",
                        fontsize=9,
                    )
        
        fig.colorbar(
            im,
            ax=ax,
            label="Mean relative error [%]",
        )
    
    fig.tight_layout()
    
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    
    plt.show()




def plot_graph_polars_vs_aoa(
    results_df,
    fixed_tess_u_per_m,
    fixed_tess_w,
    save_path_tess_w=None,
    save_path_tess_u=None,
):
    
    variables = [
        ("CL_graph", "CL_CFD", r"$C_L$"),
        ("CD_graph", "CD_CFD", r"$C_D$"),
        ("CMy_graph", "CMy_CFD", r"$C_{M_y}$"),
    ]
    
    
    # ==================================================================
    # FIGURE 1
    # Vary tess_w at fixed tess_u_per_m
    # ==================================================================
    
    data_w = (
        results_df[
            results_df["tess_u_per_m"] == fixed_tess_u_per_m
        ]
        .sort_values(["tess_w", "aoa"])
    )
    
    tess_w_values = sorted(data_w["tess_w"].unique())
    
    cmap = plt.cm.viridis
    colors_w = cmap(
        np.linspace(0.05, 0.95, len(tess_w_values))
    )
    
    
    fig_w, axes_w = plt.subplots(
        1,
        3,
        figsize=(14, 4.5),
    )
    
    
    # CFD is identical for all tessellation settings
    cfd_reference = (
        data_w
        .sort_values("aoa")
        .drop_duplicates(subset="aoa")
    )
    
    
    for ax, (graph_column, cfd_column, ylabel) in zip(
        axes_w,
        variables,
    ):
        
        for tess_w, color in zip(
            tess_w_values,
            colors_w,
        ):
            
            group = (
                data_w[
                    data_w["tess_w"] == tess_w
                ]
                .sort_values("aoa")
            )
            
            ax.plot(
                group["aoa"],
                group[graph_column],
                marker="o",
                markersize=3,
                linewidth=1.2,
                color=color,
                label=rf"$tess_w={tess_w}$",
            )
        
        
        # CFD reference
        ax.plot(
            cfd_reference["aoa"],
            cfd_reference[cfd_column],
            linestyle="--",
            linewidth=2.0,
            color="black",
            label="CFD",
        )
        
        ax.set_xlabel("Angle of attack [deg]")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=":", linewidth=0.7)
    
    
    handles, labels = axes_w[0].get_legend_handles_labels()
    
    fig_w.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=len(labels),
        frameon=False,
    )
    
    fig_w.suptitle(
        rf"Effect of $tess_w$ "
        rf"($tess_{{u/m}}={fixed_tess_u_per_m}$)",
        y=1.10,
    )
    
    fig_w.tight_layout(rect=[0, 0, 1, 0.94])
    
    
    if save_path_tess_w is not None:
        fig_w.savefig(
            save_path_tess_w,
            dpi=300,
            bbox_inches="tight",
        )
    
    
    # ==================================================================
    # FIGURE 2
    # Vary tess_u_per_m at fixed tess_w
    # ==================================================================
    
    data_u = (
        results_df[
            results_df["tess_w"] == fixed_tess_w
        ]
        .sort_values(["tess_u_per_m", "aoa"])
    )
    
    tess_u_values = sorted(
        data_u["tess_u_per_m"].unique()
    )
    
    colors_u = cmap(
        np.linspace(0.05, 0.95, len(tess_u_values))
    )
    
    
    fig_u, axes_u = plt.subplots(
        1,
        3,
        figsize=(14, 4.5),
    )
    
    
    cfd_reference = (
        data_u
        .sort_values("aoa")
        .drop_duplicates(subset="aoa")
    )
    
    
    for ax, (graph_column, cfd_column, ylabel) in zip(
        axes_u,
        variables,
    ):
        
        for tess_u, color in zip(
            tess_u_values,
            colors_u,
        ):
            
            group = (
                data_u[
                    data_u["tess_u_per_m"] == tess_u
                ]
                .sort_values("aoa")
            )
            
            ax.plot(
                group["aoa"],
                group[graph_column],
                marker="o",
                markersize=3,
                linewidth=1.2,
                color=color,
                label=rf"$tess_{{u/m}}={tess_u}$",
            )
        
        
        # CFD reference
        ax.plot(
            cfd_reference["aoa"],
            cfd_reference[cfd_column],
            linestyle="--",
            linewidth=2.0,
            color="black",
            label="CFD",
        )
        
        ax.set_xlabel("Angle of attack [deg]")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=":", linewidth=0.7)
    
    
    handles, labels = axes_u[0].get_legend_handles_labels()
    
    fig_u.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=len(labels),
        frameon=False,
    )
    
    fig_u.suptitle(
        rf"Effect of $tess_{{u/m}}$ "
        rf"($tess_w={fixed_tess_w}$)",
        y=1.10,
    )
    
    fig_u.tight_layout(rect=[0, 0, 1, 0.94])
    
    
    if save_path_tess_u is not None:
        fig_u.savefig(
            save_path_tess_u,
            dpi=300,
            bbox_inches="tight",
        )
    
    
    plt.show()
    
    return fig_w, fig_u





def plot_graph_size_heatmaps(
    results_df,
    annotate=True,
    save_path=None,
):
    
    # num_nodes and num_edges are identical for all AoAs
    graph_data = (
        results_df[
            ["tess_w", "tess_u_per_m", 
             "num_nodes", "CFD_mesh_num_nodes", 
             "num_edges", "CFD_mesh_num_edges"]
        ]
        .drop_duplicates(subset=["tess_w", "tess_u_per_m"])
        .sort_values(["tess_u_per_m", "tess_w"])
    )
    
    graph_data["node_reduction"] = 100 * (1 - graph_data["num_nodes"] / graph_data["CFD_mesh_num_nodes"])
    graph_data["edge_reduction"] = 100 * (1 - graph_data["num_edges"] / graph_data["CFD_mesh_num_edges"])

    metrics = [
        ("node_reduction", "Node reduction (%)"),
        ("edge_reduction", "Edge reduction (%)"),
    ]
    
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 4.5),
    )
    
    
    for ax, (metric, title) in zip(axes, metrics):
        
        heatmap = (
            graph_data
            .pivot(
                index="tess_u_per_m",
                columns="tess_w",
                values=metric,
            )
            .sort_index(axis=0)
            .sort_index(axis=1)
        )
        
        
        im = ax.imshow(
            heatmap.values,
            origin="lower",
            aspect="auto",
            cmap="coolwarm_r",
        )
        
        
        ax.set_xticks(
            np.arange(len(heatmap.columns))
        )
        ax.set_xticklabels(
            heatmap.columns
        )
        
        ax.set_yticks(
            np.arange(len(heatmap.index))
        )
        ax.set_yticklabels(
            heatmap.index
        )
        
        ax.set_xlabel(r"$tess_w$")
        ax.set_ylabel(r"$tess_{u/m}$")
        ax.set_title(title)
        
        
        if annotate:
            
            for i in range(len(heatmap.index)):
                for j in range(len(heatmap.columns)):
                    
                    value = heatmap.iloc[i, j]
                    
                    ax.text(
                        j,
                        i,
                        f"{int(value):,}",
                        ha="center",
                        va="center",
                        fontsize=9,
                    )
        
        
        fig.colorbar(
            im,
            ax=ax,
            label=title,
        )
    
    
    fig.tight_layout()
    
    
    if save_path is not None:
        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight",
        )
    
    
    plt.show()
    
    return fig


def plot_graph_size_slices(
    results_df,
    fixed_tess_u_per_m,
    fixed_tess_w,
    save_path=None,
):
    
    graph_data = (
        results_df[
            ["tess_w", "tess_u_per_m", "num_nodes", "num_edges"]
        ]
        .drop_duplicates(
            subset=["tess_w", "tess_u_per_m"]
        )
    )
    
    
    data_w = (
        graph_data[
            graph_data["tess_u_per_m"] == fixed_tess_u_per_m
        ]
        .sort_values("tess_w")
    )
    
    data_u = (
        graph_data[
            graph_data["tess_w"] == fixed_tess_w
        ]
        .sort_values("tess_u_per_m")
    )
    
    
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(9, 7),
    )
    
    
    # tess_w -> nodes
    axes[0, 0].plot(
        data_w["tess_w"],
        data_w["num_nodes"],
        marker="o",
    )
    axes[0, 0].set_xlabel(r"$tess_w$")
    axes[0, 0].set_ylabel("Number of nodes")
    axes[0, 0].set_title(
        rf"$tess_{{u/m}}={fixed_tess_u_per_m}$"
    )
    
    
    # tess_w -> edges
    axes[0, 1].plot(
        data_w["tess_w"],
        data_w["num_edges"],
        marker="o",
    )
    axes[0, 1].set_xlabel(r"$tess_w$")
    axes[0, 1].set_ylabel("Number of edges")
    axes[0, 1].set_title(
        rf"$tess_{{u/m}}={fixed_tess_u_per_m}$"
    )
    
    
    # tess_u -> nodes
    axes[1, 0].plot(
        data_u["tess_u_per_m"],
        data_u["num_nodes"],
        marker="o",
    )
    axes[1, 0].set_xlabel(r"$tess_{u/m}$")
    axes[1, 0].set_ylabel("Number of nodes")
    axes[1, 0].set_title(
        rf"$tess_w={fixed_tess_w}$"
    )
    
    
    # tess_u -> edges
    axes[1, 1].plot(
        data_u["tess_u_per_m"],
        data_u["num_edges"],
        marker="o",
    )
    axes[1, 1].set_xlabel(r"$tess_{u/m}$")
    axes[1, 1].set_ylabel("Number of edges")
    axes[1, 1].set_title(
        rf"$tess_w={fixed_tess_w}$"
    )
    
    
    for ax in axes.ravel():
        ax.grid(
            True,
            linestyle=":",
            linewidth=0.7,
        )
    
    
    fig.tight_layout()
    
    
    if save_path is not None:
        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight",
        )
    
    
    plt.show()
    
    return fig






if __name__ == "__main__":
    
    ID = 1
    results_path = Path(f"graphs/custom_graphs_and_mapping/grid_study/wing_{ID}")
    
    results_df = pd.read_csv(results_path / "graph_resolution_study_results.csv")
    
    plot_tessellation_error_slices(
        results_df,
        fixed_tess_u_per_m=40,
        fixed_tess_w=100,
        save_path=results_path / "tessellation_error_slices.png"
    )
    
    plot_tessellation_error_heatmaps(
        results_df,
        annotate=True,
        save_path=results_path / "tessellation_error_heatmaps.png"
    )
    
    plot_graph_polars_vs_aoa(
        results_df,
        fixed_tess_u_per_m=40,
        fixed_tess_w=100,
        save_path_tess_u=results_path / "graph_polars_vs_aoa_tess_u.png",
        save_path_tess_w=results_path / "graph_polars_vs_aoa_tess_w.png",
    )
    
    plot_graph_size_heatmaps(
        results_df,
        annotate=True,
        save_path=results_path / "graph_size_heatmaps.png"
    )
    
    
    plot_graph_size_slices(
        results_df,
        fixed_tess_u_per_m=40,
        fixed_tess_w=100,
        save_path=results_path / "graph_size_slices.png"
    )