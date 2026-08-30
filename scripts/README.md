# `scripts/`

Python scripts for design-space construction, subset selection, and aerodynamic analysis used across the UAV-AID repository.

## Scope and reproducibility

- All paths below are relative to the repository root (the directory where you cloned this repository).
- Run scripts from repository root so their `./data/...` and `./figures_tables/...` paths resolve correctly.
- Scripts that require non-public inputs are marked explicitly.

## Script inventory

| File | Role | Executable |
|---|---|---|
| [`33_design_space_plots.py`](./33_design_space_plots.py) | Design-space maps, distributions, and ECDFs (Chapter 3.3 outputs). | Yes |
| [`611_design_space_representativeness.py`](./611_design_space_representativeness.py) | Registry-vs-public subset representativeness histograms (Chapter 6.1.1). | Yes |
| [`613_yplus_quality_diagnostics.py`](./613_yplus_quality_diagnostics.py) | AoA-wise y+ diagnostics plots (Chapter 6.1.3). | Yes |
| [`614_coefficient_quality_checks.py`](./614_coefficient_quality_checks.py) | Coefficient outlier diagnostics and plots (Chapter 6.1.4). | Yes |
| [`71_aerodynamic_envelopes.py`](./71_aerodynamic_envelopes.py) | Global aerodynamic envelopes and medians (Chapter 7.1). | Yes |
| [`72_aerodynamic_polar_characteristics.py`](./72_aerodynamic_polar_characteristics.py) | Per-wing polar metrics and distribution figures (Chapter 7.2). | Yes |
| [`73_stall_behavior.py`](./73_stall_behavior.py) | Stall-status and \(C_{L,\max}\) analysis (Chapter 7.3). | Yes |
| [`74_aerodynamic_design_trends.py`](./74_aerodynamic_design_trends.py) | Quantile-binned design trends and Spearman associations (Chapter 7.4). | Yes |
| [`select_public_1000_wings.py`](./select_public_1000_wings.py) | Build 1,000-wing aerodynamic-polar public subset from processed database. | Yes |
| [`select_public_100_wings.py`](./select_public_100_wings.py) | Build nested 100-wing subset and coverage audit from public 1,000 set. | Yes |
| [`filters.py`](./filters.py) | Convergence, mean-y+, and coefficient-outlier filtering utilities. | Yes |
| [`design_space_sampling.py`](./design_space_sampling.py) | Latin-hypercube design-space sampling and derived flow variables. | Yes |
| [`geometry_definitions.py`](./geometry_definitions.py) | Geometry helper functions (`calculate_AR`, `calculate_MAC`). | No (`__main__` not present) |
| [`physics.py`](./physics.py) | Atmosphere property helper class and demonstration printout. | Yes |
| [`plot_config.py`](./plot_config.py) | Common Matplotlib style configuration. | No (`__main__` not present) |

## Executable workflows

### Public-data workflows

| Script | Exact command | Required input files | Generated outputs |
|---|---|---|---|
| `33_design_space_plots.py` | `python scripts/33_design_space_plots.py` | `data/initial_10000_wing_population.csv` | `figures_tables/chapter_33/33_map_wingspan_velocity_by_class.png`<br>`figures_tables/chapter_33/33_map_wingspan_surface_with_ar_isolines.png`<br>`figures_tables/chapter_33/33_map_mac_velocity_with_re_isolines.png`<br>`figures_tables/chapter_33/33_map_ar_reynolds_by_class.png`<br>`figures_tables/chapter_33/33_map_wingspan_mac_by_class.png`<br>`figures_tables/chapter_33/33_map_surface_velocity_by_class.png`<br>`figures_tables/chapter_33/33_map_mac_reynolds_by_class.png`<br>`figures_tables/chapter_33/33_map_re_mac_by_flow_type.png`<br>`figures_tables/chapter_33/33_map_re_velocity_by_flow_type.png`<br>`figures_tables/chapter_33/33_class_count.png`<br>`figures_tables/chapter_33/33_flow_type_count.png`<br>`figures_tables/chapter_33/33_design_space_histograms.png`<br>`figures_tables/chapter_33/33_design_space_ecdfs_by_class.png` |
| `611_design_space_representativeness.py` | `python scripts/611_design_space_representativeness.py` | `data/initial_10000_wing_population.csv`<br>`data/uav_aid_1000_wing_polars.csv`<br>`data/public_100_ids.csv`<br>`data/processed_5572_ids.csv` | `figures_tables/chapter_611/611_registry_vs_public_subsets_histograms.png`<br>`figures_tables/chapter_611/611_registry_vs_processed_histograms.png` |
| `613_yplus_quality_diagnostics.py` | `python scripts/613_yplus_quality_diagnostics.py` | `data/uav_aid_1000_wing_polars.csv` | `figures_tables/chapter_613/613_box_mean_yplus_by_aoa_in_public.png`<br>`figures_tables/chapter_613/613_box_max_yplus_by_aoa_in_public.png` |
| `71_aerodynamic_envelopes.py` | `python scripts/71_aerodynamic_envelopes.py` | `data/uav_aid_1000_wing_polars.csv` | `figures_tables/chapter_71/71_aerodynamic_envelopes_public.csv`<br>`figures_tables/chapter_71/71_aerodynamic_medians_public.csv`<br>`figures_tables/chapter_71/71_CL_envelope_vs_AoA_public.png`<br>`figures_tables/chapter_71/71_CD_envelope_vs_AoA_public.png`<br>`figures_tables/chapter_71/71_L_over_D_envelope_vs_AoA_public.png`<br>`figures_tables/chapter_71/71_CM_c4_envelope_vs_AoA_public.png` |
| `72_aerodynamic_polar_characteristics.py` | `python scripts/72_aerodynamic_polar_characteristics.py` | `data/uav_aid_1000_wing_polars.csv` | `figures_tables/chapter_72/72_polar_metrics_public.csv`<br>`figures_tables/chapter_72/72_polar_distribution_summary_public.csv`<br>`figures_tables/chapter_72/72_hist_CL_alpha_public.png`<br>`figures_tables/chapter_72/72_hist_zero_lift_AoA_public.png`<br>`figures_tables/chapter_72/72_hist_CD_min_public.png`<br>`figures_tables/chapter_72/72_hist_L_D_max_public.png` |
| `73_stall_behavior.py` | `python scripts/73_stall_behavior.py` | `data/uav_aid_1000_wing_polars.csv` | `figures_tables/chapter_73/73_CLmax_distribution_by_stall_status_in_public.png`<br>`figures_tables/chapter_73/73_stall_detected_vs_not_detected_in_public.png` |
| `74_aerodynamic_design_trends.py` | `python scripts/74_aerodynamic_design_trends.py` | `data/uav_aid_1000_wing_polars.csv` | `figures_tables/chapter_74/74_aero_design_trends_in_public.csv`<br>`figures_tables/chapter_74/74_spearman_associations_in_public.csv`<br>`figures_tables/chapter_74/74_CDmin_vs_Re_in_public.png`<br>`figures_tables/chapter_74/74_CLalpha_vs_AR_in_public.png`<br>`figures_tables/chapter_74/74_LDmax_vs_AR_in_public.png` |
| `select_public_100_wings.py` | `python scripts/select_public_100_wings.py` | `data/uav_aid_1000_wing_polars.csv` | `data/public_100_ids.csv`<br>`data/public_100_wing_coverage_audit.csv` |
| `design_space_sampling.py` | `python scripts/design_space_sampling.py` | None (script samples internally) | No files (prints sampled design-space table to console) |
| `physics.py` | `python scripts/physics.py` | None (uses altitude constant in script main) | No files (prints atmosphere properties to console) |

### Workflows requiring non-public inputs

| Script | Exact command | Required input files | Generated outputs |
|---|---|---|---|
| `filters.py` | `python scripts/filters.py` | `data/processed_dataset.csv` *(not in public release; comment in script)* | `data/processed_filtered_dataset.csv` *(not in public release; comment in script)* |
| `select_public_1000_wings.py` | `python scripts/select_public_1000_wings.py` | `data/processed_dataset.csv` *(not in public release; comment in script)* | `data/public_1000_ids.csv`<br>`data/uav_aid_1000_wing_polars.csv` |
| `614_coefficient_quality_checks.py` | `python scripts/614_coefficient_quality_checks.py` | `data/processed_database.csv` *(not available in public release; comment in script)* | `figures_tables/chapter_614/614_coefficient_outlier_summary_in_processed.csv`<br>`figures_tables/chapter_614/614_coefficient_outlier_summary_in_filtered.csv`<br>`figures_tables/chapter_614/614_coefficient_outliers_by_aoa_in_processed.png`<br>`figures_tables/chapter_614/614_hard_outlier_combinations_by_aoa_in_processed.png`<br>`figures_tables/chapter_614/614_coefficient_outliers_by_aoa_in_filtered.png`<br>`figures_tables/chapter_614/614_hard_outlier_combinations_by_aoa_in_filtered.png` |

## Utility modules

| File | Used by | Notes |
|---|---|---|
| [`plot_config.py`](./plot_config.py) | `33`, `611`, `613`, `614`, `71`, `72`, `73`, `74` scripts | Applies common manuscript plotting style. |
| [`geometry_definitions.py`](./geometry_definitions.py) | `design_space_sampling.py` | Computes AR and MAC from sampled geometry arrays. |
| [`physics.py`](./physics.py) | `design_space_sampling.py` | Provides atmosphere properties used in Reynolds/Mach calculations. |

## Python packages imported by scripts

- `numpy`
- `pandas`
- `matplotlib`
- `scipy` (`scipy.stats.qmc`, `scipy.stats.weibull_min`, `scipy.stats.spearmanr`)
