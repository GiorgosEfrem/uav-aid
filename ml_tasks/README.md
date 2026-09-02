# `ml_tasks/`

This directory contains the machine-learning benchmark workflows shipped with UAV-AID:

- `ml_tasks/mlp/`: multilayer perceptron surrogate for global aerodynamic coefficients.
- `ml_tasks/inr/`: implicit neural representation benchmark for nodal surface fields; global coefficients are recovered during evaluation by integrating predicted nodal fields.

## Run location

Run the commands below from the repository root. The scripts use relative paths such as `data/...` and `ml_tasks/...`.

## Directory map

- `ml_tasks/common_utils.py`: seed helpers, scalar conversion helpers, and R² accumulation utilities used by the ML scripts.
- `ml_tasks/uav_aid_1000_data_splits.py`: prepares the MLP train/validation/test CSV files from `data/uav_aid_1000_wing_polars.csv`.
- `ml_tasks/uav_aid_100_field_data_splits.py`: prepares the INR train/validation/test CSV files from the public 100-wing subset, graph data, and field data.
- `ml_tasks/mlp/`: MLP model, dataset, training, plotting, and inference code.
- `ml_tasks/inr/`: INR model, dataset, training, plotting, and utility code.

## Script-level dependencies visible in this directory

The MLP scripts import `numpy`, `pandas`, `torch`, `scikit-learn`, `matplotlib`, and `seaborn`.  
The INR scripts import `numpy`, `pandas`, `torch`, `scikit-learn`, `torch_geometric`, and `matplotlib`; `ml_tasks/common_utils.py` also imports `torch_scatter`.

---

## MLP benchmark (`ml_tasks/mlp/`)

### What the workflow predicts

`ml_tasks/mlp/train_mlp.py` trains `WingMLP`, defined in `ml_tasks/mlp/mlp_model.py`, to predict:

- `CL`
- `CD`
- `Cm_0`

The model is a feed-forward network made of repeated `Linear -> optional LayerNorm -> SiLU -> Dropout` blocks, followed by a final linear output layer.

### Input split generation

Command:

```bash
python ml_tasks/uav_aid_1000_data_splits.py
```

Input:

- `data/uav_aid_1000_wing_polars.csv`

What the script does:

- checks for NaNs
- engineers `AoA_squared`, `sin_AoA`, `cos_AoA`, `sin_AoA_squared`, `cos_AoA_squared`, `q`, and `ln_Re`
- splits by unique `Wing_ID`, not by individual rows

Outputs:

- `ml_tasks/mlp/model_files/data_splits/train_data_700.csv`
- `ml_tasks/mlp/model_files/data_splits/val_data_200.csv`
- `ml_tasks/mlp/model_files/data_splits/test_data_100.csv`

In the committed artifact set, those files currently contain:

- `train_data_700.csv`: 7309 rows, 74 columns
- `val_data_200.csv`: 2098 rows, 74 columns
- `test_data_100.csv`: 1031 rows, 74 columns

### Training

Command:

```bash
python ml_tasks/mlp/train_mlp.py
```

Required inputs:

- `ml_tasks/mlp/model_files/data_splits/train_data_700.csv`
- `ml_tasks/mlp/model_files/data_splits/val_data_200.csv`
- `ml_tasks/mlp/model_files/data_splits/test_data_100.csv`
- `ml_tasks/mlp/model_files/mlp_hyperparameters.json`

Feature columns used by the training script:

- `b_1`, `b_2`
- `c_1`, `c_2`, `c_3`
- `sweep_1`, `sweep_2`
- `twist_1`, `twist_2`
- `dihedral_1`, `dihedral_2`
- `lv_11` to `lv_18`
- `lv_21` to `lv_28`
- `lv_31` to `lv_38`
- `MAC`, `AR`, `RefSurface`
- `AoA`, `AoA_squared`, `sin_AoA`, `cos_AoA`, `sin_AoA_squared`, `cos_AoA_squared`
- `Velocity`, `Re`, `ln_Re`, `Ma`, `q`

Targets:

- `CL`, `CD`, `Cm_0`

The current committed hyperparameter file contains:

- `num_hidden_dims = 3`
- hidden layer widths `76`, `73`, `194`
- `dropout = 0.2383732898599755`
- `batch_size = 100`
- `learning_rate = 0.0029310838540399517`
- `weight_decay = 2.60698619688521e-05`
- `layernorm_0 = False`, `layernorm_1 = False`, `layernorm_2 = False`
- equal loss weights for `CL`, `CD`, and `Cm_0`

Files written by `train_mlp.py`:

- `ml_tasks/mlp/model_files/features.pkl`
- `ml_tasks/mlp/model_files/targets.pkl`
- `ml_tasks/mlp/model_files/feature_scaler.pth`
- `ml_tasks/mlp/model_files/target_scaler.pth`
- `ml_tasks/mlp/model_files/trained_model_state.pth`
- `ml_tasks/mlp/model_files/trained_state_results.json`
- `ml_tasks/mlp/model_files/training_history.json`
- `ml_tasks/mlp/model_files/figures/loss_history.png`
- `ml_tasks/mlp/model_files/figures/R2_history.png`
- `ml_tasks/mlp/model_files/figures/train_pred_vs_truth.png`
- `ml_tasks/mlp/model_files/figures/val_pred_vs_truth.png`
- `ml_tasks/mlp/model_files/figures/test_pred_vs_truth.png`
- `ml_tasks/mlp/model_files/figures/CLmax_aoa_kde_train.png`
- `ml_tasks/mlp/model_files/figures/CLmax_aoa_kde_val.png`
- `ml_tasks/mlp/model_files/figures/CLmax_aoa_kde_test.png`
- `ml_tasks/mlp/model_files/figures/cdmin_aoa_kde_train.png`
- `ml_tasks/mlp/model_files/figures/cdmin_aoa_kde_val.png`
- `ml_tasks/mlp/model_files/figures/cdmin_aoa_kde_test.png`

Training details verified from the script:

- `SEED = 42`
- `EPOCHS = 120`
- validation loss selects the checkpoint written to `trained_model_state.pth`
- `training_history.json` stores 120 values for each tracked loss and R² series

The committed `trained_state_results.json` corresponds to the best validation checkpoint at epoch `105`.

### Inference on the committed test split

Command:

```bash
python ml_tasks/mlp/infer_mlp.py
```

Required inputs:

- `ml_tasks/mlp/model_files/data_splits/test_data_100.csv`
- `ml_tasks/mlp/model_files/mlp_hyperparameters.json`
- `ml_tasks/mlp/model_files/features.pkl`
- `ml_tasks/mlp/model_files/targets.pkl`
- `ml_tasks/mlp/model_files/feature_scaler.pth`
- `ml_tasks/mlp/model_files/target_scaler.pth`
- `ml_tasks/mlp/model_files/trained_model_state.pth`

What the script does:

- loads the saved feature and target name lists
- loads the saved scalers and trained state dict
- runs pointwise predictions on the existing test rows
- builds an AoA sweep with `np.arange(-4., 24., 1.)`
- merges observed test-set points with sweep-only predictions

Output:

- `ml_tasks/mlp/model_files/mlp_test_inference_results.csv`

The committed inference CSV currently has 2828 rows and these columns:

- `Wing_ID`
- `AoA`
- `CL_true`
- `CL_pred`
- `CD_true`
- `CD_pred`
- `CM0_true`
- `CM0_pred`
- `existing_truth`

---

## INR benchmark (`ml_tasks/inr/`)

### What the workflow predicts

`ml_tasks/inr/train_inr.py` trains `WingINR`, defined in `ml_tasks/inr/inr_model.py`.

Verified model structure:

- coordinate inputs `x`, `y`, `z` can be encoded with multiscale Gaussian Fourier features
- the INR trunk predicts nodal targets
- a separate hyper-network consumes global wing features
- each INR hidden layer is modulated with FiLM-like `gamma` and `beta` terms from the hyper-network
- `ml_tasks/inr/inr_utils.py` recovers `CL`, `CD`, and `Cm_0` by integrating the predicted nodal fields

Node targets:

- `cp`
- `cf_x`
- `cf_y`
- `cf_z`

Reference global targets stored with each graph sample:

- `CL`
- `CD`
- `Cm_0`

### Input split generation

Command:

```bash
python ml_tasks/uav_aid_100_field_data_splits.py
```

Inputs:

- `data/public_100_ids.csv`
- `data/uav_aid_1000_wing_polars.csv`
- `data/compiled_graph_info.csv`
- `data/compiled_field_data.csv`

What the script does:

- filters the full aerodynamic table to the 100 public `Wing_ID` values
- renames field-data columns to `Wing_ID`, `AoA`, `Node_ID`, `p`, `twx`, `twy`, `twz`
- intersects `(Wing_ID, AoA)` pairs across aerodynamic and field datasets
- merges graph data with field data on `Wing_ID` and `Node_ID`
- engineers aerodynamic terms `AoA_squared`, `sin_AoA`, `cos_AoA`, `sin_AoA_squared`, `cos_AoA_squared`, `q`, and `ln_Re`
- normalizes graph coordinates and area into `x_hat`, `y_hat`, `z_hat`, and `area_hat`
- non-dimensionalizes field values into `cp`, `cf_x`, `cf_y`, and `cf_z`
- adds nodal flow features `Un` and `alpha_eff`
- splits by unique `Wing_ID`

Outputs:

- `ml_tasks/inr/model_files/data_splits/aero_train_data_70.csv`
- `ml_tasks/inr/model_files/data_splits/aero_val_data_20.csv`
- `ml_tasks/inr/model_files/data_splits/aero_test_data_10.csv`
- `ml_tasks/inr/model_files/data_splits/graph_fields_train_data_70.csv`
- `ml_tasks/inr/model_files/data_splits/graph_fields_val_data_20.csv`
- `ml_tasks/inr/model_files/data_splits/graph_fields_test_data_10.csv`

### Training

Command:

```bash
python ml_tasks/inr/train_inr.py
```

Required inputs expected by the script:

- `ml_tasks/inr/model_files/data_splits/aero_train_data_70.csv`
- `ml_tasks/inr/model_files/data_splits/aero_val_data_20.csv`
- `ml_tasks/inr/model_files/data_splits/aero_test_data_10.csv`
- `ml_tasks/inr/model_files/data_splits/graph_fields_train_data_70.csv`
- `ml_tasks/inr/model_files/data_splits/graph_fields_val_data_20.csv`
- `ml_tasks/inr/model_files/data_splits/graph_fields_test_data_10.csv`
- `ml_tasks/inr/model_files/inr_hyperparameters.json`

At the time of inspection, `ml_tasks/inr/model_files/` is not present in this clone, so the split files and `inr_hyperparameters.json` must be created before `train_inr.py` can run successfully.

Feature columns used by the training script:

- global features: `b_1`, `b_2`, `c_1`, `c_2`, `c_3`, `sweep_1`, `sweep_2`, `twist_1`, `twist_2`, `dihedral_1`, `dihedral_2`, `MAC`, `AR`, `RefSurface`, `AoA`, `AoA_squared`, `sin_AoA`, `cos_AoA`, `sin_AoA_squared`, `cos_AoA_squared`, `Velocity`, `Re`, `ln_Re`, `Ma`, `q`
- node features: `x_hat`, `y_hat`, `z_hat`, `nx`, `ny`, `nz`, `area_hat`, `Un`, `alpha_eff`

Targets used by the training script:

- global targets: `CL`, `CD`, `Cm_0`
- node targets: `cp`, `cf_x`, `cf_y`, `cf_z`

Verified training behavior:

- `SEED = 42`
- `EPOCHS = 100`
- nodal targets are clipped column-wise to the training-set `99.9` percentile of absolute value before scaling
- node features, node targets, and global features are scaled with `StandardScaler`
- global targets are not scaled
- validation loss selects the checkpoint written to `trained_model_state.pth`

The training script expects these hyperparameter keys:

- `batch_size`
- `inr_num_hidden_layers`
- `inr_hidden_dim_0`, `inr_hidden_dim_1`, ...
- `num_fourier_feat`
- `sigma_profile`
- `hype_num_hidden_layers`
- `hype_hidden_dim_0`, `hype_hidden_dim_1`, ...
- `hype_dropout`
- `learning_rate`
- `weight_decay`
- `lambda_cp`
- `lambda_cfx`
- `lambda_cfy`
- `lambda_cfz`

Accepted `sigma_profile` values in the script are:

- `smooth`
- `stall_light`
- `stall_heavy`
- `multi`

Files written by `train_inr.py`:

- `ml_tasks/inr/model_files/node_features.pkl`
- `ml_tasks/inr/model_files/node_targets.pkl`
- `ml_tasks/inr/model_files/global_features.pkl`
- `ml_tasks/inr/model_files/global_targets.pkl`
- `ml_tasks/inr/model_files/node_feature_scaler.pth`
- `ml_tasks/inr/model_files/node_target_scaler.pth`
- `ml_tasks/inr/model_files/global_feature_scaler.pth`
- `ml_tasks/inr/model_files/trained_model_state.pth`
- `ml_tasks/inr/model_files/trained_state_results.json`
- `ml_tasks/inr/model_files/training_history.json`
- `ml_tasks/inr/model_files/figures/loss_history.png`
- `ml_tasks/inr/model_files/figures/nodal_target_R2.png`
- `ml_tasks/inr/model_files/figures/nodal_preds_vs_truth_train.png`
- `ml_tasks/inr/model_files/figures/nodal_preds_vs_truth_val.png`
- `ml_tasks/inr/model_files/figures/nodal_preds_vs_truth_test.png`
- `ml_tasks/inr/model_files/figures/global_preds_vs_truth_train.png`
- `ml_tasks/inr/model_files/figures/global_preds_vs_truth_val.png`
- `ml_tasks/inr/model_files/figures/global_preds_vs_truth_test.png`

### Inference status

There is no standalone INR inference script in `ml_tasks/inr/` analogous to `ml_tasks/mlp/infer_mlp.py`. The committed INR plotting path is embedded inside `train_inr.py`.
