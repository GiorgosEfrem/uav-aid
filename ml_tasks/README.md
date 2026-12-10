# Machine-learning tasks

This directory contains two UAV-AID aerodynamic benchmarks:

| Model | Input | Prediction | Release status |
|---|---|---|---|
| MLP (`mlp/`) | Global wing geometry, airfoil latent coordinates, operating conditions, and angle of attack | Integrated $C_L$, $C_D$, and $C_{m,0}$ | Checkpoint, splits, and inference workflow included |
| MPNN (`mpnn/`) | A wing-surface graph with node, edge, and global features | Node-wise $C_p$ and $C_{f,x}$, $C_{f,y}$, $C_{f,z}$ fields | Code and a 500-wing patch-graph checkpoint included; CFD preprocessing data are external |

The geometric deep-learning model is an **MPNN**. The benchmark code is
organized as follows:

```text
ml_tasks/
├── 00_uav_aid_gdl_feature_engineering.py
├── 01_uav_aid_field_data_splits.py
├── 11_uav_aid_nested_field_data_folds.py
├── README.md
├── common_plots.py
├── common_utils.py
├── loss_functions.py
├── mlp/                               # Global coefficient-regression MLP
│   ├── infer_mlp.py
│   ├── mlp_dataset.py
│   ├── mlp_losses.py
│   ├── mlp_model.py
│   ├── mlp_plots.py
│   ├── mlp_training_function.py
│   ├── mlp_utils.py
│   ├── model_files/                   # Frozen splits, checkpoint, scalers, results
│   ├── optimize_mlp_k-fold.py
│   ├── train_mlp.py
│   └── train_mlp_kfolds.py
├── mpnn/                              # Surface-field message-passing network
│   ├── 02_define_features_targets.py
│   ├── 03_save_pytorch_mpnn_datasets.py
│   ├── 04_train_mpnn.py
│   ├── 05_evaluate_mpnn.py
│   ├── 13_save_pytorch_mpnn_fold_datasets.py
│   ├── ablations/                     # Training and results-compilation scripts
│   ├── model_files/                   # Feature definitions and model artifacts
│   │   ├── ablations/                 # Saved ablation results
│   │   ├── model_500_patch/           # Checkpoint, scalers, and evaluation
│   │   └── optimization/
│   ├── mpnn_dataset.py
│   ├── mpnn_model.py
│   ├── mpnn_plots.py
│   ├── mpnn_test_diagnostics.py
│   ├── mpnn_training_function.py
│   ├── mpnn_utils.py
│   ├── optimize_mpnn.py
│   └── wings_per_aoa.png
└── uav_aid_1000_data_splits.py
```

The tree omits individual files within model-artifact and ablation directories.

Run commands from the **repository root**. The MLP workflow uses files in the
repository. The MPNN preprocessing and dataset-building scripts currently
expect compiled CFD/graph data under the project-specific
`/mnt/uavirc_a/groups/uavirc/Efrem/uav_aid_<n>/` path; those compiled
intermediates are not in this repository. Configure that path for your
environment and obtain the full-CFD data before running the MPNN pipeline.

## MLP aerodynamic-coefficient surrogate

### Task and model

The `WingMLP` model in [`mlp/mlp_model.py`](mlp/mlp_model.py) predicts the
integrated coefficients $C_L$, $C_D$, and $C_{m,0}$ for a wing at a specified
angle of attack. It has four hidden layers, each using a linear layer, optional
layer normalization, SiLU activation, and dropout, followed by a linear
three-output layer. The released settings are in
[`mlp/model_files/mlp_hyperparameters.json`](mlp/model_files/mlp_hyperparameters.json).

The persisted `features.pkl` currently contains 46 input features:
11 planform variables, 24 B-GAN latent coordinates, three derived geometry
variables (MAC, aspect ratio, and reference surface), four AoA-related
variables (`AoA`, `cos_AoA`, `sin_2AoA`, and `sin_AoA_squared`), and four
operating-condition variables (`ln_Re`, Mach number, velocity, and dynamic
pressure `q`). Ordered feature names (`features.pkl`), target names
(`targets.pkl`), and feature and target scalers are distributed with the
checkpoint.

**Current code/artifact mismatch:** the checked-in `train_mlp.py` defines a
different 45-feature list (it omits `q`), while `features.pkl` has 46 entries.
In addition, the training and inference scripts' AoA-sweep helpers request
`AoA_squared`, `sin_AoA`, and `cos_AoA_squared`, which are absent from both
feature lists. As checked in, the training and inference workflows do not
complete end-to-end; synchronize the feature definitions and AoA encoding
before retraining or running inference.

### Data splits and training

The frozen split is made by `Wing_ID`, so all available AoA rows for one wing
stay in the same partition:

| Partition | Wings | File |
|---|---:|---|
| Training | 700 | `mlp/model_files/data_splits/train_data_700.csv` |
| Validation | 200 | `mlp/model_files/data_splits/val_data_200.csv` |
| Test | 100 | `mlp/model_files/data_splits/test_data_100.csv` |

The split-generation script,
[`uav_aid_1000_data_splits.py`](uav_aid_1000_data_splits.py), reads
`data/uav_aid_1000_wing_polars.csv`, engineers additional features, and writes
the split CSVs. The frozen split files are already provided.

Train the MLP from the repository root with:

```bash
python ml_tasks/mlp/train_mlp.py
```

Training uses the settings in `mlp_hyperparameters.json`, standardizes input
features and targets using training-set statistics, runs for up to 120 epochs,
and saves the checkpoint with the lowest validation loss. Hyperparameter
optimization is available separately through
`ml_tasks/mlp/optimize_mlp_k-fold.py`; it is not needed to use the released
checkpoint.

### Checkpoint and inference

The pretrained artifacts are in `mlp/model_files/`, including
`trained_model_state.pth`, both scalers, feature and target definitions,
hyperparameters, training history, and checkpoint metrics. Evaluate the frozen
test split using the intended command:

```bash
python ml_tasks/mlp/infer_mlp.py
```

Once the feature mismatch above is resolved, inference is designed to predict
the existing test AoA records and evaluate a dense $-4^\circ$ to $23^\circ$
AoA grid at one-degree intervals. Results are written to
`mlp/model_files/mlp_test_inference_results.csv`; the `existing_truth` column
distinguishes AoA values with reference data from sweep-only predictions.

## MPNN geometric deep-learning benchmark

### Graph model and targets

`MPNN_model` in [`mpnn/mpnn_model.py`](mpnn/mpnn_model.py) encodes node and edge
features separately, then applies six residual message-passing layers using
mean aggregation in the released configuration. Each message uses the source
and target node embeddings and edge attributes; updated node embeddings are
concatenated with global wing and operating-condition features before decoding
the node-wise targets.

The current feature definitions in
[`mpnn/02_define_features_targets.py`](mpnn/02_define_features_targets.py)
include:

| Feature/target group | Contents |
|---|---|
| Node inputs | Non-dimensional surface coordinates and area, surface normals, and AoA-/flow-relative features |
| Edge inputs | Relative position, edge length and direction, and the dot product of adjacent surface normals |
| Global inputs | Wing planform and derived geometry, AoA encodings, Reynolds and Mach numbers, velocity, and dynamic pressure |
| Node outputs | Pressure coefficient $C_p$ and three skin-friction components $C_{f,x}$, $C_{f,y}$, and $C_{f,z}$ |
| Global reference values | $C_L$, $C_D$, and $C_{m,0}$, used for evaluation/integration |

The model's node output is the surface-field prediction. Utilities integrate
these predicted fields to estimate global aerodynamic coefficients; they are
not direct global outputs from the MPNN decoder. Training combines weighted
node-wise MSE with an edge loss that matches predicted and reference
field-differences between connected nodes.

The pipeline supports `custom`, `cfd`, and `patch` graph types and nested data
sizes of 100, 200, 400, or 500 wings. `patch` is the graph type of the
checkpoint currently included in `mpnn/model_files/model_500_patch/`. The
model's hyperparameters are stored in
[`mpnn/model_files/mpnn_hyperparameters.json`](mpnn/model_files/mpnn_hyperparameters.json).

### Data prerequisites and workflow

The code expects graph, field, and aerodynamic data in compiled Parquet files
that are not committed here. The feature-engineering script reads compiled
graph and surface-field files from
`/mnt/uavirc_a/groups/uavirc/Efrem/uav_aid_<n>/`, intersects their
`(Wing_ID, AoA)` cases with the public aerodynamic data, and writes engineered
features. The field-splitting and PyTorch Geometric dataset scripts use the
same project-specific root. Update these paths and provide the required
compiled inputs before using the end-to-end MPNN pipeline.

The pipeline stages are:

1. `ml_tasks/00_uav_aid_gdl_feature_engineering.py` engineers node, edge, and
   global features from compiled data. It accepts `--n_samples` (`100`, `200`,
   `400`, or `500`) and `--graph_type` (`custom`, `cfd`, or `patch`).
2. `ml_tasks/01_uav_aid_field_data_splits.py` creates wing-level
   train/validation/test splits, retaining each wing in one partition.
3. `ml_tasks/mpnn/02_define_features_targets.py` writes the ordered feature
   and target definitions; `03_save_pytorch_mpnn_datasets.py` scales features
   and saves PyTorch Geometric datasets.
4. `ml_tasks/mpnn/04_train_mpnn.py` trains the model, and
   `ml_tasks/mpnn/05_evaluate_mpnn.py` evaluates a saved checkpoint and
   produces diagnostics.

The training and evaluation scripts accept the same `--n_samples`,
`--graph_type`, and `--seed` arguments; defaults are 100, `patch`, and 42.
`ml_tasks/mpnn/ablations/` contains scripts and saved results for dataset-size
and loss-weight ablations. The released 500-wing patch-graph checkpoint,
scalers, training history, metrics, and evaluation outputs are included, but
the generated PyTorch graph datasets required to rerun evaluation are not.

## Dependencies and related documentation

The MLP workflow uses Python, NumPy, pandas, PyTorch, scikit-learn, and
Matplotlib. The MPNN workflow additionally uses PyTorch Geometric and its
`torch_scatter` dependency. No environment lockfile is provided; install
packages compatible with your Python and hardware environment.

For the dataset releases and repository overview, see the
[root README](../README.md) and [`data/README.md`](../data/README.md).
