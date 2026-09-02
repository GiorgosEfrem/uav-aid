# Machine-Learning Tasks

This directory contains the machine-learning benchmark workflows developed for
the public UAV-AID datasets.

The currently released benchmark is a **multilayer perceptron (MLP) aerodynamic
surrogate** trained on the public 1,000-wing aerodynamic-coefficients dataset.
A second workflow based on an **implicit neural representation (INR)** for
distributed CFD surface-field prediction is under development.

## Available tasks

| Task | Dataset | Prediction target | Status |
|---|---|---|---|
| MLP aerodynamic surrogate | Public 1,000-wing aerodynamic-coefficients dataset | \(C_L\), \(C_D\), \(C_{m,0}\) | **Ready** |
| INR / geometric deep learning | Nested 100-wing full-CFD dataset | Surface pressure and wall-shear fields | **Under development** |

Run all commands below from the **repository root**, since the scripts use
relative paths to `data/` and `ml_tasks/`.

---

## Directory structure

```text
ml_tasks/
├── mlp/
│   ├── model_files/
│   │   ├── data_splits/               # Frozen train/validation/test datasets
│   │   ├── figures/                   # Training and evaluation figures
│   │   ├── optimization/              # Hyperparameter-optimization outputs
│   │   ├── feature_scaler.pth
│   │   ├── target_scaler.pth
│   │   ├── features.pkl
│   │   ├── targets.pkl
│   │   ├── mlp_hyperparameters.json
│   │   ├── trained_model_state.pth
│   │   ├── trained_state_results.json
│   │   ├── training_history.json
│   │   └── mlp_test_inference_results.csv
│   ├── infer_mlp.py
│   ├── mlp_dataset.py
│   ├── mlp_losses.py
│   ├── mlp_model.py
│   ├── mlp_plots.py
│   ├── mlp_training_function.py
│   ├── mlp_utils.py
│   ├── optimize_mlp.py
│   └── train_mlp.py
├── inr/                               # INR / field-prediction workflow
├── common_utils.py
├── uav_aid_1000_data_splits.py
└── uav_aid_100_field_data_splits.py
```

---

# MLP aerodynamic surrogate

## Task definition

The MLP benchmark predicts the global aerodynamic coefficients

\[
C_L,\qquad C_D,\qquad C_{m,0}
\]

for a UAV wing at a specified angle of attack.

Each input sample combines the wing geometry, B-GAN airfoil representation,
operating condition, and angle of attack. Since the geometric and operating
features remain fixed for a given wing while AoA is varied, repeated model
evaluation over an AoA range can be used to reconstruct a complete predicted
aerodynamic polar.

The model inputs are grouped as follows:

| Feature group | Inputs |
|---|---|
| Planform geometry | 11 sampled planform variables |
| Airfoil geometry | 24 B-GAN latent coordinates |
| Derived geometry | MAC, aspect ratio, reference surface |
| Angle of attack | AoA and engineered polynomial/trigonometric terms |
| Operating condition | Velocity, Reynolds number, \(\ln(Re)\), Mach number, dynamic pressure |

The exact feature order used by the trained model is stored in
[`mlp/model_files/features.pkl`](mlp/model_files/features.pkl).

The prediction targets are stored in
[`mlp/model_files/targets.pkl`](mlp/model_files/targets.pkl).

---

## Model architecture

The benchmark uses the `WingMLP` feed-forward neural network defined in
[`mlp/mlp_model.py`](mlp/mlp_model.py).

The model consists of repeated

```text
Linear → optional LayerNorm → SiLU → Dropout
```

blocks followed by a final linear output layer predicting the three aerodynamic
coefficients.

The released benchmark configuration uses **three hidden layers**. The complete
architecture and training hyperparameters are stored in:

[`mlp/model_files/mlp_hyperparameters.json`](mlp/model_files/mlp_hyperparameters.json)

<!-- TODO: Add MLP architecture figure -->

<!--
![UAV-AID MLP aerodynamic surrogate architecture](PATH_TO_FIGURE)
-->

---

## Dataset split

The public 1,000-wing dataset is divided into fixed training, validation, and
test populations using:

```bash
python ml_tasks/uav_aid_1000_data_splits.py
```

Input:

```text
data/uav_aid_1000_wing_polars.csv
```

The split is performed at the **Wing_ID level**, rather than at the individual
wing–AoA row level. Consequently, all available AoA records belonging to a
given wing remain within the same dataset partition, preventing aerodynamic
information from the same geometry from appearing in both training and
evaluation populations.

The frozen split contains:

| Population | Wings | File |
|---|---:|---|
| Training | 700 | `train_data_700.csv` |
| Validation | 200 | `val_data_200.csv` |
| Test | 100 | `test_data_100.csv` |

The generated files are stored under:

```text
ml_tasks/mlp/model_files/data_splits/
```

The split-generation script also constructs the derived aerodynamic input
features used during model training, including AoA transformations, dynamic
pressure, and logarithmic Reynolds number.

---

## Training

Train the benchmark model from the repository root using:

```bash
python ml_tasks/mlp/train_mlp.py
```

The training workflow uses:

```text
ml_tasks/mlp/model_files/data_splits/train_data_700.csv
ml_tasks/mlp/model_files/data_splits/val_data_200.csv
ml_tasks/mlp/model_files/data_splits/test_data_100.csv
ml_tasks/mlp/model_files/mlp_hyperparameters.json
```

The current benchmark uses:

- `SEED = 42`
- `120` training epochs
- separate standardized feature and target spaces
- equal loss weighting for \(C_L\), \(C_D\), and \(C_{m,0}\)
- validation loss for selection of the retained model checkpoint

The model state corresponding to the best validation result is written to:

```text
ml_tasks/mlp/model_files/trained_model_state.pth
```

Additional training metadata are stored in:

```text
trained_state_results.json
training_history.json
```

The committed benchmark checkpoint corresponds to the best validation state
obtained during the released training run.

---

## Hyperparameter optimization

The MLP architecture and training configuration can be optimized using:

```bash
python ml_tasks/mlp/optimize_mlp.py
```

Optimization results are stored under:

```text
ml_tasks/mlp/model_files/optimization/
```

Running the optimization procedure is **not required** to reproduce inference
with the released benchmark model. The selected configuration is already
provided in:

```text
ml_tasks/mlp/model_files/mlp_hyperparameters.json
```

---

## Pretrained model and inference

A trained MLP benchmark and the preprocessing objects required to reproduce its
predictions are distributed with the repository.

The principal released artifacts are:

| Artifact | Purpose |
|---|---|
| `trained_model_state.pth` | Trained PyTorch model parameters |
| `mlp_hyperparameters.json` | Network and training configuration |
| `feature_scaler.pth` | Fitted input-feature scaler |
| `target_scaler.pth` | Fitted aerodynamic-target scaler |
| `features.pkl` | Ordered model input names |
| `targets.pkl` | Ordered model target names |
| `trained_state_results.json` | Metrics associated with the retained checkpoint |
| `training_history.json` | Epoch-wise training and validation history |

Inference on the frozen 100-wing test population can be reproduced with:

```bash
python ml_tasks/mlp/infer_mlp.py
```

The script loads the saved model, feature definitions, target definitions, and
scalers before evaluating the test population.

In addition to predictions at the retained CFD AoA points, the script evaluates
each test wing over an AoA sweep from **−4° to 23° in 1° increments**, allowing
continuous inspection of the predicted aerodynamic polar within that range.

Results are written to:

```text
ml_tasks/mlp/model_files/mlp_test_inference_results.csv
```

The output contains:

```text
Wing_ID
AoA
CL_true
CL_pred
CD_true
CD_pred
CM0_true
CM0_pred
existing_truth
```

`existing_truth` identifies whether the corresponding AoA has a retained CFD
reference value or represents an inference-only point along the generated AoA
sweep.

---

## Training and evaluation outputs

The released `model_files/` directory also contains the outputs required to
inspect the benchmark without retraining the model.

These include:

- training and validation loss histories;
- coefficient \(R^2\) histories;
- predicted-versus-reference coefficient plots;
- polar-derived aerodynamic diagnostics;
- the frozen train/validation/test datasets;
- hyperparameter-optimization outputs;
- test-set inference results.

Generated figures are stored under:

```text
ml_tasks/mlp/model_files/figures/
```

---

## Reproducibility

The MLP benchmark includes the principal artifacts required for repeatable
training and evaluation:

- deterministic `Wing_ID`-level dataset splitting;
- fixed 700 / 200 / 100 wing train/validation/test populations;
- fixed random seed (`42`);
- committed feature and target definitions;
- fitted feature and target scalers;
- committed hyperparameters;
- pretrained PyTorch model weights;
- stored training history and checkpoint metrics;
- committed test-population inference results.

This allows users either to retrain the supplied benchmark or to evaluate the
released pretrained model directly.

---

# INR / geometric deep-learning benchmark

> **Status: Under development**

A second UAV-AID benchmark is being developed for the nested 100-wing full-CFD
dataset.

The workflow uses an **implicit neural representation (INR)** conditioned on
wing geometry and operating-condition information to predict distributed wing
surface quantities. The current implementation considers surface pressure and
wall-shear components and provides utilities for recovering global aerodynamic
coefficients from the predicted surface fields.

Development scripts are currently located under:

[`inr/`](inr/)

The public training workflow, finalized hyperparameter configuration,
pretrained model, inference utilities, and benchmark results have **not yet been
released as a finalized reproducible task**. They will be added in a future
repository update.

---

## Dependencies

For the released MLP workflow, **Python 3.9 or newer is recommended**.

The principal dependencies are:

```text
numpy
pandas
torch
scikit-learn
matplotlib
seaborn
```

The INR / geometric deep-learning workflow additionally depends on packages
including:

```text
torch_geometric
torch_scatter
```

Its complete environment will be documented when the benchmark is finalized.

The legacy TensorFlow environment required for direct B-GAN inference is **not
required** for the MLP benchmark. The 1,000-wing public dataset already contains
the B-GAN latent coordinates used as model inputs, while Cartesian airfoil
coordinates are distributed separately with the dataset.

---

## Relationship to the UAV-AID public datasets

The two machine-learning tasks correspond to the two nested UAV-AID public
releases:

| ML workflow | UAV-AID release |
|---|---|
| MLP aerodynamic surrogate | 1,000-wing aerodynamic-coefficients dataset |
| INR / geometric deep learning | Nested 100-wing full-CFD dataset |

The MLP benchmark uses the coefficient-level release to learn geometry- and
AoA-dependent aerodynamic polars, while the developing INR benchmark uses the
field-resolved CFD release for distributed surface prediction.

For the overall dataset structure, design space, and public releases, see the
[root UAV-AID README](../README.md).
