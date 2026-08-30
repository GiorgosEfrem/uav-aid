# UAV-AID: UAV Aerodynamic Information Dataset

A 3D steady RANS CFD aerodynamic database covering a constrained UAV-oriented
geometric and operating-condition design space. UAV-AID provides
geometry-wise angle-of-attack (AoA) polar data for public release together
with reproducibility code for all manuscript analyses.

---

## Dataset at a glance

| Property | Value |
|---|---|
| Design-space registry | 10,000 wings |
| CFD production population | 5,572 wings processed |
| Public aerodynamic-polar release | 1,000 wings · geometry-wise AoA polars |
| Nested full-CFD release | 100 wings (subset of the 1,000-wing release) |
| AoA sweep | −4° to 21° (up to 14 discrete angles per wing) |
| UAV classes | Class I · Class II · Class III |
| CFD method | 3D steady RANS |
| Airfoil parametrisation | B-GAN · 8-dimensional latent space · UIUC database |
| Code licence | MIT |
| Data licence | CC BY 4.0 |

---

## What UAV-AID contains

UAV-AID is structured as a five-layer pipeline:

```mermaid
flowchart LR
    A["10 000-wing\ndesign-space registry"] -->|"3D steady\nRANS CFD"| B["5 572-wing\nCFD database"]
    B -->|"convergence + y⁺\n+ outlier filtering"| C["Curated\naerodynamic\ndatabase"]
    C -->|"maximin\nsampling"| D["1 000-wing\npolar release"]
    D -->|"maximin\nsampling"| E["100-wing\nfull-CFD release"]
```

| Layer | Description |
|---|---|
| **Design-space registry** | 10,000 wings sampled via Latin-hypercube from a UAV-oriented constrained space of 11 planform variables, 3×8 B-GAN airfoil latent coordinates, cruise velocity, and altitude. |
| **CFD production population** | 5,572 wings from the registry submitted to 3D steady RANS CFD; 5,283 completed successfully. |
| **Curated aerodynamic database** | Processed results after convergence filtering, mean/max y⁺ quality checks, and aerodynamic-coefficient outlier removal. |
| **Public 1,000-wing polar release** | Representativeness-preserving 1,000-wing subset selected by farthest-point/maximin sampling in the 37-dimensional design space. Each row is one (wing, AoA) pair carrying both design parameters and the corresponding C_L, C_D, C_{m,c/4} coefficients — polars are geometry-wise. |
| **Nested 100-wing full-CFD release** | 100 wings drawn from the 1,000-wing subset by the same maximin procedure, intended for tasks requiring full CFD field data. |

---

## UAV design-space overview

The design space covers three UAV classes defined by wingspan and operating
envelope. Each wing is parametrised by:

- **Planform** — inner/outer half-spans, root/mid/tip chords, two sweep angles, two twist angles, two dihedral angles (11 variables).
- **Airfoils** — three B-GAN latent vectors of dimension 8, mapping to root, mid, and tip airfoil geometries (24 variables).
- **Operating condition** — cruise velocity and altitude, from which Reynolds number, Mach number, and atmosphere properties are derived.

Design-space sampling is implemented in
[`scripts/design_space_sampling.py`](scripts/design_space_sampling.py).
Airfoil coordinates for the 1,000-wing release are stored in
[`data/uav_aid_1000_wing_airfoils.csv`](data/uav_aid_1000_wing_airfoils.csv).

---

## Public datasets

### 1,000-wing aerodynamic-polar dataset

| File | Description |
|---|---|
| [`data/uav_aid_1000_wing_polars.csv`](data/uav_aid_1000_wing_polars.csv) | 10,438 rows; one row per (wing, AoA). Columns include Wing_ID, AoA, 11 planform variables, 24 B-GAN latent variables, derived geometry (MAC, AR, surface), operating conditions, RANS convergence metadata, C_L, C_D, C_{m,0}, C_{m,c/4}, mean/max y⁺, ConvergedAoAFlag, UAVClass. |
| [`data/uav_aid_1000_wing_airfoils.csv`](data/uav_aid_1000_wing_airfoils.csv) | Airfoil (x, y) coordinates for all 1,000 wings (3 airfoils per wing). |
| [`data/public_1000_ids.csv`](data/public_1000_ids.csv) | Wing_ID list of the 1,000-wing release. |

### Nested 100-wing full-CFD dataset

| File | Description |
|---|---|
| [`data/public_100_ids.csv`](data/public_100_ids.csv) | Wing_ID list of the 100-wing full-CFD release. |
| [`data/public_100_wing_coverage_audit.csv`](data/public_100_wing_coverage_audit.csv) | Design-space coverage audit for the 100-wing subset. |

Full CFD field data (pressure, velocity, mesh files) for the 100-wing subset
are distributed separately. See [Dataset / paper access](#dataset--paper-access-and-citation).

### Additional registry files

| File | Description |
|---|---|
| [`data/initial_10000_wing_population.csv`](data/initial_10000_wing_population.csv) | Full 10,000-wing design-space registry (design parameters, no CFD output). |
| [`data/processed_5572_ids.csv`](data/processed_5572_ids.csv) | Wing_IDs of the 5,572 wings submitted to CFD. |

---

## Repository structure

```
uav-aid/
├── data/                          # Public dataset files and ID lists
├── scripts/                       # Analysis and selection scripts
│   └── README.md                  # Full script inventory and exact commands
├── figures_tables/                # Pre-generated manuscript figures and tables
│   ├── chapter_33/                # Design-space maps and distributions
│   ├── chapter_5/                 # CFD production summary
│   ├── chapter_611/               # Subset representativeness
│   ├── chapter_612/               # Convergence-rate diagnostics
│   ├── chapter_613/               # y⁺ quality diagnostics
│   ├── chapter_614/               # Coefficient quality checks
│   ├── chapter_71/                # Aerodynamic envelopes
│   ├── chapter_72/                # Polar characteristics
│   ├── chapter_73/                # Stall behavior
│   └── chapter_74/                # Aerodynamic design trends
├── ml_tasks/                      # Machine-learning benchmark baselines
│   ├── mlp/                       # MLP aerodynamic surrogate
│   └── gdl/                       # Graph deep learning task
├── airfoil_bgan/                  # B-GAN pretrained checkpoint and utilities
├── LICENSE                        # MIT licence (code)
└── LICENSE-DATA.md                # CC BY 4.0 licence (data)
```

---

## Quick start

**Dependencies** — analysis scripts:

```
numpy  pandas  matplotlib  scipy
```

**Additional dependencies** — ML tasks (`ml_tasks/`):

```
scikit-learn  torch
```

**Additional dependencies** — B-GAN airfoil generation (`airfoil_bgan/`):

```
tensorflow  numpy
```

Install with pip (or the equivalent in your environment manager):

```bash
pip install numpy pandas matplotlib scipy scikit-learn torch tensorflow
```

All scripts are run from the **repository root** so that relative paths to
`data/` and `figures_tables/` resolve correctly.

**Example — design-space plots:**

```bash
python scripts/33_design_space_plots.py
# Input:  data/initial_10000_wing_population.csv
# Output: figures_tables/chapter_33/  (13 PNG files)
```

**Example — aerodynamic envelopes:**

```bash
python scripts/71_aerodynamic_envelopes.py
# Input:  data/uav_aid_1000_wing_polars.csv
# Output: figures_tables/chapter_71/  (4 PNGs + 2 CSVs)
```

For the complete script inventory, required inputs, and generated outputs for
every script see [`scripts/README.md`](scripts/README.md).

---

## Reproducing the manuscript

Scripts marked *non-public input* require the full processed database, which
is not included in the public release.

| Manuscript chapter | Script | Public data only |
|---|---|:---:|
| §3.3 Design-space construction | [`scripts/33_design_space_plots.py`](scripts/33_design_space_plots.py) | ✓ |
| §6.1.1 Subset representativeness | [`scripts/611_design_space_representativeness.py`](scripts/611_design_space_representativeness.py) | ✓ |
| §6.1.2 Convergence-rate diagnostics | — (outputs pre-generated; requires non-public input) | — |
| §6.1.3 y⁺ quality diagnostics | [`scripts/613_yplus_quality_diagnostics.py`](scripts/613_yplus_quality_diagnostics.py) | ✓ |
| §6.1.4 Coefficient quality checks | [`scripts/614_coefficient_quality_checks.py`](scripts/614_coefficient_quality_checks.py) | — |
| §7.1 Aerodynamic envelopes | [`scripts/71_aerodynamic_envelopes.py`](scripts/71_aerodynamic_envelopes.py) | ✓ |
| §7.2 Polar characteristics | [`scripts/72_aerodynamic_polar_characteristics.py`](scripts/72_aerodynamic_polar_characteristics.py) | ✓ |
| §7.3 Stall behaviour | [`scripts/73_stall_behavior.py`](scripts/73_stall_behavior.py) | ✓ |
| §7.4 Aerodynamic design trends | [`scripts/74_aerodynamic_design_trends.py`](scripts/74_aerodynamic_design_trends.py) | ✓ |

**Subset selection** (requires non-public processed database for the 1,000-wing step):

```bash
python scripts/select_public_1000_wings.py   # Input: processed_dataset.csv (non-public)
python scripts/select_public_100_wings.py    # Input: data/uav_aid_1000_wing_polars.csv
```

**ML benchmark — MLP aerodynamic surrogate:**

```bash
# Generate reproducible train/val/test splits (700 / 200 / 100 wings)
python ml_tasks/uav_aid_data_splits.py

# Train the MLP
python ml_tasks/mlp/train_mlp.py

# Run inference with the pretrained model
python ml_tasks/mlp/infer_mlp.py
```

Pre-generated manuscript figures and tables are committed under
`figures_tables/` and can be inspected without re-running any script.

---

## Intended uses

- Aerodynamic surrogate modelling and neural-network benchmarking on 3D wings.
- Design-space exploration and sensitivity analysis in the UAV operating regime.
- Reproducible ML benchmarks on geometry-parametrised aerodynamic datasets.
- Validation of reduced-order aerodynamic models against RANS-quality polar data.
- Research into data-driven stall prediction and lift-curve characterisation.

---

## Scope and limitations

- **Flow regime**: steady RANS only; unsteady and vortex-dominated regimes are
  not represented.
- **Geometry**: tapered, swept, three-section wings; fuselages, nacelles, and
  control surfaces are excluded.
- **AoA range**: −4° to 21°; not all wings have converged solutions at every
  scheduled angle.
- **Operating conditions**: altitude is sampled within the design space and
  atmosphere properties (density, viscosity) are derived from ISA at that
  altitude; the sampled range does not extend to high-altitude regimes.
- **Airfoil parametrisation**: all sections are B-GAN reconstructions of UIUC
  database airfoils; highly cambered or non-UIUC-type sections are outside the
  trained manifold.
- **Public release size**: the polar release covers 1,000 of the 5,572 processed
  wings; full CFD field data are provided for 100 wings only.

---

## Dataset / paper access and citation

> **TODO**: Insert dataset repository URL and DOI once the record is published.

> **TODO**: Insert paper reference and DOI once the manuscript is accepted.

> **TODO**: Add BibTeX citation block here.

---

## Licence

| Component | Licence |
|---|---|
| Source code (`scripts/`, `ml_tasks/`, `airfoil_bgan/`) | [MIT](LICENSE) — © 2026 UAV-iRC |
| Datasets and generated figures (`data/`, `figures_tables/`) | [CC BY 4.0](LICENSE-DATA.md) |
| B-GAN checkpoint (`airfoil_bgan/bgan_8_0/`) | See [`airfoil_bgan/THIRD_PARTY_NOTICES.md`](airfoil_bgan/THIRD_PARTY_NOTICES.md) |

---

## Acknowledgements

> **TODO**: Insert funding body, grant numbers, and institutional acknowledgements.

The B-GAN airfoil parametrisation is based on the Bézier-GAN implementation
of Wei Chen (IDEAL Lab, University of Maryland), trained on the UIUC airfoil
database. See [`airfoil_bgan/THIRD_PARTY_NOTICES.md`](airfoil_bgan/THIRD_PARTY_NOTICES.md)
for full attribution.

---

## Contact

> **TODO**: Insert corresponding-author contact details or repository issue tracker link.
