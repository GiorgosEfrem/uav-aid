# UAV-AID: UAV Aerodynamic Information Dataset

**UAV-AID (UAV Aerodynamic Information Dataset)** is a three-dimensional steady-RANS aerodynamic dataset for fixed-wing UAV lifting surfaces, spanning broad variations in planform geometry, airfoil shape, scale, Reynolds number, and angle of attack. This repository provides the public UAV-AID datasets together with the code required to reproduce their selection, audit, aerodynamic characterization, and machine-learning benchmark workflows.

---

## Dataset at a glance

| Property | Value |
|---|---|
| Design-space registry | 10,000 wings |
| CFD production population | 5,572 wings |
| Wings with aerodynamic CFD results | 5,448 wings |
| Aerodynamic CFD records | 64,422 wing–AoA cases |
| Curated aerodynamic population | 5,352 wings · 52,471 retained wing–AoA records |
| Public aerodynamic-polar release | 1,000 wings · geometry-wise AoA polars |
| Nested full-CFD release | 100 wings · subset of the 1,000-wing release |
| Nominal AoA schedule | −4° to 21° · up to 14 scheduled angles |
| UAV scale classes | Class I · Class II · Class III |
| CFD method | 3D steady RANS · \(k\)-\(\omega\) SST |
| Airfoil representation | 3 × 8-D B-GAN latent vectors · generator trained on UIUC airfoils |
| Operating altitude | Sea level |
| Code licence | MIT |
| Data licence | CC BY 4.0 |

---

## What UAV-AID contains

UAV-AID follows a traceable hierarchy from the original design-space registry to the two nested public releases:

```mermaid
flowchart LR
    A["10,000-wing<br/>design-space registry"]
    -->|"CFD campaign"| B["5,572-wing<br/>production population"]

    B --> C["5,448 wings with CFD results<br/>64,422 wing–AoA records"]

    C -->|"convergence + mean y⁺<br/>+ coefficient-quality filtering"| D["Curated aerodynamic population<br/>5,352 wings · 52,471 records"]

    D -->|"deterministic<br/>space-filling selection"| E["Public 1,000-wing<br/>polar dataset"]

    E -->|"deterministic<br/>space-filling selection"| F["Nested 100-wing<br/>full-CFD dataset"]
```

The **10,000-wing registry** defines the intended UAV-oriented geometric and operating-condition space. CFD production was initiated for **5,572** registry configurations, of which **5,448** produced at least one aerodynamic result. A reproducible quality-control procedure was then applied at the individual wing–AoA level using convergence, surface-mean \(y^+\), and aerodynamic-coefficient criteria.

The resulting curated aerodynamic population forms the parent population for the two public releases. The **1,000-wing polar dataset** provides coefficient-level aerodynamic data, while the nested **100-wing full-CFD dataset** provides selected geometries, meshes, solver files, histories, and distributed surface-field data.

---

## UAV design-space overview

Each lifting surface is represented by **two trapezoidal planform sections** defined across three spanwise stations: centerline, kink, and tip.

The sampled geometric space contains:

- **Planform geometry — 11 variables**  
  Two span parameters, three chord lengths, two sweep angles, two twist angles, and two dihedral angles.

- **Airfoil geometry — 24 variables**  
  Three independently sampled eight-dimensional B-GAN latent vectors defining the centerline, kink, and tip airfoils.

Together these form a **35-dimensional geometric sampling space**. The B-GAN generator was trained on the UIUC airfoil database and maps each latent vector deterministically to a smooth airfoil geometry on the learned airfoil manifold.

Operating conditions are assigned according to UAV scale class. Each wing receives a prescribed cruise velocity that remains fixed throughout its AoA sweep. All cases are defined at **sea-level conditions**, so Reynolds number is determined by the assigned velocity and mean aerodynamic chord.

Design-space sampling is implemented in
[`scripts/design_space_sampling.py`](scripts/design_space_sampling.py).

Airfoil coordinates for the public 1,000-wing release are stored in
[`data/uav_aid_1000_wing_airfoils.csv`](data/uav_aid_1000_wing_airfoils.csv).

---

## Public datasets

### 1,000-wing aerodynamic-polar dataset

The public polar release is a deterministic, space-filling subset selected from the curated aerodynamic population. Selection uses the 11 planform variables, 24 B-GAN latent coordinates, velocity, and \(\log_{10}(Re)\), giving a **37-feature selection space**. Aerodynamic coefficients are not used in the selection metric.

| File | Description |
|---|---|
| [`data/uav_aid_1000_wing_polars.csv`](data/uav_aid_1000_wing_polars.csv) | 10,438 rows; one row per retained wing–AoA pair. Includes `Wing_ID`, AoA, 11 planform variables, 24 B-GAN latent variables, derived geometry, operating conditions, aerodynamic coefficients, and retained numerical-quality metadata. |
| [`data/uav_aid_1000_wing_airfoils.csv`](data/uav_aid_1000_wing_airfoils.csv) | Airfoil \((x,y)\) coordinates for the centerline, kink, and tip sections of all 1,000 released wings. |
| [`data/public_1000_ids.csv`](data/public_1000_ids.csv) | Frozen `Wing_ID` list defining the 1,000-wing public release. |

### Nested 100-wing full-CFD dataset

The full-CFD release contains 100 wings selected from the frozen 1,000-wing polar population using the same deterministic space-filling methodology.

| File | Description |
|---|---|
| [`data/public_100_ids.csv`](data/public_100_ids.csv) | Frozen `Wing_ID` list defining the 100-wing full-CFD release. |
| [`data/public_100_wing_coverage_audit.csv`](data/public_100_wing_coverage_audit.csv) | Design-space coverage audit for the nested 100-wing subset. |

The separately distributed full-CFD data include, where available:

- parametric wing definitions and airfoil coordinates;
- OpenVSP and CAD geometry;
- computational meshes;
- Fluent case and solution files;
- aerodynamic force and moment histories;
- case-level numerical metadata;
- surface pressure and wall-shear field data.

See [Dataset / paper access and citation](#dataset--paper-access-and-citation).

### Additional registry files

| File | Description |
|---|---|
| [`data/initial_10000_wing_population.csv`](data/initial_10000_wing_population.csv) | Full 10,000-wing design-space registry containing geometry and operating-condition information. |
| [`data/processed_5572_ids.csv`](data/processed_5572_ids.csv) | Frozen `Wing_ID` list defining the 5,572-wing CFD production population. |

---

## Repository structure

```text
uav-aid/
├── data/                          # Public dataset files and frozen ID lists
├── scripts/                       # Dataset analysis, audit, plotting, and selection
│   └── README.md                  # Script inventory, inputs, outputs, and commands
├── figures_tables/                # Pre-generated manuscript/public-release outputs
│   ├── chapter_33/                # Design-space maps and distributions
│   ├── chapter_5/                 # CFD production summary
│   ├── chapter_611/               # Design-space/subset representativeness
│   ├── chapter_612/               # Convergence-rate diagnostics
│   ├── chapter_613/               # Near-wall y⁺ diagnostics
│   ├── chapter_614/               # Coefficient-quality checks
│   ├── chapter_71/                # Aerodynamic envelopes
│   ├── chapter_72/                # Polar-derived characteristics
│   ├── chapter_73/                # Stall-related behavior
│   └── chapter_74/                # Geometry/operating-condition trends
├── ml_tasks/                      # Machine-learning benchmark workflows
│   ├── mlp/                       # MLP aerodynamic surrogate
│   └── gdl/                       # Geometric deep-learning benchmark
├── airfoil_bgan/                  # B-GAN checkpoint and reconstruction utilities
├── LICENSE                        # MIT licence for source code
└── LICENSE-DATA.md                # CC BY 4.0 licence for released data
```

For folder-level details, use the README file located inside each major repository directory.

---

## Quick start

### Core analysis dependencies

Most dataset-analysis and plotting scripts require:

```text
numpy
pandas
matplotlib
scipy
```

Install them with:

```bash
pip install numpy pandas matplotlib scipy
```

Machine-learning and B-GAN workflows have additional dependencies documented in their respective subdirectories. Avoid installing all optional ML frameworks unless those workflows are required.

Run repository scripts from the **repository root** so that relative paths to `data/` and `figures_tables/` resolve correctly.

### Example — design-space plots

```bash
python scripts/33_design_space_plots.py
```

Input:

```text
data/initial_10000_wing_population.csv
```

Output:

```text
figures_tables/chapter_33/
```

### Example — aerodynamic-envelope analysis

```bash
python scripts/71_aerodynamic_envelopes.py
```

Input:

```text
data/uav_aid_1000_wing_polars.csv
```

Output:

```text
figures_tables/chapter_71/
```

For the complete script inventory, required inputs, generated outputs, and exact commands, see
[`scripts/README.md`](scripts/README.md).

---

## Manuscript analyses and reproducibility

The public repository distinguishes between:

- **exactly reproducible analyses**, for which the manuscript input data are public;
- **public-release analogues**, which reproduce the same analysis on the released 1,000- or 100-wing subsets;
- **production-level analyses**, which require the complete non-public production database.

This distinction is intentional: the public releases provide reproducible dataset-use workflows without implying that every production-level audit figure can be regenerated from public data alone.

| Manuscript section | Analysis | Repository script | Public repository support |
|---|---|---|---|
| §3.3 | Design-space definition and coverage | [`scripts/33_design_space_plots.py`](scripts/33_design_space_plots.py) | **Exact** |
| §6.1.1 | Design-space / subset representativeness | [`scripts/611_design_space_representativeness.py`](scripts/611_design_space_representativeness.py) | **Public-release analogue** |
| §6.1.2 | AoA-level convergence audit | — | **Requires non-public production data** |
| §6.1.3 | Near-wall \(y^+\) diagnostics | [`scripts/613_yplus_quality_diagnostics.py`](scripts/613_yplus_quality_diagnostics.py) | **Public-release analogue where applicable** |
| §6.1.4 | Coefficient-quality checks | [`scripts/614_coefficient_quality_checks.py`](scripts/614_coefficient_quality_checks.py) | **Production-level exact audit requires non-public data** |
| §7.1 | Global aerodynamic envelopes | [`scripts/71_aerodynamic_envelopes.py`](scripts/71_aerodynamic_envelopes.py) | **Public-release analogue** |
| §7.2 | Polar-derived aerodynamic characteristics | [`scripts/72_aerodynamic_polar_characteristics.py`](scripts/72_aerodynamic_polar_characteristics.py) | **Public-release analogue** |
| §7.3 | Stall-related behavior | [`scripts/73_stall_behavior.py`](scripts/73_stall_behavior.py) | **Public-release analogue** |
| §7.4 | Geometry and operating-condition trends | [`scripts/74_aerodynamic_design_trends.py`](scripts/74_aerodynamic_design_trends.py) | **Public-release analogue** |

Pre-generated manuscript and public-release figures/tables are stored under
[`figures_tables/`](figures_tables/).

---

## Public-subset selection

The 1,000-wing release is selected from the curated aerodynamic population and therefore requires the non-public processed database:

```bash
python scripts/select_public_1000_wings.py
```

The nested 100-wing release is selected directly from the frozen 1,000-wing public population:

```bash
python scripts/select_public_100_wings.py
```

Both workflows use deterministic farthest-point/maximin selection after normalization of the selected design and operating-condition features.

---

## Machine-learning benchmarks

The repository includes reproducible machine-learning workflows for aerodynamic surrogate modelling.

### MLP aerodynamic surrogate

```bash
# Generate frozen train/validation/test splits
python ml_tasks/uav_aid_data_splits.py

# Train the MLP baseline
python ml_tasks/mlp/train_mlp.py

# Run inference with the trained model
python ml_tasks/mlp/infer_mlp.py
```

Additional geometric deep-learning workflows are documented under
[`ml_tasks/gdl/`](ml_tasks/gdl/).

---

## Intended uses

UAV-AID is intended for research tasks including:

- aerodynamic coefficient and polar surrogate modelling;
- geometry-to-aerodynamics learning;
- UAV wing design-space exploration;
- data-driven modelling of nonlinear lift behavior and stall onset;
- geometric or graph deep learning using distributed wing-surface fields;
- benchmarking reduced-order and machine-learning aerodynamic models;
- reproducible evaluation of aerodynamic learning methods across a broad finite-wing design space.

---

## Scope and limitations

- **Configuration scope** — UAV-AID represents isolated lifting surfaces. Fuselage, empennage, propulsion-system, and complete-aircraft interference effects are not included unless explicitly represented by a configuration.

- **Numerical model** — all production simulations use three-dimensional steady RANS with the fully turbulent \(k\)-\(\omega\) SST model.

- **Low-Reynolds-number interpretation** — configurations at low and transitional Reynolds numbers are still evaluated with the fully turbulent RANS formulation; no explicit transition model is used.

- **Stall and post-stall behavior** — the AoA schedule extends toward stall onset, but the dataset is not intended as a post-stall database. Further AoA points are not simulated after the adopted stall criterion is triggered.

- **Polar completeness** — not every wing contains a valid solution at every scheduled AoA. High-AoA availability is reduced by stall-triggered termination, numerical non-convergence, and subsequent data-quality filtering.

- **Geometry representation** — each lifting surface uses two trapezoidal planform sections with three spanwise airfoil stations. The representation supports conventional, flying-wing, and BWB-like lifting surfaces, but it does not span all physically possible aircraft geometries.

- **Airfoil representation** — generated sections are constrained to the geometric manifold learned by the B-GAN trained on the UIUC airfoil database. The sampled population should therefore not be interpreted as exhaustive coverage of all physically admissible or UAV-specific airfoils.

- **Public release size** — the coefficient-level public release contains 1,000 wings, while full CFD solution data are provided for a nested 100-wing subset. The complete production database is not publicly distributed.

---

## Dataset / paper access and citation

> **TODO:** Insert the public dataset repository URL and DOI once the release record is finalized.

> **TODO:** Insert the UAV-AID manuscript citation and DOI once available.

> **TODO:** Add the recommended BibTeX citation block.

---

## Licence

| Component | Licence |
|---|---|
| Source code (`scripts/`, `ml_tasks/`, `airfoil_bgan/`) | [MIT](LICENSE) — © 2026 UAV-iRC |
| Released datasets and generated figures (`data/`, `figures_tables/`) | [CC BY 4.0](LICENSE-DATA.md) |
| B-GAN checkpoint (`airfoil_bgan/bgan_8_0/`) | See [`airfoil_bgan/THIRD_PARTY_NOTICES.md`](airfoil_bgan/THIRD_PARTY_NOTICES.md) |

---

## Acknowledgements

This research was supported by the **Hellenic Foundation for Research and Innovation (HFRI)** under the Basic Research Financing programme of the National Recovery and Resilience Plan, Project No. **016429**, Project Acronym **INDIANA**.

Results presented in this work were produced using the **Aristotle University of Thessaloniki (AUTh) High Performance Computing Infrastructure and Resources**.

The B-GAN airfoil parametrisation is based on the Bézier-GAN implementation of Wei Chen (IDEAL Lab, University of Maryland), trained on the UIUC airfoil database. See
[`airfoil_bgan/THIRD_PARTY_NOTICES.md`](airfoil_bgan/THIRD_PARTY_NOTICES.md)
for full attribution.

---

## Contact

> **TODO:** Insert corresponding-author contact details and/or the preferred repository issue-tracker link.
