# UAV-AID: UAV Aerodynamic Information Dataset

**UAV-AID (UAV Aerodynamic Information Dataset)** is a three-dimensional steady-RANS aerodynamic dataset for fixed-wing UAV lifting surfaces, spanning broad variations in planform geometry, airfoil shape, scale, Reynolds number, and angle of attack. This repository provides the public UAV-AID datasets together with the code required to reproduce their selection, audit, aerodynamic characterization, and machine-learning benchmark workflows.


## Dataset at a glance

| Property | Value |
|---|---|
| Design-space registry | 10,000 conventional & BWB UAV lifting surfaces |
| CFD production population & CFD records | 5,572 wings · 64,422 wing–AoA cases|
| Curated aerodynamic population | 5,352 wings · 52,471 retained wing–AoA records |
| **Public aerodynamic-coefficients dataset** | 1,000 filtered wings · 10,438 filtered wing–AoA records |
| **Nested full-CFD release** | 100 wings · subset of the 1,000-wing release |
| Nominal AoA schedule | −4° to 21° · up to 14 scheduled angles |
| CFD method | 3D steady RANS · k-ω SST |
| Wing planform parametrization | 11 geometric parameters 
| Airfoil representation | 3 × 8-D B-GAN latent vectors · generator trained on UIUC airfoils |



## Dataset hierarchy and public releases

The UAV-AID production and curation workflow is summarized below.

![UAV-AID dataset hierarchy and curation workflow](<figures_tables/data audit flowchart.drawio.png>)

*Figure 1. Hierarchical relationship between the registered design-space population, the processed CFD population, the wings with aerodynamic results, and the successive filtering stages used to define the final curated aerodynamic subset.*

Starting from the **10,000 registered wings**, CFD production was initiated for **5,572 processed wings**. Of these, **5,448 wings** produced aerodynamic results, corresponding to **64,422 wing–AoA records**. The available aerodynamic data were then subjected to a hierarchical curation procedure consisting of:

1. retaining cases with aerodynamic results;
2. CFD convergence filtering;
3. surface-mean $y^+$ compliance filtering; and
4. coefficient-based filtering.

The final **curated aerodynamic subset** contains **5,352 wings** and **52,471 retained wing–AoA records**. This curated population forms the parent population for the public UAV-AID releases.

### Public 1,000-wing aerodynamic-coefficients dataset

A deterministic space-filling subset of **1,000 wings** is selected from the curated aerodynamic population. The release provides aerodynamic coefficients corresponding to the scheduled AoA range for each selected geometry (geometry-wise aerodynamic polars)together with the corresponding planform variables, B-GAN latent coordinates, cartesian airfoil coordinates, operating conditions, aerodynamic coefficients, and retained numerical-quality metadata.

### Nested 100-wing full-CFD dataset

A second deterministic space-filling selection is performed from the frozen 1,000-wing public release to define the **100-wing full-CFD subset**. This nested release provides the corresponding high-fidelity CFD assets, including geometry files, computational meshes, solver files, force and moment histories, case metadata, and distributed surface-field data.

The two public datasets should therefore be interpreted as **nested subsets of the final curated aerodynamic population**.



## UAV design-space overview

Each lifting surface is represented by **two trapezoidal planform sections** defined across three spanwise stations: centerline, kink, and tip.

![Parametric wing planform representation](<figures_tables/UAV parametrization.png>)

*Figure 2. Parametric wing planform representation*

The sampled geometric space contains:

- **Planform geometry — 11 variables**  
  Two span parameters, three chord lengths, two sweep angles, two twist angles, and two dihedral angles. As shown in Figure 2.

- **Airfoil geometry — 24 variables**  
  Three independently sampled eight-dimensional B-GAN latent vectors defining the centerline, kink, and tip airfoils.

Together these form a **35-dimensional geometric sampling space**. The B-GAN generator was trained on the UIUC airfoil database and maps each latent vector deterministically to a smooth airfoil geometry on the learned airfoil manifold.

Operating conditions are assigned according to UAV scale class. Each wing receives a prescribed cruise velocity that remains fixed throughout its AoA sweep. All cases are defined at **sea-level conditions**, so Reynolds number is determined by the assigned velocity and mean aerodynamic chord.

Design-space sampling is implemented in
[`scripts/design_space_sampling.py`](scripts/design_space_sampling.py).

Airfoil coordinates for the public 1,000-wing release are stored in
[`data/uav_aid_1000_wing_airfoils.csv`](data/uav_aid_1000_wing_airfoils.csv).



## Repository structure

```text
uav-aid/
├── data/                 # Public dataset files and frozen ID lists
├── scripts/              # Dataset analysis, audit, plotting, and selection
│   └── README.md         # Script inventory, inputs, outputs, and commands
├── figures_tables/       # Pre-generated manuscript/public-release outputs
│   ├── chapter_33/       # Design-space maps and distributions
│   ├── chapter_5/        # CFD production summary
│   ├── chapter_611/      # Design-space/subset representativeness
│   ├── chapter_612/      # Convergence-rate diagnostics
│   ├── chapter_613/      # Near-wall y⁺ diagnostics
│   ├── chapter_614/      # Coefficient-quality checks
│   ├── chapter_71/       # Aerodynamic envelopes
│   ├── chapter_72/       # Polar-derived characteristics
│   ├── chapter_73/       # Stall-related behavior
│   └── chapter_74/       # Geometry/operating-condition trends
├── ml_tasks/             # Machine-learning benchmark workflows
│   ├── mlp/              # MLP aerodynamic surrogate
│   └── gdl/              # Geometric deep-learning benchmark
├── airfoil_bgan/         # B-GAN checkpoint and reconstruction utilities
├── LICENSE               # MIT licence for source code
└── LICENSE-DATA.md       # CC BY 4.0 licence for released data
```

For folder-level details, use the README file located inside each major repository directory.



## Dependencies

For most workflows Python 3.9 or newer is recommended. Machine-learning workflows have additional dependencies documented in their respective subdirectories. These should be installed only when the corresponding workflow is required.

* numpy
* pandas
* scipy
* matplotlib
* seaborn
* pytorch
* scikit-learn
* tensorflow



## Machine-learning benchmarks

The repository includes reproducible machine-learning workflows for aerodynamic surrogate modelling.

### Neural Network aerodynamic surrogate

This section should contain the machine learning task and an image representing the model.

### GDL task (to be determined)

This section should contain the machine learning task and an image representing the model.


## Intended uses

UAV-AID is intended for research tasks including:

- aerodynamic coefficient and polar surrogate modelling;
- geometry-to-aerodynamics learning;
- UAV wing design-space exploration;
- geometric or graph deep learning using distributed wing-surface fields;
- benchmarking reduced-order and machine-learning aerodynamic models;
- reproducible evaluation of aerodynamic learning methods across a broad finite-wing design space.


## Scope and limitations

- **Configuration scope** — UAV-AID represents isolated lifting surfaces. Fuselage, empennage, propulsion-system, and complete-aircraft interference effects are not included unless explicitly represented by a configuration.

- **Numerical model** — all production simulations use three-dimensional steady RANS with the fully turbulent k-ω
SST model.

- **Low-Reynolds-number interpretation** — configurations at low and transitional Reynolds numbers are still evaluated with the fully turbulent RANS formulation; no explicit transition model is used.

- **Stall and post-stall behavior** — the AoA schedule extends toward stall onset, but the dataset is not intended as a post-stall database.

- **Polar completeness** — not every wing contains a valid solution at every scheduled AoA. High-AoA availability is reduced by stall-triggered termination, numerical non-convergence, and subsequent data-quality filtering.

- **Geometry representation** — each lifting surface uses two trapezoidal planform sections with three spanwise airfoil stations. The representation supports conventional, flying-wing, and BWB-like lifting surfaces, but it does not span all physically possible aircraft geometries.

- **Airfoil representation** — generated sections are constrained to the geometric manifold learned by the B-GAN trained on the UIUC airfoil database. The sampled population should therefore not be interpreted as exhaustive coverage of all physically admissible or UAV-specific airfoils.

- **Public release size** — the coefficient-level public release contains 1,000 wings, while full CFD solution data are provided for a nested 100-wing subset. The complete production database is not publicly distributed.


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
