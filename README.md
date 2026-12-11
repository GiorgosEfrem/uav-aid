# UAV-AID: Unmanned Aerial Vehicle - Aerodynamic Information Dataset

**UAV-AID** is a three-dimensional steady-RANS aerodynamic dataset for fixed-wing UAV lifting surfaces, spanning broad variations in planform geometry, airfoil shape, scale, Reynolds number, and angle of attack. This repository provides the public UAV-AID datasets together with the code required to reproduce their selection, audit, aerodynamic characterization, and machine-learning benchmark workflows.

<img src="figures_tables/UAV-AID.png" alt="UAV-AID">

## Dataset at a glance

| Property | Value |
|---|---|
| Design-space registry | 10,000 conventional & BWB UAV lifting surfaces |
| CFD production population & CFD records | 5,572 wings · 64,422 wing–AoA cases|
| Curated aerodynamic population | 5,352 wings · 52,471 retained wing–AoA records |
| **Public aerodynamic-coefficients dataset** | 1,000 filtered wings · 10,438 filtered wing–AoA records |
| **Public full-CFD release** | 500 wings · subset of the 1,000-wing release |
| Nominal AoA schedule | −4° to 21° · up to 14 scheduled angles |
| CFD method | 3D steady RANS · k-ω SST |
| Wing planform parametrization | 11 geometric parameters 
| Airfoil representation | 3 × 8-D B-GAN latent vectors · generator trained on UIUC airfoils |



## Dataset hierarchy and public releases

The UAV-AID production and curation workflow is summarized below.

<img src="figures_tables/data_audit_flowchart.png" alt="UAV-AID dataset hierarchy and curation workflow">

*Figure 1. Hierarchical relationship between the registered design-space population, the processed CFD population, the wings with aerodynamic results, and the successive filtering stages used to define the final curated aerodynamic subset.*

Starting from the **10,000 registered wings**, CFD production was initiated for **5,572 processed wings**. Of these, **5,448 wings** produced aerodynamic results, corresponding to **64,422 wing–AoA records**. The available aerodynamic data were then subjected to a hierarchical curation procedure consisting of:

1. retaining cases with aerodynamic results;
2. CFD convergence filtering;
3. surface-mean $y^+$ compliance filtering; and
4. coefficient-based filtering.

The final **curated aerodynamic subset** contains **5,352 wings** and **52,471 retained wing–AoA records**. This curated population forms the parent population for the public UAV-AID releases.

### Public 1,000-wing aerodynamic-coefficients dataset

A deterministic space-filling subset of **1,000 wings** is selected from the curated aerodynamic population. The release provides aerodynamic coefficients corresponding to the scheduled AoA range for each selected geometry (geometry-wise aerodynamic polars)together with the corresponding planform variables, B-GAN latent coordinates, cartesian airfoil coordinates, operating conditions, aerodynamic coefficients, and retained numerical-quality metadata.

The coefficient-level release is included directly in this repository:

* `data/uav_aid_1000_wing_polars.csv`
* `data/uav_aid_1000_wing_airfoils.csv`

### Public 500-wing full-CFD dataset

A deterministic space-filling selection from the frozen 1,000-wing public release defines the **500-wing full-CFD subset**. This release provides the corresponding high-fidelity CFD assets, including geometry files, computational meshes, solver files, force and moment histories, case metadata, and distributed surface-field data. The nested 100-, 200-, and 400-wing subsets are used to optimize geometric-model hyperparameters and perform the ablations in `ml_tasks/mpnn/`; they are not the size of the publicly distributed full-CFD release.

The full-CFD release is hosted on Hugging Face because of its substantially larger storage requirements:
[UAV-AID-500 on Hugging Face](https://huggingface.co/datasets/george-erfem/UAV-AID-500)

The coefficient-level release and the full-CFD release are nested subsets of the final curated aerodynamic population; the full-CFD release is itself a 500-wing subset of the 1,000-wing coefficient-level release.


## UAV design-space overview

Each lifting surface is represented by **two trapezoidal planform sections** defined across three spanwise stations: centerline, kink, and tip.


<img src="figures_tables/INDIANA_design_space.png" alt="Parametric wing planform representation">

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


## Automated CFD generation framework

UAV-AID was generated using an automated Python-based CFD workflow that connects geometry generation, mesh generation, solver execution, convergence monitoring, stall detection, and post-processing. Find more about the framework in this publication: [An Automated Framework for Streamlined CFD-Based Design and Optimization of Fixed-Wing UAV Wings](https://www.mdpi.com/1999-4893/18/4/186). OpenVSP is used for parametric wing construction, ANSA for automated preprocessing and meshing, and ANSYS Fluent/PyFluent for the AoA-resolved CFD calculations and extraction of aerodynamic quantities.

<img src="figures_tables/automated_cfd_framework.png" alt="Automated CFD framework used to generate UAV-AID" height="650">

*Figure 3. Automated CFD framework used to generate the UAV-AID production database.*

The present repository focuses on the resulting datasets, their audit and characterization, and the reproducible benchmark workflows. Detailed implementation and validation of the automated CFD framework are documented in the associated framework publication.


## Repository structure

```text
uav-aid/
├── airfoil_bgan/          # Airfoil generator and pretrained B-GAN checkpoint
│   └── bgan_8_0/
├── data/                  # Public coefficient data, registry, and frozen ID lists
├── fetch_fields_fluent/   # Extract surface and slice fields from Fluent files
├── figures_tables/        # Pre-generated manuscript/public-release outputs
│   ├── chapter_32/        # Airfoil-representation outputs
│   ├── chapter_33/        # Design-space maps and distributions
│   ├── chapter_5/         # CFD production summary
│   ├── chapter_611/       # Design-space/subset representativeness
│   ├── chapter_612/       # Convergence-rate diagnostics
│   ├── chapter_613/       # Near-wall y⁺ diagnostics
│   ├── chapter_614/       # Coefficient-quality checks
│   ├── chapter_71/        # Aerodynamic envelopes
│   ├── chapter_72/        # Polar-derived characteristics
│   ├── chapter_73/        # Stall-related behavior
│   └── chapter_74/        # Geometry/operating-condition trends
├── graphs/                # Graph construction and field mapping scripts
│   ├── cfd_mesh_graphs/
│   └── custom_graphs_and_mapping/
│       └── grid_study/
├── ml_tasks/              # Machine-learning benchmark workflows
│   ├── mlp/               # MLP aerodynamic-coefficient surrogate
│   └── mpnn/              # MPNN surface-field surrogate and ablations
├── scripts/               # Dataset sampling, selection, audit, and analysis
├── LICENSE                # MIT licence for source code
├── README.md
└── LICENSE-DATA.md        # CC BY 4.0 licence for released data
```

The tree shows directories and selected root files, not every file. Folder-level
READMEs are available in [`airfoil_bgan/`](airfoil_bgan/README.md),
[`data/`](data/README.md), [`fetch_fields_fluent/`](fetch_fields_fluent/README.md),
[`ml_tasks/`](ml_tasks/README.md), and [`scripts/`](scripts/README.md).


## Dependencies

Python 3.9 or newer is recommended. Dependencies vary by workflow; see the
[`ml_tasks` README](ml_tasks/README.md) and the README files in the relevant
directories. The MLP benchmark uses PyTorch and scikit-learn. The MPNN workflow
also uses PyTorch Geometric and requires preprocessed CFD surface data.


## Machine-learning benchmarks

The repository includes reproducible benchmark workflows at both integrated-coefficient and distributed surface-field levels. The benchmark-specific README files contain the corresponding preprocessing, split, training, and evaluation details.


### MLP aerodynamic-coefficient surrogate

The coefficient-level benchmark uses a fully connected multilayer perceptron
(MLP) to map wing geometry, airfoil latent coordinates, operating conditions,
and angle of attack to the integrated aerodynamic coefficients $C_L$, $C_D$,
and $C_{m,0}$. Its four-hidden-layer `WingMLP` baseline is implemented under
`ml_tasks/mlp/` and trained using the public 1,000-wing polar dataset.

<img src="ml_tasks/mlp/model_files/Vanila_MLP.png" alt="MLP aerodynamic-coefficient surrogate">

*Figure 4. MLP for prediction of integrated aerodynamic coefficients from wing geometry and operating-condition features.*

The complete workflow and released checkpoint are documented in
[`ml_tasks/README.md`](ml_tasks/README.md).

### Geometric deep-learning surface-field surrogate (MPNN)

The geometric deep-learning benchmark is a message-passing neural network
(MPNN), implemented under `ml_tasks/mpnn/`. It represents a wing surface mesh
as a graph, encodes node and edge geometry, and combines the resulting node
embeddings with global wing and operating-condition features. The model
predicts node-wise pressure coefficient ($C_p$) and skin-friction components
($C_{f,x}$, $C_{f,y}$, $C_{f,z}$); surface integration utilities recover
global aerodynamic coefficients from these predicted fields.

<img src="ml_tasks/mpnn/model_files/MPNN_model.png" alt="MPNN surface-field surrogate">

*Figure 5. Message-passing neural network for prediction of distributed wing-surface pressure and skin-friction fields.*

The MPNN code includes feature engineering, wing-level data splitting,
PyTorch Geometric dataset construction, training, evaluation, and ablation
scripts. Its full-CFD preprocessing inputs are not included in this repository;
the model artifacts and data prerequisites are described in the
[`ml_tasks` README](ml_tasks/README.md).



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

- **Public release size** — the coefficient-level public release contains 1,000 wings, while full CFD solution data are provided for a nested 500-wing subset. The complete production database is not publicly distributed.


## Disclaimer and safety notice

The datasets, source code, pretrained models, and computational
tools provided within UAV-AID are intended for research,
educational, and preliminary aerodynamic design purposes.

The accuracy, reliability, and robustness of the provided
data and models cannot be guaranteed. Neither the CFD results
nor the machine-learning predictions should be considered
a substitute for independent engineering analysis,
experimental validation, or airworthiness assessment.

**The provided data, software, and models must not be relied
upon to fly any aircraft, manned or unmanned, or to make
safety-critical engineering or operational decisions.**

All materials are provided "as is", without warranty of any
kind, express or implied. Any use of the provided resources
is entirely at the user's own risk. The authors and contributing
institutions accept no responsibility for any damage, injury,
loss, or consequences arising from their use.


## Paper access and citation

### UAV-AID dataset

The manuscript describing the UAV-AID dataset is in preparation. Its citation
and DOI will be added here when published.

### Graph neural network benchmark

If you use the patch-graph construction or the message passing neural network
benchmark developed for UAV-AID-500, please cite the following work:

> Giorgos Efrem, Chris Pliakos, Leonidas Stefanou, and Pericles Panagiotou.
> “Graph Neural Networks for Predicting Surface Flow Fields on Subsonic UAV Wings.”
> Presented at the 16th EASN Conference, Toulouse, France, 27–30 October 2026.

The proceedings manuscript is in preparation. This entry will be updated with
the published citation and DOI.

## Acknowledgements

This research was supported by the **Hellenic Foundation for Research and Innovation (HFRI)** under the Basic Research Financing programme of the National Recovery and Resilience Plan, Project No. **016429**, Project Acronym **INDIANA**.

Results presented in this work were produced using the **Aristotle University of Thessaloniki (AUTh) High Performance Computing Infrastructure and Resources**.

The B-GAN airfoil parametrisation is based on the Bézier-GAN implementation of Wei Chen (IDEAL Lab, University of Maryland), trained on the UIUC airfoil database. See [`airfoil_bgan/THIRD_PARTY_NOTICES.md`](airfoil_bgan/THIRD_PARTY_NOTICES.md) for full attribution.


## Contact

```
Giorgos Efrem
PhD Student
Laboratory of Fluid Mechanics and Turbomachinery
Mechanical Engineering Department
Aristotle University of Thessaloniki
egiorgosm@meng.auth.gr
```

```
Pericles Panagiotou
Assistant Professor
Laboratory of Fluid Mechanics and Turbomachinery
Mechanical Engineering Department
Aristotle University of Thessaloniki
peripan@auth.gr
```