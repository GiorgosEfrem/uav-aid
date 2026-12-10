# Public datasets

## 1,000-wing aerodynamic-polar dataset

The public polar release is a deterministic, space-filling subset selected from the curated aerodynamic population. Selection uses the 11 planform variables, 24 B-GAN latent coordinates, velocity, and $log_{10}(Re)$, giving a **37-feature selection space**. Aerodynamic coefficients are not used in the selection metric.

| File | Description |
|---|---|
| [`data/uav_aid_1000_wing_polars.csv`](data/uav_aid_1000_wing_polars.csv) | 10,438 rows; one row per retained wing–AoA pair. Includes `Wing_ID`, AoA, 11 planform variables, 24 B-GAN latent variables, derived geometry, operating conditions, aerodynamic coefficients, and retained numerical-quality metadata. |
| [`data/uav_aid_1000_wing_airfoils.csv`](data/uav_aid_1000_wing_airfoils.csv) | Airfoil \((x,y)\) coordinates for the centerline, kink, and tip sections of all 1,000 released wings. |
| [`data/public_1000_ids.csv`](data/public_1000_ids.csv) | Frozen `Wing_ID` list defining the 1,000-wing public release. |

## Nested public wing subsets

The frozen wing-ID lists define cumulative, nested subsets of the 1,000-wing polar population. The 200-, 400-, and 500-wing lists each include the preceding smaller subset. The 500-wing subset corresponds to the separately distributed full-CFD release. The nested 100-, 200-, and 400-wing subsets are used to optimize geometric-model hyperparameters and perform the ablations in `ml_tasks/mpnn/`; they are included in the 500-wing release, not distributed as separate full-CFD releases.

| File | Description |
|---|---|
| [`data/public_100_ids.csv`](data/public_100_ids.csv) | Frozen `Wing_ID` list defining the nested 100-wing model-development subset. |
| [`data/public_100_wing_coverage_audit.csv`](data/public_100_wing_coverage_audit.csv) | Design-space coverage audit for the 100-wing subset. |
| [`data/public_200_ids.csv`](data/public_200_ids.csv) | Frozen `Wing_ID` list defining the cumulative 200-wing model-development subset. |
| [`data/public_200_wing_coverage_audit.csv`](data/public_200_wing_coverage_audit.csv) | Design-space coverage audit for the 200-wing subset. |
| [`data/public_400_ids.csv`](data/public_400_ids.csv) | Frozen `Wing_ID` list defining the cumulative 400-wing model-development subset. |
| [`data/public_400_wing_coverage_audit.csv`](data/public_400_wing_coverage_audit.csv) | Design-space coverage audit for the 400-wing subset. |
| [`data/public_500_ids.csv`](data/public_500_ids.csv) | Frozen `Wing_ID` list defining the 500-wing full-CFD public release. |
| [`data/public_500_wing_coverage_audit.csv`](data/public_500_wing_coverage_audit.csv) | Design-space coverage audit for the 500-wing subset. |

The separately distributed full-CFD data include, where available:

- parametric wing definitions and airfoil coordinates;
- OpenVSP and CAD geometry;
- computational meshes;
- Fluent case and solution files;
- aerodynamic force and moment histories;
- case-level numerical metadata;
- surface pressure and wall-shear field data.

For access to the separately distributed 500-wing full-CFD data, see the [repository README](../README.md#public-500-wing-full-cfd-dataset).

## Additional registry files

| File | Description |
|---|---|
| [`data/initial_10000_wing_population.csv`](data/initial_10000_wing_population.csv) | Full 10,000-wing design-space registry containing geometry and operating-condition information. |
| [`data/processed_5572_ids.csv`](data/processed_5572_ids.csv) | Frozen `Wing_ID` list defining the 5,572-wing CFD production population. |

---


