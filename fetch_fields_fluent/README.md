# Extracting Fluent fields

These scripts extract fields from the [UAV-AID-500 Fluent files](https://huggingface.co/datasets/george-erfem/UAV-AID-500). They require a working ANSYS Fluent installation and license, PyFluent, NumPy, pandas, and SciPy.

Set `DATASET_DIRECTORY` in the desired script to the directory containing the `wing_<ID>` folders. Each folder must contain `wing_<ID>.xml` and the corresponding `wing_<ID>_aoa_<AoA>.cas.h5` case and data files. The XML supplies the available angles of attack and, for slices, the semi-span.

Run the selected script from the repository root, for example:

```bash
python fetch_fields_fluent/get_cfd_surface_fields_CSV.py
```

- `get_cfd_surface_fields_CSV.py` exports pressure and three wall-shear components on the `wing` and `wing_tip` surfaces using Fluent's ASCII exporter.
- `get_cfd_surface_fields_DAT.py` extracts the same fields and coordinates through PyFluent into a space-separated `.dat` file. Its node IDs are generated sequentially, not Fluent mesh node IDs.
- `get_cfd_fields_on_slice_CSV.py` samples velocity, pressure, viscosity ratio, and velocity gradients on ten spanwise planes (10%–99% of semi-span), using 10,000 Latin-hypercube samples per plane.

Outputs are written into each wing folder and existing files are skipped. Both CSV scripts use the same `wing_<ID>_aoa_<AoA>_field_data.csv` name, so move or rename one output before running the other. The scripts launch Fluent with a GUI; adjust the `post_processor` options if needed. On Windows, crash recovery may terminate other running Fluent processes.
