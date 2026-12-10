# Graph Construction

The scripts construct two graph representations of each UAV wing:

- `cfd_mesh_graphs/` uses the original CFD surface mesh.
- `custom_graphs_and_mapping/` creates the coarsened graph used for training.

## CFD surface graphs

The ANSA mesh is converted to a node graph in `01_extract_wing_surface_mesh_graph_ANSA.py`. Nodes retain position, area-weighted unit normal, and physical surface area; mesh edges define adjacency. `02_make_node_id_consistent_with_fields.py` remaps ANSA node IDs to matching Fluent node numbers using coordinates.

Scripts `03` and `04` compile the graph and CFD field CSVs into separate Parquet files.

## Coarsened patch graphs

`01_creating_mapping_custom_graphs.py` applies seeded region growing to partition every wing surface into 8,000 patches. Leading-edge regions receive denser seeds, controlled by `LEADING_EDGE_CHORD_FRACTION = 0.16`. Patches grow across edges until neighboring nodes differ from the seed normal by more than `5°`.

![Seeded region growing](custom_graphs_and_mapping/seeded_region_growing.png)

Each patch becomes one graph node at its area-weighted centroid. Nodes are connected when an original CFD edge joins their patches, with at most eight neighbors per node. The graph is fixed for all angles of attack of a wing.

At each angle, `Cp`, `Cf_x`, `Cf_y`, and `Cf_z` are mapped to graph nodes by area-weighted patch averages. `03_compile_custom_graphs_into_single_PARQUET.py` and `04_compile_mapped_fields_into_single_PARQUET.py` compile the graph topology and mapped fields. The mapped fields can be integrated over the patches to recover lift, drag, and pitching moment coefficients.
