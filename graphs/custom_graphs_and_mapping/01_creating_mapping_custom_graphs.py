from pathlib import Path
import sys
from tkinter import TRUE
import numpy as np
import pandas as pd


# Place these three scripts alongside 01_create_custom_graphs.py.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.xml_summary import read_xml_file
from scripts.utils import get_id_path_pairs_from

from custom_patch_graphs import (
    TARGET_NAMES,
    build_coarse_edges,
    build_patch_geometry,
    coefficient_comparison,
    find_field_files,
    load_cfd_surface,
    load_cfd_targets,
    map_cfd_targets,
    mapping_errors,
    nodal_areas,
    partition_surface,
    patch_geometry_stats,
    prepare_patch_growth,
    write_graph_csv,
)


if __name__ == "__main__":

    DATASET_DIRECTORY = Path("INSERT PATH TO public_500_wings")
    name = "wing"
    id_path_pairs = get_id_path_pairs_from(DATASET_DIRECTORY)
    
    PATCH_COUNT = 8000

    MAX_SEED_ANGLE_DEG = 5.0
    MAX_EDGE_ANGLE_DEG = 40.0
    LEADING_EDGE_CHORD_FRACTION = 0.16
    MAX_COARSE_NEIGHBORS = 8  # Maximum connections per patch. None keeps all inherited edges.
    PRESSURE_REFERENCE_PA = 0.0
    COORDINATE_TOLERANCE_M = 1e-6
    COORDINATE_TOLERANCE_OVERRIDES_M = {
        (152, -2.0): 5.5e-4,
        (9782, -4.0): 1e-2,
    }
    
    SAVE_GRAPH_PLOT = False
    SAVE_CONTOURS   = False
    SAVE_PATCH_MAP  = True
     
    PLOT_AOAS = (-4.0, 4.0)  # None plots every mapped AoA.

    if SAVE_GRAPH_PLOT or SAVE_CONTOURS or SAVE_PATCH_MAP:
        import matplotlib

        matplotlib.use("Agg")
        from custom_patch_graph_plots import plot_contours, plot_graph, plot_patch_map
        
    for ID, _ in id_path_pairs:
        
        if ID <= 0:
            print(f"Skipping Wing ID: {ID} because it is less than 0.")
            continue
        

        folder_path = DATASET_DIRECTORY / f"{name}_{ID}"
        print(f"\nProcessing Wing ID: {ID} at path: {folder_path}", flush=True)

        XML_FILE = folder_path / f"{name}_{ID}.xml"
        CFD_MESH_GRAPH_FILE = folder_path / f"{name}_{ID}_cfd_mesh_surface_graph.csv"
        CUSTOM_GRAPH_FILE = folder_path / f"custom_graph_{ID}.csv"
        MAPPED_GRAPH_FILE = folder_path / f"custom_graph_{ID}_maps.npz"
        MAPPING_RESULTS_FILE = folder_path / f"custom_graph_{ID}_mapping_results.csv"
        PLOT_DIRECTORY = folder_path / f"custom_graph_{ID}_plots"

        # Read the reference geometry, flight conditions, and available CFD cases.
        xml_dict = read_xml_file(XML_FILE, output_format="dataframe")
        mac = float(xml_dict["Geometry"]["MAC"])
        sref = float(xml_dict["Geometry"]["Surface"])
        rho = float(xml_dict["FlightConditions"]["Density"])
        speed = float(xml_dict["FlightConditions"]["Speed"])
        q = 0.5 * rho * speed**2
        if not np.isfinite(q) or q <= 0:
            raise ValueError(f"Wing {ID}: expected positive finite dynamic pressure, got {q} Pa.")

        field_files = find_field_files(folder_path, name, ID)
        cases = xml_dict["Results"][["AoA", "CL", "CD", "Cm_0"]].astype(float)
        available = cases["AoA"].isin(field_files)
        missing_aoas = cases.loc[~available, "AoA"].tolist()
        if missing_aoas:
            print(f"Missing field CSVs for AoAs: {missing_aoas}")
        cases = cases.loc[available]
        if cases.empty:
            print(f"Wing {ID}: no matching CFD field CSVs.")
            continue

        # Recover the mixed triangle/quad surface and compute fine-node areas.
        node_ids, coords, normals, triangles, quads, fine_edges = load_cfd_surface(CFD_MESH_GRAPH_FILE)
        area, plot_triangles = nodal_areas(coords, triangles, quads, fine_edges, node_ids)

        # Grow connected patches with extra seed density near the leading edge.
        growth, component_count, components, chord_fraction = prepare_patch_growth(
            coords, normals, fine_edges, MAX_EDGE_ANGLE_DEG
        )
        leading_edge_weights = np.exp(-(chord_fraction / LEADING_EDGE_CHORD_FRACTION)**2)
        leading_edge = chord_fraction <= LEADING_EDGE_CHORD_FRACTION
        fine_to_patch, seeds = partition_surface(
            coords, normals, area, growth, component_count, components,
            leading_edge_weights, PATCH_COUNT, MAX_SEED_ANGLE_DEG
        )

        # Compute the patch geometry and contract the original CFD edges.
        patch_coords, patch_normals, geometry = build_patch_geometry(
            coords, normals, area, fine_to_patch, seeds
        )
        area_normal, moment_weight, area_position, patch_area = geometry
        edge_index, edge_lengths, edge_stats = build_coarse_edges(
            fine_edges, fine_to_patch, patch_coords, max_neighbors=MAX_COARSE_NEIGHBORS
        )
        geometry_stats = patch_geometry_stats(
            coords, normals, fine_to_patch, seeds, patch_coords, patch_normals
        )

        print("Nodes:", patch_coords.shape)       # (N, 3)
        print("Edges:", edge_index.shape)         # (2, E), both directions
        print("Normals:", patch_normals.shape)    # (N, 3)
        print(f"Maximum connections per node: {edge_stats['max_node_degree']}, "
              f"edges removed: {edge_stats['num_edges_removed']}")
        print(f"Graph components: {edge_stats['graph_components']}, "
              f"isolated nodes: {edge_stats['isolated_nodes']}")

        if SAVE_GRAPH_PLOT:
            PLOT_DIRECTORY.mkdir(exist_ok=True)
            plot_graph(PLOT_DIRECTORY / "graph.png", ID, patch_coords, edge_index)
            
        if SAVE_PATCH_MAP:
            plot_patch_map(
                    PLOT_DIRECTORY / f"patches_{PATCH_COUNT}_map.png", ID, coords, plot_triangles,
                    fine_edges, fine_to_patch, patch_coords, edge_index, show_coarse_edges=False)
        
        
        
        # Map each AoA onto the same graph and compare integrated loads with the XML.
        aoas, targets, results = [], [], []
        
        for aoa, cl, cd, cm in cases.itertuples(index=False, name=None):
            
            tolerance_m = COORDINATE_TOLERANCE_OVERRIDES_M.get(
                (ID, aoa), COORDINATE_TOLERANCE_M
            )
            
            fields = load_cfd_targets(
                field_files[aoa], node_ids, coords, q, PRESSURE_REFERENCE_PA, tolerance_m
            )
            mapped = map_cfd_targets(fields, area, fine_to_patch, patch_area)
            reconstructed = mapped[fine_to_patch]
            reference = {"CL": cl, "CD": cd, "CMy": cm}

            aoas.append(aoa)
            targets.append(mapped)
            results.append({
                "{name}_ID": ID,
                "patch_count": PATCH_COUNT,
                "num_nodes": len(patch_coords),
                "aoa": aoa,
                "CFD_mesh_num_nodes": len(coords),
                "CFD_mesh_num_edges": len(fine_edges),
                **edge_stats,
                **geometry_stats,
                **coefficient_comparison(mapped, geometry, aoa, sref, mac, reference),
                **mapping_errors(fields, reconstructed, area, leading_edge),
            })

            if SAVE_CONTOURS and (PLOT_AOAS is None or aoa in PLOT_AOAS):
                plot_contours(
                    PLOT_DIRECTORY, ID, coords, plot_triangles,
                    fields, reconstructed, aoa, TARGET_NAMES
                )
        
        # Save one graph and one set of AoA-indexed targets per wing.
        write_graph_csv(CUSTOM_GRAPH_FILE, ID, patch_coords, edge_index, patch_normals, patch_area)
        
        np.savez_compressed(
            MAPPED_GRAPH_FILE,
            coords=patch_coords, normals=patch_normals, area=patch_area,
            edge_index=edge_index, edge_lengths_m=edge_lengths,
            targets=np.stack(targets), field_names=np.array(TARGET_NAMES),
            aoa_deg=np.array(aoas), fine_node_ids=node_ids, fine_to_patch=fine_to_patch,
            seed_node_ids=node_ids[seeds], area_normal=area_normal,
            pressure_moment_weight=moment_weight, area_position=area_position,
            q_pa=q, mac_m=mac, sref_m2=sref, pressure_reference_pa=PRESSURE_REFERENCE_PA,
        )
        pd.DataFrame(results).to_csv(MAPPING_RESULTS_FILE, index=False)
        print(f"Saved {PATCH_COUNT:,} patches and mapped fields for {len(aoas)} AoAs.")