from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree



def read_field_data(field_data_file):
    """Read a comma-, tab-, or whitespace-separated Fluent field-data file."""
    df = pd.read_csv(field_data_file, sep=None, engine="python")
    df.columns = df.columns.str.strip()

    # The delimiter detector may treat a whitespace-separated file as one column.
    if len(df.columns) == 1:
        df = pd.read_csv(field_data_file, sep=r"\s+")
        df.columns = df.columns.str.strip()

    return df


def remap_connections(connection_string, ansa_to_fluent):
    """Replace the ANSA IDs in one pipe-separated adjacency list."""
    if pd.isna(connection_string) or not str(connection_string).strip():
        return ""

    ansa_connection_ids = (
        int(node_id)
        for node_id in str(connection_string).split("|")
    )

    fluent_connection_ids = sorted(
        ansa_to_fluent[node_id]
        for node_id in ansa_connection_ids
    )

    return "|".join(str(node_id) for node_id in fluent_connection_ids)


def renumber_ansa_graph_with_fluent_nodes(
    ansa_graph_file,
    field_data_file,
    output_file,
    coordinate_tolerance=1.0e-6,
):
    """
    Replace ANSA node IDs with Fluent node numbers using node coordinates.

    A valid match must be one-to-one within ``coordinate_tolerance``. Both the
    ``Node_ID`` column and all IDs in ``Connected_Node_IDs`` are remapped.

    Parameters
    ----------
    ansa_graph_file : str or pathlib.Path
        CSV produced by the ANSA surface-graph extraction script.
    field_data_file : str or pathlib.Path
        Fluent field-data file containing nodenumber and node coordinates.
    output_file : str or pathlib.Path
        Destination for the graph indexed with Fluent node numbers.
    coordinate_tolerance : float, optional
        Maximum Euclidean coordinate difference in metres.
    """
    ansa_graph_file = Path(ansa_graph_file)
    field_data_file = Path(field_data_file)
    output_file = Path(output_file)

    ansa_df = pd.read_csv(ansa_graph_file)
    ansa_df.columns = ansa_df.columns.str.strip()

    fluent_df = read_field_data(field_data_file)

    ansa_node_ids = ansa_df["Node_ID"].to_numpy(dtype=np.int64)
    fluent_node_ids = fluent_df["nodenumber"].to_numpy(dtype=np.int64)

    if len(ansa_node_ids) != len(fluent_node_ids):
        raise ValueError(
            "The files do not contain the same number of nodes: "
            f"ANSA={len(ansa_node_ids)}, Fluent={len(fluent_node_ids)}."
        )
        
    if len(np.unique(ansa_node_ids)) != len(ansa_node_ids):
        raise ValueError("The ANSA graph contains duplicate Node_ID values.")

    if len(np.unique(fluent_node_ids)) != len(fluent_node_ids):
        raise ValueError("The Fluent field-data file contains duplicate nodenumber values.")

    ansa_coordinates = ansa_df[["x", "y", "z"]].to_numpy(dtype=float)
    fluent_coordinates = fluent_df[["x-coordinate", "y-coordinate", "z-coordinate"]].to_numpy(dtype=float)

    fluent_tree = cKDTree(fluent_coordinates)

    # Retrieve the two closest Fluent nodes. The second match is used to detect
    # cases where coordinate precision is insufficient for an unambiguous match.
    distances, fluent_row_indices = fluent_tree.query(ansa_coordinates, k=2)

    nearest_distances = distances[:, 0]
    nearest_fluent_rows = fluent_row_indices[:, 0]

    unmatched_rows = np.flatnonzero(nearest_distances > coordinate_tolerance)

    if len(unmatched_rows) > 0:
        row = unmatched_rows[0]
        raise ValueError(
            f"{len(unmatched_rows)} ANSA nodes have no Fluent match within "
            f"{coordinate_tolerance:.3e} m. First unmatched ANSA node: "
            f"{ansa_node_ids[row]}, nearest distance: "
            f"{nearest_distances[row]:.3e} m."
        )

    ambiguous_rows = np.flatnonzero(distances[:, 1] <= coordinate_tolerance)

    if len(ambiguous_rows) > 0:
        row = ambiguous_rows[0]
        raise ValueError(
            f"{len(ambiguous_rows)} ANSA nodes have more than one Fluent "
            f"candidate within {coordinate_tolerance:.3e} m. First ambiguous "
            f"ANSA node: {ansa_node_ids[row]}. Reduce the tolerance or export "
            "the Fluent coordinates with greater precision."
        )

    if len(np.unique(nearest_fluent_rows)) != len(nearest_fluent_rows):
        raise ValueError(
            "The coordinate match is not one-to-one: at least two ANSA nodes "
            "map to the same Fluent node."
        )

    matched_fluent_node_ids = fluent_node_ids[nearest_fluent_rows]

    ansa_to_fluent = dict(
        zip(ansa_node_ids.tolist(), matched_fluent_node_ids.tolist())
    )

    output_df = ansa_df.copy()

    output_df["Node_ID"] = matched_fluent_node_ids
    output_df["Connected_Node_IDs"] = output_df["Connected_Node_IDs"].apply(
        remap_connections,
        ansa_to_fluent=ansa_to_fluent,
    )

    output_df.sort_values("Node_ID", inplace=True)
    output_df.to_csv(output_file, index=False)

    print(f"Nodes matched one-to-one: {len(output_df)}")
    print(f"Maximum coordinate difference: {nearest_distances.max():.3e} m")
    print(f"Mean coordinate difference: {nearest_distances.mean():.3e} m")
    print("Renumbered graph exported:", output_file)







if __name__ == "__main__":
    
    import sys
    import os
    
    # Add repository root to Python path
    REPO_ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(REPO_ROOT))
    
    from scripts.utils import get_id_path_pairs_from
    
    
    DATASET_DIRECTORY = Path("INSERT PATH TO public_500_wings")
    name = "wing"
    AOA = 4
    COORDINATE_TOLERANCE = 1.0e-6
    
    
    id_path_pairs = get_id_path_pairs_from(DATASET_DIRECTORY)
    skipped_counter = 0
    for ID, path in id_path_pairs:
        
        # if not os.path.exists(os.path.join(path, f"{name}_{ID}_aoa_{AOA}_field_data.csv")):
        #     print(f"Skipping {ID}: no field data for AOA={AOA}")
        #     skipped_counter += 1
        #     continue
        
        # if os.path.exists(os.path.join(path, f"{name}_{ID}_cfd_mesh_surface_graph.csv")):
        #     print(f"Already processed {name}_{ID}")
        #     continue
        
        renumber_ansa_graph_with_fluent_nodes(
            ansa_graph_file=os.path.join(path, f"{name}_{ID}_cfd_mesh_surface_graph_ansa_idx.csv"),
            field_data_file=os.path.join(path, f"{name}_{ID}_aoa_{AOA}_field_data.csv"),
            output_file=os.path.join(path, f"{name}_{ID}_cfd_mesh_surface_graph.csv"),
            coordinate_tolerance=COORDINATE_TOLERANCE,
        )
        


    print(f"Skipped {skipped_counter} wings due to missing field data for AOA={AOA}")