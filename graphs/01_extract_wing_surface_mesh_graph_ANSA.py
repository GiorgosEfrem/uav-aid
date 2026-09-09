import os
import csv
from collections import defaultdict

import numpy as np
import ansa



# =============================================================================
# GLOBAL SETTINGS
# =============================================================================
DECK = ansa.constants.FLUENT

# ANSA coordinates are in mm.
# Exported coordinates are in m.
COORD_SCALE = 0.001




# =============================================================================
#  HELPERS
# =============================================================================
def get_node_xyz(node_id):
    """
    Read node coordinates and scale them from mm to m.
    """
    node = ansa.base.GetEntity(deck=DECK, type="NODE", element_id=node_id)
    
    coordinates = ansa.base.GetEntityCardValues(
        deck=DECK,
        entity=node,
        fields=["X", "Y", "Z"]
    )
    
    return (coordinates["X"] * COORD_SCALE,
            coordinates["Y"] * COORD_SCALE,
            coordinates["Z"] * COORD_SCALE)



def normalize_vector(v):
    """
    Return a unit vector. If the vector is near zero, return zeros.
    """
    v = np.asarray(v, dtype=float)
    norm = np.linalg.norm(v)

    if norm < 1.0e-14:
        return np.zeros(3, dtype=float)

    return v / norm



def get_edges_from_ordered_shell_nodes(node_ids):
    """
    Build physical shell-edge connectivity from ordered shell node IDs.
    """
    if len(node_ids) == 3:
        return [
            (node_ids[0], node_ids[1]),
            (node_ids[1], node_ids[2]),
            (node_ids[2], node_ids[0]),
        ]

    if len(node_ids) == 4:
        return [
            (node_ids[0], node_ids[1]),
            (node_ids[1], node_ids[2]),
            (node_ids[2], node_ids[3]),
            (node_ids[3], node_ids[0]),
        ]

    return []




# =============================================================================
# MAIN EXTRACTION
# =============================================================================
def extract_cfd_surface_mesh_graph(ansa_gz_file, target_PIDs, output_file_name=None):
    """
    Loads an ANSA database and exports:
        Node_ID,x,y,z,nx,ny,nz,Connected_Node_IDs

    Important:
        Nodes, connections, and normals are computed only from target shell elements:
            PID 1: wing
            PID 2: wing_tip

        Coordinates are exported in meters.
        Normals are unitless unit vectors.
        Connected_Node_IDs are pipe-separated.
    """
    
    if not os.path.isfile(ansa_gz_file):
        raise FileNotFoundError("ANSA database not found: {}".format(ansa_gz_file))
    
    print("Opening ANSA database:", ansa_gz_file, flush=True)
    ansa.base.Open(ansa_gz_file)

    print("Collecting elements...", flush=True)
    
    all_elements = ansa.base.CollectEntities(
        deck=DECK,
        containers=None,
        search_types="__ELEMENTS__",
    )
    
    
    connections = defaultdict(set)
    nodal_normal_sums = defaultdict(lambda: np.zeros(3, dtype=float))
    nodal_areas = defaultdict(float)
    
    target_shell_count = 0
    total_surface_area = 0.0
    
    # ------------------------------------------------------------
    # First pass:
    #   1. collect target shells
    #   2. collect target nodes
    #   3. build PID-local surface-edge connectivity
    # ------------------------------------------------------------
    for elem in all_elements:
        
        # Get basic element info: PID and type.
        basic_info = ansa.base.GetEntityCardValues(
            deck=DECK,
            entity=elem,
            fields=["PID", "type"],
        )
        pid = basic_info["PID"]
        
        if pid not in target_PIDs:
            continue
        
        # If the element's PID is in the target PIDs, determine its type and node fields.
        element_type = str(basic_info["type"]).upper()
    
        if element_type == "TRIA":
            node_fields = ["N1", "N2", "N3"]
        elif element_type == "QUAD":
            node_fields = ["N1", "N2", "N3", "N4"]
        else:
            node_fields = None

        # Get the node IDs for the element.
        node_values = ansa.base.GetEntityCardValues(
            deck=DECK,
            entity=elem,
            fields=node_fields
        )
        
        node_ids = [node_values[field] for field in node_fields]
        
        # CalcShellArea returns mm^2. Convert to m^2.
        shell_area = ansa.base.CalcShellArea(elem) * COORD_SCALE**2

        shell_normal = np.asarray(ansa.base.GetNormalVectorOfShell(elem), dtype=float)

        # Area-weighted shell normal.
        weighted_shell_normal = shell_area * shell_normal

        # Equally distribute the shell area among its nodes.
        nodal_area_contribution = shell_area / len(node_ids)

        for node_id in node_ids:
            nodal_normal_sums[node_id] += weighted_shell_normal
            nodal_areas[node_id] += nodal_area_contribution

        for node_i, node_j in get_edges_from_ordered_shell_nodes(node_ids):
            connections[node_i].add(node_j)
            connections[node_j].add(node_i)

        total_surface_area += shell_area
        target_shell_count += 1
    
    if target_shell_count == 0:
        raise RuntimeError("No TRIA/QUAD shell elements found on target PIDs {}.".format(
                sorted(target_PIDs.keys())
            )
        )
    
    print("Target shell elements found:", target_shell_count)
    print("Target surface nodes found:", len(nodal_normal_sums))
    print("Total target surface area [m^2]:", total_surface_area)
    print("Sum of representative nodal areas [m^2]:", sum(nodal_areas.values()))
    
    output_csv_file = os.path.join(os.path.dirname(ansa_gz_file), output_file_name)
    
    with open(output_csv_file, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Node_ID",
            "x",
            "y",
            "z",
            "nx",
            "ny",
            "nz",
            "area",
            "Connected_Node_IDs",
        ])

        for node_id in sorted(nodal_normal_sums):

            x, y, z = get_node_xyz(node_id)

            nodal_normal = normalize_vector(nodal_normal_sums[node_id])

            nx, ny, nz = nodal_normal
            
            connected_node_ids = "|".join(
                str(connected_id)
                for connected_id in sorted(connections[node_id])
            )

            writer.writerow([
                node_id,
                x,
                y,
                z,
                nx,
                ny,
                nz,
                nodal_areas[node_id],
                connected_node_ids,
            ])

    print("CSV exported:", output_csv_file)










# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    
    import sys
    from pathlib import Path
    
    # Add repository root to Python path
    REPO_ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(REPO_ROOT))
    
    from scripts.utils import get_id_path_pairs_from
    
    
    DATASET_DIRECTORY = Path("path to public_100_wings")
    id_path_pairs = get_id_path_pairs_from(DATASET_DIRECTORY)
    print(id_path_pairs)
    
    PIDs = {
        1: "wing",
        2: "wing_tip"
    }
    
    
    for ID, path in id_path_pairs:
    
        ansa_mesh_path = os.path.join(path, f"wing_{ID}.ansa.gz")
        
        extract_cfd_surface_mesh_graph(
            ansa_mesh_path, 
            PIDs,
            output_file_name=f"wing_{ID}_cfd_mesh_surface_graph_ansa_idx.csv"
        )
