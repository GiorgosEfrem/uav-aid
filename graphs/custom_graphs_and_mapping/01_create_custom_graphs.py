from pathlib import Path
import sys
import os
import csv
import numpy as np
import math as mt
import openvsp as vsp
import gmsh


# Add repository root to Python path.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.utils import get_id_path_pairs_from
from scripts.xml_summary import read_xml_file



def __tesselation(span, p=1.02, tess_u_per_m=25):
    XSec_Num_U = []
    
    # This is our "Target" for a 1m wing
    base_size_factor = 1.0 / tess_u_per_m  # 0.05
    
    for i, b in enumerate(span):
        # We modify the size factor based on the span.
        # We use b**p to make the size factor grow/shrink non-linearly.
        # If p=2 and b=0.5, eff_size becomes 0.05 * 0.25 = 0.0125
        eff_size_factor = base_size_factor * pow(b, p)
        
        # Calculate tessellations: Span / Size
        num_u = b / eff_size_factor

        XSec_Num_U.append(int(mt.ceil(num_u)))

    return XSec_Num_U


def modify_wing_geometry_rep(
    vsp_wing_geom,
    power=1.01, 
    tess_w=50, 
    tess_u_per_m=25,
    le_clustering=0.075, 
    te_clustering=0.15,
    in_cluster=0.4,
    out_cluster=0.4):
    
    vsp.SetParmValUpdate(
        vsp_wing_geom, 
        "LECluster", 
        "WingGeom", 
        le_clustering
    )
    
    vsp.SetParmValUpdate(
        vsp_wing_geom, 
        "TECluster", 
        "WingGeom", 
        te_clustering
    )
    
    vsp.SetParmValUpdate(
        vsp_wing_geom, 
        "Tess_W", 
        "Shape", 
        tess_w
    ) 
    
    XSec_Num_U = __tesselation(span, power, tess_u_per_m)
    
    for i in range(0, 2):
        vsp.SetParmValUpdate(
            vsp_wing_geom, 
            "SectTess_U", 
            f"XSec_{i+1}", 
            XSec_Num_U[i]
        )
        
        vsp.SetParmValUpdate(
            vsp_wing_geom, 
            "InCluster", 
            f"XSec_{i+1}", 
            in_cluster
        )
        
        vsp.SetParmValUpdate(
            vsp_wing_geom, 
            "OutCluster", 
            f"XSec_{i+1}", 
            out_cluster
        )
    
    return vsp_wing_geom




def get_graph_from_gmsh(msh_file_path, output_csv_file=None):

    """
    Graph features include:
        - node coordinates (N, 3)
        - edge index (2, E)
        - node normals (N, 3)
        - representative node area (N, 1)
    """

    gmsh.initialize()
    gmsh.open(msh_file_path)
    
    # Get all mesh nodes
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    node_coords = np.array(node_coords).reshape(-1, 3)
    tag_to_index = {tag: i for i, tag in enumerate(node_tags)}
    
    # Initialize accumulators
    normals = np.zeros_like(node_coords)
    local_area = np.zeros(node_coords.shape[0])
    
    # Build edge set
    edge_set = set()
    
    # Loop through elements to compute edges and accumulate face normals and areas
    element_types, _, node_tags_per_elem = gmsh.model.mesh.getElements()
    for etype, elem_nodes_flat in zip(element_types, node_tags_per_elem):
        num_nodes_per_elem = gmsh.model.mesh.getElementProperties(etype)[3]
        elem_nodes = np.array(elem_nodes_flat).reshape(-1, num_nodes_per_elem)

        for nodes in elem_nodes:
            # Convert tags to indices
            indices = [tag_to_index[tag] for tag in nodes]
            points = node_coords[indices]

            # Compute face normal (for triangles or quads)
            if len(points) >= 3:
                v1 = points[1] - points[0]
                v2 = points[2] - points[0]
                face_normal = np.cross(v1, v2)
                face_area = 0.5 * np.linalg.norm(face_normal)
                
                # Normalize face normal for direction consistency
                if np.linalg.norm(face_normal) > 0:
                    face_normal /= np.linalg.norm(face_normal)
                
                # Accumulate face normal to each node of the element
                for idx in indices:
                    normals[idx] += face_normal
                    local_area[idx] += face_area / 3.0   # Distribute area equally among the 3 nodes

            # Register undirected edges
            for i in range(len(indices)):
                for j in range(i + 1, len(indices)):
                    edge_set.add(tuple(sorted((indices[i], indices[j]))))

    # Normalize node normals
    norm_lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    norm_lengths[norm_lengths == 0] = 1.0  # avoid division by zero
    normals = normals / norm_lengths

    # === Flip check: Find node closest to (0, 0, 0)
    reference_point = np.array([0.0, 0.0, 0.0])
    distances = np.linalg.norm(node_coords - reference_point, axis=1)
    closest_node_idx = np.argmin(distances)
    ref_normal = normals[closest_node_idx]

    # Flip all normals if the reference normal points strongly backward in x
    if ref_normal[0] > 0.0:
        normals = -normals

    # Final edge index
    edge_index = np.array(list(edge_set)).T if edge_set else np.zeros((2, 0), dtype=np.int64)

    gmsh.finalize()


    # Write graph data in CSV
    if output_csv_file is not None:
        with open(output_csv_file, mode='w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['Wing_ID', 'Node_ID', 
                            'x', 'y', 'z', 
                            'nx','ny','nz', 
                            'area',
                            'Connected_Node_IDs'])
            
            # Build connectivity per node (undirected edges)
            connectivity = {i: [] for i in range(len(node_coords))}
            for a, b in zip(edge_index[0], edge_index[1]):
                connectivity[a].append(b)
                connectivity[b].append(a)
                
            # Write one row per node
            for i, ((x, y, z), (nx, ny, nz)) in enumerate(zip(node_coords, normals)):
                neighbors = "|".join(map(str, connectivity[i]))
                writer.writerow([ID, i, 
                                x, y, z, 
                                nx, ny, nz, 
                                local_area[i],
                                neighbors])
            
    return node_coords, edge_index, normals, local_area








if __name__ == "__main__":
    
    DATASET_DIRECTORY = Path("Z://public_100_wings")
    id_path_pairs = get_id_path_pairs_from(DATASET_DIRECTORY)

    for ID, path in id_path_pairs:

        folder_path = DATASET_DIRECTORY / f"wing_{ID}"

        # if os.path.exists(os.path.join(folder_path, f"custom_graph_{ID}.msh")):
        #     print(f"Custom graph for Wing ID: {ID} already exists. Skipping.")
        #     # print(f"Graph parameters are tess_w={90} and tess_u_per_m={30}.")
        #     continue

        print(f"\nProcessing Wing ID: {ID} at path: {path}", flush=True)
        XML_FILE = os.path.join(folder_path, f"wing_{ID}.xml")
        VSP_FILE = os.path.join(folder_path, f"wing_{ID}.vsp3")
        
        # Read geometry from XML
        xml_dict = read_xml_file(XML_FILE)
        span = np.array(xml_dict['Geometry']['Span'])
        span = np.diff(span, prepend=0)   # Convert cumulative span to section spans
        
        # Setup OpenVSP environment
        vsp.VSPCheckSetup()
        vsp.VSPRenew()
        vsp.ClearVSPModel()
        
        # Read the VSP file
        vsp.ReadVSPFile(VSP_FILE)
        
        vsp_wing_geom = vsp.FindGeomsWithName("WingGeom")[0]  # Get the wing geometry ID from OpenVSP
        
        # Modify the wing geometry representation parameters for better mesh quality
        vsp_wing_geom = modify_wing_geometry_rep(
            vsp_wing_geom, 
            power=1.01, 
            tess_w=90, 
            tess_u_per_m=30, 
            le_clustering=0.075, 
            te_clustering=0.15, 
            in_cluster=0.4, 
            out_cluster=0.4
        )
        
        # Export the surface mesh to GMSH format
        GMSH_FILE = os.path.join(folder_path, f"custom_graph_{ID}.msh")
        vsp.ExportFile(GMSH_FILE, 0, vsp.EXPORT_GMSH)
        vsp.WriteVSPFile(os.path.join(folder_path, f"custom_graph_{ID}.vsp3"))
        
        # Get the graph data from the GMSH file
        CUSTOM_GRAPH_FILE = os.path.join(folder_path, f"custom_graph_{ID}.csv")
        nodes, edges, normals, areas = get_graph_from_gmsh(
            msh_file_path=GMSH_FILE,
            output_csv_file=CUSTOM_GRAPH_FILE
        )
        
        print("Nodes:", nodes.shape)      # (N, 3)
        print("Edges:", edges.shape)      # (2, E)
        print("Normals:", normals.shape)      # (N, 3)