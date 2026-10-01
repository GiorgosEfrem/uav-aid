from pathlib import Path
import sys
import os
import csv
import numpy as np
import pandas as pd
import math as mt
import openvsp as vsp
import gmsh
from scipy.spatial import cKDTree

# Add repository root to Python path.
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from scripts.xml_summary import read_xml_file


def nearest_neighbor_mapping(
    cfd_vertices, 
    field_values, 
    graph_coords,
    k=3):
    
    tree = cKDTree(cfd_vertices)
    _, indices = tree.query(graph_coords, k=k)
    
    return field_values[indices].mean(axis=1)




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
    
    node_ids = np.arange(len(node_coords))
    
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
            
    return node_ids, node_coords, edge_index, normals, local_area



def integrate_fields_on_graph(
    aoa, q, mac, Sref,
    graph_coords: np.ndarray, 
    graph_normals: np.ndarray, 
    graph_areas: np.ndarray,
    pressure: np.ndarray, 
    x_wall_shear: np.ndarray,
    y_wall_shear: np.ndarray, 
    z_wall_shear: np.ndarray
):
    
    friction_vec = np.stack([x_wall_shear, y_wall_shear, z_wall_shear], axis=1)  # [N, 3]
    
    pressure_vec = -pressure.reshape(-1, 1) * graph_normals   # Pressure acts against the normal [N, 3]
    
    # Compute Body Frame Force
    dF_body = (pressure_vec + friction_vec) * graph_areas.reshape(-1, 1)  # [N, 3]
    F_total = dF_body.sum(axis=0) # [3]
    
    # AoA per graph for body->wind transformation
    aoa_rad = np.radians(float(aoa))
    
    D = np.dot(
        F_total, 
        np.array([np.cos(aoa_rad), 0.0, np.sin(aoa_rad)])
    )
    L = np.dot(
        F_total,
        np.array([-np.sin(aoa_rad), 0.0, np.cos(aoa_rad)])
    )
    
    # Differential moment coefficient contribution (origin is th LE of the root chord)
    dM = np.cross(graph_coords, dF_body, axis=1)  # [N, 3]
    M_total = dM.sum(axis=0)  # [3]
    
    CL = L / (q * Sref)
    CD = D / (q * Sref)
    CMy = M_total[1] / (q * Sref * mac)   # Moment about y-axis (pitching moment)
    
    return CL, CD, CMy





if __name__ == "__main__":
    
    TESSELLATION_W_GRID = [50, 60, 70, 80, 90, 100, 110, 120]
    TESSELLATION_U_GRID = [20, 25, 30, 35, 40, 45,  50,  60 ]
    kappa = 3
    
    DATASET_PATH = Path("Z://public_100_wings")

    ID = 3457
    folder_path = DATASET_PATH / f"wing_{ID}"
    
    XML_FILE = folder_path / f"wing_{ID}.xml"
    VSP_FILE = folder_path / f"wing_{ID}.vsp3"
    
    CFD_MESH_GRAPH_FILE = folder_path / f"wing_{ID}_cfd_mesh_surface_graph.csv"
    cfd_mesh_graph = pd.read_csv(CFD_MESH_GRAPH_FILE)
    cfd_mesh_num_nodes = cfd_mesh_graph.shape[0]
    
    cfd_mesh_num_edges = set()
    for node_id, neighbors in zip(cfd_mesh_graph["Node_ID"], cfd_mesh_graph["Connected_Node_IDs"].fillna("")):
        for neighbor in str(neighbors).split("|"):
            if neighbor.strip():
                edge = tuple(sorted((int(node_id), int(neighbor.strip()))))
                cfd_mesh_num_edges.add(edge)
    cfd_mesh_num_edges = len(cfd_mesh_num_edges)

    # Read geometry from XML
    case_data = read_xml_file(XML_FILE, output_format="dataframe")
    span = np.array(case_data['Geometry']['Span'])
    span = np.diff(span, prepend=0)   # Convert cumulative span to section spans
    mac = float(case_data['Geometry']['MAC'])
    Sref = float(case_data['Geometry']['Surface'])
    
    rho = float(case_data['FlightConditions']['Density'])
    Vinf = float(case_data['FlightConditions']['Speed'])
    q = 0.5 * rho * Vinf**2
    
    aoas = case_data["Results"]["AoA"].tolist()
    CL_CFD_all = case_data["Results"]["CL"]
    CD_CFD_all = case_data["Results"]["CD"]
    CMy_CFD_all = case_data["Results"]["Cm_0"]
                
    save_folder_path = Path(f"graphs/custom_graphs_and_mapping/grid_study/wing_{ID}")
    if os.path.exists(save_folder_path) is False:
        os.makedirs(save_folder_path)
    
    results_list = []
    
    for tess_w in TESSELLATION_W_GRID:
        
        for tess_u_per_m in TESSELLATION_U_GRID:
            
            # Setup OpenVSP environment
            vsp.VSPCheckSetup()
            vsp.VSPRenew()
            vsp.ClearVSPModel()
            
            # Read the VSP file
            vsp.ReadVSPFile(str(VSP_FILE))
            
            vsp_wing_geom = vsp.FindGeomsWithName("WingGeom")[0]  # Get the wing geometry ID from OpenVSP
            
            # Modify the wing geometry representation parameters for better mesh quality
            vsp_wing_geom = modify_wing_geometry_rep(
                vsp_wing_geom, 
                power=1.01, 
                tess_w=tess_w, 
                tess_u_per_m=tess_u_per_m, 
                le_clustering=0.075, 
                te_clustering=0.15, 
                in_cluster=0.4, 
                out_cluster=0.4
            )
            
            # Export the surface mesh to GMSH format
            GMSH_FILE = os.path.join(folder_path, f"custom_graph_{int(tess_w)}_{int(tess_u_per_m)}.msh")
            vsp.ExportFile(GMSH_FILE, 0, vsp.EXPORT_GMSH)
            
            # Get the graph data from the GMSH file
            (graph_node_ids, 
             graph_coords, 
             graph_edges, 
             graph_normals, 
             graph_areas) = get_graph_from_gmsh(
                 msh_file_path=GMSH_FILE,
                 output_csv_file=None
                )
            
            for aoa in aoas:
                
                # Get the CFD Lift, Drag and Moment values for given AoA from the parsed XML
                CL_CFD = CL_CFD_all[aoas.index(aoa)]
                CD_CFD = CD_CFD_all[aoas.index(aoa)]
                CMy_CFD = CMy_CFD_all[aoas.index(aoa)]
                
                FIELD_DATA_FILE = folder_path / f'wing_{ID}_aoa_{aoa}_field_data.csv'
                
                field_data = pd.read_csv(FIELD_DATA_FILE)
                field_data.columns = field_data.columns.str.strip()
                
                cfd_coords = field_data[['x-coordinate', 'y-coordinate', 'z-coordinate']].to_numpy()
                pressure_cfd = field_data['pressure'].to_numpy()
                x_wall_shear_cfd = field_data['x-wall-shear'].to_numpy()
                y_wall_shear_cfd = field_data['y-wall-shear'].to_numpy()
                z_wall_shear_cfd = field_data['z-wall-shear'].to_numpy()
                
                pressure_map = nearest_neighbor_mapping(
                    cfd_vertices=cfd_coords,
                    field_values=pressure_cfd,
                    graph_coords=graph_coords,
                    k=kappa
                )
                
                x_wall_shear_map = nearest_neighbor_mapping(
                    cfd_vertices=cfd_coords,
                    field_values=x_wall_shear_cfd,
                    graph_coords=graph_coords,
                    k=kappa
                )
                
                y_wall_shear_map = nearest_neighbor_mapping(
                    cfd_vertices=cfd_coords,
                    field_values=y_wall_shear_cfd,
                    graph_coords=graph_coords,
                    k=kappa
                )
                    
                z_wall_shear_map = nearest_neighbor_mapping(
                    cfd_vertices=cfd_coords,
                    field_values=z_wall_shear_cfd,
                    graph_coords=graph_coords,
                    k=kappa
                )
                
                (CL_graph, 
                 CD_graph, 
                 Cmy_graph) = integrate_fields_on_graph(
                    aoa, q, mac, Sref, 
                    graph_coords,
                    graph_normals,
                    graph_areas,
                    pressure_map, 
                    x_wall_shear_map,
                    y_wall_shear_map,
                    z_wall_shear_map
                )
                
                CL_error = abs(CL_graph - CL_CFD) / abs(CL_CFD)
                CD_error = abs(CD_graph - CD_CFD) / abs(CD_CFD)
                CMy_error = abs(Cmy_graph - CMy_CFD) / abs(CMy_CFD)
                
                new_row = {
                    'tess_w': tess_w,
                    'tess_u_per_m': tess_u_per_m,
                    'num_nodes': graph_coords.shape[0],
                    'num_edges': graph_edges.shape[1],
                    'aoa': aoa,
                    'CL_graph': CL_graph,
                    'CD_graph': CD_graph,
                    'CMy_graph': Cmy_graph,
                    'CFD_mesh_num_nodes': cfd_mesh_num_nodes,
                    'CFD_mesh_num_edges': cfd_mesh_num_edges,
                    'CL_CFD': CL_CFD,
                    'CD_CFD': CD_CFD,
                    'CMy_CFD': CMy_CFD,
                    'CL_error': CL_error,
                    'CD_error': CD_error,
                    'CMy_error': CMy_error
                }
                
                results_list.append(new_row)
            
    results_df = pd.DataFrame(results_list)
    
    print("Results DataFrame:")
    print(results_df)
    
    results_df.to_csv(save_folder_path / "graph_resolution_study_results.csv", index=False)
    
    
    
    
    