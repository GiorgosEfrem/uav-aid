from pathlib import Path
import os
import sys
import pandas as pd
from scipy.spatial import cKDTree

# Add repository root to Python path.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.utils import get_id_path_pairs_from
from scripts.xml_summary import read_xml_file




def nearest_neighbor_mapping(
    cfd_vertices, 
    field_values, 
    graph_coords,
    k=3):
    
    tree = cKDTree(cfd_vertices)
    _, indices = tree.query(graph_coords, k=k)
    
    return field_values[indices].mean(axis=1)













if __name__ == "__main__":
    
    
    DATASET_DIRECTORY = Path("path to public_100_wings")
    id_path_pairs = get_id_path_pairs_from(DATASET_DIRECTORY)
    
    
    for ID, path in id_path_pairs:
        
        print(f"\nProcessing Wing ID: {ID} at path: {path}", flush=True)
        folder_path = DATASET_DIRECTORY / f"wing_{ID}"
    
        CUSTOM_GRAPH_FILE = folder_path / f"custom_graph_{ID}.csv"
        XML_FILE = folder_path / f"wing_{ID}.xml"
        
        # Load the graph data for given wing ID
        graph_data = pd.read_csv(CUSTOM_GRAPH_FILE)
        # print(f"Graph data for Wing {ID} loaded. Shape: {graph_data.shape}")
        # print('Columns:', graph_data.columns)
        # print('Number of rows:', len(graph_data))
        
        
        # wing_graph = graph_data[graph_data['Wing_ID'] == ID]
        graph_node_ids = graph_data['Node_ID'].to_numpy()
        graph_coords = graph_data[['x', 'y', 'z']].to_numpy()
        graph_normals = graph_data[['nx', 'ny', 'nz']].to_numpy()
        
        # Get AoA values corresponding to wing
        case_data = read_xml_file(XML_FILE, output_format="dataframe")
        aoas = case_data["Results"]["AoA"].tolist()
        
        
        #### NEAREST NEIGHBOR MAPPING ####
        kappa = 3
        
        # Initialize list to hold Dataframes for each AoA
        wing_graph_field_map_df = []
        
        # Iterate over every AoA to create maps
        for aoa in aoas:
            
            FIELD_DATA_FILE = folder_path / f'wing_{ID}_aoa_{aoa}_field_data.csv'
            
            if not os.path.isfile(FIELD_DATA_FILE):
                print(f"Missing AoA file for Wing_{ID}, AoA {aoa}. Skipping entire wing.")
                skip_wing = True
                continue
            
            else:
                print(f"Processing Wing: {ID}, AoA: {aoa}   ...")
            
            field_data = pd.read_csv(FIELD_DATA_FILE)
            field_data.columns = field_data.columns.str.strip()
            # print(f"Field data for Wing {ID}, AoA {aoa} loaded. Shape: {field_data.shape}")
            # print('Columns:', field_data.columns)
            # print('Number of rows:', len(field_data))
            
            cfd_coords = field_data[['x-coordinate', 'y-coordinate', 'z-coordinate']].to_numpy()
            pressure_data = field_data['pressure'].to_numpy()
            x_wall_shear_data = field_data['x-wall-shear'].to_numpy()
            y_wall_shear_data = field_data['y-wall-shear'].to_numpy()
            z_wall_shear_data = field_data['z-wall-shear'].to_numpy()
            
            pressure_map = nearest_neighbor_mapping(
                cfd_vertices=cfd_coords,
                field_values=pressure_data,
                graph_coords=graph_coords,
                k=kappa
            )

            x_wall_shear_map = nearest_neighbor_mapping(
                cfd_vertices=cfd_coords,
                field_values=x_wall_shear_data,
                graph_coords=graph_coords,
                k=kappa
            )
            
            y_wall_shear_map = nearest_neighbor_mapping(
                cfd_vertices=cfd_coords,
                field_values=y_wall_shear_data,
                graph_coords=graph_coords,
                k=kappa
            )
                
            z_wall_shear_map = nearest_neighbor_mapping(
                cfd_vertices=cfd_coords,
                field_values=z_wall_shear_data,
                graph_coords=graph_coords,
                k=kappa
            )
            
            
            aoa_graph_field_map_df = pd.DataFrame({
                    'Wing_ID': ID,
                    'AoA': aoa,
                    'Node_ID': graph_node_ids,
                    'pressure': pressure_map,
                    'x-wall-shear': x_wall_shear_map,
                    'y-wall-shear': y_wall_shear_map,
                    'z-wall-shear': z_wall_shear_map
                })
            
            OUTPUT_MAPPED_FIELD_FILE = folder_path / f"wing_{ID}_aoa_{aoa}_custom_mapped_field_data.csv"
            aoa_graph_field_map_df.to_csv(OUTPUT_MAPPED_FIELD_FILE, index=False)
            