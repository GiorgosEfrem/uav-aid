import os
import sys
import subprocess
import gc
import numpy as np
from pathlib import Path


# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


from fluent_post import post_processor
from scripts.xml_summary import read_xml_file


def sweep_zombies():
    """Kills any hidden Ansys processes that might be holding a license hostage."""
    if os.name == 'nt':
        subprocess.run(["taskkill", "/F", "/IM", "fluent.exe"], capture_output=True)
        subprocess.run(["taskkill", "/F", "/IM", "cx*.exe"], capture_output=True)
        subprocess.run(["taskkill", "/F", "/IM", "fl_mpi*.exe"], capture_output=True)
        subprocess.run(["taskkill", "/F", "/IM", "mpiexec.exe"], capture_output=True)
        subprocess.run(["taskkill", "/F", "/IM", "smpd.exe"], capture_output=True)


def get_id_path_pairs_from(dataset_dir):
    
    id_path_pairs = []
    for entry in os.listdir(dataset_dir):
        if entry.startswith("wing_"):
            ID = entry.split("_")[1]
            id_path_pairs.append((ID, os.path.join(dataset_dir, entry)))
    
    return id_path_pairs




DATASET_DIRECTORY = Path("INSERT PATH TO public_100_wings")

id_path_pairs = get_id_path_pairs_from(DATASET_DIRECTORY)

# Launch Fluent once
post = post_processor(
    gpu=False, 
    show_gui=True,
    processor_count=6, 
    debug_mode=True
)


current_idx = 0
max_retries = 3
retry_count = 0

while current_idx < len(id_path_pairs):
    
    ID, folder_path = id_path_pairs[current_idx]
    
    # Extract the AoA values corresponding to each case
    xml_dict = read_xml_file(os.path.join(folder_path, f"wing_{ID}.xml"))
    
    aoas = sorted([int(entry['AoA']) for entry in xml_dict['Results']])
    
    try:
        # Iterate over every AoA to create map
        for aoa in aoas:
            
            # Using .dat extension since Fluent ASCII export defaults to comma-separated values
            output_dat_path = os.path.join(folder_path, f"wing_{ID}_aoa_{aoa}_field_data.dat")
            
            if os.path.exists(output_dat_path):   # Remove this check if you want to overwrite existing files
                print(f"Field data for ID {ID} at AoA {aoa} already exists at {output_dat_path}. Skipping export.")
                continue
            
            # Load case and data into fluent    
            case_file_path = os.path.join(folder_path, f"wing_{ID}_aoa_{aoa}.cas.h5")
            post.load_case_and_dat(case_file_path)
            
            vertices_wing, field_data_wing = post.get_ff_vars_pid(pid='wing', 
                                                                  requested_fields=["pressure", 
                                                                                    "x-wall-shear",
                                                                                    "y-wall-shear",
                                                                                    "z-wall-shear"]
                                                                  )
            vertices_wing_tip, field_data_wing_tip = post.get_ff_vars_pid(pid='wing_tip', 
                                                                          requested_fields=["pressure", 
                                                                                            "x-wall-shear",
                                                                                            "y-wall-shear",
                                                                                            "z-wall-shear"]
                                                                          )
            
            vertices = np.concatenate((vertices_wing, vertices_wing_tip), axis=0)
            pressure_data = np.concatenate((field_data_wing['pressure'], field_data_wing_tip['pressure']), axis=0)
            x_shear_stress_data = np.concatenate((field_data_wing['x-wall-shear'], field_data_wing_tip['x-wall-shear']), axis=0)
            y_shear_stress_data = np.concatenate((field_data_wing['y-wall-shear'], field_data_wing_tip['y-wall-shear']), axis=0)
            z_shear_stress_data = np.concatenate((field_data_wing['z-wall-shear'], field_data_wing_tip['z-wall-shear']), axis=0)

            # Create a 2D array: [Node_ID, x, y, z, Pressure, Wall_Shear_Stress]
            data_array = np.column_stack([
                np.arange(vertices.shape[0]),  # Node_IDs from the graph
                vertices[:, 0],         # x-coordinates
                vertices[:, 1],         # y-coordinates
                vertices[:, 2],         # z-coordinates
                pressure_data,          # Pressure values
                x_shear_stress_data,
                y_shear_stress_data,
                z_shear_stress_data
            ])
            
            
            # Save as .dat with space-separated values and high precision
            np.savetxt(
                output_dat_path, 
                data_array, 
                fmt=['%d', '%.6e', '%.6e', '%.6e', '%.6e', '%.6e', '%.6e', '%.6e'],
                header="Node_ID x y z pressure x-wall-shear y-wall-shear z-wall-shear"
            )
            
            print(f"Saved interpolated data to: {output_dat_path}", flush=True)
            del vertices_wing, vertices_wing_tip, field_data_wing, field_data_wing_tip
            gc.collect()
            del vertices, pressure_data, x_shear_stress_data, y_shear_stress_data, z_shear_stress_data, data_array
            gc.collect()
            
        current_idx += 1
        retry_count = 0
        
    except Exception as e:
        print(f"\n[CRASH DETECTED] Failed on ID {ID}. Error: {e}")
        retry_count += 1
        
        if retry_count > max_retries:
            print(f"Skipping ID {ID} entirely after {max_retries} failed attempts.")
            current_idx += 1
            retry_count = 0
        
        print("Closing and restarting Fluent to clear memory...", flush=True)
        # Safely shut down the crashed solver if it still accepts commands
        try:
            post.solver.exit()
            # post.solver.tui.close_fluent()
        except Exception:
            pass
        
        # Nuke the old post object and forcefully clear garbage
        del post
        gc.collect()
        sweep_zombies()
        
        # Relaunch Fluent for the next attempt
        post = post_processor(
            gpu=False, 
            show_gui=True, 
            processor_count=6, 
            debug_mode=True
        )