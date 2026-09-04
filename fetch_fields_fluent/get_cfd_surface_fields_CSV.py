import os
import sys
import subprocess
import gc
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
            
            # Using .csv extension since Fluent ASCII export defaults to comma-separated values
            output_csv_path = os.path.join(folder_path, f"wing_{ID}_aoa_{aoa}_field_data.csv")
            
            if os.path.exists(output_csv_path):   # Remove this check if you want to overwrite existing files
                print(f"Field data for ID {ID} at AoA {aoa} already exists at {output_csv_path}. Skipping export.")
                continue
            
            # Load case and data into fluent    
            case_file_path = os.path.join(folder_path, f"wing_{ID}_aoa_{aoa}.cas.h5")
            post.load_case_and_dat(case_file_path)
            
            print(f"Exporting field data directly from Fluent to {output_csv_path}")
            fluent_path = output_csv_path.replace('\\', '/')  # Fluent's TUI requires forward slashes for file paths
            
            post.solver.tui.file.export.ascii(
                fluent_path,
                "wing",
                "wing_tip",
                "()",
                "yes",
                "pressure",
                "x-wall-shear",
                "y-wall-shear",
                "z-wall-shear",
                "()"
            )
            print(f"Successfully exported {output_csv_path}", flush=True)
        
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