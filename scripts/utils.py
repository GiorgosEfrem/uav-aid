import subprocess
import os


def sweep_zombies():
    """Kills any hidden Ansys processes that might be holding a license hostage."""
    if os.name == 'nt':
        subprocess.run(["taskkill", "/F", "/IM", "fluent.exe"], capture_output=True)
        subprocess.run(["taskkill", "/F", "/IM", "cx*.exe"], capture_output=True)
        subprocess.run(["taskkill", "/F", "/IM", "fl_mpi*.exe"], capture_output=True)
        subprocess.run(["taskkill", "/F", "/IM", "mpiexec.exe"], capture_output=True)
        subprocess.run(["taskkill", "/F", "/IM", "smpd.exe"], capture_output=True)


def get_id_path_pairs_from(dataset_dir):
    """Returns a list of (ID, path) tuples for each wing in the dataset directory."""
    
    id_path_pairs = []
    for entry in os.listdir(dataset_dir):
        if entry.startswith("wing_"):
            ID = entry.split("_")[1]
            id_path_pairs.append((int(ID), os.path.join(dataset_dir, entry)))
    
    # Sort the list of tuples by ascending ID
    id_path_pairs.sort(key=lambda x: int(x[0]))
    
    return id_path_pairs