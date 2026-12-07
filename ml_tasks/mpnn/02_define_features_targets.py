import pickle as  pkl
from pathlib import Path

MODEL_FOLDER_PATH = Path("/home/e/egiorgosm/uav-aid/ml_tasks/mpnn/model_files")


node_features = [
    'x_hat', 'y_hat', 'z_hat', 
    'nx', 'ny', 'nz', 
    'area_hat', 
    'Un', 'alpha_eff',
    'Ut_x', 'Ut_y', 'Ut_z',
    'sin_AoA', 'cos_AoA',
    'ln_Re'
]

node_targets = ['cp', 'cf_x', 'cf_y', 'cf_z']

edge_features = [
    'rel_x', 'rel_y', 'rel_z', 
    "edge_length",
    'dir_x', 'dir_y', 'dir_z', 
    'normal_dot'
]

global_features = [
    'b_1', 'b_2', 
    'c_1', 'tr_1', 'tr_2', 
    'sweep_1', 'sweep_2', 
    'twist_1', 'twist_2', 
    'dihedral_1', 'dihedral_2',  
    'MAC', 'AR', 'RefSurface', 
    'AoA', 'cos_AoA', 'sin_2AoA', 'sin_AoA_squared', 
    'Re', 'Ma', 
    'Velocity', 'q'
]

global_targets = ['CL', 'CD', 'Cm_0']



print("\nSaving feature and target list names in pkl files...", flush=True)
node_features_path = MODEL_FOLDER_PATH / 'node_features.pkl'
with open(node_features_path, 'wb') as file:
    pkl.dump(node_features, file)

node_targets_path = MODEL_FOLDER_PATH / 'node_targets.pkl'
with open(node_targets_path, 'wb') as file:
    pkl.dump(node_targets, file)

edge_features_path = MODEL_FOLDER_PATH / 'edge_features.pkl'
with open(edge_features_path, 'wb') as file:
    pkl.dump(edge_features, file)

global_features_path = MODEL_FOLDER_PATH / 'global_features.pkl'
with open(global_features_path, 'wb') as file:
    pkl.dump(global_features, file)
    
global_targets_path = MODEL_FOLDER_PATH / 'global_targets.pkl'
with open(global_targets_path, 'wb') as file:
    pkl.dump(global_targets, file)
print("Done", flush=True)
