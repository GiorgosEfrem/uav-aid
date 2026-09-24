import torch
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.utils import to_undirected, coalesce


################################## CUSTOM GCN DATASET ##################################
class WingGCNDataSet(InMemoryDataset):
    def __init__(self, 
                 df_fields,
                 df_aero,
                 X_node_tensor, y_node_tensor,
                 X_global_tensor, y_global_tensor,
                 node_features, node_targets,
                 global_features, global_targets,
                 transform=None, pre_transform=None):
        
        self.df_aero = df_aero.reset_index(drop=True).copy()
        self.df_fields = df_fields.reset_index(drop=True).copy()
        
        self.keys = self.df_aero[['Wing_ID', 'AoA']].drop_duplicates().values.tolist()
        
        self.X_node = X_node_tensor
        self.y_node = y_node_tensor
        self.X_global = X_global_tensor
        self.y_global = y_global_tensor
        
        self.node_features = node_features
        self.node_targets = node_targets
        self.global_features = global_features
        self.global_targets = global_targets
        
        super().__init__(None, transform, pre_transform)
        self.data, self.slices = self._build_data_object()
    
    
    def _build_data_object(self):
        data_list = []
        
        edge_cache = {}
        
        field_groups = {
            key: group.sort_values("Node_ID")
            for key, group in self.df_fields.groupby(
                ['Wing_ID', 'AoA'], 
                sort=False)
        }
        
        aero_idx_map = {
            (row.Wing_ID, row.AoA): idx
            for idx, row in self.df_aero[['Wing_ID', 'AoA']].iterrows()
        }
        
        for wing_id, aoa in self.keys:
            
            df_fields_sub = field_groups[(wing_id, aoa)]
            node_idx = df_fields_sub.index.tolist()
            
            # Global features & targets
            aero_idx = aero_idx_map[(wing_id, aoa)]
            
            # Build topology only once for each wing
            if wing_id not in edge_cache:
                edge_cache[wing_id] = self._build_edge_index(df_fields_sub)
                
                # Although the mesh is undirected, force undirected edges (mirror edges)
                edge_cache[wing_id] = to_undirected(edge_cache[wing_id], num_nodes=len(node_idx))
                
                # Sanity check for exact duplicate edges. (deduplicate exact (i→j) repeats, it does not remove mirrored edges)
                edge_cache[wing_id], _ = coalesce(edge_cache[wing_id], edge_attr=None, num_nodes=len(node_idx))

            edge_index = edge_cache[wing_id]    
            
            
            # Construct the Data object
            data = Data(
                x=self.X_node[node_idx],
                y=self.y_node[node_idx],
                u=self.X_global[aero_idx].unsqueeze(0),
                y_global=self.y_global[aero_idx].unsqueeze(0),
                edge_index=edge_index,
                wing_id=torch.tensor([wing_id], dtype=torch.long),
                aoa=torch.tensor([aoa], dtype=torch.float32),
            )
            
            data_list.append(data)
            
        return self.collate(data_list)
    
    
    def _build_edge_index(self, df_sub):
        edge_list = []
        node_ids = df_sub['Node_ID'].values
        node_id_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}
        
        for _, row in df_sub.iterrows():
            src = row['Node_ID']
            neighbors = row['Connected_Node_IDs']
            
            if isinstance(neighbors, str):
                for nbr in neighbors.split('|'):
                    if int(nbr) in node_id_to_idx:
                        edge_list.append((node_id_to_idx[src], node_id_to_idx[int(nbr)]))

        if not edge_list:
            return torch.empty((2, 0), dtype=torch.long)
        
        return torch.tensor(edge_list, dtype=torch.long).T.contiguous()
