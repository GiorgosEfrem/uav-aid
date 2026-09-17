import torch
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.utils import to_undirected, add_self_loops, coalesce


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
        
        for wing_id, aoa in self.keys:
            mask_fields = (self.df_fields['Wing_ID'] == wing_id) & (self.df_fields['AoA'] == aoa)
            df_fields_sub = self.df_fields[mask_fields].copy().sort_values('Node_ID')
            node_idx = df_fields_sub.index.tolist()
            
            # === Global features & targets ===
            mask_aero = (self.df_aero['Wing_ID'] == wing_id) & (self.df_aero['AoA'] == aoa)
            aero_idx = self.df_aero.index[mask_aero][0]
            
            # === Edge index from topology ===
            edge_index = self._build_edge_index(df_fields_sub)
            
            # Although the mesh is undirected, force undirected edges (mirror edges)
            edge_index = to_undirected(edge_index, num_nodes=len(node_idx))
            
            # No need to add self-loops here, as GCNConv will handle it internally.
            
            # Sanity check for exact duplicate edges. (deduplicate exact (i→j) repeats, it does not remove mirrored edges)
            edge_index, _ = coalesce(edge_index, edge_attr=None, num_nodes=len(node_idx))
            
            # === Construct the Data object ===
            data = Data(
                x=self.X_node[node_idx].clone().detach(),  # (x_hat, y_hat, z_hat), (nx, ny, nz), area_hat, Un, AoA_eff
                y=self.y_node[node_idx].clone().detach(),  # cp, cfx, cfy, cfz
                u=self.X_global[aero_idx].unsqueeze(0).clone().detach(),  # global features
                y_global=self.y_global[aero_idx].unsqueeze(0).clone().detach(),
                edge_index=edge_index.clone().detach(),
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
