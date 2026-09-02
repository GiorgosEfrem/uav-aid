import torch
from torch_geometric.data import Data, InMemoryDataset


################################## CUSTOM INR DATASET ##################################
class WingINRDataset(InMemoryDataset):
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
        
        # Compute per-wing last simulated AoA from this split’s dataframe
        self.last_aoa_map = (
            self.df_aero.groupby('Wing_ID')['AoA'].max().astype(float).to_dict()
        )
        
        self.X_global = X_global_tensor
        self.y_global = y_global_tensor
        self.X_node = X_node_tensor
        self.y_node = y_node_tensor
        
        self.global_features = global_features
        self.global_targets = global_targets
        self.node_features = node_features
        self.node_targets = node_targets
        
        super().__init__(None, transform, pre_transform)
        self.data, self.slices = self._build_data_object()
        
    
    def _build_data_object(self):
        data_list = []
        
        for wing_id, aoa in self.keys:
            mask_fields = (self.df_fields['Wing_ID'] == wing_id) & (self.df_fields['AoA'] == aoa)
            node_idx = self.df_fields.index[mask_fields]
            
            mask_aero = (self.df_aero['Wing_ID'] == wing_id) & (self.df_aero['AoA'] == aoa)
            aero_idx = self.df_aero.index[mask_aero][0]
            
            # === Construct the Data object ===
            data = Data(
                x=self.X_node[node_idx].clone().detach(),  # (x_hat, y_hat, z_hat), (nx, ny, nz), area_hat, Un, AoA_eff
                y=self.y_node[node_idx].clone().detach(),  # cp, cfx, cfy, cfz
                u=self.X_global[aero_idx].unsqueeze(0).clone().detach(),  # global features
                y_global=self.y_global[aero_idx].unsqueeze(0).clone().detach(),
                wing_id=torch.tensor([wing_id], dtype=torch.long),
                aoa=torch.tensor([aoa], dtype=torch.float32),
                last_aoa=torch.tensor([self.last_aoa_map[int(wing_id)]], dtype=torch.float32).clone().detach()
            )
            
            data_list.append(data)
            
        return self.collate(data_list)