import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


################################## GRAPH CONVOLUTION NETWORK ##################################
class Wing_GCN_vanilla(nn.Module):
    def __init__(self,
                 node_feature_dim: int, 
                 node_target_dim: int,
                 global_feature_dim: int, 
                 encoder_dims: list,
                 gnn_depth: int,
                 dropout_rate: float,
                 decoder_dims: list, 
                ):
        super(Wing_GCN_vanilla, self).__init__()
        
        self.node_feature_dim = node_feature_dim
        self.dropout = dropout_rate
        
        # === ENCODER ===
        encoder_layers = []
        input_dim = node_feature_dim
        for i, dim in enumerate(encoder_dims):
            encoder_layers.append(nn.Linear(input_dim, dim))
            encoder_layers.append(nn.SiLU())
            input_dim = dim
        self.encoder = nn.Sequential(*encoder_layers)
        
        # === GCN  LAYERS ===
        self.gnn_layers = nn.ModuleList([
            GCNConv(in_channels=encoder_dims[-1], 
                    out_channels=encoder_dims[-1],
                    improved=True,
                    cached=False,
                    add_self_loops=True) for _ in range(gnn_depth)
            ])
        
        # === NODE DECODER ===
        d_layers = []
        d_input_dim = encoder_dims[-1] + global_feature_dim
        for d_dim in decoder_dims:
            d_layers.append(nn.Linear(d_input_dim, d_dim))
            d_layers.append(nn.SiLU())
            d_layers.append(nn.Dropout(dropout_rate))
            d_input_dim = d_dim
        
        d_layers.append(nn.Linear(d_input_dim, node_target_dim))
        self.decoder = nn.Sequential(*d_layers)
        
    
    # === FORWARD PASS ===
    def forward(self, x_node, x_global, edge_index, batch):
        
        # Expand global features to match each node
        x = self.encoder(x_node)
        
        # GNN message passing
        for gcn in self.gnn_layers:
            x_new = gcn(x, edge_index)
            x = x + F.dropout(F.silu(x_new), 
                              p=self.dropout, 
                              training=self.training)
        
        # Decode nodes
        x = torch.cat([x, x_global[batch]], dim=1)
        y_node = self.decoder(x)
        
        return y_node
