import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


################################## GRAPH CONVOLUTION NETWORK WITH FiLM MODULATION ##################################
class Wing_GCN_FiLM(nn.Module):
    def __init__(self,
                 node_feature_dim: int, 
                 node_target_dim: int,
                 node_encoder_dims: list,
                 
                 gnn_depth: int,
                 dropout_rate: float,
                 
                 node_decoder_dims: list, 
                 
                 hype_feature_dim: int, 
                 hype_hidden_dims: list):
        
        super(Wing_GCN_FiLM, self).__init__()
        
        self.node_feature_dim = node_feature_dim
        self.node_target_dim = node_target_dim
        self.node_encoder_dims = node_encoder_dims
        
        self.gnn_depth = gnn_depth
        self.dropout = dropout_rate
        
        self.node_decoder_dims = node_decoder_dims
        
        self.hype_feature_dim = hype_feature_dim
        self.hype_hidden_dims = hype_hidden_dims
        
        
        #### Node Encoder ####
        node_encoder_layers = []
        in_dim = self.node_feature_dim
        for h in self.node_encoder_dims:
            node_encoder_layers.append(nn.Linear(in_dim, h))
            node_encoder_layers.append(nn.SiLU())
            in_dim = h
        self.node_encoder = nn.Sequential(*node_encoder_layers)
        
        
        #### GCN Layers ####
        self.gnn_dim = self.node_encoder_dims[-1]
        self.gnn_layers = nn.ModuleList([
            GCNConv(self.gnn_dim, self.gnn_dim,
                    improved=True,
                    cached=False, 
                    add_self_loops=True)
            for _ in range(self.gnn_depth)
            ])
        
        
        #### FiLM Heads #### 
        # Implementing FiLM like modulation for every message passing layer. 
        # Each GCN layer has a corresponding FiLM head that takes the global parameters 
        # and outputs modulation parameters (gamma and beta) for the node embeddings,
        # the fist chunk is gamma and the second chunk is beta
        hype_layers = []
        hype_in_dim = self.hype_feature_dim
        for hdim in self.hype_hidden_dims:
            hype_layers.append(nn.Linear(hype_in_dim, hdim))
            hype_layers.append(nn.SiLU())
            hype_in_dim = hdim
        self.hype_trunk = nn.Sequential(*hype_layers)
        
        # Hyper-Net heads: one per convolutional layer.
        # Each predicts gamma and beta, hence 2 * gnn_dim outputs.
        self.hype_heads = nn.ModuleList([
            nn.Linear(self.hype_hidden_dims[-1], self.gnn_dim * 2) 
            for _ in range(self.gnn_depth)
        ])
        
        # Initialize FiLM heads to identity modulation
        for head in self.hype_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        
        
        #### Node Decoder ####
        node_decoder_layers = []
        in_dim = self.gnn_dim
        for h in self.node_decoder_dims:
            node_decoder_layers.append(nn.Linear(in_dim, h))
            node_decoder_layers.append(nn.SiLU())
            in_dim = h
        node_decoder_layers.append(nn.Linear(in_dim, self.node_target_dim))
        self.node_decoder = nn.Sequential(*node_decoder_layers)
    
    
    
    
    def forward(self, 
                x_nodal: torch.Tensor, 
                x_hype: torch.Tensor, 
                edge_index: torch.Tensor, 
                batch_idx: torch.Tensor):
        
        # Encode nodal and global features
        x = self.node_encoder(x_nodal)
        hype_encoded_features = self.hype_trunk(x_hype)
        
        for gcn, hype_head in zip(self.gnn_layers, self.hype_heads):
            
            # Compute message
            x_msg = gcn(x, edge_index)
            
            # Get the combined modulations just for this specific layer
            layer_mods = hype_head(hype_encoded_features)   # [B, 2 * self.gnn_dim] the same modulation applies to all nodes in the same graph
            
            # Split the tensor directly in half (dim=1) into gamma and beta
            gamma_graph, beta_graph = torch.chunk(layer_mods, chunks=2, dim=1)   # gamma --> [B, self.gnn_dim], beta --> [B, self.gnn_dim]
            
            # Expand to node-level
            gamma_node = gamma_graph[batch_idx] + 1.0  # Applying offset to gamma so it is not initialized as 0
            beta_node  = beta_graph[batch_idx]
            
            # Modulate the message
            x_msg = gamma_node * x_msg + beta_node
            
            # Residual connection with dropout and activation
            x = x + F.dropout(F.silu(x_msg), 
                              p=self.dropout, 
                              training=self.training)
        
        y = self.node_decoder(x)
        return y