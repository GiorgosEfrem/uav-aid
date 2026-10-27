import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing


class MPNN_Layer(MessagePassing):
    
    def __init__(self,
                 node_dim: int,
                 edge_dim: int,
                 message_hidden_dim: int = None,
                 update_hidden_dim: int = None,
                 aggr: str = "add",
                 dropout_rate: float = 0.0
                 ):
        
        super().__init__(aggr=aggr)
        
        # m_i = mlp(x_i, x_j, e_ij) -> message 
        # [So the input layer to the message MLP is: 
        # the "self" node features 
        # + the "neighbor" node features 
        # + edge attributes] -> 2 * node_dim + edge_dim
        self.message_mlp = nn.Sequential(
            nn.Linear(2 * node_dim + edge_dim, message_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(message_hidden_dim, node_dim)
        )
        
        # x_i_new = mlp(x_i, m_i) -> update
        # [So the input layer to the update MLP is: 
        # the "self" node features 
        # + the aggregated messages from neighbors to self] -> 2 * node_dim
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * node_dim, update_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(update_hidden_dim, node_dim)
        )
        
    def message(self, x_i, x_j, edge_attr):
        """
        x_i:       target-node features for each edge
        x_j:       source-node features for each edge
        edge_attr: edge features for each edge
        """
        msg_input = torch.cat([x_i, x_j, edge_attr], dim=-1)
        return self.message_mlp(msg_input)
    
    
    def update(self, aggr_msg, x):
        """
        x:        original node embeddings
        aggr_msg: aggregated messages per node
        """
        update_input = torch.cat([x, aggr_msg], dim=-1)
        return self.update_mlp(update_input)
    
    
    def forward(self, x, edge_index, edge_attr):
        """
        x:          [num_nodes, node_dim]
        edge_index: [2, num_edges]
        edge_attr:  [num_edges, edge_dim]
        """
        return self.propagate(
            x=x, 
            edge_index=edge_index, 
            edge_attr=edge_attr
        )
        
        
        
        

class MPNN_model(nn.Module):
    
    def __init__(self, 
                 node_features, node_encoder_dims,
                 edge_features, edge_encoder_dims, 
                 global_features, 
                 mpnn_depth, 
                 message_hidden_dim, 
                 update_hidden_dim, 
                 aggr,
                 dropout_rate,
                 node_targets, node_decoder_dims):
        
        super(MPNN_model, self).__init__()
        
        self.dropout = dropout_rate
        
        #### Nodal Encoder ####
        node_encoder_layers = []
        in_dim = len(node_features)
        for h in node_encoder_dims:
            node_encoder_layers.append(nn.Linear(in_dim, h))
            node_encoder_layers.append(nn.SiLU())
            in_dim = h
        self.node_feature_encoder = nn.Sequential(*node_encoder_layers)
        
        #### Edge Encoder ####
        edge_encoder_layers = []
        in_dim = len(edge_features)
        for h in edge_encoder_dims:
            edge_encoder_layers.append(nn.Linear(in_dim, h))
            edge_encoder_layers.append(nn.SiLU())
            in_dim = h
        self.edge_feature_encoder = nn.Sequential(*edge_encoder_layers)
        
        #### MPNN Layers ####
        self.mpnn_layers = nn.ModuleList([
            MPNN_Layer(node_encoder_dims[-1],
                       edge_encoder_dims[-1],
                       message_hidden_dim,
                       update_hidden_dim,
                       aggr,
                       dropout_rate) 
            for _ in range(mpnn_depth)
        ])
        
        
        #### Node Decoder ####
        node_decoder_layers = []
        in_dim = node_encoder_dims[-1] + len(global_features)
        for h in node_decoder_dims:
            node_decoder_layers.append(nn.Linear(in_dim, h))
            node_decoder_layers.append(nn.SiLU())
            in_dim = h
        node_decoder_layers.append(nn.Linear(in_dim, len(node_targets)))
        self.node_embedding_decoder = nn.Sequential(*node_decoder_layers)
    
    
    def forward(self, x_node, x_global, edge_index, edge_attr, batch_idx):
        
        # Encode nodal and global features
        x = self.node_feature_encoder(x_node)
        e = self.edge_feature_encoder(edge_attr)
        u = x_global
        
        # Compute_messages, aggregate, and update node embeddings through each message passing layer
        for mp_layer in self.mpnn_layers:
            x = x + mp_layer(x, edge_index, e)
        
        fused = torch.cat([x, u[batch_idx]], dim=1)
        # fused = F.layer_norm(input=fused, normalized_shape=fused.size()[1:])
        
        y = self.node_embedding_decoder(fused)
        
        return y