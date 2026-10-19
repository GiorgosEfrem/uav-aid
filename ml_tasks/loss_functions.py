import torch
import torch.nn.functional as F
from torch_scatter import scatter_mean



def MSE_node_loss(y_pred: torch.Tensor, 
                  y_true: torch.Tensor,
                  weights: torch.Tensor = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32),
                  batch_idx: torch.Tensor = None):
    
    if weights is None:
        weights = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=y_pred.device)
        
    # Squared error per node and target: [N_nodes, 4]
    node_mse = F.mse_loss(y_pred, y_true, reduction='none')    # shape: (N, 4)
    
    # Mean node error independently for each graph: [N_graphs, 4]
    per_graph_mse = scatter_mean(node_mse, index=batch_idx, dim=0)   # shape: (N_graphs, 4)
    
    # Every graph contributes equally: [4]
    per_target_loss = per_graph_mse.mean(dim=0)
    
    # Weighted sum of the four targets
    total_loss = torch.sum(per_target_loss * weights)

    return total_loss, per_target_loss




def MSE_edge_loss(y_pred: torch.Tensor, 
                  y_true: torch.Tensor, 
                  batch_idx: torch.Tensor,
                  edge_index: torch.Tensor,
                  weights: torch.Tensor = torch.tensor([1.0, 1.0, 1.0, 1.0], 
                                                       dtype=torch.float32)):
    
    if weights is None:
        weights = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=y_pred.device)
    
    src, dst = edge_index  # source and destination node indices for each edge
        
    # Compute the differences for each edge
    delta_pred = y_pred[dst] - y_pred[src]   # shape: (N_edges, 4)
    delta_true = y_true[dst] - y_true[src]   # shape: (N_edges, 4)
    
    # Compute the MSE for each edge
    edge_mse = F.mse_loss(delta_pred, delta_true, reduction='none')
    
    # Assign each edge to the graph containing its source node
    edge_batch_idx = batch_idx[src]
    
    # Mean node error independently for each graph: [N_graphs, 4]
    per_graph_mse = scatter_mean(edge_mse, index=edge_batch_idx, dim=0)   # shape: (N_graphs, 4)
    per_target_loss = per_graph_mse.mean(dim=0)   # Every graph contributes equally: [4]
    
    # Weighted sum of the four targets
    total_loss = (per_target_loss * weights).sum()
    
    return total_loss, per_target_loss



def Cf_tangency_loss(cf_pred, normals, batch_idx, cf_ref):
    """
    cf_pred:   [N, 3] unstandardized friction coefficients
    normals:   [N, 3] unstandardized unit normals
    batch_idx: [N] graph index
    cf_ref:    fixed positive scalar from training data
    """
    normal_cf = (cf_pred * normals).sum(dim=-1)
    
    node_loss = (normal_cf / cf_ref).square()
    graph_loss = scatter_mean(node_loss, batch_idx, dim=0)
    
    return graph_loss.mean()



# def MAE_node_loss(y_pred: torch.Tensor,
#                   y_true: torch.Tensor,
#                   weights: torch.Tensor = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32),
#                   batch_idx: torch.Tensor = None):
    
#     # Absolute error per node and target: [N_nodes, 4]
#     node_mae = F.l1_loss(y_pred, y_true, reduction='none')    # shape: (N, 4)
    
#     # Mean node error independently for each graph: [N_graphs, 4]
#     per_graph_mae = scatter_mean(node_mae, index=batch_idx, dim=0)   # shape: (N_graphs, 4)
    
#     # Every graph contributes equally: [4]
#     per_target_loss = per_graph_mae.mean(dim=0)
    
#     # Weighted sum of the four targets
#     total_loss = torch.sum(per_target_loss * weights)

#     return total_loss, per_target_loss




# def MSE_global_loss(y_pred: torch.Tensor, 
#                     y_true: torch.Tensor, 
#                     weights: torch.Tensor = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)):
    
#     # y_pred:  (B, 3)
#     # y_true:  (B, 3)
#     # weights: (3,)
    
#     if weights is not None:
#         weights = weights.to(y_pred.device)
    
#     # mse for each wing-aoa in a batch: (B, 3)
#     mse = F.mse_loss(y_pred, y_true, 
#                      reduction='none')
    
#     # Average over the batch dimension to get per-target loss
#     per_target_loss = mse.mean(dim=0)   # (3,)
    
#     # Apply weights to the per-target loss and sum to get the total loss
#     total_loss = torch.sum(per_target_loss * weights)    # ---> scalar
    
#     return total_loss, per_target_loss



# def MAE_global_loss(y_pred: torch.Tensor, 
#                   y_true: torch.Tensor, 
#                   weights: torch.Tensor = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)):
#     # y_pred: (B, 3)
#     # y_true: (B, 3)
#     # weights: (3,)
    
#     if weights is not None:
#         weights = weights.to(y_pred.device)
    
#     # mae for each wing-aoa in a batch: (B, 3)
#     mae = F.l1_loss(y_pred, y_true,
#                     reduction='none')
    
#     # Average over the batch dimension to get per-target loss
#     per_target_loss = mae.mean(dim=0)   # (3,)
    
#     # Apply weights to the per-target loss and sum to get the total loss
#     # Scalar
#     total_loss = torch.sum(per_target_loss * weights)
    
#     return total_loss, per_target_loss



