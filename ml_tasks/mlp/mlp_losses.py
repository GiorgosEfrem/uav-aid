import torch
import torch.nn.functional as F


def MSE_data_loss(y_pred: torch.Tensor, 
                  y_true: torch.Tensor, 
                  weights: torch.Tensor = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)):
    
    # y_pred:  (B, 3)
    # y_true:  (B, 3)
    # weights: (3,)
    
    if weights is not None:
        weights = weights.to(y_pred.device)
    
    # mse for each wing-aoa in a batch: (B, 3)
    mse = F.mse_loss(y_pred, y_true, 
                     reduction='none')
    
    # Average over the batch dimension to get per-target loss
    per_target_loss = mse.mean(dim=0)   # (3,)
    
    # Apply weights to the per-target loss and sum to get the total loss
    total_loss = torch.sum(per_target_loss * weights)    # ---> scalar
    
    return total_loss, per_target_loss



def MAE_data_loss(y_pred, y_true, weights):
    # y_pred: (B, 3)
    # y_true: (B, 3)
    # weights: (3,)
    
    if weights is not None:
        weights = weights.to(y_pred.device)
    
    # mae for each wing-aoa in a batch: (B, 3)
    mae = F.l1_loss(y_pred, y_true,
                    reduction='none')
    
    # Average over the batch dimension to get per-target loss
    per_target_loss = mae.mean(dim=0)   # (3,)
    
    # Apply weights to the per-target loss and sum to get the total loss
    # Scalar
    total_loss = torch.sum(per_target_loss * weights)
    
    return total_loss, per_target_loss