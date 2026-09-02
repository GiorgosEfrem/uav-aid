import torch
import torch.nn.functional as F



def MSE_node_loss(y_pred: torch.Tensor, 
                  y_true: torch.Tensor,
                  weights: torch.Tensor = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32)):
    
    cp_pred  = y_pred[:, 0]
    cfx_pred = y_pred[:, 1]
    cfy_pred = y_pred[:, 2]
    cfz_pred = y_pred[:, 3]
    
    cp_true  = y_true[:, 0]
    cfx_true = y_true[:, 1]
    cfy_true = y_true[:, 2]
    cfz_true = y_true[:, 3]
        
    loss_cp  = F.mse_loss(cp_pred, cp_true)
    loss_cfx = F.mse_loss(cfx_pred, cfx_true)
    loss_cfy = F.mse_loss(cfy_pred, cfy_true)
    loss_cfz = F.mse_loss(cfz_pred, cfz_true)

    # Per-target loss as a tensor: shape [4]
    per_target_loss = torch.stack([loss_cp, loss_cfx, loss_cfy, loss_cfz])
    
    # Total loss
    total_loss = torch.sum(per_target_loss * weights)
    
    return total_loss, per_target_loss



def MAE_node_loss(y_pred: torch.Tensor,
                  y_true: torch.Tensor,
                  weights: torch.Tensor = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32)):
    
    cp_pred  = y_pred[:, 0]
    cfx_pred = y_pred[:, 1]
    cfy_pred = y_pred[:, 2]
    cfz_pred = y_pred[:, 3]
    
    cp_true  = y_true[:, 0]
    cfx_true = y_true[:, 1]
    cfy_true = y_true[:, 2]
    cfz_true = y_true[:, 3]
    
    loss_cp  = F.l1_loss(cp_pred, cp_true)
    loss_cfx = F.l1_loss(cfx_pred, cfx_true)
    loss_cfy = F.l1_loss(cfy_pred, cfy_true)
    loss_cfz = F.l1_loss(cfz_pred, cfz_true)

    # Per-target loss as a tensor: shape [4]
    per_target_loss = torch.stack([loss_cp, loss_cfx, loss_cfy, loss_cfz])
    
    # Total loss
    total_loss = torch.sum(per_target_loss * weights)
    
    return total_loss, per_target_loss



def MSE_global_loss(y_pred: torch.Tensor, 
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



def MAE_data_loss(y_pred: torch.Tensor, 
                  y_true: torch.Tensor, 
                  weights: torch.Tensor = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)):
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