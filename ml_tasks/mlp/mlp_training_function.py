import torch
import numpy as np

from mlp_losses import MSE_data_loss, MAE_data_loss
from sklearn.metrics import r2_score



def train_mlp(
    model, 
    dataloader, 
    optimizer, 
    scheduler, 
    device, 
    is_training_enabled, 
    target_lambdas=torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
):
    
    target_lambdas.to(device)
    
    epoch_loss = 0.0
    epoch_per_target_loss = 0.0
    all_y_true = []
    all_y_pred = []
    
    for x, y_true, _, _ in dataloader:
        x.to(device)
        y_true.to(device)
        
        # Reinitialize the gradients
        if is_training_enabled:
            optimizer.zero_grad(set_to_none=True)
            
        # Forward pass
        y_pred = model(x)
        total_loss_batch, per_target_loss = MSE_data_loss(y_pred=y_pred, 
                                                          y_true=y_true,
                                                          weights=target_lambdas)
        
        # ----- BACKWARD LOSSES -----        
        if is_training_enabled:
            total_loss_batch.backward()
            optimizer.step()
            
        #### LOGGING ####
        with torch.no_grad():
            all_y_true.append(y_true.detach().cpu())
            all_y_pred.append(y_pred.detach().cpu())
        
        epoch_loss += total_loss_batch.item()
        epoch_per_target_loss += per_target_loss.detach().cpu().numpy()
    
    # Average losses over the batch
    epoch_loss /= len(dataloader)
    epoch_per_target_loss /= len(dataloader)
    
    all_y_true = torch.cat(all_y_true, dim=0).numpy()
    all_y_pred = torch.cat(all_y_pred, dim=0).numpy()
    
    epoch_r2_CL  = r2_score(all_y_true[:, 0], all_y_pred[:, 0])
    epoch_r2_CD  = r2_score(all_y_true[:, 1], all_y_pred[:, 1])
    epoch_r2_CM0 = r2_score(all_y_true[:, 2], all_y_pred[:, 2])
    
    epoch_r2 = np.hstack([epoch_r2_CL, epoch_r2_CD, epoch_r2_CM0])
    
    if (scheduler is not None) and (is_training_enabled is False):
        scheduler.step(epoch_loss)
    
    return (epoch_loss, 
            epoch_per_target_loss,
            epoch_r2)
