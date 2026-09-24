import torch
import sys
from pathlib import Path
from inr_losses import MSE_node_loss

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from ml_tasks.common_utils import update_r2_acc






################################## DEFAULT INR TRAINING FUNCTION ##################################
def train_inr(model, 
              dataloader, 
              optimizer, 
              scheduler, 
              device, 
              is_training_enabled=True, 
              lambdas=torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32),
              collect_metrics=False,
              r2_acc=None):
    
    lambdas = lambdas.to(device)
    
    epoch_loss = 0.0
    epoch_per_target_loss = 0.0
    epoch_cloud_count = 0
    
    for batch_data in dataloader:
        # Reinitialize the gradients
        if is_training_enabled:
            optimizer.zero_grad(set_to_none=True)
        
        x_node = batch_data.x.to(device)
        x_global = batch_data.u.to(device)
        y_true = batch_data.y.to(device)
        batch_index = batch_data.batch.to(device)
        n_clouds = batch_data.num_graphs
            
        # ----- BASE FORWARD (data AoAs) -----
        # Forward pass
        pred = model(x_node, x_global, batch_index)
        
        (total_loss_batch, 
         per_target_loss_batch) = MSE_node_loss(
             y_pred=pred, 
             y_true=y_true,
             weights=lambdas,
             batch_idx=batch_index)
        
        # Backprop
        if is_training_enabled:
            total_loss_batch.backward()
            optimizer.step()   # Step the optimizer only here after all losses have been backpropagated
        
        
        #### LOGGING ####
        # R2 score logging
        if collect_metrics and (r2_acc is not None):
            with torch.no_grad():
                update_r2_acc(r2_acc,
                              y_node_pred=pred.detach(), y_node_true=y_true,
                              y_global_pred=None, y_global_true=None,
                              batch_index=batch_index)
        
        epoch_loss += total_loss_batch.item() * n_clouds   #  weighted
        epoch_per_target_loss += per_target_loss_batch.detach().cpu().numpy() * n_clouds   # not weighted
        epoch_cloud_count += n_clouds
        
    # Average losses over the batch
    epoch_loss /= epoch_cloud_count
    epoch_per_target_loss /= epoch_cloud_count
    
    if (scheduler is not None) and (is_training_enabled is False):
        scheduler.step(epoch_loss)
    
    return (epoch_loss,
            epoch_per_target_loss)
