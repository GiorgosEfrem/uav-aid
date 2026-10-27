import torch
import sys

from pathlib import Path

# Add repository root to Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from ml_tasks.common_utils import update_r2_acc
from ml_tasks.loss_functions import MSE_node_loss, MSE_edge_loss



################################## MPNN TRAINING FUNCTION WITHOUT GLOBAL TARGETS ##################################
def train_mpnn(model, 
               dataloader, 
               optimizer, 
               scheduler, 
               device, 
               is_training_enabled=True, 
               lambda_node=1.0,
               lambda_edge=1.0,
               lambdas=torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32),
               collect_metrics=False,
               r2_acc=None):
    
    lambdas = lambdas.to(device)
    
    epoch_loss = 0.0
    node_loss = 0.0
    edge_loss = 0.0
    epoch_per_target_loss = 0.0
    epoch_graph_count = 0
    
    for batch_data in dataloader:
        # Reinitialize the gradients
        if is_training_enabled:
            optimizer.zero_grad(set_to_none=True)
        
        x_node = batch_data.x.to(device)
        x_global = batch_data.u.to(device)
        y_true = batch_data.y.to(device)
        edge_index = batch_data.edge_index.to(device)
        edge_attr = batch_data.edge_attr.to(device)
        batch_idx = batch_data.batch.to(device)
        n_graphs = batch_data.num_graphs
        
        # ----- BASE FORWARD (data AoAs) -----
        # Forward pass
        pred = model(x_node, x_global, edge_index, edge_attr, batch_idx)
        
        # node data losses
        (node_loss_batch, 
         node_per_target_loss_batch) = MSE_node_loss(
             y_pred=pred, 
             y_true=y_true,
             weights=lambdas,
             batch_idx=batch_idx)
        
        (edge_loss_batch, 
         edge_per_target_loss_batch) = MSE_edge_loss(
             y_pred=pred, 
             y_true=y_true,
             batch_idx=batch_idx,
             edge_index=edge_index,
             weights=lambdas)
        # edge_loss_batch = torch.tensor(0.0, device=device)  # Placeholder for edge loss if not used
        
        # Backprop
        total_loss_batch = (lambda_node * node_loss_batch) + (lambda_edge * edge_loss_batch)
        if is_training_enabled:
            total_loss_batch.backward()
            optimizer.step()   # Step the optimizer only here after all losses he been backproped
        
        
        #### LOGGING ####
        # R2 score logging
        if collect_metrics and (r2_acc is not None):
            with torch.no_grad():
                update_r2_acc(r2_acc,
                              y_global_pred=None, y_global_true=None,
                              y_node_pred=pred.detach(), y_node_true=y_true,
                              batch_index=batch_idx)
        
        # Loss logging
        epoch_loss += total_loss_batch.item() * n_graphs  #  weighted
        node_loss += node_loss_batch.item() * n_graphs
        edge_loss += edge_loss_batch.item() * n_graphs
        epoch_per_target_loss += (
            (node_per_target_loss_batch + edge_per_target_loss_batch).detach().cpu().numpy() * n_graphs
        )   # not weighted
        
        epoch_graph_count += n_graphs
    
    # Average losses over the batch
    epoch_loss /= epoch_graph_count
    node_loss /= epoch_graph_count
    edge_loss /= epoch_graph_count
    epoch_per_target_loss /= epoch_graph_count
    
    if (scheduler is not None) and (is_training_enabled is False):
        scheduler.step(epoch_loss)
    
    return (epoch_loss,
            node_loss,
            edge_loss,
            epoch_per_target_loss)