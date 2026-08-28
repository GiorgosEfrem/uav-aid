import torch.nn as nn

class WingMLP(nn.Module):
    
    def __init__(self, features: list, hidden_dims: list, targets: list, 
                 dropout: float, 
                 layernorm: list):
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.layernorm = layernorm
        
        super().__init__()
        
        mlp_layers = []
        in_dim = len(features)
        for i, hdim in enumerate(self.hidden_dims):
            mlp_layers.append(nn.Linear(in_dim, hdim))
            if self.layernorm[i]:
                mlp_layers.append(nn.LayerNorm(hdim))
            mlp_layers.append(nn.SiLU())
            mlp_layers.append(nn.Dropout(p=self.dropout))
            in_dim = hdim
        
        mlp_layers.append(nn.Linear(in_dim, len(targets)))
        self.mlp = nn.Sequential(*mlp_layers)
    
    
    def forward(self, x):
        y = self.mlp(x)
        return y
    