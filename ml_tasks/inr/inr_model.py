import math
import torch
import torch.nn as nn



class GaussianFourierFeatures(nn.Module):
    """
    Multiscale Fourier feature encoder:
    gamma_sigma(x) = [sin(2π x B), cos(2π x B)],  B ~ N(0, sigma^2).
    """
    def __init__(self, in_dim, num_features, sigma):
        super().__init__()
        B = torch.randn(in_dim, num_features) * sigma
        self.register_buffer("B", B)
        self.out_dim = 2 * num_features
        
    def forward(self, x):
        """
        x: [N, in_dim]
        return: [N, 2 * num_features]
        """
        proj = 2.0 * math.pi * x @ self.B
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)



class WingINR(nn.Module):
    
    def __init__(self,
                 node_feature_dim: int, node_target_dim: int,
                 inr_hidden_dims: list,
                 
                 use_fourier: bool,
                 num_fourier_features: int,
                 sigmas: list,
                 
                 hype_feature_dim: int,
                 hype_hidden_dims: list,
                 hype_dropout: float
                 ):
        super(WingINR, self).__init__()
        
        self.node_feature_dim = node_feature_dim
        self.node_target_dim = node_target_dim
        self.inr_hidden_dims = inr_hidden_dims
        
        self.use_fourier = use_fourier
        self.num_fourier_feat = num_fourier_features
        self.sigmas = sigmas
        
        self.hype_feature_dim = hype_feature_dim
        self.hype_hidden_dims = hype_hidden_dims
        self.hype_dropout = hype_dropout
        
        # Gaussian-Fourier feature encoding
        if self.use_fourier:
            # One encoder per sigma (per scale)
            self.gauss_four_encoders = nn.ModuleList(
                [
                    GaussianFourierFeatures(
                        in_dim=3, # only the x, y, z coordinates should be encoded
                        num_features=self.num_fourier_feat,
                        sigma=s
                    )
                    for s in sigmas
                ]
            )
            encoded_coord_dim = (2 * self.num_fourier_feat) * len(sigmas)
            inr_in_dim = encoded_coord_dim + self.node_feature_dim - 3
        else:
            self.gauss_four_encoders = None
            inr_in_dim = self.node_feature_dim
            
        
        #### INR shared trunk ####
        inr_layers = []
        for hdim in self.inr_hidden_dims:
            inr_layers.append(nn.Linear(inr_in_dim, hdim))
            inr_in_dim = hdim
        
        self.inr_trunk = nn.ModuleList(inr_layers)
        self.inr_activation = nn.SiLU()
        self.inr_output_layer = nn.Linear(inr_hidden_dims[-1], self.node_target_dim)
        
        #### Hyper-Network Trunk ####
        # Implementing FiLM like modulation for every hidden layer of the INR: 
        # x_mod = x_hid * gamma + beta
        # We need 2 values (gamma and beta) for every neuron in the INR hidden layers
        # the output of each hyper-net trunk should be (inr_hidden_layer * 2)
        hype_layers = []
        hype_in_dim = self.hype_feature_dim
        for hdim in self.hype_hidden_dims:
            hype_layers.append(nn.Linear(hype_in_dim, hdim))
            hype_layers.append(nn.SiLU())
            hype_layers.append(nn.Dropout(p=self.hype_dropout))
            hype_in_dim = hdim
        self.hype_trunk = nn.Sequential(*hype_layers)
        
        # Hyper-Net heads (One per INR layer)
        self.hype_heads = nn.ModuleList([
            nn.Linear(self.hype_hidden_dims[-1], hdim * 2) for hdim in self.inr_hidden_dims
        ])
        
        for head in self.hype_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            
        
    def forward(self, x_inr, x_hype, batch_index):
        
        # 1. Pass through shared HyperNet trunk
        hype_encoded_features = self.hype_trunk(x_hype)
        
        
        # 2. Gaussian-Fourier encoding (if applicable)
        if self.use_fourier:
            # Split coordinates [x, y, z] from the rest of the physical features
            coords = x_inr[:, :3]
            remaining_feat = x_inr[:, 3:]
            
            # Encode coordinates and concatenate all scales
            encoded_coords = [enc(coords) for enc in self.gauss_four_encoders]
            
            # Assemble the final input tensor
            x = torch.cat(encoded_coords + [remaining_feat], dim=-1)
        
        else:
            x = x_inr
        
        
        # 3. INR Trunk with FiLM Modulation
        for inr_layer, hype_head in zip(self.inr_trunk, self.hype_heads):
            x = inr_layer(x) # Linear transformation
            
            # Get the combined modulations just for this specific layer
            layer_mods = hype_head(hype_encoded_features)
            
            # Split the tensor directly in half (dim=1) into gamma and beta
            gamma_cloud, beta_cloud = torch.chunk(layer_mods, chunks=2, dim=1)
            
            # Expand to node-level
            gamma_node = gamma_cloud[batch_index] + 1.0  # Applying offset to gamma so it is not initialized as 0
            beta_node  = beta_cloud[batch_index]
            
            # Apply layer modulation and activation
            x = gamma_node * x + beta_node
            x = self.inr_activation(x)
        
        y = self.inr_output_layer(x)
        return y
        