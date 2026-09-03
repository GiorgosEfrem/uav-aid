import math
import torch
import torch.nn as nn



class GaussianFourierFeatures(nn.Module):
    
    def __init__(self, in_dim: int, num_features: int, sigma: float):
        """
        Multiscale Fourier feature encoder:
        gamma_sigma(x) = [sin(2π x B), cos(2π x B)],  B ~ N(0, sigma^2).
        
        Args:
            in_dim: [3] for the x, y, z coordinates
            num_features: number of Fourier features to generate
            sigma: standard deviation of the Gaussian distribution used to sample the random matrix B
        """
        
        super().__init__()
        B = torch.randn(in_dim, num_features) * sigma    # Random Gaussian matrix scaled with sigma [ (x, y, z)->3, num_fourier_features ]
        self.register_buffer("B", B)    # Register B as a buffer so it is not considered a parameter to be optimized
        
    def forward(self, x: torch.Tensor):
        """
        Forward pass through the Gaussian Fourier feature encoder.
        Projects the input x onto the random Gaussian matrix B and applies sine and cosine transformations.
        
        Args:
            x: [N, in_dim]
            
        Returns:
            Encoded features [N, 2 * num_features]
        """
        
        proj = 2.0 * math.pi * x @ self.B   # Project the input x onto the random Gaussian matrix B and scale by 2π
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)



class WingINR(nn.Module):
    
    def __init__(self,
                 feature_dim: int, target_dim: int,
                 inr_hidden_dims: list,
                 
                 use_fourier: bool,
                 num_fourier_features: int | None,
                 sigmas: list | None,
                 
                 hype_feature_dim: int,
                 hype_hidden_dims: list,
                 hype_dropout: float):
    
        """
        Implicit Neural Representation (INR) for wing aerodynamics.
        This model consists of a shared trunk that processes the input features and 
        a hyper-network that generates modulation parameters for the INR layers.
        The hyper-network takes in global features and outputs modulation parameters 
        (gamma and beta) for each hidden layer of the INR.
        The INR can optionally use Gaussian Fourier feature encoding for the input coordinates.
        
        Args:
            feature_dim (int): Dimension of the input features.
            target_dim (int): Dimension of the output targets.
            inr_hidden_dims (list): List of hidden layer dimensions for the INR.
            use_fourier (bool): Whether to use Gaussian Fourier feature encoding.
            num_fourier_features (int): Number of Fourier features to generate.
            sigmas (list): List of standard deviations for the Gaussian distributions used in Fourier feature encoding.
            hype_feature_dim (int): Dimension of the input features for the hyper-network.
            hype_hidden_dims (list): List of hidden layer dimensions for the hyper-network.
            hype_dropout (float): Dropout rate for the hyper-network.
        """
        
        super(WingINR, self).__init__()
        
        self.feature_dim = feature_dim
        self.target_dim = target_dim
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
                        in_dim=3, # (x, y, z)
                        num_features=self.num_fourier_feat,
                        sigma=s
                    )
                    for s in sigmas   # one encoder per scale (sigma)
                ]
            )
            encoded_coord_dim = (2 * self.num_fourier_feat) * len(sigmas)   # multiply by 2 for sin and cos, and by len(sigmas) for the number of scales
            inr_in_dim = encoded_coord_dim + self.feature_dim - 3   # subtract 3 because the x, y, z coordinates are replaced by their Fourier encoding
        
        else:
            
            self.gauss_four_encoders = None
            inr_in_dim = self.feature_dim
            
        
        #### INR shared trunk ####
        inr_layers = []
        for hdim in self.inr_hidden_dims:
            inr_layers.append(nn.Linear(inr_in_dim, hdim))
            inr_in_dim = hdim
        
        self.inr_trunk = nn.ModuleList(inr_layers)   # This is the shared trunk of the INR, which will be modulated by the hyper-network 
        self.inr_activation = nn.SiLU()
        self.inr_output_layer = nn.Linear(inr_hidden_dims[-1], self.target_dim)
        
        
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
        
        # Hyper-Net heads (One per INR layer) hdim is the size of each INR hidden layer, and we need 2 * hdim for gamma and beta
        self.hype_heads = nn.ModuleList([
            nn.Linear(self.hype_hidden_dims[-1], hdim * 2) for hdim in self.inr_hidden_dims
        ])
        
        for head in self.hype_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            
        
    def forward(self, 
                x_inr: torch.Tensor, 
                x_hype: torch.Tensor, 
                batch_index: torch.Tensor):
        
        """
        Forward pass through the WingINR model.
        The input features for the INR model are processed through the shared trunk, and the hyper-network generates modulation parameters for each hidden layer of the INR.
            
            N -> Number of nodes in the batch
            B -> Number of clouds in the batch
        
        Args:
            x_inr (torch.Tensor): Input features for the INR model, which may include coordinates and other physical features. [N, feature_dim]
            x_hype (torch.Tensor): Input features for the hyper-network, typically global features that modulate the INR. [B, hype_feature_dim]
            batch_index (torch.Tensor): Indices that map each node to its corresponding cloud in the batch, used for expanding the hyper-network outputs to node-level. [N]
            
        Returns:
            torch.Tensor: The output of the INR model after FiLM modulation.
        """
        
        # 1. Encode global features through the shared Hyper-net trunk
        hype_encoded_features = self.hype_trunk(x_hype)   # [B, hype_hidden_dims[-1]]
        
        
        # 2. Gaussian-Fourier encoding (if applicable)
        if self.use_fourier:
            # Split coordinates [x, y, z] from the rest of the physical features
            coords = x_inr[:, :3]   # [N, 3]
            remaining_feat = x_inr[:, 3:]   # [N, feature_dim - 3]
            
            # Encode coordinates and concatenate all scales
            encoded_coords = [enc(coords) for enc in self.gauss_four_encoders]   # List of [N, 2 * num_fourier_feat] for each scale (sigma)
            
            # Assemble the final input tensor
            x = torch.cat(encoded_coords + [remaining_feat], dim=-1)   # [N, (2 * num_fourier_feat) * len(sigmas) + (feature_dim - 3)]
        
        else:
            x = x_inr   # [N, feature_dim]
        
        
        # 3. INR Trunk with FiLM Modulation
        for inr_layer, hype_head in zip(self.inr_trunk, self.hype_heads):
            
            x = inr_layer(x)  # Linear transformation  [N, inr_hidden_layer_dim(i)]
            
            # Get the combined modulations just for this specific layer
            layer_mods = hype_head(hype_encoded_features)   # [B, 2 * inr_hidden_layer_dim(i)] the same modulation applies to all nodes in the same cloud
            
            # Split the tensor directly in half (dim=1) into gamma and beta
            gamma_cloud, beta_cloud = torch.chunk(layer_mods, chunks=2, dim=1)   # gamma --> [B, inr_hidden_layer_dim(i)], beta --> [B, inr_hidden_layer_dim(i)]
            
            # Expand to node-level
            gamma_node = gamma_cloud[batch_index] + 1.0  # Applying offset to gamma so it is not initialized as 0
            beta_node  = beta_cloud[batch_index]
            
            # Apply layer modulation and activation
            x = gamma_node * x + beta_node   # [N, inr_hidden_layer_dim(i)]
            x = self.inr_activation(x)   # [N, inr_hidden_layer_dim(i)]
        
        y = self.inr_output_layer(x)   # [N, target_dim=4]
        
        return y
        