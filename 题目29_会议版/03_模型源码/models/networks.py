"""
Neural Network Architectures for Multiphysics PINN / XPINN
Includes Fourier Feature Embedding (Random Fourier Features) to prevent spectral bias
Problem 29: Fluid-Solid-Thermal Multiphysics
"""

import os
import sys
import math
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

class FourierFeatureEmbedding(nn.Module):
    """
    Fourier Feature Mapping: gamma(v) = [cos(2*pi*B*v), sin(2*pi*B*v)]^T
    Projects low-dimensional spatial coordinates to high-dimensional Fourier features
    to overcome MLP spectral bias and capture steep gradients across the TBC coating.
    """
    def __init__(self, in_features=2, num_frequencies=32, scale=0.2, trainable=False):
        super().__init__()
        self.in_features = in_features
        self.num_frequencies = num_frequencies
        
        # Scale-aware Gaussian random projection matrix B ~ N(0, scale^2)
        # Moderate frequency scale (scale <= 0.2) ensures higher derivatives remain well-conditioned.
        B = torch.randn(in_features, num_frequencies) * scale
        if trainable:
            self.B = nn.Parameter(B)
        else:
            self.register_buffer("B", B)
            
    @property
    def out_features(self):
        return self.num_frequencies * 2

    def forward(self, x):
        """
        x: (N, in_features)
        Returns: (N, 2 * num_frequencies)
        """
        proj = 2.0 * math.pi * torch.matmul(x, self.B) # (N, num_frequencies)
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)

class FourierMLP(nn.Module):
    """
    Multi-Layer Perceptron enhanced with Fourier Feature Embedding.
    Used for each sub-domain network in XPINN as well as Global baseline PINN.
    """
    def __init__(
        self,
        in_dim=2,
        out_dim=4,
        hidden_layers=[64, 64, 64, 64],
        fourier_features=True,
        fourier_dim=32,
        fourier_scale=0.2,
        activation="tanh"
    ):
        super().__init__()
        self.fourier_features = fourier_features
        
        if fourier_features:
            self.embed = FourierFeatureEmbedding(
                in_features=in_dim,
                num_frequencies=fourier_dim,
                scale=fourier_scale
            )
            first_in = self.embed.out_features
        else:
            self.embed = None
            first_in = in_dim
            
        # Activation function
        if activation == "tanh":
            act_fn = nn.Tanh
        elif activation == "silu":
            act_fn = nn.SiLU
        elif activation == "gelu":
            act_fn = nn.GELU
        else:
            act_fn = nn.Tanh
            
        layers = []
        prev_dim = first_in
        for h_dim in hidden_layers:
            linear = nn.Linear(prev_dim, h_dim)
            # Xavier / Glorot initialization for stable gradients
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(act_fn())
            prev_dim = h_dim
            
        final_layer = nn.Linear(prev_dim, out_dim)
        nn.init.xavier_normal_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)
        layers.append(final_layer)
        
        self.net = nn.Sequential(*layers)
        
    def forward(self, coords):
        """
        coords: Tensor of shape (N, 2), requiring grad
        """
        if self.fourier_features:
            features = self.embed(coords)
        else:
            features = coords
        return self.net(features)

def compute_tbc_thermal_coordinate(y, kappa_alloy=2.0, kappa_tbc=0.2, y_trans=0.35, delta=0.03):
    """
    Exact closed-form analytical thermal resistance coordinate xi(y) in [0, 1].
    Satisfies: div(kappa(y) * grad xi) == 0 identically for 1D thermal conduction.
    Uses the nominal conductivity pair (2.0, 0.2) and interface profile.
    Uses numerically stable torch.logaddexp for autograd
    gradients across the nominal solid thickness.
    """
    u = (y - y_trans) / delta
    ln10 = torch.tensor(math.log(10.0), dtype=y.dtype, device=y.device)
    
    # Stable evaluation of ln(e^(2u) + 10) = logaddexp(2u, ln(10))
    log_term = torch.logaddexp(2.0 * u, ln10)
    F = delta * (0.5 * u + 2.25 * log_term)
    
    u0 = torch.tensor(-y_trans / delta, dtype=y.dtype, device=y.device)
    log_term0 = torch.logaddexp(2.0 * u0, ln10)
    F0 = delta * (0.5 * u0 + 2.25 * log_term0)
    
    u_top = torch.tensor((0.5 - y_trans) / delta, dtype=y.dtype, device=y.device)
    log_term_top = torch.logaddexp(2.0 * u_top, ln10)
    Ftop = delta * (0.5 * u_top + 2.25 * log_term_top)
    return (F - F0) / (Ftop - F0)

class SolidPhysicsMLP(nn.Module):
    """
    Physics-Informed Solid Subdomain Network.
    Augments input coordinates with the exact analytical 1D thermal coordinate xi(y),
    with independently switchable input and temperature baseline for controlled experiments.
    Outputs: [T_s, dx, dy]
    """
    def __init__(self, hidden_dim=48, hidden_layers=3, activation="tanh", T_base_cold=0.2, T_base_span=0.6):
        super().__init__()
        act_fn = nn.Tanh if activation == "tanh" else nn.GELU
        self.thermal_feature = True
        self.thermal_base = True
        self.T_base_cold = float(T_base_cold)
        self.T_base_span = float(T_base_span)
        
        layers = []
        # Input features: [x, y, xi(y)] -> 3 dimensions
        in_dim = 3
        prev_dim = in_dim
        for _ in range(hidden_layers):
            lin = nn.Linear(prev_dim, hidden_dim)
            nn.init.xavier_normal_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            layers.append(act_fn())
            prev_dim = hidden_dim
            
        final_lin = nn.Linear(prev_dim, 3)
        nn.init.xavier_normal_(final_lin.weight)
        nn.init.zeros_(final_lin.bias)
        layers.append(final_lin)
        self.net = nn.Sequential(*layers)
        
    def forward(self, coords):
        """
        coords: Tensor of shape (N, 2), requiring grad, [x, y]
        Returns: [T_s, dx, dy]
        """
        x = coords[:, 0:1]
        y = coords[:, 1:2]
        xi = compute_tbc_thermal_coordinate(y) if (self.thermal_feature or self.thermal_base) else 2*y
        inp = torch.cat([x, y, xi if self.thermal_feature else 2*y], dim=-1)
        out = self.net(inp)
        
        # Exact leading-order physical foundation across the TBC thickness:
        # Base temperature varies from 0.2 to 0.8 before the learned correction.
        T = out[:, 0:1] + (self.T_base_cold + self.T_base_span * (xi if self.thermal_base else 2*y))
        dx = out[:, 1:2]
        dy = out[:, 2:3]
        return torch.cat([T, dx, dy], dim=-1)

