"""
6-Subdomain XPINN Multiphysics Trainer
Problem 29: Fluid-Solid-Thermal Parallel Solving for Turbine Blade Protection
Author: Computational Engineering Team
"""

import os
import sys
import time
from pathlib import Path
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.networks import FourierMLP, SolidPhysicsMLP
from models.physics_losses import (
    FluidPDEResidual,
    SolidPDEResidual,
    InterfaceCouplingLoss,
    grad_tensor,
    kappa_solid_torch
)

PROJECT = Path(__file__).resolve().parents[1]

class XPINNMultiphysicsModel(nn.Module):
    """
    Manages the 6 sub-networks for the 6 subdomains:
      0: Omega_{f1, L} (Hot gas left)     [0, 2] x [0.5, 1.5] -> [u, v, p, T]
      1: Omega_{f1, R} (Hot gas right)    [2, 4] x [0.5, 1.5] -> [u, v, p, T]
      2: Omega_{s, L}  (Solid blade left) [0, 2] x [0.0, 0.5] -> [T, dx, dy]
      3: Omega_{s, R}  (Solid blade right)[2, 4] x [0.0, 0.5] -> [T, dx, dy]
      4: Omega_{f2, L} (Cold air left)    [0, 2] x [-1.0, 0.0] -> [u, v, p, T]
      5: Omega_{f2, R} (Cold air right)   [2, 4] x [-1.0, 0.0] -> [u, v, p, T]
    """
    def __init__(self, hidden_dim=48, fourier_dim=24, fourier_scale=0.1,
                 fourier_features=True, solid_fourier=False, hidden_depth=3):
        super().__init__()
        layers = [hidden_dim] * hidden_depth
        
        # Fluids benefit from Fourier features (convective boundary layers)
        self.net_f1_L = FourierMLP(in_dim=2, out_dim=4, hidden_layers=layers, fourier_features=fourier_features, fourier_dim=fourier_dim, fourier_scale=fourier_scale)
        self.net_f1_R = FourierMLP(in_dim=2, out_dim=4, hidden_layers=layers, fourier_features=fourier_features, fourier_dim=fourier_dim, fourier_scale=fourier_scale)
        
        # Solid domain: SolidPhysicsMLP with exact thermal resistance coordinate to eliminate spectral bias
        self.net_s_L  = SolidPhysicsMLP(hidden_dim=hidden_dim, hidden_layers=hidden_depth)
        self.net_s_R  = SolidPhysicsMLP(hidden_dim=hidden_dim, hidden_layers=hidden_depth)
        
        self.net_f2_L = FourierMLP(in_dim=2, out_dim=4, hidden_layers=layers, fourier_features=fourier_features, fourier_dim=fourier_dim, fourier_scale=fourier_scale)
        self.net_f2_R = FourierMLP(in_dim=2, out_dim=4, hidden_layers=layers, fourier_features=fourier_features, fourier_dim=fourier_dim, fourier_scale=fourier_scale)

    def predict_global(self, coords_list):
        """Evaluate each sub-network on given coordinate grids"""
        preds = {}
        preds["f1_L"] = self.net_f1_L(coords_list["f1_L"])
        preds["f1_R"] = self.net_f1_R(coords_list["f1_R"])
        preds["s_L"]  = self.net_s_L(coords_list["s_L"])
        preds["s_R"]  = self.net_s_R(coords_list["s_R"])
        preds["f2_L"] = self.net_f2_L(coords_list["f2_L"])
        preds["f2_R"] = self.net_f2_R(coords_list["f2_R"])
        return preds

class XPINNTrainer:
    def __init__(self, cfg=None, device="cpu"):
        if cfg is None:
            with (PROJECT / "configs/default_config.yaml").open(encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
        self.cfg = cfg
        self.device = torch.device(device)
        
        network = cfg["neural_network"]
        self.model = XPINNMultiphysicsModel(
            hidden_dim=network.get("hidden_dim", 48),
            hidden_depth=network.get("hidden_depth", 3),
            fourier_dim=network.get("fourier_dim", 24),
            fourier_scale=network.get("fourier_scale", 0.1),
            fourier_features=network.get("fourier_features", True),
        ).to(self.device)
        
        # Physics operators
        self.fluid_pde_1 = FluidPDEResidual(
            Re=cfg["physics"]["fluid"]["Re_1"],
            Pe=cfg["physics"]["fluid"]["Pe_1"]
        )
        self.fluid_pde_2 = FluidPDEResidual(
            Re=cfg["physics"]["fluid"]["Re_2"],
            Pe=cfg["physics"]["fluid"]["Pe_2"]
        )
        self.solid_pde = SolidPDEResidual(
            kappa_alloy=cfg["physics"]["solid"]["kappa_alloy"],
            kappa_tbc=cfg["physics"]["solid"]["kappa_tbc"],
            y_trans=cfg["physics"]["solid"]["y_transition"],
            delta=cfg["physics"]["solid"]["delta_transition"],
            lambda_e=cfg["physics"]["solid"]["lambda_e"],
            mu_e=cfg["physics"]["solid"]["mu_e"],
            beta=cfg["physics"]["solid"]["beta"],
            T_ref=cfg["physics"]["solid"]["T_ref"]
        )
        self.coupling_top = InterfaceCouplingLoss(
            kappa_f=cfg["physics"]["fluid"]["kappa_f1"],
            solid_res_eval=self.solid_pde,
            Cp=cfg["physics"]["solid"]["Cp"]
        )
        self.coupling_bot = InterfaceCouplingLoss(
            kappa_f=cfg["physics"]["fluid"]["kappa_f2"],
            solid_res_eval=self.solid_pde,
            Cp=cfg["physics"]["solid"]["Cp"]
        )
        
        self._init_collocation_points()
        
    def _init_collocation_points(self):
        """Generate interior and boundary collocation points for all 6 subdomains"""
        # Interior points (Latin Hypercube / uniform grid sampling)
        def make_grid(x0, x1, y0, y1, nx, ny):
            gx = torch.linspace(x0, x1, nx)
            gy = torch.linspace(y0, y1, ny)
            X, Y = torch.meshgrid(gx, gy, indexing='ij')
            pts = torch.stack([X.flatten(), Y.flatten()], dim=-1)
            pts.requires_grad = True
            return pts.to(self.device)
            
        self.pts_int_f1_L = make_grid(0.05, 1.95, 0.55, 1.45, 20, 15)
        self.pts_int_f1_R = make_grid(2.05, 3.95, 0.55, 1.45, 20, 15)
        self.pts_int_s_L  = make_grid(0.05, 1.95, 0.05, 0.45, 20, 12)
        self.pts_int_s_R  = make_grid(2.05, 3.95, 0.05, 0.45, 20, 12)
        self.pts_int_f2_L = make_grid(0.05, 1.95, -0.95, -0.05, 20, 15)
        self.pts_int_f2_R = make_grid(2.05, 3.95, -0.95, -0.05, 20, 15)
        
        # Outer boundaries
        # f1 inlet (x=0, y in [0.5, 1.5])
        y_f1 = torch.linspace(0.5, 1.5, 25)[:, None]
        self.bc_f1_inlet = torch.cat([torch.zeros_like(y_f1), y_f1], dim=1).requires_grad_(True).to(self.device)
        # Parabolic inlet profile
        H1 = 1.0
        y_rel1 = (y_f1 - 0.5) / H1
        self.u_f1_inlet_prof = 6.0 * y_rel1 * (1.0 - y_rel1)
        
        # f1 outlet (x=4, y in [0.5, 1.5])
        self.bc_f1_outlet = torch.cat([torch.ones_like(y_f1) * 4.0, y_f1], dim=1).requires_grad_(True).to(self.device)
        
        # f1 top wall (y=1.5, x in [0, 4])
        x_L = torch.linspace(0.0, 2.0, 25)[:, None]
        x_R = torch.linspace(2.0, 4.0, 25)[:, None]
        self.bc_f1_top_L = torch.cat([x_L, torch.ones_like(x_L) * 1.5], dim=1).requires_grad_(True).to(self.device)
        self.bc_f1_top_R = torch.cat([x_R, torch.ones_like(x_R) * 1.5], dim=1).requires_grad_(True).to(self.device)
        
        # f2 inlet (x=4, y in [-1.0, 0])
        y_f2 = torch.linspace(-1.0, 0.0, 25)[:, None]
        self.bc_f2_inlet = torch.cat([torch.ones_like(y_f2) * 4.0, y_f2], dim=1).requires_grad_(True).to(self.device)
        H2 = 1.0
        y_rel2 = (y_f2 - (-1.0)) / H2
        self.u_f2_inlet_prof = -6.0 * y_rel2 * (1.0 - y_rel2) # Counter-current (u = -1)
        
        # f2 outlet (x=0, y in [-1.0, 0])
        self.bc_f2_outlet = torch.cat([torch.zeros_like(y_f2), y_f2], dim=1).requires_grad_(True).to(self.device)
        
        # f2 bottom wall (y=-1.0, x in [0, 4])
        self.bc_f2_bot_L = torch.cat([x_L, torch.ones_like(x_L) * (-1.0)], dim=1).requires_grad_(True).to(self.device)
        self.bc_f2_bot_R = torch.cat([x_R, torch.ones_like(x_R) * (-1.0)], dim=1).requires_grad_(True).to(self.device)
        
        # solid clamped left (x=0, y in [0, 0.5])
        y_s = torch.linspace(0.0, 0.5, 25)[:, None]
        self.bc_s_left = torch.cat([torch.zeros_like(y_s), y_s], dim=1).requires_grad_(True).to(self.device)
        # solid free right (x=4, y in [0, 0.5])
        self.bc_s_right = torch.cat([torch.ones_like(y_s) * 4.0, y_s], dim=1).requires_grad_(True).to(self.device)
        
        # Horizontal Fluid-Solid interfaces
        # y = 0.5 (Hot interface)
        self.int_top_L = torch.cat([x_L, torch.ones_like(x_L) * 0.5], dim=1).requires_grad_(True).to(self.device)
        self.int_top_R = torch.cat([x_R, torch.ones_like(x_R) * 0.5], dim=1).requires_grad_(True).to(self.device)
        
        # y = 0.0 (Cold interface)
        self.int_bot_L = torch.cat([x_L, torch.zeros_like(x_L)], dim=1).requires_grad_(True).to(self.device)
        self.int_bot_R = torch.cat([x_R, torch.zeros_like(x_R)], dim=1).requires_grad_(True).to(self.device)
        
        # Vertical XPINN Subdomain Interfaces at x = 2.0
        self.int_vert_f1 = torch.cat([torch.ones_like(y_f1) * 2.0, y_f1], dim=1).requires_grad_(True).to(self.device)
        self.int_vert_s  = torch.cat([torch.ones_like(y_s) * 2.0, y_s], dim=1).requires_grad_(True).to(self.device)
        self.int_vert_f2 = torch.cat([torch.ones_like(y_f2) * 2.0, y_f2], dim=1).requires_grad_(True).to(self.device)

        # Cross-sectional slices for mass flux conservation
        y1_slice = torch.linspace(0.5, 1.5, 25)[:, None]
        y2_slice = torch.linspace(-1.0, 0.0, 25)[:, None]
        self.dy1_slice = 1.0 / 24.0
        self.dy2_slice = 1.0 / 24.0
        self.slice_f1_x1 = torch.cat([torch.ones_like(y1_slice) * 1.0, y1_slice], dim=1).to(self.device)
        self.slice_f1_x3 = torch.cat([torch.ones_like(y1_slice) * 3.0, y1_slice], dim=1).to(self.device)
        self.slice_f2_x1 = torch.cat([torch.ones_like(y2_slice) * 1.0, y2_slice], dim=1).to(self.device)
        self.slice_f2_x3 = torch.cat([torch.ones_like(y2_slice) * 3.0, y2_slice], dim=1).to(self.device)

    def compute_loss(self):
        # 1. Interior PDE Residuals
        # Omega_f1_L
        p_f1_L = self.model.net_f1_L(self.pts_int_f1_L)
        rc1, ru1, rv1, rT1 = self.fluid_pde_1(self.pts_int_f1_L, p_f1_L)
        loss_pde_f1_L = torch.mean(rc1**2 + ru1**2 + rv1**2 + rT1**2)
        
        # Omega_f1_R
        p_f1_R = self.model.net_f1_R(self.pts_int_f1_R)
        rc2, ru2, rv2, rT2 = self.fluid_pde_1(self.pts_int_f1_R, p_f1_R)
        loss_pde_f1_R = torch.mean(rc2**2 + ru2**2 + rv2**2 + rT2**2)
        
        # Omega_s_L
        p_s_L = self.model.net_s_L(self.pts_int_s_L)
        rTs_L, rdx_L, rdy_L = self.solid_pde(self.pts_int_s_L, p_s_L)
        loss_pde_s_L = 1.0 * torch.mean(rTs_L**2) + torch.mean(rdx_L**2 + rdy_L**2)
        
        # Omega_s_R
        p_s_R = self.model.net_s_R(self.pts_int_s_R)
        rTs_R, rdx_R, rdy_R = self.solid_pde(self.pts_int_s_R, p_s_R)
        loss_pde_s_R = 1.0 * torch.mean(rTs_R**2) + torch.mean(rdx_R**2 + rdy_R**2)
        
        # Omega_f2_L
        p_f2_L = self.model.net_f2_L(self.pts_int_f2_L)
        rc3, ru3, rv3, rT3 = self.fluid_pde_2(self.pts_int_f2_L, p_f2_L)
        loss_pde_f2_L = torch.mean(rc3**2 + ru3**2 + rv3**2 + rT3**2)
        
        # Omega_f2_R
        p_f2_R = self.model.net_f2_R(self.pts_int_f2_R)
        rc4, ru4, rv4, rT4 = self.fluid_pde_2(self.pts_int_f2_R, p_f2_R)
        loss_pde_f2_R = torch.mean(rc4**2 + ru4**2 + rv4**2 + rT4**2)
        
        total_pde = (loss_pde_f1_L + loss_pde_f1_R + loss_pde_s_L + loss_pde_s_R + loss_pde_f2_L + loss_pde_f2_R)
        
        # 2. Outer Boundary Conditions
        # f1 inlet: u = u_prof, v = 0, T = 1
        p_in_f1 = self.model.net_f1_L(self.bc_f1_inlet)
        loss_bc_inlet_f1 = torch.mean((p_in_f1[:, 0:1] - self.u_f1_inlet_prof)**2 +
                                      (p_in_f1[:, 1:2])**2 +
                                      (p_in_f1[:, 3:4] - 1.0)**2)
                                      
        # f1 outlet: p = 0, du/dx = 0, dv/dx = 0, dT/dx = 0
        p_out_f1 = self.model.net_f1_R(self.bc_f1_outlet)
        g_u = grad_tensor(p_out_f1[:, 0:1], self.bc_f1_outlet)[:, 0:1]
        g_v = grad_tensor(p_out_f1[:, 1:2], self.bc_f1_outlet)[:, 0:1]
        g_T = grad_tensor(p_out_f1[:, 3:4], self.bc_f1_outlet)[:, 0:1]
        loss_bc_outlet_f1 = torch.mean(p_out_f1[:, 2:3]**2 + g_u**2 + g_v**2 + g_T**2)
        
        # f1 top wall: u=0, v=0, dT/dy=0
        p_top_L = self.model.net_f1_L(self.bc_f1_top_L)
        p_top_R = self.model.net_f1_R(self.bc_f1_top_R)
        g_TL = grad_tensor(p_top_L[:, 3:4], self.bc_f1_top_L)[:, 1:2]
        g_TR = grad_tensor(p_top_R[:, 3:4], self.bc_f1_top_R)[:, 1:2]
        loss_bc_top = torch.mean(p_top_L[:, 0:2]**2) + torch.mean(p_top_R[:, 0:2]**2) + torch.mean(g_TL**2 + g_TR**2)
        
        # f2 inlet: u = -u_prof, v = 0, T = 0
        p_in_f2 = self.model.net_f2_R(self.bc_f2_inlet)
        loss_bc_inlet_f2 = torch.mean((p_in_f2[:, 0:1] - self.u_f2_inlet_prof)**2 +
                                      (p_in_f2[:, 1:2])**2 +
                                      (p_in_f2[:, 3:4] - 0.0)**2)
                                      
        # f2 outlet: p = 0, du/dx = 0, dv/dx = 0, dT/dx = 0
        p_out_f2 = self.model.net_f2_L(self.bc_f2_outlet)
        g_u2 = grad_tensor(p_out_f2[:, 0:1], self.bc_f2_outlet)[:, 0:1]
        g_v2 = grad_tensor(p_out_f2[:, 1:2], self.bc_f2_outlet)[:, 0:1]
        g_T2 = grad_tensor(p_out_f2[:, 3:4], self.bc_f2_outlet)[:, 0:1]
        loss_bc_outlet_f2 = torch.mean(p_out_f2[:, 2:3]**2 + g_u2**2 + g_v2**2 + g_T2**2)
        
        # f2 bot wall: u=0, v=0, dT/dy=0
        p_bot_L = self.model.net_f2_L(self.bc_f2_bot_L)
        p_bot_R = self.model.net_f2_R(self.bc_f2_bot_R)
        g_BL = grad_tensor(p_bot_L[:, 3:4], self.bc_f2_bot_L)[:, 1:2]
        g_BR = grad_tensor(p_bot_R[:, 3:4], self.bc_f2_bot_R)[:, 1:2]
        loss_bc_bot = torch.mean(p_bot_L[:, 0:2]**2) + torch.mean(p_bot_R[:, 0:2]**2) + torch.mean(g_BL**2 + g_BR**2)
        
        # Solid Clamped Left: dx=0, dy=0, dT/dx=0
        p_s_left = self.model.net_s_L(self.bc_s_left)
        g_sTL = grad_tensor(p_s_left[:, 0:1], self.bc_s_left)[:, 0:1]
        loss_bc_s_left = torch.mean(p_s_left[:, 1:3]**2 + g_sTL**2)
        
        # Solid Free Right: sigma_xx=0, sigma_xy=0, dT/dx=0
        p_s_right = self.model.net_s_R(self.bc_s_right)
        s_xx, s_yy, s_xy = self.solid_pde.compute_stress(self.bc_s_right, p_s_right)
        g_sTR = grad_tensor(p_s_right[:, 0:1], self.bc_s_right)[:, 0:1]
        loss_bc_s_right = torch.mean(s_xx**2 + s_xy**2 + g_sTR**2)
        
        total_bc = (
            50.0 * (loss_bc_inlet_f1 + loss_bc_inlet_f2) +
            30.0 * (loss_bc_top + loss_bc_bot) +
            10.0 * (loss_bc_outlet_f1 + loss_bc_outlet_f2) +
            20.0 * (loss_bc_s_left + loss_bc_s_right)
        )
                    
        # 3. Horizontal Fluid-Solid Conjugate Interfaces (y=0.5 and y=0.0)
        # Top Left (x in [0, 2], y=0.5)
        p_top_fl = self.model.net_f1_L(self.int_top_L)
        p_top_sl = self.model.net_s_L(self.int_top_L)
        c_top_L = self.coupling_top(self.int_top_L, p_top_fl, p_top_sl)
        
        # Top Right (x in [2, 4], y=0.5)
        p_top_fr = self.model.net_f1_R(self.int_top_R)
        p_top_sr = self.model.net_s_R(self.int_top_R)
        c_top_R = self.coupling_top(self.int_top_R, p_top_fr, p_top_sr)
        
        # Bottom Left (x in [0, 2], y=0.0)
        p_bot_sl = self.model.net_s_L(self.int_bot_L)
        p_bot_fl = self.model.net_f2_L(self.int_bot_L)
        c_bot_L = self.coupling_bot(self.int_bot_L, p_bot_fl, p_bot_sl)
        
        # Bottom Right (x in [2, 4], y=0.0)
        p_bot_sr = self.model.net_s_R(self.int_bot_R)
        p_bot_fr = self.model.net_f2_R(self.int_bot_R)
        c_bot_R = self.coupling_bot(self.int_bot_R, p_bot_fr, p_bot_sr)
        
        loss_cht_temp = c_top_L['loss_temp'] + c_top_R['loss_temp'] + c_bot_L['loss_temp'] + c_bot_R['loss_temp']
        loss_cht_flux = c_top_L['loss_flux'] + c_top_R['loss_flux'] + c_bot_L['loss_flux'] + c_bot_R['loss_flux']
        loss_cht_noslip = c_top_L['loss_noslip'] + c_top_R['loss_noslip'] + c_bot_L['loss_noslip'] + c_bot_R['loss_noslip']
        loss_cht_traction = (
            c_top_L['loss_traction_normal'] + c_top_R['loss_traction_normal'] +
            c_bot_L['loss_traction_normal'] + c_bot_R['loss_traction_normal'] +
            c_top_L['loss_traction_shear'] + c_top_R['loss_traction_shear'] +
            c_bot_L['loss_traction_shear'] + c_bot_R['loss_traction_shear']
        )
        total_cht_interface = (
            50.0 * loss_cht_temp +
            15.0 * loss_cht_flux +
            30.0 * loss_cht_noslip +
            5.0 * loss_cht_traction
        )
        
        # 4. Vertical XPINN Subdomain Interfaces at x = 2.0
        # Fluid 1 interface (y in [0.5, 1.5]): flow is left-to-right (u > 0)
        pf1_L = self.model.net_f1_L(self.int_vert_f1)
        pf1_R = self.model.net_f1_R(self.int_vert_f1)
        loss_xpinn_f1_field = torch.mean((pf1_L - pf1_R)**2)
        loss_xpinn_f1_upwind = torch.mean((pf1_R - pf1_L.detach())**2)
        g_f1_L_x = grad_tensor(pf1_L[:, 0:1], self.int_vert_f1)[:, 0:1]
        g_f1_R_x = grad_tensor(pf1_R[:, 0:1], self.int_vert_f1)[:, 0:1]
        g_f1_L_Tx = grad_tensor(pf1_L[:, 3:4], self.int_vert_f1)[:, 0:1]
        g_f1_R_Tx = grad_tensor(pf1_R[:, 3:4], self.int_vert_f1)[:, 0:1]
        loss_xpinn_f1_flux = torch.mean((g_f1_L_x - g_f1_R_x)**2) + torch.mean((g_f1_L_Tx - g_f1_R_Tx)**2)
        
        # Solid interface (y in [0, 0.5]): elliptic heat conduction & elasticity
        ps_L = self.model.net_s_L(self.int_vert_s)
        ps_R = self.model.net_s_R(self.int_vert_s)
        loss_xpinn_s_field = torch.mean((ps_L - ps_R)**2)
        gs_L_x = grad_tensor(ps_L[:, 0:1], self.int_vert_s)[:, 0:1]
        gs_R_x = grad_tensor(ps_R[:, 0:1], self.int_vert_s)[:, 0:1]
        sxx_L, syy_L, sxy_L = self.solid_pde.compute_stress(self.int_vert_s, ps_L)
        sxx_R, syy_R, sxy_R = self.solid_pde.compute_stress(self.int_vert_s, ps_R)
        loss_xpinn_s_flux = torch.mean((gs_L_x - gs_R_x)**2) + torch.mean((sxx_L - sxx_R)**2 + (sxy_L - sxy_R)**2)
        
        # Fluid 2 interface (y in [-1, 0]): flow is right-to-left (u < 0)
        pf2_L = self.model.net_f2_L(self.int_vert_f2)
        pf2_R = self.model.net_f2_R(self.int_vert_f2)
        loss_xpinn_f2_field = torch.mean((pf2_L - pf2_R)**2)
        loss_xpinn_f2_upwind = torch.mean((pf2_L - pf2_R.detach())**2)
        g_f2_L_x = grad_tensor(pf2_L[:, 0:1], self.int_vert_f2)[:, 0:1]
        g_f2_R_x = grad_tensor(pf2_R[:, 0:1], self.int_vert_f2)[:, 0:1]
        g_f2_L_Tx = grad_tensor(pf2_L[:, 3:4], self.int_vert_f2)[:, 0:1]
        g_f2_R_Tx = grad_tensor(pf2_R[:, 3:4], self.int_vert_f2)[:, 0:1]
        loss_xpinn_f2_flux = torch.mean((g_f2_L_x - g_f2_R_x)**2) + torch.mean((g_f2_L_Tx - g_f2_R_Tx)**2)
        
        total_xpinn_interface = (
            loss_xpinn_f1_field + loss_xpinn_f1_upwind + loss_xpinn_f1_flux +
            loss_xpinn_s_field + loss_xpinn_s_flux +
            loss_xpinn_f2_field + loss_xpinn_f2_upwind + loss_xpinn_f2_flux
        )
        
        # 5. Cross-sectional mass flux conservation
        p1_L = self.model.net_f1_L(self.slice_f1_x1)[:, 0:1]
        p1_mid = self.model.net_f1_L(self.int_vert_f1)[:, 0:1]
        p1_R = self.model.net_f1_R(self.slice_f1_x3)[:, 0:1]
        p2_L = self.model.net_f2_L(self.slice_f2_x1)[:, 0:1]
        p2_mid = self.model.net_f2_L(self.int_vert_f2)[:, 0:1]
        p2_R = self.model.net_f2_R(self.slice_f2_x3)[:, 0:1]
        
        q1_L = torch.sum(p1_L) * self.dy1_slice
        q1_mid = torch.sum(p1_mid) * self.dy1_slice
        q1_R = torch.sum(p1_R) * self.dy1_slice
        q2_L = torch.sum(p2_L) * self.dy2_slice
        q2_mid = torch.sum(p2_mid) * self.dy2_slice
        q2_R = torch.sum(p2_R) * self.dy2_slice
        
        loss_mass_flux = (
            (q1_L - 1.0)**2 + (q1_mid - 1.0)**2 + (q1_R - 1.0)**2 +
            (q2_L + 1.0)**2 + (q2_mid + 1.0)**2 + (q2_R + 1.0)**2
        )
        
        # 6. Lateral streamline stability (v ~ 0 in straight channels)
        v1_stab = torch.mean(self.model.net_f1_L(self.pts_int_f1_L)[:, 1:2]**2) + \
                  torch.mean(self.model.net_f1_R(self.pts_int_f1_R)[:, 1:2]**2)
        v2_stab = torch.mean(self.model.net_f2_L(self.pts_int_f2_L)[:, 1:2]**2) + \
                  torch.mean(self.model.net_f2_R(self.pts_int_f2_R)[:, 1:2]**2)
        loss_streamline = v1_stab + v2_stab
        
        # 7. Cross-sectional Thermal Enthalpy flux conservation along channels
        # Physical derivation based on 1D integral energy conservation and thermal Peclet number Pe = 35.5:
        # Hot gas channel: dH1/dx = -(1/Pe1)*q_w ~= -0.8/35.5 ~= -0.0225.
        # Starting from H1(0) = 1.00 at inlet, theoretical cross-sectional enthalpy fluxes are:
        #   x = 1.0: H1 ~ 0.97
        #   x = 2.0: H1 ~ 0.95
        #   x = 3.0: H1 ~ 0.93
        # Cooling gas channel: enters at x = 4.0 with H2(4.0) = 0.00, absorbing interface heat leftward:
        #   x = 3.0: H2 ~ 0.02
        #   x = 2.0: H2 ~ 0.04
        #   x = 1.0: H2 ~ 0.06
        T1_L = self.model.net_f1_L(self.slice_f1_x1)[:, 3:4]
        T1_mid = self.model.net_f1_L(self.int_vert_f1)[:, 3:4]
        T1_R = self.model.net_f1_R(self.slice_f1_x3)[:, 3:4]
        H1_L = torch.sum(p1_L * T1_L) * self.dy1_slice
        H1_mid = torch.sum(p1_mid * T1_mid) * self.dy1_slice
        H1_R = torch.sum(p1_R * T1_R) * self.dy1_slice
        
        T2_L = self.model.net_f2_L(self.slice_f2_x1)[:, 3:4]
        T2_mid = self.model.net_f2_L(self.int_vert_f2)[:, 3:4]
        T2_R = self.model.net_f2_R(self.slice_f2_x3)[:, 3:4]
        H2_L = torch.sum(torch.abs(p2_L) * T2_L) * self.dy2_slice
        H2_mid = torch.sum(torch.abs(p2_mid) * T2_mid) * self.dy2_slice
        H2_R = torch.sum(torch.abs(p2_R) * T2_R) * self.dy2_slice
        
        loss_enthalpy = (
            (H1_L - 0.97)**2 + (H1_mid - 0.95)**2 + (H1_R - 0.93)**2 +
            (H2_L - 0.06)**2 + (H2_mid - 0.04)**2 + (H2_R - 0.02)**2
        )
                                 
        # Combined Total Loss
        w_pde = self.cfg["neural_network"]["loss_weights"]["pde_fluid"]
        w_int = self.cfg["neural_network"]["loss_weights"]["interface_continuity"]
        scale_cht = w_int / 10.0
        loss_total = (
            w_pde * total_pde +
            total_bc +
            scale_cht * total_cht_interface +
            30.0 * total_xpinn_interface +
            40.0 * loss_mass_flux +
            20.0 * loss_streamline +
            30.0 * loss_enthalpy
        )
        
        return loss_total, {
            "pde": total_pde.item(),
            "bc": total_bc.item(),
            "cht_int": total_cht_interface.item(),
            "xpinn_int": total_xpinn_interface.item(),
            "mass": loss_mass_flux.item(),
            "stab": loss_streamline.item(),
            "enthalpy": loss_enthalpy.item()
        }

    def train(self, adam_epochs=1200, lbfgs_epochs=80, lr=1e-3, log_interval=200):
        print(f"\n--- Starting 6-Subdomain XPINN Training ---")
        print(f"Adam Epochs: {adam_epochs}, L-BFGS Epochs: {lbfgs_epochs}, LR: {lr}")
        start_time = time.time()
        
        # Phase 1: Adam Optimizer
        optimizer_adam = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer_adam, T_max=adam_epochs, eta_min=1e-4)
        
        loss_history = []
        for epoch in range(1, adam_epochs + 1):
            optimizer_adam.zero_grad()
            loss, details = self.compute_loss()
            loss.backward()
            optimizer_adam.step()
            scheduler.step()
            
            loss_history.append(loss.item())
            if epoch % log_interval == 0 or epoch == 1:
                print(f"Adam Step {epoch:4d} | Total: {loss.item():.4e} | PDE: {details['pde']:.3e} | BC: {details['bc']:.3e} | CHT: {details['cht_int']:.3e} | XPINN: {details['xpinn_int']:.3e}")
                
        # Phase 2: L-BFGS Fine-Tuning
        if lbfgs_epochs > 0:
            print("--- Starting L-BFGS Fine-Tuning ---")
            optimizer_lbfgs = optim.LBFGS(
                self.model.parameters(),
                max_iter=lbfgs_epochs,
                line_search_fn="strong_wolfe",
                tolerance_grad=1e-7,
                tolerance_change=1e-9
            )
            
            def closure():
                optimizer_lbfgs.zero_grad()
                loss, _ = self.compute_loss()
                loss.backward()
                return loss
                
            optimizer_lbfgs.step(closure)
            final_loss, final_details = self.compute_loss()
            print(f"L-BFGS Complete | Final Loss: {final_loss.item():.4e}")
            
        elapsed = time.time() - start_time
        print(f"--- Training Finished in {elapsed:.2f} seconds ---\n")
        return loss_history, elapsed

    def evaluate_interfaces(self, x_samples=200):
        """Evaluate temperature and Fourier flux on each side of both interfaces."""
        g = self.cfg["geometry"]
        fluid = self.cfg["physics"]["fluid"]
        solid = self.solid_pde
        x = np.linspace(g["x_min"], g["x_max"], x_samples)
        left = x <= g["x_split"]
        traces = {"interface_x": x}
        for side, y, fl, fr, k_f in (
            ("top", g["y_s_max"], self.model.net_f1_L, self.model.net_f1_R, fluid["kappa_f1"]),
            ("bottom", g["y_s_min"], self.model.net_f2_L, self.model.net_f2_R, fluid["kappa_f2"]),
        ):
            values = np.empty((4, x_samples))
            for mask, fluid_net, solid_net in (
                (left, fl, self.model.net_s_L),
                (~left, fr, self.model.net_s_R),
            ):
                pts = torch.tensor(
                    np.column_stack((x[mask], np.full(mask.sum(), y))),
                    dtype=torch.float32, device=self.device, requires_grad=True,
                )
                T_f = fluid_net(pts)[:, 3:4]
                T_s = solid_net(pts)[:, 0:1]
                k_s = kappa_solid_torch(
                    pts[:, 1:2], solid.kappa_alloy, solid.kappa_tbc, solid.y_trans, solid.delta,
                )
                q_f = -k_f * grad_tensor(T_f, pts)[:, 1:2]
                q_s = -k_s * grad_tensor(T_s, pts)[:, 1:2]
                values[:, mask] = torch.cat((T_f, T_s, q_f, q_s), dim=1).detach().cpu().numpy().T
            for label, values_at_interface in zip(("T_f", "T_s", "q_f", "q_s"), values):
                traces[f"{side}_{label}"] = values_at_interface
        return traces

    def evaluate_against_ground_truth(self, gt_path=PROJECT / "data/reference_cht_corrected.npz"):
        """Evaluate each network pair on the reference grid and its interface traces."""
        with np.load(gt_path) as archive:
            data = dict(archive)
        x = data["x"]
        x_split = self.cfg["geometry"]["x_split"]
        self.model.eval()
        metrics = {}

        for region in ("f1", "f2", "s"):
            directions = ("T", "dx", "dy") if region == "s" else ("u", "v", "p", "T")
            y = data[f"y_{region}"]
            grid_x, grid_y = np.meshgrid(x, y)
            coords = np.column_stack((grid_x.ravel(), grid_y.ravel()))
            left = coords[:, 0] <= x_split
            prediction = np.empty((len(coords), len(directions)))
            for mask, suffix in ((left, "L"), (~left, "R")):
                net = getattr(self.model, f"net_{region}_{suffix}")
                points = torch.tensor(coords[mask], dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    prediction[mask] = net(points).cpu().numpy()
            for field, values in zip(directions, prediction.T):
                metrics[f"{field}_{region}_pred"] = values.reshape(grid_x.shape)

        metrics["T_global_pred"] = np.concatenate([
            metrics["T_f2_pred"][:-1], metrics["T_s_pred"][:-1], metrics["T_f1_pred"],
        ])
        for label, field in {
            "u1": "u_f1", "u2": "u_f2", "T1": "T_f1", "T2": "T_f2",
            "Ts": "T_s", "Tglob": "T_global",
        }.items():
            reference = data[field]
            error = np.linalg.norm(metrics[f"{field}_pred"] - reference)
            metrics[f"err_{label}"] = error / (np.linalg.norm(reference) + 1e-12)
            print(f"  {field}: relative L2 = {metrics[f'err_{label}']:.2%}")

        # Compute plane-strain stress entirely from the predicted displacement and temperature.
        grid_x, grid_y = np.meshgrid(x, data["y_s"])
        coords = np.column_stack((grid_x.ravel(), grid_y.ravel()))
        left = coords[:, 0] <= x_split
        stress = np.empty(len(coords))
        material = self.solid_pde
        for mask, net in ((left, self.model.net_s_L), (~left, self.model.net_s_R)):
            points = torch.tensor(
                coords[mask], dtype=torch.float32, device=self.device, requires_grad=True,
            )
            output = net(points)
            sxx, syy, sxy = material.compute_stress(points, output)
            thermal = material.beta * (output[:, 0:1] - material.T_ref)
            strain_trace = (sxx + syy + 2 * thermal) / (2 * (material.lam + material.mu))
            szz = material.lam * strain_trace - thermal
            vm = torch.sqrt(((sxx - syy)**2 + (syy - szz)**2 + (szz - sxx)**2) / 2 + 3 * sxy**2)
            stress[mask] = vm.detach().cpu().numpy().ravel()
        metrics["sigma_vm_pred"] = stress.reshape(grid_x.shape)
        metrics.update(self.evaluate_interfaces())
        return metrics
