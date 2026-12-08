"""
Physics Losses and PDE Residual Operators
Problem 29: Fluid-Solid-Thermal Multiphysics PINN / XPINN
Author: Computational Engineering Team
"""

import torch
import torch.nn as nn

def grad_tensor(y, x):
    """Compute gradient dy/dx where x is a multi-dimensional tensor requiring grad."""
    return torch.autograd.grad(
        y, x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

def kappa_solid_torch(y, kappa_alloy=2.0, kappa_tbc=0.2, y_trans=0.35, delta=0.03):
    """PyTorch differentiable formulation of TBC thermal conductivity."""
    return kappa_alloy + 0.5 * (kappa_tbc - kappa_alloy) * (1.0 + torch.tanh((y - y_trans) / delta))

def kappa_solid_dy_torch(y, kappa_alloy=2.0, kappa_tbc=0.2, y_trans=0.35, delta=0.03):
    """Analytical derivative of TBC thermal conductivity w.r.t y."""
    sech = 1.0 / torch.cosh((y - y_trans) / delta)
    return 0.5 * (kappa_tbc - kappa_alloy) * (sech ** 2) / delta

class FluidPDEResidual:
    """
    Computes steady incompressible Navier-Stokes and Energy equation residuals.
    Unknowns: u, v, p, T
    """
    def __init__(self, Re=50.0, Pe=35.5):
        self.Re = Re
        self.Pe = Pe

    def __call__(self, coords, preds, src_u=0.0, src_v=0.0, src_p=0.0, src_T=0.0):
        """
        coords: Tensor of shape (N, 2), requiring grad, [x, y]
        preds: Tensor of shape (N, 4), [u, v, p, T]
        """
        u = preds[:, 0:1]
        v = preds[:, 1:2]
        p = preds[:, 2:3]
        T = preds[:, 3:4]
        
        # Gradients w.r.t. coords [x, y]
        g_u = grad_tensor(u, coords)
        u_x = g_u[:, 0:1]
        u_y = g_u[:, 1:2]
        
        g_v = grad_tensor(v, coords)
        v_x = g_v[:, 0:1]
        v_y = g_v[:, 1:2]
        
        g_p = grad_tensor(p, coords)
        p_x = g_p[:, 0:1]
        p_y = g_p[:, 1:2]
        
        g_T = grad_tensor(T, coords)
        T_x = g_T[:, 0:1]
        T_y = g_T[:, 1:2]
        
        # Second derivatives (Laplacians)
        g_ux = grad_tensor(u_x, coords)
        u_xx = g_ux[:, 0:1]
        g_uy = grad_tensor(u_y, coords)
        u_yy = g_uy[:, 1:2]
        
        g_vx = grad_tensor(v_x, coords)
        v_xx = g_vx[:, 0:1]
        g_vy = grad_tensor(v_y, coords)
        v_yy = g_vy[:, 1:2]
        
        g_Tx = grad_tensor(T_x, coords)
        T_xx = g_Tx[:, 0:1]
        g_Ty = grad_tensor(T_y, coords)
        T_yy = g_Ty[:, 1:2]
        
        # 1. Continuity residual: u_x + v_y = 0
        res_cont = u_x + v_y - src_p
        
        # 2. X-Momentum residual: u*u_x + v*u_y + p_x - (1/Re)*(u_xx + u_yy) = 0
        res_u = u * u_x + v * u_y + p_x - (1.0 / self.Re) * (u_xx + u_yy) - src_u
        
        # 3. Y-Momentum residual: u*v_x + v*v_y + p_y - (1/Re)*(v_xx + v_yy) = 0
        res_v = u * v_x + v * v_y + p_y - (1.0 / self.Re) * (v_xx + v_yy) - src_v
        
        # 4. Energy residual: u*T_x + v*T_y - (1/Pe)*(T_xx + T_yy) = 0
        res_T = u * T_x + v * T_y - (1.0 / self.Pe) * (T_xx + T_yy) - src_T
        
        return res_cont, res_u, res_v, res_T

class SolidPDEResidual:
    """
    Computes Solid Domain residuals:
    - Variable-conductivity steady heat conduction: div(kappa_s(y) * grad T_s) = 0
    - 2D Navier-Cauchy Plane Strain Linear Thermal Elasticity
    Unknowns: T_s, d_x, d_y
    """
    def __init__(self, kappa_alloy=2.0, kappa_tbc=0.2, y_trans=0.35, delta=0.03,
                 lambda_e=1.0, mu_e=1.0, beta=1.0, T_ref=0.0):
        self.kappa_alloy = kappa_alloy
        self.kappa_tbc = kappa_tbc
        self.y_trans = y_trans
        self.delta = delta
        self.lam = lambda_e
        self.mu = mu_e
        self.beta = beta
        self.T_ref = T_ref

    def compute_stress(self, coords, preds):
        """
        preds: [T_s, dx, dy]
        Returns: sigma_xx, sigma_yy, sigma_xy
        """
        T_s = preds[:, 0:1]
        dx = preds[:, 1:2]
        dy = preds[:, 2:3]
        
        g_dx = grad_tensor(dx, coords)
        dx_x = g_dx[:, 0:1]
        dx_y = g_dx[:, 1:2]
        
        g_dy = grad_tensor(dy, coords)
        dy_x = g_dy[:, 0:1]
        dy_y = g_dy[:, 1:2]
        
        theta = self.beta * (T_s - self.T_ref)
        sigma_xx = (self.lam + 2.0 * self.mu) * dx_x + self.lam * dy_y - theta
        sigma_yy = self.lam * dx_x + (self.lam + 2.0 * self.mu) * dy_y - theta
        sigma_xy = self.mu * (dx_y + dy_x)
        return sigma_xx, sigma_yy, sigma_xy

    def __call__(self, coords, preds, src_T=0.0, src_dx=0.0, src_dy=0.0):
        """
        coords: Tensor (N, 2), [x, y]
        preds: Tensor (N, 3), [T_s, dx, dy]
        """
        y = coords[:, 1:2]
        T_s = preds[:, 0:1]
        
        # 1. Thermal conduction: div(kappa(y) grad T) = kappa * lap(T) + kappa' * T_y
        kappa = kappa_solid_torch(y, self.kappa_alloy, self.kappa_tbc, self.y_trans, self.delta)
        kappa_y = kappa_solid_dy_torch(y, self.kappa_alloy, self.kappa_tbc, self.y_trans, self.delta)
        
        g_T = grad_tensor(T_s, coords)
        T_x = g_T[:, 0:1]
        T_y = g_T[:, 1:2]
        
        g_Tx = grad_tensor(T_x, coords)
        T_xx = g_Tx[:, 0:1]
        g_Ty = grad_tensor(T_y, coords)
        T_yy = g_Ty[:, 1:2]
        
        res_T = kappa * (T_xx + T_yy) + kappa_y * T_y - src_T
        
        # 2. Thermal elasticity equilibrium equations:
        # div(sigma) + body_force = 0
        sigma_xx, sigma_yy, sigma_xy = self.compute_stress(coords, preds)
        
        g_sxx = grad_tensor(sigma_xx, coords)
        s_xx_x = g_sxx[:, 0:1]
        
        g_syy = grad_tensor(sigma_yy, coords)
        s_yy_y = g_syy[:, 1:2]
        
        g_sxy = grad_tensor(sigma_xy, coords)
        s_xy_x = g_sxy[:, 0:1]
        s_xy_y = g_sxy[:, 1:2]
        
        res_dx = s_xx_x + s_xy_y - src_dx
        res_dy = s_xy_x + s_yy_y - src_dy
        
        return res_T, res_dx, res_dy

class InterfaceCouplingLoss(nn.Module):
    """
    Computes Fluid-Solid-Thermal interface coupling losses at y=0.5 and y=0.0
    1. Velocity no-slip: u_f = 0, v_f = 0
    2. Temperature continuity: T_f = T_s
    3. Heat flux continuity: kappa_f * dT_f/dy = kappa_s(y) * dT_s/dy
    4. Traction continuity: sigma_yy = -Cp * p_f, sigma_xy = 0
    """
    def __init__(self, kappa_f=1.0, solid_res_eval=None, Cp=0.1):
        super().__init__()
        self.kappa_f = kappa_f
        self.solid_res = solid_res_eval
        self.Cp = Cp

    def forward(self, coords_int, fluid_preds, solid_preds):
        """
        coords_int: Tensor (N, 2), requiring grad
        fluid_preds: (N, 4) -> [u_f, v_f, p_f, T_f]
        solid_preds: (N, 3) -> [T_s, dx, dy]
        """
        y = coords_int[:, 1:2]
        
        u_f = fluid_preds[:, 0:1]
        v_f = fluid_preds[:, 1:2]
        p_f = fluid_preds[:, 2:3]
        T_f = fluid_preds[:, 3:4]
        
        T_s = solid_preds[:, 0:1]
        
        # No slip loss
        loss_noslip = torch.mean(u_f**2 + v_f**2)
        
        # Temperature continuity loss
        loss_temp = torch.mean((T_f - T_s)**2)
        
        # Heat flux continuity loss
        g_Tf = grad_tensor(T_f, coords_int)
        T_f_y = g_Tf[:, 1:2]
        
        g_Ts = grad_tensor(T_s, coords_int)
        T_s_y = g_Ts[:, 1:2]
        
        kappa_s = kappa_solid_torch(
            y,
            self.solid_res.kappa_alloy,
            self.solid_res.kappa_tbc,
            self.solid_res.y_trans,
            self.solid_res.delta
        )
        flux_f = self.kappa_f * T_f_y
        flux_s = kappa_s * T_s_y
        loss_flux = torch.mean((flux_f - flux_s)**2)
        
        # Traction continuity loss
        sigma_xx, sigma_yy, sigma_xy = self.solid_res.compute_stress(coords_int, solid_preds)
        loss_traction_normal = torch.mean((sigma_yy - (-self.Cp * p_f))**2)
        loss_traction_shear = torch.mean(sigma_xy**2)
        
        return {
            "loss_noslip": loss_noslip,
            "loss_temp": loss_temp,
            "loss_flux": loss_flux,
            "loss_traction_normal": loss_traction_normal,
            "loss_traction_shear": loss_traction_shear
        }
