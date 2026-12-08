"""
Unit tests for MMS manufactured solutions and PDE residual operators.
Validates machine-precision zero-bug implementation using Python's standard unittest.
"""

import os
import sys
import unittest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.physics_losses import (
    FluidPDEResidual,
    SolidPDEResidual,
    InterfaceCouplingLoss,
    kappa_solid_torch,
    kappa_solid_dy_torch
)
from models.networks import compute_tbc_thermal_coordinate

class TestPhysicsAndMMS(unittest.TestCase):
    def test_fluid_pde_mms_machine_precision(self):
        torch.manual_seed(42)
        coords = torch.rand(150, 2, dtype=torch.float64, requires_grad=True)
        coords = coords * torch.tensor([4.0, 1.0], dtype=torch.float64) + torch.tensor([0.0, 0.5], dtype=torch.float64)
        x = coords[:, 0:1]
        y = coords[:, 1:2]
        
        Re = 50.0
        Pe = 35.5
        fluid_pde = FluidPDEResidual(Re=Re, Pe=Pe)
        
        u_star = torch.sin(x) * torch.cos(y)
        v_star = -torch.cos(x) * torch.sin(y)
        p_star = torch.sin(x) * torch.sin(y)
        T_star = torch.cos(x) * torch.sin(y)
        preds = torch.cat([u_star, v_star, p_star, T_star], dim=1)
        
        src_cont = torch.zeros_like(x)
        src_u = torch.sin(x) * torch.cos(x) + torch.cos(x) * torch.sin(y) - (1.0 / Re) * (-2.0 * torch.sin(x) * torch.cos(y))
        src_v = torch.sin(y) * torch.cos(y) + torch.sin(x) * torch.cos(y) - (1.0 / Re) * (2.0 * torch.cos(x) * torch.sin(y))
        src_T = -torch.sin(y) * torch.cos(y) - (1.0 / Pe) * (-2.0 * torch.cos(x) * torch.sin(y))
        
        res_cont, res_u, res_v, res_T = fluid_pde(coords, preds, src_u=src_u, src_v=src_v, src_p=src_cont, src_T=src_T)
        
        self.assertLess(torch.max(torch.abs(res_cont)).item(), 1e-12)
        self.assertLess(torch.max(torch.abs(res_u)).item(), 1e-12)
        self.assertLess(torch.max(torch.abs(res_v)).item(), 1e-12)
        self.assertLess(torch.max(torch.abs(res_T)).item(), 1e-12)

    def test_solid_pde_mms_machine_precision(self):
        torch.manual_seed(42)
        coords = torch.rand(150, 2, dtype=torch.float64, requires_grad=True)
        coords = coords * torch.tensor([4.0, 0.5], dtype=torch.float64)
        x = coords[:, 0:1]
        y = coords[:, 1:2]
        
        lam = 1.0
        mu = 1.0
        beta = 1.0
        T_ref = 0.0
        solid_pde = SolidPDEResidual(lambda_e=lam, mu_e=mu, beta=beta, T_ref=T_ref)
        
        T_star = torch.sin(x) * torch.cos(y)
        dx_star = torch.sin(x) * torch.sin(y)
        dy_star = torch.cos(x) * torch.cos(y)
        preds = torch.cat([T_star, dx_star, dy_star], dim=1)
        
        kappa = kappa_solid_torch(y)
        kappa_y = kappa_solid_dy_torch(y)
        src_T = kappa * (-2.0 * torch.sin(x) * torch.cos(y)) + kappa_y * (-torch.sin(x) * torch.sin(y))
        src_dx = -2.0 * mu * torch.sin(x) * torch.sin(y) - beta * torch.cos(x) * torch.cos(y)
        src_dy = -2.0 * mu * torch.cos(x) * torch.cos(y) + beta * torch.sin(x) * torch.sin(y)
        
        res_T, res_dx, res_dy = solid_pde(coords, preds, src_T=src_T, src_dx=src_dx, src_dy=src_dy)
        
        self.assertLess(torch.max(torch.abs(res_T)).item(), 1e-12)
        self.assertLess(torch.max(torch.abs(res_dx)).item(), 1e-12)
        self.assertLess(torch.max(torch.abs(res_dy)).item(), 1e-12)

    def test_tbc_coordinate_mathematical_properties(self):
        y = torch.linspace(0.0, 0.5, 100)[:, None].requires_grad_(True)
        xi = compute_tbc_thermal_coordinate(y)
        
        # 1. Boundary values
        self.assertAlmostEqual(xi[0].item(), 0.0, places=5)
        self.assertAlmostEqual(xi[-1].item(), 1.0, places=5)
        
        # 2. Strict monotonicity
        dxi_dy = torch.autograd.grad(xi, y, grad_outputs=torch.ones_like(xi), create_graph=True)[0]
        self.assertTrue(torch.all(dxi_dy > 0.0))
        
        # 3. Heat conduction residual identity: div(kappa * grad xi) == 0
        kappa = kappa_solid_torch(y)
        flux = kappa * dxi_dy
        flux_std = torch.std(flux).item()
        self.assertLess(flux_std, 1e-4)

    def test_tbc_coordinate_extreme_bounds_nan_free(self):
        """Verify that extreme out-of-domain inputs produce finite real values and zero NaNs."""
        for val in [-100.0, -10.0, -1.0, 0.0, 0.25, 0.5, 1.0, 10.0, 100.0]:
            yt = torch.tensor([val], dtype=torch.float32, requires_grad=True)
            xit = compute_tbc_thermal_coordinate(yt)
            gt = torch.autograd.grad(xit, yt)[0]
            self.assertFalse(torch.isnan(xit).item(), f"NaN value at y={val}")
            self.assertFalse(torch.isnan(gt).item(), f"NaN gradient at y={val}")
            self.assertFalse(torch.isinf(xit).item(), f"Inf value at y={val}")
            self.assertFalse(torch.isinf(gt).item(), f"Inf gradient at y={val}")

if __name__ == "__main__":
    unittest.main()
