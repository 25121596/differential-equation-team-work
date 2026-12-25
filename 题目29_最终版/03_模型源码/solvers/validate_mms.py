"""
Method of Manufactured Solutions (MMS) Unit Tests
Problem 29: Fluid-Solid-Thermal Multiphysics
Checks selected PyTorch PDE and interface operators against analytical fields.
"""

import torch
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.physics_losses import (
    FluidPDEResidual,
    SolidPDEResidual,
    InterfaceCouplingLoss,
)


def exact_conductivity(y):
    """Analytical kappa and kappa_y for the default material parameters."""
    transition = torch.sigmoid(2.0 * (y - 0.35) / 0.03)
    return 2.0 - 1.8 * transition, -120.0 * transition * (1.0 - transition)


def test_fluid_pde_mms():
    print("=" * 60)
    print("MMS Test 1: Fluid Navier-Stokes & Energy Residuals")
    print("=" * 60)
    
    torch.manual_seed(42)
    device = torch.device("cpu")
    
    # Use float64 for exact precision verification
    coords = torch.rand(200, 2, dtype=torch.float64, requires_grad=True, device=device)
    coords = coords * torch.tensor([4.0, 1.0], dtype=torch.float64) + torch.tensor([0.0, 0.5], dtype=torch.float64)
    x = coords[:, 0:1]
    y = coords[:, 1:2]
    
    Re = 50.0
    Pe = 35.5
    fluid_pde = FluidPDEResidual(Re=Re, Pe=Pe)
    
    # Manufactured exact functions
    # u = sin(x)*cos(y), v = -cos(x)*sin(y) (div-free)
    # p = sin(x)*sin(y), T = cos(x)*sin(y)
    u_star = torch.sin(x) * torch.cos(y)
    v_star = -torch.cos(x) * torch.sin(y)
    p_star = torch.sin(x) * torch.sin(y)
    T_star = torch.cos(x) * torch.sin(y)
    
    preds = torch.cat([u_star, v_star, p_star, T_star], dim=1)
    
    # Exact analytical sources
    src_cont = torch.zeros_like(x)
    src_u = torch.sin(x) * torch.cos(x) + torch.cos(x) * torch.sin(y) - (1.0 / Re) * (-2.0 * torch.sin(x) * torch.cos(y))
    src_v = torch.sin(y) * torch.cos(y) + torch.sin(x) * torch.cos(y) - (1.0 / Re) * (2.0 * torch.cos(x) * torch.sin(y))
    src_T = -torch.sin(y) * torch.cos(y) - (1.0 / Pe) * (-2.0 * torch.cos(x) * torch.sin(y))
    
    # Evaluate residuals with autograd
    res_cont, res_u, res_v, res_T = fluid_pde(coords, preds, src_u=src_u, src_v=src_v, src_p=src_cont, src_T=src_T)
    
    err_cont = torch.max(torch.abs(res_cont)).item()
    err_u = torch.max(torch.abs(res_u)).item()
    err_v = torch.max(torch.abs(res_v)).item()
    err_T = torch.max(torch.abs(res_T)).item()
    
    print(f"  Max error Continuity  : {err_cont:.2e}")
    print(f"  Max error X-Momentum  : {err_u:.2e}")
    print(f"  Max error Y-Momentum  : {err_v:.2e}")
    print(f"  Max error Energy      : {err_T:.2e}")
    
    tol = 1e-12
    assert err_cont < tol, f"Fluid continuity error too large: {err_cont}"
    assert err_u < tol, f"Fluid u-momentum error too large: {err_u}"
    assert err_v < tol, f"Fluid v-momentum error too large: {err_v}"
    assert err_T < tol, f"Fluid energy error too large: {err_T}"
    print(">>> PASS: All Fluid PDE operators validated successfully!\n")

def test_solid_pde_mms():
    print("=" * 60)
    print("MMS Test 2: Solid Conduction & Thermal Elasticity Residuals")
    print("=" * 60)
    
    torch.manual_seed(42)
    device = torch.device("cpu")
    coords = torch.rand(200, 2, dtype=torch.float64, requires_grad=True, device=device)
    coords = coords * torch.tensor([4.0, 0.5], dtype=torch.float64)
    x = coords[:, 0:1]
    y = coords[:, 1:2]
    
    lam = 1.0
    mu = 1.0
    beta = 1.0
    T_ref = 0.0
    solid_pde = SolidPDEResidual(lambda_e=lam, mu_e=mu, beta=beta, T_ref=T_ref)
    
    # Manufactured exact functions
    # T = sin(x)*cos(y)
    # dx = cos(x)*cos(y), dy = sin(x)*cos(y). This exercises volumetric
    # and shear strains as well as the mixed derivatives.
    T_star = torch.sin(x) * torch.cos(y)
    dx_star = torch.cos(x) * torch.cos(y)
    dy_star = torch.sin(x) * torch.cos(y)
    
    preds = torch.cat([T_star, dx_star, dy_star], dim=1)
    
    # Exact analytical sources
    # Conduction: kappa * (-2*sin(x)*cos(y)) + kappa' * (-sin(x)*sin(y))
    kappa, kappa_y = exact_conductivity(y)
    src_T = kappa * (-2.0 * torch.sin(x) * torch.cos(y)) + kappa_y * (-torch.sin(x) * torch.sin(y))
    
    # Substitution into the analytical Navier-Cauchy equations.
    src_dx = -(lam + 3.0 * mu + beta) * torch.cos(x) * torch.cos(y)
    src_dx -= (lam + mu) * torch.cos(x) * torch.sin(y)
    src_dy = -(lam + 3.0 * mu) * torch.sin(x) * torch.cos(y)
    src_dy += (lam + mu + beta) * torch.sin(x) * torch.sin(y)
    
    res_T, res_dx, res_dy = solid_pde(coords, preds, src_T=src_T, src_dx=src_dx, src_dy=src_dy)
    
    err_T = torch.max(torch.abs(res_T)).item()
    err_dx = torch.max(torch.abs(res_dx)).item()
    err_dy = torch.max(torch.abs(res_dy)).item()
    
    print(f"  Max error Conduction  : {err_T:.2e}")
    print(f"  Max error X-Elastic   : {err_dx:.2e}")
    print(f"  Max error Y-Elastic   : {err_dy:.2e}")
    
    tol = 1e-12
    assert err_T < tol, f"Solid conduction error too large: {err_T}"
    assert err_dx < tol, f"Solid x-elastic error too large: {err_dx}"
    assert err_dy < tol, f"Solid y-elastic error too large: {err_dy}"
    print(">>> PASS: All Solid PDE operators validated successfully!\n")

def test_interface_conditions_mms():
    print("=" * 60)
    print("MMS Test 3: Fluid-Solid Interface Coupling Operators")
    print("=" * 60)
    
    solid_pde = SolidPDEResidual()
    Cp = 0.1
    lam, mu, beta, T_ref = solid_pde.lam, solid_pde.mu, solid_pde.beta, solid_pde.T_ref
    sample_x = torch.linspace(0.0, 4.0, 100, dtype=torch.float64)[:, None]
    for y_int, kappa_f in ((0.5, 1.0), (0.0, 1.3)):
        coords = torch.cat([sample_x, torch.full_like(sample_x, y_int)], dim=1).requires_grad_()
        x = coords[:, 0:1]
        offset_y = coords[:, 1:2] - y_int
        coupling = InterfaceCouplingLoss(kappa_f=kappa_f, solid_res_eval=solid_pde, Cp=Cp)

        T_int = torch.cos(x)
        p_f = 1.2 + 0.2 * torch.sin(x)
        kappa_s_value, _ = exact_conductivity(torch.tensor(y_int, dtype=torch.float64))
        alpha_s = 1.2
        T_s = T_int + alpha_s * offset_y
        T_f = T_int + alpha_s * kappa_s_value / kappa_f * offset_y

        # At the interface these fields give sigma_xy=0 and sigma_yy=-Cp*p_f,
        # with nonzero pressure to exercise the sign of the load term.
        dx = offset_y**2 * torch.sin(x)
        dy = offset_y * (beta * (T_int - T_ref) - Cp * p_f) / (lam + 2.0 * mu)
        u_f = offset_y * torch.sin(x)
        v_f = offset_y**2 * torch.cos(x)
        fluid_preds = torch.cat([u_f, v_f, p_f, T_f], dim=1)
        solid_preds = torch.cat([T_s, dx, dy], dim=1)

        losses = coupling(coords, fluid_preds, solid_preds)
        for name, loss in losses.items():
            rms = torch.sqrt(loss).item()
            print(f"  y={y_int:.1f} {name:<22}: RMS residual {rms:.2e}")
            assert rms < 1e-12, f"{name} failed at y={y_int}: {rms}"
    print(">>> PASS: Five interface conditions checked at both interfaces.\n")

if __name__ == "__main__":
    test_fluid_pde_mms()
    test_solid_pde_mms()
    test_interface_conditions_mms()
    print("=" * 60)
    print("ALL MANUFACTURED-SOLUTION CHECKS PASSED")
    print("=" * 60)
