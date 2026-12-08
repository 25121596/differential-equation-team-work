"""
Experiment 1: Global PINN baseline with shared fluid and global solid networks.
Problem 29: Fluid-Solid-Thermal Multiphysics
Author: Computational Engineering Team
"""

import argparse
from pathlib import Path
import sys
import time
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.networks import FourierMLP
from models.physics_losses import (
    FluidPDEResidual,
    SolidPDEResidual,
    InterfaceCouplingLoss,
    grad_tensor
)

class BaselinePINNModel(nn.Module):
    """
    Global PINN without spatial subdomain decomposition:
      - net_fluid: Global fluid model for both channels [x, y] -> [u, v, p, T]
      - net_solid: Global solid model [x, y] -> [T, dx, dy]
    """
    def __init__(self, hidden_dim=64, fourier_dim=32, fourier_scale=0.1):
        super().__init__()
        layers = [hidden_dim, hidden_dim, hidden_dim, hidden_dim]
        # Fluid network: 2 inputs -> 4 outputs (u, v, p, T)
        self.net_fluid = FourierMLP(in_dim=2, out_dim=4, hidden_layers=layers,
                                    fourier_dim=fourier_dim, fourier_scale=fourier_scale)
        # Solid network: 2 inputs -> 3 outputs (T, dx, dy)
        self.net_solid = FourierMLP(in_dim=2, out_dim=3, hidden_layers=layers,
                                    fourier_dim=fourier_dim, fourier_scale=fourier_scale)

def run_baseline_training(epochs=1200, lr=1e-3, seed=2026, threads=1,
                          reference=None, output=None):
    print("=" * 60)
    print("Experiment 1: Global PINN Baseline (shared fluid + global solid)")
    print("=" * 60)
    
    with (PROJECT_ROOT / "configs" / "default_config.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    reference = Path(reference) if reference is not None else PROJECT_ROOT / "data" / "reference_cht_corrected.npz"
    output = Path(output) if output is not None else PROJECT_ROOT / "outputs" / "baseline_rerun.npz"
    torch.set_num_threads(threads)
    torch.manual_seed(seed)

    device = torch.device("cpu")
    model = BaselinePINNModel().to(device)

    fluid_cfg, solid_cfg = cfg["physics"]["fluid"], cfg["physics"]["solid"]
    hot_pde = FluidPDEResidual(Re=fluid_cfg["Re_1"], Pe=fluid_cfg["Pe_1"])
    cold_pde = FluidPDEResidual(Re=fluid_cfg["Re_2"], Pe=fluid_cfg["Pe_2"])
    solid_pde = SolidPDEResidual(
        kappa_alloy=solid_cfg["kappa_alloy"], kappa_tbc=solid_cfg["kappa_tbc"],
        y_trans=solid_cfg["y_transition"], delta=solid_cfg["delta_transition"],
        lambda_e=solid_cfg["lambda_e"], mu_e=solid_cfg["mu_e"],
        beta=solid_cfg["beta"], T_ref=solid_cfg["T_ref"],
    )
    coupling_hot = InterfaceCouplingLoss(
        kappa_f=fluid_cfg["kappa_f1"], solid_res_eval=solid_pde, Cp=solid_cfg["Cp"]
    )
    coupling_cold = InterfaceCouplingLoss(
        kappa_f=fluid_cfg["kappa_f2"], solid_res_eval=solid_pde, Cp=solid_cfg["Cp"]
    )
    
    # Generate collocation points
    def make_grid(x0, x1, y0, y1, nx, ny):
        gx = torch.linspace(x0, x1, nx)
        gy = torch.linspace(y0, y1, ny)
        X, Y = torch.meshgrid(gx, gy, indexing='ij')
        pts = torch.stack([X.flatten(), Y.flatten()], dim=-1)
        pts.requires_grad = True
        return pts.to(device)
        
    pts_f1 = make_grid(0.05, 3.95, 0.55, 1.45, 24, 16)
    pts_s  = make_grid(0.05, 3.95, 0.05, 0.45, 24, 12)
    pts_f2 = make_grid(0.05, 3.95, -0.95, -0.05, 24, 16)
    
    # Boundaries
    y_f1 = torch.linspace(0.5, 1.5, 25)[:, None]
    bc_inlet_f1 = torch.cat([torch.zeros_like(y_f1), y_f1], dim=1).requires_grad_(True).to(device)
    u_inlet_prof = 6.0 * ((y_f1 - 0.5) / 1.0) * (1.0 - (y_f1 - 0.5) / 1.0)
    
    bc_outlet_f1 = torch.cat([torch.ones_like(y_f1) * 4.0, y_f1], dim=1).requires_grad_(True).to(device)
    
    x_span = torch.linspace(0.0, 4.0, 30)[:, None]
    bc_top_wall = torch.cat([x_span, torch.ones_like(x_span) * 1.5], dim=1).requires_grad_(True).to(device)
    bc_bot_wall = torch.cat([x_span, torch.ones_like(x_span) * (-1.0)], dim=1).requires_grad_(True).to(device)
    
    y_f2 = torch.linspace(-1.0, 0.0, 25)[:, None]
    bc_inlet_f2 = torch.cat([torch.ones_like(y_f2) * 4.0, y_f2], dim=1).requires_grad_(True).to(device)
    u_inlet_prof2 = -6.0 * ((y_f2 - (-1.0)) / 1.0) * (1.0 - (y_f2 - (-1.0)) / 1.0)
    bc_outlet_f2 = torch.cat([torch.zeros_like(y_f2), y_f2], dim=1).requires_grad_(True).to(device)
    
    # Solid boundaries
    y_s = torch.linspace(0.0, 0.5, 20)[:, None]
    bc_s_left = torch.cat([torch.zeros_like(y_s), y_s], dim=1).requires_grad_(True).to(device)
    bc_s_right = torch.cat([torch.ones_like(y_s) * 4.0, y_s], dim=1).requires_grad_(True).to(device)
    
    # Interfaces
    int_top = torch.cat([x_span, torch.ones_like(x_span) * 0.5], dim=1).requires_grad_(True).to(device)
    int_bot = torch.cat([x_span, torch.zeros_like(x_span)], dim=1).requires_grad_(True).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_history = []

    def outflow_loss(coords, prediction):
        u, v, p, temperature = torch.split(prediction, 1, dim=1)
        slopes = [grad_tensor(field, coords)[:, 0:1] for field in (u, v, temperature)]
        return torch.mean(p.square() + sum(slope.square() for slope in slopes))

    def adiabatic_wall_loss(coords, prediction):
        dT_dy = grad_tensor(prediction[:, 3:4], coords)[:, 1:2]
        return prediction[:, :2].square().mean() + dT_dy.square().mean()
    
    start_time = time.time()
    for ep in range(1, epochs + 1):
        optimizer.zero_grad()
        
        # PDE Residuals
        p_f1 = model.net_fluid(pts_f1)
        rc1, ru1, rv1, rT1 = hot_pde(pts_f1, p_f1)
        
        p_f2 = model.net_fluid(pts_f2)
        rc2, ru2, rv2, rT2 = cold_pde(pts_f2, p_f2)
        
        p_s = model.net_solid(pts_s)
        rTs, rdx, rdy = solid_pde(pts_s, p_s)
        
        loss_pde = torch.mean(rc1**2 + ru1**2 + rv1**2 + rT1**2) + \
                   torch.mean(rc2**2 + ru2**2 + rv2**2 + rT2**2) + \
                   torch.mean(rTs**2 + rdx**2 + rdy**2)
                   
        # Boundary Losses
        pred_inf1 = model.net_fluid(bc_inlet_f1)
        loss_bc_in1 = torch.mean((pred_inf1[:, 0:1] - u_inlet_prof)**2 + pred_inf1[:, 1:2]**2 + (pred_inf1[:, 3:4] - 1.0)**2)
        
        pred_outf1 = model.net_fluid(bc_outlet_f1)
        loss_bc_out1 = outflow_loss(bc_outlet_f1, pred_outf1)
        
        pred_top = model.net_fluid(bc_top_wall)
        loss_bc_top = adiabatic_wall_loss(bc_top_wall, pred_top)
        
        pred_inf2 = model.net_fluid(bc_inlet_f2)
        loss_bc_in2 = torch.mean((pred_inf2[:, 0:1] - u_inlet_prof2)**2 + pred_inf2[:, 1:2]**2 + pred_inf2[:, 3:4]**2)
        
        pred_outf2 = model.net_fluid(bc_outlet_f2)
        loss_bc_out2 = outflow_loss(bc_outlet_f2, pred_outf2)
        
        pred_bot = model.net_fluid(bc_bot_wall)
        loss_bc_bot = adiabatic_wall_loss(bc_bot_wall, pred_bot)
        
        pred_sleft = model.net_solid(bc_s_left)
        dT_sleft_dx = grad_tensor(pred_sleft[:, 0:1], bc_s_left)[:, 0:1]
        loss_bc_sleft = pred_sleft[:, 1:3].square().mean() + dT_sleft_dx.square().mean()
        
        pred_sright = model.net_solid(bc_s_right)
        sxx, _, sxy = solid_pde.compute_stress(bc_s_right, pred_sright)
        dT_sright_dx = grad_tensor(pred_sright[:, 0:1], bc_s_right)[:, 0:1]
        loss_bc_sright = torch.mean(sxx**2 + sxy**2 + dT_sright_dx**2)
        
        total_bc = (
            40.0 * (loss_bc_in1 + loss_bc_in2) +
            25.0 * (loss_bc_top + loss_bc_bot) +
            10.0 * (loss_bc_out1 + loss_bc_out2) +
            20.0 * (loss_bc_sleft + loss_bc_sright)
        )
                    
        # Interfaces
        p_int_top_f = model.net_fluid(int_top)
        p_int_top_s = model.net_solid(int_top)
        c_top = coupling_hot(int_top, p_int_top_f, p_int_top_s)
        
        p_int_bot_f = model.net_fluid(int_bot)
        p_int_bot_s = model.net_solid(int_bot)
        c_bot = coupling_cold(int_bot, p_int_bot_f, p_int_bot_s)
        
        total_int = sum(c_top.values()) + sum(c_bot.values())
        
        loss = loss_pde + total_bc + 25.0 * total_int
        loss.backward()
        optimizer.step()
        
        loss_history.append(loss.item())
        if ep % 200 == 0 or ep == 1:
            print(f"Baseline Adam Step {ep:4d} | Total Loss: {loss.item():.4e} | PDE: {loss_pde.item():.3e} | BC: {total_bc.item():.3e} | CHT: {total_int.item():.3e}")
            
    wall_time = time.time() - start_time
    print(f"Baseline PINN training finished in {wall_time:.2f} s")
    
    # Evaluate against ground truth
    with np.load(reference) as gt:
        x, y_f1, y_s = gt["x"], gt["y_f1"], gt["y_s"]
        u_f1_ref, T_f1_ref, T_s_ref = gt["u_f1"], gt["T_f1"], gt["T_s"]
    
    model.eval()
    with torch.no_grad():
        X1, Y1 = np.meshgrid(x, y_f1)
        pts1 = torch.tensor(np.stack([X1.flatten(), Y1.flatten()], axis=-1), dtype=torch.float32)
        pred_f1 = model.net_fluid(pts1).numpy()
        u_pred = pred_f1[:, 0].reshape(len(y_f1), len(x))
        T_f1_pred = pred_f1[:, 3].reshape(len(y_f1), len(x))
        
        Xs, Ys = np.meshgrid(x, y_s)
        pts_s = torch.tensor(np.stack([Xs.flatten(), Ys.flatten()], axis=-1), dtype=torch.float32)
        pred_s = model.net_solid(pts_s).numpy()
        T_s_pred = pred_s[:, 0].reshape(len(y_s), len(x))
        
    def rel_l2(pred, target):
        return np.linalg.norm(pred - target) / (np.linalg.norm(target) + 1e-12)
        
    err_u = rel_l2(u_pred, u_f1_ref)
    err_T1 = rel_l2(T_f1_pred, T_f1_ref)
    err_Ts = rel_l2(T_s_pred, T_s_ref)
    
    print("\n--- Baseline PINN Final Metrics ---")
    print(f"  Fluid Velocity u Rel L2 Error : {err_u * 100:.2f}%")
    print(f"  Fluid 1 Temp T   Rel L2 Error : {err_T1 * 100:.2f}%")
    print(f"  Solid Temp T_s   Rel L2 Error : {err_Ts * 100:.2f}%")
    print(f"  Wall Time                     : {wall_time:.2f} s")
    
    # Save results
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        loss_history=np.array(loss_history),
        wall_time=wall_time,
        err_u=err_u, err_T1=err_T1, err_Ts=err_Ts,
        u_pred=u_pred, T_f1_pred=T_f1_pred, T_s_pred=T_s_pred,
        seed=seed, torch_threads=threads, adam_epochs=epochs, lr=lr, reference_name=reference.name,
    )
    print(f"Saved baseline to {output}")
    return {
        "err_u": err_u, "err_T1": err_T1, "err_Ts": err_Ts,
        "wall_time": wall_time, "loss_history": loss_history
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    if min(arguments.epochs, arguments.threads) < 1:
        parser.error("epochs and threads must be positive")
    run_baseline_training(
        epochs=arguments.epochs, seed=arguments.seed, threads=arguments.threads,
        reference=arguments.reference, output=arguments.output,
    )
