"""
Ground Truth Numerical Solver (FVM / Finite Difference)
Problem 29: Fluid-Solid-Thermal Multiphysics for Turbine Blade Heat Protection
Author: Computational Engineering Team
"""

import argparse
import os
from pathlib import Path
import yaml
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt

def load_config(config_path=Path(__file__).resolve().parents[1] / "configs/default_config.yaml"):
    if not os.path.exists(config_path):
        # try relative
        config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "default_config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def kappa_solid_func(y, kappa_alloy=2.0, kappa_tbc=0.2, y_trans=0.35, delta=0.03):
    """Smooth functional transition for Thermal Barrier Coating (TBC)"""
    return kappa_alloy + 0.5 * (kappa_tbc - kappa_alloy) * (1.0 + np.tanh((y - y_trans) / delta))

def dkappa_solid_dy(y, kappa_alloy=2.0, kappa_tbc=0.2, y_trans=0.35, delta=0.03):
    """Derivative of conductivity w.r.t y"""
    sech2 = 1.0 / (np.cosh((y - y_trans) / delta) ** 2)
    return 0.5 * (kappa_tbc - kappa_alloy) * sech2 / delta

class FluidChannelSolver:
    """
    2D Incompressible Navier-Stokes Solver using Chorin's Projection Method
    on a structured grid.
    """
    def __init__(self, x_span=(0.0, 4.0), y_span=(0.5, 1.5), nx=80, ny=30,
                 Re=50.0, flow_direction=1): # flow_direction: 1 for left-to-right, -1 for right-to-left
        self.x_min, self.x_max = x_span
        self.y_min, self.y_max = y_span
        self.nx = nx
        self.ny = ny
        self.Re = Re
        self.dir = flow_direction
        
        self.dx = (self.x_max - self.x_min) / (nx - 1)
        self.dy = (self.y_max - self.y_min) / (ny - 1)
        self.x = np.linspace(self.x_min, self.x_max, nx)
        self.y = np.linspace(self.y_min, self.y_max, ny)
        self.X, self.Y = np.meshgrid(self.x, self.y)
        
        # Velocity and pressure fields on cell vertices/nodes
        self.u = np.zeros((ny, nx))
        self.v = np.zeros((ny, nx))
        self.p = np.zeros((ny, nx))
        
        self._init_pressure_poisson()

    def _init_pressure_poisson(self):
        """Pre-factorize 2D Laplace operator for Pressure Poisson equation"""
        nx, ny = self.nx, self.ny
        dx, dy = self.dx, self.dy
        N = nx * ny
        
        A = sp.lil_matrix((N, N))
        
        for j in range(ny):
            for i in range(nx):
                row = j * nx + i
                
                # Check if outlet boundary: Dirichlet p = 0
                if (self.dir == 1 and i == nx - 1) or (self.dir == -1 and i == 0):
                    A[row, row] = 1.0
                else:
                    # 5-point stencil for interior and Neumann boundaries
                    # x-derivatives
                    if i > 0 and i < nx - 1:
                        A[row, row - 1] += 1.0 / (dx**2)
                        A[row, row]     -= 2.0 / (dx**2)
                        A[row, row + 1] += 1.0 / (dx**2)
                    elif i == 0: # Inlet for dir=1 (Neumann dp/dx = 0)
                        A[row, row]     -= 1.0 / dx
                        A[row, row + 1] += 1.0 / dx
                    elif i == nx - 1: # Inlet for dir=-1 (Neumann dp/dx = 0)
                        A[row, row]     -= 1.0 / dx
                        A[row, row - 1] += 1.0 / dx
                        
                    # y-derivatives
                    if j > 0 and j < ny - 1:
                        A[row, row - nx] += 1.0 / (dy**2)
                        A[row, row]      -= 2.0 / (dy**2)
                        A[row, row + nx] += 1.0 / (dy**2)
                    elif j == 0: # Bottom wall (Neumann dp/dy = 0)
                        A[row, row]      -= 1.0 / dy
                        A[row, row + nx] += 1.0 / dy
                    elif j == ny - 1: # Top wall (Neumann dp/dy = 0)
                        A[row, row]      -= 1.0 / dy
                        A[row, row - nx] += 1.0 / dy
                        
        self.poisson_mat = A.tocsc()
        self.poisson_solver = spla.factorized(self.poisson_mat)

    def solve_steady(self, dt=0.002, max_steps=8000, tol=1e-5):
        """Time advance until steady state"""
        nx, ny = self.nx, self.ny
        dx, dy = self.dx, self.dy
        Re = self.Re
        
        # Initialize inlet profile
        # Smooth parabolic-inlet profile or uniform with boundary layer
        # For channel flow, fully developed Poiseuille: u(y) = 4 * U_max * (y-y0)(y1-y) / H^2
        # Average velocity = U_mean = 1.0 -> U_max = 1.5
        H = self.y_max - self.y_min
        y_rel = (self.y - self.y_min) / H
        u_profile = 6.0 * y_rel * (1.0 - y_rel) * self.dir # U_mean = self.dir * 1.0
        
        # Initial condition
        for j in range(ny):
            self.u[j, :] = u_profile[j]
            self.v[j, :] = 0.0
            
        print(f"Solving channel flow (dir={self.dir}, Re={Re}, grid={nx}x{ny})...")
        for step in range(max_steps):
            u_old = self.u.copy()
            v_old = self.v.copy()
            
            # 1. Enforce boundary conditions on u, v
            if self.dir == 1:
                # Inlet at x=0
                self.u[:, 0] = u_profile
                self.v[:, 0] = 0.0
                # Outlet at x=x_max: du/dx = 0, dv/dx = 0
                self.u[:, -1] = self.u[:, -2]
                self.v[:, -1] = self.v[:, -2]
            else:
                # Inlet at x=x_max
                self.u[:, -1] = u_profile
                self.v[:, -1] = 0.0
                # Outlet at x=0: du/dx = 0, dv/dx = 0
                self.u[:, 0] = self.u[:, 1]
                self.v[:, 0] = self.v[:, 1]
                
            # No-slip walls at top and bottom
            self.u[0, :] = 0.0
            self.u[-1, :] = 0.0
            self.v[0, :] = 0.0
            self.v[-1, :] = 0.0
            
            # 2. Predictor step: intermediate velocity u*, v*
            u_star = self.u.copy()
            v_star = self.v.copy()
            
            # Advection terms (upwind)
            # u * du/dx
            dudx = np.zeros_like(self.u)
            dudy = np.zeros_like(self.u)
            dvdx = np.zeros_like(self.v)
            dvdy = np.zeros_like(self.v)
            
            # Central difference for interior
            dudx[:, 1:-1] = (self.u[:, 2:] - self.u[:, :-2]) / (2 * dx)
            dudy[1:-1, :] = (self.u[2:, :] - self.u[:-2, :]) / (2 * dy)
            dvdx[:, 1:-1] = (self.v[:, 2:] - self.v[:, :-2]) / (2 * dx)
            dvdy[1:-1, :] = (self.v[2:, :] - self.v[:-2, :]) / (2 * dy)
            
            # Diffusion terms (Laplacian)
            lap_u = np.zeros_like(self.u)
            lap_v = np.zeros_like(self.v)
            lap_u[1:-1, 1:-1] = ((self.u[1:-1, 2:] - 2*self.u[1:-1, 1:-1] + self.u[1:-1, :-2]) / (dx**2) +
                                 (self.u[2:, 1:-1] - 2*self.u[1:-1, 1:-1] + self.u[:-2, 1:-1]) / (dy**2))
            lap_v[1:-1, 1:-1] = ((self.v[1:-1, 2:] - 2*self.v[1:-1, 1:-1] + self.v[1:-1, :-2]) / (dx**2) +
                                 (self.v[2:, 1:-1] - 2*self.v[1:-1, 1:-1] + self.v[:-2, 1:-1]) / (dy**2))
            
            # Update interior u*, v*
            adv_u = self.u[1:-1, 1:-1] * dudx[1:-1, 1:-1] + self.v[1:-1, 1:-1] * dudy[1:-1, 1:-1]
            adv_v = self.u[1:-1, 1:-1] * dvdx[1:-1, 1:-1] + self.v[1:-1, 1:-1] * dvdy[1:-1, 1:-1]
            
            u_star[1:-1, 1:-1] = self.u[1:-1, 1:-1] + dt * (-adv_u + (1.0 / Re) * lap_u[1:-1, 1:-1])
            v_star[1:-1, 1:-1] = self.v[1:-1, 1:-1] + dt * (-adv_v + (1.0 / Re) * lap_v[1:-1, 1:-1])
            
            # 3. Pressure Poisson RHS: div(u*) / dt
            div_u_star = np.zeros((ny, nx))
            div_u_star[:, 1:-1] += (u_star[:, 2:] - u_star[:, :-2]) / (2 * dx)
            div_u_star[1:-1, :] += (v_star[2:, :] - v_star[:-2, :]) / (2 * dy)
            
            rhs = np.zeros(nx * ny)
            for j in range(ny):
                for i in range(nx):
                    row = j * nx + i
                    if (self.dir == 1 and i == nx - 1) or (self.dir == -1 and i == 0):
                        rhs[row] = 0.0 # p=0 at outlet
                    elif i == 0 or i == nx - 1 or j == 0 or j == ny - 1:
                        rhs[row] = 0.0 # Neumann boundary
                    else:
                        rhs[row] = div_u_star[j, i] / dt
                        
            # Solve pressure
            p_flat = self.poisson_solver(rhs)
            self.p = p_flat.reshape((ny, nx))
            
            # 4. Velocity correction
            dpdx = np.zeros_like(self.p)
            dpdy = np.zeros_like(self.p)
            dpdx[:, 1:-1] = (self.p[:, 2:] - self.p[:, :-2]) / (2 * dx)
            dpdy[1:-1, :] = (self.p[2:, :] - self.p[:-2, :]) / (2 * dy)
            
            self.u[1:-1, 1:-1] = u_star[1:-1, 1:-1] - dt * dpdx[1:-1, 1:-1]
            self.v[1:-1, 1:-1] = v_star[1:-1, 1:-1] - dt * dpdy[1:-1, 1:-1]
            
            # Re-apply boundary conditions
            if self.dir == 1:
                self.u[:, 0] = u_profile
                self.v[:, 0] = 0.0
                self.u[:, -1] = self.u[:, -2]
                self.v[:, -1] = self.v[:, -2]
            else:
                self.u[:, -1] = u_profile
                self.v[:, -1] = 0.0
                self.u[:, 0] = self.u[:, 1]
                self.v[:, 0] = self.v[:, 1]
            self.u[0, :] = 0.0
            self.u[-1, :] = 0.0
            self.v[0, :] = 0.0
            self.v[-1, :] = 0.0
            
            # Check convergence
            diff_u = np.max(np.abs(self.u - u_old)) / dt
            if diff_u < tol and step > 500:
                print(f"Converged at step {step} with du/dt = {diff_u:.2e}")
                break
            if step % 1000 == 0:
                print(f"  Step {step}: max |du/dt| = {diff_u:.2e}")
                
        # Mass conservation check
        q_in = np.trapezoid(self.u[:, 0] if self.dir == 1 else -self.u[:, -1], self.y)
        q_out = np.trapezoid(self.u[:, -1] if self.dir == 1 else -self.u[:, 0], self.y)
        mass_err = abs(q_in - q_out) / abs(q_in) * 100
        print(f"Mass flux: Q_in = {q_in:.5f}, Q_out = {q_out:.5f}, Relative Error = {mass_err:.4f}%")
        return mass_err

class ConjugateHeatTransferSolver:
    """
    Global Coupled Conjugate Heat Transfer (CHT) Solver across:
    - Omega_f1: Hot gas channel (top)
    - Omega_s: Solid blade with TBC (middle)
    - Omega_f2: Cold air channel (bottom)
    Direct sparse linear system solution with natural interface heat flux continuity.
    """
    def __init__(self, cfg, flow_f1, flow_f2):
        self.cfg = cfg
        self.flow_f1 = flow_f1
        self.flow_f2 = flow_f2
        
        self.nx = cfg["fvm_solver"]["nx_f1"]
        self.ny_f1 = cfg["fvm_solver"]["ny_f1"]
        self.ny_s = cfg["fvm_solver"]["ny_s"]
        self.ny_f2 = cfg["fvm_solver"]["ny_f2"]
        
        self.x = np.linspace(cfg["geometry"]["x_min"], cfg["geometry"]["x_max"], self.nx)
        self.y_f2 = np.linspace(cfg["geometry"]["y_f2_min"], cfg["geometry"]["y_f2_max"], self.ny_f2)
        self.y_s = np.linspace(cfg["geometry"]["y_s_min"], cfg["geometry"]["y_s_max"], self.ny_s)
        self.y_f1 = np.linspace(cfg["geometry"]["y_f1_min"], cfg["geometry"]["y_f1_max"], self.ny_f1)
        
        # Continuous global y-coordinate (avoid duplicate interface nodes in global stack)
        # We share the interface nodes: y_f2[-1] == y_s[0] == 0.0, y_s[-1] == y_f1[0] == 0.5
        self.y_global = np.concatenate([self.y_f2[:-1], self.y_s[:-1], self.y_f1])
        self.ny_tot = len(self.y_global)
        
        self.idx_int_f2_s = self.ny_f2 - 1       # y = 0.0
        self.idx_int_s_f1 = self.ny_f2 - 1 + self.ny_s - 1 # y = 0.5
        
        self.Pe_1 = cfg["physics"]["fluid"]["Pe_1"]
        self.Pe_2 = cfg["physics"]["fluid"]["Pe_2"]
        self.kappa_f1 = cfg["physics"]["fluid"]["kappa_f1"]
        self.kappa_f2 = cfg["physics"]["fluid"]["kappa_f2"]
        self.kappa_alloy = cfg["physics"]["solid"]["kappa_alloy"]
        self.kappa_tbc = cfg["physics"]["solid"]["kappa_tbc"]
        self.y_trans = cfg["physics"]["solid"]["y_transition"]
        self.delta = cfg["physics"]["solid"]["delta_transition"]
        
    def solve(self):
        nx, ny_tot = self.nx, self.ny_tot
        dx = (self.cfg["geometry"]["x_max"] - self.cfg["geometry"]["x_min"]) / (nx - 1)
        N = nx * ny_tot
        
        A = sp.lil_matrix((N, N))
        b = np.zeros(N)
        
        # An interface node is shared, but each interval between nodes lies
        # entirely in one material. Use its material's conductivity on that
        # face; averaging across the interface adds a spurious resistance.
        bottom, top = self.idx_int_f2_s, self.idx_int_s_f1
        k_s = kappa_solid_func(self.y_s, self.kappa_alloy, self.kappa_tbc, self.y_trans, self.delta)
        k_vertical = np.empty(ny_tot - 1)
        k_vertical[:bottom] = self.kappa_f2
        k_vertical[bottom:top] = 2.0 / (1.0 / k_s[:-1] + 1.0 / k_s[1:])
        k_vertical[top:] = self.kappa_f1

        # The horizontal face at a shared node spans half an interval on
        # each side. Weight its conductivity by these two lengths.
        k_horizontal = np.concatenate([
            np.full(bottom, self.kappa_f2), k_s,
            np.full(ny_tot - top - 1, self.kappa_f1),
        ])
        for index, k_below, k_above in ((bottom, self.kappa_f2, k_s[0]), (top, k_s[-1], self.kappa_f1)):
            h_below = self.y_global[index] - self.y_global[index - 1]
            h_above = self.y_global[index + 1] - self.y_global[index]
            k_horizontal[index] = (k_below * h_below + k_above * h_above) / (h_below + h_above)

        u_glob = np.zeros((ny_tot, nx))
        v_glob = np.zeros((ny_tot, nx))
        # Multiplying each fluid's energy equation by kappa_f * Pe puts
        # its diffusion coefficient on the same scale as the solid's.
        u_glob[:bottom] = self.kappa_f2 * self.Pe_2 * self.flow_f2.u[:-1]
        v_glob[:bottom] = self.kappa_f2 * self.Pe_2 * self.flow_f2.v[:-1]
        u_glob[top + 1:] = self.kappa_f1 * self.Pe_1 * self.flow_f1.u[1:]
        v_glob[top + 1:] = self.kappa_f1 * self.Pe_1 * self.flow_f1.v[1:]
            
        print(f"Assembling Conjugate Heat Transfer system ({N} DOFs)...")
        for j in range(ny_tot):
            dy_m = self.y_global[j] - self.y_global[j-1] if j > 0 else 0.0
            dy_p = self.y_global[j+1] - self.y_global[j] if j < ny_tot - 1 else 0.0
            
            for i in range(nx):
                row = j * nx + i
                
                # Boundary Conditions
                # 1. Omega_f1 Inlet: x=0, j > idx_int_s_f1 -> T = 1.0
                if i == 0 and j > self.idx_int_s_f1:
                    A[row, row] = 1.0
                    b[row] = 1.0
                    continue
                    
                # 2. Omega_f2 Inlet: x=nx-1, j < self.idx_int_f2_s -> T = 0.0
                if i == nx - 1 and j < self.idx_int_f2_s:
                    A[row, row] = 1.0
                    b[row] = 0.0
                    continue
                    
                # 3. Omega_f1 Outlet: x=nx-1, j > self.idx_int_s_f1 -> dT/dx = 0
                if i == nx - 1 and j > self.idx_int_s_f1:
                    A[row, row] = 1.0
                    A[row, row - 1] = -1.0
                    b[row] = 0.0
                    continue
                    
                # 4. Omega_f2 Outlet: x=0, j < self.idx_int_f2_s -> dT/dx = 0
                if i == 0 and j < self.idx_int_f2_s:
                    A[row, row] = 1.0
                    A[row, row + 1] = -1.0
                    b[row] = 0.0
                    continue
                    
                # 5. Top wall: j = ny_tot - 1 -> Adiabatic dT/dy = 0
                if j == ny_tot - 1:
                    A[row, row] = 1.0
                    A[row, row - nx] = -1.0
                    b[row] = 0.0
                    continue
                    
                # 6. Bottom wall: j = 0 -> Adiabatic dT/dy = 0
                if j == 0:
                    A[row, row] = 1.0
                    A[row, row + nx] = -1.0
                    b[row] = 0.0
                    continue
                    
                # 7. Solid Left & Right: Adiabatic dT/dx = 0
                if self.idx_int_f2_s <= j <= self.idx_int_s_f1:
                    if i == 0:
                        A[row, row] = 1.0
                        A[row, row + 1] = -1.0
                        b[row] = 0.0
                        continue
                    if i == nx - 1:
                        A[row, row] = 1.0
                        A[row, row - 1] = -1.0
                        b[row] = 0.0
                        continue
                        
                # Interior Finite Volume / Difference Stencil
                # x-direction diffusion through the horizontal neighbours' faces.
                k_mid = k_horizontal[j]
                A[row, row - 1] += -k_mid / (dx**2)
                A[row, row]     += 2 * k_mid / (dx**2)
                A[row, row + 1] += -k_mid / (dx**2)
                
                # x-direction advection: u * dT/dx (upwind)
                u_val = u_glob[j, i]
                if u_val > 0:
                    A[row, row]     += u_val / dx
                    A[row, row - 1] -= u_val / dx
                elif u_val < 0:
                    A[row, row + 1] += u_val / dx
                    A[row, row]     -= u_val / dx
                    
                # y-direction diffusion across material-specific interval faces:
                # F_plus = -K_plus * (T_j+1 - T_j) / dy_p
                # F_minus = -K_minus * (T_j - T_j-1) / dy_m
                # Volume = (dy_p + dy_m) / 2
                k_p = k_vertical[j]
                k_m = k_vertical[j - 1]
                dy_avg = 0.5 * (dy_p + dy_m)
                
                A[row, row + nx] += -k_p / (dy_p * dy_avg)
                A[row, row]      += (k_p / dy_p + k_m / dy_m) / dy_avg
                A[row, row - nx] += -k_m / (dy_m * dy_avg)
                
                # y-direction advection: v * dT/dy
                v_val = v_glob[j, i]
                if v_val > 0:
                    A[row, row]      += v_val / dy_m
                    A[row, row - nx] -= v_val / dy_m
                elif v_val < 0:
                    A[row, row + nx] += v_val / dy_p
                    A[row, row]      -= v_val / dy_p

        print("Solving linear system for global Temperature...")
        T_flat = spla.spsolve(A.tocsr(), b)
        T_global = T_flat.reshape((ny_tot, nx))
        
        # Extract domain slices
        T_f2 = T_global[:self.idx_int_f2_s + 1, :]
        T_s = T_global[self.idx_int_f2_s:self.idx_int_s_f1 + 1, :]
        T_f1 = T_global[self.idx_int_s_f1:, :]
        
        print(f"CHT Solved. T_min = {np.min(T_global):.4f}, T_max = {np.max(T_global):.4f}")
        return T_global, T_f1, T_s, T_f2, self.y_global

class SolidThermalElasticitySolver:
    """
    2D Plane-Strain Linear Thermal Elasticity Solver on Omega_s
    Governing Equations:
      (lambda + 2*mu) d2(dx)/dx2 + mu d2(dx)/dy2 + (lambda + mu) d2(dy)/dxdy - beta * dT/dx = 0
      mu d2(dy)/dx2 + (lambda + 2*mu) d2(dy)/dy2 + (lambda + mu) d2(dx)/dxdy - beta * dT/dy = 0
    Boundaries:
      x = 0: Clamped (dx = 0, dy = 0)
      x = L: Free surface (sigma_xx = 0, sigma_xy = 0)
      y = 0: Fluid pressure load sigma_yy = -Cp * p_f2, sigma_xy = 0
      y = H: Fluid pressure load sigma_yy = -Cp * p_f1, sigma_xy = 0
    """
    def __init__(self, cfg, T_s, p_f1_bottom, p_f2_top):
        self.cfg = cfg
        self.T_s = T_s
        self.p_top = p_f1_bottom
        self.p_bot = p_f2_top
        
        self.nx = cfg["fvm_solver"]["nx_s"]
        self.ny = cfg["fvm_solver"]["ny_s"]
        self.x = np.linspace(cfg["geometry"]["x_min"], cfg["geometry"]["x_max"], self.nx)
        self.y = np.linspace(cfg["geometry"]["y_s_min"], cfg["geometry"]["y_s_max"], self.ny)
        self.dx = (cfg["geometry"]["x_max"] - cfg["geometry"]["x_min"]) / (self.nx - 1)
        self.dy = (cfg["geometry"]["y_s_max"] - cfg["geometry"]["y_s_min"]) / (self.ny - 1)
        
        self.lam = cfg["physics"]["solid"]["lambda_e"]
        self.mu = cfg["physics"]["solid"]["mu_e"]
        self.beta = cfg["physics"]["solid"]["beta"]
        self.T_ref = cfg["physics"]["solid"]["T_ref"]
        self.Cp = cfg["physics"]["solid"]["Cp"]

    def solve(self):
        nx, ny = self.nx, self.ny
        dx, dy = self.dx, self.dy
        lam, mu, beta = self.lam, self.mu, self.beta
        
        # 2 DOFs per node: [dx, dy]
        # node index k = j * nx + i
        # variable index: 2*k for dx, 2*k + 1 for dy
        total_dofs = 2 * nx * ny
        K = sp.lil_matrix((total_dofs, total_dofs))
        F = np.zeros(total_dofs)
        
        # Temperature gradients for thermal expansion body forces
        dTdx = np.zeros((ny, nx))
        dTdy = np.zeros((ny, nx))
        dTdx[:, 1:-1] = (self.T_s[:, 2:] - self.T_s[:, :-2]) / (2 * dx)
        dTdx[:, 0] = (self.T_s[:, 1] - self.T_s[:, 0]) / dx
        dTdx[:, -1] = (self.T_s[:, -1] - self.T_s[:, -2]) / dx
        
        dTdy[1:-1, :] = (self.T_s[2:, :] - self.T_s[:-2, :]) / (2 * dy)
        dTdy[0, :] = (self.T_s[1, :] - self.T_s[0, :]) / dy
        dTdy[-1, :] = (self.T_s[-1, :] - self.T_s[-2, :]) / dy
        
        print(f"Assembling Solid Thermal Elasticity system ({total_dofs} DOFs)...")
        for j in range(ny):
            for i in range(nx):
                k = j * nx + i
                row_u = 2 * k
                row_v = 2 * k + 1
                
                # 1. Left boundary: x = 0 (Fixed Blade Root)
                if i == 0:
                    K[row_u, row_u] = 1.0
                    F[row_u] = 0.0
                    K[row_v, row_v] = 1.0
                    F[row_v] = 0.0
                    continue
                    
                # 2. Right boundary: x = nx - 1 (Free Tip)
                # sigma_xx = (lam + 2*mu)*d_x/dx + lam*d_y/dy - beta*(T - T_ref) = 0
                # sigma_xy = mu * (d_x/dy + d_y/dx) = 0
                if i == nx - 1 and (0 < j < ny - 1):
                    # sigma_xx = 0
                    K[row_u, row_u] += (lam + 2*mu) / dx
                    K[row_u, row_u - 2] -= (lam + 2*mu) / dx
                    K[row_u, row_v + 2*nx] += lam / (2*dy)
                    K[row_u, row_v - 2*nx] -= lam / (2*dy)
                    F[row_u] = beta * (self.T_s[j, i] - self.T_ref)
                    
                    # sigma_xy = 0
                    K[row_v, row_u + 2*nx] += mu / (2*dy)
                    K[row_v, row_u - 2*nx] -= mu / (2*dy)
                    K[row_v, row_v] += mu / dx
                    K[row_v, row_v - 2] -= mu / dx
                    F[row_v] = 0.0
                    continue
                    
                # 3. Top boundary: j = ny - 1 (Gas interface)
                # sigma_yy = lam*d_x/dx + (lam + 2*mu)*d_y/dy - beta*(T - T_ref) = -Cp * p_f1
                # sigma_xy = mu * (d_x/dy + d_y/dx) = 0
                if j == ny - 1 and i > 0:
                    # sigma_yy = -Cp * p
                    if i < nx - 1:
                        K[row_v, row_u + 2] += lam / (2*dx)
                        K[row_v, row_u - 2] -= lam / (2*dx)
                    else:
                        K[row_v, row_u] += lam / dx
                        K[row_v, row_u - 2] -= lam / dx
                    K[row_v, row_v] += (lam + 2*mu) / dy
                    K[row_v, row_v - 2*nx] -= (lam + 2*mu) / dy
                    F[row_v] = beta * (self.T_s[j, i] - self.T_ref) - self.Cp * self.p_top[i]
                    
                    # sigma_xy = 0
                    K[row_u, row_u] += mu / dy
                    K[row_u, row_u - 2*nx] -= mu / dy
                    if i < nx - 1:
                        K[row_u, row_v + 2] += mu / (2*dx)
                        K[row_u, row_v - 2] -= mu / (2*dx)
                    else:
                        K[row_u, row_v] += mu / dx
                        K[row_u, row_v - 2] -= mu / dx
                    F[row_u] = 0.0
                    continue
                    
                # 4. Bottom boundary: j = 0 (Cooling interface)
                # sigma_yy = -Cp * p_f2
                # sigma_xy = 0
                if j == 0 and i > 0:
                    if i < nx - 1:
                        K[row_v, row_u + 2] += lam / (2*dx)
                        K[row_v, row_u - 2] -= lam / (2*dx)
                    else:
                        K[row_v, row_u] += lam / dx
                        K[row_v, row_u - 2] -= lam / dx
                    K[row_v, row_v + 2*nx] += (lam + 2*mu) / dy
                    K[row_v, row_v] -= (lam + 2*mu) / dy
                    F[row_v] = beta * (self.T_s[j, i] - self.T_ref) - self.Cp * self.p_bot[i]
                    
                    K[row_u, row_u + 2*nx] += mu / dy
                    K[row_u, row_u] -= mu / dy
                    if i < nx - 1:
                        K[row_u, row_v + 2] += mu / (2*dx)
                        K[row_u, row_v - 2] -= mu / (2*dx)
                    else:
                        K[row_u, row_v] += mu / dx
                        K[row_u, row_v - 2] -= mu / dx
                    F[row_u] = 0.0
                    continue

                # 5. Interior Nodes: 2D Navier-Cauchy equations
                # Equation 1: (lam + 2*mu)*d2_u/dx2 + mu*d2_u/dy2 + (lam + mu)*d2_v/dxdy = beta * dT/dx
                K[row_u, row_u + 2] += (lam + 2*mu) / (dx**2)
                K[row_u, row_u]     -= 2 * (lam + 2*mu) / (dx**2)
                K[row_u, row_u - 2] += (lam + 2*mu) / (dx**2)
                
                K[row_u, row_u + 2*nx] += mu / (dy**2)
                K[row_u, row_u]        -= 2 * mu / (dy**2)
                K[row_u, row_u - 2*nx] += mu / (dy**2)
                
                K[row_u, (row_v + 2*nx) + 2] += (lam + mu) / (4 * dx * dy)
                K[row_u, (row_v + 2*nx) - 2] -= (lam + mu) / (4 * dx * dy)
                K[row_u, (row_v - 2*nx) + 2] -= (lam + mu) / (4 * dx * dy)
                K[row_u, (row_v - 2*nx) - 2] += (lam + mu) / (4 * dx * dy)
                
                F[row_u] = beta * dTdx[j, i]
                
                # Equation 2: mu*d2_v/dx2 + (lam + 2*mu)*d2_v/dy2 + (lam + mu)*d2_u/dxdy = beta * dT/dy
                K[row_v, row_v + 2] += mu / (dx**2)
                K[row_v, row_v]     -= 2 * mu / (dx**2)
                K[row_v, row_v - 2] += mu / (dx**2)
                
                K[row_v, row_v + 2*nx] += (lam + 2*mu) / (dy**2)
                K[row_v, row_v]        -= 2 * (lam + 2*mu) / (dy**2)
                K[row_v, row_v - 2*nx] += (lam + 2*mu) / (dy**2)
                
                K[row_v, (row_u + 2*nx) + 2] += (lam + mu) / (4 * dx * dy)
                K[row_v, (row_u + 2*nx) - 2] -= (lam + mu) / (4 * dx * dy)
                K[row_v, (row_u - 2*nx) + 2] -= (lam + mu) / (4 * dx * dy)
                K[row_v, (row_u - 2*nx) - 2] += (lam + mu) / (4 * dx * dy)
                
                F[row_v] = beta * dTdy[j, i]

        print("Solving linear elasticity system...")
        d_flat = spla.spsolve(K.tocsr(), F)
        
        dx_grid = d_flat[0::2].reshape((ny, nx))
        dy_grid = d_flat[1::2].reshape((ny, nx))
        
        # Post-process: Compute Stress Tensor & Von Mises Stress
        # Strain tensor
        eps_xx = np.zeros((ny, nx))
        eps_yy = np.zeros((ny, nx))
        gamma_xy = np.zeros((ny, nx))
        
        eps_xx[:, 1:-1] = (dx_grid[:, 2:] - dx_grid[:, :-2]) / (2 * dx)
        eps_xx[:, 0] = (dx_grid[:, 1] - dx_grid[:, 0]) / dx
        eps_xx[:, -1] = (dx_grid[:, -1] - dx_grid[:, -2]) / dx
        
        eps_yy[1:-1, :] = (dy_grid[2:, :] - dy_grid[:-2, :]) / (2 * dy)
        eps_yy[0, :] = (dy_grid[1, :] - dy_grid[0, :]) / dy
        eps_yy[-1, :] = (dy_grid[-1, :] - dy_grid[-2, :]) / dy
        
        du_dy = np.zeros((ny, nx))
        dv_dx = np.zeros((ny, nx))
        du_dy[1:-1, :] = (dx_grid[2:, :] - dx_grid[:-2, :]) / (2 * dy)
        du_dy[0, :] = (dx_grid[1, :] - dx_grid[0, :]) / dy
        du_dy[-1, :] = (dx_grid[-1, :] - dx_grid[-2, :]) / dy
        
        dv_dx[:, 1:-1] = (dy_grid[:, 2:] - dy_grid[:, :-2]) / (2 * dx)
        dv_dx[:, 0] = (dy_grid[:, 1] - dy_grid[:, 0]) / dx
        dv_dx[:, -1] = (dy_grid[:, -1] - dy_grid[:, -2]) / dx
        gamma_xy = du_dy + dv_dx
        
        # Stress components (plane strain with thermal strain)
        sigma_xx = (lam + 2*mu) * eps_xx + lam * eps_yy - beta * (self.T_s - self.T_ref)
        sigma_yy = lam * eps_xx + (lam + 2*mu) * eps_yy - beta * (self.T_s - self.T_ref)
        sigma_xy = mu * gamma_xy
        
        # Von Mises equivalent stress
        sigma_vm = np.sqrt(sigma_xx**2 - sigma_xx * sigma_yy + sigma_yy**2 + 3 * (sigma_xy**2))
        
        print(f"Elasticity solved: max|dx|={np.max(np.abs(dx_grid)):.4e}, max|dy|={np.max(np.abs(dy_grid)):.4e}, max von Mises stress={np.max(sigma_vm):.4f}")
        return dx_grid, dy_grid, sigma_xx, sigma_yy, sigma_xy, sigma_vm

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_DIR / "data" / "reference_full_recomputed.npz"
DEFAULT_PREVIEW = PROJECT_DIR / "outputs" / "reference_full_recomputed.png"


def run_ground_truth_pipeline(output_path=DEFAULT_OUTPUT, preview_path=DEFAULT_PREVIEW):
    cfg = load_config()
    
    # 1. Solve Hot Gas Channel Flow (Omega_f1)
    flow_f1 = FluidChannelSolver(
        x_span=(cfg["geometry"]["x_min"], cfg["geometry"]["x_max"]),
        y_span=(cfg["geometry"]["y_f1_min"], cfg["geometry"]["y_f1_max"]),
        nx=cfg["fvm_solver"]["nx_f1"],
        ny=cfg["fvm_solver"]["ny_f1"],
        Re=cfg["physics"]["fluid"]["Re_1"],
        flow_direction=1
    )
    mass_err_f1 = flow_f1.solve_steady(dt=cfg["fvm_solver"]["dt"], max_steps=cfg["fvm_solver"]["max_iter"])
    
    # 2. Solve Cooling Air Channel Flow (Omega_f2, counter-current)
    flow_f2 = FluidChannelSolver(
        x_span=(cfg["geometry"]["x_min"], cfg["geometry"]["x_max"]),
        y_span=(cfg["geometry"]["y_f2_min"], cfg["geometry"]["y_f2_max"]),
        nx=cfg["fvm_solver"]["nx_f2"],
        ny=cfg["fvm_solver"]["ny_f2"],
        Re=cfg["physics"]["fluid"]["Re_2"],
        flow_direction=-1
    )
    mass_err_f2 = flow_f2.solve_steady(dt=cfg["fvm_solver"]["dt"], max_steps=cfg["fvm_solver"]["max_iter"])
    
    assert mass_err_f1 < 1.0, f"Mass conservation check failed in Omega_f1: {mass_err_f1:.2f}%"
    assert mass_err_f2 < 1.0, f"Mass conservation check failed in Omega_f2: {mass_err_f2:.2f}%"
    print("PASS: Both fluid channels meet mass conservation check (< 1%).")
    
    # 3. Solve Conjugate Heat Transfer (Global Temperature T)
    cht = ConjugateHeatTransferSolver(cfg, flow_f1, flow_f2)
    T_global, T_f1, T_s, T_f2, y_global = cht.solve()
    
    # 4. Solve Solid Thermal Elasticity
    p_f1_bot = flow_f1.p[0, :]
    p_f2_top = flow_f2.p[-1, :]
    elastic = SolidThermalElasticitySolver(cfg, T_s, p_f1_bot, p_f2_top)
    dx_s, dy_s, s_xx, s_yy, s_xy, s_vm = elastic.solve()
    
    # 5. Save ground truth data
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        x=flow_f1.x,
        y_f1=flow_f1.y,
        y_s=elastic.y,
        y_f2=flow_f2.y,
        y_global=y_global,
        u_f1=flow_f1.u, v_f1=flow_f1.v, p_f1=flow_f1.p,
        u_f2=flow_f2.u, v_f2=flow_f2.v, p_f2=flow_f2.p,
        T_global=T_global, T_f1=T_f1, T_s=T_s, T_f2=T_f2,
        dx_s=dx_s, dy_s=dy_s,
        sigma_xx=s_xx, sigma_yy=s_yy, sigma_xy=s_xy, sigma_vm=s_vm,
        mass_err_f1=mass_err_f1, mass_err_f2=mass_err_f2
    )
    print(f"Full numerical fields saved to {output_path}")
    
    # 6. Generate Preview Verification Figure
    preview_path = Path(preview_path)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), constrained_layout=True)
    
    # Plot 1: Velocity streamline / magnitude across fluid domains
    im0 = axes[0].pcolormesh(flow_f1.X, flow_f1.Y, np.sqrt(flow_f1.u**2 + flow_f1.v**2), cmap='turbo', shading='gouraud')
    im0_b = axes[0].pcolormesh(flow_f2.X, flow_f2.Y, np.sqrt(flow_f2.u**2 + flow_f2.v**2), cmap='turbo', shading='gouraud')
    axes[0].fill_between([0, 4], 0, 0.5, color='gray', alpha=0.3, hatch='//', label='Solid Blade (TBC)')
    axes[0].set_title(r"Fluid Velocity Field $|\mathbf{u}|$ (Counter-current Hot Gas $\rightarrow$ vs Cold Air $\leftarrow$)")
    axes[0].set_ylabel("y")
    axes[0].axhline(0.5, color='k', linestyle='--', alpha=0.5)
    axes[0].axhline(0.0, color='k', linestyle='--', alpha=0.5)
    fig.colorbar(im0, ax=axes[0], label=r"$|\mathbf{u}|$")
    axes[0].legend(loc="upper right")
    
    # Plot 2: Global Temperature Field
    X_glob, Y_glob = np.meshgrid(flow_f1.x, y_global)
    im1 = axes[1].pcolormesh(X_glob, Y_glob, T_global, cmap='inferno', shading='gouraud')
    axes[1].axhline(0.5, color='cyan', linestyle='--', linewidth=1.5, label='Gas-Solid Interface (y=0.5)')
    axes[1].axhline(0.35, color='yellow', linestyle=':', linewidth=1.2, label='TBC Transition (y=0.35)')
    axes[1].axhline(0.0, color='cyan', linestyle='--', linewidth=1.5, label='Cooling-Solid Interface (y=0.0)')
    axes[1].set_title("Global Conjugate Heat Transfer Temperature Field $T(x,y)$")
    axes[1].set_ylabel("y")
    fig.colorbar(im1, ax=axes[1], label="Temperature $T$")
    axes[1].legend(loc="upper right")
    
    # Plot 3: Solid Thermal Elasticity Von Mises Stress
    X_s, Y_s = np.meshgrid(elastic.x, elastic.y)
    im2 = axes[2].pcolormesh(X_s, Y_s, s_vm, cmap='magma', shading='gouraud')
    axes[2].set_title(r"Solid Blade Von Mises Thermal Stress $\sigma_{vM}$")
    axes[2].set_xlabel("x (Streamwise)")
    axes[2].set_ylabel("y")
    fig.colorbar(im2, ax=axes[2], label=r"$\sigma_{vM}$")
    
    plt.savefig(preview_path, dpi=300)
    plt.close()
    print(f"Preview figure saved to {preview_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recompute the flow, CHT and legacy finite-difference elasticity fields.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preview", type=Path, default=DEFAULT_PREVIEW)
    args = parser.parse_args()
    run_ground_truth_pipeline(args.output, args.preview)
