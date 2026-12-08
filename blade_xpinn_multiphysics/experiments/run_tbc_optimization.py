"""Temperature sensitivity of the coated blade under fully developed channel flow.

Temperatures are dimensionless. The difference of the two peaks is reported
separately because the peaks can occur at different axial positions.
"""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from solvers.ground_truth_fvm import ConjugateHeatTransferSolver, load_config
from solvers.validate_thermal_reference import poiseuille


def run_tbc_parametric_sweep(output, refinement=1):
    cfg = load_config(PROJECT_ROOT / "configs" / "default_config.yaml")
    geometry, grid = cfg["geometry"], cfg["fvm_solver"]
    fluid, solid = cfg["physics"]["fluid"], cfg["physics"]["solid"]
    x = np.linspace(geometry["x_min"], geometry["x_max"], (grid["nx_f1"] - 1) * refinement + 1)
    for domain in ("f1", "s", "f2"):
        grid[f"nx_{domain}"] = len(x)
        grid[f"ny_{domain}"] = (grid[f"ny_{domain}"] - 1) * refinement + 1
    y_hot = np.linspace(geometry["y_f1_min"], geometry["y_f1_max"], grid["ny_f1"])
    y_cold = np.linspace(geometry["y_f2_min"], geometry["y_f2_max"], grid["ny_f2"])

    hot = poiseuille(x, y_hot, fluid["Re_1"], 1)
    cold = poiseuille(x, y_cold, fluid["Re_2"], -1)

    def peak_temperatures(case_config, cold_flow):
        cht = ConjugateHeatTransferSolver(case_config, hot, cold_flow)
        _, _, blade, _, _ = cht.solve()
        alloy = blade[cht.y_s <= solid["y_transition"], :]
        return float(np.max(alloy)), float(np.max(blade[-1]))

    tbc_values = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, solid["kappa_alloy"]])
    conductivity_results = []
    print(f"Conductivity sweep, Re_2={fluid['Re_2']:g}, Pe_2={fluid['Pe_2']:g}")
    for conductivity in tbc_values:
        case_config = deepcopy(cfg)
        case_config["physics"]["solid"]["kappa_tbc"] = float(conductivity)
        peak_alloy, peak_surface = peak_temperatures(case_config, cold)
        conductivity_results.append((peak_alloy, peak_surface))
        print(f"  kappa_tbc={conductivity:.2f} | peak alloy={peak_alloy:.5f} | peak surface={peak_surface:.5f}")

    re_values = np.array([20.0, fluid["Re_2"], 100.0])
    pe_values = re_values * fluid["Pr_2"]
    cooling_results = []
    print(f"Cooling Re/Pe sweep, kappa_tbc={solid['kappa_tbc']:g}, inlet mean speed fixed")
    for reynolds, peclet in zip(re_values, pe_values):
        case_config = deepcopy(cfg)
        case_config["physics"]["fluid"].update(Re_2=float(reynolds), Pe_2=float(peclet))
        cold_flow = poiseuille(x, y_cold, reynolds, -1)
        peak_alloy, peak_surface = peak_temperatures(case_config, cold_flow)
        cooling_results.append((peak_alloy, peak_surface))
        print(f"  Re_2={reynolds:.0f}, Pe_2={peclet:.2f} | peak alloy={peak_alloy:.5f} | peak surface={peak_surface:.5f}")

    peak_alloy, peak_surface = np.asarray(conductivity_results).T
    cooling_alloy, cooling_surface = np.asarray(cooling_results).T
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        kappa_tbc=tbc_values, T_alloy_max=peak_alloy, T_surface_max=peak_surface,
        delta_T_tbc=peak_surface - peak_alloy,
        re_cooling=re_values, pe_cooling=pe_values, re_T_alloy=cooling_alloy,
        re_T_surface=cooling_surface,
        nominal_kappa_tbc=solid["kappa_tbc"], nominal_re_cooling=fluid["Re_2"],
        nominal_pe_cooling=fluid["Pe_2"], y_transition=solid["y_transition"],
        refinement=refinement, nx=len(x), ny_f1=len(y_hot),
        ny_s=grid["ny_s"], ny_f2=len(y_cold), inlet_mean_speed=1.0,
        reference_flow="fully_developed_poiseuille",
    )
    print(f"Saved temperature sensitivity to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "tbc_optimization.npz")
    parser.add_argument("--refinement", type=int, default=1)
    arguments = parser.parse_args()
    if arguments.refinement < 1:
        parser.error("refinement must be positive")
    run_tbc_parametric_sweep(arguments.output, arguments.refinement)
