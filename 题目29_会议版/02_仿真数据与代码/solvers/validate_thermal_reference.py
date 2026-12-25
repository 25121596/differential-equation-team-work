"""Measure reference-flow accuracy and grid sensitivity of the CHT solver."""

import argparse
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if __package__:
    from .ground_truth_fvm import ConjugateHeatTransferSolver, kappa_solid_func, load_config
else:
    from ground_truth_fvm import ConjugateHeatTransferSolver, kappa_solid_func, load_config


PROJECT_DIR = Path(__file__).resolve().parents[1]
TEMPERATURE_FIELDS = ("T_global", "T_f1", "T_s", "T_f2")


def relative_l2(field, reference):
    return np.linalg.norm(field - reference) / np.linalg.norm(reference)


def poiseuille(x, y, reynolds, direction):
    """Exact fully developed solution with unit inlet mean speed and zero outlet pressure."""
    height = y[-1] - y[0]
    eta = (y - y[0]) / height
    distance_from_outlet = (x[-1] - x) if direction == 1 else (x - x[0])
    shape = (len(y), len(x))
    u = np.broadcast_to((6.0 * direction * eta * (1.0 - eta))[:, None], shape)
    p = np.broadcast_to(12.0 * distance_from_outlet / (reynolds * height**2), shape)
    return SimpleNamespace(u=u, v=np.zeros(shape), p=p)


def heat_flux_metrics(cfg, x, y_f1, y_s, y_f2, u_f1, u_f2, T_f1, T_s, T_f2):
    fluid = cfg["physics"]["fluid"]
    solid = cfg["physics"]["solid"]
    k_s = kappa_solid_func(
        y_s, solid["kappa_alloy"], solid["kappa_tbc"],
        solid["y_transition"], solid["delta_transition"],
    )
    k_f1, k_f2 = fluid["kappa_f1"], fluid["kappa_f2"]
    dT_f1_dx = np.gradient(T_f1, x, axis=1, edge_order=2)
    dT_f2_dx = np.gradient(T_f2, x, axis=1, edge_order=2)
    dT_s_dx = np.gradient(T_s, x, axis=1, edge_order=2)
    hot = np.trapezoid(k_f1 * (fluid["Pe_1"] * u_f1 * T_f1 - dT_f1_dx), y_f1, axis=0)
    cold = np.trapezoid(k_f2 * (fluid["Pe_2"] * u_f2 * T_f2 - dT_f2_dx), y_f2, axis=0)
    solid_flux = np.trapezoid(-k_s[:, None] * dT_s_dx, y_s, axis=0)
    total = hot + cold + solid_flux
    hot_loss = hot[0] - hot[-1]
    cold_gain = cold[-1] - cold[0]
    dT_f1_dy = np.gradient(T_f1, y_f1, axis=0, edge_order=2)
    dT_f2_dy = np.gradient(T_f2, y_f2, axis=0, edge_order=2)
    dT_s_dy = np.gradient(T_s, y_s, axis=0, edge_order=2)

    # Positive values point toward decreasing y. Trim 5% at each end for the
    # local comparison, where the inlet and solid end boundary conditions meet.
    margin = 0.05 * (x[-1] - x[0])
    interior = (x >= x[0] + margin) & (x <= x[-1] - margin)
    top_f = k_f1 * dT_f1_dy[0, interior]
    top_s = k_s[-1] * dT_s_dy[-1, interior]
    bottom_f = k_f2 * dT_f2_dy[-1, interior]
    bottom_s = k_s[0] * dT_s_dy[0, interior]
    return {
        "hot_loss": hot_loss,
        "cold_gain": cold_gain,
        "end_balance": abs(total[-1] - total[0]) / abs(hot_loss),
        "top_flux_difference": relative_l2(top_s, top_f),
        "bottom_flux_difference": relative_l2(bottom_s, bottom_f),
    }


def print_heat_flux_metrics(label, metrics):
    print(f"{label}: hot loss={metrics['hot_loss']:.5f}, cold gain={metrics['cold_gain']:.5f}")
    print(f"  End-to-end imbalance / hot loss: {metrics['end_balance']:.3%}")
    print(
        "  One-sided interface flux relative L2 mismatch (middle 90%): "
        f"top={metrics['top_flux_difference']:.3%}, bottom={metrics['bottom_flux_difference']:.3%}"
    )


def solve_thermal_grid(cfg, refinement):
    cfg = deepcopy(cfg)
    mesh = cfg["fvm_solver"]
    for axis in ("nx", "ny"):
        for domain in ("f1", "s", "f2"):
            key = f"{axis}_{domain}"
            mesh[key] = (mesh[key] - 1) * refinement + 1

    geom = cfg["geometry"]
    fluid = cfg["physics"]["fluid"]
    x = np.linspace(geom["x_min"], geom["x_max"], mesh["nx_f1"])
    y_f1 = np.linspace(geom["y_f1_min"], geom["y_f1_max"], mesh["ny_f1"])
    y_f2 = np.linspace(geom["y_f2_min"], geom["y_f2_max"], mesh["ny_f2"])
    flow_f1 = poiseuille(x, y_f1, fluid["Re_1"], 1)
    flow_f2 = poiseuille(x, y_f2, fluid["Re_2"], -1)
    solver = ConjugateHeatTransferSolver(cfg, flow_f1, flow_f2)
    T_global, T_f1, T_s, T_f2, _ = solver.solve()
    metrics = heat_flux_metrics(
        cfg, x, y_f1, solver.y_s, y_f2, flow_f1.u, flow_f2.u, T_f1, T_s, T_f2,
    )
    print_heat_flux_metrics(f"Poiseuille grid x{refinement}", metrics)
    return dict(zip(TEMPERATURE_FIELDS, (T_global, T_f1, T_s, T_f2)))


def correct_saved_temperature(cfg, saved):
    """Recompute CHT with the archived velocity so that only the discretization changes."""
    hot = SimpleNamespace(u=saved["u_f1"], v=saved["v_f1"])
    cold = SimpleNamespace(u=saved["u_f2"], v=saved["v_f2"])
    solver = ConjugateHeatTransferSolver(cfg, hot, cold)
    T_global, T_f1, T_s, T_f2, y_global = solver.solve()
    metrics = heat_flux_metrics(
        cfg, solver.x, solver.y_f1, solver.y_s, solver.y_f2, hot.u, cold.u, T_f1, T_s, T_f2,
    )
    print_heat_flux_metrics("Corrected reference, saved velocities", metrics)
    result = dict(zip(TEMPERATURE_FIELDS, (T_global, T_f1, T_s, T_f2)))
    for field in TEMPERATURE_FIELDS:
        print(f"  {field} change from saved reference: {relative_l2(saved[field], result[field]):.3%}")
    result["y_global"] = y_global
    for field in ("x", "y_f1", "y_s", "y_f2", "u_f1", "v_f1", "p_f1", "u_f2", "v_f2", "p_f2", "mass_err_f1", "mass_err_f2"):
        result[field] = saved[field]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=PROJECT_DIR / "data" / "reference_cht_corrected.npz")
    parser.add_argument("--output", type=Path, help="Write the corrected CHT fields and archived flow into this NPZ")
    args = parser.parse_args()
    cfg = load_config(PROJECT_DIR / "configs" / "default_config.yaml")

    with np.load(args.reference) as saved:
        x = saved["x"]
        fluid = cfg["physics"]["fluid"]
        for channel, direction in ((1, 1), (2, -1)):
            y = saved[f"y_f{channel}"]
            exact = poiseuille(x, y, fluid[f"Re_{channel}"], direction)
            u, v, p = (saved[f"{field}_f{channel}"] for field in ("u", "v", "p"))
            divergence = np.gradient(u, x, axis=1) + np.gradient(v, y, axis=0)
            print(
                f"Saved channel {channel} vs Poiseuille: u relative L2={relative_l2(u, exact.u):.3%}, "
                f"p relative L2={relative_l2(p, exact.p):.3%}, "
                f"max interior |div u|={np.max(np.abs(divergence[1:-1, 1:-1])):.3e}, "
                f"inlet/outlet mass mismatch={saved[f'mass_err_f{channel}']:.3f}%"
            )
        metrics = heat_flux_metrics(
            cfg, x, saved["y_f1"], saved["y_s"], saved["y_f2"],
            saved["u_f1"], saved["u_f2"], saved["T_f1"], saved["T_s"], saved["T_f2"],
        )
        print_heat_flux_metrics("Saved reference", metrics)
        corrected = correct_saved_temperature(cfg, saved)
        if args.output:
            if args.output.resolve() == args.reference.resolve():
                parser.error("--output must name a different file from --reference")
            np.savez(args.output, **corrected)
            print(f"Saved corrected reference to {args.output}")

        base, half, quarter = (solve_thermal_grid(cfg, scale) for scale in (1, 2, 4))
        print("Relative L2 on nested grid nodes (x4 is the finest computed comparison):")
        print(f"{'Field':<10} {'Corrected vs x1':>16} {'Corrected vs x4':>16} {'x1 vs x4':>12} {'x2 vs x4':>12}")
        for field in TEMPERATURE_FIELDS:
            coarse, medium, fine = base[field], half[field], quarter[field]
            print(
                f"{field:<10} {relative_l2(corrected[field], coarse):>16.3%} "
                f"{relative_l2(corrected[field], fine[::4, ::4]):>16.3%} "
                f"{relative_l2(coarse, fine[::4, ::4]):>12.3%} "
                f"{relative_l2(medium, fine[::2, ::2]):>12.3%}"
            )


if __name__ == "__main__":
    main()
