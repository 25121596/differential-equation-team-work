"""Regression coverage for conductivity faces at the CHT interfaces."""

from pathlib import Path
import sys
import unittest

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from solvers.ground_truth_fvm import ConjugateHeatTransferSolver, load_config
from solvers.validate_thermal_reference import heat_flux_metrics, poiseuille


class TestThermalReference(unittest.TestCase):
    def test_fluid_side_interface_faces_use_fluid_conductivity(self):
        cfg = load_config(PROJECT_DIR / "configs" / "default_config.yaml")
        x = np.linspace(0.0, 4.0, 80)
        y_hot = np.linspace(0.5, 1.5, 30)
        y_cold = np.linspace(-1.0, 0.0, 30)
        hot = poiseuille(x, y_hot, 50.0, 1)
        cold = poiseuille(x, y_cold, 50.0, -1)
        solver = ConjugateHeatTransferSolver(cfg, hot, cold)
        _, T_hot, T_solid, T_cold, _ = solver.solve()

        np.testing.assert_array_equal(T_hot[0], T_solid[-1])
        np.testing.assert_array_equal(T_cold[-1], T_solid[0])
        metrics = heat_flux_metrics(
            cfg, x, y_hot, solver.y_s, y_cold, hot.u, cold.u, T_hot, T_solid, T_cold,
        )
        self.assertLess(metrics["top_flux_difference"], 0.02)
        self.assertLess(metrics["bottom_flux_difference"], 0.02)
