"""
Unit tests for neural network architectures, data I/O, and output predictions.
"""

import os
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.networks import FourierMLP, SolidPhysicsMLP
from models.xpinn_trainer import XPINNMultiphysicsModel

class TestModelsAndIO(unittest.TestCase):
    def test_fourier_mlp_shapes(self):
        coords = torch.rand(50, 2, requires_grad=True)
        mlp = FourierMLP(in_dim=2, out_dim=4, hidden_layers=[32, 32], fourier_features=True)
        out = mlp(coords)
        self.assertEqual(out.shape, (50, 4))
        
        # Test gradient backpropagation
        g = torch.autograd.grad(out[:, 0].sum(), coords)[0]
        self.assertEqual(g.shape, (50, 2))

    def test_solid_physics_mlp_bounds(self):
        y = torch.linspace(0.0, 0.5, 40)[:, None]
        x = torch.linspace(0.0, 4.0, 40)[:, None]
        coords = torch.cat([x, y], dim=1).requires_grad_(True)
        
        torch.manual_seed(29)
        solid_net = SolidPhysicsMLP(hidden_dim=32, hidden_layers=2)
        preds = solid_net(coords)
        self.assertEqual(preds.shape, (40, 3))
        
        T = preds[:, 0]
        # Reproducible initialization for this smoke test.
        self.assertTrue(torch.all(T > -0.5))
        self.assertTrue(torch.all(T < 2.0))
        self.assertTrue(torch.isfinite(T).all())

    def test_xpinn_results_npz_integrity(self):
        res_path = os.path.join(os.path.dirname(__file__), "..", "outputs/xpinn_results.npz")
        self.assertTrue(os.path.exists(res_path), f"{res_path} not found")
        data = np.load(res_path)
        
        required_keys = ["err_u1", "err_T1", "err_Ts", "u_f1_pred", "T_f1_pred", "T_s_pred", "T_global_pred"]
        for k in required_keys:
            self.assertIn(k, data.files, f"Key {k} missing from xpinn_results.npz")
            
        # Verify precision improvements
        self.assertLess(float(data["err_u1"]), 0.10, "Fluid 1 velocity error should be < 10%")
        self.assertLess(float(data["err_T1"]), 0.10, "Fluid 1 temp error should be < 10%")
        self.assertLess(float(data["err_Ts"]), 0.15, "Solid blade temp error should be < 15%")

    def test_ground_truth_npz_integrity(self):
        gt_path = os.path.join(os.path.dirname(__file__), "..", "data", "ground_truth.npz")
        self.assertTrue(os.path.exists(gt_path), f"{gt_path} not found")
        data = np.load(gt_path)
        
        self.assertIn("u_f1", data.files)
        self.assertIn("T_global", data.files)
        self.assertIn("sigma_vm", data.files)
        self.assertEqual(data["u_f1"].shape, (30, 80))
        self.assertEqual(data["T_s"].shape, (25, 80))

    def test_xpinn_checkpoint_loadable(self):
        ckpt_path = os.path.join(os.path.dirname(__file__), "..", "outputs/xpinn_model.pth")
        self.assertTrue(os.path.exists(ckpt_path), f"{ckpt_path} not found")
        model = XPINNMultiphysicsModel()
        sd = torch.load(ckpt_path, weights_only=True, map_location="cpu")
        model.load_state_dict(sd)
        model.eval()
        
        # Test evaluation with loaded weights
        coords = torch.rand(10, 2)
        out = model.net_s_L(coords)
        self.assertEqual(out.shape, (10, 3))

if __name__ == "__main__":
    unittest.main()
