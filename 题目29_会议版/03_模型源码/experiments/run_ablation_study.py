"""XPINN sensitivity to fluid Fourier features and conjugate-interface weights."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.xpinn_trainer import XPINNMultiphysicsModel, XPINNTrainer


METRIC_KEYS = ("err_u1", "err_T1", "err_Ts", "err_u2", "err_T2", "err_Tglob")
INTERFACE_NAMES = ("hot_left", "hot_right", "cold_left", "cold_right")


def run_variant(config, gt_path, epochs, seed, use_fourier):
    torch.manual_seed(seed)
    trainer = XPINNTrainer(cfg=config, device="cpu")
    if not use_fourier:
        fluid_names = ("net_f1_L", "net_f1_R", "net_f2_L", "net_f2_R")
        # Keep the initialized solid networks intact across both variants.
        plain_model = XPINNMultiphysicsModel(fourier_features=False)
        for name in fluid_names:
            fourier_net = getattr(trainer.model, name)
            plain_net = getattr(plain_model, name)
            fourier_state = fourier_net.state_dict()
            # Match the initialization for parameters of the same shape.
            for key, value in plain_net.state_dict().items():
                if value.shape == fourier_state[key].shape:
                    value.copy_(fourier_state[key])
            setattr(trainer.model, name, plain_net)
    history, _ = trainer.train(adam_epochs=epochs, lbfgs_epochs=0, lr=1e-3, log_interval=epochs)
    metrics = trainer.evaluate_against_ground_truth(gt_path)
    return trainer, np.asarray(history), np.array([metrics[key] for key in METRIC_KEYS])


def interface_temperature_jumps(model, geometry):
    interfaces = (
        (model.net_f1_L, model.net_s_L, "x_min", "x_split", "y_s_max"),
        (model.net_f1_R, model.net_s_R, "x_split", "x_max", "y_s_max"),
        (model.net_f2_L, model.net_s_L, "x_min", "x_split", "y_s_min"),
        (model.net_f2_R, model.net_s_R, "x_split", "x_max", "y_s_min"),
    )
    result = []
    with torch.no_grad():
        for fluid, solid, left, right, interface in interfaces:
            x = torch.linspace(geometry[left], geometry[right], 41)
            points = torch.stack((x, torch.full_like(x, geometry[interface])), dim=1)
            jump = (fluid(points)[:, 3] - solid(points)[:, 0]).abs()
            result.append((jump.max().item(), jump.mean().item()))
    return result


def run_ablation(output, gt_path, architecture_epochs=400, interface_epochs=300, seed=2026,
                 architecture_only=False, threads=1):
    torch.set_num_threads(threads)
    with (PROJECT_ROOT / "configs" / "default_config.yaml").open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    print("RFF ablation: identical solid networks, collocation, and optimization settings")
    plain_trainer, loss_plain, err_plain = run_variant(
        config, gt_path, architecture_epochs, seed, use_fourier=False
    )
    fourier_trainer, loss_fourier, err_fourier = run_variant(
        config, gt_path, architecture_epochs, seed, use_fourier=True
    )
    architecture_jumps = np.array([
        interface_temperature_jumps(trainer.model, config["geometry"])
        for trainer in (plain_trainer, fourier_trainer)
    ])
    results = dict(
        loss_plain=loss_plain, loss_fourier=loss_fourier, err_plain=err_plain,
        err_fourier=err_fourier, architecture_jumps=architecture_jumps, seed=seed,
        metric_keys=METRIC_KEYS, interface_names=INTERFACE_NAMES, architecture_epochs=architecture_epochs,
        torch_threads=threads, reference_name=Path(gt_path).name,
    )

    if not architecture_only:
        weights = np.array([0.1, 1.0, 10.0, 50.0])
        errors = []
        jumps = []
        for weight in weights:
            print(f"Conjugate-interface loss weight: {weight:g}")
            variant_config = deepcopy(config)
            variant_config["neural_network"]["loss_weights"]["interface_continuity"] = float(weight)
            trainer, _, metrics = run_variant(
                variant_config, gt_path, interface_epochs, seed, use_fourier=True
            )
            jumps.append(interface_temperature_jumps(trainer.model, config["geometry"]))
            errors.append(metrics)
        results.update(
            weights=weights, interface_epochs=interface_epochs, weight_jumps=np.asarray(jumps),
            weight_errors=np.asarray(errors),
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **results)
    print(f"Metrics ({', '.join(METRIC_KEYS)}):")
    print(f"  Plain fluid MLP : {np.round(100 * err_plain, 2)} %")
    print(f"  Fluid MLP + RFF : {np.round(100 * err_fourier, 2)} %")
    print(f"Saved controlled ablation to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture-epochs", type=int, default=400)
    parser.add_argument("--interface-epochs", type=int, default=300)
    parser.add_argument("--architecture-only", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--reference", type=Path, default=PROJECT_ROOT / "data" / "reference_cht_corrected.npz")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "ablation_controlled.npz")
    arguments = parser.parse_args()
    if min(arguments.architecture_epochs, arguments.interface_epochs, arguments.threads) < 1:
        parser.error("epochs and threads must be positive")
    run_ablation(
        arguments.output, arguments.reference, arguments.architecture_epochs,
        arguments.interface_epochs, arguments.seed, arguments.architecture_only, arguments.threads,
    )
