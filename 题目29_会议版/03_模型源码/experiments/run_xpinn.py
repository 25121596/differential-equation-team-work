"""Train the six-subdomain XPINN or reevaluate a saved checkpoint."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from models.xpinn_trainer import XPINNTrainer


def run_xpinn_experiment(checkpoint=None, output=None, seed=29, reference=None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = yaml.safe_load((PROJECT / "configs/default_config.yaml").read_text(encoding="utf-8"))
    trainer = XPINNTrainer(cfg=cfg, device="cpu")
    if output is None:
        name = "xpinn_results.npz" if checkpoint else "xpinn_rerun.npz"
        output = PROJECT / "outputs" / name
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    history = {}
    if checkpoint is None:
        network = cfg["neural_network"]
        losses, elapsed = trainer.train(
            adam_epochs=network["adam_epochs"],
            lbfgs_epochs=network["lbfgs_epochs"],
            lr=network["learning_rate"],
        )
        history.update(loss_history=np.asarray(losses), wall_time=elapsed, seed=seed)
        model_name = f"{output.stem}_model.pth"
        torch.save(trainer.model.state_dict(), output.with_name(model_name))
    else:
        trainer.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        # Retain timing/loss metadata only when the saved predictions match this checkpoint.
        if output.exists():
            with np.load(output) as saved:
                old = dict(saved)
        else:
            old = {}

    reference = Path(reference) if reference is not None else PROJECT / "data/reference_cht_corrected.npz"
    print(f"XPINN grid evaluation against {reference.name}")
    metrics = trainer.evaluate_against_ground_truth(reference)
    if checkpoint is not None and old:
        if all(
            field in old and np.allclose(old[field], metrics[field], rtol=1e-5, atol=1e-6)
            for field in ("u_f1_pred", "u_f2_pred", "T_global_pred", "dx_s_pred", "dy_s_pred")
        ):
            history = {key: old[key] for key in ("loss_history", "wall_time", "seed") if key in old}
        else:
            print("Existing archive came from a different checkpoint. Training metadata omitted.")
    n_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    pending = output.with_suffix(".tmp.npz")
    np.savez(pending, **history, **metrics, n_params=n_params, reference_name=reference.name)
    pending.replace(output)
    print(f"Saved {output}")

    for side in ("top", "bottom"):
        dt = np.abs(metrics[f"{side}_T_f"] - metrics[f"{side}_T_s"])
        dq = np.abs(metrics[f"{side}_q_f"] - metrics[f"{side}_q_s"])
        print(f"{side}: mean/max |dT| = {dt.mean():.4f}/{dt.max():.4f}, "
              f"mean/max |dq| = {dq.mean():.4f}/{dq.max():.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Evaluate saved weights without training.")
    parser.add_argument("--output", type=Path, help="Destination NPZ for evaluation.")
    parser.add_argument("--reference", type=Path, help="Reference NPZ (default: corrected CHT reference).")
    parser.add_argument("--seed", type=int, default=29, help="Random seed for a new training run.")
    args = parser.parse_args()
    run_xpinn_experiment(args.checkpoint, args.output, args.seed, args.reference)
