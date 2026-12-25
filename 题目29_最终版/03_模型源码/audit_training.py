"""Audit the archived run without optimizer updates. Run from the project root."""
from pathlib import Path
import numpy as np
import torch
from models.xpinn_trainer import XPINNTrainer

def audit():
    root = Path(__file__).resolve().parent
    torch.set_num_threads(1)
    trainer = XPINNTrainer()
    trainer.model.load_state_dict(torch.load(root / "outputs/xpinn_model.pth", map_location="cpu", weights_only=True))
    counts = [len(v) for k,v in vars(trainer).items() if k.startswith("pts_int_")]
    assert sorted(counts) == [240]*2 + [300]*4
    loss, terms = trainer.compute_loss()
    print("interior points", sum(counts), "final objective", loss.item(), "terms before outer weights", terms)
    ref = root / "data/reference_cht_corrected.npz"
    metrics = trainer.evaluate_against_ground_truth(ref)
    with np.load(root / "outputs/xpinn_results.npz") as a:
        assert str(a["reference_name"]) == ref.name
        for k in a.files:
            if k.endswith("_pred"):
                np.testing.assert_allclose(metrics[k], a[k], atol=1e-5, rtol=1e-5)
        h = a["loss_history"]
    assert h.shape == (800,) and np.isfinite(h).all() and np.all(h > 0)
    print("Adam pre-update", [(i,float(h[i-1])) for i in (1,100,200,400,600,700,800)])
    print("increases overall / last 100 records", (np.diff(h)>0).sum(), (np.diff(h[-100:])>0).sum())
    print("decrease 700 to 800 (%)", 100*(1-h[-1]/h[699]))
    return h,loss.item(),metrics

if __name__ == "__main__":
    audit()
