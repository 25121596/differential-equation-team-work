"""Rebuild all 19 reference arrays without reading a field file during simulation."""
from pathlib import Path
import numpy as np
from solvers.ground_truth_fvm import run_ground_truth_pipeline
root=Path(__file__).resolve().parent
out=root/'replay'
out.mkdir(exist_ok=True)
run_ground_truth_pipeline(out/'full.npz',out/'preview.png')
keys='T_global T_f1 T_s T_f2 y_global x y_f1 y_s y_f2 u_f1 v_f1 p_f1 u_f2 v_f2 p_f2 mass_err_f1 mass_err_f2'.split()
with np.load(out/'full.npz') as a:
    np.savez(out/'reference.npz',**{k:a[k] for k in keys})
with np.load(out/'reference.npz') as a, np.load(root/'data/reference_cht_corrected.npz') as b:
    assert set(a.files)==set(b.files)
    for k in keys:
        print(k,a[k].shape,np.max(abs(a[k]-b[k])))
        np.testing.assert_allclose(a[k],b[k],rtol=1e-6,atol=1e-8)
