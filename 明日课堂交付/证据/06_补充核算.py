"""From this file's local Windows delivery directory, read original NPZs only."""
import csv
import sys
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parents[2] / "blade_xpinn_multiphysics"
out = Path(__file__).resolve().parent
def load(name):
    with np.load(base / name, allow_pickle=False) as npz:
        return dict(npz)
def norm(a):
    return np.linalg.norm(a)
def rms(a):
    return np.sqrt(np.mean(a*a))
def rel(a,b):
    return 100*norm(a-b)/norm(b)
x=load("outputs/xpinn_results.npz")
b=load("outputs/baseline_results.npz")
br=load("outputs/baseline_rerun.npz")
ref=load("data/reference_cht_corrected.npz")
st=load("outputs/parallel_benchmark.npz")
s=load("outputs/tbc_optimization.npz")
rows=[]
def add(cat, name, quantity, value, units, source):
    rows.append((cat,name,quantity,f"{float(value):.8g}",units,source))
for model, field in ((x,"XPINN"),(b,"Baseline archived"),(br,"Baseline rerun")):
    aliases=[("u_f1","u_pred"),("T_f1","T_f1_pred"),("T_s","T_s_pred")]
    if model is x:
        aliases += [(k,k+"_pred") for k in ("u_f2","T_f2","T_global")]
    for k,bkey in aliases:
        p=model[k+"_pred" if model is x else bkey]
        add("field",field,k+" relative L2",rel(p,ref[k]),"%","corrected reference")
        add("field",field,k+" RMSE",rms(p-ref[k]),"nondimensional","corrected reference")
for side in ("top","bottom"):
    d=x[side+"_T_f"]-x[side+"_T_s"]
    add("interface",side,"temperature jump RMS",rms(d),"nondimensional","200 archived shared points")
    add("interface",side,"temperature jump max abs",np.max(np.abs(d)),"nondimensional","200 archived shared points")
    add("interface",side,"flux relative L2 mismatch",rel(x[side+"_q_s"],x[side+"_q_f"]),"%","200 archived shared points; relative to fluid side")
full=st["times_seconds"]+st["setup_times_seconds"]
for i,workers in enumerate(st["worker_counts"]):
    name=f"workers={workers}"
    add("speed",name,"median loop time",np.median(st["times_seconds"][i]),"s","3 repeats; synchronized local training only")
    add("speed",name,"first setup + first loop",full[i,0],"s","first recorded run only")
    add("speed",name,"first setup + first loop speedup",full[0,0]/full[i,0],"x","first recorded run only; not whole XPINN")
for k,a,t in zip(s["kappa_tbc"],s["T_alloy_max"],s["T_surface_max"]):
    add("sweep",f"kappa={k:g}","alloy peak",a,"nondimensional","temperature reference solver")
    add("sweep",f"kappa={k:g}","hot surface peak",t,"nondimensional","temperature reference solver")
with (out/"06_补充核算.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w=csv.writer(f)
    w.writerow(("category","case","metric","value","unit","scope")); w.writerows(rows)
print(f"{len(rows)} rows")
