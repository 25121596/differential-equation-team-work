from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

p=Path(__file__).resolve().parents[2]/"blade_xpinn_multiphysics"
out=Path(__file__).resolve().parent
paths=[p/"outputs/tbc_optimization.npz",out/"08_tbc_refinement_x2.npz",out/"09_tbc_refinement_x4.npz"]
archives=[]
for file in paths:
    with np.load(file,allow_pickle=False) as d: archives.append(dict(d))
def changes(d):
    k,a,s,r=(d[x] for x in ('kappa_tbc','T_alloy_max','T_surface_max','re_T_alloy'))
    l=np.flatnonzero(np.isclose(k,.2)).item(); h=np.flatnonzero(np.isclose(k,2)).item()
    return 100*(a[l]/a[h]-1),100*(s[l]/s[h]-1),100*(r[-1]/r[0]-1)
with (out/"10_三档网格变化率.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.writer(f); w.writerow(("refinement","alloy_percent_change_k_2_to_0p2","surface_percent_change_k_2_to_0p2","alloy_percent_change_cooling_20_to_100"))
    for d in archives: w.writerow((int(d["refinement"]),*(f"{x:.6f}" for x in changes(d))))
F=font_manager.FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc")
plt.rcParams.update({"font.family":F.get_name(),"axes.unicode_minus":False,"axes.spines.right":False,"axes.spines.top":False,"font.size":11,"savefig.facecolor":"#f4f7fb"})
fig,axs=plt.subplots(1,2,figsize=(12,4.4),layout="constrained",facecolor="#f4f7fb")
fig.get_layout_engine().set(w_pad=.19,h_pad=.16)
fig.suptitle("三档网格复核：隔热结论同向，百分比不是精确常数",color="#172c45",fontweight="bold",fontsize=17)
for top,key,col,head in zip(axs,("T_alloy_max","T_surface_max"),("#037c99","#d84e30"),("合金峰温","热面峰温")):
    for d,ls,m in zip(archives,(":", "--","-"),("s","^","o")):
        k=d["kappa_tbc"]
        top.plot(k,d[key],color=col,ls=ls,marker=m,markersize=4,lw=1.65,label=f"步长 h/{int(d['refinement'])}")
    top.set_xscale("log"); top.set_xticks([.05,.1,.2,.5,1.2,2],labels=['0.05','0.10','0.20','0.50','1.20','2.00'])
    top.axvline(.2,color="#728399",linewidth=.8,ls=":")
    top.set(xlabel="涂层无量纲导热率比",ylabel="无量纲温度")
    top.set_title(head,loc="left",fontweight="bold",pad=13)
    top.legend(frameon=False);top.grid(axis='y',alpha=.2);top.set_axisbelow(True)
fig.savefig(out/"10_三档网格趋势.png",dpi=165)
for d in archives:
    print(int(d["refinement"]), *[f"{x:.4f}%" for x in changes(d)])
