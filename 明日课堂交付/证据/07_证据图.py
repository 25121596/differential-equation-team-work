from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
p=Path(__file__).resolve().parents[2]/"blade_xpinn_multiphysics"
out=Path(__file__).resolve().parent
F=font_manager.FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc")
plt.rcParams.update({"font.family":F.get_name(),"axes.unicode_minus":False,"axes.spines.right":False,"axes.spines.top":False,"font.size":10,"axes.labelcolor":"#28394b","xtick.color":"#526578","ytick.color":"#526578","savefig.facecolor":"#f4f7fb"})
def npz(f):
    with np.load(p/f,allow_pickle=False) as obj: return dict(obj)
a=npz("outputs/xpinn_results.npz");r=npz("data/reference_cht_corrected.npz");t=npz("outputs/parallel_benchmark.npz")
fig,ax=plt.subplots(1,3,figsize=(13.5,4.6),layout="constrained",facecolor="#f4f7fb")
fig.get_layout_engine().set(w_pad=.12,h_pad=.15)
fig.suptitle("三项补充核算  /  把漂亮数字放回它的口径",fontsize=20,fontweight="bold",color="#172c45")
for a0 in ax:
    a0.set_facecolor("#ffffff");a0.grid(axis="y",alpha=.16);a0.set_axisbelow(True);a0.spines[['left','bottom']].set_color("#c2cdd9")
ax0=ax[0];ax0.set_title("01  界面仍有温度跳差",loc="left",fontweight="bold",pad=16)
for side, label, clr in [('top','热侧','#d84e30'),('bottom','冷侧','#037c99')]:
    d=a[side+'_T_f']-a[side+'_T_s']
    ax0.plot(a["interface_x"],d,color=clr,lw=2,label=f"{label} RMS {np.sqrt(np.mean(d*d)):.4f}")
ax0.axhline(0,color="#728399",ls=":")
ax0.legend(frameon=False,loc="lower left",fontsize=9)
ax0.set(xlabel="流向坐标 x",ylabel="θ流体 − θ固体")
ax1=ax[1];ax1.set_title("02  冷侧温度尺度较低",loc="left",fontweight="bold",pad=16)
A=a["T_f2_pred"];B=r["T_f2"]
vals=[np.sqrt(np.mean(B*B)),np.sqrt(np.mean((A-B)**2))]
bars=ax1.bar([0,1],vals,color=["#2f7a92","#f39763"],width=.56)
ax1.bar_label(bars,fmt="%.4f",padding=4,color="#28394b")
ax1.set(xticks=[0,1],xticklabels=["参考温度 RMS","预测误差 RMSE"],ylim=(0,.116),ylabel="无量纲温度")
ax1.text(.51,.92,"比值 26.63%",ha="center",transform=ax1.transAxes,color="#526578")
ax2=ax[2];ax2.set_title("03  启动开销单列",loc="left",fontweight="bold",pad=16)
x=np.arange(3);d=.19
loops=np.median(t["times_seconds"],axis=1); first=t["times_seconds"][:,0]+t["setup_times_seconds"][:,0]
ax2.bar(x-d,loops,width=.34,label="稳态三次中位数",color="#2f7a92");ax2.bar(x+d,first,width=.34,label="首条样本：初始化+训练",color="#f39763")
ax2.set(xticks=x,xticklabels=["1 进程","2 进程","6 进程"],ylabel="并行子任务耗时（秒）",ylim=(0,8.6))
ax2.legend(frameon=False,loc="upper right",fontsize=8)
fig.savefig(out/"07_口径核对.png",dpi=165)
