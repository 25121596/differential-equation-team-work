from summary import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#91A4AE','text.color':'#10243B','xtick.color':'#38536B','ytick.color':'#38536B','font.size':12})
def plot():
    fig,ax=plt.subplots(1,2,figsize=(12,4.25),layout='constrained')
    for j,(a,k,title,color) in enumerate(zip(ax,['loss','err_Tglob'],['加权总损失（对数刻度）','全域温度相对误差（%）'],['#007680','#BC4D25'])):
        x=np.arange(1601) if j==0 else np.arange(100,1601,50)
        v=np.array([group(i,key=k) for i in x])*(100 if j else 1)
        for s in v.T:a.plot(x,s,color=color,alpha=.22,lw=1)
        a.plot(x,v.mean(1),color=color,lw=2.6,label='Adam 五组均值')
        if not j:a.set_yscale('log')
        else:a.set_ylim(2,23)
        for n in (800,1600):
            y=group(n,'LBFGS',k).mean()*(100 if j else 1)
            a.scatter(n,y,marker='D',s=55,color='#10243B',zorder=5,label='微调后均值' if n==800 else None)
            a.annotate(f'{y:.2f}',(n,y),xytext=(-12,20 if j else -21),textcoords='offset points',ha='center',weight='bold')
        a.set_title(title,loc='left',weight='bold',fontsize=15,pad=11)
        a.set_xticks([0,400,800,1200,1600]);a.set_xlim(-20,1730)
        if not j:a.set_ylim(.13,5500)
        a.grid(axis='y',alpha=.23);a.set_xlabel('Adam 更新步数')
        a.legend(frameon=False,loc='upper right',fontsize=11)
    fig.savefig(root/'outputs/convergence.png',dpi=230)
if __name__=='__main__':plot()
