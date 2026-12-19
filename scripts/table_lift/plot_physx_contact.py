"""Read the compact 50 Hz archive and its two high-rate contact traces."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

def plot(folder):
    f = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    fig, axes = plt.subplots(2,1,figsize=(10,5.8),sharex=True,layout="constrained")
    colors = ["#166A68","#E08421","#5651AD"]
    with np.load(folder/"samples50.npz") as z:
        for ax,name,title in zip(axes,["source","target"],["MuJoCo 3.1.6    三指形成夹持，5.22 秒开始试提",
                                                        "PhysX CPU    仅拇指短暂接触，5.40 秒停止"]):
            forces = z[name+"_force_N"]
            t = np.arange(len(forces))*.00025
            for v,color,label in zip(forces.T,colors,["拇指","食指","无名指"]):
                ax.plot(t,v,color=color,lw=1.2,label=label)
            ax.axhline(.02,c="#9B343B",lw=1,ls="--",label="单指阈值 0.02 N")
            ax.set(xlim=(5.,5.4),ylim=(-.006,.26),xticks=np.arange(5,5.401,.05))
            ax.set_title(title,fontproperties=f,fontsize=13,loc="left",pad=8,color="#172b46")
            ax.set_ylabel("接触法向力 (N)",fontproperties=f,fontsize=11)
            ax.spines[["right","top"]].set_visible(False)
            ax.grid(axis="y",alpha=.2)
            if name=="source":
                ax.axvline(5.22,lw=1,c="#788595",ls=":")
                ax.legend(prop=f,loc="upper left",frameon=False,ncol=2)
            else:
                ax.annotate("拇指共 6 个物理帧",xy=(t[forces[:,0].argmax()],forces[:,0].max()),
                            xytext=(5.14,.10),fontproperties=f,fontsize=11,
                            arrowprops=dict(arrowstyle="->",color=colors[0]))
    axes[1].set_xlabel("从自然站立起算的时间 (s)",fontproperties=f,fontsize=11)
    fig.savefig(folder/"contact.png",dpi=150)

if __name__=="__main__":
    plot(Path(sys.argv[1]))
