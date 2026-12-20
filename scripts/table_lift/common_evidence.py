"""Read-only contact ID audit and aligned event view for the TL19 run."""
from pathlib import Path
import sys

import numpy as np

from common_tips import ids, source, audit, r, read, TARGET
from grip_evidence import evidence


def inspect(out):
    m,_=source()
    balls=m.geom("pingpong_ball").id
    mesh,tip=map(set,zip(*ids(m)))
    review=read(out/"review.json")
    assert review["episodes_sha"]==audit.sha(out/"episodes.json")
    assert read(TARGET/"review.json")["episodes_sha"]==audit.sha(TARGET/"episodes.json")
    evidence(out)
    traces={}
    for e in read(out/"episodes.json"):
        assert e["sha256"]==audit.sha(out/e["path"])
        with np.load(out/e["path"]) as z:
            pairs=z["contacts"][:,1:3].astype(int)
            other=set(pairs[pairs[:,1]==balls,0])|set(pairs[pairs[:,0]==balls,1])
            assert not other&mesh
            hit=other&tip
            assert hit==(tip if e["arm"]=="B" else set())
            for g in tip:
                assert set(pairs[pairs[:,1]==g,0])|set(pairs[pairs[:,0]==g,1]) <= {balls}
            if e["arm"]=="B":
                traces[e["domain"]]={k:z[k] for k in ("ball","force","command","ticks","packets","qvel","support","step")}
    src,px=traces["S"],traces["P"]
    last=int(px["step"][-1])
    tick=int(px["ticks"][-1])
    assert last==25606 and tick==25600 and px["force"][-1].sum()==0
    assert not np.any(np.diff(px["command"][tick:],axis=0))
    window=slice(22000,tick)
    records={}
    for name,z in traces.items():
        f=z["force"][window][:,r.TRIPOD]
        records[name]=dict(mean_N=f.mean(axis=0), p95_N=np.quantile(f,.95,axis=0),
            hand_max_step_rad=abs(z["command"][tick,31:]-z["command"][tick-1,31:]).max(),
            feedback_N=z["packets"][tick//80,-3:], delta_z_mm=(z["ball"][last,2]-.780)*1000,
            force_sum_N=z["force"][tick:last+1].sum(1), v_z_m_s=z["qvel"][tick:last+1,55])
    result=dict(episodes_sha=review["episodes_sha"],script_sha=audit.sha(Path(__file__)),
        mesh=sorted(mesh),contact_geometry=sorted(tip),window_steps=[window.start,window.stop],
        step_seconds=r.STEP, last_step=last,last_feedback=tick,data=records)
    dest=out/"contact_audit.json"
    if not dest.exists():
        r.save(dest,result)
    assert read(dest)==r.w.b.tl.normalized(result)
    return traces,tick,last


def plot(out,traces,tick,last):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    font="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    fm.fontManager.addfont(font)
    ink,dim="#122f44","#496576"
    plt.rcParams.update({"font.family":fm.FontProperties(fname=font).get_name(),
        "axes.unicode_minus":False, "font.size":12, "text.color":ink, "axes.labelcolor":dim,
        "xtick.color":dim, "ytick.color":dim, "axes.spines.top":False,"axes.spines.right":False,
        "axes.edgecolor":"#bccdd7","axes.grid":True,"grid.color":"#e4edf2","axes.axisbelow":True})
    fig=plt.figure(figsize=(12.8,6.4),facecolor="white")
    a,b=fig.subplots(1,2,gridspec_kw=dict(width_ratios=[1.2,1]))
    fig.subplots_adjust(left=.08,right=.965,bottom=.235,top=.72,wspace=.24)
    fig.text(.053,.903,"A3 抓球    /    同一球形接触面下的中心点复测",fontsize=21,weight="bold")
    fig.text(.053,.835,"手、身体和反馈均为 50 Hz    ·    物理步长 0.25 ms    ·    理想合成定位    ·    每端 1 次",color=dim)
    for name,color,label in [("S","#00796e","MuJoCo"),("P","#c54d25","PhysX")]:
        z=traces[name]
        x=z["step"]
        y=(z["ball"][:,2]-.780)*100.
        a.plot(x*.00025,y,color=color,lw=2.6,label=label,alpha=.96)
        a.scatter(x[-1]*.00025,y[-1],s=46,c=color,edgecolor="white",zorder=3)
        sl=slice(tick-10,last+1)
        b.plot((x[sl]-tick)*.25,z["force"][sl].sum(1),lw=2.3,marker="o",ms=4.8,color=color)
    a.set(xlabel="动作时间（秒）", ylabel="球心抬升（厘米）",xlim=(5,9.65),ylim=(-.8,17.8))
    a.set_title("抬升与保持",loc="left",pad=13)
    a.legend(loc="upper left",frameon=False)
    a.annotate("失力时 4.33 cm",(last*.00025,4.33),xytext=(6.95,2.2),color="#b8421e",
               arrowprops={"arrowstyle":"->","color":"#b8421e"})
    a.text(7.62,15.7,"保持 2 秒",color="#00796e")
    b.set(xlabel="相对末次反馈的时间（毫秒）",ylabel="全手接触法向力之和（N）",xlim=(-2.65,1.65),ylim=(-.35,6.6))
    b.set_title("最后一次反馈前后",loc="left",pad=13)
    b.axvline(0,ls="--",lw=1.3,color=ink)
    b.text(-.10,6.0,"末次反馈",ha="right",color=ink,fontsize=11)
    b.annotate("1.5 ms 后归零",(1.5,0),xytext=(-.1,1.7),color="#b8421e",
               arrowprops={"arrowstyle":"->","color":"#b8421e"})
    fig.text(.055,.087,"物理判据在球离桌后首次失去全部接触力时停止。PhysX 未完成保持，未观察到之后是否落地。",color=dim,fontsize=11)
    fig.text(.055,.042,"TL19    ·    三个指尖与球均用相同局部球面接触，原网格保留桌面碰撞。仅中心点，未放行四角。",color=dim,fontsize=10)
    path=out/"center_event.png"
    if not path.exists():
        fig.savefig(path,dpi=140)
    plt.close(fig)


if __name__=="__main__":
    d=Path(sys.argv[1]).resolve()
    plot(d,*inspect(d))
