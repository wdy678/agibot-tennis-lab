"""Same L50 controller and world-coordinate ball positions for three stances."""
from pathlib import Path
import sys
import numpy as np
import body_rate as b
import dispatch as d

CONTRACT=b.ROOT/"docs/research_agent/contracts/EXP-20261217-TL08-closer.md"
SEED=1261708
STANCES={"G0":0,"G30":30,"G60":60}
GRID=[(x,y) for x in (-40,0,40,80,120) for y in (-70,0,70)]
EXTRA=[(25,85),(55,-80),(73,32),(102,-28)]
POINTS={"smoke":(0,0)}
POINTS.update({f"p{i:02}":p for i,p in enumerate(GRID+EXTRA) if p!=(0,0)})


class Output(d.Output):
    def __init__(self,group):
        assert group in STANCES
        super().__init__("L50")


def independent(cmd,mask,n,group):
    assert group in STANCES
    return d.independent(cmd,mask,n,"L50")


def schedule(plan):
    return d.schedule(plan)


def decision(eps,plan):
    groups={}
    for g in STANCES:
        sub=[e for e in eps if e["group"]==g]
        passes={e["bucket"] for e in sub if e["arm"]=="B" and e["passed"]}
        original={k for k,(x,y) in POINTS.items() if x<=40 and abs(y)<=70}
        groups[g]=dict(complete=len(sub)==20 and any(e["arm"]=="A" and e["passed"] for e in sub),
                       passed=sorted(passes),inner=len(original&passes),outer=len(passes-original),
                       farthest_edge_mm=max([60+POINTS[k][0] for k in passes], default=None),
                       full_rows_mm=[x+60 for x in (-40,0,40,80,120)
                                     if all(k in passes for k,p in POINTS.items() if p[0]==x)])
    choices=[]
    for g,v in groups.items():
        if g=="G0" or not v["complete"] or not groups["G0"]["complete"]:
            continue
        gained=set(v["passed"])-set(groups["G0"]["passed"])
        lost=set(groups["G0"]["passed"])-set(v["passed"])
        v.update(gained=sorted(gained),lost=sorted(lost))
        choices.append(("S" if gained and not lost else "T" if gained else "N",g))
    strict=[g for tag,g in choices if tag=="S"]
    return dict(branch="S" if strict else "T" if any(tag=="T" for tag,g in choices) else "N" if choices else "I",
                preferred=max(strict,key=lambda g:len(groups[g]["gained"]),default=None),comparison=groups)


def preflight():
    prev=next(b.TL00.parent.glob("*_EXP-20261217-TL06B_dispatch"))
    assert b.audit.sha(prev/"manifest.json") in CONTRACT.read_text()
    assert b.audit.sha(Path(d.__file__)) in CONTRACT.read_text()
    assert b.load(prev/"metrics.json")["branch"]=="L50"
    m,names,base=d.preflight()
    tr=b.trajectory(m)
    sensor=b.tl.Sensors(m)
    result={}
    with b.tl.camera_view(m) as cam:
        for g,mm in STANCES.items():
            info={}
            case=b.Case(g,"smoke","B",mm)
            pose=b.setup(m,case,tr,[0,0])
            feet=sensor.read(pose)[0]["feet"]
            edge=pose.geom_xpos[126,0]-m.geom_size[126,0]
            assert abs(edge-.6)<1e-8
            info["ankle_to_edge_mm"]=1000*(edge-feet[:,0].mean())
            assert abs(info["ankle_to_edge_mm"]-(605-mm))<1e-3
            for u in np.linspace(0,1,401):
                pose.qpos[:54]=tr(u)
                pose.qpos[0]+=mm*.001
                b.mj.mj_forward(m,pose)
                row,_=sensor.read(pose)
                assert not pose.time and not pose.ncon and row["clearance"].min()>=.002
                assert np.max(abs(row["feet"]-feet))<1e-6
            for k,p in POINTS.items():
                pose=b.setup(m,case,tr,p)
                try:
                    obs=b.tl.locate(b.tl.capture(cam,pose))
                except ValueError:
                    info[k]="V_detection"
                    continue
                err=np.linalg.norm(obs["xy_m"]-pose.qpos[54:56])*1000
                if err>.5:
                    info[k]="V_accuracy"
                    continue
                try:
                    b.controller(m,case,obs,tr)
                    info[k]=err
                except (AssertionError,np.linalg.LinAlgError):
                    info[k]="K_ik"
            result[g]=info
            print(g,info["ankle_to_edge_mm"],{k:s for k,s in info.items() if isinstance(s,str)},flush=True)
    return names,dict(reference=base,stations=result)


def main():
    names,checks=preflight()
    if sys.argv[1]=="static":
        return
    assert sys.argv[1]=="execute"
    out=Path(sys.argv[2]).resolve()
    plan=[b.Case(g,k,a,mm) for k in POINTS for a in ("AB" if k=="smoke" else "B") for g,mm in STANCES.items()]
    b.freeze(out,CONTRACT,plan,names,checks,[Path(__file__).resolve(),Path(d.__file__),b.ROOT/"tests/table_lift/test_closer.py"],
             dict(seed=SEED,positions_mm=POINTS,advance_mm=STANCES,period_steps={g:80 for g in STANCES},
                  hand_period_steps=8,method="L50",workers=8,commanded_center_frame="station_local"))
    d.batch(out,plan,POINTS,SEED,True,8)


if __name__=="__main__":
    main()
