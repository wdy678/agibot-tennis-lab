"""Small out-of-sample positional check. Scanner and controller unchanged."""
from pathlib import Path
import sys
import numpy as np
import dispatch as d
import closer as c
import body_rate as b

CONTRACT=b.ROOT/"docs/research_agent/contracts/EXP-20261217-TL08C-newpoints.md"
BASE=next(b.TL00.parent.glob("*_EXP-20261217-TL08B_fine"))
STANCES={"G0":0,"G10":10}
SEED=1261709
PREV=set(c.POINTS.values())|{(-27,7),(-12,16),(-10,-40),(0,42)}


def generate():
    rng=np.random.default_rng(SEED)
    points={"smoke":(0,0)}
    for row,(lo,hi) in enumerate([(-39,0),(1,65),(85,105),(106,120)]):
        for col,(left,right) in enumerate([(-70,-25),(-24,24),(25,70)]):
            while True:
                p=(int(rng.integers(lo,hi+1)),int(rng.integers(left,right+1)))
                if p not in PREV and p not in points.values():
                    break
            points[("near" if row<2 else "far")+str((row%2)*3+col+1)]=p
    return points


def compare(eps,plan):
    sites={}
    for g in STANCES:
        sub=[e for e in eps if e["group"]==g and e["bucket"]!="smoke"]
        ok={e["bucket"] for e in sub if e["passed"]}
        sites[g]=dict(passed=sorted(ok),n=len(sub),near=sum(x.startswith("near") for x in ok),
                     far=sum(x.startswith("far") for x in ok),trajectories=sum("path" in e for e in sub))
    gain=set(sites["G10"]["passed"])-set(sites["G0"]["passed"])
    lost=set(sites["G0"]["passed"])-set(sites["G10"]["passed"])
    far=any(x.startswith("far") for x in gain)
    branch="I" if len(eps)!=len(plan) else ("T" if lost else "S") if far else "N"
    subset=[e for e in eps if e["bucket"]!="smoke"]
    filled={e["key"] for e in subset}
    new=[cse for cse in plan if cse.bucket!="smoke"]
    stats=b.summarize(subset,[x for x in new if x.key in filled]+[x for x in new if x.key not in filled],branch)
    return dict(branch=branch,gained=sorted(gain),lost=sorted(lost),comparison=sites,new_only=stats)


def setup():
    c.POINTS=generate()
    c.STANCES=STANCES
    c.decision=compare


def main():
    assert b.audit.sha(BASE/"manifest.json") in CONTRACT.read_text()
    assert b.load(BASE/"metrics.json")["preferred"]=="G10"
    assert b.load(BASE/"independent.json")["contacts_and_transmission_checks"]
    setup()
    print(c.POINTS,flush=True)
    names,checks=c.preflight()
    if sys.argv[1]=="static":
        return
    assert sys.argv[1]=="execute"
    out=Path(sys.argv[2]).resolve()
    plan=[b.Case(g,k,a,mm) for k in c.POINTS for a in ("AB" if k=="smoke" else "B") for g,mm in STANCES.items()]
    b.freeze(out,CONTRACT,plan,names,checks,[Path(__file__).resolve(),Path(c.__file__),Path(d.__file__),b.ROOT/"tests/table_lift/test_newpoints.py"],
             dict(seed=SEED,positions_mm=c.POINTS,advance_mm=STANCES,period_steps={g:80 for g in STANCES},
                  hand_period_steps=8,method="L50",workers=8,commanded_center_frame="station_local"))
    d.batch(out,plan,c.POINTS,SEED,True,8)


if __name__=="__main__":
    main()
elif __name__=="__mp_main__":
    setup()
