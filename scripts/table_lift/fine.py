"""Two small forward offsets with the same frozen 19 targets as TL08."""
from pathlib import Path
import sys
import closer as c
import body_rate as b
import dispatch as d

CONTRACT=b.ROOT/"docs/research_agent/contracts/EXP-20261217-TL08B-fine.md"
STANCES={"G10":10,"G15":15}
BASE=next(b.TL00.parent.glob("*_EXP-20261217-TL08_closer"))
original=c.decision


def paired(eps,plan):
    control=[e for e in b.load(BASE/"episodes.json") if e["group"]=="G0"]
    c.STANCES={"G0":0,**STANCES}
    result=original(control+eps,plan)
    result["control_source"]=str(BASE/"episodes.json")
    return result


def main():
    assert b.audit.sha(BASE/"manifest.json") in CONTRACT.read_text()
    assert b.audit.sha(Path(c.__file__)) in CONTRACT.read_text()
    assert b.load(BASE/"metrics.json")["branch"]=="T"
    assert b.load(BASE/"independent.json")["contacts_and_transmission_checks"]
    c.STANCES=STANCES
    c.decision=paired
    names,checks=c.preflight()
    if sys.argv[1]=="static":
        return
    assert sys.argv[1]=="execute"
    out=Path(sys.argv[2]).resolve()
    plan=[b.Case(g,k,a,mm) for k in c.POINTS for a in ("AB" if k=="smoke" else "B") for g,mm in STANCES.items()]
    b.freeze(out,CONTRACT,plan,names,checks,[Path(__file__).resolve(),Path(c.__file__),Path(d.__file__),b.ROOT/"tests/table_lift/test_closer.py"],
             dict(seed=c.SEED,positions_mm=c.POINTS,advance_mm=STANCES,period_steps={g:80 for g in STANCES},
                  hand_period_steps=8,method="L50",workers=8,commanded_center_frame="station_local",
                  control_sha256=b.audit.sha(BASE/"episodes.json")))
    d.batch(out,plan,c.POINTS,c.SEED,True,8)


if __name__=="__main__":
    c.STANCES=STANCES
    main()
elif __name__=="__mp_main__":
    c.STANCES=STANCES
