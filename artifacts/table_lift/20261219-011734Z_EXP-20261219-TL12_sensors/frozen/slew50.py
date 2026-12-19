"""TL11. Use the same runner, split processes, schedules and criteria as TL10."""
from pathlib import Path
import sys
import numpy as np
import transfer50 as t
import whole50_review as review
from transfer50_audit import inspect
from whole50 import Whole50

CONTROLLED = [35,38]
CAP = .0043
BASE=t.TL00.parent/"20261218-005531Z_EXP-20261218-TL10_transfer"
CONTRACT=t.ROOT/"docs/research_agent/contracts/EXP-20261218-TL11-slew.md"


class Slew50(Whole50):
    def __init__(self,*args):
        super().__init__(*args)
        assert [self.m.joint(int(self.m.actuator_trnid[j,0])).name for j in CONTROLLED]==[
            "L_index_pip_joint","L_ring_pip_joint"]
        self.last_fingers=None

    def command(self,step,*packet):
        cmd=super().command(step,*packet)
        if self.last_fingers is not None:
            cmd[CONTROLLED]=self.last_fingers+np.clip(cmd[CONTROLLED]-self.last_fingers,-CAP,CAP)
        self.last_fingers=cmd[CONTROLLED].copy()
        return cmd


def install():
    # Each endpoint launches this entry point in a fresh interpreter.
    t.HERE=Path(__file__).resolve()
    t.Whole50=review.Whole50=Slew50
    t.CONTRACT=CONTRACT
    freeze=t.w.freeze
    def freeze_slew(out,contract,config,plan,checks,extra):
        config.update(mode="ZL + PIP slew",indices=CONTROLLED,cap_rad=CAP,
                      parent_manifest=t.audit.sha(BASE/"manifest.json"),parent_episodes=t.audit.sha(BASE/"episodes.json"))
        freeze(out,contract,config,plan,checks,[*extra,t.ROOT/"tests/table_lift/test_slew50.py"])
    t.w.freeze=freeze_slew


def preflight():
    review.hashes(BASE)
    assert all(t.audit.sha(p) in CONTRACT.read_text() for p in
               (BASE/"manifest.json",BASE/"diagnostics.json",t.SCRIPTS/"transfer50.py"))
    assert t.b.load(BASE/"metrics.json")["branch"]=="S"


def compare(out):
    audit=inspect(out)
    before=t.b.load(BASE/"episodes.json")
    after=t.b.load(out/"episodes.json")
    result={}
    for g in t.ENV:
        def passed(entries):
            return {e["bucket"] for e in entries if e["domain"]==g and e["arm"]=="B" and e["passed"]
                    and e["bucket"] not in t.BIAS}
        a,b=passed(before),passed(after)
        data=[v for k,v in audit["records"].items() if k.startswith(g)]
        result[g]=dict(before=len(a),after=len(b),gained=sorted(b-a),lost=sorted(a-b),
                       velocity_ratio=max(v["speed_ratio"] for v in data),margin_rad=min(v["position_margin_rad"] for v in data))
    result["supported"]=t.b.load(out/"metrics.json")["branch"]=="S" and all(
        v["velocity_ratio"]<=1 and v["margin_rad"]>=0 for v in result.values())
    print(result)
    dest=out/"compare.json"
    if not dest.exists():
        t.save(dest,result)
    assert t.b.load(dest)==t.b.tl.normalized(result)


if __name__=="__main__":
    install()
    mode=sys.argv[1]
    if mode=="serve":
        t.serve()
    elif mode=="target":
        print(t.json.dumps(t.signature(t.target())))
    elif mode=="worker":
        t.worker(Path(sys.argv[2]),t.json.loads(sys.argv[3]))
    elif mode=="static":
        preflight()
        t.static()
    elif mode=="execute":
        preflight()
        t.execute(Path(sys.argv[2]).resolve())
    elif mode=="verify":
        out=Path(sys.argv[2]).resolve()
        t.verify(out)
        compare(out)
