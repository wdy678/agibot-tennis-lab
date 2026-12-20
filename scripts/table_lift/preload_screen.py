"""Reduced preload with a later start to the four-sample tactile qualification."""
from pathlib import Path
import sys
import json
from steady_grip import r, Steady, make_plant, INSIDE

PRELOADS={"p17":.017,"p20":.020,"p23":.023,"p42":.042}
STEADY=r.PREV.parent/"20261219-020654Z_EXP-20261219-TL14E_steady"


class Qualified(Steady):
    def __init__(self,*args,level):
        super().__init__(*args,profile="high")
        self.stroke=level

    def command(self,step,*packet):
        if step<=20720:
            self.tripod=0
        return super().command(step,*packet)


def controller(m,tr,j,obs):
    return Qualified(m,j["arm"],obs,tr,"ZL",level=PRELOADS[j["profile"].split("-")[-1]])


def batches():
    def group(profiles,arm):
        return [r.job(domain,model+"-"+u,arm=arm) for u in profiles
                for domain,model in [("S","base"),("P","pad2"),("P","stock")]]
    return [group(["p17"],"A"),group(["p17","p20"],"B"),group(["p23","p42"],"B")]


def summary(rows,groups):
    passed={e["profile"]:e for e in rows if e["safe_pass"] and e["arm"]=="B"}
    good=[u for u in PRELOADS if all(v+"-"+u in passed for v in ("base","pad2"))]
    ref=max(passed["pad2-p42"]["peak_N"]) if "pad2-p42" in passed else 0
    selected=next((u for u in good if max(passed["pad2-"+u]["peak_N"])<ref),None)
    return dict(branch="S" if selected and len(rows)==15 else "F",selected=selected,
                pairs=good,stock=[u for u in PRELOADS if "stock-"+u in passed])


def install():
    r.HERE=Path(__file__).resolve()
    r.CONTRACT=r.ROOT/"docs/research_agent/contracts/EXP-20261219-TL14F-preload.md"
    r.PARENTS=[r.sc.BASE,r.PREV,INSIDE,STEADY]
    r.TESTS=["test_preload_screen.py","test_inside_probe.py"]
    r.controller=controller
    r.batches=batches
    r.summary=summary
    r.p.PhysxPlant=make_plant("pad2")


if __name__=="__main__":
    install()
    if sys.argv[1]=="worker" and json.loads(sys.argv[3])["profile"].startswith("stock-"):
        r.p.PhysxPlant=make_plant("stock")
    r.main()
