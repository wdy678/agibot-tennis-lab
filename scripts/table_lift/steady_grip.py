"""Rate-shaped preload after the original approach. The three-finger trigger stays live."""
from pathlib import Path
import numpy as np
from inside_probe import r, make_plant
from servo import smooth
from slew50 import Slew50

INSIDE = r.PREV.parent/"20261219-020450Z_EXP-20261219-TL14D_inside"
PROFILES={"low":.012,"medium":.026,"high":.042}


class Steady(Slew50):
    def __init__(self,*args,profile):
        super().__init__(*args)
        self.stroke=PROFILES[profile]

    def close(self,t,load):
        if self.arm=="A" or t<2.68:
            return super().close(t,load)
        self.phi=np.array([1.017,1.011,1.007])+self.stroke*smooth((t-2.68)/.12)
        return self.open+self.span*self.phi[[0,0,0,1,1,1,2,2,2,2]]


def controller(m,tr,j,obs):
    return Steady(m,j["arm"],obs,tr,"ZL",profile=j["profile"])


def batches():
    return [[r.job(g,"low",arm="A") for g in "SP"],
            [r.job(g,u) for u in PROFILES for g in "SP"]]


def summary(rows,groups):
    pairs={profile:all(any(e["safe_pass"] and e["profile"]==profile and e["arm"]=="B"
                       and e["domain"]==g for e in rows) for g in "SP") for profile in PROFILES}
    selected=next((k for k,v in pairs.items() if v),None)
    return dict(branch="S" if len(rows)==8 and selected else "F",pairs=pairs,selected=selected)


def install():
    r.HERE=Path(__file__).resolve()
    r.CONTRACT=r.ROOT/"docs/research_agent/contracts/EXP-20261219-TL14E-steady.md"
    r.PARENTS=[r.sc.BASE,r.PREV,INSIDE]
    r.TESTS=["test_steady_grip.py","test_inside_probe.py"]
    r.controller=controller
    r.batches=batches
    r.summary=summary
    r.p.PhysxPlant=make_plant("pad2")


if __name__=="__main__":
    install()
    r.main()
