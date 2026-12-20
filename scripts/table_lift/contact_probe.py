"""Isolate PhysX contact generation. No changes to drives, rest distances or policy."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import physx_plant as pp
import pair_screen as r
from slew50 import Slew50

ORIGINAL = pp.PhysxPlant
MODES = {"stock":.00005,"lead05":.0005,"lead15":.0015,"legacy":.00005}
FINGERS = (45,51,63)
TL14 = r.PREV.parent/"20261219-015756Z_EXP-20261219-TL14_close"


def make_plant(mode):
    class Probe(ORIGINAL):
        def __init__(self,m,q):
            cfg=pp.px.get_scene_config()
            cfg.enable_pcm=mode!="legacy"
            pp.px.set_scene_config(cfg)
            super().__init__(m,q)
            assert pp.px.get_scene_config().enable_pcm==(mode!="legacy")
            for shape,g in self.geometry.items():
                if g in FINGERS:
                    assert "dip_link_collision" in m.geom(int(g)).name
                    shape.contact_offset=MODES[mode]
                assert shape.rest_offset==0

        def check(self,d):
            data=super().check(d)
            data["pcm"]=pp.px.get_scene_config().enable_pcm
            data["offset_m"]=[sh.contact_offset for sh,g in self.geometry.items() if g in FINGERS]
            np.testing.assert_allclose(data["offset_m"],[MODES[mode]]*3,rtol=1e-6)
            return data
    return Probe


def batches():
    return [[r.job("P",mode,arm=a) for mode in MODES] for a in "AB"]


def controller(m,tr,j,obs):
    return Slew50(m,j["arm"],obs,tr,"ZL")


def summary(rows,groups):
    passed=[e["profile"] for e in rows if e["safe_pass"] and e["arm"]=="B"]
    return dict(branch="S" if len(rows)==8 and "stock" not in passed and passed else "F",
                recovered=passed)


def install():
    r.HERE=Path(__file__).resolve()
    r.CONTRACT=r.ROOT/"docs/research_agent/contracts/EXP-20261219-TL14B-contact.md"
    r.PARENTS=[r.sc.BASE,r.PREV,TL14]
    r.TESTS=["test_contact_probe.py"]
    r.controller=controller
    r.batches=batches
    r.summary=summary
    r.p.PhysxPlant=make_plant("stock")


if __name__=="__main__":
    import sys,json
    install()
    if sys.argv[1]=="worker":
        r.p.PhysxPlant=make_plant(json.loads(sys.argv[3])["profile"])
    r.main()
