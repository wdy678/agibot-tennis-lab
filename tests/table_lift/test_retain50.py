from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
pytest.importorskip("sapien")
import retain_screen as s
from retain50 import BASE_STROKE, LEVELS, Retain50


def test_centre_only_selection():
    rows=[dict(j,safe_pass=j["key"]!="P_raw-p17_ideal_smoke_B") for j in sum(s.screen(),[])]
    assert s.winner(rows[:-1]) is None and s.winner(rows)=="r03"
    rows.extend(dict(j,safe_pass=True) for j in sum(s.corners("r03"),[]))
    assert len(rows)==18 and s.summary(rows,[])["branch"]=="S"
    rows[-1]["safe_pass"]=False
    assert s.winner(rows)=="r03" and s.summary(rows,[])["branch"]=="M"
    rows[3]["safe_pass"]=True
    assert s.winner(rows) is None


def test_retention_only_after_three_finger_qualification():
    m,_=s.common.source()
    tr=s.r.w.b.trajectory(m)
    def make(p):
        return Retain50(m,"B",dict(xy_m=[.65,.24]),tr,"ZL",profile=p)
    a,b,c=make("p17"),make("r09"),make("r06")
    for i in range(0,22001,80):
        pk=(i,tr(0.),np.zeros(53),np.ones(2)*270)
        u=a.command(*pk,np.ones(3)*.12)
        v=b.command(*pk,np.ones(3)*.12)
        c.command(*pk,np.array([.12,0.,.12]))
        if i<=20960:
            np.testing.assert_array_equal(u,v)
        assert c.lift is None and c.stroke==BASE_STROKE
        assert BASE_STROKE<=b.stroke<=BASE_STROKE+LEVELS["r09"]
    assert a.lift==b.lift and b.stroke==pytest.approx(.026)
