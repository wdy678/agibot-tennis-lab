import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
from reach_run import Sequence, PREFIX, XYZ


def handover():
    g=Sequence("B")
    row=dict(ball=XYZ,palm=XYZ,flags=[True,False,False,False],support=np.ones(2),
             penetration=0.,force=np.zeros(6),feet=np.zeros((2,3)),forecast=.005,
             clearance=[.005]*6)
    assert not g.check(0,row)
    g.pre.n=PREFIX-2
    assert not g.check(PREFIX-1,row)
    return g,row


def test_foot_origin_preserved():
    g,row=handover()
    row["feet"][0,0]=.009
    assert not g.check(PREFIX,row)
    row["feet"][0,0]=.0101
    assert g.check(PREFIX+1,row) and g.pick.reasons==["W_foot"]


def test_missing_spans_handover():
    g,row=handover()
    g.pre.missing[1]=199
    row["support"][1]=0
    assert g.check(PREFIX,row) and g.pick.reasons==["W_support"]


def test_no_hand_contact_on_reach():
    g,row=handover()
    row["flags"][1]=True
    g.pre.n-=1
    assert g.check(PREFIX-1,row) and g.pre.reasons==["W_open"]
