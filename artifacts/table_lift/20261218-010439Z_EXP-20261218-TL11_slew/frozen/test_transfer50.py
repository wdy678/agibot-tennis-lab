import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
import transfer50 as t


def test_design():
    assert len(t.plan())==len(set(x["key"] for x in t.plan()))==60
    assert len(t.NINE)==9 and len(t.NEW)==6 and len(t.BIAS)==4
    assert len(set(list(t.NEW.values())+list(t.w.POINTS.values())))==25
    assert t.summary([])["branch"]=="I"


def test_denominators():
    eps=[dict(**e,passed=True,failures=[]) for e in t.plan()]
    assert t.summary(eps)["branch"]=="S"
    eps[-1].update(passed=False,failures=["G_lost"])
    assert t.summary(eps)["groups"]["T_bias"]["n"]==4
    eps[5].update(passed=False,failures=["K_ik"])
    assert t.summary(eps)["branch"]=="D"
    eps[4].update(passed=False,failures=["K_ik"])
    assert t.summary(eps)["branch"]=="C"
    eps[0].update(passed=False,failures=["E_effort"])
    assert t.summary(eps)["branch"]=="F"
    with pytest.raises(AssertionError):
        t.summary([eps[0]]*2)
