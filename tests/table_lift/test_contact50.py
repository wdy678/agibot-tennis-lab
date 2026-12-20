import sys
from pathlib import Path
import pytest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
from contact50 import Contact50
import whole50_run as w


def test_bounded_closure_latch():
    m,_=w.source()
    tr=w.b.trajectory(m)
    def make(arm):
        return Contact50(m,arm,dict(xy_m=[.65,.24]),tr,"ZL",profile="mid")
    open_hand=make("A")
    assert np.array_equal(open_hand.close(2.8,np.zeros(3)),open_hand.open)
    s=make("B")
    s.close(2.76,np.zeros(3))
    assert s.extra==0
    s.close(2.80,np.array([.1,.04,.01]))
    assert s.extra==.024
    s.close(2.82,np.ones(3)*.04)
    s.close(2.84,np.zeros(3))
    assert s.locked and s.extra==.024
    s=make("B")
    for j in range(20):
        s.close(2.80+j*.02,np.zeros(3))
    assert s.extra==.18
