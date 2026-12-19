import sys
from pathlib import Path
import pytest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
import slew50 as s


def test_limited_finger_commands():
    m,_=s.t.w.source()
    tr=s.t.b.trajectory(m)
    raw=s.Whole50(m,"B",{"xy_m":[.65,.24]},tr,"ZL")
    shaped=s.Slew50(m,"B",{"xy_m":[.65,.24]},tr,"ZL")
    old=None
    clipped=0
    for i in range(0,9600,80):
        d=tr(i/9600)
        p=(i,d,np.zeros(53),np.zeros(2),np.zeros(3))
        x=raw.command(*p)
        y=shaped.command(*p)
        np.testing.assert_array_equal(np.delete(x,s.CONTROLLED),np.delete(y,s.CONTROLLED))
        if not i:
            np.testing.assert_array_equal(x,y)
        else:
            assert max(abs(y[s.CONTROLLED]-old))<=s.CAP+1e-14
            clipped+=int(not np.array_equal(x,y))
        old=y[s.CONTROLLED].copy()
    assert clipped>0
