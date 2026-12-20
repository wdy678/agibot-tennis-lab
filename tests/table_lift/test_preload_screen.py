from pathlib import Path
import sys
import pytest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
pytest.importorskip("sapien")
import preload_screen as a


def test_wait_and_qualify():
    m,_=a.r.w.source()
    tr=a.r.w.b.trajectory(m)
    s=a.Qualified(m,"B",dict(xy_m=[.65,.24]),tr,"ZL",level=.017)
    for i in range(0,20961,80):
        s.command(i,tr(0.),np.zeros(53),np.ones(2)*270,np.ones(3)*.11)
        assert (s.lift is None)==(i<20960)
