from pathlib import Path
import sys
import pytest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
pytest.importorskip("sapien")
import steady_grip as st


def test_steady_needs_tripod():
    m,_=st.r.w.source()
    tr=st.r.w.b.trajectory(m)
    s=st.Steady(m,"B",dict(xy_m=[.65,.24]),tr,"ZL",profile="medium")
    assert np.array_equal(s.close(2.80,np.ones(3)),s.close(2.90,np.zeros(3)))
    assert s.lift is None
    assert max(s.phi)<1.05
