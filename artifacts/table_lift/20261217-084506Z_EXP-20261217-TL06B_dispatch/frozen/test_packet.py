import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
from packet_run import baseline,trajectory,PacketServo,DESIGN
from reach import standing, PREFIX
from servo import XYZ


def test_packets():
    m,_=baseline()
    tr=trajectory(m)
    d=standing(m,tr)
    s=PacketServo(m,"B",dict(xy_m=XYZ[:2]),tr)
    assert len(DESIGN)==5
    with pytest.raises(ValueError):
        s.command(0,d.qpos,d.qvel,np.zeros(2),np.empty((0,3)))
    u=s.command(0,d.qpos[:54],d.qvel[:53],np.zeros(2),np.empty((0,3)))
    assert np.isfinite(u).all()
    np.testing.assert_allclose(d.qfrc_bias[:53],s.robot.qfrc_bias[:53],atol=1e-10)
    for i,f in [(8,np.full((8,3),np.nan)),(8,-np.ones((8,3))),(16,np.zeros((8,3)))]:
        with pytest.raises(ValueError):
            s.command(i,d.qpos[:54],d.qvel[:53],np.zeros(2),f)


def test_no_ball_input_and_tripod():
    m,_=baseline()
    tr=trajectory(m)
    d=standing(m,tr)
    res=[]
    for h in [.70,1.0]:
        s=PacketServo(m,"B",dict(xy_m=XYZ[:2]),tr)
        s.robot.qpos[56]=h
        s.next_tick=PREFIX+11200
        s.tripod=199
        res.append(s.command(s.next_tick,d.qpos[:54],d.qvel[:53],np.ones(2),np.full((8,3),.03)))
        assert s.lift==11192
    np.testing.assert_array_equal(*res)
