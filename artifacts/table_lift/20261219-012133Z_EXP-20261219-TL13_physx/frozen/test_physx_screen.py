from pathlib import Path
import sys
import pytest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
pytest.importorskip("sapien")
import physx_screen as px


def test_scene_and_command_without_stepping():
    checks = px.static()
    assert checks["shapes"] == 72
    assert checks["first_command"].shape == (41,)


def test_contact_classification():
    m,_ = px.w.source()
    sensor = px.Sensors(m)
    hand = next(g for g,v in sensor.part.items() if v==0)
    foot = np.flatnonzero(m.geom_bodyid==sensor.feet[0])[0]
    row = dict(force=np.zeros(6),support=np.zeros(2),flags=np.zeros(4,bool),penetration=0.)
    px.contact_row(sensor,row,[(sensor.ball,hand,-.0001,*([0]*6),.03),
                              (foot,sensor.floor,0.,*([0]*6),289.)])
    assert row["flags"].tolist() == [False,True,False,False]
    assert row["force"][0] == .03 and row["support"][0] == 289.
