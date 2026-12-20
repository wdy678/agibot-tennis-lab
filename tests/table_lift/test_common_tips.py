from pathlib import Path
import sys
import pytest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
pytest.importorskip("sapien")
import common_tips as c


def test_unchanged_clearance():
    m,_=c.source()
    base,_=c.BASE_SOURCE()
    original,common=c.Sensors(base),c.CommonSensors(m)
    assert len(common.part)==40 and len(common.gs)==37
    np.testing.assert_array_equal(original.radii,common.radii)
    for model,sensor in ((m,common),(base,original)):
        d,*_=c.r.p.initial(model,c.r.w.b.trajectory(model),"smoke","B")
        row,_=sensor.read(d)
        if model is m:
            clear=row["clearance"]
        else:
            np.testing.assert_array_equal(clear,row["clearance"])


def test_physx_filters_and_contact_locations():
    m,_=c.source()
    d,*_=c.r.p.initial(m,c.r.w.b.trajectory(m),"smoke","B")
    plant=c.CommonPlant(m,d.qpos)
    assert plant.check(d)["shapes"]==75 and d.time==0
    for mesh,s in c.ids(m):
        shape,=[sh for sh,g in plant.geometry.items() if g==s]
        np.testing.assert_allclose(shape.local_pose.p,m.geom_pos[s],atol=1e-8)
        assert shape.radius==pytest.approx(.002)


def test_mujoco_local_ball_contacts_only_proxy():
    from servo import XYZ,POSES
    m,_=c.source()
    d=c.mj.MjData(m)
    d.qpos[:54]=POSES[200]
    ball=m.geom("pingpong_ball").id
    d.qpos[54:57]=XYZ
    c.mj.mj_forward(m,d)
    centers=[d.geom_xpos[s].copy() for g,s in c.ids(m)]
    for (mesh,sphere),center in zip(c.ids(m),centers):
        unit=(XYZ-center)/np.linalg.norm(XYZ-center)
        d.qpos[54:57]=center+.0219*unit
        c.mj.mj_forward(m,d)
        active=[set([x.geom1,x.geom2]) for x in d.contact]
        assert {sphere,ball} in active and {mesh,ball} not in active
