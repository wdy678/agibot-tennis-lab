"""Static checks only. No dynamics sampling."""
import sys
from pathlib import Path
import numpy as np
import mujoco as mj
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
from visual_run import scene, evaluate_frame, initial, GuidedServo, XYZ, POINTS, PLAN
from locate import locate, camera_view, capture


def test_unique_silhouette_required():
    im=np.zeros((480,640,3),dtype=np.uint8)
    with pytest.raises(ValueError):
        locate(im)
    yy,xx=np.indices(im.shape[:2])
    for x in (150,450):
        im[(xx-x)**2+(yy-240)**2<40**2]=[243,124,26]
    with pytest.raises(ValueError):
        locate(im)


def test_shift_preserves_distance_and_motion():
    shift=np.array([.007,-.014,0.])
    r=dict(ball=XYZ+shift,palm=XYZ+shift+[0.,0.,.13])
    v=evaluate_frame(r,shift)
    np.testing.assert_allclose(v["ball"],XYZ)
    np.testing.assert_allclose(v["palm"]-v["ball"],r["palm"]-r["ball"])
    np.testing.assert_allclose(r["ball"],XYZ+shift)


def test_known_rgb_positions_not_in_screen():
    m,_=scene()
    d=initial(m,"center")
    with camera_view(m) as camera:
        for offset in [(-8,-21),(6,22),(9,-19),(-9,22),(0,0)]:
            assert offset not in POINTS.values()
            d.qpos[54:56]=XYZ[:2]+np.asarray(offset)/1000
            mj.mj_forward(m,d)
            rgb=capture(camera,d)
            estimate=locate(rgb)
            assert np.linalg.norm(estimate["xy_m"]-d.qpos[54:56])<.0005
            assert d.time==0


def test_kinematics_and_no_horizontal_truth_feedback():
    m,_=scene()
    d=initial(m,"center")
    for xy in [(-.011,-.026),(.011,-.026),(-.011,.026),(.011,.026)]:
        observation=dict(xy_m=XYZ[:2]+xy)
        cmds=[]
        for shift in (.006,-.013):
            servo=GuidedServo(m,"B",observation)
            d.qpos[54:56]=XYZ[:2]+shift
            mj.mj_forward(m,d)
            cmds.append(servo.control(d,8400,None,np.zeros(2),np.zeros(3)))
            np.testing.assert_allclose(servo.commanded_center[:2],observation["xy_m"])
        assert np.array_equal(*cmds)
    assert len(PLAN)==10 and len(set(POINTS.values()))==9

