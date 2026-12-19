from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
import closer as c
import body_rate as b


def test_distances():
    m,_=b.model()
    tr=b.trajectory(m)
    assert len(set(c.POINTS.values()))==19
    for g,mm in c.STANCES.items():
        case=b.Case(g,"smoke","B",mm)
        pose=b.setup(m,case,tr,[0,0])
        obs=dict(xy_m=b.XYZ[:2].tolist())
        ctrl=b.controller(m,case,obs,tr)
        np.testing.assert_allclose(ctrl.shift,[-mm*.001,0,0],atol=1e-12)
        assert abs(pose.qpos[0]-tr(0.)[0]-mm*.001)<1e-9
        np.testing.assert_array_equal(pose.qpos[54:57],b.XYZ)
        first=b.packet(ctrl,case,0,pose.qpos,pose.qvel,np.zeros(2),np.empty((0,3)))
        if not mm:
            ref=first
        np.testing.assert_allclose(first,ref,atol=1e-10)


def test_no_interpolation_of_success():
    fake=[dict(group=g,arm=a,bucket=k,passed=True) for g in c.STANCES for k in c.POINTS
          for a in ("AB" if k=="smoke" else "B")]
    assert c.decision(fake,[])["branch"]=="N"
    fake[3]["passed"]=False
    assert c.decision(fake,[])["preferred"]=="G30"
    assert c.decision(fake[:21],[])["branch"]=="I"
