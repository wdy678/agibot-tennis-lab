from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
pytest.importorskip("sapien")
import inside_probe as c


@pytest.mark.parametrize("mode",list(c.MODES))
def test_inside(mode):
    m,_=c.r.w.source()
    tr=c.r.w.b.trajectory(m)
    d,*_=c.r.p.initial(m,tr,"smoke","B")
    plant=c.make_plant(mode)(m,d.qpos)
    checks=plant.check(d)
    assert checks["shapes"]==(72 if mode=="stock" else 75) and d.time==0
    assert all(v["clearance_mm"]>0 and v["nominal_gap_mm"]>0 for v in checks["pads"].values())
