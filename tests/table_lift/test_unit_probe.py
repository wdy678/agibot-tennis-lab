from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
pytest.importorskip("sapien")
import unit_probe as u


@pytest.mark.parametrize("mode",list(u.SCALE))
def test_unit_map(mode):
    m,_=u.r.w.source()
    tr=u.r.w.b.trajectory(m)
    d,*_=u.r.p.initial(m,tr,"smoke","B")
    plant=u.make_plant(mode)(m,d.qpos)
    checks=plant.check(d)
    assert checks["shapes"]==72 and d.time==0
