from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
import sensor_screen as sc


def test_taxels():
    raw, force = sc.tactile(np.array([0.,.02,4.]))
    assert raw.shape == (268,) and raw.dtype == np.uint8 and raw[16] == 2 and raw[52] == 255
    assert force[1] < .02 and force[2] == 255 * sc.GRAM


def test_latency_and_masks():
    m, _ = sc.w.source()
    for g in sc.GROUPS:
        f = sc.Faults(g,"smoke",m)
        f.offset.fill(0)
        values = np.linspace(0,.02,255)
        for i in range(0,len(values)*80,8):
            t = max(0,(i-f.delay)//80)
            cmd = np.full(41,values[i//80]) if not i%80 else None
            assert f.update(i,cmd)[0] == values[t-int(t in f.drops)]
        _,_,_,feet,hand = f.sample(0,np.zeros(61),np.zeros(59),np.ones(2),np.ones(6))
        assert (not feet.any()) == (g == "footless")
        assert (not hand.any()) == (g == "blind")
