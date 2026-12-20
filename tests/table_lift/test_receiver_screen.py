from pathlib import Path
import sys
import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
pytest.importorskip("sapien")
import receiver_screen as a


@pytest.mark.parametrize("mode", ["g70", "g80"])
def test_dropped_frame_and_local_projection(mode):
    m, _ = a.r.w.source()
    f = a.LocalGuard("late", "smoke", m, mode)
    f.drops = (1,)
    mid = f.limits.mean(axis=1)
    f.zero = mid.copy()
    f.offset[:] = 0.
    for i in range(0, 321, 8):
        tx = mid.copy() if not i else mid + 1. if i % 80 == 0 else None
        cmd = f.update(i, tx)
        if i < 240:
            np.testing.assert_allclose(cmd, mid)
        elif i == 240:
            np.testing.assert_allclose((cmd-mid)[a.CONTROLLED], f.cap)
            assert np.max(abs(cmd-mid) - f.radius) < 1e-10
        elif i == 320:
            np.testing.assert_allclose((cmd-mid)[a.CONTROLLED], 2*f.cap)


def test_choose_only_contiguous_pairs():
    groups = a.batches()
    rows = [dict(j, safe_pass=j["scenario"] != "mixed" or j["profile"] == "g70-p17")
            for j in sum(groups, [])]
    score = a.summary(rows, groups)
    assert score["selected"] == "g70" and score["branch"] == "F"
    assert score["conditions"] == ["ideal", "mixed", "late"]
