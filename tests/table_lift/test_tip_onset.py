import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
pytest.importorskip("sapien")
import tip_onset as t
from hand_bundle_check import reorder, inspect_hand


def test_bundle_and_both_orderings():
    m,_=t.r.w.source()
    hand=inspect_hand(m,t.audit.BUNDLE)
    assert len(hand["meshes"]) == 17 and len(hand["mimic"]) == 6
    assert hand["differences"] == 29
    for target,source,indices in [("file_order","model_order","model_to_file_indices"),
                                  ("model_order","file_order","file_to_model_indices")]:
        assert [hand[source][i] for i in hand[indices]]==hand[target]
    with pytest.raises(ValueError):
        reorder(["a","a"],["a","b"])
    with pytest.raises(ValueError):
        reorder(["a","b"],["a","x"])


def test_normal_and_probe():
    m,_=t.r.w.source()
    for finger in t.TIPS:
        z=t.scene_data(m,finger)
        np.testing.assert_allclose(np.linalg.norm(z["axis"]),1.)
        p=t.audit.point_to_hull(z["mesh"],z["start"])
        np.testing.assert_allclose(np.linalg.norm(z["start"]-p),t.RADIUS+t.STANDOFF,atol=1e-9)


def test_branch():
    rows=[dict(**j,observed=True,depth_mm=.001) for j in t.jobs()]
    assert t.stats(rows)["branch"]=="S"
    assert t.stats(rows[:-1])["branch"]=="incomplete"
    rows[-1].update(observed=False,depth_mm=None)
    assert t.stats(rows)["branch"]=="F"
    rows[1]["depth_mm"]=.1
    assert t.stats(rows)["branch"]=="incomplete"
