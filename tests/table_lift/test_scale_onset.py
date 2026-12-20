from pathlib import Path
import sys

import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
pytest.importorskip("sapien")
import scale_onset as a


def test_matching_hulls():
    m,_=a.r.w.source()
    for digit in a.t.TIPS:
        v=a.t.scene_data(m,digit)
        for length,cook,pcm in a.CASES.values():
            tip=a.hull(v['mesh'],length,cook,1.5)
            assert a.t.error(np.asarray(tip.vertices*tip.scale,float)/length,v['cooked'])<=1e-6
            assert tip.contact_offset/length==pytest.approx(.00005)


def test_no_partial_acceptance():
    assert len({j["key"] for j in a.jobs()})==33
    orig={e['key']:e for e in a.read(a.TL17/'episodes.json')}
    rows=[]
    for j in a.jobs():
        mode=j["mode"]
        if mode in a.CASES:
            mode="P_mesh" if mode==a.REFERENCE else "S_cooked"
        rows.append(dict(j,depth_mm=orig[j["digit"]+"_"+mode]["depth_mm"]))
    assert a.stats(rows[:-1])["branch"]=="incomplete"
    assert a.stats(rows)["selected"]=="L1K10P1"
    for x in rows:
        if x['key'].startswith('ring_L'):
            x['depth_mm']=None
    assert a.stats(rows)['branch']=='incomplete'
