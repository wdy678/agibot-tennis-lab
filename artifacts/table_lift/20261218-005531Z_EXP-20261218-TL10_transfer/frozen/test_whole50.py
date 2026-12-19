from pathlib import Path
import sys
import gzip
import json

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
from whole50 import Whole50, Receiver
pytest.importorskip("rclpy")
import whole50_run as w
from hope_pick import synthetic, locate, STAMP, replay


def test_pose_and_cdr(tmp_path):
    nominal=np.array([0.,0.,1.055])
    q=np.r_[.01,0,1.055,1.,0.,0.,0.]
    pair=synthetic(w.XYZ,q)
    obs=locate(pair,STAMP,nominal)
    np.testing.assert_allclose(obs["world_m"],[.06,-.5225,.02])
    np.testing.assert_allclose(obs["xy_m"],[.65,.24])
    p=tmp_path/"messages.jsonl.gz"
    with gzip.open(p,"wt") as f:
        for r in pair:
            f.write(json.dumps(r)+"\n")
    assert list(replay(p,nominal))==[obs]
    for bad in ([],pair[:1],pair[:1]*2,synthetic(w.XYZ,q,stamp=0),synthetic(w.XYZ,q*2),
                synthetic(w.XYZ+np.array([0,0,.01]),q),synthetic(w.XYZ,q,stamp=STAMP+10000001),
                synthetic(w.XYZ,q,stamp=STAMP-100000001),synthetic(w.XYZ,q,stamp=STAMP-20000001)[:1]+pair[1:]):
        with pytest.raises(ValueError):
            locate(bad,STAMP,nominal)


def test_receiver():
    a=np.ones(41)
    for mode in w.MODES:
        r=Receiver(mode)
        for i in range(0,240,8):
            x=r.update(i,None if i%80 else a*(i//80))
            expected=max(0,i/80-1) if w.MODES[mode][1] else i//80
            np.testing.assert_allclose(x,a*expected)
        with pytest.raises(ValueError):
            r.update(248,None)


def test_only_one_proprioceptive_sample():
    m,_=w.source()
    tr=w.b.trajectory(m)
    d=w.b.setup(m,w.b.Case("ZL","smoke","B",10),tr,[0,0])
    s=Whole50(m,"B",w.observe(d,tr,(0,0))[1],tr,"ZL")
    v=w.sample(0,d.qpos,d.qvel,np.zeros(2),np.zeros(6))
    for bad in [(0,d.qpos,*v[2:]),(*v[:-1],np.zeros((80,3))),(*v[:-1],np.ones(3)*np.nan)]:
        with pytest.raises(ValueError):
            s.command(*bad)
    assert s.command(*v).shape==(41,)
    with pytest.raises(ValueError):
        s.command(8,*v[1:])
