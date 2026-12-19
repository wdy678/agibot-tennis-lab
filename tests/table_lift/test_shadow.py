import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
from shadow import baseline,check


def test_block_bad_timing_and_joint_order():
    m,_=baseline()
    z=dict(joints=np.array([m.joint(j).name for j in range(1,48)]),time_ns=np.array([0,2000000]),
           pressure_ns=np.arange(8)*250000,q=np.tile(m.qpos0[:54],(2,1)),
           v=np.zeros((2,53)),support_N=np.zeros((2,2)),pressure_N=np.zeros((8,3)),xy_m=np.array([.66,.24]))
    check(m,z)
    for field,bad in (("joints",z["joints"][::-1]),("time_ns",np.array([0,4000000])),
                      ("pressure_ns",z["pressure_ns"]+1),("pressure_N",np.zeros((7,3)))):
        with pytest.raises(ValueError):
            check(m,dict(z,**{field:bad}))
