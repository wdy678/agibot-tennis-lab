from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
import body_rate as b


def test_boundaries():
    m, names = b.model()
    assert m.nu==41 and names[30]=="right_ankle_roll_joint" and names[31]=="L_thumb_roll_joint"
    assert len(set(c.key for c in b.design()))==12
    assert b.PREFIX==9600 and b.PREFIX%80==0


@pytest.mark.parametrize("g,p",[("C500",8),("D50",80)])
def test_transport(g,p):
    w=b.Transport(g)
    q=np.random.default_rng(0).normal(size=(1214,41))
    res,mask=map(np.stack,zip(*(w.apply(i*8,x) for i,x in enumerate(q))))
    trace=b.reconstruct(q,mask,len(q)*8-3,p)
    np.testing.assert_array_equal(trace[::8],res)
    np.testing.assert_array_equal(res[:,31:],q[:,31:])
    np.testing.assert_array_equal(res[1200,:],q[1200])
    mask[1201,0]=not mask[1201,0]
    with pytest.raises(AssertionError):
        b.reconstruct(q,mask,len(q)*8,p)
    for i,v in [(w.next+8,q[0]),(w.next,np.ones(31)),(w.next,np.full(41,np.nan))]:
        with pytest.raises(ValueError):
            w.apply(i,v)
