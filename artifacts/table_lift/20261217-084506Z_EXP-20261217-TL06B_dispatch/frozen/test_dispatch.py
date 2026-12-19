from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
import dispatch as x


@pytest.mark.parametrize("g",x.GROUPS)
def test_outputs(g):
    u=np.random.default_rng(20).normal(size=(1297,41))
    w=x.Output(g)
    y,mask=map(np.stack,zip(*(w.apply(i*8,v) for i,v in enumerate(u))))
    converted=x.independent(u,mask,len(u)*8-5,g)
    np.testing.assert_allclose(y,converted[::8],atol=1e-14)
    np.testing.assert_array_equal(y[:,31:],u[:,31:])
    np.testing.assert_array_equal(y[0],u[0])
    if g=="M50":
        np.testing.assert_allclose(y[13,:31],u[1:11,:31].mean(0))
    if g=="L50":
        np.testing.assert_allclose(y[20,:31],u[10,:31])
    with pytest.raises(ValueError):
        w.apply(0,u[1])
