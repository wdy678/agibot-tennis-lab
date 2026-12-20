"""Offline evidence tests for TL20, independent of ROS and the simulator."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
from retain_trace import DEFAULT, check, timing


def test_shared_tl20_results():
    check(DEFAULT)


@pytest.mark.parametrize("domain, offset", [("S", 1), ("P", 0)])
def test_dip_between_packets_defers_permission(domain, offset):
    forces = np.zeros((19000, 6))
    forces[17600:, [0, 1, 3]] = .05
    first, _, _ = timing(forces, domain, 17920)
    assert first == 17800
    forces[17760-offset+1, 0] = 0.
    first, minima, dips = timing(forces, domain, 17920)
    assert first == (17968 if domain == "P" else 17960)
    assert minima[0] == 0 and dips.tolist() == [1, 0, 0]
    forces[17760-offset, 0] = 0.
    with pytest.raises(AssertionError):
        timing(forces, domain, 17920)
