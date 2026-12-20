import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
pytest.importorskip("sapien")
from tip_geometry_review import signed_max_mm


def test_radius_and_signed_face_distance():
    box = np.array([[i,j,k] for i in [-2.,2.] for j in [-2.,2.] for k in [-2.,2.]])
    planes = ConvexHull(box).equations
    assert signed_max_mm(box, planes) == pytest.approx(0.)
    assert signed_max_mm(np.array([0.,0.,0.]), planes, 1.999) == pytest.approx(-.001)
    assert signed_max_mm(np.array([1.,0.,0.]), planes, 1.2) == pytest.approx(.2)
