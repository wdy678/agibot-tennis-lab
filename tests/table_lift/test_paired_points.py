import sys
from pathlib import Path

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
pytest.importorskip("sapien")
import paired_points as p


def test_coverage_and_counterexample():
    groups = p.batches()
    rows = [dict(j, safe_pass=True) for j in sum(groups, [])]
    assert len(set(j["key"] for j in rows)) == 12
    assert p.summary(rows, groups)["branch"] == "S"
    assert p.summary(rows[:-1], groups)["branch"] == "F"
    rows[-1]["safe_pass"] = False
    assert p.advance(rows) and len(p.summary(rows, groups)["matched"]) == 4
    rows[2]["safe_pass"] = False
    assert not p.advance(rows)
