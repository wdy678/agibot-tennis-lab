import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
pytest.importorskip("sapien")
from contact_replay import bounds, summarize


def test_window_cannot_require_more_commands():
    record = dict(bucket="p00", steps=32310, safe_pass=False, failures=["H_lost"], off=21300)
    assert bounds(record)==(32310,32318)
    with pytest.raises(AssertionError):
        bounds(dict(record,steps=32312))


def test_windows_are_never_new_successes():
    rows = [dict(tripod_ms=.25)]*5
    assert summarize(rows)["recovered"]==4
    assert summarize(rows[:-1])["branch"]=="incomplete"
    assert summarize(rows[:-1]+[dict(tripod_ms=None)])["branch"]=="M"
