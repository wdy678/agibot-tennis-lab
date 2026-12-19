#!/usr/bin/env python3
"""A0 success-criteria tests (contract §8.1.6): every synthetic negative must
fail with the expected reason, and the positive control must pass."""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "source" / "agibot_tennis_lab"))

from agibot_tennis_lab.mujoco_envs.tasks import left_hand_pickup_cfg as cfg
from agibot_tennis_lab.mujoco_envs.pickup import criteria


def test_all_synthetic_samples():
    res = criteria.run_synthetic_checks()
    bad = [r for r in res["results"] if not r["ok"]]
    assert res["ok"], bad
    assert len(res["results"]) == 16


def test_positive_control_passes():
    sample = next(s for s in criteria.synthetic_samples()
                  if s["name"] == "positive_hold")
    verdict = criteria.evaluate_episode(sample["record"])
    assert verdict["passed"]
    assert verdict["reasons"] == []
    assert verdict["metrics"]["max_hold_window_s"] >= cfg.SUCCESS_HOLD_TIME_S


def test_missing_contact_fails():
    sample = next(s for s in criteria.synthetic_samples()
                  if s["name"] == "ball_resting_on_table")
    verdict = criteria.evaluate_episode(sample["record"])
    assert not verdict["passed"]
    assert "no_contact_event" in verdict["reasons"]


def test_c0_c1_expectations():
    for name, reason in (("C0_open_hand", "no_contact_event"),
                         ("C1_no_lift", "no_separation_event")):
        sample = next(s for s in criteria.synthetic_samples() if s["name"] == name)
        verdict = criteria.evaluate_episode(sample["record"])
        assert not verdict["passed"], name
        assert reason in verdict["reasons"], (name, verdict["reasons"])


def test_unknown_phase_label_fails():
    sample = next(s for s in criteria.synthetic_samples()
                  if s["name"] == "positive_hold")
    record = {k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v
              for k, v in sample["record"].items()}
    record["phase"] = record["phase"].astype(object)
    record["phase"][40] = "teleport"
    verdict = criteria.evaluate_episode(record)
    assert not verdict["passed"]
    assert "bad_phase_order" in verdict["reasons"]


def test_missing_key_raises_record_error():
    sample = next(s for s in criteria.synthetic_samples()
                  if s["name"] == "positive_hold")
    record = {k: v for k, v in sample["record"].items() if k != "time_s"}
    verdict = criteria.evaluate_episode(record)
    assert not verdict["passed"]
    assert verdict["reasons"] == ["bad_record"]


def test_slip_window_must_start_at_lift():
    """A ball that slips >1 cm after lift and then rests must not pass."""
    sample = next(s for s in criteria.synthetic_samples()
                  if s["name"] == "ball_slip_gt_1cm")
    verdict = criteria.evaluate_episode(sample["record"])
    assert not verdict["passed"]
    assert "slip_exceeds" in verdict["reasons"]


if __name__ == "__main__":
    for fn in list(globals().values()):
        if callable(fn) and getattr(fn, "__name__", "").startswith("test_"):
            fn()
            print("ok", fn.__name__)
