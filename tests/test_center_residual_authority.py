"""Deterministic unit tests for the paired authority aggregation."""

from __future__ import annotations

import sys

import pytest

sys.path.insert(0, "scripts/mujoco_rl")

from eval_center_residual_authority import audit_pairing, hindsight_oracle, paired_summary


def ep(x, y=0.0, *, legal=True, net=False, release_x=1.0):
    error = (x * x + y * y) ** 0.5 if legal else None
    return {
        "release_time": 0.2,
        "release_position": [release_x, 0.0, 1.0],
        "release_velocity": [0.3, 0.0, -0.1],
        "landing_xy": [2.47 + x, y] if legal else None,
        "landing_error": error,
        "contact": True,
        "legal_serve": legal,
        "net_contact": net,
        "failure_reason": "" if legal else "hit_net",
    }


def test_pairing_requires_identical_release_and_zero_outcome():
    records = [ep(0.1), ep(0.2)]
    result = audit_pairing(records, [dict(x) for x in records], compare_outcome=True)
    assert result["passed"]
    changed = [dict(x) for x in records]
    changed[1] = dict(changed[1], release_time=0.2001)
    with pytest.raises(RuntimeError, match="release_time"):
        audit_pairing(records, changed, compare_outcome=False)


def test_paired_summary_uses_all_episodes_for_hit_and_valid_pairs_for_xy():
    zero = [ep(0.20), ep(0.10), ep(0.30, legal=False)]
    moved = [ep(0.10), ep(0.20), ep(0.05)]
    result = paired_summary(zero, moved, bootstrap_seed=0)
    assert result["paired_episodes"] == 3
    assert result["valid_landing_pairs"] == 2
    assert result["valid_landing_pair_coverage"] == pytest.approx(2 / 3)
    assert result["delta_landing_xy_mean_m"][0] == pytest.approx(0.0)
    # zero has one hit, moved has two; denominator is all three complete eps.
    assert result["delta_hit15_rate"] == pytest.approx(1 / 3)


def test_hindsight_oracle_is_an_explicit_upper_bound():
    raw = {
        "zero": [ep(0.20), ep(0.10)],
        "minus": [ep(0.05), ep(0.30)],
    }
    result = hindsight_oracle(raw, ["zero", "minus"])
    assert result["label"] == "hindsight_only_not_deployable"
    assert result["hit_15cm_rate"] == 1.0
    assert result["mean_error_m"] == pytest.approx(0.075)
    assert result["selection_counts"] == {"minus": 1, "zero": 1}
