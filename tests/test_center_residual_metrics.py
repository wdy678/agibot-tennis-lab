"""Unit tests for the center residual baseline metric denominator contract."""

from __future__ import annotations

import sys

sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")
sys.path.insert(0, "scripts/mujoco_rl")

from center_residual_baseline import _summarize_episodes


def _episode(error, *, legal=True, speed=(0.3, 0.0, 0.0)):
    return {
        "contact": True,
        "net_cross": legal,
        "landed": legal,
        "legal_serve": legal,
        "net_contact": not legal,
        "landing_error": error,
        "landing_xy": [2.47 + error if error is not None else 0.0, 0.0]
        if error is not None else None,
        "release_velocity": list(speed),
    }


def test_hit_rates_use_all_complete_episodes_and_report_coverage():
    # One hit, one valid miss, and two episodes without a far-side landing.
    metrics = _summarize_episodes([
        _episode(0.10),
        _episode(0.30),
        _episode(None, legal=False),
        _episode(None, legal=False),
    ])

    assert metrics["episodes"] == 4
    assert metrics["valid_landing_episodes"] == 2
    assert metrics["landing_coverage"] == 0.5
    assert metrics["hit_15cm_rate"] == 0.25
    assert metrics["hit_20cm_rate"] == 0.25
    # Distributional statistics remain explicitly on the valid-landing subset.
    assert metrics["mean_error"] == 0.2


def test_pooled_tail_metric_is_recomputed_from_raw_episodes():
    seed0 = [_episode(0.10), _episode(0.20)]
    seed1 = [_episode(0.30), _episode(1.00)]

    per_seed_p90_average = (
        _summarize_episodes(seed0)["p90_error"]
        + _summarize_episodes(seed1)["p90_error"]
    ) / 2.0
    pooled = _summarize_episodes(seed0 + seed1)

    # A pooled P90 is a quantile of all original episodes, not an average of
    # per-seed quantiles. This guards the formal multi-seed aggregation path.
    assert pooled["p90_error"] != per_seed_p90_average
    assert abs(pooled["p90_error"] - 0.79) < 1e-12
