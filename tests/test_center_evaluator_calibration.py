"""EXP-20261118-009: the evaluator-calibration statistics must be honest and frozen.

These tests use synthetic episode records only -- no simulation -- because what is being
checked is the arithmetic and the refusal behaviour the contract pre-registered:

  1. zero-versus-zero is compared with independent-sample inference, and its CI covers
     zero when the two arms really agree (EXP-008's same-seed pair could not show this);
  2. the checkpoint ranking is safety-first, deterministic, and breaks ties toward the
     smaller residual;
  3. Hit@K keeps every complete episode in its denominator, so a no-landing episode
     counts as a miss;
  4. the branch table lands where contract 009 section 9 says it should;
  5. the tool refuses held-out seeds, unregistered seeds, short buckets and corrupt
     records.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/mujoco_rl"))

import numpy as np
import pytest

import calibrate_center_evaluator as tool

EPISODES = 100


def _ep(error, x, y=0.0, *, safe=True) -> dict:
    landed = error is not None
    return {
        "contact": True,
        "net_cross": True,
        "landed": landed,
        "legal_serve": safe,
        "net_contact": False,
        "failure_reason": None if safe else "net",
        "landing_xy": [x, y] if landed else [float("nan"), float("nan")],
        "landing_error": error,
        "release_position": [0.1, 0.2, 1.0],
        "release_velocity": [0.3, 0.0, -0.4],
        "release_time": 1.234,
        "prestrike_ball_pos": [0.2, 0.2, 1.0],
        "prestrike_ball_vel": [0.3, 0.0, -0.5],
        "post_release_hand_contacts": 0,
        "residual_authorized_steps": [],
        tool.LEAK_KEY: 0.0,
        tool.EPISODE_DIAGNOSTIC_KEY: 0.1,
    }


def _errors(offset: float = 0.05) -> list:
    """100 deterministic episodes: every 10th never landed, 45 of the rest hit 15 cm."""
    return [None if index % 10 == 0 else float(offset + 0.002 * index) for index in range(EPISODES)]


def _arm(errors, shift: float = 0.0) -> list[dict]:
    return [
        _ep(None, float("nan")) if error is None else _ep(error, 2.47 + shift, 0.01 * shift)
        for error in errors
    ]


def _manifest(dev_seed: int, env_hash: str = "a" * 64) -> dict:
    return {
        "contract": tool.CONTRACT_ID,
        "status": "complete",
        "git_available": False,
        "command": f"python calibrate_center_evaluator.py --mode seed --seed {dev_seed}",
        "protocol": {"dev_seed": dev_seed},
        "input_sha256": {
            "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py": env_hash,
            **{f"extra/{index}": "b" * 64 for index in range(8)},
        },
    }


def _seed_dirs(positive_shift=0.30, zero_b_errors=None):
    errors = _errors()
    return {
        dev_seed: {
            "zero_a": _arm(errors),
            "zero_b": _arm(zero_b_errors if zero_b_errors is not None else errors),
            "positive_late": _arm(errors, shift=positive_shift),
        }
        for dev_seed in tool.DEV_SEEDS
    }


def test_independent_difference_covers_zero_only_when_the_arms_agree():
    a = np.linspace(0.1, 0.3, 100)
    same = tool.independent_diff_ci(a, a + 1e-6, 8000)
    assert same["ci95"][0] <= 0.0 <= same["ci95"][1]
    moved = tool.independent_diff_ci(a, a + 0.05, 8000)
    assert moved["ci95"][0] > 0.0
    # The floor statistic must not be paired: each arm is resampled on its own.
    assert moved["n_reference"] == 100 and moved["n_replicate"] == 100


def test_independent_difference_is_reproducible():
    a, b = np.arange(50.0), np.arange(50.0) + 0.2
    assert tool.independent_diff_ci(a, b, 8123) == tool.independent_diff_ci(a, b, 8123)


def test_hits_treat_a_missing_landing_as_a_miss_not_a_gap():
    hits = tool._hits([_ep(0.10, 2.47), _ep(None, None), _ep(0.40, 2.10)])
    assert hits.tolist() == [1.0, 0.0, 0.0]
    assert float(hits.mean()) == pytest.approx(1.0 / 3.0)


def test_ranking_is_safety_first_deterministic_and_prefers_the_smaller_residual():
    rows = [
        {"condition": "unsafe_but_accurate", "safe": False, "hit_15cm_rate": 0.90,
         "mean_error": 0.01, "p90_error": 0.02, "residual_budget_rad": 0.0},
        {"condition": "safe_wide", "safe": True, "hit_15cm_rate": 0.40,
         "mean_error": 0.18, "p90_error": 0.30, "residual_budget_rad": 0.0},
        {"condition": "safe_same_tight", "safe": True, "hit_15cm_rate": 0.40,
         "mean_error": 0.18, "p90_error": 0.30, "residual_budget_rad": 0.015},
    ]
    order = tool.rank_conditions(rows)
    assert order == ["safe_wide", "safe_same_tight", "unsafe_but_accurate"]
    assert tool.rank_conditions([dict(row) for row in rows]) == order


def test_branch_is_evaluator_valid_only_when_the_floor_sits_under_the_meig():
    result = tool.aggregate(_seed_dirs(), EPISODES, {
        seed: _manifest(seed) for seed in tool.DEV_SEEDS
    })
    assert result["hard_gates"]["1_coverage_3x3x100"] is True
    assert result["hard_gates"]["4_zero_vs_zero_covers_zero"] is True
    assert result["hard_gates"]["6_floor_below_meig"] is True
    assert result["decision"]["branch"] == "evaluator_valid"
    assert result["raw_episode_count"] == 900


def test_branch_is_too_noisy_when_the_replicate_spread_reaches_the_meig():
    noisy = _seed_dirs(zero_b_errors=_errors(offset=0.02))
    assert abs(
        float(np.mean(tool._hits(noisy[tool.DEV_SEEDS[0]]["zero_b"])))
        - float(np.mean(tool._hits(noisy[tool.DEV_SEEDS[0]]["zero_a"])))
    ) >= tool.MEIG_HIT15
    result = tool.aggregate(noisy, EPISODES, {seed: _manifest(seed) for seed in tool.DEV_SEEDS})
    assert result["hard_gates"]["6_floor_below_meig"] is False
    assert result["decision"]["branch"] == "too_noisy"


def test_branch_is_negative_when_the_positive_control_is_invisible():
    result = tool.aggregate(_seed_dirs(positive_shift=0.0), EPISODES, {
        seed: _manifest(seed) for seed in tool.DEV_SEEDS
    })
    assert result["hard_gates"]["5_positive_control_detected"] is False
    assert result["decision"]["branch"] == "positive_control_not_detected"


def test_manifest_gate_fails_on_a_divergent_environment_hash():
    result = tool.aggregate(_seed_dirs(), EPISODES, {
        seed: _manifest(seed, env_hash="c" * 64 if index else "a" * 64)
        for index, seed in enumerate(tool.DEV_SEEDS)
    })
    assert result["hard_gates"]["8_manifest_complete"] is False
    assert result["protocol_invalid"] is True
    assert result["decision"]["branch"] == "protocol_invalid"


def test_corrupt_landing_record_is_refused_by_the_coverage_gate():
    dirs = _seed_dirs()
    broken = dirs[tool.DEV_SEEDS[0]]["zero_a"][3]
    broken["landing_xy"] = [2.47, 0.0]  # a finite landing with no recorded error
    broken["landing_error"] = None
    with pytest.raises(RuntimeError, match="half-recorded landing"):
        tool.aggregate(dirs, EPISODES, {seed: _manifest(seed) for seed in tool.DEV_SEEDS})


def test_short_bucket_is_refused_as_a_coverage_failure():
    dirs = _seed_dirs()
    dirs[tool.DEV_SEEDS[1]]["positive_late"] = dirs[tool.DEV_SEEDS[1]]["positive_late"][:99]
    with pytest.raises(RuntimeError, match="episodes, expected"):
        tool.aggregate(dirs, EPISODES, {seed: _manifest(seed) for seed in tool.DEV_SEEDS})


def test_held_out_and_unregistered_seeds_are_refused():
    for seed in tool.HELD_OUT_SEEDS:
        with pytest.raises(RuntimeError, match="held-out"):
            tool.check_seed_allowed(seed, "test")
    with pytest.raises(RuntimeError, match="not in the frozen"):
        tool.check_seed_allowed(64104, "test")
    tool.check_seed_allowed(64101, "dev")
    tool.check_seed_allowed(64201, "independent replicate")


def test_independent_sample_size_matches_the_measured_bootstrap_floor():
    # The theory must reproduce the 12 pp floor judgement, and the 128 ep/seed
    # recommendation the first report made must come out as insufficient.
    assert tool.required_n_per_arm(tool.MEIG_HIT15, 0.48) == 768
    assert tool.independent_halfwidth(300, 0.48) == pytest.approx(0.0800, abs=1e-3)
    assert tool.independent_halfwidth(128 * 3, 0.48) > tool.MEIG_HIT15
    plan = tool.noise_floor_planning(0.47, 0.49, episodes_per_condition=100, seed_count=3)
    assert plan["episodes_per_arm_required"] == 768
    assert plan["episodes_per_seed_per_arm_required"] == 256
    assert plan["episodes_total_both_arms_required"] == 1536
    assert plan["episodes_per_arm_as_sampled"] == 300
    assert plan["claim_128_per_seed_reaches_5pp"] is False
    with pytest.raises(ValueError, match="positive"):
        tool.independent_halfwidth(0, 0.48)
    with pytest.raises(ValueError, match="interior"):
        tool.required_n_per_arm(0.0, 0.48)


def test_uncompared_outcome_is_never_reported_as_landing_agreement():
    audit = {
        "max_release_delta": {"release_time": 0.0},
        "max_landing_delta": 0.0,
        "outcome_mismatches": 0,
        "passed": True,
    }
    skipped = tool.annotate_pairing(audit, compare_outcome=False)
    assert skipped["outcome_comparison_skipped"] is True
    assert skipped["max_landing_delta"] is None
    assert skipped["outcome_mismatches"] is None
    assert "NOT computed" in skipped["outcome_fields_meaning"]
    # the release-state evidence the pairing claim is allowed to make survives
    assert skipped["max_release_delta"] == audit["max_release_delta"]
    assert audit["max_landing_delta"] == 0.0  # input untouched
    compared = tool.annotate_pairing({"max_landing_delta": 0.02, "outcome_mismatches": 3},
                                     compare_outcome=True)
    assert compared["outcome_comparison_skipped"] is False
    assert compared["max_landing_delta"] == 0.02
    assert compared["outcome_mismatches"] == 3
    assert "outcome_fields_meaning" not in compared


def test_aggregate_pairing_record_marks_the_outcome_comparison_skipped():
    result = tool.aggregate(_seed_dirs(), EPISODES, {
        seed: _manifest(seed) for seed in tool.DEV_SEEDS
    })
    for dev_seed in tool.DEV_SEEDS:
        pairing = result["per_seed"][str(dev_seed)]["positive_vs_zero_pairing"]
        assert pairing["outcome_comparison_skipped"] is True
        assert pairing["max_landing_delta"] is None
        assert pairing["passed"] is True
    pooled = result["pairing"]["per_seed"][str(tool.DEV_SEEDS[0])]
    assert pooled["outcome_comparison_skipped"] is True


def test_frozen_design_constants_match_the_contract():
    assert tool.EPISODES_PER_CONDITION == 100
    assert tool.DEV_SEEDS == (64101, 64102, 64103)
    assert tool.INDEPENDENT_SEED_OFFSET == 100
    assert tool.CONDITIONS == ("zero_a", "zero_b", "positive_late")
    assert tool.MEIG_HIT15 == 0.05 and tool.MEIG_MEAN_ERROR_M == 0.020
    assert tool.SAFETY["net_contact_rate"] == ("<=", 0.05)
    assert tool.SAFETY["legal_serve_rate"] == (">=", 0.90)
    assert tool.SAFETY["contact_rate"] == (">=", 0.95)
    assert tool.seed_for("zero_b", 64101) == 64201
    assert tool.seed_for("positive_late", 64101) == 64101
    assert tool.seed_for("zero_a", 64101) == 64101
    cfg, policy = tool.config_for("positive_late")
    assert cfg.residual_phase_window == (0.60, 0.85)
    assert policy is not None
    assert tool.POSITIVE_CONTROL["joint_index"] == 2
    assert tool.POSITIVE_RAD == pytest.approx(-0.015, abs=1e-9)
    assert sum(tool.SMOKE_EPISODES.values()) == 20
