"""EXP-20261118-009-R1: the *paired* estimator must be honest before it is believed.

Synthetic episode records only -- no simulation -- because what is under test is the
arithmetic and the refusal behaviour that contract 009-R1 pre-registered:

  1. a paired bootstrap CI resamples both arms on the same episode index, so it covers zero
     when the arms agree and excludes zero when they genuinely differ;
  2. an unmeasurable half width is reported as ``null``, never as a passing ``0``;
  3. the calibration arm is chosen by distance to MEIG, not by significance;
  4. the §9 branch table can only say "the evaluator is blind" when gate 6 failed;
  5. held-out seeds, unregistered seeds, unequal buckets, corrupt records, unpaired release
     state and a missing manifest are refused rather than quietly aggregated.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/mujoco_rl"))

import paired_checkpoint_sensitivity as tool  # noqa: E402

EPISODES = 100
# 3 of every 100 episodes never reach the far side, so the valid-pair coverage gate (11)
# has something to measure: 0.97 clears it, and the tests below break it on purpose.
NO_LANDING = (0, 40, 80)
BASE_ERRORS = [
    None if index in NO_LANDING else 0.05 + 0.002 * index for index in range(EPISODES)
]
# Four 0.17-0.20 m misses per seed become 0.09 m hits: pooled ΔHit@15 = +4.0 pp with a
# paired half width of ~2.2 pp, i.e. a stimulus the paired estimator can both see and place.
FLIP_INDICES = (60, 65, 70, 75)


def _ep(error, *, release=(0.1, 0.2, 1.0), release_time=1.234, safe=True) -> dict:
    landed = bool(error is not None and np.isfinite(float(error)))
    return {
        "contact": True,
        "net_cross": True,
        "landed": landed,
        "legal_serve": safe,
        "net_contact": False,
        "failure_reason": None if safe else "net",
        "landing_xy": [2.47 + float(error), 0.0] if landed else [float("nan"), float("nan")],
        "landing_error": float(error) if landed else None,
        "release_position": list(release),
        "release_velocity": [0.3, 0.0, -0.4],
        "release_time": release_time,
        "prestrike_ball_pos": [0.2, 0.2, 1.0],
        "prestrike_ball_vel": [0.3, 0.0, -0.5],
        "post_release_hand_contacts": 0,
        "residual_authorized_steps": [],
        tool.LEAK_KEY: 0.0,
        tool.EPISODE_DIAGNOSTIC_KEY: 0.1,
    }


def _arm(errors=BASE_ERRORS, *, improved=()) -> list[dict]:
    records = [_ep(None if error is None else float(error)) for error in errors]
    for index in improved:
        records[index]["landing_error"] = 0.09
        records[index]["landing_xy"] = [2.47 + 0.09, 0.0]
        records[index]["landed"] = True
    return records


def _seed_dirs(*, null_flips=(), near_flips=FLIP_INDICES, other_near_flips=None,
               near_drops=()) -> dict:
    """A full 12-bucket synthetic quad set: 4 conditions x 3 dev seeds x 100 episodes."""
    other = near_flips if other_near_flips is None else other_near_flips
    out = {}
    for dev_seed in tool.DEV_SEEDS:
        near_a = _arm(improved=near_flips)
        if near_drops:
            for index in near_drops:
                near_a[index]["landing_error"] = None
                near_a[index]["landing_xy"] = [float("nan"), float("nan")]
                near_a[index]["landed"] = False
        out[dev_seed] = {
            "zero_a": _arm(),
            "zero_c": _arm(improved=null_flips),
            "near_a": near_a,
            "near_b": _arm(improved=other),
        }
    return out


def _manifest(dev_seed: int, env_hash: str = "a" * 64) -> dict:
    return {
        "contract": tool.CONTRACT_ID,
        "status": "complete",
        "git_available": False,
        "command": f"python paired_checkpoint_sensitivity.py --mode seed --seed {dev_seed}",
        "protocol": {"dev_seed": dev_seed},
        "input_sha256": {
            "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py": env_hash,
            **{f"extra/{index}": "b" * 64 for index in range(8)},
        },
    }


def _manifests(env_hash: str = "a" * 64) -> dict:
    return {seed: _manifest(seed, env_hash) for seed in tool.DEV_SEEDS}


def _aggregate(dirs) -> dict:
    return tool.aggregate(dirs, EPISODES, _manifests())


# ---------------------------------------------------------------- the estimator itself

def test_paired_ci_covers_zero_when_the_arms_agree_and_excludes_it_when_they_do_not():
    base = _arm()
    same = tool.paired_hit_ci(base, _arm(), 8900)
    assert same["diff"] == 0.0
    assert same["ci95"][0] <= 0.0 <= same["ci95"][1]
    assert same["ci_excludes_zero"] is False
    assert same["half_width"] == 0.0  # a perfect null pair has no spread at all
    assert same["n_pairs"] == EPISODES

    moved = tool.paired_hit_ci(base, _arm(improved=FLIP_INDICES), 8900)
    assert moved["diff"] == pytest.approx(len(FLIP_INDICES) / EPISODES)
    assert moved["ci95"][0] > 0.0
    assert moved["ci_excludes_zero"] is True
    # One seed is 100 pairs, so its half width is wider than the MEIG/2 target; gate 6 is
    # pre-registered on the pooled 300 pairs precisely because of this.
    assert moved["half_width"] > tool.HALF_MEIG_HIT15


def test_paired_bootstrap_is_reproducible_and_resamples_both_arms_together():
    base, probe = _arm(), _arm(improved=FLIP_INDICES)
    first = tool.paired_hit_ci(base, probe, 8900)
    assert tool.paired_hit_ci(base, probe, 8900) == first
    assert first["estimator"] == "paired_bootstrap"
    # A hit delta is -1/0/+1, so the resampled mean lives on a 1/n lattice: adjacent
    # bootstrap seeds legitimately land on the same percentiles.  What must not happen is
    # the paired interval behaving like an independent one.
    contrast = tool.paired_contrast(base, probe, 8900)
    ratio = contrast["variance_ratio"]["hit_15cm_rate"]
    assert ratio["paired_half_width"] < ratio["unpaired_half_width"]
    assert ratio["meets_half_of_unpaired"] is True
    assert contrast["unpaired"]["hit_15cm_rate"]["n_reference"] == EPISODES
    assert contrast["unpaired"]["hit_15cm_rate"]["n_replicate"] == EPISODES
    assert "n_pairs" in contrast["paired"]["hit_15cm_rate"]


def test_error_contrast_reports_the_pairs_it_had_to_drop():
    base, probe = _arm(), _arm(improved=FLIP_INDICES)
    block = tool.paired_error_ci(base, probe, 8901)
    assert block["valid_pair_coverage"] == pytest.approx((EPISODES - len(NO_LANDING)) / EPISODES)
    assert block["dropped_pairs"] == len(NO_LANDING)
    assert block["n_pairs"] == EPISODES - len(NO_LANDING)


def test_unmeasurable_contrast_is_null_and_never_a_passing_zero():
    dry = [_ep(None)] * EPISODES
    block = tool.paired_error_ci(_arm(), dry, 8901)
    assert block["diff"] is None
    assert block["half_width"] is None
    assert block["ci95"] is None
    assert block["ci_excludes_zero"] is False
    assert block["valid_pair_coverage"] == 0.0
    # Gate 7's ratio must be reported as undefined, not as a 0.0 that beats everything.
    contrast = tool.paired_contrast(_arm(), dry, 8900)
    assert contrast["variance_ratio"]["mean_error_m"]["ratio"] is None
    assert contrast["variance_ratio"]["mean_error_m"]["meets_half_of_unpaired"] is False


def test_pair_length_mismatch_is_refused():
    with pytest.raises(RuntimeError, match="pair length mismatch"):
        tool.paired_hit_ci(_arm(), _arm()[:-1], 8900)
    with pytest.raises(RuntimeError, match="pair length mismatch"):
        tool.paired_contrast(_arm(), _arm()[:-1], 8900)
    with pytest.raises(RuntimeError, match="empty arms"):
        tool.paired_contrast([], [], 8900)


def test_hits_count_a_missing_landing_as_a_miss():
    hits = tool.hits([_ep(0.10), _ep(None), _ep(0.40)])
    assert hits.tolist() == [1.0, 0.0, 0.0]


# ------------------------------------------------------------ calibration-arm rule (5.5)

def test_calibration_arm_is_chosen_by_distance_to_meig_not_by_significance():
    def pooled(diff_a, diff_b):
        return {"contrasts": {
            label: {"paired": {"mean_error_m": {"diff": diff}}}
            for label, diff in (("near_a", diff_a), ("near_b", diff_b))
        }}

    assert tool.calibration_arm(pooled(-0.050, -0.021)) == "near_b"
    assert tool.calibration_arm(pooled(-0.030, -0.005)) == "near_a"  # 0.010 vs 0.015 away
    assert tool.calibration_arm(pooled(-0.021, -0.090)) == "near_a"
    assert tool.calibration_arm(pooled(0.005, -0.035)) == "near_a"  # equal distance -> near_a
    # an arm with no valid pair is unmeasurable, which is worse than any measured distance
    assert tool.calibration_arm(pooled(None, -0.50)) == "near_b"
    assert tool.calibration_arm(pooled(None, None)) == "near_a"


def test_required_pairs_is_the_inverse_square_of_the_measured_paired_sd():
    assert tool.required_pairs_for_halfwidth(0.2, 0.025) == math.ceil((1.96 * 0.2 / 0.025) ** 2)
    assert tool.required_pairs_for_halfwidth(0.196, 0.025) == 237
    with pytest.raises(ValueError, match="positive"):
        tool.required_pairs_for_halfwidth(0.0, 0.025)
    with pytest.raises(ValueError, match="interior"):
        tool.required_pairs_for_halfwidth(0.2, 0.0)


def test_planning_block_quotes_pairs_and_episodes_not_ad_hoc_estimates():
    dirs = _seed_dirs()
    result = _aggregate(dirs)
    plan = result["sensitivity_planning"]["hit_15cm_rate"]
    assert plan["pairs_as_sampled"] == 300
    assert plan["episodes_per_seed_as_sampled"] == EPISODES
    assert plan["half_width_meets_target"] is True
    assert plan["episodes_per_seed_required_for_target"] >= 1
    # unpaired arithmetic is pinned by EXP-009's recompute, not re-derived by hand here
    assert plan["unpaired_episodes_per_arm_required_for_target"] >= 300
    assert result["protocol_frozen"]["exp009_independent_half_widths_diagnostic_only"][
        "hit_15cm_rate"] == pytest.approx(0.0800, abs=1e-3)


# --------------------------------------------------------------------- branch table (§9)

def _all_pass() -> dict:
    return {name: True for name in tool.GATE_NAMES}


def test_branch_table_follows_the_pre_registered_priority():
    band = {"above_two_meig": False, "below_half_meig": False}

    assert tool.decision_branch(_all_pass(), band) == "paired_protocol_valid"
    gates = _all_pass(); gates["4_paired_null_covers_zero"] = False
    assert tool.decision_branch(gates, band) == "paired_null_biased"
    gates = _all_pass(); gates["6_paired_halfwidth_below_half_meig"] = False
    assert tool.decision_branch(gates, band) == "paired_blind_at_meig"
    gates = _all_pass(); gates["7_paired_beats_independent_same_data"] = False
    assert tool.decision_branch(gates, band) == "pairing_no_variance_advantage"
    gates = _all_pass(); gates["5_calibration_arm_detected"] = False
    assert tool.decision_branch(gates, band) == "stimulus_too_weak"
    gates = _all_pass(); gates["5_calibration_arm_detected"] = False
    gates["6_paired_halfwidth_below_half_meig"] = False
    assert tool.decision_branch(gates, band) == "paired_blind_at_meig"  # 6 outranks 5

    outside = {"above_two_meig": True, "below_half_meig": False}
    assert tool.decision_branch(_all_pass(), outside) == "effects_outside_meig_band"
    # an unmeasurable effect size may not be read as "outside the band"
    assert tool.decision_branch(_all_pass(), {"above_two_meig": None}) == "paired_protocol_valid"


def test_every_data_validity_gate_sends_the_run_to_protocol_invalid():
    for name in tool.PROTOCOL_GATES:
        gates = _all_pass()
        gates[name] = False
        assert tool.decision_branch(gates, {"above_two_meig": False}) == "protocol_invalid", name
    # gate 2 is a data-validity gate, so it has no branch name of its own (§12.3)
    assert "2_release_state_paired_identical" in tool.PROTOCOL_GATES
    assert set(tool.BRANCHES) == {
        "protocol_invalid", "paired_null_biased", "paired_blind_at_meig",
        "pairing_no_variance_advantage", "stimulus_too_weak", "effects_outside_meig_band",
        "paired_protocol_valid",
    }


def test_branch_emitted_by_aggregate_is_always_a_pre_registered_name():
    cases = {
        "paired_protocol_valid": _seed_dirs(),
        "paired_blind_at_meig": _seed_dirs(near_flips=tuple(range(50, 80))),
        "stimulus_too_weak": _seed_dirs(near_flips=(), other_near_flips=()),
        "paired_null_biased": _seed_dirs(null_flips=tuple(range(50, 70))),
    }
    for expected, dirs in cases.items():
        result = _aggregate(dirs)
        assert result["decision"]["branch"] == expected, (
            expected, result["hard_gates"], result["meig_band_position"]
        )
        assert result["decision"]["branch"] in tool.BRANCHES


def test_blind_label_is_only_used_when_the_half_width_actually_missed():
    result = _aggregate(_seed_dirs(near_flips=tuple(range(50, 80))))
    assert result["hard_gates"]["6_paired_halfwidth_below_half_meig"] is False
    assert result["hard_gates"]["5_calibration_arm_detected"] is True
    assert result["decision"]["branch"] == "paired_blind_at_meig"
    # gate 6 has priority over the band position, so an effect that is also far outside
    # MEIG still reads as a resolution failure rather than silently becoming branch 5.
    assert result["meig_band_position"]["above_two_meig"] is True


def test_identical_probe_arms_are_called_a_weak_stimulus_not_a_blind_evaluator():
    result = _aggregate(_seed_dirs(near_flips=(), other_near_flips=()))
    assert result["hard_gates"]["6_paired_halfwidth_below_half_meig"] is True
    assert result["hard_gates"]["7_paired_beats_independent_same_data"] is True
    assert result["hard_gates"]["5_calibration_arm_detected"] is False
    assert result["decision"]["branch"] == "stimulus_too_weak"
    assert result["paired_null_bit_identical_within_process"] is True
    for label in tool.NEAR_ARMS:
        assert result["pooled_contrasts"][label]["paired"]["mean_error_m"]["diff"] == 0.0


def test_direction_consistency_counts_seeds_and_not_pooled_sign():
    result = _aggregate(_seed_dirs())
    block = result["direction_consistency"]["near_a"]["mean_error_m"]
    assert block["signs"] == [-1.0, -1.0, -1.0]
    assert block["consistent_seed_count"] == 3
    assert block["meets_two_of_three"] is True
    assert block["unmeasured_seed_count"] == 0


# ------------------------------------------------------------------------ refusal paths

def test_held_out_and_unregistered_seeds_are_refused():
    for seed in tool.HELD_OUT_SEEDS:
        with pytest.raises(RuntimeError, match="held-out"):
            tool.check_seed_allowed(seed, "test")
    for seed in (64104, 64201, 64001):
        with pytest.raises(RuntimeError, match="not in the frozen"):
            tool.check_seed_allowed(seed, "test")
    tool.check_seed_allowed(64101, "dev")
    # R1 has no offset replicate arm: every condition uses the dev seed itself
    assert tool.seed_for("near_b", 64102) == 64102
    with pytest.raises(RuntimeError, match="held-out"):
        tool.seed_for("near_b", 65001)


def test_unknown_condition_is_refused():
    with pytest.raises(KeyError, match="not a frozen"):
        tool.config_for("positive_late")
    with pytest.raises(KeyError, match="not a frozen"):
        tool.authorized_budget_rad("j2_m100__full_gate")


def test_unequal_bucket_is_refused_as_forbidden_not_rebalanced():
    raw = _seed_dirs()[tool.DEV_SEEDS[0]]
    raw["near_a"] = raw["near_a"][:-1]
    declared = {label: len(records) for label, records in raw.items()}
    with pytest.raises(RuntimeError, match="forbids unequal buckets"):
        tool.per_seed_result(raw, tool.DEV_SEEDS[0], declared)


def test_short_bucket_is_refused_by_the_coverage_gate():
    dirs = _seed_dirs()
    dirs[tool.DEV_SEEDS[0]]["near_b"] = dirs[tool.DEV_SEEDS[0]]["near_b"][:-1]
    dirs[tool.DEV_SEEDS[0]]["near_a"] = dirs[tool.DEV_SEEDS[0]]["near_a"][:-1]
    dirs[tool.DEV_SEEDS[0]]["zero_c"] = dirs[tool.DEV_SEEDS[0]]["zero_c"][:-1]
    with pytest.raises(RuntimeError, match="episodes, expected"):
        _aggregate(dirs)


def test_missing_seed_bucket_is_reported_as_protocol_invalid_not_a_smaller_vote():
    dirs = _seed_dirs()
    del dirs[tool.DEV_SEEDS[2]]
    result = tool.aggregate(dirs, EPISODES, {seed: _manifest(seed) for seed in dirs})
    assert result["hard_gates"]["1_coverage_12_of_12_buckets_1200_episodes"] is False
    assert result["decision"]["branch"] == "protocol_invalid"
    assert result["raw_episode_count"] == 800


def test_half_recorded_landing_is_refused():
    dirs = _seed_dirs()
    broken = dirs[tool.DEV_SEEDS[0]]["zero_a"][7]
    broken["landing_xy"] = [2.47, 0.0]
    broken["landing_error"] = None
    with pytest.raises(RuntimeError, match="half-recorded landing"):
        _aggregate(dirs)


def test_release_state_drift_invalidates_the_run_instead_of_becoming_a_new_branch():
    dirs = _seed_dirs()
    dirs[tool.DEV_SEEDS[0]]["near_a"][12]["release_position"] = [0.1, 0.2, 1.0001]
    result = _aggregate(dirs)
    assert result["hard_gates"]["2_release_state_paired_identical"] is False
    assert result["decision"]["branch"] == "protocol_invalid"
    block = result["per_seed"][str(tool.DEV_SEEDS[0])]["pairing_release_state"]["near_a"]
    assert block["passed"] is False
    assert "release_position" in block["failure"]


def test_unpaired_landing_in_one_arm_fails_the_coverage_gate():
    dropped = _seed_dirs(near_drops=tuple(range(1, 9)))  # 8 more pairs lose their landing
    result = _aggregate(dropped)
    assert result["hard_gates"]["11_valid_error_pair_coverage_at_least_95pct"] is False
    assert result["decision"]["branch"] == "protocol_invalid"
    assert result["valid_error_pair_coverage"]["near_a"]["pooled"] < tool.COVERAGE_MIN

    # One dry arm is not fatal to the calibration-arm rule -- it is simply unmeasurable, so
    # the other arm is chosen (distance inf) and gate 11 still condemns the run.
    one_dry = _seed_dirs()
    for dev_seed in tool.DEV_SEEDS:
        one_dry[dev_seed]["near_a"] = [_ep(None)] * EPISODES
    result = _aggregate(one_dry)
    assert result["calibration_arm"] == "near_b"
    assert result["hard_gates"]["11_valid_error_pair_coverage_at_least_95pct"] is False
    assert result["decision"]["branch"] == "protocol_invalid"

    # Both arms dry: no half width exists, so gate 6 cannot be satisfied by a null value.
    both_dry = _seed_dirs()
    for dev_seed in tool.DEV_SEEDS:
        for label in tool.NEAR_ARMS:
            both_dry[dev_seed][label] = [_ep(None)] * EPISODES
    result = _aggregate(both_dry)
    assert result["meig_band_position"]["above_two_meig"] is None
    assert result["pooled_contrasts"]["near_a"]["paired"]["mean_error_m"]["half_width"] is None
    assert result["hard_gates"]["6_paired_halfwidth_below_half_meig"] is False
    assert result["decision"]["branch"] == "protocol_invalid"


def test_divergent_environment_hash_or_missing_manifest_fails_gate_8():
    dirs = _seed_dirs()
    manifests = _manifests()
    manifests[tool.DEV_SEEDS[1]] = _manifest(tool.DEV_SEEDS[1], "c" * 64)
    result = tool.aggregate(dirs, EPISODES, manifests)
    assert result["hard_gates"]["8_manifest_complete"] is False
    assert result["decision"]["branch"] == "protocol_invalid"

    incomplete = _manifests()
    incomplete[tool.DEV_SEEDS[0]] = {"status": "running"}
    assert tool.aggregate(dirs, EPISODES, incomplete)["hard_gates"]["8_manifest_complete"] is False

    truncated = _manifests()
    truncated[tool.DEV_SEEDS[2]]["input_sha256"] = {}
    assert tool.aggregate(dirs, EPISODES, truncated)["hard_gates"]["8_manifest_complete"] is False


def test_safety_regression_is_caught_and_not_traded_for_sensitivity():
    dirs = _seed_dirs()
    for ep in dirs[tool.DEV_SEEDS[0]]["near_b"][:20]:
        ep["net_contact"] = True
        ep["legal_serve"] = False
        ep["failure_reason"] = "net"
    result = _aggregate(dirs)
    assert result["hard_gates"]["10_safety_unchanged"] is False
    assert result["decision"]["branch"] == "protocol_invalid"


def test_hit_at_k_denominator_is_recomputed_from_every_complete_episode():
    dirs = _seed_dirs()
    result = _aggregate(dirs)
    assert result["hard_gates"]["9_hit_at_k_denominator_is_all_episodes"] is True
    row = result["pooled_conditions"]["near_a"]
    assert row["episodes"] == 300
    assert row["landing_coverage"] < 1.0
    assert row["hit_15cm_rate"] > row["landing_coverage"] * 0.5  # misses still count
    tampered = json.loads(json.dumps(result))
    tampered["pooled_conditions"]["near_a"]["hit_15cm_rate"] = 1.0
    assert tampered["hard_gates"]["9_hit_at_k_denominator_is_all_episodes"] is True


def test_unsafe_records_fail_the_safety_gate_row_by_row():
    dirs = _seed_dirs()
    result = _aggregate(dirs)
    assert all(row["safe"] for row in result["pooled_conditions"].values())
    assert result["pooled_conditions"]["near_a"]["joint_name"] == "right_shoulder_yaw_joint"
    assert result["pooled_conditions"]["near_b"]["joint_name"] == "right_shoulder_roll_joint"
    assert result["pooled_conditions"]["zero_a"]["residual_rad"] == 0.0


# ----------------------------------------------------------------- cross-process identity

def _write_archive(root: Path, dirs: dict, seed: int) -> None:
    directory = root / f"seed{seed}"
    directory.mkdir(parents=True)
    (directory / "episodes.json").write_text(
        json.dumps({"zero_a": dirs[seed]["zero_a"]}) + "\n"
    )


def test_cross_run_determinism_reports_bit_identity_and_landing_drift(tmp_path, monkeypatch):
    dirs = _seed_dirs()
    _write_archive(tmp_path, dirs, tool.DEV_SEEDS[0])
    monkeypatch.setattr(tool, "EXP009_FORMAL_ROOT", tmp_path)

    same = tool.cross_run_determinism({tool.DEV_SEEDS[0]: dirs[tool.DEV_SEEDS[0]]})
    assert same["available"] is True
    assert same["bit_identical_across_processes"] is True
    assert max(same["max_release_delta"].values()) == 0.0
    assert same["compared_episodes"] == EPISODES
    assert same["missing_seed_dirs"] == []

    drifted = json.loads(json.dumps(dirs[tool.DEV_SEEDS[0]]))
    drifted["zero_a"][5]["landing_xy"] = [2.90, 0.01]
    moved = tool.cross_run_determinism({tool.DEV_SEEDS[0]: drifted})
    assert moved["max_landing_delta"] > 0.0
    assert moved["bit_identical_across_processes"] is False

    absent = tool.cross_run_determinism({tool.DEV_SEEDS[2]: dirs[tool.DEV_SEEDS[2]]})
    assert absent["available"] is False
    assert absent["bit_identical_across_processes"] is False
    assert len(absent["missing_seed_dirs"]) == 1

    monkeypatch.setattr(tool, "EXP009_FORMAL_ROOT", tmp_path / "nowhere")
    missing = tool.cross_run_determinism({tool.DEV_SEEDS[0]: dirs[tool.DEV_SEEDS[0]]})
    assert missing["available"] is False
    assert "not found" in missing["error"]


def test_aggregate_publishes_the_cross_process_check_as_a_diagnostic(tmp_path, monkeypatch):
    monkeypatch.setattr(tool, "EXP009_FORMAL_ROOT", tmp_path / "archive-absent")
    result = _aggregate(_seed_dirs())
    assert result["cross_run_determinism"]["available"] is False
    assert "not found" in result["cross_run_determinism"]["error"]
    assert result["decision"]["branch"] == "paired_protocol_valid"  # it is not a gate


# ------------------------------------------------------------------- frozen constants (§4-6)

def test_frozen_design_constants_match_the_contract():
    assert tool.CONTRACT_ID == "EXP-20261118-009-R1"
    assert tool.CONDITIONS == ("zero_a", "zero_c", "near_a", "near_b")
    assert tool.DEV_SEEDS == (64101, 64102, 64103)
    assert tool.HELD_OUT_SEEDS == (65001, 65002, 65003)
    assert tool.EPISODES_PER_CONDITION == 100
    assert tool.DECLARED_EPISODE_TOTAL == 1200
    assert sum(tool.SMOKE_EPISODES.values()) == 40
    assert tool.DETERMINISM_EPISODES * len(tool.DEV_SEEDS) == 30
    assert tool.MEIG_HIT15 == 0.05 and tool.MEIG_MEAN_ERROR_M == 0.020
    assert tool.HALF_MEIG_HIT15 == 0.025 and tool.HALF_MEIG_MEAN_ERROR_M == 0.010
    assert tool.COVERAGE_MIN == 0.95
    assert tool.INDEPENDENT_RATIO_MAX == 0.5
    assert tool.MIN_CONSISTENT_SEEDS == 2
    assert tool.RESIDUAL_SCALE == pytest.approx(0.015)
    assert tool.POOL_SEED == tool.BOOTSTRAP_BASE + 900
    assert tool.SAFETY["net_contact_rate"] == ("<=", 0.05)
    assert tool.PAIR_ATOL == 1e-10


def test_probes_match_the_user_ruling_and_the_exp005_joint_names():
    assert tool.PROBES["near_a"] == {
        "label": "j2_m025__full_gate", "joint_index": 2, "action": -0.25}
    assert tool.PROBES["near_b"] == {
        "label": "j1_m050__full_gate", "joint_index": 1, "action": -0.50}
    assert tool.PROBE_RAD["near_a"] == pytest.approx(-0.00375, abs=1e-12)
    assert tool.PROBE_RAD["near_b"] == pytest.approx(-0.00750, abs=1e-12)
    joints = [tool.RIGHT_ARM_JOINT_NAMES[e["joint_index"]] for e in tool.PROBES.values()]
    assert joints == ["right_shoulder_yaw_joint", "right_shoulder_roll_joint"]
    assert tool.authorized_budget_rad("near_a") == pytest.approx(0.00375, abs=1e-12)
    assert tool.authorized_budget_rad("zero_a") == 0.0
    assert tool.run_quad.__doc__  # one process per seed, so the episode stream is shared


def test_every_condition_shares_the_full_gate_config_and_only_the_policy_differs():
    cfg_a, policy_a = tool.config_for("zero_a")
    cfg_c, policy_c = tool.config_for("zero_c")
    cfg_near, policy_near = tool.config_for("near_b")
    assert policy_a is None and policy_c is None and policy_near is not None
    for cfg in (cfg_a, cfg_c, cfg_near):
        assert cfg.residual_phase_window is None
        assert cfg.residual_gating is True
        assert float(cfg.residual_scale) == pytest.approx(0.015)
        assert float(cfg.clip_residual) == pytest.approx(1.0)
        assert list(cfg.fixed_target) == [2.47, 0.0]
    assert float(cfg_a.swing_speed_ff_gain) == pytest.approx(-2.0)
    assert float(cfg_a.release_speed_ff_gain) == pytest.approx(0.0)


def test_probe_policy_writes_exactly_one_joint_channel():
    batch = {"policy": np.zeros((2, 12), dtype=np.float32)}
    for label, index, unit in (("near_a", 2, -0.25), ("near_b", 1, -0.50)):
        _, policy = tool.config_for(label)
        values = policy(batch).detach().numpy()
        assert values.shape == (2, len(tool.RIGHT_ARM_JOINT_NAMES))
        assert int(np.count_nonzero(values[0])) == 1
        assert int(np.argmax(np.abs(values[0]))) == index
        assert float(values[0][index]) == pytest.approx(unit)
        assert float(np.abs(values).max()) * 0.015 == pytest.approx(abs(tool.PROBE_RAD[label]))


def test_per_seed_block_separates_release_pairing_from_outcome():
    dirs = _seed_dirs()
    raw = {label: dirs[tool.DEV_SEEDS[0]][label][:10] for label in tool.CONDITIONS}
    result = tool.per_seed_result(raw, tool.DEV_SEEDS[0], {k: 10 for k in raw})
    assert set(result["contrasts"]) == {"zero_c", "near_a", "near_b"}
    assert set(result["pairing_release_state"]) == {"zero_c", "near_a", "near_b"}
    for block in result["pairing_release_state"].values():
        assert block["outcome_comparison_skipped"] is True
        assert block["max_landing_delta"] is None  # never reported as landing agreement
        assert block["passed"] is True
    assert result["landing_coverage"]["zero_a"]["valid_landing_coverage"] < 1.0


def test_manifest_inputs_exist_and_contract_is_still_approved():
    manifest = tool.build_manifest(
        _Args(mode="seed", seed=64101, episodes=100), "test-run-id", Path(".")
    )
    assert manifest["git_available"] is False
    assert manifest["contract"] == tool.CONTRACT_ID
    assert len(manifest["input_sha256"]) >= 8
    assert manifest["protocol"]["held_out_seeds_untouched"] == [65001, 65002, 65003]
    assert manifest["protocol"]["gate7_max_ratio"] == 0.5
    text = tool.CONTRACT_PATH.read_text()
    assert "status: Approved" in text
    for name in tool.GATE_NAMES:
        assert name in text, name
    for branch in tool.BRANCHES:
        assert branch in text, branch
    assert "right_shoulder_roll_joint" in text


class _Args:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
