"""EXP-20261118-008: the phase window is the only variable, and it is measurable.

Four contracts the timing screen depends on:
  1. ``residual_phase_window=None`` reproduces the pre-existing gated behaviour
     episode for episode, so ``full_gate`` is a legitimate control condition;
  2. a step outside the selected window commands exactly zero residual, in radians,
     while a step inside commands exactly the frozen action;
  3. the tool refuses to run with a residual budget other than 0.015 rad/unit and
     the environment refuses an impossible or ungated window;
  4. the per-episode residual record recomputes the authorized-step budget without
     re-running the physics;
  5. the coverage gate distinguishes a ball that never landed from a record that
     only half-states where it landed.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/mujoco_rl"))

import numpy as np
import pytest
import torch

from center_residual_baseline import build_center_cfg, evaluate_policy
from eval_center_residual_authority import audit_pairing
from screen_center_residual_timing import (
    RESIDUAL_SCALE,
    WINDOWS,
    build_timing_cfg,
    constant_policy,
)
from mujoco_envs.tasks.drop_serve import DropServeEnv

PROBE_JOINT = 2
PROBE_ACTION = -0.50
PROBE_RAD = PROBE_ACTION * 0.015
EPISODES = 3
SEED = 64990


def _rollout(window: str, episodes: int = EPISODES, seed: int = SEED):
    _, records = evaluate_policy(
        build_timing_cfg(window),
        episodes,
        policy=constant_policy(PROBE_JOINT, PROBE_ACTION),
        max_steps=max(400, episodes * 200),
        seed=seed,
        return_episodes=True,
    )
    return records


def test_full_gate_window_is_inert_against_legacy_config():
    """The archived protocol (no window, no log) and full_gate must agree exactly."""
    legacy_cfg = build_center_cfg(num_envs=1)
    assert legacy_cfg.residual_phase_window is None
    assert legacy_cfg.residual_step_log is False
    _, legacy = evaluate_policy(
        legacy_cfg,
        EPISODES,
        policy=constant_policy(PROBE_JOINT, PROBE_ACTION),
        max_steps=max(400, EPISODES * 200),
        seed=SEED,
        return_episodes=True,
    )
    frozen = _rollout("full_gate")
    assert "residual_authorized_steps" not in legacy[0]
    audit_pairing(legacy, frozen, compare_outcome=True)


def test_zero_action_is_identical_under_every_window():
    """A gated zero is reference replay, so the window cannot move a zero episode."""
    _, reference = evaluate_policy(
        build_timing_cfg("full_gate"),
        EPISODES,
        policy=None,
        max_steps=max(400, EPISODES * 200),
        seed=SEED,
        return_episodes=True,
    )
    for window in ("early_gate", "middle_gate", "late_gate"):
        _, records = evaluate_policy(
            build_timing_cfg(window),
            EPISODES,
            policy=None,
            max_steps=max(400, EPISODES * 200),
            seed=SEED,
            return_episodes=True,
        )
        audit_pairing(reference, records, compare_outcome=True)


def test_unauthorized_steps_command_exactly_zero_residual():
    """Step a real env with the late window and audit every policy step."""
    cfg = build_timing_cfg("late_gate")
    low, high = WINDOWS["late_gate"]
    env = DropServeEnv(cfg=cfg, device="cpu")
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    action = torch.zeros(1, env.num_actions)
    action[0, PROBE_JOINT] = PROBE_ACTION

    authorized = []
    steps = 0
    done = False
    while not done and steps < 800:
        gate_before = env._residual_gate(0)
        phase_seen_by_policy = float(env._phase_buf[0])
        _, _, done_flag, extras = env.step(action)
        steps += 1
        commanded = float(env._last_action[0].abs().max().item()) * cfg.residual_scale
        if gate_before:
            authorized.append((phase_seen_by_policy, commanded))
        else:
            assert commanded == 0.0, f"step {steps} leaked {commanded} rad outside the window"
        assert bool(env._residual_gate_applied[0].item()) == gate_before
        done = bool(int(done_flag.reshape(-1)[0]))
    episodes = extras.get("episodes") or []
    env.close()

    assert episodes, "episode did not complete"
    assert authorized, "the late window never opened, so the test proves nothing"
    assert all(low - 1e-6 <= phase < high + 1e-6 for phase, _ in authorized)
    assert all(abs(rad - abs(PROBE_RAD)) < 1e-9 for _, rad in authorized)
    episode = episodes[0]
    assert episode["residual_cmd_outside_authorized_max_rad"] == 0.0
    rows = episode["residual_authorized_steps"]
    assert len(rows) == len(authorized)


def test_tool_refuses_a_non_frozen_residual_budget(monkeypatch):
    import center_residual_baseline
    import screen_center_residual_timing as tool

    monkeypatch.setattr(center_residual_baseline, "RESIDUAL_SCALE", 0.08)
    with pytest.raises(RuntimeError, match="residual_scale"):
        tool.build_timing_cfg("full_gate")


def test_environment_rejects_impossible_windows():
    cfg = build_timing_cfg("early_gate")
    cfg.residual_phase_window = (0.5, 0.4)
    with pytest.raises(ValueError, match="0 <= lo < hi <= 1"):
        DropServeEnv(cfg=cfg, device="cpu")

    cfg = build_center_cfg(num_envs=1, residual_gating=False)
    cfg.residual_phase_window = (0.1, 0.35)
    with pytest.raises(ValueError, match="residual_gating"):
        DropServeEnv(cfg=cfg, device="cpu")


def test_authorized_record_recomputes_the_used_budget():
    records = _rollout("middle_gate")
    lo, hi = WINDOWS["middle_gate"]
    for episode in records:
        rows = episode["residual_authorized_steps"]
        assert rows, "middle window produced no authorized step"
        budget = max(abs(r["residual_cmd_max_abs_rad"]) for r in rows)
        assert abs(budget - abs(PROBE_RAD)) < 1e-9
        assert all(lo <= r["phase"] < hi for r in rows)
        assert all(
            r["residual_cmd_rad"][PROBE_JOINT] == pytest.approx(PROBE_RAD, abs=1e-9)
            for r in rows
        )
        assert episode["residual_cmd_outside_authorized_max_rad"] == 0.0


def test_coverage_gate_separates_a_miss_from_a_half_recorded_landing():
    """A net is an outcome; a landing with no error is corrupt data."""
    import screen_center_residual_timing as tool

    labels = ["zero_a", "zero_b", "j2_m050__full_gate"]

    def episode(**override):
        record = {
            "release_position": [0.12, 0.03, 1.05],
            "release_velocity": [0.01, -0.02, -1.13],
            "release_time": 0.42,
            "landing_xy": [2.44, 0.01],
            "landing_error": 0.031,
        }
        record.update(override)
        return record

    missing_landing = {
        label: [episode(landing_xy=[float("nan")] * 2, landing_error=None)]
        for label in labels
    }
    coverage = tool._coverage_or_raise(missing_landing, labels, 1)
    assert coverage["zero_b"] == {
        "episodes": 1,
        "landed_episodes": 0,
        "valid_landing_coverage": 0.0,
    }

    half_recorded = {
        label: [episode(landing_xy=[float("nan")] * 2, landing_error=0.4)]
        for label in labels
    }
    with pytest.raises(RuntimeError, match="half-recorded landing"):
        tool._coverage_or_raise(half_recorded, labels, 1)

    unpinned_release = {label: [episode(release_time=float("nan"))] for label in labels}
    with pytest.raises(RuntimeError, match="non-finite release_time"):
        tool._coverage_or_raise(unpinned_release, labels, 1)

    with pytest.raises(RuntimeError, match="coverage mismatch"):
        tool._coverage_or_raise({l: [episode()] for l in labels[:2]}, labels, 1)
