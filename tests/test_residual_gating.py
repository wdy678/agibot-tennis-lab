"""PPO stage 1: release-aware observation channel and residual gating.

Three contracts the center-target policy relies on:
  1. the tail of the observation reports the ball-in-hand flag, the measured
     release speed and the residual authority gate,
  2. the residual reaches the arm only between the confirmed release and the
     first ball-racket contact,
  3. a zero action reproduces the scripted reference exactly, gated or not.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import numpy as np
import torch

from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve_cfg import (
    OBS_BALL_IN_LEFT_HAND,
    OBS_RELEASE_GATE,
    OBS_RELEASE_SPEED,
    RIGHT_ARM_OBS_DIM,
    DropServeEnvCfg,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_REFERENCE = REPO_ROOT / (
    "artifacts/drop_serve/physical_grasp/"
    "center_reference_natural_arm_swingy_n00358_hitx_n00545.json"
)


def _cfg(**overrides) -> DropServeEnvCfg:
    cfg = DropServeEnvCfg(
        num_envs=1,
        reference_trajectory_path=str(FROZEN_REFERENCE),
        root_vel_range=0.0,
        joint_pos_range=0.0,
        joint_vel_range=0.0,
    )
    cfg.curriculum_stage = 3
    cfg.terminate_on_contact = False
    cfg.terminate_on_first_far_bounce = True
    cfg.target_mode = "fixed"
    cfg.fixed_target = (2.47, 0.0)
    cfg.swing_speed_ff_gain = -2.0
    cfg.release_speed_ff_nominal = 0.45
    cfg.residual_scale = 0.015
    cfg.clip_residual = 1.0
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def _applied_targets(env: DropServeEnv) -> np.ndarray:
    d = env.data[0]
    return np.array([d.ctrl[a] for a in env._right_arm_act_ids], dtype=np.float64)


def _reference_targets(env: DropServeEnv, t: float) -> np.ndarray:
    """The clamped joint targets the reference alone would command at time ``t``."""
    q_ref = env._compute_q_ref(t, env._effective_release_time(0), env_id=0)
    limits = env._right_arm_target_limits
    targets = torch.maximum(torch.minimum(q_ref, limits[:, 1]), limits[:, 0])
    return targets.cpu().numpy().astype(np.float64)


def test_observation_tail_reports_the_release_channel():
    """Before the fingers open: ball held, no release speed, no authority."""
    assert RIGHT_ARM_OBS_DIM == 50
    assert (OBS_BALL_IN_LEFT_HAND, OBS_RELEASE_SPEED, OBS_RELEASE_GATE) == (47, 48, 49)

    env = DropServeEnv(cfg=_cfg(residual_gating=True), device="cpu")
    obs = env.get_observations()["policy"]
    assert obs.shape == (1, RIGHT_ARM_OBS_DIM)
    assert torch.isfinite(obs).all()
    assert obs[0, OBS_BALL_IN_LEFT_HAND].item() == 1.0
    assert obs[0, OBS_RELEASE_SPEED].item() == 0.0
    assert obs[0, OBS_RELEASE_GATE].item() == 0.0
    env.close()


def test_release_speed_observation_flips_with_the_confirmed_release():
    """Speed stays zero until release, then reports the measured |v|."""
    np.random.seed(0)
    torch.manual_seed(0)
    env = DropServeEnv(cfg=_cfg(residual_gating=True), device="cpu")
    action = torch.zeros(1, env.num_actions)

    pre_speed, post_speed = [], []
    for _ in range(200):
        obs = env.step(action)[0]["policy"]
        if env._ball_released[0]:
            post_speed.append(obs[0, OBS_RELEASE_SPEED].item())
            break
        pre_speed.append(obs[0, OBS_RELEASE_SPEED].item())

    assert post_speed, "ball never released within 200 steps"
    assert pre_speed and set(pre_speed) == {0.0}, "speed leaked before the release"
    assert obs[0, OBS_RELEASE_GATE].item() == 1.0, "gate must open at the release"
    assert 0.05 < post_speed[0] < 1.5, f"implausible release speed {post_speed[0]}"
    assert obs[0, OBS_BALL_IN_LEFT_HAND].item() == 0.0, "hand has let go"
    env.close()


def test_residual_reaches_the_arm_only_inside_the_authority_window():
    """Per-step check: target == reference + action*scale exactly when gated open."""
    np.random.seed(0)
    torch.manual_seed(0)
    cfg = _cfg(residual_gating=True, decimation=1)
    env = DropServeEnv(cfg=cfg, device="cpu")
    rng = np.random.default_rng(2)

    lower = env._right_arm_target_limits[:, 0].cpu().numpy()
    upper = env._right_arm_target_limits[:, 1].cpu().numpy()
    gate_open_steps = 0
    gate_closed_steps = 0
    max_leak = 0.0
    max_delivery = 0.0

    # One policy step is a single 0.25 ms substep here, and the scripted strike
    # lands at ~1.0 s of sim time, so the loop bound is in substeps not seconds.
    for _ in range(6000):
        raw = rng.normal(0.0, 1.0, size=(1, env.num_actions)).astype(np.float32)
        action = torch.from_numpy(raw).clamp(-cfg.clip_residual, cfg.clip_residual)
        gate_open = env._residual_gate(0)
        released_before = bool(env._ball_released[0])
        contact_before = bool(env._racket_contact[0])
        reference = _reference_targets(env, env.data[0].time)

        obs, rewards, _, _ = env.step(action)
        assert torch.isfinite(obs["policy"]).all(), "non-finite observation"
        assert torch.isfinite(rewards).all(), "non-finite reward"

        ctrl = _applied_targets(env)
        released_event = not released_before and bool(env._ball_released[0])
        contact_event = not contact_before and bool(env._racket_contact[0])
        if contact_event:
            # The handler drops the residual and holds the window-start reference.
            expected = reference
        elif released_event:
            # The release handler starts the swing at the post-event time.
            expected = _reference_targets(env, env.data[0].time)
        else:
            expected = reference + (
                action[0].numpy() * cfg.residual_scale if gate_open else 0.0
            )
        expected = np.clip(expected, lower, upper)
        assert np.max(np.abs(ctrl - expected)) < 1e-6, (
            "arm target != reference + gated residual"
        )
        if not (released_event or contact_event):
            deviation = np.max(np.abs(ctrl - reference))
            if gate_open:
                gate_open_steps += 1
                max_delivery = max(max_delivery, deviation)
            else:
                gate_closed_steps += 1
                max_leak = max(max_leak, deviation)
        if bool(env._racket_contact[0]):
            break

    assert gate_open_steps > 0, "the authority window never opened"
    assert gate_closed_steps > 0, "no gated-closed step was sampled"
    assert max_leak < 1e-9, f"residual leaked outside the window ({max_leak:.2e} rad)"
    assert max_delivery > 0.5 * cfg.residual_scale, "gated residual never reached the arm"
    assert bool(env._racket_contact[0]), "episode ended before the strike"
    env.close()


def test_zero_action_traces_are_identical_with_and_without_gating():
    """Gating is an action mask; a zero action is the reference either way."""

    def arm_trace(gating: bool) -> np.ndarray:
        np.random.seed(0)
        torch.manual_seed(0)
        env = DropServeEnv(cfg=_cfg(residual_gating=gating), device="cpu")
        trace = [_applied_targets(env)]
        for _ in range(150):
            env.step(torch.zeros(1, env.num_actions))
            trace.append(_applied_targets(env))
        env.close()
        return np.array(trace)

    gated, ungated = arm_trace(True), arm_trace(False)
    assert gated.shape == ungated.shape
    drift = np.max(np.abs(gated - ungated))
    assert drift < 1e-9, f"gating changed the zero-residual trajectory ({drift:.2e} rad)"


def test_gate_predicate_and_legacy_mode():
    """Gate semantics, and gating OFF keeps the historical always-on residual."""
    env = DropServeEnv(cfg=_cfg(residual_gating=True), device="cpu")
    assert env._residual_gate(0) is False
    env._ball_released[0] = True
    assert env._residual_gate(0) is True
    env._racket_contact[0] = True
    assert env._residual_gate(0) is False
    env._ball_released[0] = False
    assert env._residual_gate(0) is False, "the gate must never open without a release"
    env.close()

    legacy = DropServeEnv(cfg=_cfg(residual_gating=False), device="cpu")
    assert legacy._residual_gate(0) is True, "legacy mode keeps the residual always live"
    legacy.close()


def test_gated_actions_are_zeroed_before_the_release():
    """The stored action is the applied one, so penalties see the truth."""
    np.random.seed(0)
    torch.manual_seed(0)
    env = DropServeEnv(cfg=_cfg(residual_gating=True), device="cpu")
    action = torch.full((1, env.num_actions), 1.0)
    env.step(action)
    assert env._last_action.abs().max().item() == 0.0
    assert env._prev_residual_action.abs().max().item() == 0.0
    env.close()


def test_action_penalties_only_see_the_applied_residual():
    """A suppressed residual must not be charged magnitude or change penalties."""
    np.random.seed(0)
    torch.manual_seed(0)
    cfg = _cfg(
        residual_gating=True,
        penalty_action_rate=-1.0,
        penalty_action_change=-1.0,
        reward_approach_scale=0.0,
    )
    env = DropServeEnv(cfg=cfg, device="cpu")
    _, gated_zero, _, _ = env.step(torch.zeros(1, env.num_actions))
    env.reset_idx([0])
    _, gated_one, _, _ = env.step(torch.full((1, env.num_actions), 1.0))
    assert abs(gated_one[0].item() - gated_zero[0].item()) < 1e-9, (
        "a suppressed residual must not change the reward"
    )
    env.close()

    legacy = DropServeEnv(cfg=_cfg(
        residual_gating=False,
        penalty_action_rate=-1.0,
        penalty_action_change=-1.0,
        reward_approach_scale=0.0,
    ), device="cpu")
    _, legacy_one, _, _ = legacy.step(torch.full((1, env.num_actions), 1.0))
    assert legacy_one[0].item() < gated_one[0].item(), (
        "an action that is actually delivered must be penalised"
    )
    legacy.close()


def test_approach_reward_scale_is_honoured():
    """reward_approach_scale=0 removes the dense ball-approach term entirely."""
    np.random.seed(0)
    torch.manual_seed(0)
    baseline_cfg = _cfg(residual_gating=True, reward_approach_scale=0.0)
    env = DropServeEnv(cfg=baseline_cfg, device="cpu")
    # Pretend the ball is in flight and approaching so the dense term is active.
    env._ball_released[0] = True
    env._release_times[0] = env.data[0].time
    env._prev_distance[0] = 5.0
    _, zero_scaled, _, _ = env.step(torch.zeros(1, env.num_actions))
    env2 = DropServeEnv(cfg=_cfg(residual_gating=True, reward_approach_scale=5.0), device="cpu")
    env2._ball_released[0] = True
    env2._release_times[0] = env2.data[0].time
    env2._prev_distance[0] = 5.0
    _, dense, _, _ = env2.step(torch.zeros(1, env.num_actions))
    assert abs(zero_scaled[0].item()) < 1e-6, f"{zero_scaled[0].item()}"
    assert dense[0].item() - zero_scaled[0].item() > 5.0, (
        "the dense approach term must still pay at scale 5.0"
    )
    env.close()
    env2.close()


def main():
    names = [name for name in globals() if name.startswith("test_")]
    for name in sorted(names):
        globals()[name]()
        print(f"  PASS  {name}")
    print(f"\n{len(names)} residual-gating tests passed")
    return 0


def test_residual_log_reports_the_authority_window():
    """The rollback metric must not be diluted by the steps the gate spends closed.

    The gate is open for roughly 6 of ~94 policy steps per episode, so a plain
    step-averaged residual would read ~0.06 of the truth.  The evaluator weights
    the open-step mean by the duty cycle, which needs both numbers per step.
    """
    cfg = _cfg(residual_gating=True)
    env = DropServeEnv(cfg=cfg, device="cpu")
    action = torch.full((1, env.num_actions), cfg.clip_residual)
    budget = cfg.residual_scale * cfg.clip_residual

    keys = ("residual_rad_mean", "residual_rad_max",
            "residual_gate_open_rate", "residual_rad_open_mean")
    seen_open = seen_closed = False
    for _ in range(120):
        gate_open = env._residual_gate(0)
        _, _, _, extras = env.step(action)
        log = extras["log"]
        for key in keys:
            assert key in log, f"extras['log'] is missing {key}"
        if gate_open:
            seen_open = True
            assert log["residual_gate_open_rate"] == 1.0
            assert abs(log["residual_rad_open_mean"] - np.sqrt(7) * budget) < 1e-6
            assert log["residual_rad_mean"] == log["residual_rad_open_mean"]
        else:
            seen_closed = True
            assert log["residual_gate_open_rate"] == 0.0
            assert log["residual_rad_mean"] == 0.0, (
                "a gated-out action must not be counted as delivered residual"
            )
        if seen_open and seen_closed:
            break

    assert seen_open and seen_closed, "never crossed both gate states"
    env.close()


def test_threaded_residual_log_reduces_only_over_open_environments():
    """Vec aggregation must not dilute the open-window norm by gate duty."""
    cfg = _cfg(num_envs=4, residual_gating=True)
    env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")

    # Put exactly two children inside the release-to-contact authority window.
    # The other two remain in the physical pre-release state.
    for child in env._envs[:2]:
        child._ball_released[0] = True
        child._release_times[0] = child.data[0].time
        child._racket_contact[0] = False

    action = torch.full((4, env.num_actions), cfg.clip_residual)
    _, _, _, extras = env.step(action)
    log = extras["log"]
    expected = np.sqrt(7) * cfg.residual_scale * cfg.clip_residual

    assert abs(log["residual_gate_open_rate"] - 0.5) < 1e-9
    assert abs(log["residual_rad_mean"] - 0.5 * expected) < 1e-6
    assert abs(log["residual_rad_open_mean"] - expected) < 1e-6, (
        "open-window residual was diluted by closed environments"
    )
    assert abs(log["residual_rad_max"] - expected) < 1e-6, (
        "residual max was averaged across environments"
    )
    env.close()


if __name__ == "__main__":
    sys.exit(main())
