#!/usr/bin/env python3
"""PPO plan stage 3: 10-iteration smoke gate for the center residual policy.

Eight checks, all of which must pass before the 100-iteration trial run is
allowed to start (plan: "任何一项异常就停止，不进入正式训练"):

  1. the zero-initialized actor outputs exactly zero,
  2. the untrained policy reproduces the zero-residual run,
  3. the segmented training loop advances the iteration counter,
  4. no NaN/Inf appears in observations, rewards or actions,
  5. after training the actor actually reads the release-speed channel,
  6. the residual does not blow up over 10 iterations,
  7. the residual reaches the arm only inside the authority window,
  8. the smoke frozen eval keeps Legal >= 90 % and Net contact <= 8 %.

Usage:
    python scripts/debug/smoke_test_center_residual.py [--seed 0]
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))
sys.path.insert(0, str(_ROOT / "scripts/mujoco_rl"))

import argparse

import numpy as np
import torch

from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import OBS_RELEASE_SPEED
from rsl_rl.runners import OnPolicyRunner

from center_residual_baseline import RESIDUAL_SCALE, evaluate_policy
from train_drop_serve_center_residual import (
    CLIP_RESIDUAL,
    EvalGuard,
    build_train_cfg,
    build_train_env_cfg,
    frozen_eval,
    zero_init_actor_output,
)

SMOKE_NUM_ENVS = 16
SMOKE_ITERATIONS = 10
SMOKE_EVAL_EPISODES = 40
# Mean residual norm ceiling in rad.  sqrt(7)*0.015 = 0.0397 is the budget, so
# this asks for <= 25 % of it after only 10 iterations.
RESIDUAL_MEAN_LIMIT = 0.010
NOISE_STD_LIMIT = 0.02

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = ""):
    RESULTS.append((name, ok, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")


class _RolloutWatch:
    """Transparent env proxy: counts non-finite tensors and residual leakage."""

    def __init__(self, env):
        self._env = env
        self.steps = 0
        self.non_finite = 0
        self.max_abs_action = 0.0

    def __getattr__(self, name):
        return getattr(self._env, name)

    def step(self, actions):
        obs, rewards, dones, extras = self._env.step(actions)
        self.steps += 1
        for tensor in (obs["policy"], rewards, actions):
            if not torch.isfinite(tensor).all():
                self.non_finite += 1
        self.max_abs_action = max(self.max_abs_action, actions.abs().max().item())
        return obs, rewards, dones, extras

    def get_observations(self):
        return self._env.get_observations()

    def close(self):
        self._env.close()


def release_speed_sensitivity(policy, obs_dict) -> float:
    """Sum |d sum(a) / d obs[:, 48]| -- zero iff the channel is ignored."""
    obs = obs_dict["policy"].clone().detach().requires_grad_(True)
    actions = policy.act_inference({"policy": obs})
    actions.sum().backward()
    return float(obs.grad[:, OBS_RELEASE_SPEED].abs().sum())


def authority_window_probe() -> tuple[bool, str]:
    """One deterministic env fed a constant full-budget residual action.

    Control targets are computed at the top of each 20 ms window from the
    pre-window time, so every window must show either the pure reference (gate
    closed) or the reference plus exactly the residual budget (gate open).  The
    single window in which the release is confirmed mid-flight is excluded: the
    env deliberately re-issues the target at the confirmation substep there, so
    it does not match the pre-window reference by construction.
    """
    cfg = build_train_env_cfg(num_envs=1)
    cfg.root_vel_range = 0.0
    cfg.joint_pos_range = 0.0
    cfg.joint_vel_range = 0.0
    env = DropServeEnv(cfg=cfg, device="cpu")
    action = torch.full((1, env.num_actions), CLIP_RESIDUAL)

    def targets():
        d = env.data[0]
        return np.array([d.ctrl[a] for a in env._right_arm_act_ids], dtype=np.float64)

    def reference(t):
        q_ref = env._compute_q_ref(t, env._effective_release_time(0), env_id=0)
        limits = env._right_arm_target_limits
        return torch.maximum(torch.minimum(q_ref, limits[:, 1]), limits[:, 0]).cpu().numpy()

    budget = RESIDUAL_SCALE * CLIP_RESIDUAL
    leak = {"closed_before_release": 0.0, "closed_after_contact": 0.0}
    seen = {"closed_before_release": 0, "open": 0, "closed_after_contact": 0,
            "release_window": 0}
    inside_min_delta = np.inf
    inside_max_delta = 0.0

    for _ in range(400):
        t0 = float(env.data[0].time)
        released_before = bool(env._ball_released[0])
        gate_open = env._residual_gate(0)
        env.step(action)
        if not released_before and bool(env._ball_released[0]):
            seen["release_window"] += 1
            continue
        delta = float(np.abs(targets() - reference(t0)).max())
        if gate_open:
            key = "open"
            inside_min_delta = min(inside_min_delta, delta)
            inside_max_delta = max(inside_max_delta, delta)
        else:
            key = "closed_before_release" if not released_before else "closed_after_contact"
            leak[key] = max(leak[key], delta)
        seen[key] += 1
        if seen["closed_after_contact"] >= 5 and seen["open"] >= 5:
            break

    env.close()
    ok = (
        all(seen[k] > 0 for k in ("closed_before_release", "open", "closed_after_contact"))
        and leak["closed_before_release"] < 1e-9
        and leak["closed_after_contact"] < 1e-9
        and inside_max_delta > 0.5 * budget
    )
    return ok, (
        f"leak before/after contact = {leak['closed_before_release']:.2e}/"
        f"{leak['closed_after_contact']:.2e} rad, open-window delta "
        f"{inside_min_delta:.4f}..{inside_max_delta:.4f} (budget {budget:.4f}), "
        f"windows {seen}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-dir", type=str, default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    log_dir = Path(args.log_dir) if args.log_dir else None

    print("=" * 74)
    print(f"Center residual PPO smoke test  ({SMOKE_ITERATIONS} iterations, "
          f"{SMOKE_NUM_ENVS} envs, seed {args.seed})")
    print("=" * 74)

    cfg = build_train_env_cfg(SMOKE_NUM_ENVS)
    inner_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    env = _RolloutWatch(inner_env)
    train_cfg = build_train_cfg(
        max_iterations=SMOKE_ITERATIONS, save_interval=10_000, seed=args.seed
    )
    runner = OnPolicyRunner(
        env=env, train_cfg=train_cfg, log_dir=str(log_dir) if log_dir else None,
        device="cpu",
    )
    zero_init_actor_output(runner.alg.policy, env.num_actions)
    policy = runner.alg.policy

    # ── Check 2: the untrained policy is the zero-residual run ───────────────
    obs = inner_env.get_observations()
    init_actions = policy.act_inference(obs)
    record(
        "zero-init policy outputs exactly zero",
        float(init_actions.abs().max()) == 0.0,
        f"max |a| = {init_actions.abs().max().item():.3e}",
    )

    zero_cfg = build_train_env_cfg(16)
    with torch.no_grad():
        policy_metrics = evaluate_policy(
            zero_cfg, SMOKE_EVAL_EPISODES, policy=policy.act_inference, seed=9001
        )
        baseline_metrics = evaluate_policy(zero_cfg, SMOKE_EVAL_EPISODES, policy=None, seed=9001)
    rate_gap = max(
        abs(policy_metrics[k] - baseline_metrics[k])
        for k in ("contact_rate", "legal_serve_rate", "net_contact_rate")
    )
    error_gap = abs(policy_metrics["mean_error"] - baseline_metrics["mean_error"])
    record(
        "untrained policy == zero-residual baseline",
        rate_gap <= 0.05 and error_gap <= 0.03,
        f"max rate gap {rate_gap:.3f}, mean error gap {error_gap:.4f} m "
        f"(policy legal {policy_metrics['legal_serve_rate']:.1%}, "
        f"zero-action legal {baseline_metrics['legal_serve_rate']:.1%})",
    )
    init_sensitivity = release_speed_sensitivity(policy, obs)

    # ── Train the smoke run ──────────────────────────────────────────────────
    executed = 0
    while executed < SMOKE_ITERATIONS:
        runner.current_learning_iteration = executed
        runner.learn(num_learning_iterations=1, init_at_random_ep_len=False)
        executed += 1

    record(
        "training loop advanced 10 iterations",
        executed == SMOKE_ITERATIONS and runner.current_learning_iteration == SMOKE_ITERATIONS - 1,
        f"executed={executed}, last index={runner.current_learning_iteration}",
    )
    record(
        f"no NaN/Inf in {SMOKE_ITERATIONS}x{SMOKE_NUM_ENVS}-env rollout",
        env.non_finite == 0,
        f"{env.non_finite} non-finite tensors over {env.steps} steps, "
        f"max |a| {env.max_abs_action:.3f} (clip {CLIP_RESIDUAL})",
    )

    # ── Check 3: the actor reads the release-speed channel ───────────────────
    trained_sensitivity = release_speed_sensitivity(policy, inner_env.get_observations())
    record(
        "policy reads release speed after training",
        init_sensitivity == 0.0 and trained_sensitivity > 0.0,
        f"|da/dv_release| init {init_sensitivity:.3e} -> trained {trained_sensitivity:.3e}",
    )

    # ── Check 5: residual magnitude stays inside the smoke budget ────────────
    trained_obs = inner_env.get_observations()
    trained_actions = policy.act_inference(trained_obs)
    residual_rad = trained_actions.norm(dim=-1) * RESIDUAL_SCALE
    noise_std = float(policy.std.mean()) if hasattr(policy, "std") else float("nan")
    record(
        "residual stays small after 10 iterations",
        float(residual_rad.mean()) <= RESIDUAL_MEAN_LIMIT
        and float(residual_rad.max()) <= RESIDUAL_SCALE * np.sqrt(7)
        and (noise_std == noise_std and noise_std <= NOISE_STD_LIMIT),
        f"residual mean {float(residual_rad.mean()):.5f} rad "
        f"(limit {RESIDUAL_MEAN_LIMIT}), max {float(residual_rad.max()):.5f}, "
        f"noise std {noise_std:.4f} (limit {NOISE_STD_LIMIT})",
    )

    # ── Check 4: gating under the training config ────────────────────────────
    gate_ok, gate_detail = authority_window_probe()
    record("residual only inside the authority window", gate_ok, gate_detail)

    # ── Check 6: smoke frozen eval safety ────────────────────────────────────
    metrics = frozen_eval(runner, SMOKE_EVAL_EPISODES, 16, seed=4242 + args.seed)
    guard = EvalGuard()
    violated = guard._violated_gates(metrics)
    record(
        "smoke frozen eval keeps contact/legal/net gates",
        not violated,
        f"contact {metrics['contact_rate']:.1%}, legal "
        f"{metrics['legal_serve_rate']:.1%}, net "
        f"{metrics['net_contact_rate']:.1%}, Hit@15 {metrics['hit_15cm_rate']:.1%}, "
        f"mean error {metrics['mean_error']:.4f} m; violated: {violated or 'none'}",
    )

    failures = [name for name, ok, _ in RESULTS if not ok]
    print("-" * 74)
    print(f"{len(RESULTS) - len(failures)}/{len(RESULTS)} checks passed")
    if failures:
        print("BLOCKING -- do not start the 100-iteration trial run:")
        for name in failures:
            print(f"  - {name}")
    else:
        print("Smoke gate cleared: the trial run may start.")

    env.close()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
