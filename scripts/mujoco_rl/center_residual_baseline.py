#!/usr/bin/env python3
"""Frozen zero-residual center-serve baseline (PPO stage 0).

Single source of truth for the reference trajectory, the swing-speed feedforward
operating point and the evaluation protocol that the center-target residual PPO
has to beat.  Both the training script and the smoke test import this module, so
a policy and the baseline are always measured under the same physics.

Baseline measurement: ``swing_y=-0.0358, hit_x=-0.0545`` anchor (Top-1), real
finger grasp and contact-loss release, no artificial ball velocity, zero residual
action, and the frozen small base/joint reset noise below.  The separate P4b
joint/ball/timing perturbation knobs remain off. ``residual_gating`` is enabled
for policy runs; a zero action is multiplied by the gate, so the gated and
ungated zero-residual trajectories are identical.

Usage:
    python scripts/mujoco_rl/center_residual_baseline.py --episodes 200 --seeds 0,1,2
"""

from __future__ import annotations

import sys

sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg

REPO_ROOT = Path(__file__).resolve().parents[2]

# ── Frozen operating point ───────────────────────────────────────────────────

FROZEN_REFERENCE_PATH = REPO_ROOT / (
    "artifacts/drop_serve/physical_grasp/"
    "center_reference_natural_arm_swingy_n00358_hitx_n00545.json"
)
SWING_SPEED_FF_GAIN = -2.0
SWING_SPEED_FF_NOMINAL = 0.45
RELEASE_SPEED_FF_GAIN = 0.0
TARGET_XY = (2.47, 0.00)

# Reset noise used by the Top-1 3x80 evidence. Pin these values explicitly so a
# future dataclass-default change cannot silently alter the baseline protocol.
ROOT_POS_RANGE = 0.0
ROOT_ROT_RANGE = 0.0
ROOT_VEL_RANGE = 0.01
JOINT_POS_RANGE = 0.005
JOINT_VEL_RANGE = 0.01

# Residual budget handed to the policy (PPO stage 2).
RESIDUAL_SCALE = 0.015  # rad per unit action
CLIP_RESIDUAL = 1.0

# ── Recorded baseline (3 seeds x 80 episodes, pooled 240) ────────────────────
# artifacts/drop_serve/revalidation/p6/robustness_3x80/summary.md, Top-1.

ZERO_RESIDUAL_BASELINE = {
    "source": "artifacts/drop_serve/revalidation/p6/robustness_3x80/summary.md (Top-1 pooled)",
    "episodes": 240,
    "contact_rate": 1.000,
    "legal_serve_rate": 0.967,
    "net_contact_rate": 0.042,
    "hit_15cm_rate": 0.450,
    "hit_20cm_rate": 0.592,
    "mean_error": 0.186,
    "p90_error": 0.363,
    "land_x_mean": 2.531,
    "land_x_std": 0.210,
    "land_y_mean": 0.034,
    "land_y_std": 0.076,
    "corr_release_speed_vs_land_x": -0.678,
}

# ── Acceptance gates (PPO stage 5) ───────────────────────────────────────────

ACCEPTANCE = {
    "contact_rate": (">=", 0.95),
    "legal_serve_rate": (">=", 0.90),
    "net_contact_rate": ("<=", 0.05),
    "hit_15cm_rate": (">=", 0.60),
    "mean_error": ("<=", 0.15),
    "p90_error": ("<=", 0.25),
}


def build_center_cfg(
    num_envs: int = 32,
    residual_gating: bool = True,
) -> DropServeEnvCfg:
    """Environment config for the center-target residual policy and its baseline."""
    cfg = DropServeEnvCfg(num_envs=num_envs)
    cfg.reference_trajectory_path = str(FROZEN_REFERENCE_PATH)
    cfg.use_residual_control = True
    cfg.residual_gating = residual_gating
    cfg.residual_scale = RESIDUAL_SCALE
    cfg.clip_residual = CLIP_RESIDUAL
    cfg.curriculum_stage = 3
    cfg.terminate_on_contact = False
    cfg.terminate_on_first_far_bounce = True
    cfg.target_mode = "fixed"
    cfg.fixed_target = TARGET_XY
    cfg.fixed_target_idx = None
    cfg.use_target_reference_bank = False
    cfg.root_pos_range = ROOT_POS_RANGE
    cfg.root_rot_range = ROOT_ROT_RANGE
    cfg.root_vel_range = ROOT_VEL_RANGE
    cfg.joint_pos_range = JOINT_POS_RANGE
    cfg.joint_vel_range = JOINT_VEL_RANGE
    # No additional P4b perturbations. The frozen reset noise above and the
    # physical contact-loss release still produce real episode variation.
    cfg.perturb_joint_init = 0.0
    cfg.perturb_ball_pos = 0.0
    cfg.perturb_release_time = 0.0
    cfg.swing_speed_ff_gain = SWING_SPEED_FF_GAIN
    cfg.release_speed_ff_nominal = SWING_SPEED_FF_NOMINAL
    cfg.release_speed_ff_gain = RELEASE_SPEED_FF_GAIN
    cfg.release_velocity_override_mode = "none"
    return cfg


def evaluate_policy(
    cfg: DropServeEnvCfg,
    num_episodes: int,
    policy=None,
    max_steps: int = 400,
    seed: int | None = None,
    return_episodes: bool = False,
) -> dict | tuple[dict, list[dict]]:
    """Roll out ``policy`` (or zero actions) and return the frozen metric set.

    ``policy`` maps the observation TensorDict yielded by the vectorised env to
    the ``[num_envs, action_dim]`` residual action, which is what rsl_rl's
    ``act_inference`` expects.  Episode counting follows the P6 strict
    evaluation: only complete episodes that reached the legal-serve state
    machine end are counted.
    Set ``return_episodes=True`` when a caller needs the raw complete-episode
    records for a pooled multi-seed summary.
    """
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
    if not FROZEN_REFERENCE_PATH.is_file():
        raise FileNotFoundError(f"Frozen reference missing: {FROZEN_REFERENCE_PATH}")

    vec_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    episodes: list[dict] = []
    residual_mean: list[float] = []
    residual_max = 0.0
    window_value: list[float] = []
    window_weight: list[float] = []
    duty_all: list[float] = []

    obs = vec_env.get_observations()
    steps = 0
    while len(episodes) < num_episodes and steps < max_steps * cfg.num_envs:
        if policy is None:
            actions = torch.zeros(cfg.num_envs, vec_env.num_actions)
        else:
            # A rollout never needs gradients, and the env writes the action into
            # buffers it later hands to NumPy, so a grad-carrying tensor crashes
            # inside step().  Callers must not have to remember their own no_grad.
            actions = policy(obs).detach()
        obs, rewards, dones, extras = vec_env.step(actions)
        steps += 1
        log = extras.get("log", {})
        if "residual_rad_mean" in log:
            residual_mean.append(log["residual_rad_mean"])
            residual_max = max(residual_max, log.get("residual_rad_max", 0.0))
            duty = float(log.get("residual_gate_open_rate", 0.0))
            duty_all.append(duty)
            if duty > 0.0:
                window_value.append(float(log.get("residual_rad_open_mean", 0.0)))
                window_weight.append(duty)
        episodes.extend(extras.get("episodes", []))

    vec_env.close()
    episodes = episodes[:num_episodes]
    if len(episodes) != num_episodes:
        raise RuntimeError(
            f"Only {len(episodes)}/{num_episodes} complete episodes collected; "
            "raise max_steps. Partial runs cannot be evaluated."
        )

    metrics = _summarize_episodes(episodes)
    metrics.update({
        "steps": steps,
        "residual_rad_mean": float(np.mean(residual_mean)) if residual_mean else 0.0,
        "residual_rad_max": float(residual_max),
        # Budget actually used while the gate is open, which is the only place the
        # policy can act; the plain mean above is diluted by the duty cycle.
        "residual_rad_window_mean": (
            float(np.average(window_value, weights=window_weight)) if window_value else 0.0
        ),
        "gate_open_duty": float(np.mean(duty_all)) if duty_all else 0.0,
    })
    metrics["gates"] = {
        name: _check(name, op, limit, metrics.get(name))
        for name, (op, limit) in ACCEPTANCE.items()
    }
    metrics["accepted"] = all(metrics["gates"].values())
    return (metrics, episodes) if return_episodes else metrics


def _summarize_episodes(episodes: list[dict]) -> dict:
    """Deterministically summarize complete episodes under the formal protocol.

    Hit@K uses *all complete episodes* as its denominator.  Distributional
    landing statistics necessarily use only episodes with a valid far-side
    landing, and ``landing_coverage`` makes that survivor subset explicit.
    """
    if not episodes:
        raise ValueError("Cannot summarize an empty episode set")

    total = len(episodes)
    errors, land_x, land_y = [], [], []
    paired_speed, paired_land_x = [], []
    all_release_speed = []
    for ep in episodes:
        velocity = ep.get("release_velocity")
        if velocity is not None and len(velocity) > 0:
            all_release_speed.append(float(np.linalg.norm(velocity)))

        error = ep.get("landing_error")
        landing_xy = ep.get("landing_xy")
        if error is None or landing_xy is None:
            continue
        errors.append(float(error))
        land_x.append(float(landing_xy[0]))
        land_y.append(float(landing_xy[1]))
        if velocity is not None and len(velocity) > 0:
            paired_speed.append(float(np.linalg.norm(velocity)))
            paired_land_x.append(float(landing_xy[0]))

    errors_arr = np.asarray(errors, dtype=np.float64)
    land_x_arr = np.asarray(land_x, dtype=np.float64)
    land_y_arr = np.asarray(land_y, dtype=np.float64)
    release_speed_arr = np.asarray(all_release_speed, dtype=np.float64)
    paired_speed_arr = np.asarray(paired_speed, dtype=np.float64)
    paired_land_x_arr = np.asarray(paired_land_x, dtype=np.float64)

    return {
        "episodes": total,
        "valid_landing_episodes": int(errors_arr.size),
        "landing_coverage": float(errors_arr.size / total),
        "contact_rate": _rate(episodes, "contact"),
        "net_cross_rate": _rate(episodes, "net_cross"),
        "landed_rate": _rate(episodes, "landed"),
        "legal_serve_rate": _rate(episodes, "legal_serve"),
        "net_contact_rate": _rate(episodes, "net_contact"),
        # Formal invariant: missed/no-landing episodes count as Hit@K failures.
        "hit_15cm_rate": float(np.count_nonzero(errors_arr < 0.15) / total),
        "hit_20cm_rate": float(np.count_nonzero(errors_arr < 0.20) / total),
        # The following describe the valid-landing subset only.
        "mean_error": float(errors_arr.mean()) if errors_arr.size else None,
        "p90_error": float(np.percentile(errors_arr, 90)) if errors_arr.size else None,
        "land_x_mean": float(land_x_arr.mean()) if land_x_arr.size else None,
        "land_x_std": float(land_x_arr.std()) if land_x_arr.size else None,
        "land_y_mean": float(land_y_arr.mean()) if land_y_arr.size else None,
        "land_y_std": float(land_y_arr.std()) if land_y_arr.size else None,
        "release_speed_mean": (
            float(release_speed_arr.mean()) if release_speed_arr.size else None
        ),
        "release_speed_std": (
            float(release_speed_arr.std()) if release_speed_arr.size else None
        ),
        "corr_release_speed_vs_land_x": (
            float(np.corrcoef(paired_speed_arr, paired_land_x_arr)[0, 1])
            if (
                paired_speed_arr.size > 2
                and paired_speed_arr.std() > 0.0
                and paired_land_x_arr.std() > 0.0
            ) else None
        ),
    }


def _rate(episodes, key):
    return sum(bool(ep.get(key, False)) for ep in episodes) / len(episodes)


def _check(name, op, limit, value):
    if value is None:
        return False
    return value >= limit if op == ">=" else value <= limit


def format_report(metrics: dict, title: str) -> str:
    lines = ["=" * 74, title, "=" * 74]
    rows = [
        ("Episodes", "episodes", "{:.0f}"),
        ("Landing coverage", "landing_coverage", "{:.1%}"),
        ("Valid landing episodes", "valid_landing_episodes", "{:.0f}"),
        ("Contact rate", "contact_rate", "{:.1%}"),
        ("Legal serve rate", "legal_serve_rate", "{:.1%}"),
        ("Net contact rate", "net_contact_rate", "{:.1%}"),
        ("Hit@15cm", "hit_15cm_rate", "{:.1%}"),
        ("Hit@20cm", "hit_20cm_rate", "{:.1%}"),
        ("Mean error (m)", "mean_error", "{:.4f}"),
        ("P90 error (m)", "p90_error", "{:.4f}"),
        ("Land X mean/std", "land_x_mean", "{:.4f}"),
        ("Land Y mean/std", "land_y_mean", "{:.4f}"),
        ("Release speed mean (m/s)", "release_speed_mean", "{:.4f}"),
        ("Release speed std (m/s)", "release_speed_std", "{:.4f}"),
        ("corr(relV, land X)", "corr_release_speed_vs_land_x", "{:.3f}"),
        ("Residual in-window mean (rad)", "residual_rad_window_mean", "{:.5f}"),
        ("Residual step mean (rad)", "residual_rad_mean", "{:.5f}"),
        ("Residual step max (rad)", "residual_rad_max", "{:.5f}"),
        ("Gate open duty", "gate_open_duty", "{:.1%}"),
    ]
    for label, key, spec in rows:
        value = metrics.get(key)
        text = "n/a" if value is None else spec.format(value)
        extra = ""
        if key == "land_x_mean" and metrics.get("land_x_std") is not None:
            extra = f" / {metrics['land_x_std']:.4f}"
        if key == "land_y_mean" and metrics.get("land_y_std") is not None:
            extra = f" / {metrics['land_y_std']:.4f}"
        mark = ""
        if key in ACCEPTANCE:
            ok = metrics["gates"].get(key)
            op, limit = ACCEPTANCE[key]
            mark = f"  {op}{limit:g}  {'OK' if ok else 'X'}"
        lines.append(f"{label:<30s} {text}{extra}{mark}")
    lines.append("-" * 74)
    lines.append("Hit@K uses all complete episodes; mean/P90 use valid-landing episodes.")
    lines.append(f"Acceptance: {'PASS' if metrics['accepted'] else 'FAIL'}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seeds", type=str, default="0")
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    all_results = {}
    pooled_episodes = []
    episodes_by_seed = {}
    for seed in seeds:
        cfg = build_center_cfg(num_envs=args.num_envs)
        metrics, episodes = evaluate_policy(
            cfg, args.episodes, policy=None, seed=seed, return_episodes=True
        )
        print(format_report(metrics, f"Zero-residual frozen baseline  (seed {seed})"))
        print()
        all_results[f"seed{seed}"] = metrics
        episodes_by_seed[f"seed{seed}"] = episodes
        pooled_episodes.extend(episodes)

    # Per-seed verdicts plus the pooled episode set the plan requires: every seed
    # must pass on its own AND the pooled set must pass.
    # Pool the original episode records, rather than averaging per-seed P90,
    # standard deviation, correlation, or survivor-subset means.
    pooled = _summarize_episodes(pooled_episodes)
    pooled_steps = sum(all_results[f"seed{s}"]["steps"] for s in seeds)
    pooled["steps"] = pooled_steps
    for key in ("residual_rad_mean", "residual_rad_window_mean", "gate_open_duty"):
        pooled[key] = float(sum(
            all_results[f"seed{s}"][key] * all_results[f"seed{s}"]["steps"]
            for s in seeds
        ) / pooled_steps) if pooled_steps else 0.0
    pooled["residual_rad_max"] = max(
        all_results[f"seed{s}"]["residual_rad_max"] for s in seeds
    )
    pooled["gates"] = {
        name: _check(name, op, limit, pooled.get(name))
        for name, (op, limit) in ACCEPTANCE.items()
    }
    pooled["pooled_gates_passed"] = all(pooled["gates"].values())
    pooled["all_seeds_accepted"] = all(
        all_results[f"seed{s}"]["accepted"] for s in seeds
    )
    pooled["accepted"] = (
        pooled["pooled_gates_passed"] and pooled["all_seeds_accepted"]
    )
    print(format_report(pooled, f"Pooled baseline  ({len(seeds)} seeds x {args.episodes} ep)"))

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "frozen_config": {
                "reference": str(FROZEN_REFERENCE_PATH),
                "swing_speed_ff_gain": SWING_SPEED_FF_GAIN,
                "swing_speed_ff_nominal": SWING_SPEED_FF_NOMINAL,
                "release_speed_ff_gain": RELEASE_SPEED_FF_GAIN,
                "target_xy": list(TARGET_XY),
                # The environment is configured with the policy residual
                # budget, but the evaluated action is exactly zero.
                "residual_scale": RESIDUAL_SCALE,
                "residual_action": "zero",
                "reset_noise": {
                    "root_pos_range": ROOT_POS_RANGE,
                    "root_rot_range": ROOT_ROT_RANGE,
                    "root_vel_range": ROOT_VEL_RANGE,
                    "joint_pos_range": JOINT_POS_RANGE,
                    "joint_vel_range": JOINT_VEL_RANGE,
                },
                "extra_perturbations": {
                    "joint_init": 0.0,
                    "ball_pos": 0.0,
                    "release_time": 0.0,
                },
            },
            "recorded_reference_baseline": ZERO_RESIDUAL_BASELINE,
            "per_seed": all_results,
            "episodes_by_seed": episodes_by_seed,
            "pooled": pooled,
        }, indent=2))
        print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
