#!/usr/bin/env python3
"""Measure the frozen-eval noise floor before trusting a checkpoint as better.

Stage 4 stopped with ``best.pt`` looking better than the baseline while its
residual was still ~5e-5 rad, i.e. physically the same controller.  That can only
mean the eval-to-eval movement is noise, so quantify it: roll the checkpoint and
the zero-residual policy out under identical settings across several eval seeds
and report the per-seed spread next to the checkpoint-minus-zero delta.

A checkpoint only counts as improved if its gain over zero is larger than the
seed-to-seed scatter of the zero policy itself.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))
sys.path.insert(0, str(_ROOT / "scripts/mujoco_rl"))

import argparse
import json

import numpy as np
import torch
from rsl_rl.modules import ActorCritic

from center_residual_baseline import build_center_cfg, evaluate_policy
from mujoco_envs.tasks.drop_serve_cfg import RIGHT_ARM_ACTION_DIM, RIGHT_ARM_OBS_DIM
from train_drop_serve_center_residual import build_train_cfg

COMPARE_KEYS = (
    "hit_15cm_rate",
    "hit_20cm_rate",
    "mean_error",
    "p90_error",
    "legal_serve_rate",
    "net_contact_rate",
)


def load_policy(path: Path, num_actions: int) -> ActorCritic:
    train_cfg = build_train_cfg(max_iterations=1, save_interval=1, seed=0)
    obs = {"policy": torch.zeros(1, RIGHT_ARM_OBS_DIM)}
    policy = ActorCritic(
        obs=obs,
        obs_groups=train_cfg["obs_groups"],
        num_actions=num_actions,
        actor_obs_normalization=train_cfg["empirical_normalization"],
        critic_obs_normalization=train_cfg["empirical_normalization"],
        actor_hidden_dims=train_cfg["policy"]["actor_hidden_dims"],
        critic_hidden_dims=train_cfg["policy"]["critic_hidden_dims"],
        activation=train_cfg["policy"]["activation"],
        init_noise_std=train_cfg["policy"]["init_noise_std"],
    )
    state = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
    policy.load_state_dict(state, strict=True)
    policy.eval()
    return policy


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=str, required=True, help="rsl_rl .pt to score")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--seeds", type=str, default="4242,777,1234")
    ap.add_argument("--output", type=str, required=True)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    policy = load_policy(Path(args.checkpoint), num_actions=RIGHT_ARM_ACTION_DIM)
    with torch.no_grad():
        probe = policy.act_inference(
            {"policy": torch.ones(1, RIGHT_ARM_OBS_DIM)}
        )
    print(f"checkpoint action scale: max |a| on all-ones obs = {probe.abs().max():.6f}")

    rows = {}
    for label, fn in (("zero", None), ("checkpoint", policy.act_inference)):
        per_seed = []
        for seed in seeds:
            metrics = evaluate_policy(
                build_center_cfg(num_envs=args.num_envs),
                args.episodes,
                policy=fn,
                seed=seed,
            )
            per_seed.append(metrics)
            print(
                f"  {label:<10s} seed {seed}: hit15 {metrics['hit_15cm_rate']:.3f}"
                f" mean {metrics['mean_error']:.4f} p90 {metrics['p90_error']:.4f}"
                f" legal {metrics['legal_serve_rate']:.3f}"
                f" reswin {metrics['residual_rad_window_mean']:.6f}"
            )
        rows[label] = per_seed

    summary = {"checkpoint": args.checkpoint, "episodes_per_eval": args.episodes,
               "seeds": seeds, "per_seed": rows, "spread": {}, "delta": {}}
    print()
    for key in COMPARE_KEYS:
        zero_vals = np.array([r[key] for r in rows["zero"]], dtype=np.float64)
        ckpt_vals = np.array([r[key] for r in rows["checkpoint"]], dtype=np.float64)
        spread = float(zero_vals.max() - zero_vals.min())
        delta = float((ckpt_vals - zero_vals).mean())
        summary["spread"][key] = spread
        summary["delta"][key] = delta
        verdict = "within noise" if abs(delta) <= spread else "EXCEEDS noise floor"
        print(f"{key:<20s} zero spread {spread:>8.4f}   ckpt-zero delta {delta:>+8.4f}   {verdict}")

    Path(args.output).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
