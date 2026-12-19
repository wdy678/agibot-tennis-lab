#!/usr/bin/env python3
"""P3.1: Check if scripted reference poses are covered by action scale/clamp/actuator.

For each waypoint (q_pre, q_hit, q_post) of the best P1C-2 center trajectory:
  action = (target_q - default_q) / action_scale
Check:
  - |action| <= clip_actions
  - target_q within joint limits
  - Actuator can track within control dt
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))

from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg
from mujoco_envs.adapters import RIGHT_ARM_JOINT_NAMES
from mujoco_envs.tasks.drop_serve import DropServeEnv


def main():
    archive_path = ROOT / "artifacts/drop_serve/scripted/p1_multi_target/p1_multi_target_archive.json"
    config_path = ROOT / "artifacts/drop_serve/scripted/p1_multi_target/center_reference_config.json"

    archive = json.load(open(archive_path))
    config = json.load(open(config_path))

    center_params = archive["targets"]["center"]["best_params"]
    q_pre = np.array(config["q_pre"])
    q_hit = np.array(config["q_hit"])
    q_post = np.array(config["q_post"])

    print("=" * 70)
    print("P3.1: Action Coverage Check")
    print("=" * 70)
    print(f"\nCenter target params: {center_params}")
    print(f"Waypoints loaded from: {config_path}")

    cfg = DropServeEnvCfg(num_envs=1, root_vel_range=0.0, joint_pos_range=0.0, joint_vel_range=0.0)
    env = DropServeEnv(cfg=cfg, device="cpu")

    default_q = env._default_right_arm_pos.cpu().numpy()
    action_scales = env._right_arm_action_scales.cpu().numpy()
    joint_limits = env._right_arm_target_limits.cpu().numpy()
    clip_actions = cfg.clip_actions

    print(f"\nDefault right arm q: {default_q}")
    print(f"Action scales: {action_scales}")
    print(f"Clip actions: {clip_actions}")
    print(f"Joint limits shape: {joint_limits.shape}")

    waypoints = {"q_pre": q_pre, "q_hit": q_hit, "q_post": q_post}
    all_ok = True

    for name, q_target in waypoints.items():
        print(f"\n--- {name} ---")
        print(f"  Target q: {q_target}")

        action = (q_target - default_q) / action_scales
        print(f"  Required action: {action}")

        action_clipped = np.clip(action, -clip_actions, clip_actions)
        action_saturated = np.any(np.abs(action) > clip_actions)
        if action_saturated:
            print(f"  WARNING: Action SATURATED (|action| > {clip_actions})")
            print(f"    Saturated joints: {np.where(np.abs(action) > clip_actions)[0]}")
            print(f"    Values: {action[np.abs(action) > clip_actions]}")
            all_ok = False
        else:
            print(f"  OK: Action within clip range")

        for j, jname in enumerate(RIGHT_ARM_JOINT_NAMES):
            lo, hi = joint_limits[j]
            if q_target[j] < lo or q_target[j] > hi:
                print(f"  WARNING: {jname} = {q_target[j]:.4f} outside limits [{lo:.4f}, {hi:.4f}]")
                all_ok = False
            else:
                margin_lo = q_target[j] - lo
                margin_hi = hi - q_target[j]
                min_margin = min(margin_lo, margin_hi)
                if min_margin < 0.02:
                    print(f"  CAUTION: {jname} within {min_margin:.4f} rad of limit")

        q_after_clamp = default_q + action_clipped * action_scales
        tracking_error = np.max(np.abs(q_target - q_after_clamp))
        print(f"  Max tracking error after clamp: {tracking_error:.6f} rad")
        if tracking_error > 0.01:
            print(f"  WARNING: Tracking error > 10mrad")
            all_ok = False

    print(f"\n{'='*70}")
    if all_ok:
        print("RESULT: All waypoints covered by action space")
    else:
        print("RESULT: Some waypoints NOT fully covered")
    print(f"{'='*70}")

    env.close()
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
