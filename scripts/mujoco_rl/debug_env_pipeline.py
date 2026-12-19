#!/usr/bin/env python3
"""Debug: verify environment responds to actions correctly."""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch
import numpy as np
from mujoco_envs.base_env import MuJoCoEnvCfg, ThreadedVecEnv
from mujoco_envs.tasks.stand_balance_simple import StandBalanceSimpleEnv


def main():
    cfg = MuJoCoEnvCfg(num_envs=1)
    env = ThreadedVecEnv(cfg=cfg, env_cls=StandBalanceSimpleEnv, device="cpu")

    print("=" * 70)
    print("Debug: verify action→observation pipeline")
    print("=" * 70)
    print()

    # Test 1: zero action should keep robot near initial state
    print("Test 1: Zero action for 100 steps")
    obs = env.get_observations()
    initial_height = obs["policy"][0, 9].item()
    print(f"  Initial height: {initial_height:.4f}")

    for step in range(100):
        actions = torch.zeros(1, env.num_actions)
        obs, rew, done, extras = env.step(actions)

    final_height = obs["policy"][0, 9].item()
    print(f"  Final height: {final_height:.4f}")
    print(f"  Height change: {final_height - initial_height:.4f}")
    print(f"  Done: {done[0].item()}")
    print()

    # Test 2: constant positive action should move joints
    print("Test 2: Constant positive action (0.5) for 100 steps")
    env._envs[0].reset_idx([0])
    obs = env.get_observations()
    initial_balance_pos = obs["policy"][0, 10:25].clone()
    print(f"  Initial balance pos (first 3): {initial_balance_pos[:3].numpy()}")

    for step in range(100):
        actions = torch.ones(1, env.num_actions) * 0.5
        obs, rew, done, extras = env.step(actions)

    final_balance_pos = obs["policy"][0, 10:25]
    print(f"  Final balance pos (first 3): {final_balance_pos[:3].numpy()}")
    print(f"  Position change (first 3): {(final_balance_pos[:3] - initial_balance_pos[:3]).numpy()}")
    print(f"  Done: {done[0].item()}")
    print()

    # Test 3: check if action scales are reasonable
    print("Test 3: Action scales")
    from mujoco_envs.adapters import BALANCE_JOINT_NAMES, BALANCE_ACTION_SCALES
    print(f"  Joint names: {BALANCE_JOINT_NAMES[:5]}")
    print(f"  Action scales: {[BALANCE_ACTION_SCALES.get(n, 0.1) for n in BALANCE_JOINT_NAMES[:5]]}")
    print()

    # Test 4: check observation ranges
    print("Test 4: Observation ranges over 100 random steps")
    env._envs[0].reset_idx([0])
    obs = env.get_observations()

    obs_min = obs["policy"][0].clone()
    obs_max = obs["policy"][0].clone()

    for step in range(100):
        actions = torch.randn(1, env.num_actions) * 0.3
        obs, rew, done, extras = env.step(actions)
        obs_min = torch.min(obs_min, obs["policy"][0])
        obs_max = torch.max(obs_max, obs["policy"][0])

    print(f"  Obs min range: [{obs_min.min().item():.4f}, {obs_min.max().item():.4f}]")
    print(f"  Obs max range: [{obs_max.min().item():.4f}, {obs_max.max().item():.4f}]")
    print(f"  Obs range (max-min): [{(obs_max-obs_min).min().item():.4f}, {(obs_max-obs_min).max().item():.4f}]")
    print()

    # Test 5: check if reward responds to actions
    print("Test 5: Reward comparison")
    env._envs[0].reset_idx([0])
    obs = env.get_observations()

    # Zero action
    rew_zero = 0.0
    for step in range(50):
        actions = torch.zeros(1, env.num_actions)
        obs, rew, done, extras = env.step(actions)
        rew_zero += rew[0].item()

    # Random action
    env._envs[0].reset_idx([0])
    obs = env.get_observations()
    rew_random = 0.0
    for step in range(50):
        actions = torch.randn(1, env.num_actions) * 0.1
        obs, rew, done, extras = env.step(actions)
        rew_random += rew[0].item()

    print(f"  Zero action reward (50 steps): {rew_zero:.2f}")
    print(f"  Random action reward (50 steps): {rew_random:.2f}")
    print(f"  Difference: {rew_zero - rew_random:.2f}")
    print()

    env.close()


if __name__ == "__main__":
    main()
