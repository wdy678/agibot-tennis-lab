#!/usr/bin/env python3
"""Quick test of drop serve environment."""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch
from mujoco_envs.base_env import MuJoCoEnvCfg
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg


def main():
    print("=" * 70)
    print("Drop Serve Environment Test")
    print("=" * 70)
    print()

    cfg = DropServeEnvCfg(num_envs=2)
    env = DropServeEnv(cfg=cfg, device="cpu")

    print(f"Action dim: {env.num_actions}")
    print(f"Observation dim: {env.observation_space.shape[0]}")
    print(f"Max episode length: {env.max_episode_length}")
    print()

    # Test basic stepping
    print("Testing 100 random steps...")
    obs = env.get_observations()
    print(f"Initial obs shape: {obs['policy'].shape}")
    print(f"Initial obs range: [{obs['policy'].min().item():.4f}, {obs['policy'].max().item():.4f}]")

    for step in range(100):
        actions = torch.randn(2, env.num_actions) * 0.1
        obs, rew, done, extras = env.step(actions)

        if step % 20 == 0:
            print(f"  Step {step}: reward={rew.tolist()}, done={done.tolist()}")

    print()
    print("Testing episode completion...")
    total_reward = torch.zeros(2)
    step_count = 0

    while not done.all().item() and step_count < env.max_episode_length:
        actions = torch.randn(2, env.num_actions) * 0.1
        obs, rew, done, extras = env.step(actions)
        total_reward += rew
        step_count += 1

    print(f"Episode completed in {step_count} steps")
    print(f"Total reward: {total_reward.tolist()}")
    print()
    print("✅ Test passed!")


if __name__ == "__main__":
    main()
