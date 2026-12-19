#!/usr/bin/env python3
"""Quick test of ball toss environment."""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch
from mujoco_envs.base_env import MuJoCoEnvCfg, ThreadedVecEnv
from mujoco_envs.tasks.ball_toss import BallTossEnv


def main():
    print("=" * 70)
    print("Ball Toss Environment Test")
    print("=" * 70)
    print()

    cfg = MuJoCoEnvCfg(num_envs=1)
    env = BallTossEnv(cfg=cfg, device="cpu")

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
        actions = torch.randn(1, env.num_actions) * 0.1
        obs, rew, done, extras = env.step(actions)

        if step % 20 == 0:
            print(f"  Step {step}: reward={rew[0].item():.4f}, done={done[0].item()}")

    print()
    print("Testing episode completion...")
    total_reward = 0.0
    step_count = 0

    while not done[0].item() and step_count < env.max_episode_length:
        actions = torch.randn(1, env.num_actions) * 0.1
        obs, rew, done, extras = env.step(actions)
        total_reward += rew[0].item()
        step_count += 1

    print(f"Episode completed in {step_count} steps")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Average reward/step: {total_reward / max(step_count, 1):.4f}")
    print()

    # Check ball state
    print("Ball state:")
    print(f"  Ball released: {env._ball_released[0].item()}")
    print(f"  Max ball height: {env._max_ball_height[0].item():.4f} m")
    print()

    print("=" * 70)
    print("✓ Ball toss environment test passed")
    print("=" * 70)

    env.close()


if __name__ == "__main__":
    main()
