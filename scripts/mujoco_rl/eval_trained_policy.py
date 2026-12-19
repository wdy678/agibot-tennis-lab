#!/usr/bin/env python3
"""Simple evaluation: run trained policy in single environment."""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch
from mujoco_envs.base_env import MuJoCoEnvCfg
from mujoco_envs.tasks.stand_balance_simple import StandBalanceSimpleEnv


def main():
    cfg = MuJoCoEnvCfg(num_envs=1)
    env = StandBalanceSimpleEnv(cfg=cfg, device="cpu")

    print("=" * 70)
    print("Simple evaluation: single environment, 500 steps")
    print("=" * 70)
    print()

    # Load trained policy
    import os
    model_path = "logs/mujoco_rl/stand_balance_fixed/model_499.pt"
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return

    from rsl_rl.runners import OnPolicyRunner
    from mujoco_envs.base_env import ThreadedVecEnv

    dummy_cfg = MuJoCoEnvCfg(num_envs=1)
    dummy_env = ThreadedVecEnv(cfg=dummy_cfg, env_cls=StandBalanceSimpleEnv, device="cpu")

    train_cfg = {
        "num_steps_per_env": 64,
        "max_iterations": 500,
        "save_interval": 50,
        "empirical_normalization": False,
        "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
        "seed": 0,
        "clip_actions": 10.0,
        "policy": {
            "class_name": "ActorCritic",
            "init_noise_std": 0.4,
            "actor_hidden_dims": [256, 128],
            "critic_hidden_dims": [256, 128],
            "activation": "elu",
        },
        "algorithm": {
            "class_name": "PPO",
            "gamma": 0.99,
            "lam": 0.95,
            "clip_param": 0.2,
            "entropy_coef": 0.005,
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 3e-4,
            "schedule": "adaptive",
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
        },
    }

    runner = OnPolicyRunner(dummy_env, train_cfg, log_dir="logs/mujoco_rl/stand_balance_fixed", device="cpu")
    runner.load(model_path, load_optimizer=False)
    policy = runner.alg.policy
    policy.eval()

    dummy_env.close()

    # Run evaluation
    env.reset_idx([0])
    obs = env.get_observations()

    total_reward = 0.0
    episode_count = 0
    episode_lengths = []
    current_ep_length = 0

    for step in range(500):
        with torch.no_grad():
            actions = policy.act_inference(obs)

        obs, rew, done, extras = env.step(actions)

        total_reward += rew[0].item()
        current_ep_length += 1

        if done[0].item():
            episode_count += 1
            episode_lengths.append(current_ep_length)
            current_ep_length = 0

        if step % 100 == 0:
            print(f"Step {step}: reward={rew[0].item():.2f}, done={done[0].item()}, height={obs['policy'][0, 9].item():.4f}")

    if current_ep_length > 0:
        episode_lengths.append(current_ep_length)

    print()
    print("=" * 70)
    print(f"Total steps: 500")
    print(f"Episodes: {episode_count}")
    print(f"Episode lengths: {episode_lengths}")
    print(f"Avg episode length: {sum(episode_lengths)/len(episode_lengths):.1f}")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Avg reward/step: {total_reward/500:.4f}")
    print()

    env.close()


if __name__ == "__main__":
    main()
