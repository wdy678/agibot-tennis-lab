#!/usr/bin/env python3
"""Sanity check for fixed trained policy."""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch
from mujoco_envs.base_env import MuJoCoEnvCfg, ThreadedVecEnv
from mujoco_envs.tasks.stand_balance_simple import StandBalanceSimpleEnv


def test_policy(env, policy_name, action_fn, num_steps=5000):
    """Run for num_steps and collect average reward per episode."""
    obs = env.get_observations()

    total_reward = 0.0
    episode_count = 0
    episode_rewards = []
    current_ep_reward = 0.0

    for step in range(num_steps):
        actions = action_fn(obs, step)
        obs, rew, done, extras = env.step(actions)

        current_ep_reward += rew.mean().item()
        total_reward += rew.mean().item()

        if done.any():
            episode_count += done.sum().item()
            episode_rewards.append(current_ep_reward)
            current_ep_reward = 0.0

    avg_reward = total_reward / num_steps
    avg_ep_length = num_steps / max(episode_count, 1)

    print(f"{policy_name}:")
    print(f"  Avg reward/step: {avg_reward:.4f}")
    print(f"  Episodes: {episode_count}")
    print(f"  Avg episode length: {avg_ep_length:.1f}/{env.max_episode_length}")
    if episode_rewards:
        print(f"  Avg reward/episode: {sum(episode_rewards)/len(episode_rewards):.2f}")
    print()

    return avg_reward, avg_ep_length


def main():
    cfg = MuJoCoEnvCfg(num_envs=8)
    env = ThreadedVecEnv(cfg=cfg, env_cls=StandBalanceSimpleEnv, device="cpu")

    print("=" * 70)
    print("Sanity check: FIXED trained policy (observation bug fixed)")
    print("=" * 70)
    print()

    # Zero-action policy
    def zero_action(obs, step):
        return torch.zeros(env.num_envs, env.num_actions)

    r0, l0 = test_policy(env, "Zero-action", zero_action, num_steps=5000)

    # Random policy
    def random_action(obs, step):
        return torch.randn(env.num_envs, env.num_actions) * 0.1

    r_rand, l_rand = test_policy(env, "Random (std=0.1)", random_action, num_steps=5000)

    # Load trained policy
    import os
    model_path = "logs/mujoco_rl/stand_balance_fixed/model_499.pt"
    if os.path.exists(model_path):
        from rsl_rl.runners import OnPolicyRunner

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

        def trained_action(obs, step):
            with torch.no_grad():
                return policy.act_inference(obs)

        r_train, l_train = test_policy(env, "Trained (FIXED, 500 iter)", trained_action, num_steps=5000)

        print("=" * 70)
        print("Summary:")
        print(f"  Zero-action:  reward={r0:.2f}, length={l0:.1f}")
        print(f"  Random:       reward={r_rand:.2f}, length={l_rand:.1f}")
        print(f"  Trained:      reward={r_train:.2f}, length={l_train:.1f}")
        print()

        if r_train > r0 and r_train > r_rand:
            print("✓✓✓ SUCCESS: Trained policy is better than baselines!")
            print("    Training is working correctly.")
        else:
            print("✗ Trained policy is NOT better than baselines")

        dummy_env.close()
    else:
        print(f"Model not found: {model_path}")

    env.close()


if __name__ == "__main__":
    main()
