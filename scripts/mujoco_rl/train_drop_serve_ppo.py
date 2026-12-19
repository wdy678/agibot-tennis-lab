#!/usr/bin/env python3
"""Train drop-serve with rsl_rl OnPolicyRunner + MuJoCo ThreadedVecEnv.

Usage:
    python scripts/mujoco_rl/train_drop_serve.py [num_envs] [max_iter] [log_dir]
    
Example:
    python scripts/mujoco_rl/train_drop_serve.py 64 100 logs/drop_serve/ppo
"""

import sys
import time
import os

sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg
from rsl_rl.runners import OnPolicyRunner


def main():
    num_envs = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    max_iter = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    log_dir = sys.argv[3] if len(sys.argv) > 3 else "logs/drop_serve/ppo"

    os.makedirs(log_dir, exist_ok=True)

    # Create environment config
    cfg = DropServeEnvCfg(num_envs=num_envs)
    
    # Create threaded vec env with drop_serve task
    env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")

    # Training config
    train_cfg = {
        "num_steps_per_env": 64,
        "max_iterations": max_iter,
        "save_interval": 50,
        "empirical_normalization": False,
        "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
        "seed": 0,
        "clip_actions": 3.0,  # Residual actions clipped to [-3, 3]
        "policy": {
            "class_name": "ActorCritic",
            "init_noise_std": 0.2,  # Reduced for residual fine-tuning
            "actor_hidden_dims": [256, 128, 64],
            "critic_hidden_dims": [256, 128, 64],
            "activation": "elu",
        },
        "algorithm": {
            "class_name": "PPO",
            "gamma": 0.99,
            "lam": 0.95,
            "clip_param": 0.1,  # Reduced for more conservative updates
            "entropy_coef": 0.002,  # Reduced to encourage exploitation
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "num_learning_epochs": 3,  # Reduced
            "num_mini_batches": 4,
            "learning_rate": 1.5e-4,  # Fixed lr
            "schedule": "fixed",  # Changed from adaptive
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
        },
    }

    print("=" * 60)
    print("Drop Serve PPO Training")
    print("=" * 60)
    print(f"Num envs: {num_envs}")
    print(f"Max iterations: {max_iter}")
    print(f"Log dir: {log_dir}")
    print(f"Obs dim: {env.observation_space.shape[0]}")
    print(f"Action dim: {env.num_actions}")
    print(f"Max episode length: {env.max_episode_length}")
    print()

    # Create runner
    runner = OnPolicyRunner(env, train_cfg, log_dir=log_dir, device="cpu")

    # Train
    t0 = time.time()
    runner.learn(num_learning_iterations=max_iter, init_at_random_ep_len=False)
    dt = time.time() - t0

    print()
    print("=" * 60)
    print(f"Training complete: {max_iter} iterations in {dt:.1f}s ({dt/max_iter:.2f}s/iter)")
    print("=" * 60)
    
    env.close()


if __name__ == "__main__":
    main()
