#!/usr/bin/env python3
"""Train with reduced PD gains (pd_gain_scale=0.2) to improve exploration."""

import sys
import time
import os

sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch
from mujoco_envs.base_env import MuJoCoEnvCfg, ThreadedVecEnv
from mujoco_envs.tasks.stand_balance_simple import StandBalanceSimpleEnv
from rsl_rl.runners import OnPolicyRunner


def main():
    num_envs = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    max_iter = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    log_dir = sys.argv[3] if len(sys.argv) > 3 else "logs/mujoco_rl/stand_balance_lowgain"

    os.makedirs(log_dir, exist_ok=True)

    cfg = MuJoCoEnvCfg(num_envs=num_envs, pd_gain_scale=0.2)
    env = ThreadedVecEnv(cfg=cfg, env_cls=StandBalanceSimpleEnv, device="cpu")

    train_cfg = {
        "num_steps_per_env": 64,
        "max_iterations": max_iter,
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

    print(f"Training with PD gain scale = 0.2 (knee kp: 5000 → 1000)")
    print(f"Config: {num_envs} envs, {max_iter} iterations")
    print(f"Log dir: {log_dir}")
    print(f"Obs dim: {env.observation_space.shape[0]}, Action dim: {env.num_actions}")

    runner = OnPolicyRunner(env, train_cfg, log_dir=log_dir, device="cpu")

    t0 = time.time()
    runner.learn(num_learning_iterations=max_iter, init_at_random_ep_len=False)
    dt = time.time() - t0

    print(f"\nTraining complete: {max_iter} iterations in {dt:.1f}s ({dt/max_iter:.2f}s/iter)")
    env.close()


if __name__ == "__main__":
    main()
