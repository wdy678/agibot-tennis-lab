#!/usr/bin/env python3
"""P7 training: three-target discrete mode with accuracy-based reward.

Usage:
    python scripts/mujoco_rl/train_drop_serve_p7.py [num_envs] [max_iter] [log_dir] [seed]
    
Example:
    python scripts/mujoco_rl/train_drop_serve_p7.py 32 300 logs/drop_serve/p7/seed0 0
"""

import sys
import time
import os
import json
from collections import deque

sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch
import numpy as np
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg
from rsl_rl.runners import OnPolicyRunner


class P7MetricsVecEnv(ThreadedVecEnv):
    """Add per-target rolling episode metrics to the runner log."""

    _TARGET_NAMES = {0: "left", 1: "center", 2: "right"}

    def __init__(self, *args, metric_window=100, **kwargs):
        super().__init__(*args, **kwargs)
        self._target_episode_windows = {
            idx: deque(maxlen=metric_window) for idx in self._TARGET_NAMES
        }

    def step(self, actions):
        obs, rewards, dones, extras = super().step(actions)

        for episode in extras.get("episodes", []):
            target_idx = int(episode.get("target_idx", -1))
            if target_idx in self._target_episode_windows:
                self._target_episode_windows[target_idx].append(episode)

        log = extras.setdefault("log", {})
        for target_idx, target_name in self._TARGET_NAMES.items():
            episodes = self._target_episode_windows[target_idx]
            count = len(episodes)
            prefix = f"P7/{target_name}"
            log[f"{prefix}/sample_count"] = float(count)
            if count == 0:
                log[f"{prefix}/contact_rate"] = 0.0
                log[f"{prefix}/legal_serve_rate"] = 0.0
                log[f"{prefix}/landed_rate"] = 0.0
                log[f"{prefix}/hit_20cm_rate"] = 0.0
                log[f"{prefix}/mean_landing_error"] = 0.0
                continue

            log[f"{prefix}/contact_rate"] = sum(bool(ep["contact"]) for ep in episodes) / count
            log[f"{prefix}/legal_serve_rate"] = sum(
                bool(ep.get("legal_serve", False)) for ep in episodes
            ) / count
            log[f"{prefix}/landed_rate"] = sum(bool(ep["landed"]) for ep in episodes) / count
            errors = [
                float(ep["landing_error"])
                for ep in episodes
                if ep.get("landing_error") is not None
            ]
            log[f"{prefix}/hit_20cm_rate"] = (
                sum(error < 0.20 for error in errors) / count
            )
            log[f"{prefix}/mean_landing_error"] = (
                sum(errors) / len(errors) if errors else 0.0
            )

        return obs, rewards, dones, extras


def zero_init_actor_output(actor_critic, expected_num_actions):
    """Zero-initialize actor output layer to protect zero-residual baseline."""
    linear_layers = [
        (name, module)
        for name, module in actor_critic.actor.named_modules()
        if isinstance(module, torch.nn.Linear)
    ]
    if not linear_layers:
        raise RuntimeError("Actor contains no Linear layer to zero-initialize")
    name, output_layer = linear_layers[-1]
    if output_layer.out_features != expected_num_actions:
        raise RuntimeError(
            f"Last actor Linear has {output_layer.out_features} outputs; "
            f"expected {expected_num_actions}"
        )
    torch.nn.init.zeros_(output_layer.weight)
    torch.nn.init.zeros_(output_layer.bias)
    print(f"Zero-initialized actor output layer: {name}")


def main():
    num_envs = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    max_iter = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    log_dir = sys.argv[3] if len(sys.argv) > 3 else "logs/drop_serve/p7"
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0

    os.makedirs(log_dir, exist_ok=True)
    
    # Set random seeds
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Create environment config for P7
    cfg = DropServeEnvCfg(num_envs=num_envs)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 4  # P7: three-target training
    cfg.target_mode = "discrete"  # Left/center/right targets
    cfg.terminate_on_contact = False
    cfg.terminate_on_first_far_bounce = True
    cfg.residual_scale = 0.04  # Start conservative
    cfg.target_sigma = 0.30  # Initial accuracy radius
    cfg.use_target_reference_bank = True  # P7: use target-specific reference trajectories
    cfg.use_target_reference_bank = True
    cfg.reward_vx_scale = 0.10
    cfg.reward_net_clearance_scale = 0.20
    
    # Create threaded vec env with drop_serve task
    env = P7MetricsVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")

    # Training config for P7
    train_cfg = {
        "num_steps_per_env": 64,
        "max_iterations": max_iter,
        "save_interval": 20,  # Save more frequently for P7
        "empirical_normalization": False,
        "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
        "seed": seed,
        "clip_actions": 3.0,  # Residual actions clipped to [-3, 3]
        "policy": {
            "class_name": "ActorCritic",
            "init_noise_std": 0.03,  # Very low initial noise for P7
            "actor_hidden_dims": [256, 128, 64],
            "critic_hidden_dims": [256, 128, 64],
            "activation": "elu",
        },
        "algorithm": {
            "class_name": "PPO",
            "gamma": 0.99,
            "lam": 0.95,
            "clip_param": 0.1,
            "entropy_coef": 0.0,  # No entropy bonus for P7 (or use 1e-4)
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "num_learning_epochs": 3,
            "num_mini_batches": 4,
            "learning_rate": 1.5e-4,
            "schedule": "fixed",
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
        },
    }

    print("=" * 70)
    print("P7 Drop Serve Training: Three-Target Discrete Mode")
    print("=" * 70)
    print(f"Num envs: {num_envs}")
    print(f"Max iterations: {max_iter}")
    print(f"Seed: {seed}")
    print(f"Log dir: {log_dir}")
    print(f"Curriculum stage: {cfg.curriculum_stage}")
    print(f"Target mode: {cfg.target_mode}")
    print(f"Residual scale: {cfg.residual_scale}")
    print(f"Target sigma: {cfg.target_sigma}")
    print(f"Init noise std: {train_cfg['policy']['init_noise_std']}")
    print(f"Entropy coef: {train_cfg['algorithm']['entropy_coef']}")
    print(f"Obs dim: {env.observation_space.shape[0]}")
    print(f"Action dim: {env.num_actions}")
    print(f"Max episode length: {env.max_episode_length}")
    print()

    # Save config
    config_dump = {
        "env_cfg": {
            "num_envs": cfg.num_envs,
            "curriculum_stage": cfg.curriculum_stage,
            "target_mode": cfg.target_mode,
            "terminate_on_contact": cfg.terminate_on_contact,
            "terminate_on_first_far_bounce": cfg.terminate_on_first_far_bounce,
            "residual_scale": cfg.residual_scale,
            "target_sigma": cfg.target_sigma,
            "use_target_reference_bank": cfg.use_target_reference_bank,
            "target_reference_bank_path": cfg.target_reference_bank_path,
            "reward_contact": cfg.reward_contact,
            "reward_far_bounce": cfg.reward_far_bounce,
            "reward_target_accuracy": cfg.reward_target_accuracy,
            "reward_net_cross": cfg.reward_net_cross,
            "reward_vx_scale": cfg.reward_vx_scale,
            "reward_net_clearance_scale": cfg.reward_net_clearance_scale,
        },
        "train_cfg": train_cfg,
    }
    with open(os.path.join(log_dir, "config.json"), "w") as f:
        json.dump(config_dump, f, indent=2)

    # Create runner
    runner = OnPolicyRunner(
        env=env,
        train_cfg=train_cfg,
        log_dir=log_dir,
        device="cpu",
    )

    # Zero-initialize actor output layer to protect baseline
    zero_init_actor_output(runner.alg.policy, env.num_actions)

    # Verify zero initialization produces near-zero actions
    print("\nVerifying zero-initialized policy...")
    obs = env.get_observations()
    with torch.no_grad():
        actions = runner.alg.policy.act_inference(obs)
    print(f"  Mean action magnitude: {actions.abs().mean().item():.6f}")
    print(f"  Max action magnitude: {actions.abs().max().item():.6f}")
    assert actions.abs().max().item() < 0.1, "Zero-init policy should produce near-zero actions"
    print("  ✓ Zero-initialized policy verified")
    print()

    # Train
    print("Starting training...")
    start_time = time.time()
    runner.learn(num_learning_iterations=max_iter, init_at_random_ep_len=False)
    elapsed = time.time() - start_time
    
    print(f"\nTraining completed in {elapsed:.1f}s")
    print(f"Log dir: {log_dir}")
    
    env.close()


if __name__ == "__main__":
    main()
