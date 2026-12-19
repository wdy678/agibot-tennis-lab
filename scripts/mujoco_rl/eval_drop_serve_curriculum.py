#!/usr/bin/env python3
"""Evaluate drop-serve policy: measure contact rate, net crossing rate, and target accuracy.

Usage:
    python scripts/mujoco_rl/eval_drop_serve_curriculum.py <model_path> [num_episodes] [render]
    
Example:
    python scripts/mujoco_rl/eval_drop_serve_curriculum.py logs/drop_serve/curriculum2_full/model_100.pt 100
"""

import sys
import os

sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch
import numpy as np
from tensordict import TensorDict
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg
from rsl_rl.modules import ActorCritic


def load_policy(model_path: str, obs_dim: int, action_dim: int, device: str = "cpu"):
    """Load trained policy from checkpoint."""
    checkpoint = torch.load(model_path, map_location=device)
    
    # Create obs dict matching environment format
    # Use a dummy batch to get the right shape
    obs = {"policy": torch.zeros(1, obs_dim)}
    obs_groups = {"policy": ["policy"], "critic": ["policy"]}
    
    actor_critic = ActorCritic(
        obs=obs,
        obs_groups=obs_groups,
        num_actions=action_dim,
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
        init_noise_std=0.0,  # No noise during evaluation
    )
    
    actor_critic.load_state_dict(checkpoint["model_state_dict"])
    actor_critic.to(device)
    actor_critic.eval()
    
    return actor_critic


def evaluate_policy(env: DropServeEnv, policy: ActorCritic, num_episodes: int, device: str = "cpu"):
    """Evaluate policy and collect metrics."""
    metrics = {
        "episodes": 0,
        "contact_count": 0,
        "net_cross_count": 0,
        "target_hit_count": 0,
        "fall_count": 0,
        "out_of_bounds_count": 0,
        "timeout_count": 0,
        "total_reward": 0.0,
        "episode_lengths": [],
    }
    
    obs = env.get_observations()
    
    for ep in range(num_episodes):
        ep_reward = 0.0
        ep_length = 0
        done = False
        
        while not done:
            with torch.no_grad():
                actions = policy.act_inference(obs)
            
            obs, rewards, dones, extras = env.step(actions)
            
            ep_reward += rewards[0].item()
            ep_length += 1
            done = dones[0].item()
            
            if ep_length >= env.max_episode_length:
                break
        
        metrics["episodes"] += 1
        metrics["total_reward"] += ep_reward
        metrics["episode_lengths"].append(ep_length)
        
        # Check final state
        if env._racket_contact[0]:
            metrics["contact_count"] += 1
        if env._ball_crossed_net[0]:
            metrics["net_cross_count"] += 1
        if env._episode_success[0]:
            metrics["target_hit_count"] += 1
        
        # Check termination reason
        if env._ball_pos[0, 2] < 0.01:
            metrics["fall_count"] += 1
        elif (abs(env._ball_pos[0, 0]) > 4.0 or abs(env._ball_pos[0, 1]) > 2.0):
            metrics["out_of_bounds_count"] += 1
        else:
            metrics["timeout_count"] += 1
        
        # Reset for next episode
        env.reset_idx([0])
        obs = env.get_observations()
        
        if (ep + 1) % 10 == 0:
            print(f"Episode {ep + 1}/{num_episodes}: reward={ep_reward:.2f}, length={ep_length}")
    
    return metrics


def main():
    if len(sys.argv) < 2:
        print("Usage: python eval_drop_serve_curriculum.py <model_path> [num_episodes]")
        sys.exit(1)
    
    model_path = sys.argv[1]
    num_episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    
    print("=" * 60)
    print("Drop Serve Policy Evaluation")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Episodes: {num_episodes}")
    print()
    
    # Create environment (single env)
    cfg = DropServeEnvCfg(num_envs=1, episode_length_s=3.0)
    env = DropServeEnv(cfg=cfg, device="cpu")
    
    print(f"Obs dim: {env.observation_space.shape[0]}")
    print(f"Action dim: {env.num_actions}")
    print(f"Max episode length: {env.max_episode_length}")
    print()
    
    # Load policy
    policy = load_policy(
        model_path,
        obs_dim=env.observation_space.shape[0],
        action_dim=env.num_actions,
        device="cpu",
    )
    print("Policy loaded successfully")
    print()
    
    # Evaluate
    metrics = evaluate_policy(env, policy, num_episodes, device="cpu")
    
    # Print results
    print()
    print("=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"Total episodes: {metrics['episodes']}")
    print(f"Average episode length: {np.mean(metrics['episode_lengths']):.2f}")
    print(f"Average reward: {metrics['total_reward'] / metrics['episodes']:.2f}")
    print()
    print("Contact rate: {:.2f}% ({}/{})".format(
        100.0 * metrics['contact_count'] / metrics['episodes'],
        metrics['contact_count'],
        metrics['episodes'],
    ))
    print("Net crossing rate: {:.2f}% ({}/{})".format(
        100.0 * metrics['net_cross_count'] / metrics['episodes'],
        metrics['net_cross_count'],
        metrics['episodes'],
    ))
    print("Target hit rate: {:.2f}% ({}/{})".format(
        100.0 * metrics['target_hit_count'] / metrics['episodes'],
        metrics['target_hit_count'],
        metrics['episodes'],
    ))
    print()
    print("Termination reasons:")
    print(f"  Ball fell: {metrics['fall_count']}")
    print(f"  Out of bounds: {metrics['out_of_bounds_count']}")
    print(f"  Timeout: {metrics['timeout_count']}")
    
    env.close()


if __name__ == "__main__":
    main()
