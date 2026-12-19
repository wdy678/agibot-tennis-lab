#!/usr/bin/env python3
"""Evaluation script for drop-serve task.

Usage:
    python scripts/mujoco_rl/eval_drop_serve.py --checkpoint logs/drop_serve/model.pt
"""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import argparse
import torch
from pathlib import Path

from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg


def main():
    parser = argparse.ArgumentParser(description="Evaluate drop-serve policy")
    parser.add_argument("--checkpoint", type=str, default=None, help="Policy checkpoint path")
    parser.add_argument("--num_envs", type=int, default=16, help="Number of parallel environments")
    parser.add_argument("--num_episodes", type=int, default=100, help="Number of episodes to evaluate")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    args = parser.parse_args()
    
    print("=" * 60)
    print("Drop Serve Evaluation")
    print("=" * 60)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Num envs: {args.num_envs}")
    print(f"Num episodes: {args.num_episodes}")
    print(f"Device: {args.device}")
    
    # Create environment
    cfg = DropServeEnvCfg(num_envs=args.num_envs)
    env = DropServeEnv(cfg=cfg, device=args.device)
    
    print(f"\nEnvironment created:")
    print(f"  Action dim: {env.num_actions}")
    print(f"  Obs dim: {env._obs_buf.shape[1]}")
    
    # TODO: Load policy from checkpoint
    # For now, use random policy
    print("\n[Evaluation] Running episodes...")
    
    metrics = {
        "total_episodes": 0,
        "contact_count": 0,
        "net_cross_count": 0,
        "success_count": 0,
        "total_reward": 0.0,
        "episode_lengths": [],
    }
    
    for episode in range(args.num_episodes):
        # Reset environments
        env.reset_idx(list(range(args.num_envs)))
        
        episode_reward = 0.0
        episode_steps = 0
        done = False
        
        while not done and episode_steps < env.max_episode_length:
            # Random actions for now
            actions = torch.randn(args.num_envs, env.num_actions, device=args.device) * 0.1
            
            # Step environment
            obs, rewards, dones, extras = env.step(actions)
            
            episode_reward += rewards.sum().item()
            episode_steps += 1
            
            if dones.all():
                done = True
        
        # Collect metrics
        metrics["total_episodes"] += args.num_envs
        metrics["contact_count"] += int(extras["log"]["contact_rate"] * args.num_envs)
        metrics["net_cross_count"] += int(extras["log"]["net_cross_rate"] * args.num_envs)
        metrics["success_count"] += int(extras["log"]["success_rate"] * args.num_envs)
        metrics["total_reward"] += episode_reward
        metrics["episode_lengths"].append(episode_steps)
        
        if (episode + 1) % 10 == 0:
            print(f"  Episode {episode + 1}/{args.num_episodes}: "
                  f"steps={episode_steps}, reward={episode_reward:.2f}")
    
    # Compute final metrics
    n_envs_total = metrics["total_episodes"]
    contact_rate = metrics["contact_count"] / n_envs_total if n_envs_total > 0 else 0
    net_cross_rate = metrics["net_cross_count"] / n_envs_total if n_envs_total > 0 else 0
    success_rate = metrics["success_count"] / n_envs_total if n_envs_total > 0 else 0
    avg_reward = metrics["total_reward"] / n_envs_total if n_envs_total > 0 else 0
    avg_length = sum(metrics["episode_lengths"]) / len(metrics["episode_lengths"])
    
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"Total episodes: {n_envs_total}")
    print(f"Contact rate: {contact_rate:.2%}")
    print(f"Net cross rate: {net_cross_rate:.2%}")
    print(f"Success rate: {success_rate:.2%}")
    print(f"Avg reward: {avg_reward:.4f}")
    print(f"Avg episode length: {avg_length:.1f} steps")
    
    # Save results
    output_dir = Path("logs/drop_serve/eval")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    import json
    results_path = output_dir / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\nResults saved to: {results_path}")
    
    env.close()


if __name__ == "__main__":
    main()
