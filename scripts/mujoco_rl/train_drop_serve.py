#!/usr/bin/env python3
"""Training script for drop-serve task using rsl_rl PPO.

Usage:
    python scripts/mujoco_rl/train_drop_serve.py --num_envs 64 --max_iterations 100
"""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import argparse
import torch
from pathlib import Path

from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg


def main():
    parser = argparse.ArgumentParser(description="Train drop-serve policy")
    parser.add_argument("--num_envs", type=int, default=64, help="Number of parallel environments")
    parser.add_argument("--max_iterations", type=int, default=100, help="Maximum training iterations")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    parser.add_argument("--output_dir", type=str, default="logs/drop_serve", help="Output directory")
    args = parser.parse_args()
    
    print("=" * 60)
    print("Drop Serve Training")
    print("=" * 60)
    print(f"Num envs: {args.num_envs}")
    print(f"Max iterations: {args.max_iterations}")
    print(f"Device: {args.device}")
    print(f"Output: {args.output_dir}")
    
    # Create environment
    cfg = DropServeEnvCfg(num_envs=args.num_envs)
    env = DropServeEnv(cfg=cfg, device=args.device)
    
    print(f"\nEnvironment created:")
    print(f"  Action dim: {env.num_actions}")
    print(f"  Obs dim: {env._obs_buf.shape[1]}")
    print(f"  Max episode length: {env.max_episode_length}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # TODO: Integrate with rsl_rl PPO runner
    # For now, just run a smoke test
    print("\n[Smoke test] Running 10 iterations...")
    
    for iteration in range(10):
        # Reset environments
        env.reset_idx(list(range(args.num_envs)))
        
        # Collect rollout
        total_reward = 0.0
        steps = 0
        
        for step in range(min(100, env.max_episode_length)):
            # Random actions for now
            actions = torch.randn(args.num_envs, env.num_actions, device=args.device) * 0.1
            
            # Step environment
            obs, rewards, dones, extras = env.step(actions)
            
            total_reward += rewards.sum().item()
            steps += args.num_envs
            
            if dones.all():
                break
        
        avg_reward = total_reward / steps if steps > 0 else 0.0
        contact_rate = extras["log"]["contact_rate"]
        net_cross_rate = extras["log"]["net_cross_rate"]
        success_rate = extras["log"]["success_rate"]
        
        print(f"  Iter {iteration}: reward={avg_reward:.4f}, "
              f"contact={contact_rate:.2%}, net_cross={net_cross_rate:.2%}, "
              f"success={success_rate:.2%}")
    
    print("\n✅ Smoke test completed")
    print(f"\nNote: Full PPO training requires rsl_rl integration.")
    print(f"      This script provides the environment interface.")
    
    env.close()


if __name__ == "__main__":
    main()
