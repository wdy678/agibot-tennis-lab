#!/usr/bin/env python3
"""Diagnose why PPO can't make contact with the ball."""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import numpy as np
import torch
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg, TOSS_RELEASE_S, STRIKE_WINDOW_S


def main():
    print("=" * 60)
    print("P4 Contact Diagnosis")
    print("=" * 60)
    
    cfg = DropServeEnvCfg(num_envs=1)
    vec_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    env = vec_env._envs[0]  # Access the underlying single env
    
    # Get initial state (env starts in reset state)
    obs = vec_env.get_observations()
    
    print(f"\nInitial state:")
    print(f"  Ball pos: {env._ball_pos[0].cpu().numpy()}")
    print(f"  Racket pos: {env._racket_pos[0].cpu().numpy()}")
    print(f"  Distance: {torch.norm(env._ball_pos[0] - env._racket_pos[0]).item():.3f}m")
    print(f"  Ball released: {env._ball_released[0].item()}")
    print(f"  Time: {env.data[0].time:.3f}s")
    
    # Run episode with zero actions and track ball/racket
    print(f"\nRunning episode with zero actions...")
    print(f"Ball release time: {TOSS_RELEASE_S:.2f}s")
    print(f"Strike window: {TOSS_RELEASE_S:.2f}s to {TOSS_RELEASE_S + STRIKE_WINDOW_S:.2f}s")
    
    trajectory = []
    min_distance = float('inf')
    min_distance_time = 0.0
    
    for step in range(500):
        actions = torch.zeros(1, vec_env.num_actions)
        obs, rewards, dones, extras = vec_env.step(actions)
        
        t = env.data[0].time
        ball_pos = env._ball_pos[0].cpu().numpy()
        racket_pos = env._racket_pos[0].cpu().numpy()
        distance = np.linalg.norm(ball_pos - racket_pos)
        
        if distance < min_distance:
            min_distance = distance
            min_distance_time = t
        
        # Record key moments
        if step % 10 == 0 or (t >= TOSS_RELEASE_S - 0.1 and t <= TOSS_RELEASE_S + STRIKE_WINDOW_S + 0.1):
            trajectory.append({
                'time': t,
                'ball_pos': ball_pos.copy(),
                'racket_pos': racket_pos.copy(),
                'distance': distance,
                'ball_released': env._ball_released[0].item(),
                'contact': env._racket_contact[0].item(),
            })
        
        if dones[0]:
            break
    
    print(f"\nTrajectory summary:")
    print(f"  Total steps: {len(trajectory)}")
    print(f"  Final time: {trajectory[-1]['time']:.3f}s")
    print(f"  Min distance: {min_distance:.3f}m at t={min_distance_time:.3f}s")
    print(f"  Contact made: {trajectory[-1]['contact']}")
    
    # Print key moments
    print(f"\nKey moments:")
    print(f"{'Time':>8s} {'Ball X':>8s} {'Ball Y':>8s} {'Ball Z':>8s} {'Racket X':>9s} {'Racket Y':>9s} {'Racket Z':>9s} {'Dist':>6s}")
    for i, t in enumerate(trajectory):
        if i % 5 == 0 or abs(t['time'] - TOSS_RELEASE_S) < 0.05 or abs(t['time'] - (TOSS_RELEASE_S + STRIKE_WINDOW_S)) < 0.05:
            bp = t['ball_pos']
            rp = t['racket_pos']
            marker = " <-- RELEASE" if abs(t['time'] - TOSS_RELEASE_S) < 0.02 else ""
            marker = " <-- WINDOW END" if abs(t['time'] - (TOSS_RELEASE_S + STRIKE_WINDOW_S)) < 0.02 else marker
            print(f"{t['time']:8.3f} {bp[0]:8.3f} {bp[1]:8.3f} {bp[2]:8.3f} {rp[0]:9.3f} {rp[1]:9.3f} {rp[2]:9.3f} {t['distance']:6.3f}{marker}")
    
    # Check if ball is reachable
    print(f"\nReachability analysis:")
    print(f"  Min distance achieved: {min_distance:.3f}m")
    print(f"  Ball radius: 0.02m")
    print(f"  Racket face radius (approx): 0.05m")
    print(f"  Contact threshold: ~0.07m")
    print(f"  Reachable: {min_distance < 0.07}")
    
    if min_distance > 0.07:
        print(f"\n⚠️  PROBLEM: Ball never gets close enough to racket!")
        print(f"  The policy cannot make contact even with perfect actions.")
        print(f"\nPossible causes:")
        print(f"  1. Initial racket position is too far from ball trajectory")
        print(f"  2. Action scales are too small to reach the ball in time")
        print(f"  3. Ball trajectory doesn't pass through racket workspace")
        
        # Check ball trajectory vs racket workspace
        min_dist_idx = np.argmin([t['distance'] for t in trajectory])
        ball_y_at_min_dist = trajectory[min_dist_idx]['ball_pos'][1]
        print(f"\n  Ball Y at closest approach: {ball_y_at_min_dist:.3f}m")
        print(f"  Racket workspace (from P1): Y ∈ [-0.21, -0.12]m")
        print(f"  Ball in workspace: {-0.21 <= ball_y_at_min_dist <= -0.12}")
    
    vec_env.close()


if __name__ == "__main__":
    main()
