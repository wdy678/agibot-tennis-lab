#!/usr/bin/env python3
"""Smoke test for drop_serve environment."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_PATH = Path(__file__).resolve().parents[2] / "source" / "agibot_tennis_lab"
sys.path.insert(0, str(SRC_PATH))

import torch
import numpy as np


def main() -> int:
    print("=" * 60)
    print("Drop Serve Environment Smoke Test")
    print("=" * 60)
    
    try:
        from agibot_tennis_lab.mujoco_envs.tasks.drop_serve import DropServeEnv
        from agibot_tennis_lab.mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg
        
        print("\n✓ Import successful")
        
        cfg = DropServeEnvCfg(num_envs=4)
        print(f"✓ Config: {cfg.num_envs} envs, episode {cfg.episode_length_s}s")
        
        env = DropServeEnv(cfg=cfg, device="cpu")
        print(f"✓ Environment created")
        print(f"  Action dim: {env.num_actions}")
        print(f"  Obs dim: {env._obs_buf.shape[1]}")
        
        # Test 1: Initial observations
        print("\n[Test 1] Initial observations")
        obs = env.get_observations()
        print(f"  ✓ Shape: {obs['policy'].shape}")
        print(f"  ✓ No NaN: {not torch.isnan(obs['policy']).any()}")
        
        # Test 2: Zero actions
        print("\n[Test 2] Zero actions (10 steps)")
        for i in range(10):
            actions = torch.zeros(cfg.num_envs, env.num_actions)
            obs, rewards, dones, extras = env.step(actions)
        print(f"  ✓ Completed")
        
        # Test 3: Random actions
        print("\n[Test 3] Random actions (100 steps)")
        for i in range(100):
            actions = torch.randn(cfg.num_envs, env.num_actions) * 0.1
            obs, rewards, dones, extras = env.step(actions)
            if torch.isnan(obs['policy']).any():
                print(f"  ❌ NaN at step {i}")
                return 1
        print(f"  ✓ No NaN")
        
        # Test 4: Long run
        print("\n[Test 4] Long run (1000 steps)")
        total_steps = 0
        for episode in range(10):
            env.reset_idx(list(range(cfg.num_envs)))
            for step in range(100):
                actions = torch.randn(cfg.num_envs, env.num_actions) * 0.1
                obs, rewards, dones, extras = env.step(actions)
                total_steps += cfg.num_envs
                if torch.isnan(obs['policy']).any():
                    print(f"  ❌ NaN at ep {episode}, step {step}")
                    return 1
        print(f"  ✓ {total_steps} steps, no NaN")
        
        print("\n" + "=" * 60)
        print("✅ All smoke tests passed!")
        print("=" * 60)
        return 0
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
