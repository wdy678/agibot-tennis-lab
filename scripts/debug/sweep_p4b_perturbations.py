#!/usr/bin/env python3
"""Efficient P4b perturbation sweep."""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg


def test_config(name, pj, pb, pt, num_envs=8, max_steps=100):
    """Test a perturbation configuration."""
    cfg = DropServeEnvCfg(num_envs=num_envs)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 1
    cfg.terminate_on_contact = True
    cfg.perturb_joint_init = pj
    cfg.perturb_ball_pos = pb
    cfg.perturb_release_time = pt
    
    vec_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    
    total = 0
    contacts = 0
    
    obs = vec_env.get_observations()
    for step in range(max_steps):
        actions = torch.zeros(num_envs, vec_env.num_actions)
        obs, rewards, dones, extras = vec_env.step(actions)
        
        for episode in extras.get("episodes", []):
            total += 1
            if episode["contact"]:
                contacts += 1
    
    vec_env.close()
    rate = contacts / total if total > 0 else 0.0
    return total, contacts, rate


def main():
    print("=" * 70)
    print("P4b Perturbation Sweep (Zero-Residual Baseline)")
    print("=" * 70)
    
    tests = [
        ("Nominal", 0.0, 0.0, 0.0),
        ("Joint ±0.005", 0.005, 0.0, 0.0),
        ("Joint ±0.010", 0.010, 0.0, 0.0),
        ("Ball ±0.003", 0.0, 0.003, 0.0),
        ("Ball ±0.005", 0.0, 0.005, 0.0),
        ("Time ±0.008", 0.0, 0.0, 0.008),
        ("Time ±0.010", 0.0, 0.0, 0.010),
        ("Combined S", 0.005, 0.003, 0.008),
        ("Combined M", 0.010, 0.005, 0.010),
    ]
    
    print(f"\n{'Test':<20s} {'Episodes':>8s} {'Contacts':>8s} {'Rate':>8s}")
    print("-" * 50)
    
    for name, pj, pb, pt in tests:
        total, contacts, rate = test_config(name, pj, pb, pt)
        print(f"{name:<20s} {total:>8d} {contacts:>8d} {rate:>7.1%}")


if __name__ == "__main__":
    main()
