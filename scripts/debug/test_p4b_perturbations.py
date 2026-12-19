#!/usr/bin/env python3
"""Test P4b perturbations."""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg


def test_perturbation(perturb_joint=0.0, perturb_ball=0.0, perturb_time=0.0):
    """Test a specific perturbation configuration."""
    cfg = DropServeEnvCfg(num_envs=16)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 1
    cfg.terminate_on_contact = True
    cfg.perturb_joint_init = perturb_joint
    cfg.perturb_ball_pos = perturb_ball
    cfg.perturb_release_time = perturb_time
    
    vec_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    
    total_episodes = 0
    contact_episodes = 0
    
    obs = vec_env.get_observations()
    for step in range(200):
        actions = torch.zeros(16, vec_env.num_actions)
        obs, rewards, dones, extras = vec_env.step(actions)
        
        for episode in extras.get("episodes", []):
            total_episodes += 1
            if episode["contact"]:
                contact_episodes += 1
    
    vec_env.close()
    rate = contact_episodes / total_episodes if total_episodes > 0 else 0.0
    return total_episodes, contact_episodes, rate


def main():
    print("=" * 60)
    print("P4b Perturbation Sweep")
    print("=" * 60)
    
    tests = [
        ("Nominal (zero-residual)", 0.0, 0.0, 0.0),
        ("Joint ±0.005 rad", 0.005, 0.0, 0.0),
        ("Ball ±0.003 m", 0.0, 0.003, 0.0),
        ("Release ±0.008 s", 0.0, 0.0, 0.008),
        ("Combined small", 0.005, 0.003, 0.008),
        ("Joint ±0.010 rad", 0.010, 0.0, 0.0),
        ("Ball ±0.005 m", 0.0, 0.005, 0.0),
        ("Release ±0.010 s", 0.0, 0.0, 0.010),
        ("Combined medium", 0.010, 0.005, 0.010),
    ]
    
    print(f"\n{'Test':<25s} {'Episodes':>8s} {'Contacts':>8s} {'Rate':>8s}")
    print("-" * 55)
    
    for name, pj, pb, pt in tests:
        total, contacts, rate = test_perturbation(pj, pb, pt)
        print(f"{name:<25s} {total:>8d} {contacts:>8d} {rate:>7.1%}")


if __name__ == "__main__":
    main()
