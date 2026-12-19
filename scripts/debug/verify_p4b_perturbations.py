#!/usr/bin/env python3
"""Verify perturbations are actually affecting the geometry."""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import numpy as np
import torch
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg


def measure_geometry(name, pj, pb, pt, num_envs=16):
    """Measure initial ball-racket distance with perturbations."""
    cfg = DropServeEnvCfg(num_envs=num_envs)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 1
    cfg.terminate_on_contact = True
    cfg.perturb_joint_init = pj
    cfg.perturb_ball_pos = pb
    cfg.perturb_release_time = pt
    
    vec_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    
    # Get initial observations and extract ball-racket distances
    obs = vec_env.get_observations()
    
    # obs is a TensorDict with "policy" key
    obs_tensor = obs["policy"]
    
    print(f"\n{name}:")
    print(f"  Obs shape: {obs_tensor.shape}")
    if len(obs_tensor.shape) > 1:
        print(f"  First obs sample: {obs_tensor[0, :10].cpu().numpy()}")
    
    # Run one step to see if episodes terminate
    actions = torch.zeros(obs_tensor.shape[0], vec_env.num_actions)
    obs, rewards, dones, extras = vec_env.step(actions)
    
    num_episodes = len(extras.get("episodes", []))
    num_contacts = sum(1 for ep in extras.get("episodes", []) if ep["contact"])
    
    print(f"  After 1 step: {num_episodes} episodes, {num_contacts} contacts")
    
    vec_env.close()
    return num_episodes, num_contacts


def main():
    print("=" * 70)
    print("P4b Perturbation Verification")
    print("=" * 70)
    
    # Test with increasing perturbation levels
    tests = [
        ("Nominal", 0.0, 0.0, 0.0),
        ("Joint ±0.010", 0.010, 0.0, 0.0),
        ("Joint ±0.050", 0.050, 0.0, 0.0),
        ("Joint ±0.100", 0.100, 0.0, 0.0),
        ("Ball ±0.005", 0.0, 0.005, 0.0),
        ("Ball ±0.020", 0.0, 0.020, 0.0),
        ("Ball ±0.050", 0.0, 0.050, 0.0),
    ]
    
    for name, pj, pb, pt in tests:
        measure_geometry(name, pj, pb, pt)


if __name__ == "__main__":
    main()
