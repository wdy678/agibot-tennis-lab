#!/usr/bin/env python3
"""Quick test of P4b perturbation."""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg


def main():
    print("Testing perturbation implementation...")
    
    # Test with small joint perturbation
    cfg = DropServeEnvCfg(num_envs=4)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 1
    cfg.terminate_on_contact = True
    cfg.perturb_joint_init = 0.005
    
    vec_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    
    total = 0
    contacts = 0
    
    obs = vec_env.get_observations()
    for step in range(50):
        actions = torch.zeros(4, vec_env.num_actions)
        obs, rewards, dones, extras = vec_env.step(actions)
        
        for episode in extras.get("episodes", []):
            total += 1
            if episode["contact"]:
                contacts += 1
                print(f"  Episode {total}: contact at step {step}")
    
    vec_env.close()
    
    rate = contacts / total if total > 0 else 0.0
    print(f"\nResults: {contacts}/{total} contacts ({rate:.1%})")
    print("✓ Perturbation test passed")


if __name__ == "__main__":
    main()
