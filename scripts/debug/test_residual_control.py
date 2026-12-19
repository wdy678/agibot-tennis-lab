#!/usr/bin/env python3
"""Quick smoke test for residual control."""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg


def main():
    print("=" * 60)
    print("Residual Control Smoke Test")
    print("=" * 60)
    
    cfg = DropServeEnvCfg(num_envs=2)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 1
    cfg.terminate_on_contact = True
    
    vec_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    env0 = vec_env._envs[0]
    
    print(f"\nConfig:")
    print(f"  use_residual_control: {cfg.use_residual_control}")
    print(f"  residual_scale: {cfg.residual_scale}")
    print(f"  clip_residual: {cfg.clip_residual}")
    print(f"  curriculum_stage: {cfg.curriculum_stage}")
    print(f"  terminate_on_contact: {cfg.terminate_on_contact}")
    print(f"  reward_contact: {cfg.reward_contact}")
    
    print(f"\nReference trajectory loaded:")
    print(f"  q_pre: {env0._q_pre.cpu().numpy()}")
    print(f"  q_hit: {env0._q_hit.cpu().numpy()}")
    print(f"  q_post: {env0._q_post.cpu().numpy()}")
    print(f"  t_hit: {env0._t_hit}")
    print(f"  t_post: {env0._t_post}")
    print(f"  release_time: {env0._release_time}")
    
    # Test with zero residual (should follow reference exactly)
    print(f"\nTest 1: Zero residual (follow reference)")
    obs = vec_env.get_observations()
    for step in range(50):
        actions = torch.zeros(2, vec_env.num_actions)
        obs, rewards, dones, extras = vec_env.step(actions)
        
        t = env0.data[0].time
        if step % 10 == 0:
            q_ref = env0._compute_q_ref(t)
            q_actual = torch.tensor([env0.data[0].qpos[a] for a in env0._right_arm_qpos_adr])
            error = torch.norm(q_actual - q_ref).item()
            print(f"  Step {step}: t={t:.3f}s, q_ref_error={error:.4f}, reward={rewards[0].item():.2f}, contact={env0._racket_contact[0].item()}")
        
        if dones[0]:
            print(f"  Episode terminated at step {step}")
            if "episodes" in extras:
                print(f"  Episode data: {extras['episodes'][0]}")
            break
    
    # Test with small residual
    print(f"\nTest 2: Small residual perturbation")
    obs = vec_env.get_observations()
    for step in range(30):
        actions = torch.ones(2, vec_env.num_actions) * 0.5  # Small residual
        obs, rewards, dones, extras = vec_env.step(actions)
        
        t = env0.data[0].time
        if step % 10 == 0:
            q_ref = env0._compute_q_ref(t)
            q_actual = torch.tensor([env0.data[0].qpos[a] for a in env0._right_arm_qpos_adr])
            offset = q_actual - q_ref
            print(f"  Step {step}: t={t:.3f}s, avg_offset={offset.mean().item():.4f}rad, reward={rewards[0].item():.2f}")
        
        if dones[0]:
            print(f"  Episode terminated at step {step}")
            break
    
    vec_env.close()
    print(f"\n✓ Smoke test passed")


if __name__ == "__main__":
    main()
