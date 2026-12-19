#!/usr/bin/env python3
"""Check what actions are needed to reach the scripted hit pose."""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import json
import numpy as np
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg


def main():
    cfg = DropServeEnvCfg(num_envs=1)
    
    # Load scripted reference
    with open("artifacts/drop_serve/scripted/p1_multi_target/center_reference_config.json") as f:
        ref = json.load(f)
    
    q_pre = np.array(ref["q_pre"])
    q_hit = np.array(ref["q_hit"])
    q_post = np.array(ref["q_post"])
    
    # Get default pose from cfg
    # The default pose is stored as a tensor, need to extract it
    from mujoco_envs.tasks.drop_serve import DropServeEnv
    env = DropServeEnv(cfg=cfg, device="cpu")
    q_default = env._default_right_arm_pos.cpu().numpy()
    action_scales = env._right_arm_action_scales.cpu().numpy()
    
    print("=" * 60)
    print("Action Requirements Analysis")
    print("=" * 60)
    
    print(f"\nDefault right arm pose (rad):")
    print(f"  {q_default}")
    
    print(f"\nScripted q_pre (rad):")
    print(f"  {q_pre}")
    print(f"  Action needed: {(q_pre - q_default) / action_scales}")
    
    print(f"\nScripted q_hit (rad):")
    print(f"  {q_hit}")
    action_hit = (q_hit - q_default) / action_scales
    print(f"  Action needed: {action_hit}")
    print(f"  Max abs action: {np.max(np.abs(action_hit)):.2f}")
    print(f"  Clip actions: {cfg.clip_actions}")
    print(f"  Saturates: {np.any(np.abs(action_hit) > cfg.clip_actions)}")
    
    print(f"\nScripted q_post (rad):")
    print(f"  {q_post}")
    action_post = (q_post - q_default) / action_scales
    print(f"  Action needed: {action_post}")
    print(f"  Max abs action: {np.max(np.abs(action_post)):.2f}")
    print(f"  Saturates: {np.any(np.abs(action_post) > cfg.clip_actions)}")
    
    print(f"\nAction scales (rad per unit action):")
    for i, name in enumerate(env._right_arm_joint_names):
        print(f"  {name}: {action_scales[i]:.3f}")
    
    print(f"\nJoint limits (rad):")
    for i, adr in enumerate(env._right_arm_qpos_adr):
        limits = env.model.jnt_range[adr]
        name = env._right_arm_joint_names[i]
        print(f"  {name}: [{limits[0]:.3f}, {limits[1]:.3f}]")
    
    print(f"\nReachability check:")
    print(f"  q_pre in limits: {np.all(q_pre >= env.model.jnt_range[env._right_arm_qpos_adr, 0]) and np.all(q_pre <= env.model.jnt_range[env._right_arm_qpos_adr, 1])}")
    print(f"  q_hit in limits: {np.all(q_hit >= env.model.jnt_range[env._right_arm_qpos_adr, 0]) and np.all(q_hit <= env.model.jnt_range[env._right_arm_qpos_adr, 1])}")
    print(f"  q_post in limits: {np.all(q_post >= env.model.jnt_range[env._right_arm_qpos_adr, 0]) and np.all(q_post <= env.model.jnt_range[env._right_arm_qpos_adr, 1])}")
    
    # Check what racket position q_hit produces
    print(f"\nRacket position at q_hit:")
    print(f"  (Need to run FK to check, but from P1 we know it reaches the ball)")
    
    env.close()


if __name__ == "__main__":
    main()
