#!/usr/bin/env python3
"""P7 baseline evaluation with target-specific reference trajectories.

This script evaluates the zero-residual baseline with use_target_reference_bank=True,
which should significantly improve left/right target performance.
"""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import json
import numpy as np
import torch
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg


def evaluate_p7_baseline_with_target_bank(num_episodes=200, num_envs=16):
    """Evaluate zero-residual baseline with target-specific reference trajectories."""
    print("=" * 70)
    print("P7 Baseline Evaluation (Target-Specific Reference Bank)")
    print("=" * 70)
    print(f"Episodes: {num_episodes}, Parallel envs: {num_envs}")
    
    cfg = DropServeEnvCfg(num_envs=num_envs)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 4
    cfg.target_mode = "discrete"
    cfg.terminate_on_contact = False
    cfg.terminate_on_first_far_bounce = True
    cfg.use_target_reference_bank = True  # KEY: use target-specific references
    cfg.perturb_joint_init = 0.0
    cfg.perturb_ball_pos = 0.0
    cfg.perturb_release_time = 0.0
    
    vec_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    
    # Per-target metrics
    target_metrics = {
        0: {"episodes": 0, "contact": 0, "legal_serve": 0, "landed": 0, "errors": []},
        1: {"episodes": 0, "contact": 0, "legal_serve": 0, "landed": 0, "errors": []},
        2: {"episodes": 0, "contact": 0, "legal_serve": 0, "landed": 0, "errors": []},
    }
    
    total_episodes = 0
    obs = vec_env.get_observations()
    step_count = 0
    max_steps = 500 * num_episodes // num_envs  # Rough estimate
    
    while total_episodes < num_episodes and step_count < max_steps:
        actions = torch.zeros(num_envs, vec_env.num_actions)
        obs, rewards, dones, extras = vec_env.step(actions)
        step_count += 1
        
        for episode in extras.get("episodes", []):
            target_idx = episode.get("target_idx", -1)
            if target_idx not in target_metrics:
                continue
            
            total_episodes += 1
            target_metrics[target_idx]["episodes"] += 1
            
            if episode["contact"]:
                target_metrics[target_idx]["contact"] += 1
            if episode.get("legal_serve", False):
                target_metrics[target_idx]["legal_serve"] += 1
            if episode["landed"]:
                target_metrics[target_idx]["landed"] += 1
            if episode["landing_error"] is not None:
                target_metrics[target_idx]["errors"].append(episode["landing_error"])
            
            if total_episodes >= num_episodes:
                break
        
        if total_episodes >= num_episodes:
            break
    
    vec_env.close()
    
    # Print per-target results
    print(f"\n{'Target':<15s} {'Episodes':>8s} {'Contact':>8s} {'Legal':>8s} {'Landed':>8s} {'Hit@20cm':>8s} {'MeanErr':>10s}")
    print("-" * 75)
    
    target_names = {0: "Left", 1: "Center", 2: "Right"}
    all_pass = True
    
    for target_idx in [0, 1, 2]:
        m = target_metrics[target_idx]
        n = m["episodes"]
        if n == 0:
            print(f"{target_names[target_idx]:<15s} {'N/A':>8s}")
            continue
        
        contact_rate = m["contact"] / n
        legal_rate = m["legal_serve"] / n
        landed_rate = m["landed"] / n
        
        errors = np.array(m["errors"]) if m["errors"] else np.array([])
        hit_20cm = np.sum(errors < 0.20) / n if len(errors) > 0 else 0.0
        mean_error = np.mean(errors) if len(errors) > 0 else float("nan")
        
        # Check criteria
        pass_contact = contact_rate >= 0.90
        pass_legal = legal_rate >= 0.90
        pass_landed = landed_rate >= 0.70
        pass_hit20 = hit_20cm >= 0.60
        pass_mean = mean_error <= 0.18
        
        target_pass = pass_contact and pass_legal and pass_landed and pass_hit20 and pass_mean
        all_pass = all_pass and target_pass
        
        status = "✓" if target_pass else "✗"
        print(f"{target_names[target_idx]:<15s} {n:>8d} {contact_rate:>7.1%} {legal_rate:>7.1%} {landed_rate:>7.1%} {hit_20cm:>7.1%} {mean_error:>9.4f}m {status}")
    
    print("\n" + "=" * 70)
    if all_pass:
        print("✓ P7 baseline with target bank PASSED - all targets meet criteria")
    else:
        print("✗ P7 baseline with target bank FAILED - some targets don't meet criteria")
    print("=" * 70)
    
    # Save results
    output = {
        "config": {
            "use_target_reference_bank": True,
            "num_episodes": num_episodes,
        },
        "per_target": {},
    }
    for target_idx in [0, 1, 2]:
        m = target_metrics[target_idx]
        n = m["episodes"]
        errors = np.array(m["errors"]) if m["errors"] else np.array([])
        output["per_target"][target_names[target_idx]] = {
            "episodes": n,
            "contact_rate": m["contact"] / n if n > 0 else 0.0,
            "legal_serve_rate": m["legal_serve"] / n if n > 0 else 0.0,
            "landed_rate": m["landed"] / n if n > 0 else 0.0,
            "hit_20cm_rate": float(np.sum(errors < 0.20) / n) if n > 0 and len(errors) > 0 else 0.0,
            "mean_error": float(np.mean(errors)) if len(errors) > 0 else None,
            "median_error": float(np.median(errors)) if len(errors) > 0 else None,
        }
    
    output_file = "p7_baseline_with_target_bank.json"
    with open(output_file, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {output_file}")
    
    return all_pass


if __name__ == "__main__":
    success = evaluate_p7_baseline_with_target_bank(num_episodes=200, num_envs=16)
    sys.exit(0 if success else 1)
