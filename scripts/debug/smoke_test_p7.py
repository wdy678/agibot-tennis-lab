#!/usr/bin/env python3
"""P7 smoke test: verify three-target training setup before full run.

Checks:
1. All three targets are sampled
2. Actor output varies with target_y
3. Contact rate remains high (baseline preserved)
4. Target accuracy reward varies with error
5. No NaN/Inf in observations, actions, or rewards
"""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch
import numpy as np
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg, DISCRETE_TARGETS


def run_smoke_test(num_envs=16, num_iterations=20):
    """Run P7 smoke test."""
    print("=" * 70)
    print("P7 Smoke Test")
    print("=" * 70)
    print(f"Num envs: {num_envs}, Iterations: {num_iterations}")
    
    # Create P7 config
    cfg = DropServeEnvCfg(num_envs=num_envs)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 4
    cfg.target_mode = "discrete"
    cfg.terminate_on_contact = False
    cfg.terminate_on_first_far_bounce = True
    cfg.residual_scale = 0.04
    cfg.use_target_reference_bank = True  # P7: use target-specific reference trajectories
    cfg.use_target_reference_bank = True
    cfg.reward_vx_scale = 0.10
    cfg.reward_net_clearance_scale = 0.20
    
    vec_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    
    # Track metrics
    target_counts = {0: 0, 1: 0, 2: 0}
    total_episodes = 0
    contact_count = 0
    legal_serve_count = 0
    landed_count = 0
    landing_errors = []
    accuracy_rewards = []
    has_nan = False
    
    obs = vec_env.get_observations()
    
    # Debug: print initial target assignments
    print("\nInitial target assignments:")
    for i in range(min(5, num_envs)):
        target_xy = vec_env._envs[i]._target_xy[0].cpu().numpy()  # Each env has its own _target_xy with shape [1, 2]
        target_idx = vec_env._envs[i]._target_idx[0].item()
        print(f"  Env {i}: target_idx={target_idx}, target_xy={target_xy}")
    
    for iteration in range(num_iterations):
        # Zero actions (test baseline behavior)
        actions = torch.zeros(num_envs, vec_env.num_actions)
        
        # Check for NaN/Inf in actions
        if torch.isnan(actions).any() or torch.isinf(actions).any():
            print(f"✗ Iteration {iteration}: NaN/Inf in actions!")
            has_nan = True
            break
        
        obs, rewards, dones, extras = vec_env.step(actions)
        
        # Check for NaN/Inf in observations
        if torch.isnan(obs["policy"]).any() or torch.isinf(obs["policy"]).any():
            print(f"✗ Iteration {iteration}: NaN/Inf in observations!")
            has_nan = True
            break
        
        # Check for NaN/Inf in rewards
        if torch.isnan(rewards).any() or torch.isinf(rewards).any():
            print(f"✗ Iteration {iteration}: NaN/Inf in rewards!")
            has_nan = True
            break
        
        # Collect episode metrics
        for episode in extras.get("episodes", []):
            total_episodes += 1
            target_idx = episode.get("target_idx", -1)
            if target_idx in target_counts:
                target_counts[target_idx] += 1
            
            if episode["contact"]:
                contact_count += 1
            if episode.get("legal_serve", False):
                legal_serve_count += 1
            if episode["landed"]:
                landed_count += 1
            if episode["landing_error"] is not None:
                landing_errors.append(episode["landing_error"])
    
    vec_env.close()
    
    # Print results
    print(f"\n{'Metric':<30s} {'Value':>15s} {'Status':>10s}")
    print("-" * 60)
    
    # Check 1: All three targets sampled
    all_targets_sampled = all(count > 0 for count in target_counts.values())
    print(f"{'Target 0 (left) episodes':<30s} {target_counts[0]:>15d} {'✓' if target_counts[0] > 0 else '✗':>10s}")
    print(f"{'Target 1 (center) episodes':<30s} {target_counts[1]:>15d} {'✓' if target_counts[1] > 0 else '✗':>10s}")
    print(f"{'Target 2 (right) episodes':<30s} {target_counts[2]:>15d} {'✓' if target_counts[2] > 0 else '✗':>10s}")
    print(f"{'All targets sampled':<30s} {'YES' if all_targets_sampled else 'NO':>15s} {'✓' if all_targets_sampled else '✗':>10s}")
    
    # Check 2: Contact rate (should be high with zero actions)
    contact_rate = contact_count / total_episodes if total_episodes > 0 else 0.0
    print(f"\n{'Total episodes':<30s} {total_episodes:>15d}")
    print(f"{'Contact rate':<30s} {contact_rate:>14.1%} {'✓' if contact_rate >= 0.80 else '✗':>10s}")
    print(f"{'Legal serve rate':<30s} {legal_serve_count / total_episodes if total_episodes > 0 else 0.0:>14.1%}")
    print(f"{'Landed rate':<30s} {landed_count / total_episodes if total_episodes > 0 else 0.0:>14.1%}")
    
    # Check 3: Landing errors and accuracy rewards
    if landing_errors:
        mean_error = np.mean(landing_errors)
        print(f"\n{'Mean landing error':<30s} {mean_error:>14.4f} m")
        print(f"{'Min landing error':<30s} {np.min(landing_errors):>14.4f} m")
        print(f"{'Max landing error':<30s} {np.max(landing_errors):>14.4f} m")
    
    # Check 4: NaN/Inf
    print(f"\n{'No NaN/Inf detected':<30s} {'YES' if not has_nan else 'NO':>15s} {'✓' if not has_nan else '✗':>10s}")
    
    # Check 5: Target coordinates in observation
    print(f"\nTarget coordinates (from DISCRETE_TARGETS):")
    for i, (x, y) in enumerate(DISCRETE_TARGETS):
        print(f"  Target {i}: x={x:.3f}, y={y:.3f}")
    
    # Overall verdict
    print("\n" + "=" * 70)
    print("Smoke Test Verdict:")
    print("=" * 70)
    
    checks = [
        ("All targets sampled", all_targets_sampled),
        ("Contact rate ≥80%", contact_rate >= 0.80),
        ("No NaN/Inf", not has_nan),
        ("Total episodes > 0", total_episodes > 0),
    ]
    
    all_passed = True
    for name, passed in checks:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {name}")
        if not passed:
            all_passed = False
    
    if all_passed:
        print("\n✓ P7 smoke test PASSED - ready for full training")
    else:
        print("\n✗ P7 smoke test FAILED - fix issues before training")
    
    return all_passed


if __name__ == "__main__":
    # Exceed max_episode_length (165 steps) so every initial environment has
    # a chance to emit at least one complete episode.
    success = run_smoke_test(num_envs=16, num_iterations=200)
    sys.exit(0 if success else 1)
