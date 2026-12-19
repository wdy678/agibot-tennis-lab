#!/usr/bin/env python3
"""Formal P5 nominal baseline evaluation with 200 episodes."""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg


def evaluate_p5_nominal(num_episodes=200, num_envs=16, swing_gain=0.0,
                        swing_nominal=None, timing_ff_gain=0.0):
    """Evaluate zero-residual baseline on nominal conditions.

    ``swing_gain`` / ``swing_nominal`` / ``timing_ff_gain`` are optional release-
    speed feedforward knobs; defaults keep the production path OFF.
    """
    print("=" * 70)
    print("P5 Nominal Baseline Evaluation (Zero Residual)")
    print("=" * 70)
    print(f"Episodes: {num_episodes}, Parallel envs: {num_envs}")
    print(f"Swing FF: gain={swing_gain}, nominal={swing_nominal or 'default'}, "
          f"timing_ff={timing_ff_gain}")
    
    cfg = DropServeEnvCfg(num_envs=num_envs)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 2  # P5: net crossing
    cfg.terminate_on_contact = False  # Let episode run to completion
    cfg.perturb_joint_init = 0.0
    cfg.perturb_ball_pos = 0.0
    cfg.perturb_release_time = 0.0
    cfg.swing_speed_ff_gain = float(swing_gain)
    if swing_nominal is not None:
        cfg.release_speed_ff_nominal = float(swing_nominal)
    cfg.release_speed_ff_gain = float(timing_ff_gain)
    
    vec_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    
    # Metrics
    total_episodes = 0
    contact_count = 0
    near_side_bounce_count = 0
    net_cross_count = 0
    far_side_bounce_count = 0
    net_contact_count = 0
    landed_count = 0
    success_count = 0
    failure_reasons = {}
    table_contact_counts = {}
    
    obs = vec_env.get_observations()
    step_count = 0
    # P5 episodes run to full length (no far-bounce early termination), so a
    # generous step budget is required to actually collect num_episodes.
    max_steps = 500 * num_episodes
    
    while total_episodes < num_episodes and step_count < max_steps:
        actions = torch.zeros(num_envs, vec_env.num_actions)
        obs, rewards, dones, extras = vec_env.step(actions)
        step_count += 1
        
        # Collect metrics from terminated episodes
        for episode in extras.get("episodes", []):
            total_episodes += 1
            if episode["contact"]:
                contact_count += 1
            if episode.get("near_side_bounce", False):
                near_side_bounce_count += 1
            if episode["net_cross"]:
                net_cross_count += 1
            if episode.get("far_side_bounce", False):
                far_side_bounce_count += 1
            if episode["net_contact"]:
                net_contact_count += 1
            if episode["landed"]:
                landed_count += 1
            if episode["success"]:
                success_count += 1
            
            # Track table contact count distribution
            tc_count = episode.get("table_contact_count", 0)
            table_contact_counts[tc_count] = table_contact_counts.get(tc_count, 0) + 1
            
            # Only count failure reasons for non-successful episodes
            reason = episode["failure_reason"]
            if reason and not episode["success"]:
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
            
            if total_episodes >= num_episodes:
                break
        
        if total_episodes >= num_episodes:
            break
    
    vec_env.close()
    
    # Compute rates
    contact_rate = contact_count / total_episodes if total_episodes > 0 else 0.0
    near_side_bounce_rate = near_side_bounce_count / total_episodes if total_episodes > 0 else 0.0
    net_cross_rate = net_cross_count / total_episodes if total_episodes > 0 else 0.0
    far_side_bounce_rate = far_side_bounce_count / total_episodes if total_episodes > 0 else 0.0
    net_contact_rate = net_contact_count / total_episodes if total_episodes > 0 else 0.0
    landed_rate = landed_count / total_episodes if total_episodes > 0 else 0.0
    success_rate = success_count / total_episodes if total_episodes > 0 else 0.0
    
    # Print results
    print(f"\n{'Metric':<30s} {'Count':>8s} {'Rate':>8s} {'Target':>10s} {'Status':>8s}")
    print("-" * 70)
    print(f"{'Total episodes':<30s} {total_episodes:>8d}")
    print(f"{'Contact rate':<30s} {contact_count:>8d} {contact_rate:>7.1%} {'≥90%':>10s} {'✓' if contact_rate >= 0.90 else '✗':>8s}")
    print(f"{'Near side bounce rate':<30s} {near_side_bounce_count:>8d} {near_side_bounce_rate:>7.1%}")
    print(f"{'Net crossing rate':<30s} {net_cross_count:>8d} {net_cross_rate:>7.1%} {'≥80%':>10s} {'✓' if net_cross_rate >= 0.80 else '✗':>8s}")
    print(f"{'Far side bounce rate':<30s} {far_side_bounce_count:>8d} {far_side_bounce_rate:>7.1%}")
    print(f"{'Net contact rate':<30s} {net_contact_count:>8d} {net_contact_rate:>7.1%} {'≤5%':>10s} {'✓' if net_contact_rate <= 0.05 else '✗':>8s}")
    print(f"{'Landed rate':<30s} {landed_count:>8d} {landed_rate:>7.1%}")
    print(f"{'Success rate':<30s} {success_count:>8d} {success_rate:>7.1%}")
    
    print(f"\nTable contact count distribution:")
    for count, num in sorted(table_contact_counts.items()):
        print(f"  {count} bounces: {num:>8d} ({num/total_episodes:.1%})")
    
    if failure_reasons:
        print(f"\nFailure reasons (non-success episodes only):")
        for reason, count in sorted(failure_reasons.items(), key=lambda x: -x[1]):
            print(f"  {reason:<30s} {count:>8d} ({count/total_episodes:.1%})")
    else:
        print(f"\nNo failures - all episodes successful!")
    
    # Check P5 criteria
    print("\n" + "=" * 70)
    print("P5 Nominal Baseline Criteria:")
    print("=" * 70)
    criteria_met = True
    if contact_rate >= 0.90:
        print("✓ Contact rate ≥90%")
    else:
        print(f"✗ Contact rate {contact_rate:.1%} < 90%")
        criteria_met = False
    
    if net_cross_rate >= 0.80:
        print("✓ Net crossing rate ≥80%")
    else:
        print(f"✗ Net crossing rate {net_cross_rate:.1%} < 80%")
        criteria_met = False
    
    if net_contact_rate <= 0.05:
        print("✓ Net contact rate ≤5%")
    else:
        print(f"✗ Net contact rate {net_contact_rate:.1%} > 5%")
        criteria_met = False
    
    if criteria_met:
        print("\n✓ P5 nominal baseline PASSED - can skip P5 PPO training")
    else:
        print("\n✗ P5 nominal baseline FAILED - need P5 PPO training")
    
    return {
        "total_episodes": total_episodes,
        "contact_rate": contact_rate,
        "net_cross_rate": net_cross_rate,
        "net_contact_rate": net_contact_rate,
        "landed_rate": landed_rate,
        "success_rate": success_rate,
        "failure_reasons": failure_reasons,
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--swing-gain", type=float, default=0.0)
    ap.add_argument("--swing-nominal", type=float, default=None)
    ap.add_argument("--timing-ff-gain", type=float, default=0.0)
    args = ap.parse_args()
    evaluate_p5_nominal(
        num_episodes=args.episodes,
        num_envs=args.num_envs,
        swing_gain=args.swing_gain,
        swing_nominal=args.swing_nominal,
        timing_ff_gain=args.timing_ff_gain,
    )
