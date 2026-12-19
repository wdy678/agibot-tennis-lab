#!/usr/bin/env python3
"""P6 strict baseline evaluation with detailed metrics."""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import json
import numpy as np
import torch
from pathlib import Path
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg


def evaluate_p6_strict(
    num_episodes=200,
    num_envs=16,
    curriculum_stage=3,
    target_xy=None,
    residual_scale=0.0,
    max_steps_per_episode=500,
    swing_gain=0.0,
    swing_nominal=None,
    timing_ff_gain=0.0,
    reference_path=None,
    seed=None,
    output_file=None,
):
    """Evaluate zero-residual baseline with strict P6 metrics.

    ``swing_gain``/``swing_nominal``/``timing_ff_gain`` are the optional release-
    speed feedforward knobs; all default to production OFF.
    """
    if target_xy is None:
        target_xy = [2.47, 0.00]  # Center target

    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    resolved_reference_path = None
    if reference_path is not None:
        resolved_reference_path = str(Path(reference_path).expanduser().resolve())
        if not Path(resolved_reference_path).is_file():
            raise FileNotFoundError(f"Reference trajectory not found: {resolved_reference_path}")
    
    print("=" * 70)
    print("P6 Strict Baseline Evaluation (Zero Residual)")
    print("=" * 70)
    print(f"Episodes: {num_episodes}, Parallel envs: {num_envs}")
    print(f"Curriculum stage: {curriculum_stage}")
    print(f"Target: {target_xy}")
    print(f"Residual scale: {residual_scale}")
    print(f"Seed: {seed if seed is not None else 'unset'} "
          f"(threaded execution; not bitwise deterministic)")
    print(f"Reference: {resolved_reference_path or 'config default'}")
    print(f"Swing FF: gain={swing_gain}, nominal={swing_nominal or 'default'}, "
          f"timing_ff={timing_ff_gain}")
    
    cfg = DropServeEnvCfg(num_envs=num_envs)
    cfg.use_residual_control = True
    cfg.curriculum_stage = curriculum_stage
    cfg.terminate_on_contact = False
    cfg.terminate_on_first_far_bounce = True  # New flag for P6
    cfg.perturb_joint_init = 0.0
    cfg.perturb_ball_pos = 0.0
    cfg.perturb_release_time = 0.0
    cfg.target_mode = "fixed"
    cfg.fixed_target = (float(target_xy[0]), float(target_xy[1]))
    cfg.fixed_target_idx = None
    if resolved_reference_path is not None:
        cfg.reference_trajectory_path = resolved_reference_path
    cfg.swing_speed_ff_gain = float(swing_gain)
    if swing_nominal is not None:
        cfg.release_speed_ff_nominal = float(swing_nominal)
    cfg.release_speed_ff_gain = float(timing_ff_gain)
    
    vec_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    
    # Metrics
    episodes_collected = []
    total_episodes = 0
    
    obs = vec_env.get_observations()
    step_count = 0
    
    while total_episodes < num_episodes and step_count < max_steps_per_episode * num_episodes:
        actions = torch.zeros(num_envs, vec_env.num_actions)
        if residual_scale > 0:
            # Add small residual actions if requested
            actions = torch.randn_like(actions) * 0.01
        obs, rewards, dones, extras = vec_env.step(actions)
        step_count += 1
        
        # Collect metrics from terminated episodes
        for episode in extras.get("episodes", []):
            episodes_collected.append(episode)
            total_episodes += 1
            
            if total_episodes >= num_episodes:
                break
        
        if total_episodes >= num_episodes:
            break
    
    vec_env.close()
    
    if total_episodes == 0:
        print("\nERROR: No episodes collected!")
        return None
    
    # Compute metrics
    contact_count = sum(1 for ep in episodes_collected if ep["contact"])
    near_side_bounce_count = sum(1 for ep in episodes_collected if ep.get("near_side_bounce", False))
    net_cross_count = sum(1 for ep in episodes_collected if ep["net_cross"])
    far_side_bounce_count = sum(1 for ep in episodes_collected if ep.get("far_side_bounce", False))
    legal_serve_count = sum(1 for ep in episodes_collected if ep.get("legal_serve", False))
    net_contact_count = sum(1 for ep in episodes_collected if ep["net_contact"])
    landed_count = sum(1 for ep in episodes_collected if ep["landed"])
    success_count = sum(1 for ep in episodes_collected if ep["success"])
    
    # Landing errors
    landing_errors = []
    landing_xs = []
    landing_ys = []
    for ep in episodes_collected:
        if ep["landing_error"] is not None:
            landing_errors.append(ep["landing_error"])
            landing_xs.append(ep["landing_xy"][0])
            landing_ys.append(ep["landing_xy"][1])
    
    # Compute hit rates at different thresholds
    landing_errors_arr = np.array(landing_errors) if landing_errors else np.array([])
    hit_10cm = np.sum(landing_errors_arr < 0.10) if len(landing_errors_arr) > 0 else 0
    hit_15cm = np.sum(landing_errors_arr < 0.15) if len(landing_errors_arr) > 0 else 0
    hit_20cm = np.sum(landing_errors_arr < 0.20) if len(landing_errors_arr) > 0 else 0
    hit_30cm = np.sum(landing_errors_arr < 0.30) if len(landing_errors_arr) > 0 else 0
    
    # Compute rates
    contact_rate = contact_count / total_episodes
    near_side_bounce_rate = near_side_bounce_count / total_episodes
    net_cross_rate = net_cross_count / total_episodes
    far_side_bounce_rate = far_side_bounce_count / total_episodes
    legal_serve_rate = legal_serve_count / total_episodes
    net_contact_rate = net_contact_count / total_episodes
    landed_rate = landed_count / total_episodes
    success_rate = success_count / total_episodes
    hit_10cm_rate = hit_10cm / total_episodes
    hit_15cm_rate = hit_15cm / total_episodes
    hit_20cm_rate = hit_20cm / total_episodes
    hit_30cm_rate = hit_30cm / total_episodes
    
    # Print results
    print(f"\n{'Metric':<30s} {'Count':>8s} {'Rate':>8s} {'Target':>10s} {'Status':>8s}")
    print("-" * 70)
    print(f"{'Total episodes':<30s} {total_episodes:>8d}")
    print(f"{'Contact rate':<30s} {contact_count:>8d} {contact_rate:>7.1%} {'≥90%':>10s} {'✓' if contact_rate >= 0.90 else '✗':>8s}")
    print(f"{'Near side bounce rate':<30s} {near_side_bounce_count:>8d} {near_side_bounce_rate:>7.1%}")
    print(f"{'Net crossing rate':<30s} {net_cross_count:>8d} {net_cross_rate:>7.1%} {'≥80%':>10s} {'✓' if net_cross_rate >= 0.80 else '✗':>8s}")
    print(f"{'Far side bounce rate':<30s} {far_side_bounce_count:>8d} {far_side_bounce_rate:>7.1%}")
    print(f"{'Legal serve rate':<30s} {legal_serve_count:>8d} {legal_serve_rate:>7.1%}")
    print(f"{'Net contact rate':<30s} {net_contact_count:>8d} {net_contact_rate:>7.1%} {'≤5%':>10s} {'✓' if net_contact_rate <= 0.05 else '✗':>8s}")
    print(f"{'Landed rate':<30s} {landed_count:>8d} {landed_rate:>7.1%} {'≥70%':>10s} {'✓' if landed_rate >= 0.70 else '✗':>8s}")
    print(f"{'Success rate (<30cm)':<30s} {success_count:>8d} {success_rate:>7.1%}")
    
    print(f"\nLanding accuracy:")
    print(f"{'Hit@10cm':<30s} {hit_10cm:>8d} {hit_10cm_rate:>7.1%}")
    print(f"{'Hit@15cm':<30s} {hit_15cm:>8d} {hit_15cm_rate:>7.1%} {'≥60%':>10s} {'✓' if hit_15cm_rate >= 0.60 else '✗':>8s}")
    print(f"{'Hit@20cm':<30s} {hit_20cm:>8d} {hit_20cm_rate:>7.1%}")
    print(f"{'Hit@30cm':<30s} {hit_30cm:>8d} {hit_30cm_rate:>7.1%}")
    
    if landing_errors:
        mean_error = np.mean(landing_errors)
        median_error = np.median(landing_errors)
        p90_error = np.percentile(landing_errors, 90)
        max_error = np.max(landing_errors)
        
        print(f"\nLanding error statistics:")
        print(f"{'Mean error':<30s} {mean_error:>8.4f} m {'≤0.20m':>10s} {'✓' if mean_error <= 0.20 else '✗':>8s}")
        print(f"{'Median error':<30s} {median_error:>8.4f} m")
        print(f"{'P90 error':<30s} {p90_error:>8.4f} m")
        print(f"{'Max error':<30s} {max_error:>8.4f} m")
        
        print(f"\nLanding position statistics:")
        print(f"{'Mean X':<30s} {np.mean(landing_xs):>8.4f} m (target: {target_xy[0]:.2f})")
        print(f"{'Mean Y':<30s} {np.mean(landing_ys):>8.4f} m (target: {target_xy[1]:.2f})")
        print(f"{'Std X':<30s} {np.std(landing_xs):>8.4f} m")
        print(f"{'Std Y':<30s} {np.std(landing_ys):>8.4f} m")
    
    # Check P6 criteria
    print("\n" + "=" * 70)
    print("P6 Acceptance Criteria:")
    print("=" * 70)
    criteria_met = True
    
    checks = [
        ("Contact rate ≥90%", contact_rate >= 0.90, f"{contact_rate:.1%}"),
        ("Net crossing rate ≥80%", net_cross_rate >= 0.80, f"{net_cross_rate:.1%}"),
        ("Landed rate ≥70%", landed_rate >= 0.70, f"{landed_rate:.1%}"),
        ("Net contact rate ≤5%", net_contact_rate <= 0.05, f"{net_contact_rate:.1%}"),
        ("Hit@15cm ≥60%", hit_15cm_rate >= 0.60, f"{hit_15cm_rate:.1%}"),
        ("Mean error ≤0.20m", len(landing_errors) > 0 and np.mean(landing_errors) <= 0.20, 
         f"{np.mean(landing_errors):.4f}m" if landing_errors else "N/A"),
    ]
    
    for name, passed, value in checks:
        if passed:
            print(f"✓ {name} ({value})")
        else:
            print(f"✗ {name} ({value})")
            criteria_met = False
    
    if criteria_met:
        print("\n✓ P6 strict baseline PASSED - can skip P6 PPO training")
    else:
        print("\n✗ P6 strict baseline FAILED - further calibration or training required")
    
    # Save episode details to JSON
    if output_file is None:
        output_file = f"p6_eval_{total_episodes}episodes.json"
    output_path = Path(output_file).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump({
            "config": {
                "num_episodes": num_episodes,
                "curriculum_stage": curriculum_stage,
                "target_xy": target_xy,
                "residual_scale": residual_scale,
                "seed": seed,
                "reference_path": resolved_reference_path,
                "swing_gain": swing_gain,
                "swing_nominal": swing_nominal,
                "timing_ff_gain": timing_ff_gain,
            },
            "metrics": {
                "contact_rate": contact_rate,
                "near_side_bounce_rate": near_side_bounce_rate,
                "net_cross_rate": net_cross_rate,
                "far_side_bounce_rate": far_side_bounce_rate,
                "legal_serve_rate": legal_serve_rate,
                "net_contact_rate": net_contact_rate,
                "landed_rate": landed_rate,
                "success_rate": success_rate,
                "hit_10cm_rate": hit_10cm_rate,
                "hit_15cm_rate": hit_15cm_rate,
                "hit_20cm_rate": hit_20cm_rate,
                "hit_30cm_rate": hit_30cm_rate,
                "mean_error": float(np.mean(landing_errors)) if landing_errors else None,
                "median_error": float(np.median(landing_errors)) if landing_errors else None,
                "p90_error": float(np.percentile(landing_errors, 90)) if landing_errors else None,
                "max_error": float(np.max(landing_errors)) if landing_errors else None,
            },
            "episodes": episodes_collected,
        }, f, indent=2)
    print(f"\nEpisode details saved to: {output_path}")
    
    return {
        "total_episodes": total_episodes,
        "contact_rate": contact_rate,
        "net_cross_rate": net_cross_rate,
        "landed_rate": landed_rate,
        "hit_15cm_rate": hit_15cm_rate,
        "mean_error": float(np.mean(landing_errors)) if landing_errors else None,
        "criteria_met": criteria_met,
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--target-x", type=float, default=2.47)
    ap.add_argument("--target-y", type=float, default=0.00)
    ap.add_argument("--swing-gain", type=float, default=0.0)
    ap.add_argument("--swing-nominal", type=float, default=None)
    ap.add_argument("--timing-ff-gain", type=float, default=0.0)
    ap.add_argument("--reference-path", type=str, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()
    evaluate_p6_strict(
        num_episodes=args.episodes,
        num_envs=args.num_envs,
        curriculum_stage=3,
        target_xy=[args.target_x, args.target_y],
        residual_scale=0.0,
        swing_gain=args.swing_gain,
        swing_nominal=args.swing_nominal,
        timing_ff_gain=args.timing_ff_gain,
        reference_path=args.reference_path,
        seed=args.seed,
        output_file=args.output,
    )
