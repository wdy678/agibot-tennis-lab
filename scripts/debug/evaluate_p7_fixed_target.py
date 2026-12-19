#!/usr/bin/env python3
"""P7 fixed-target evaluation: evaluate each target separately.

Usage:
    python scripts/debug/evaluate_p7_fixed_target.py [target] [seed] [num_episodes]
    
Examples:
    python scripts/debug/evaluate_p7_fixed_target.py left 0 200
    python scripts/debug/evaluate_p7_fixed_target.py center 1 200
    python scripts/debug/evaluate_p7_fixed_target.py right 2 200
"""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import json
import numpy as np
import torch
from pathlib import Path
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg, DISCRETE_TARGETS


TARGET_NAMES = {0: "left", 1: "center", 2: "right"}
TARGET_NAME_TO_IDX = {v: k for k, v in TARGET_NAMES.items()}


def evaluate_fixed_target(
    target_name: str,
    seed: int = 0,
    num_episodes: int = 200,
    num_envs: int = 16,
    use_target_bank: bool = True,
    reference_trajectory_path: str | None = None,
    result_tag: str | None = None,
):
    """Evaluate a single fixed target with specific seed."""
    target_idx = TARGET_NAME_TO_IDX[target_name]
    target_xy = DISCRETE_TARGETS[target_idx]
    
    print("=" * 70)
    print(f"P7 Fixed-Target Evaluation: {target_name.upper()}")
    print("=" * 70)
    print(f"Target idx: {target_idx}, Target xy: {target_xy}")
    print(f"Seed: {seed}, Episodes: {num_episodes}, Envs: {num_envs}")
    print(f"Use target reference bank: {use_target_bank}")
    
    # Set random seeds
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    cfg = DropServeEnvCfg(num_envs=num_envs)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 4
    cfg.target_mode = "fixed"  # Fixed target mode
    cfg.fixed_target = (float(target_xy[0]), float(target_xy[1]))
    cfg.fixed_target_idx = target_idx  # Select the matching reference-bank entry.
    cfg.terminate_on_contact = False
    cfg.terminate_on_first_far_bounce = True
    cfg.use_target_reference_bank = use_target_bank and reference_trajectory_path is None
    if reference_trajectory_path is not None:
        if not Path(reference_trajectory_path).is_file():
            raise FileNotFoundError(
                f"Candidate reference trajectory not found: {reference_trajectory_path}"
            )
        cfg.reference_trajectory_path = reference_trajectory_path
    # Enable default reset noise
    cfg.perturb_joint_init = 0.01  # Default noise level
    cfg.perturb_ball_pos = 0.005
    cfg.perturb_release_time = 0.010
    
    vec_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    
    # Metrics
    total_episodes = 0
    contact_count = 0
    near_side_bounce_count = 0
    net_cross_count = 0
    far_side_bounce_count = 0
    legal_serve_count = 0
    net_contact_count = 0
    landed_count = 0
    success_count = 0
    landing_errors = []
    landing_xs = []
    landing_ys = []
    failure_reasons = {}
    serve_states = {}
    
    obs = vec_env.get_observations()
    step_count = 0
    max_steps = 500 * num_episodes // num_envs + 100
    
    while total_episodes < num_episodes and step_count < max_steps:
        actions = torch.zeros(num_envs, vec_env.num_actions)
        obs, rewards, dones, extras = vec_env.step(actions)
        step_count += 1
        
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
            if episode.get("legal_serve", False):
                legal_serve_count += 1
            if episode["net_contact"]:
                net_contact_count += 1
            if episode["landed"]:
                landed_count += 1
            if episode["success"]:
                success_count += 1
            
            if episode["landing_error"] is not None:
                landing_errors.append(episode["landing_error"])
                landing_xs.append(episode["landing_xy"][0])
                landing_ys.append(episode["landing_xy"][1])
            
            reason = episode["failure_reason"]
            if reason:
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
            
            state = episode.get("serve_state", -1)
            serve_states[state] = serve_states.get(state, 0) + 1
            
            if total_episodes >= num_episodes:
                break
        
        if total_episodes >= num_episodes:
            break
    
    vec_env.close()
    
    if total_episodes == 0:
        print("\nERROR: No episodes collected!")
        return None
    
    # Compute rates
    contact_rate = contact_count / total_episodes
    near_side_rate = near_side_bounce_count / total_episodes
    net_cross_rate = net_cross_count / total_episodes
    far_side_rate = far_side_bounce_count / total_episodes
    legal_serve_rate = legal_serve_count / total_episodes
    net_contact_rate = net_contact_count / total_episodes
    landed_rate = landed_count / total_episodes
    success_rate = success_count / total_episodes
    
    # Compute hit rates
    errors_arr = np.array(landing_errors) if landing_errors else np.array([])
    hit_10cm = int(np.sum(errors_arr < 0.10)) if len(errors_arr) > 0 else 0
    hit_15cm = int(np.sum(errors_arr < 0.15)) if len(errors_arr) > 0 else 0
    hit_20cm = int(np.sum(errors_arr < 0.20)) if len(errors_arr) > 0 else 0
    hit_30cm = int(np.sum(errors_arr < 0.30)) if len(errors_arr) > 0 else 0
    
    # Print results
    print(f"\n{'Metric':<30s} {'Count':>8s} {'Rate':>8s}")
    print("-" * 50)
    print(f"{'Total episodes':<30s} {total_episodes:>8d}")
    print(f"{'Contact rate':<30s} {contact_count:>8d} {contact_rate:>7.1%}")
    print(f"{'Near side bounce rate':<30s} {near_side_bounce_count:>8d} {near_side_rate:>7.1%}")
    print(f"{'Net crossing rate':<30s} {net_cross_count:>8d} {net_cross_rate:>7.1%}")
    print(f"{'Far side bounce rate':<30s} {far_side_bounce_count:>8d} {far_side_rate:>7.1%}")
    print(f"{'Legal serve rate':<30s} {legal_serve_count:>8d} {legal_serve_rate:>7.1%}")
    print(f"{'Net contact rate':<30s} {net_contact_count:>8d} {net_contact_rate:>7.1%}")
    print(f"{'Landed rate':<30s} {landed_count:>8d} {landed_rate:>7.1%}")
    print(f"{'Success rate (<30cm)':<30s} {success_count:>8d} {success_rate:>7.1%}")
    
    print(f"\nLanding accuracy:")
    print(f"{'Hit@10cm':<30s} {hit_10cm:>8d} {hit_10cm/total_episodes:>7.1%}")
    print(f"{'Hit@15cm':<30s} {hit_15cm:>8d} {hit_15cm/total_episodes:>7.1%}")
    print(f"{'Hit@20cm':<30s} {hit_20cm:>8d} {hit_20cm/total_episodes:>7.1%}")
    print(f"{'Hit@30cm':<30s} {hit_30cm:>8d} {hit_30cm/total_episodes:>7.1%}")
    
    if landing_errors:
        mean_error = np.mean(landing_errors)
        median_error = np.median(landing_errors)
        p90_error = np.percentile(landing_errors, 90)
        max_error = np.max(landing_errors)
        
        print(f"\nLanding error statistics:")
        print(f"{'Mean error':<30s} {mean_error:>8.4f} m")
        print(f"{'Median error':<30s} {median_error:>8.4f} m")
        print(f"{'P90 error':<30s} {p90_error:>8.4f} m")
        print(f"{'Max error':<30s} {max_error:>8.4f} m")
        
        print(f"\nLanding position statistics:")
        print(f"{'Mean X':<30s} {np.mean(landing_xs):>8.4f} m (target: {target_xy[0]:.2f})")
        print(f"{'Mean Y':<30s} {np.mean(landing_ys):>8.4f} m (target: {target_xy[1]:.2f})")
        print(f"{'Std X':<30s} {np.std(landing_xs):>8.4f} m")
        print(f"{'Std Y':<30s} {np.std(landing_ys):>8.4f} m")
    
    print(f"\nFailure reasons:")
    for reason, count in sorted(failure_reasons.items(), key=lambda x: -x[1]):
        print(f"  {reason:<30s} {count:>8d} ({count/total_episodes:.1%})")
    
    print(f"\nServe state distribution:")
    for state, count in sorted(serve_states.items()):
        print(f"  State {state}: {count:>8d} ({count/total_episodes:.1%})")
    
    # Check P7 criteria
    print("\n" + "=" * 70)
    print("P7 Acceptance Criteria:")
    print("=" * 70)
    
    checks = [
        ("Contact rate ≥90%", contact_rate >= 0.90, f"{contact_rate:.1%}"),
        ("Legal serve rate ≥90%", legal_serve_rate >= 0.90, f"{legal_serve_rate:.1%}"),
        ("Landed rate ≥85%", landed_rate >= 0.85, f"{landed_rate:.1%}"),
        ("Hit@20cm ≥60%", hit_20cm/total_episodes >= 0.60, f"{hit_20cm/total_episodes:.1%}"),
        ("Mean error ≤0.18m", len(landing_errors) > 0 and np.mean(landing_errors) <= 0.18,
         f"{np.mean(landing_errors):.4f}m" if landing_errors else "N/A"),
    ]
    
    all_passed = True
    for name, passed, value in checks:
        status = "✓" if passed else "✗"
        print(f"{status} {name} ({value})")
        if not passed:
            all_passed = False
    
    if all_passed:
        print(f"\n✓ {target_name.upper()} target PASSED")
    else:
        print(f"\n✗ {target_name.upper()} target FAILED")
    
    # Save results
    result = {
        "target": target_name,
        "target_idx": target_idx,
        "target_xy": target_xy.tolist(),
        "seed": seed,
        "num_episodes": total_episodes,
        "use_target_bank": use_target_bank,
        "metrics": {
            "contact_rate": contact_rate,
            "near_side_bounce_rate": near_side_rate,
            "net_cross_rate": net_cross_rate,
            "far_side_bounce_rate": far_side_rate,
            "legal_serve_rate": legal_serve_rate,
            "net_contact_rate": net_contact_rate,
            "landed_rate": landed_rate,
            "success_rate": success_rate,
            "hit_10cm_rate": hit_10cm / total_episodes,
            "hit_15cm_rate": hit_15cm / total_episodes,
            "hit_20cm_rate": hit_20cm / total_episodes,
            "hit_30cm_rate": hit_30cm / total_episodes,
            "mean_error": float(np.mean(landing_errors)) if landing_errors else None,
            "median_error": float(np.median(landing_errors)) if landing_errors else None,
            "p90_error": float(np.percentile(landing_errors, 90)) if landing_errors else None,
            "max_error": float(np.max(landing_errors)) if landing_errors else None,
            "mean_landing_x": float(np.mean(landing_xs)) if landing_xs else None,
            "mean_landing_y": float(np.mean(landing_ys)) if landing_ys else None,
            "std_landing_x": float(np.std(landing_xs)) if landing_xs else None,
            "std_landing_y": float(np.std(landing_ys)) if landing_ys else None,
        },
        "failure_reasons": failure_reasons,
        "serve_states": serve_states,
        "passed": all_passed,
    }
    
    suffix = f"_{result_tag}" if result_tag else ""
    output_file = f"p7_eval_{target_name}{suffix}_seed{seed}.json"
    with open(output_file, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nResults saved to: {output_file}")
    
    return result


def main():
    target_name = sys.argv[1] if len(sys.argv) > 1 else "center"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    num_episodes = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    
    if target_name not in TARGET_NAME_TO_IDX:
        print(f"ERROR: Invalid target '{target_name}'. Must be one of: {list(TARGET_NAME_TO_IDX.keys())}")
        sys.exit(1)
    
    result = evaluate_fixed_target(
        target_name=target_name,
        seed=seed,
        num_episodes=num_episodes,
        num_envs=16,
        use_target_bank=True,
        reference_trajectory_path=sys.argv[4] if len(sys.argv) > 4 else None,
        result_tag=sys.argv[5] if len(sys.argv) > 5 else None,
    )
    
    sys.exit(0 if result and result["passed"] else 1)


if __name__ == "__main__":
    main()
