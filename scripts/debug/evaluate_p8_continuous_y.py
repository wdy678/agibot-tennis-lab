#!/usr/bin/env python3
"""P8a continuous-Y evaluation: evaluate multiple Y targets with interpolation.

Usage:
    python scripts/debug/evaluate_p8_continuous_y.py [seed] [episodes_per_target]
    
Example:
    python scripts/debug/evaluate_p8_continuous_y.py 0 30
"""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import json
import numpy as np
import torch
from pathlib import Path
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg, NET_X


# P8a: 12 Y targets to evaluate
EVAL_TARGETS_Y = [
    -0.55, -0.50, -0.45, -0.30, -0.20, -0.10,
    +0.10, +0.20, +0.30, +0.45, +0.50, +0.55,
]

# Aggregation zones
ZONE_LEFT_INTERP = (-0.40, 0.00)  # Left interpolation zone
ZONE_RIGHT_INTERP = (0.00, 0.40)  # Right interpolation zone
ZONE_EDGE_LEFT = (-0.55, -0.40)   # Left extrapolation zone
ZONE_EDGE_RIGHT = (0.40, 0.55)    # Right extrapolation zone

# Fixed X for all targets
EVAL_TARGET_X = float(NET_X + 0.5)


def evaluate_single_target(
    target_y: float,
    seed: int = 0,
    num_episodes: int = 30,
    num_envs: int = 8,
    bank_path: str | None = None,
) -> dict | None:
    """Evaluate a single continuous Y target.
    
    Returns None if target_y is outside the anchor range.
    """
    # Check if target is within anchor range (if bank is provided)
    if bank_path:
        import json
        with open(bank_path) as f:
            bank = json.load(f)
        anchor_ys = [a["target_y"] for a in bank.get("anchors", [])]
        if anchor_ys:
            y_min, y_max = min(anchor_ys), max(anchor_ys)
            if target_y < y_min - 1e-6 or target_y > y_max + 1e-6:
                print(f"\n⊘ SKIPPED: target_y={target_y:+.2f} outside anchor range [{y_min:+.2f}, {y_max:+.2f}]")
                return None
    
    print(f"\n{'='*70}")
    print(f"P8a Continuous-Y Evaluation: target_y = {target_y:+.2f}")
    print(f"{'='*70}")
    print(f"Target: ({EVAL_TARGET_X:.2f}, {target_y:+.2f})")
    print(f"Seed: {seed}, Episodes: {num_episodes}, Envs: {num_envs}")
    if bank_path:
        print(f"Bank: {bank_path}")
    
    # Set random seeds
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    cfg = DropServeEnvCfg(num_envs=num_envs)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 4
    cfg.target_mode = "fixed"
    cfg.fixed_target = (EVAL_TARGET_X, target_y)
    cfg.fixed_target_idx = None  # Continuous target, no discrete index
    cfg.terminate_on_contact = False
    cfg.terminate_on_first_far_bounce = True
    cfg.use_target_reference_bank = True
    cfg.reference_selection_mode = "interpolate_y"  # P8a mode
    if bank_path:
        cfg.target_reference_bank_path = bank_path
    # Enable default reset noise
    cfg.perturb_joint_init = 0.01
    cfg.perturb_ball_pos = 0.005
    cfg.perturb_release_time = 0.010
    
    vec_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    
    # Metrics
    total_episodes = 0
    contact_count = 0
    legal_serve_count = 0
    net_contact_count = 0
    landed_count = 0
    landing_errors = []
    landing_xs = []
    landing_ys = []
    failure_reasons = {}
    episode_details = []
    
    obs = vec_env.get_observations()
    step_count = 0
    max_steps = 500 * num_episodes // num_envs + 100
    
    while total_episodes < num_episodes and step_count < max_steps:
        actions = torch.zeros(num_envs, vec_env.num_actions)
        obs, rewards, dones, extras = vec_env.step(actions)
        step_count += 1
        
        for episode in extras.get("episodes", []):
            total_episodes += 1
            failure_reason = episode.get("failure_reason", "")
            
            # Track failure reasons
            if failure_reason:
                failure_reasons[failure_reason] = failure_reasons.get(failure_reason, 0) + 1
            
            # Check events
            has_contact = episode.get("contact", False)
            legal = episode.get("legal_serve", False)
            net_contact = episode.get("net_contact", False)
            landed = episode.get("landed", False)
            
            if has_contact:
                contact_count += 1
            if legal:
                legal_serve_count += 1
            if net_contact:
                net_contact_count += 1
            if landed:
                landed_count += 1
                landing_xy = episode.get("landing_xy", [float("nan"), float("nan")])
                landing_error = episode.get("landing_error", float("nan"))
                if not np.isnan(landing_error):
                    landing_errors.append(landing_error)
                    landing_xs.append(landing_xy[0])
                    landing_ys.append(landing_xy[1])
            
            # Store episode details
            episode_details.append({
                "episode_idx": total_episodes,
                "has_contact": has_contact,
                "legal_serve": legal,
                "net_contact": net_contact,
                "landed": landed,
                "landing_xy": landing_xy if landed else None,
                "landing_error": landing_error if landed else None,
                "failure_reason": failure_reason,
            })
            
            if total_episodes >= num_episodes:
                break
    
    vec_env.close()
    
    # Compute metrics
    contact_rate = contact_count / total_episodes if total_episodes > 0 else 0.0
    legal_rate = legal_serve_count / total_episodes if total_episodes > 0 else 0.0
    net_contact_rate = net_contact_count / total_episodes if total_episodes > 0 else 0.0
    landed_rate = landed_count / total_episodes if total_episodes > 0 else 0.0
    
    # Hit@k metrics (denominator: all completed episodes)
    hit_10cm = sum(1 for e in landing_errors if e <= 0.10)
    hit_15cm = sum(1 for e in landing_errors if e <= 0.15)
    hit_20cm = sum(1 for e in landing_errors if e <= 0.20)
    hit_30cm = sum(1 for e in landing_errors if e <= 0.30)
    
    hit_10cm_rate = hit_10cm / total_episodes if total_episodes > 0 else 0.0
    hit_15cm_rate = hit_15cm / total_episodes if total_episodes > 0 else 0.0
    hit_20cm_rate = hit_20cm / total_episodes if total_episodes > 0 else 0.0
    hit_30cm_rate = hit_30cm / total_episodes if total_episodes > 0 else 0.0
    
    mean_error = np.mean(landing_errors) if landing_errors else float("nan")
    median_error = np.median(landing_errors) if landing_errors else float("nan")
    p90_error = np.percentile(landing_errors, 90) if landing_errors else float("nan")
    std_error = np.std(landing_errors) if landing_errors else float("nan")
    
    mean_landing_x = np.mean(landing_xs) if landing_xs else float("nan")
    mean_landing_y = np.mean(landing_ys) if landing_ys else float("nan")
    std_landing_x = np.std(landing_xs) if landing_xs else float("nan")
    std_landing_y = np.std(landing_ys) if landing_ys else float("nan")
    
    result = {
        "target_x": EVAL_TARGET_X,
        "target_y": target_y,
        "seed": seed,
        "num_episodes": total_episodes,
        "contact_rate": contact_rate,
        "legal_serve_rate": legal_rate,
        "net_contact_rate": net_contact_rate,
        "landed_rate": landed_rate,
        "hit_10cm_rate": hit_10cm_rate,
        "hit_15cm_rate": hit_15cm_rate,
        "hit_20cm_rate": hit_20cm_rate,
        "hit_30cm_rate": hit_30cm_rate,
        "mean_error": mean_error,
        "median_error": median_error,
        "p90_error": p90_error,
        "std_error": std_error,
        "mean_landing_x": mean_landing_x,
        "mean_landing_y": mean_landing_y,
        "std_landing_x": std_landing_x,
        "std_landing_y": std_landing_y,
        "failure_reasons": failure_reasons,
        "episodes": episode_details,
    }
    
    # Print summary
    print(f"\nResults ({total_episodes} episodes):")
    print(f"  Contact rate: {contact_rate:.1%}")
    print(f"  Legal serve rate: {legal_rate:.1%}")
    print(f"  Net contact rate: {net_contact_rate:.1%}")
    print(f"  Landed rate: {landed_rate:.1%}")
    print(f"  Hit@10cm: {hit_10cm_rate:.1%}")
    print(f"  Hit@15cm: {hit_15cm_rate:.1%}")
    print(f"  Hit@20cm: {hit_20cm_rate:.1%}")
    print(f"  Hit@30cm: {hit_30cm_rate:.1%}")
    print(f"  Mean error: {mean_error:.4f} m")
    print(f"  Median error: {median_error:.4f} m")
    print(f"  P90 error: {p90_error:.4f} m")
    print(f"  Mean landing: ({mean_landing_x:.3f}, {mean_landing_y:.3f})")
    print(f"  Failure reasons: {failure_reasons}")
    
    return result


def aggregate_zone(results: list[dict], zone_name: str, y_min: float, y_max: float) -> dict:
    """Aggregate results for a specific Y zone."""
    zone_results = [r for r in results if y_min <= r["target_y"] <= y_max]
    if not zone_results:
        return {"zone": zone_name, "count": 0}
    
    total_episodes = sum(r["num_episodes"] for r in zone_results)
    total_contact = sum(r["contact_rate"] * r["num_episodes"] for r in zone_results)
    total_legal = sum(r["legal_serve_rate"] * r["num_episodes"] for r in zone_results)
    total_landed = sum(r["landed_rate"] * r["num_episodes"] for r in zone_results)
    total_hit_20cm = sum(r["hit_20cm_rate"] * r["num_episodes"] for r in zone_results)
    
    all_errors = []
    for r in zone_results:
        for ep in r["episodes"]:
            if ep["landing_error"] is not None and not np.isnan(ep["landing_error"]):
                all_errors.append(ep["landing_error"])
    
    return {
        "zone": zone_name,
        "y_range": [y_min, y_max],
        "target_count": len(zone_results),
        "total_episodes": total_episodes,
        "contact_rate": total_contact / total_episodes if total_episodes > 0 else 0.0,
        "legal_serve_rate": total_legal / total_episodes if total_episodes > 0 else 0.0,
        "landed_rate": total_landed / total_episodes if total_episodes > 0 else 0.0,
        "hit_20cm_rate": total_hit_20cm / total_episodes if total_episodes > 0 else 0.0,
        "mean_error": np.mean(all_errors) if all_errors else float("nan"),
        "median_error": np.median(all_errors) if all_errors else float("nan"),
        "p90_error": np.percentile(all_errors, 90) if all_errors else float("nan"),
    }


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    episodes_per_target = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    bank_path = sys.argv[3] if len(sys.argv) > 3 else None
    
    print("="*70)
    print("P8a Continuous-Y Quick Screen Evaluation")
    print("="*70)
    print(f"Seed: {seed}")
    print(f"Episodes per target: {episodes_per_target}")
    print(f"Number of targets: {len(EVAL_TARGETS_Y)}")
    print(f"Target X: {EVAL_TARGET_X:.2f} m")
    print(f"Target Y range: [{min(EVAL_TARGETS_Y):+.2f}, {max(EVAL_TARGETS_Y):+.2f}]")
    if bank_path:
        print(f"Bank: {bank_path}")
    
    # Create output directory
    output_dir = Path("artifacts/drop_serve/eval/stage5_continuous_targets/p8a_y_only")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Evaluate all targets
    all_results = []
    skipped_targets = []
    for target_y in EVAL_TARGETS_Y:
        result = evaluate_single_target(
            target_y=target_y,
            seed=seed,
            num_episodes=episodes_per_target,
            num_envs=8,
            bank_path=bank_path,
        )
        if result is not None:
            all_results.append(result)
        else:
            skipped_targets.append(target_y)
    
    # Completeness check: all targets must be evaluated
    if skipped_targets:
        print(f"\n{'='*70}")
        print(f"✗ FAIL: Quick-screen incomplete!")
        print(f"{'='*70}")
        print(f"Skipped {len(skipped_targets)} target(s): {[f'{y:+.2f}' for y in skipped_targets]}")
        print(f"Evaluated {len(all_results)}/{len(EVAL_TARGETS_Y)} targets")
        print(f"\nAll targets must be within the anchor range of the bank.")
        print(f"Either:")
        print(f"  1. Use a bank with wider anchor coverage, or")
        print(f"  2. Reduce EVAL_TARGETS_Y to match the bank's range")
        raise AssertionError(
            f"Quick-screen incomplete: {len(skipped_targets)} target(s) skipped. "
            f"Evaluated {len(all_results)}/{len(EVAL_TARGETS_Y)} targets."
        )
    
    # Assert completeness
    assert len(all_results) == len(EVAL_TARGETS_Y), (
        f"Expected {len(EVAL_TARGETS_Y)} results, got {len(all_results)}"
    )
    
    total_episodes = sum(r["num_episodes"] for r in all_results)
    expected_episodes = len(EVAL_TARGETS_Y) * episodes_per_target
    assert total_episodes == expected_episodes, (
        f"Expected {expected_episodes} total episodes, got {total_episodes}"
    )
    
    # Aggregate zones
    zone_left_interp = aggregate_zone(all_results, "left_interpolation", -0.40, 0.00)
    zone_right_interp = aggregate_zone(all_results, "right_interpolation", 0.00, 0.40)
    zone_edge_left = aggregate_zone(all_results, "edge_extrapolation_left", -0.55, -0.40)
    zone_edge_right = aggregate_zone(all_results, "edge_extrapolation_right", 0.40, 0.55)
    
    # Overall summary
    overall_contact = sum(r["contact_rate"] * r["num_episodes"] for r in all_results) / total_episodes
    overall_legal = sum(r["legal_serve_rate"] * r["num_episodes"] for r in all_results) / total_episodes
    overall_landed = sum(r["landed_rate"] * r["num_episodes"] for r in all_results) / total_episodes
    overall_hit_20cm = sum(r["hit_20cm_rate"] * r["num_episodes"] for r in all_results) / total_episodes
    
    all_errors = []
    for r in all_results:
        for ep in r["episodes"]:
            if ep["landing_error"] is not None and not np.isnan(ep["landing_error"]):
                all_errors.append(ep["landing_error"])
    
    overall_mean_error = np.mean(all_errors) if all_errors else float("nan")
    overall_median_error = np.median(all_errors) if all_errors else float("nan")
    overall_p90_error = np.percentile(all_errors, 90) if all_errors else float("nan")
    
    summary = {
        "seed": seed,
        "episodes_per_target": episodes_per_target,
        "num_targets": len(EVAL_TARGETS_Y),
        "target_x": EVAL_TARGET_X,
        "target_y_list": EVAL_TARGETS_Y,
        "total_episodes": total_episodes,
        "overall": {
            "contact_rate": overall_contact,
            "legal_serve_rate": overall_legal,
            "landed_rate": overall_landed,
            "hit_20cm_rate": overall_hit_20cm,
            "mean_error": overall_mean_error,
            "median_error": overall_median_error,
            "p90_error": overall_p90_error,
        },
        "zones": {
            "left_interpolation": zone_left_interp,
            "right_interpolation": zone_right_interp,
            "edge_extrapolation_left": zone_edge_left,
            "edge_extrapolation_right": zone_edge_right,
        },
        "per_target": all_results,
    }
    
    # Print overall summary
    print("\n" + "="*70)
    print("OVERALL SUMMARY")
    print("="*70)
    print(f"Total episodes: {total_episodes}")
    print(f"Overall contact rate: {overall_contact:.1%}")
    print(f"Overall legal serve rate: {overall_legal:.1%}")
    print(f"Overall landed rate: {overall_landed:.1%}")
    print(f"Overall Hit@20cm: {overall_hit_20cm:.1%}")
    print(f"Overall mean error: {overall_mean_error:.4f} m")
    print(f"Overall median error: {overall_median_error:.4f} m")
    print(f"Overall P90 error: {overall_p90_error:.4f} m")
    
    print("\nZone summaries:")
    for zone_name, zone_data in summary["zones"].items():
        if zone_data.get("target_count", 0) > 0:
            print(f"  {zone_name}:")
            print(f"    Episodes: {zone_data['total_episodes']}")
            print(f"    Hit@20cm: {zone_data['hit_20cm_rate']:.1%}")
            print(f"    Mean error: {zone_data['mean_error']:.4f} m")
    
    # Save results
    bank_tag = Path(bank_path).stem if bank_path else "p7_default"
    output_file = output_dir / f"p8a_quick_screen_{bank_tag}_seed{seed}_ep{episodes_per_target}.json"
    with open(output_file, "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✓ Results saved to: {output_file}")
    
    # Decision rule
    print("\n" + "="*70)
    print("DECISION RULE")
    print("="*70)
    
    # The quick-screen target list intentionally contains held-out points but
    # not the exact P7 anchors (-0.40, 0.00, +0.40).  Anchor regression is
    # covered by the P7 tests/evaluator and must not be inferred from an empty
    # list (all([]) would incorrectly report success).
    anchors_pass = None
    
    # Check interpolation points
    interp_results = [r for r in all_results if -0.40 < r["target_y"] < 0.00 or 0.00 < r["target_y"] < 0.40]
    interp_pass = all(
        r["legal_serve_rate"] >= 0.90 and
        r["landed_rate"] >= 0.85 and
        r["hit_20cm_rate"] >= 0.50 and
        r["mean_error"] <= 0.20
        for r in interp_results
    ) if interp_results else True
    
    # Check extrapolation points
    extrap_results = [r for r in all_results if r["target_y"] < -0.40 or r["target_y"] > 0.40]
    extrap_pass = all(
        r["legal_serve_rate"] >= 0.80 and
        r["landed_rate"] >= 0.75 and
        r["hit_20cm_rate"] >= 0.40
        for r in extrap_results
    ) if extrap_results else True
    
    if interp_pass:
        if extrap_pass:
            print("✓ PASS: Interpolation points pass. Edge extrapolation acceptable.")
            print("  P7 anchors are checked separately by regression tests/evaluation.")
            print("  → Proceed to formal P8a evaluation (Phase 3)")
        else:
            print("⚠ PARTIAL: Interpolation passes, but extrapolation fails.")
            print("  → Consider adding edge anchors at y=±0.55 before PPO")
    else:
        print("✗ FAIL: Interpolation points fail.")
        print("  → Add local anchors or change interpolation method; do NOT increase residual scale")


if __name__ == "__main__":
    main()
