#!/usr/bin/env python3
"""Segment-aware optimizer for P8a anchor refinement.

Optimizes a candidate anchor by evaluating it across a segment of Y positions,
not just at the anchor point itself. Ensures trajectory smoothness relative to
neighboring anchors.

Usage:
    python scripts/debug/optimize_segment_anchor.py [target_y] [output_bank]
    
Example:
    python scripts/debug/optimize_segment_anchor.py -0.20 artifacts/drop_serve/p8/candidates/target_reference_bank_segment.json
"""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import json
import numpy as np
import torch
from pathlib import Path
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg


# Segment definitions for optimization
SEGMENTS = {
    -0.20: {
        "eval_ys": [-0.25, -0.20, -0.15, -0.10],
        "left_anchor_y": -0.30,
        "right_anchor_y": 0.00,
    },
    -0.55: {
        "eval_ys": [-0.55, -0.50, -0.45],
        "left_anchor_y": None,  # Edge anchor
        "right_anchor_y": -0.40,
    },
    0.55: {
        "eval_ys": [0.45, 0.50, 0.55],
        "left_anchor_y": 0.40,
        "right_anchor_y": None,  # Edge anchor
    },
}

# Hard constraints
HARD_CONSTRAINTS = {
    "legal_serve_rate": 0.90,
    "landed_rate": 0.85,
    "hit_20cm_rate": 0.60,
    "mean_error": 0.18,
}

# Smoothness weight (penalty for trajectory deviation from neighbors)
SMOOTHNESS_WEIGHT = 50.0


def load_base_bank():
    """Load the recommended 5-anchor bank as base."""
    bank_path = Path("artifacts/drop_serve/p8/candidates/target_reference_bank_recommended.json")
    with open(bank_path) as f:
        return json.load(f)


def load_center_reference():
    """Load center reference trajectory."""
    center_path = Path("artifacts/drop_serve/scripted/p1_multi_target/center_reference_config.json")
    with open(center_path) as f:
        return json.load(f)


def compute_trajectory_smoothness(candidate_traj: dict, left_ref: dict, right_ref: dict) -> float:
    """Compute smoothness penalty as L2 distance from linear interpolation of neighbors.
    
    Returns a score where lower is better (more smooth).
    """
    if left_ref is None or right_ref is None:
        return 0.0  # Edge anchor, no smoothness constraint
    
    # Linear interpolation of neighbors
    def lerp_array(a, b, alpha):
        return (1.0 - alpha) * np.array(a) + alpha * np.array(b)
    
    # Assume candidate is midway between left and right (alpha=0.5)
    # In reality, we should use the actual Y position, but for simplicity use 0.5
    alpha = 0.5
    
    interp_q_hit = lerp_array(left_ref["q_hit"], right_ref["q_hit"], alpha)
    interp_q_post = lerp_array(left_ref["q_post"], right_ref["q_post"], alpha)
    
    # Compute L2 distances
    dist_q_hit = np.linalg.norm(np.array(candidate_traj["q_hit"]) - interp_q_hit)
    dist_q_post = np.linalg.norm(np.array(candidate_traj["q_post"]) - interp_q_post)
    
    # Combined smoothness score
    return dist_q_hit + dist_q_post


def evaluate_candidate_segment(
    candidate_traj: dict,
    eval_ys: list[float],
    base_bank: dict,
    num_episodes_per_y: int = 20,
    num_envs: int = 8,
) -> dict:
    """Evaluate a candidate trajectory across a segment of Y positions.
    
    Returns metrics aggregated across all eval_ys.
    """
    # Create temporary bank with candidate inserted
    temp_bank_path = Path("/tmp/p8a_segment_temp_bank.json")
    temp_bank = {
        "version": 2,
        "anchors": list(base_bank["anchors"]),  # Copy existing anchors
    }
    
    # Find the target_y for the candidate (use the middle of eval_ys)
    candidate_y = eval_ys[len(eval_ys) // 2]
    
    # Insert candidate anchor
    temp_bank["anchors"].append({
        "target_y": candidate_y,
        "target_x": 2.47,
        "q_pre": candidate_traj["q_pre"],
        "q_hit": candidate_traj["q_hit"],
        "q_post": candidate_traj["q_post"],
        "t_hit": candidate_traj["t_hit"],
        "t_post": candidate_traj["t_post"],
    })
    
    # Sort anchors by Y
    temp_bank["anchors"].sort(key=lambda x: x["target_y"])
    
    with open(temp_bank_path, "w") as f:
        json.dump(temp_bank, f)
    
    # Evaluate at each Y position
    all_metrics = []
    for i, eval_y in enumerate(eval_ys):
        print(f"    Evaluating Y={eval_y:+.2f} ({i+1}/{len(eval_ys)})", flush=True)
        metrics = evaluate_single_y(eval_y, temp_bank_path, num_episodes_per_y, num_envs)
        all_metrics.append(metrics)
        print(f"      Hit@20: {metrics['hit_20cm_rate']:.1%}, Legal: {metrics['legal_serve_rate']:.1%}", flush=True)
    
    # Clean up
    temp_bank_path.unlink()
    
    # Aggregate: worst-case Hit@20, mean of other metrics
    worst_hit_20 = min(m["hit_20cm_rate"] for m in all_metrics)
    mean_legal = np.mean([m["legal_serve_rate"] for m in all_metrics])
    mean_landed = np.mean([m["landed_rate"] for m in all_metrics])
    mean_error = np.mean([m["mean_error"] for m in all_metrics])
    p90_error = np.percentile([m["p90_error"] for m in all_metrics if not np.isnan(m["p90_error"])], 90) if any(not np.isnan(m["p90_error"]) for m in all_metrics) else float("nan")
    
    return {
        "worst_hit_20": worst_hit_20,
        "mean_legal": mean_legal,
        "mean_landed": mean_landed,
        "mean_error": mean_error,
        "p90_error": p90_error,
        "per_y_metrics": all_metrics,
    }


def evaluate_single_y(target_y: float, bank_path: Path, num_episodes: int, num_envs: int) -> dict:
    """Evaluate a single Y position with the given bank."""
    cfg = DropServeEnvCfg(num_envs=num_envs)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 4
    cfg.target_mode = "fixed"
    cfg.fixed_target = (2.47, target_y)
    cfg.fixed_target_idx = None
    cfg.terminate_on_contact = False
    cfg.terminate_on_first_far_bounce = True
    cfg.use_target_reference_bank = True
    cfg.target_reference_bank_path = str(bank_path)
    cfg.reference_selection_mode = "interpolate_y"
    cfg.perturb_joint_init = 0.01
    cfg.perturb_ball_pos = 0.005
    cfg.perturb_release_time = 0.010
    
    vec_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    
    # Run episodes
    contact_count = 0
    legal_count = 0
    landed_count = 0
    hit_20cm_count = 0
    landing_errors = []
    total_episodes = 0
    
    obs = vec_env.get_observations()
    step_count = 0
    max_steps = 500 * num_episodes // num_envs + 100
    
    while total_episodes < num_episodes and step_count < max_steps:
        actions = torch.zeros(num_envs, vec_env.num_actions)
        obs, rewards, dones, extras = vec_env.step(actions)
        step_count += 1
        
        for episode in extras.get("episodes", []):
            total_episodes += 1
            if episode.get("contact", False):
                contact_count += 1
            if episode.get("legal_serve", False):
                legal_count += 1
            if episode.get("landed", False):
                landed_count += 1
                landing_error = episode.get("landing_error")
                if landing_error is not None and not np.isnan(landing_error):
                    landing_errors.append(landing_error)
                    if landing_error <= 0.20:
                        hit_20cm_count += 1
    
    vec_env.close()
    
    return {
        "target_y": target_y,
        "contact_rate": contact_count / total_episodes if total_episodes > 0 else 0.0,
        "legal_serve_rate": legal_count / total_episodes if total_episodes > 0 else 0.0,
        "landed_rate": landed_count / total_episodes if total_episodes > 0 else 0.0,
        "hit_20cm_rate": hit_20cm_count / total_episodes if total_episodes > 0 else 0.0,
        "mean_error": np.mean(landing_errors) if landing_errors else float("nan"),
        "p90_error": np.percentile(landing_errors, 90) if landing_errors else float("nan"),
        "total_episodes": total_episodes,
    }


def optimize_segment_anchor(target_y: float, base_bank: dict) -> dict | None:
    """Optimize an anchor for a specific segment.
    
    Returns the optimized anchor dict, or None if no candidate passes constraints.
    """
    if target_y not in SEGMENTS:
        raise ValueError(f"No segment definition for target_y={target_y}")
    
    segment = SEGMENTS[target_y]
    eval_ys = segment["eval_ys"]
    left_anchor_y = segment["left_anchor_y"]
    right_anchor_y = segment["right_anchor_y"]
    
    print(f"\n{'='*70}")
    print(f"Segment-aware optimization for target_y = {target_y:+.2f}")
    print(f"{'='*70}")
    print(f"Evaluation Ys: {eval_ys}")
    print(f"Left neighbor: {left_anchor_y}")
    print(f"Right neighbor: {right_anchor_y}")
    
    # Load references
    center_ref = load_center_reference()
    
    # Get neighbor references for smoothness constraint
    left_ref = None
    right_ref = None
    if left_anchor_y is not None:
        left_ref = next((a for a in base_bank["anchors"] if abs(a["target_y"] - left_anchor_y) < 1e-6), None)
    if right_anchor_y is not None:
        right_ref = next((a for a in base_bank["anchors"] if abs(a["target_y"] - right_anchor_y) < 1e-6), None)
    
    # Grid search
    gain_hit_range = [0.6, 0.8, 1.0, 1.2]
    gain_post_range = [0.6, 0.8, 1.0, 1.2]
    t_post_range = [0.18, 0.20, 0.22, 0.24]
    
    total_combinations = len(gain_hit_range) * len(gain_post_range) * len(t_post_range)
    print(f"\nGrid search: {total_combinations} parameter combinations", flush=True)
    
    best_score = -float("inf")
    best_params = None
    best_trajectory = None
    best_metrics = None
    
    combo_count = 0
    for gain_hit in gain_hit_range:
        for gain_post in gain_post_range:
            for t_post in t_post_range:
                combo_count += 1
                if combo_count % 10 == 0:
                    print(f"  Progress: {combo_count}/{total_combinations} combinations evaluated", flush=True)
                # Generate candidate trajectory
                center_q_hit = np.array(center_ref["q_hit"])
                center_q_post = np.array(center_ref["q_post"])
                
                # Use direction from center to target (simplified)
                # In reality, should use IK or physical parameters
                if left_ref is not None:
                    dir_q_hit = np.array(left_ref["q_hit"])
                    dir_q_post = np.array(left_ref["q_post"])
                elif right_ref is not None:
                    dir_q_hit = np.array(right_ref["q_hit"])
                    dir_q_post = np.array(right_ref["q_post"])
                else:
                    # Fallback: use center
                    dir_q_hit = center_q_hit
                    dir_q_post = center_q_post
                
                candidate_q_hit = center_q_hit + gain_hit * (dir_q_hit - center_q_hit)
                candidate_q_post = center_q_post + gain_post * (dir_q_post - center_q_post)
                
                candidate_traj = {
                    "q_pre": center_ref["q_pre"],
                    "q_hit": candidate_q_hit.tolist(),
                    "q_post": candidate_q_post.tolist(),
                    "t_hit": center_ref["parameters"]["t_hit"],
                    "t_post": t_post,
                }
                
                # Evaluate across segment
                metrics = evaluate_candidate_segment(candidate_traj, eval_ys, base_bank, num_episodes_per_y=15, num_envs=8)
                
                # Compute smoothness penalty
                smoothness = compute_trajectory_smoothness(candidate_traj, left_ref, right_ref)
                
                # Score: worst Hit@20 (primary), mean_error (secondary), smoothness (tertiary)
                # Higher is better
                score = (
                    metrics["worst_hit_20"] * 1000 -
                    metrics["p90_error"] * 100 -
                    smoothness * SMOOTHNESS_WEIGHT
                )
                
                if score > best_score:
                    best_score = score
                    best_params = {"gain_hit": gain_hit, "gain_post": gain_post, "t_post": t_post}
                    best_trajectory = candidate_traj
                    best_metrics = metrics
                    best_smoothness = smoothness
    
    print(f"\nBest parameters: {best_params}")
    print(f"Best segment metrics:")
    print(f"  Worst Hit@20cm: {best_metrics['worst_hit_20']:.1%}")
    print(f"  Mean legal: {best_metrics['mean_legal']:.1%}")
    print(f"  Mean landed: {best_metrics['mean_landed']:.1%}")
    print(f"  Mean error: {best_metrics['mean_error']:.4f}m")
    print(f"  P90 error: {best_metrics['p90_error']:.4f}m")
    print(f"  Smoothness penalty: {best_smoothness:.4f}")
    
    # Quality gate: check hard constraints on worst-case metrics
    passes_constraints = (
        best_metrics["mean_legal"] >= HARD_CONSTRAINTS["legal_serve_rate"] and
        best_metrics["mean_landed"] >= HARD_CONSTRAINTS["landed_rate"] and
        best_metrics["worst_hit_20"] >= HARD_CONSTRAINTS["hit_20cm_rate"] and
        best_metrics["mean_error"] <= HARD_CONSTRAINTS["mean_error"]
    )
    
    if not passes_constraints:
        print(f"\n✗ REJECTED: Best candidate does not pass hard constraints")
        print(f"  Required: legal≥{HARD_CONSTRAINTS['legal_serve_rate']:.0%}, "
              f"landed≥{HARD_CONSTRAINTS['landed_rate']:.0%}, "
              f"worst_hit@20≥{HARD_CONSTRAINTS['hit_20cm_rate']:.0%}, "
              f"mean_error≤{HARD_CONSTRAINTS['mean_error']:.2f}m")
        return None
    
    print(f"✓ PASSED: Meets all hard constraints")
    
    return {
        "target_y": target_y,
        "target_x": 2.47,
        "q_pre": best_trajectory["q_pre"],
        "q_hit": best_trajectory["q_hit"],
        "q_post": best_trajectory["q_post"],
        "t_hit": best_trajectory["t_hit"],
        "t_post": best_trajectory["t_post"],
        "source": f"P8a segment-optimized anchor at y={target_y:+.2f}",
        "optimization_params": best_params,
        "optimization_metrics": best_metrics,
        "smoothness_penalty": best_smoothness,
        "eval_segment": eval_ys,
    }


def main():
    target_y = float(sys.argv[1]) if len(sys.argv) > 1 else -0.20
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(f"artifacts/drop_serve/p8/candidates/target_reference_bank_segment_{target_y:+.2f}.json")
    
    print("="*70)
    print("Segment-Aware Anchor Optimization")
    print("="*70)
    
    # Load base bank
    base_bank = load_base_bank()
    print(f"\nLoaded base bank with {len(base_bank['anchors'])} anchors")
    
    # Optimize
    anchor = optimize_segment_anchor(target_y, base_bank)
    
    if anchor is None:
        print(f"\n✗ Optimization failed for y={target_y:+.2f}")
        sys.exit(1)
    
    # Create output bank
    output_bank = {
        "version": 2,
        "source": f"Base bank + segment-optimized anchor at y={target_y:+.2f}",
        "anchors": list(base_bank["anchors"]) + [anchor],
    }
    output_bank["anchors"].sort(key=lambda x: x["target_y"])
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output_bank, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"✓ Segment-optimized bank saved to: {output_path}")
    print(f"Total anchors: {len(output_bank['anchors'])}")
    print(f"Anchor Y values: {[a['target_y'] for a in output_bank['anchors']]}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
