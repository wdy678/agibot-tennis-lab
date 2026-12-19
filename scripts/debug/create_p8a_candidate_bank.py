#!/usr/bin/env python3
"""Create P8a candidate bank with additional anchors.

This script creates a version 2 candidate bank starting from the P7 bank,
then optimizes reference trajectories for 4 new anchor positions.

Usage:
    python scripts/debug/create_p8a_candidate_bank.py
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


# New anchors to optimize
NEW_ANCHORS_Y = [-0.55, -0.30, -0.20, 0.55]

# Output paths
P7_BANK_PATH = Path("artifacts/drop_serve/scripted/p1_multi_target/target_reference_bank.json")
CANDIDATE_BANK_PATH = Path("artifacts/drop_serve/p8/candidates/target_reference_bank_v2.json")


def load_p7_bank():
    """Load P7 bank and convert to v2 format."""
    with open(P7_BANK_PATH) as f:
        p7_bank = json.load(f)
    
    v2_bank = {
        "version": 2,
        "source": "P7 bank + P8a candidate anchors",
        "anchors": [],
    }
    
    # Add existing anchors (left, center, right)
    for target_name in ["left", "center", "right"]:
        target_cfg = p7_bank["targets"][target_name]
        anchor = {
            "target_y": float(target_cfg["target_xy"][1]),
            "target_x": float(target_cfg["target_xy"][0]),
            "q_pre": target_cfg["q_pre"],
            "q_hit": target_cfg["q_hit"],
            "q_post": target_cfg["q_post"],
            "t_hit": float(target_cfg["t_hit"]),
            "t_post": float(target_cfg["t_post"]),
            "source": f"P7 {target_name} anchor",
        }
        v2_bank["anchors"].append(anchor)
    
    return v2_bank


def optimize_anchor(target_y: float, num_episodes: int = 40, num_envs: int = 8) -> dict:
    """Optimize reference trajectory for a given target_y.
    
    Uses a simple grid search over gain_hit, gain_post, t_post parameters.
    """
    print(f"\n{'='*70}")
    print(f"Optimizing anchor at target_y = {target_y:+.2f}")
    print(f"{'='*70}")
    
    # Load center reference as base
    center_ref_path = Path("artifacts/drop_serve/scripted/p1_multi_target/center_reference_config.json")
    with open(center_ref_path) as f:
        center_ref = json.load(f)
    
    # Load P7 bank to get left/right references for direction
    with open(P7_BANK_PATH) as f:
        p7_bank = json.load(f)
    
    # Determine direction based on target_y sign
    if target_y < 0:
        # Use left reference as direction
        dir_ref = p7_bank["targets"]["left"]
    else:
        # Use right reference as direction
        dir_ref = p7_bank["targets"]["right"]
    
    center_q_hit = np.array(center_ref["q_hit"])
    center_q_post = np.array(center_ref["q_post"])
    dir_q_hit = np.array(dir_ref["q_hit"])
    dir_q_post = np.array(dir_ref["q_post"])
    
    # Compute unit direction
    dir_hit_unit = (dir_q_hit - center_q_hit) / (np.linalg.norm(dir_q_hit - center_q_hit) + 1e-8)
    dir_post_unit = (dir_q_post - center_q_post) / (np.linalg.norm(dir_q_post - center_q_post) + 1e-8)
    
    # Grid search
    gain_hit_range = [0.6, 0.8, 1.0, 1.2]
    gain_post_range = [0.6, 0.8, 1.0, 1.2]
    t_post_range = [0.18, 0.20, 0.22, 0.24]
    
    best_score = -float("inf")
    best_params = None
    best_trajectory = None
    
    for gain_hit in gain_hit_range:
        for gain_post in gain_post_range:
            for t_post in t_post_range:
                    # Generate candidate trajectory
                    candidate_q_hit = center_q_hit + gain_hit * (dir_q_hit - center_q_hit)
                    candidate_q_post = center_q_post + gain_post * (dir_q_post - center_q_post)
                    
                    candidate_traj = {
                        "q_pre": center_ref["q_pre"],
                        "q_hit": candidate_q_hit.tolist(),
                        "q_post": candidate_q_post.tolist(),
                        "t_hit": center_ref["parameters"]["t_hit"],
                        "t_post": t_post,
                    }
                    
                    # Evaluate candidate
                    metrics = evaluate_candidate(target_y, candidate_traj, num_episodes, num_envs)
                    
                    # Score: prioritize legal > landed > hit@20cm > mean_error
                    score = (
                        metrics["legal_serve_rate"] * 1000 +
                        metrics["landed_rate"] * 500 +
                        metrics["hit_20cm_rate"] * 200 -
                        metrics["mean_error"] * 100
                    )
                    
                    if score > best_score:
                        best_score = score
                        best_params = {"gain_hit": gain_hit, "gain_post": gain_post, "t_post": t_post}
                        best_trajectory = candidate_traj
                        best_metrics = metrics
    
    print(f"\nBest parameters: {best_params}")
    print(f"Best metrics: legal={best_metrics['legal_serve_rate']:.1%}, "
          f"landed={best_metrics['landed_rate']:.1%}, "
          f"hit@20cm={best_metrics['hit_20cm_rate']:.1%}, "
          f"mean_error={best_metrics['mean_error']:.4f}m")
    
    # Quality gate: check hard constraints
    HARD_CONSTRAINTS = {
        "legal_serve_rate": 0.90,
        "landed_rate": 0.85,
        "hit_20cm_rate": 0.60,
        "mean_error": 0.18,
    }
    
    passes_constraints = (
        best_metrics["legal_serve_rate"] >= HARD_CONSTRAINTS["legal_serve_rate"] and
        best_metrics["landed_rate"] >= HARD_CONSTRAINTS["landed_rate"] and
        best_metrics["hit_20cm_rate"] >= HARD_CONSTRAINTS["hit_20cm_rate"] and
        best_metrics["mean_error"] <= HARD_CONSTRAINTS["mean_error"]
    )
    
    if not passes_constraints:
        print(f"\n✗ REJECTED: Best candidate does not pass hard constraints")
        print(f"  Required: legal≥{HARD_CONSTRAINTS['legal_serve_rate']:.0%}, "
              f"landed≥{HARD_CONSTRAINTS['landed_rate']:.0%}, "
              f"hit@20cm≥{HARD_CONSTRAINTS['hit_20cm_rate']:.0%}, "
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
        "source": f"P8a optimized anchor at y={target_y:+.2f}",
        "optimization_params": best_params,
        "optimization_metrics": best_metrics,
    }


def evaluate_candidate(target_y: float, trajectory: dict, num_episodes: int, num_envs: int) -> dict:
    """Evaluate a candidate trajectory with a temporary bank."""
    # Load P7 bank to include existing anchors
    with open(P7_BANK_PATH) as f:
        p7_bank = json.load(f)
    
    # Create temporary bank file with P7 anchors + candidate
    temp_bank_path = Path("/tmp/p8a_temp_bank.json")
    temp_bank = {
        "version": 2,
        "anchors": [],
    }
    
    # Add existing P7 anchors
    for target_name in ["left", "center", "right"]:
        target_cfg = p7_bank["targets"][target_name]
        temp_bank["anchors"].append({
            "target_y": float(target_cfg["target_xy"][1]),
            "target_x": float(target_cfg["target_xy"][0]),
            "q_pre": target_cfg["q_pre"],
            "q_hit": target_cfg["q_hit"],
            "q_post": target_cfg["q_post"],
            "t_hit": float(target_cfg["t_hit"]),
            "t_post": float(target_cfg["t_post"]),
        })
    
    # Add candidate anchor
    temp_bank["anchors"].append({
        "target_y": target_y,
        "target_x": 2.47,
        "q_pre": trajectory["q_pre"],
        "q_hit": trajectory["q_hit"],
        "q_post": trajectory["q_post"],
        "t_hit": trajectory["t_hit"],
        "t_post": trajectory["t_post"],
    })
    
    # Sort by Y
    temp_bank["anchors"].sort(key=lambda x: x["target_y"])
    
    with open(temp_bank_path, "w") as f:
        json.dump(temp_bank, f)
    
    # Create environment
    cfg = DropServeEnvCfg(num_envs=num_envs)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 4
    cfg.target_mode = "fixed"
    cfg.fixed_target = (2.47, target_y)
    cfg.fixed_target_idx = None
    cfg.terminate_on_contact = False
    cfg.terminate_on_first_far_bounce = True
    cfg.use_target_reference_bank = True
    cfg.target_reference_bank_path = str(temp_bank_path)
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
    temp_bank_path.unlink()
    
    return {
        "contact_rate": contact_count / total_episodes if total_episodes > 0 else 0.0,
        "legal_serve_rate": legal_count / total_episodes if total_episodes > 0 else 0.0,
        "landed_rate": landed_count / total_episodes if total_episodes > 0 else 0.0,
        "hit_20cm_rate": hit_20cm_count / total_episodes if total_episodes > 0 else 0.0,
        "mean_error": np.mean(landing_errors) if landing_errors else float("nan"),
        "total_episodes": total_episodes,
    }


def main():
    print("="*70)
    print("P8a Candidate Bank Creation")
    print("="*70)
    
    # Create output directory
    CANDIDATE_BANK_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    # Load P7 bank
    print("\nLoading P7 bank...")
    v2_bank = load_p7_bank()
    print(f"Loaded {len(v2_bank['anchors'])} existing anchors")
    
    # Optimize new anchors
    for target_y in NEW_ANCHORS_Y:
        anchor = optimize_anchor(target_y, num_episodes=40, num_envs=8)
        if anchor is not None:
            v2_bank["anchors"].append(anchor)
            print(f"✓ Added anchor at y={target_y:+.2f}")
        else:
            print(f"✗ Skipped anchor at y={target_y:+.2f} (failed constraints)")
    
    # Sort anchors by Y
    v2_bank["anchors"].sort(key=lambda x: x["target_y"])
    
    # Save candidate bank
    with open(CANDIDATE_BANK_PATH, "w") as f:
        json.dump(v2_bank, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"Candidate bank saved to: {CANDIDATE_BANK_PATH}")
    print(f"Total anchors: {len(v2_bank['anchors'])}")
    print(f"Anchor Y values: {[a['target_y'] for a in v2_bank['anchors']]}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
