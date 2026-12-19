#!/usr/bin/env python3
"""Optimize reference trajectory for left/right targets with parameter search.

Searches over gain_hit, gain_post, and t_post to find parameters that satisfy
hard constraints under default reset noise.

Usage:
    python scripts/debug/optimize_reference_trajectory.py [target] [output_file]
    
Example:
    python scripts/debug/optimize_reference_trajectory.py left optimized_left.json
"""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import numpy as np
import os
import torch
import tempfile
from pathlib import Path
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg, DISCRETE_TARGETS


TARGET_NAMES = {0: "left", 1: "center", 2: "right"}
TARGET_NAME_TO_IDX = {v: k for k, v in TARGET_NAMES.items()}

# Coarse-to-robust search: 100 cheap candidates, then 16 finalists.
GAIN_HIT_RANGE = np.array([0.50, 0.65, 0.80, 0.95, 1.10])
GAIN_POST_RANGE = np.array([0.50, 0.65, 0.80, 0.95, 1.10])
T_POST_RANGE = np.array([0.18, 0.20, 0.22, 0.24])
COARSE_EPISODES = 4
ROBUST_EPISODES_PER_SEED = 8
ROBUST_SEEDS = (0, 1, 2)
SHORTLIST_SIZE = 16
MAX_WORKERS = min(8, max(1, (os.cpu_count() or 1) // 4))

# Hard constraints
HARD_CONSTRAINTS = {
    "legal_serve_rate": 0.90,
    "landed_rate": 0.85,
    "hit_20cm_rate": 0.60,
    "mean_error": 0.18,
}

# Number of evaluation episodes per candidate and worker envs.
DEFAULT_NUM_EVAL_EPISODES = COARSE_EPISODES
DEFAULT_NUM_ENVS = 4


def load_center_reference():
    """Load center reference trajectory."""
    center_path = Path("/data/wdy/Projects/agibot_tennis_lab/artifacts/drop_serve/scripted/p1_multi_target/center_reference_config.json")
    with open(center_path) as f:
        return json.load(f)


def load_target_reference(target_idx):
    """Load target-specific reference trajectory from bank."""
    bank_path = Path("/data/wdy/Projects/agibot_tennis_lab/artifacts/drop_serve/scripted/p1_multi_target/target_reference_bank.json")
    with open(bank_path) as f:
        bank = json.load(f)
    target_name = TARGET_NAMES[target_idx]
    return bank["targets"][target_name]


def generate_candidate_trajectory(
    center_ref, target_ref, gain_hit, gain_post, t_post, t_hit=None,
):
    """Generate candidate trajectory using parameterization."""
    center_q_hit = np.array(center_ref["q_hit"])
    center_q_post = np.array(center_ref["q_post"])
    # The bank already contains a previously scaled candidate.  Recover a
    # unit lateral direction so the search gains retain their stated meaning.
    construction = target_ref.get("_bank_construction", {})
    prior_gain = float(construction.get("prior_gain", 1.0))
    if abs(prior_gain) < 1e-8:
        prior_gain = 1.0
    target_q_hit = center_q_hit + (np.array(target_ref["q_hit"]) - center_q_hit) / prior_gain
    target_q_post = center_q_post + (np.array(target_ref["q_post"]) - center_q_post) / prior_gain
    
    # Parameterized trajectory
    candidate_q_hit = center_q_hit + gain_hit * (target_q_hit - center_q_hit)
    candidate_q_post = center_q_post + gain_post * (target_q_post - center_q_post)
    
    if t_hit is None:
        t_hit = center_ref["parameters"]["t_hit"]
    return {
        "q_pre": center_ref["q_pre"],  # Keep q_pre from center
        "q_hit": candidate_q_hit.tolist(),
        "q_post": candidate_q_post.tolist(),
        "parameters": {
            "t_hit": float(t_hit),
            "t_post": t_post,
        },
        "release_time": center_ref.get("release_time", 0.65),
    }


def evaluate_candidate(
    target_idx, candidate_traj, seed=0,
    num_eval_episodes=DEFAULT_NUM_EVAL_EPISODES, num_envs=DEFAULT_NUM_ENVS,
):
    """Evaluate a candidate trajectory under the P7 reset perturbations."""
    target_xy = DISCRETE_TARGETS[target_idx]
    
    # Write candidate to temporary file
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json",
        prefix=f"p7_candidate_{target_idx}_{seed}_", delete=False,
    ) as f:
        json.dump(candidate_traj, f)
        temp_file = f.name
    
    # Create config
    cfg = DropServeEnvCfg(num_envs=num_envs)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 4
    cfg.target_mode = "fixed"
    cfg.fixed_target = (float(target_xy[0]), float(target_xy[1]))
    cfg.terminate_on_contact = False
    cfg.terminate_on_first_far_bounce = True
    cfg.use_target_reference_bank = False  # Use single reference file
    cfg.reference_trajectory_path = temp_file
    cfg.perturb_joint_init = 0.01
    cfg.perturb_ball_pos = 0.005
    cfg.perturb_release_time = 0.010
    
    # Set seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    vec_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    
    # Run evaluation
    total_episodes = 0
    legal_serve_count = 0
    landed_count = 0
    landing_errors = []
    
    obs = vec_env.get_observations()
    step_count = 0
    max_steps = 500 * num_eval_episodes // num_envs + 50
    
    while total_episodes < num_eval_episodes and step_count < max_steps:
        actions = torch.zeros(num_envs, vec_env.num_actions)
        obs, rewards, dones, extras = vec_env.step(actions)
        step_count += 1
        
        for episode in extras.get("episodes", []):
            total_episodes += 1
            if episode.get("legal_serve", False):
                legal_serve_count += 1
            if episode["landed"]:
                landed_count += 1
            if episode["landing_error"] is not None:
                landing_errors.append(episode["landing_error"])
            
            if total_episodes >= num_eval_episodes:
                break
        
        if total_episodes >= num_eval_episodes:
            break
    
    vec_env.close()
    
    # Clean up temp file
    Path(temp_file).unlink(missing_ok=True)
    
    # Compute metrics
    legal_rate = legal_serve_count / total_episodes if total_episodes > 0 else 0.0
    landed_rate = landed_count / total_episodes if total_episodes > 0 else 0.0
    errors_arr = np.array(landing_errors) if landing_errors else np.array([])
    hit_20cm_rate = float(np.sum(errors_arr < 0.20)) / total_episodes if total_episodes > 0 and len(errors_arr) > 0 else 0.0
    mean_error = float(np.mean(errors_arr)) if len(errors_arr) > 0 else float("nan")
    
    return {
        "legal_serve_rate": legal_rate,
        "landed_rate": landed_rate,
        "hit_20cm_rate": hit_20cm_rate,
        "mean_error": mean_error,
        "total_episodes": total_episodes,
    }


def check_hard_constraints(metrics):
    """Check if metrics satisfy hard constraints."""
    return (
        metrics["legal_serve_rate"] >= HARD_CONSTRAINTS["legal_serve_rate"]
        and metrics["landed_rate"] >= HARD_CONSTRAINTS["landed_rate"]
        and metrics["hit_20cm_rate"] >= HARD_CONSTRAINTS["hit_20cm_rate"]
        and np.isfinite(metrics["mean_error"])
        and metrics["mean_error"] <= HARD_CONSTRAINTS["mean_error"]
    )


def objective_score(metrics):
    """Compute objective score (higher is better).
    
    Priority order:
    1. legal_serve_rate
    2. landed_rate
    3. hit_20cm_rate
    4. -mean_error (negative because lower is better)
    """
    score = (
        metrics["legal_serve_rate"] * 1000
        + metrics["landed_rate"] * 100
        + metrics["hit_20cm_rate"] * 10
        + (1.0 - min(metrics["mean_error"], 1.0)) if not np.isnan(metrics["mean_error"]) else 0.0
    )
    return score


def aggregate_seed_metrics(seed_metrics):
    """Pool counts across seeds; missing landings never count as hits."""
    total = sum(m["total_episodes"] for m in seed_metrics)
    landed = sum(round(m["landed_rate"] * m["total_episodes"]) for m in seed_metrics)
    legal = sum(round(m["legal_serve_rate"] * m["total_episodes"]) for m in seed_metrics)
    hits = sum(round(m["hit_20cm_rate"] * m["total_episodes"]) for m in seed_metrics)
    landed_errors = [
        (m["mean_error"], round(m["landed_rate"] * m["total_episodes"]))
        for m in seed_metrics
        if np.isfinite(m["mean_error"])
    ]
    error_weight = sum(weight for _, weight in landed_errors)
    mean_error = (
        sum(error * weight for error, weight in landed_errors) / error_weight
        if error_weight else float("nan")
    )
    return {
        "legal_serve_rate": legal / total if total else 0.0,
        "landed_rate": landed / total if total else 0.0,
        "hit_20cm_rate": hits / total if total else 0.0,
        "mean_error": mean_error,
        "total_episodes": total,
        "seed_metrics": seed_metrics,
    }


def _candidate_key(params):
    return (
        float(params["gain_hit"]),
        float(params["gain_post"]),
        float(params["t_post"]),
    )


def _evaluate_job(job):
    """ProcessPool entry point; each worker owns its own MuJoCo threads."""
    target_idx, candidate_traj, params, seed, episodes = job
    metrics = evaluate_candidate(
        target_idx,
        candidate_traj,
        seed=seed,
        num_eval_episodes=episodes,
        num_envs=DEFAULT_NUM_ENVS,
    )
    return params, seed, metrics


def _run_jobs(jobs, label):
    results = []
    total = len(jobs)
    print(f"\n{label}: {total} evaluations, {MAX_WORKERS} workers", flush=True)
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(_evaluate_job, job) for job in jobs]
        for completed, future in enumerate(as_completed(futures), start=1):
            results.append(future.result())
            if completed % 10 == 0 or completed == total:
                print(f"  completed {completed}/{total}", flush=True)
    return results


def optimize_target(target_name):
    """Run parameter search for a specific target."""
    target_idx = TARGET_NAME_TO_IDX[target_name]
    
    print("=" * 70)
    print(f"Optimizing reference trajectory for: {target_name.upper()}")
    print("=" * 70)
    
    # Load references
    center_ref = load_center_reference()
    target_ref = load_target_reference(target_idx)
    with open(Path("/data/wdy/Projects/agibot_tennis_lab/artifacts/drop_serve/scripted/p1_multi_target/target_reference_bank.json")) as f:
        bank_cfg = json.load(f)
    prior_gain = float(bank_cfg.get("construction", {}).get(f"{target_name}_gain", 1.0))
    target_ref["_bank_construction"] = {"prior_gain": prior_gain}
    
    print(f"\nCenter q_hit: {[f'{x:.4f}' for x in center_ref['q_hit']]}")
    print(f"Target q_hit: {[f'{x:.4f}' for x in target_ref['q_hit']]}")
    print(f"\nSearch grid:")
    print(f"  gain_hit: {GAIN_HIT_RANGE}")
    print(f"  gain_post: {GAIN_POST_RANGE}")
    print(f"  t_post: {T_POST_RANGE}")
    print(f"  Total candidates: {len(GAIN_HIT_RANGE) * len(GAIN_POST_RANGE) * len(T_POST_RANGE)}")
    
    candidates = []
    for gain_hit in GAIN_HIT_RANGE:
        for gain_post in GAIN_POST_RANGE:
            for t_post in T_POST_RANGE:
                params = {
                    "gain_hit": float(gain_hit),
                    "gain_post": float(gain_post),
                    "t_post": float(t_post),
                }
                trajectory = generate_candidate_trajectory(
                    center_ref, target_ref, gain_hit, gain_post, t_post
                )
                candidates.append((params, trajectory))

    coarse_jobs = [
        (target_idx, trajectory, params, 0, COARSE_EPISODES)
        for params, trajectory in candidates
    ]
    coarse_results = _run_jobs(coarse_jobs, "Coarse screen")
    coarse_candidates = []
    for params, _, metrics in coarse_results:
        entry = {**params, **metrics}
        entry["score"] = objective_score(entry)
        entry["passes_constraints"] = check_hard_constraints(entry)
        coarse_candidates.append(entry)
    coarse_candidates.sort(key=lambda item: item["score"], reverse=True)
    shortlist = coarse_candidates[:SHORTLIST_SIZE]
    trajectory_by_key = {_candidate_key(params): traj for params, traj in candidates}

    robust_jobs = []
    for candidate in shortlist:
        params = {key: candidate[key] for key in ("gain_hit", "gain_post", "t_post")}
        trajectory = trajectory_by_key[_candidate_key(params)]
        for seed in ROBUST_SEEDS:
            robust_jobs.append(
                (target_idx, trajectory, params, seed, ROBUST_EPISODES_PER_SEED)
            )
    robust_results = _run_jobs(robust_jobs, "Robust finalist evaluation")
    per_candidate = {}
    for params, _, metrics in robust_results:
        per_candidate.setdefault(_candidate_key(params), []).append(metrics)

    all_candidates = []
    for candidate in shortlist:
        params = {key: candidate[key] for key in ("gain_hit", "gain_post", "t_post")}
        metrics = aggregate_seed_metrics(per_candidate[_candidate_key(params)])
        entry = {**params, **metrics}
        entry["score"] = objective_score(entry)
        entry["passes_constraints"] = check_hard_constraints(entry)
        all_candidates.append(entry)
    all_candidates.sort(key=lambda item: item["score"], reverse=True)
    passing = [candidate for candidate in all_candidates if candidate["passes_constraints"]]
    best_metrics = passing[0] if passing else all_candidates[0]
    best_params = {key: best_metrics[key] for key in ("gain_hit", "gain_post", "t_post")}
    
    # Print results
    print(f"\n{'='*70}")
    print("OPTIMIZATION RESULTS")
    print(f"{'='*70}")
    
    if not passing:
        print("\n✗ No candidate satisfied all hard constraints!")
        print("\nTop 5 candidates by score:")
        sorted_candidates = sorted(all_candidates, key=lambda x: -x["score"])
        for i, c in enumerate(sorted_candidates[:5]):
            print(f"  {i+1}. gain_hit={c['gain_hit']:.2f}, gain_post={c['gain_post']:.2f}, t_post={c['t_post']:.3f}")
            print(f"     legal={c['legal_serve_rate']:.1%}, landed={c['landed_rate']:.1%}, hit@20={c['hit_20cm_rate']:.1%}, mean_err={c['mean_error']:.4f}m")
        print("\nReturning the best robust candidate for extended validation.")
    else:
        print(f"\n✓ Found {len(passing)} candidates satisfying constraints")
        print(f"\nBest parameters:")
        print(f"  gain_hit: {best_params['gain_hit']:.2f}")
        print(f"  gain_post: {best_params['gain_post']:.2f}")
        print(f"  t_post: {best_params['t_post']:.3f}")
        print(f"\nBest metrics:")
        print(f"  legal_serve_rate: {best_metrics['legal_serve_rate']:.1%}")
        print(f"  landed_rate: {best_metrics['landed_rate']:.1%}")
        print(f"  hit_20cm_rate: {best_metrics['hit_20cm_rate']:.1%}")
        print(f"  mean_error: {best_metrics['mean_error']:.4f}m")
        
    final_traj = generate_candidate_trajectory(
        center_ref, target_ref, best_params["gain_hit"],
        best_params["gain_post"], best_params["t_post"],
    )
    return {
        "target": target_name,
        "target_idx": target_idx,
        "best_params": best_params,
        "best_metrics": best_metrics,
        "passed_screening": bool(passing),
        "trajectory": final_traj,
        "coarse_candidates": coarse_candidates,
        "robust_candidates": all_candidates,
    }


def main():
    target_name = sys.argv[1] if len(sys.argv) > 1 else "left"
    output_file = sys.argv[2] if len(sys.argv) > 2 else f"optimized_{target_name}_reference.json"
    
    if target_name not in TARGET_NAME_TO_IDX:
        print(f"ERROR: Invalid target '{target_name}'. Must be one of: {list(TARGET_NAME_TO_IDX.keys())}")
        sys.exit(1)
    
    result = optimize_target(target_name)
    
    # Save result
    with open(output_file, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n✓ Optimization result saved to: {output_file}")
    
    sys.exit(0 if result["passed_screening"] else 2)


if __name__ == "__main__":
    main()
