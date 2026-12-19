#!/usr/bin/env python3
"""Search P7-left IK references under the actual reset perturbations."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, "scripts/debug")
sys.path.insert(0, "scripts/assets")
import optimize_reference_trajectory as evaluator
import sweep_p1_multi_target as p1


NORMAL_Y = (-0.03, 0.00, 0.03, 0.06, 0.09, 0.12)
SWING_Y = (-0.12, -0.09, -0.06, -0.03, 0.00, 0.03)
HIT_X = (-0.08, -0.06, -0.04, -0.02, 0.00)
T_HIT = 0.14
T_POST = 0.20
COARSE_EPISODES = 4
ROBUST_EPISODES_PER_SEED = 12
ROBUST_SEEDS = (0, 1, 2)
SHORTLIST_SIZE = 12
MAX_WORKERS = evaluator.MAX_WORKERS
_CTX = None


def init_worker():
    global _CTX
    _CTX = p1.setup_model_and_ids()


def make_reference(params):
    waypoints = p1.compute_ik_waypoints(_CTX, params)
    if waypoints is None:
        return None
    q_pre, q_hit, q_post = waypoints
    return {
        "release_time": p1.RELEASE_TIME,
        "q_pre": q_pre.tolist(),
        "q_hit": q_hit.tolist(),
        "q_post": q_post.tolist(),
        "parameters": {"t_hit": params["t_hit"], "t_post": params["t_post"]},
    }


def evaluate(job):
    params, seed, episodes = job
    trajectory = make_reference(params)
    if trajectory is None:
        return params, seed, None
    metrics = evaluator.evaluate_candidate(
        0, trajectory, seed=seed, num_eval_episodes=episodes, num_envs=4
    )
    return params, seed, metrics


def run_jobs(jobs, label):
    output = []
    print(f"{label}: {len(jobs)} runs on {MAX_WORKERS} workers", flush=True)
    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS, initializer=init_worker
    ) as pool:
        futures = [pool.submit(evaluate, job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            output.append(future.result())
            if count % 20 == 0 or count == len(jobs):
                print(f"  completed {count}/{len(jobs)}", flush=True)
    return output


def candidate_key(params):
    return tuple(params[key] for key in ("normal_y", "swing_y", "hit_x"))


def main():
    global _CTX
    candidates = []
    for normal_y in NORMAL_Y:
        for swing_y in SWING_Y:
            for hit_x in HIT_X:
                params = {
                    "normal_y": normal_y,
                    "normal_z": -0.92,
                    "hit_x": hit_x,
                    "swing_y": swing_y,
                    "t_hit": T_HIT,
                    "t_post": T_POST,
                }
                candidates.append(params)

    coarse = run_jobs(
        [(params, 0, COARSE_EPISODES) for params in candidates],
        "Coarse IK-reference screen",
    )
    ranked = []
    for params, _, metrics in coarse:
        if metrics is None or metrics["total_episodes"] == 0:
            continue
        entry = {**params, **metrics}
        entry["score"] = evaluator.objective_score(entry)
        ranked.append(entry)
    ranked.sort(key=lambda item: item["score"], reverse=True)
    shortlist = ranked[:SHORTLIST_SIZE]

    robust_jobs = []
    for candidate in shortlist:
        params = {key: candidate[key] for key in (
            "normal_y", "normal_z", "hit_x", "swing_y", "t_hit", "t_post"
        )}
        robust_jobs.extend(
            (params, seed, ROBUST_EPISODES_PER_SEED) for seed in ROBUST_SEEDS
        )
    robust = run_jobs(robust_jobs, "Robust finalist evaluation")
    grouped = {}
    for params, _, metrics in robust:
        if metrics is not None:
            grouped.setdefault(candidate_key(params), []).append(metrics)

    finalists = []
    for candidate in shortlist:
        params = {key: candidate[key] for key in (
            "normal_y", "normal_z", "hit_x", "swing_y", "t_hit", "t_post"
        )}
        seed_metrics = grouped.get(candidate_key(params), [])
        if not seed_metrics:
            continue
        metrics = evaluator.aggregate_seed_metrics(seed_metrics)
        entry = {**params, **metrics}
        entry["score"] = evaluator.objective_score(entry)
        entry["passes_constraints"] = evaluator.check_hard_constraints(entry)
        finalists.append(entry)

    finalists.sort(key=lambda item: item["score"], reverse=True)
    passing = [entry for entry in finalists if entry["passes_constraints"]]
    best = passing[0] if passing else finalists[0]
    best_params = {key: best[key] for key in (
        "normal_y", "normal_z", "hit_x", "swing_y", "t_hit", "t_post"
    )}

    _CTX = p1.setup_model_and_ids()
    reference = make_reference(best_params)
    result = {
        "target": "left",
        "target_xy": p1.TARGETS["left"].tolist(),
        "passed_screening": bool(passing),
        "best_params": best_params,
        "best_metrics": best,
        "reference": reference,
        "coarse_candidates": ranked,
        "robust_finalists": finalists,
    }
    output = Path("artifacts/drop_serve/p7/optimized_left_ik_reference.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print("Best robust IK reference:")
    print(json.dumps({"params": best_params, "metrics": best}, indent=2))
    print(f"Saved: {output}")
    return 0 if passing else 2


if __name__ == "__main__":
    raise SystemExit(main())
