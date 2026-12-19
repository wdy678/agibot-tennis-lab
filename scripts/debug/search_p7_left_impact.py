#!/usr/bin/env python3
"""Tune left-target racket normal and strike timing for reach and net margin."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, "scripts/debug")
sys.path.insert(0, "scripts/assets")
import optimize_reference_trajectory as evaluator
import sweep_p1_multi_target as p1


NORMAL_Y = (0.03, 0.06, 0.09)
NORMAL_Z = (-0.90,)
SWING_Y = (-0.12, -0.10, -0.08, -0.06, -0.04, -0.02)
HIT_X = (-0.04, -0.02, 0.00, 0.02, 0.04)
T_HIT = (0.14,)
COARSE_EPISODES = 8
COARSE_SEEDS = (0, 1)
FINAL_EPISODES_PER_SEED = 20
FINAL_SEEDS = (0, 1, 2)
SHORTLIST_SIZE = 14
WORKERS = evaluator.MAX_WORKERS
_CTX = None


def init_worker():
    global _CTX
    _CTX = p1.setup_model_and_ids()


def evaluate(job):
    params, seed, episodes = job
    waypoints = p1.compute_ik_waypoints(_CTX, params)
    if waypoints is None:
        return params, seed, None
    trajectory = {
        "release_time": p1.RELEASE_TIME,
        "q_pre": waypoints[0].tolist(),
        "q_hit": waypoints[1].tolist(),
        "q_post": waypoints[2].tolist(),
        "parameters": {"t_hit": params["t_hit"], "t_post": params["t_post"]},
    }
    metrics = evaluator.evaluate_candidate(
        0, trajectory, seed=seed, num_eval_episodes=episodes, num_envs=4
    )
    return params, seed, metrics


def run_jobs(jobs, label):
    results = []
    print(f"{label}: {len(jobs)} evaluations, {WORKERS} workers", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=init_worker) as pool:
        futures = [pool.submit(evaluate, job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if count % 10 == 0 or count == len(futures):
                print(f"  completed {count}/{len(futures)}", flush=True)
    return results


def key(params):
    return (
        params["normal_y"],
        params["normal_z"],
        params["hit_x"],
        params["swing_y"],
        params["t_hit"],
        params["t_post"],
    )


def viability(metrics):
    mean_error = metrics["mean_error"]
    ratios = [
        metrics["legal_serve_rate"] / 0.90,
        metrics["landed_rate"] / 0.85,
        metrics["hit_20cm_rate"] / 0.60,
        0.18 / mean_error if mean_error and mean_error > 0 else 0.0,
    ]
    return min(ratios)


def main():
    params_list = []
    for normal_y in NORMAL_Y:
        for normal_z in NORMAL_Z:
            for swing_y in SWING_Y:
              for hit_x in HIT_X:
               for t_hit in T_HIT:
                params_list.append({
                    "normal_y": normal_y,
                    "normal_z": normal_z,
                    "hit_x": hit_x,
                    "swing_y": swing_y,
                    "t_hit": t_hit,
                    "t_post": 0.20,
                })

    coarse_jobs = [
        (params, seed, COARSE_EPISODES)
        for params in params_list for seed in COARSE_SEEDS
    ]
    coarse_results = run_jobs(coarse_jobs, "Impact/timing coarse screen")
    grouped = {}
    for params, _, metrics in coarse_results:
        if metrics is not None:
            grouped.setdefault(key(params), []).append(metrics)

    coarse = []
    for params in params_list:
        seed_metrics = grouped.get(key(params), [])
        if not seed_metrics:
            continue
        metrics = evaluator.aggregate_seed_metrics(seed_metrics)
        coarse.append({**params, **metrics, "viability": viability(metrics)})
    coarse.sort(key=lambda item: (item["viability"], evaluator.objective_score(item)), reverse=True)
    shortlist = coarse[:SHORTLIST_SIZE]

    final_jobs = []
    for candidate in shortlist:
        params = {name: candidate[name] for name in (
            "normal_y", "normal_z", "hit_x", "swing_y", "t_hit", "t_post"
        )}
        final_jobs.extend(
            (params, seed, FINAL_EPISODES_PER_SEED) for seed in FINAL_SEEDS
        )
    final_results = run_jobs(final_jobs, "Impact/timing finalist evaluation")
    final_grouped = {}
    for params, _, metrics in final_results:
        if metrics is not None:
            final_grouped.setdefault(key(params), []).append(metrics)

    finalists = []
    for candidate in shortlist:
        params = {name: candidate[name] for name in (
            "normal_y", "normal_z", "hit_x", "swing_y", "t_hit", "t_post"
        )}
        seed_metrics = final_grouped.get(key(params), [])
        if not seed_metrics:
            continue
        metrics = evaluator.aggregate_seed_metrics(seed_metrics)
        finalists.append({
            **params,
            **metrics,
            "viability": viability(metrics),
            "passes_constraints": evaluator.check_hard_constraints(metrics),
        })
    finalists.sort(key=lambda item: (item["passes_constraints"], item["viability"]), reverse=True)
    passing = [item for item in finalists if item["passes_constraints"]]
    best = passing[0] if passing else finalists[0]

    global _CTX
    _CTX = p1.setup_model_and_ids()
    best_params = {name: best[name] for name in (
        "normal_y", "normal_z", "hit_x", "swing_y", "t_hit", "t_post"
    )}
    waypoints = p1.compute_ik_waypoints(_CTX, best_params)
    reference = {
        "release_time": p1.RELEASE_TIME,
        "q_pre": waypoints[0].tolist(),
        "q_hit": waypoints[1].tolist(),
        "q_post": waypoints[2].tolist(),
        "parameters": {"t_hit": best_params["t_hit"], "t_post": best_params["t_post"]},
    }
    result = {
        "target": "left",
        "target_xy": p1.TARGETS["left"].tolist(),
        "passed_screening": bool(passing),
        "best_params": best_params,
        "best_metrics": best,
        "reference": reference,
        "coarse_candidates": coarse,
        "finalists": finalists,
    }
    out = Path("artifacts/drop_serve/p7/optimized_left_impact_reference.json")
    out.write_text(json.dumps(result, indent=2))
    print("Best impact/timing candidate:")
    print(json.dumps({"params": best_params, "metrics": best}, indent=2))
    print(f"Saved: {out}")
    out = Path("artifacts/drop_serve/p7/optimized_left_xy_reference.json")
    out.write_text(json.dumps(result, indent=2))
    print(f"Saved: {out}")
    return 0 if passing else 2


if __name__ == "__main__":
    raise SystemExit(main())
