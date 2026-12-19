#!/usr/bin/env python3
"""Narrow robust search around the feasible P7-left boundary."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, "scripts/debug")
import optimize_reference_trajectory as opt


GAIN_HIT = (1.05, 1.10, 1.15)
GAIN_POST = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
T_HIT = (0.135, 0.140, 0.145)
T_POST = (0.195, 0.200, 0.205, 0.210)
COARSE_EPISODES = 6
FINAL_EPISODES_PER_SEED = 12
FINAL_SEEDS = (0, 1, 2)
SHORTLIST_SIZE = 12


def evaluate(job):
    params, trajectory, seed, episodes = job
    metrics = opt.evaluate_candidate(
        0, trajectory, seed=seed, num_eval_episodes=episodes, num_envs=4
    )
    return params, metrics


def run_jobs(jobs, label):
    results = []
    print(f"{label}: {len(jobs)} evaluations", flush=True)
    with ProcessPoolExecutor(max_workers=opt.MAX_WORKERS) as executor:
        futures = [executor.submit(evaluate, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if index % 20 == 0 or index == len(jobs):
                print(f"  completed {index}/{len(jobs)}", flush=True)
    return results


def key(params):
    return tuple(params[name] for name in ("gain_hit", "gain_post", "t_hit", "t_post"))


def main():
    center = opt.load_center_reference()
    target = opt.load_target_reference(0)
    with open(
        "artifacts/drop_serve/scripted/p1_multi_target/target_reference_bank.json"
    ) as file:
        bank = json.load(file)
    target["_bank_construction"] = {
        "prior_gain": float(bank["construction"]["left_gain"])
    }

    candidates = []
    for gain_hit in GAIN_HIT:
        for gain_post in GAIN_POST:
            for t_hit in T_HIT:
                for t_post in T_POST:
                    if t_post <= t_hit:
                        continue
                    params = {
                        "gain_hit": gain_hit,
                        "gain_post": gain_post,
                        "t_hit": t_hit,
                        "t_post": t_post,
                    }
                    trajectory = opt.generate_candidate_trajectory(
                        center, target, gain_hit, gain_post, t_post, t_hit=t_hit
                    )
                    candidates.append((params, trajectory))

    coarse = run_jobs(
        [(params, trajectory, 0, COARSE_EPISODES) for params, trajectory in candidates],
        "Narrow coarse screen",
    )
    ranked = []
    for params, metrics in coarse:
        entry = {**params, **metrics}
        entry["score"] = opt.objective_score(entry)
        ranked.append(entry)
    ranked.sort(key=lambda item: item["score"], reverse=True)
    shortlist = ranked[:SHORTLIST_SIZE]
    trajectories = {key(params): trajectory for params, trajectory in candidates}

    final_jobs = []
    for candidate in shortlist:
        params = {name: candidate[name] for name in ("gain_hit", "gain_post", "t_hit", "t_post")}
        for seed in FINAL_SEEDS:
            final_jobs.append(
                (params, trajectories[key(params)], seed, FINAL_EPISODES_PER_SEED)
            )
    final_results = run_jobs(final_jobs, "Finalist validation")
    grouped = {}
    for params, metrics in final_results:
        grouped.setdefault(key(params), []).append(metrics)

    finalists = []
    for candidate in shortlist:
        params = {name: candidate[name] for name in ("gain_hit", "gain_post", "t_hit", "t_post")}
        metrics = opt.aggregate_seed_metrics(grouped[key(params)])
        entry = {**params, **metrics}
        entry["score"] = opt.objective_score(entry)
        entry["passes_constraints"] = opt.check_hard_constraints(entry)
        finalists.append(entry)
    finalists.sort(key=lambda item: item["score"], reverse=True)
    passing = [item for item in finalists if item["passes_constraints"]]
    best = passing[0] if passing else finalists[0]
    best_params = {name: best[name] for name in ("gain_hit", "gain_post", "t_hit", "t_post")}
    best_trajectory = opt.generate_candidate_trajectory(
        center, target, best["gain_hit"], best["gain_post"],
        best["t_post"], t_hit=best["t_hit"],
    )

    output = {
        "passed_screening": bool(passing),
        "best_params": best_params,
        "best_metrics": best,
        "trajectory": best_trajectory,
        "finalists": finalists,
        "coarse_candidates": ranked,
    }
    output_path = Path("artifacts/drop_serve/p7/refined_left_reference.json")
    output_path.write_text(json.dumps(output, indent=2))
    trajectory_path = Path("artifacts/drop_serve/p7/refined_left_trajectory.json")
    trajectory_path.write_text(json.dumps(best_trajectory, indent=2))

    print("\nBest refinement:")
    print(json.dumps({"params": best_params, "metrics": best}, indent=2))
    print(f"Saved: {output_path}")
    print(f"Trajectory: {trajectory_path}")
    return 0 if passing else 2


if __name__ == "__main__":
    raise SystemExit(main())
