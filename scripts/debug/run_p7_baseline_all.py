#!/usr/bin/env python3
"""Run P7 baseline evaluation for all three targets with 3 seeds each."""

import sys
import subprocess
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

TARGETS = ["left", "center", "right"]
SEEDS = [0, 1, 2]
NUM_EPISODES = 200
MAX_PARALLEL_EVALUATIONS = 3

def run_evaluation(target, seed):
    """Run evaluation for a specific target and seed."""
    cmd = [
        sys.executable, "scripts/debug/evaluate_p7_fixed_target.py",
        target, str(seed), str(NUM_EPISODES)
    ]
    print(f"\n{'='*70}")
    print(f"Running: {target} seed={seed}", flush=True)
    print(f"{'='*70}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)
    
    # Load result JSON
    result_file = f"p7_eval_{target}_seed{seed}.json"
    try:
        with open(result_file) as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f"ERROR loading result file: {e}")
        return None

def main():
    print("=" * 70)
    print("P7 Baseline Evaluation: 3 Targets × 3 Seeds")
    print("=" * 70)
    
    all_results = {}
    
    for target in TARGETS:
        all_results[target] = {}

    jobs = [(target, seed) for target in TARGETS for seed in SEEDS]
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_EVALUATIONS) as executor:
        futures = {
            executor.submit(run_evaluation, target, seed): (target, seed)
            for target, seed in jobs
        }
        for future in as_completed(futures):
            target, seed = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                print(f"ERROR: {target} seed={seed} failed: {exc}", flush=True)
                continue
            if result:
                all_results[target][seed] = result
                print(f"Completed: {target} seed={seed}", flush=True)
    
    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"\n{'Target':<10s} {'Seed':<6s} {'Legal':>8s} {'Landed':>8s} {'Hit@20':>8s} {'MeanErr':>10s} {'Pass':>6s}")
    print("-" * 60)
    
    for target in TARGETS:
        for seed in SEEDS:
            if seed in all_results[target]:
                r = all_results[target][seed]
                m = r["metrics"]
                print(f"{target:<10s} {seed:<6d} {m['legal_serve_rate']:>7.1%} {m['landed_rate']:>7.1%} {m['hit_20cm_rate']:>7.1%} {m['mean_error']:>9.4f}m {'✓' if r['passed'] else '✗':>6s}")
    
    # Check if all passed
    complete = all(
        seed in all_results[target]
        for target in TARGETS
        for seed in SEEDS
    )
    all_passed = complete and all(
        all_results[target][seed]["passed"]
        for target in TARGETS
        for seed in SEEDS
    )
    
    print("\n" + "=" * 70)
    if all_passed:
        print("✓ ALL TARGETS × SEEDS PASSED")
    else:
        print("✗ SOME TARGETS × SEEDS FAILED")
    print("=" * 70)
    
    # Save aggregate results
    with open("p7_baseline_3targets_3seeds.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAggregate results saved to: p7_baseline_3targets_3seeds.json")

if __name__ == "__main__":
    main()
