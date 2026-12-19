#!/usr/bin/env python3
"""Validate one candidate reference on all three seeds with fixed episodes."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


TARGET = "left"
SEEDS = (0, 1, 2)
EPISODES = 200
TAG = "refined"
REFERENCE = "artifacts/drop_serve/p7/refined_left_trajectory.json"
OUTPUT = Path("artifacts/drop_serve/p7/refined_left_validation.json")
SEARCH_RESULT = Path("artifacts/drop_serve/p7/refined_left_reference.json")


def run_seed(seed):
    output_file = Path(f"p7_eval_{TARGET}_{TAG}_seed{seed}.json")
    command = [
        sys.executable,
        "scripts/debug/evaluate_p7_fixed_target.py",
        TARGET,
        str(seed),
        str(EPISODES),
        REFERENCE,
        TAG,
    ]
    completed = subprocess.run(command, text=True, capture_output=True)
    if completed.returncode not in (0, 1):
        raise RuntimeError(
            f"seed {seed} evaluation failed ({completed.returncode}):\n"
            f"{completed.stderr}\n{completed.stdout[-2000:]}"
        )
    if not output_file.exists():
        raise RuntimeError(f"seed {seed} did not produce {output_file}")
    return seed, json.loads(output_file.read_text()), completed.stdout


def main():
    reference_path = Path(REFERENCE)
    search_result = json.loads(SEARCH_RESULT.read_text())
    reference_path.write_text(json.dumps(search_result["trajectory"], indent=2))

    results = {}
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(run_seed, seed) for seed in SEEDS]
        for future in as_completed(futures):
            seed, result, stdout = future.result()
            results[seed] = result
            metrics = result["metrics"]
            mean_error = metrics["mean_error"]
            mean_display = f"{mean_error:.4f}m" if mean_error is not None else "N/A"
            print(
                f"seed={seed}: legal={metrics['legal_serve_rate']:.1%}, "
                f"landed={metrics['landed_rate']:.1%}, "
                f"hit20={metrics['hit_20cm_rate']:.1%}, "
                f"mean={mean_display}, "
                f"passed={result['passed']}",
                flush=True,
            )

    complete = all(seed in results for seed in SEEDS)
    all_passed = complete and all(results[seed]["passed"] for seed in SEEDS)
    payload = {
        "target": TARGET,
        "reference": REFERENCE,
        "episodes_per_seed": EPISODES,
        "seeds": list(SEEDS),
        "all_passed": all_passed,
        "results": results,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2))
    print(f"aggregate={OUTPUT}")
    print(f"all seeds passed: {all_passed}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
