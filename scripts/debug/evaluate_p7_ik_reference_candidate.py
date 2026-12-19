#!/usr/bin/env python3
"""Generate and formally validate a P1-IK reference candidate for P7."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, "scripts/assets")
import sweep_p1_multi_target as p1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--normal-y", type=float, required=True)
    parser.add_argument("--normal-z", type=float, default=-0.92)
    parser.add_argument("--swing-y", type=float, required=True)
    parser.add_argument("--hit-x", type=float, required=True)
    parser.add_argument("--t-hit", type=float, default=0.14)
    parser.add_argument("--t-post", type=float, default=0.20)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args()

    params = {
        "normal_y": args.normal_y,
        "normal_z": args.normal_z,
        "hit_x": args.hit_x,
        "swing_y": args.swing_y,
        "t_hit": args.t_hit,
        "t_post": args.t_post,
    }
    ctx = p1.setup_model_and_ids()
    q_pre, q_hit, q_post = p1.compute_ik_waypoints(ctx, params)
    reference = {
        "release_time": p1.RELEASE_TIME,
        "q_pre": q_pre.tolist(),
        "q_hit": q_hit.tolist(),
        "q_post": q_post.tolist(),
        "parameters": {"t_hit": params["t_hit"], "t_post": params["t_post"]},
    }
    output_dir = Path("artifacts/drop_serve/p7")
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = output_dir / f"{args.tag}_trajectory.json"
    trajectory_path.write_text(json.dumps(reference, indent=2))

    def evaluate(seed):
        command = [
            sys.executable,
            "scripts/debug/evaluate_p7_fixed_target.py",
            "left",
            str(seed),
            str(args.episodes),
            str(trajectory_path),
            args.tag,
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        result_path = Path(f"p7_eval_left_{args.tag}_seed{seed}.json")
        if result.returncode not in (0, 1) or not result_path.exists():
            raise RuntimeError(
                f"seed {seed} failed: {result.stderr}\n{result.stdout[-1500:]}"
            )
        return seed, json.loads(result_path.read_text())

    results = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(evaluate, seed) for seed in (0, 1, 2)]
        for future in as_completed(futures):
            seed, result = future.result()
            results[seed] = result
            metrics = result["metrics"]
            print(
                f"seed={seed}: legal={metrics['legal_serve_rate']:.1%}, "
                f"landed={metrics['landed_rate']:.1%}, "
                f"hit20={metrics['hit_20cm_rate']:.1%}, "
                f"mean={metrics['mean_error'] if metrics['mean_error'] is not None else 'N/A'}",
                flush=True,
            )

    all_passed = all(results[seed]["passed"] for seed in (0, 1, 2))
    aggregate = {
        "target": "left",
        "params": params,
        "reference_path": str(trajectory_path),
        "episodes_per_seed": args.episodes,
        "seeds": [0, 1, 2],
        "all_passed": all_passed,
        "results": results,
    }
    result_path = output_dir / f"{args.tag}_validation.json"
    result_path.write_text(json.dumps(aggregate, indent=2))
    print(f"Saved: {result_path}")
    print(f"All seeds passed: {all_passed}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
