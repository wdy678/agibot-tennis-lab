#!/usr/bin/env python3
"""Run the approved stage-0 baseline in independent seed processes.

The evaluator itself is deliberately invoked once per seed.  This keeps the
formal multi-seed protocol honest for ThreadedVecEnv, and leaves an auditable
raw result for every seed before the pooled summary is generated.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
EVALUATOR = ROOT / "scripts/mujoco_rl/center_residual_baseline.py"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))
from scripts.mujoco_rl.center_residual_baseline import (  # noqa: E402
    ACCEPTANCE,
    _check,
    _summarize_episodes,
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run_one(seed: int, episodes: int, num_envs: int, run_dir: Path) -> tuple[dict, str]:
    seed_dir = run_dir / "seeds"
    seed_dir.mkdir(parents=True, exist_ok=True)
    output = seed_dir / f"seed{seed}.json"
    log_path = seed_dir / f"seed{seed}.log"
    cmd = [
        sys.executable,
        str(EVALUATOR),
        "--episodes", str(episodes),
        "--seeds", str(seed),
        "--num-envs", str(num_envs),
        "--output", str(output),
    ]
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.time() - started
    if proc.returncode != 0:
        raise RuntimeError(f"seed {seed} failed with exit code {proc.returncode}; see {log_path}")
    data = json.loads(output.read_text())
    # The evaluator writes the raw records under this stable key.  Refuse to
    # continue if an older evaluator silently omits them.
    records = data.get("episodes")
    if records is None:
        records = data.get("episodes_by_seed", {}).get(f"seed{seed}")
    if not isinstance(records, list) or len(records) != episodes:
        raise RuntimeError(
            f"seed {seed} raw coverage is invalid: expected {episodes}, "
            f"got {None if records is None else len(records)}"
        )
    return {"seed": seed, "data": data, "elapsed_s": elapsed}, log_path.read_text()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--output-root", default="artifacts/drop_serve/ppo_stage0/formal")
    args = ap.parse_args()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        raise SystemExit("--seeds must contain at least one unique integer")

    run_id = args.run_id or dt.datetime.now().strftime("%Y%m%d-%H%M_EXP-20261116-002_stage0")
    run_dir = ROOT / args.output_root / run_id
    if run_dir.exists():
        raise SystemExit(f"refusing to overwrite existing run directory: {run_dir}")
    run_dir.mkdir(parents=True)

    input_files = [
        Path(__file__).resolve(),
        EVALUATOR,
        ROOT / "docs/research_agent/contracts/EXP-20261116-002-center-zero-residual-baseline.md",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py",
        ROOT / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_physical_grasp_scene.xml",
        ROOT / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_body.xml",
        ROOT / "deploy/src/models/bin/cfg/model_omnihand/pingpong_ball_toss.xml",
        ROOT / "deploy/src/models/bin/cfg/model/pingpong_table.xml",
        ROOT / "artifacts/drop_serve/physical_grasp/center_reference_natural_arm_swingy_n00358_hitx_n00545.json",
    ]
    manifest = {
        "contract": "EXP-20261116-002",
        "run_id": run_id,
        "status": "running",
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": " ".join([sys.executable, str(Path(__file__))] + sys.argv[1:]),
        "cwd": str(ROOT),
        "python": sys.executable,
        "git_available": False,
        "seeds": seeds,
        "episodes_per_seed": args.episodes,
        "num_envs": args.num_envs,
        "frozen_protocol": {
            "target_xy": [2.47, 0.0],
            "swing_speed_ff_gain": -2.0,
            "swing_speed_ff_nominal": 0.45,
            "release_speed_ff_gain": 0.0,
            "residual_action": "zero",
            "reset_noise": {
                "root_pos_range": 0.0,
                "root_rot_range": 0.0,
                "root_vel_range": 0.01,
                "joint_pos_range": 0.005,
                "joint_vel_range": 0.01,
            },
            "extra_perturbations": "none",
            "hit_denominator": "all_complete_episodes",
            "landing_stats_subset": "valid_landing_episodes_with_coverage",
        },
        "input_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in input_files},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    all_records = []
    per_seed = {}
    try:
        for seed in seeds:
            result, _ = run_one(seed, args.episodes, args.num_envs, run_dir)
            data = result["data"]
            seed_key = f"seed{seed}"
            per_seed[seed_key] = data["per_seed"][seed_key]
            seed_records = data.get("episodes")
            if seed_records is None:
                seed_records = data["episodes_by_seed"][seed_key]
            for ep in seed_records:
                record = dict(ep)
                record["seed"] = seed
                all_records.append(record)
            manifest.setdefault("completed_seeds", []).append(seed)
            (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

        if len(all_records) != args.episodes * len(seeds):
            raise RuntimeError("formal raw episode coverage is incomplete")
        pooled = _summarize_episodes(all_records)
        pooled["seeds"] = len(seeds)
        pooled["episodes_per_seed"] = args.episodes
        pooled["complete_episode_coverage"] = len(all_records) / (args.episodes * len(seeds))
        pooled["gates"] = {
            name: _check(name, op, limit, pooled.get(name))
            for name, (op, limit) in ACCEPTANCE.items()
        }
        pooled["pooled_gates_passed"] = all(pooled["gates"].values())
        pooled["all_seeds_accepted"] = all(
            metrics.get("accepted", False) for metrics in per_seed.values()
        )
        pooled["accepted"] = (
            pooled["pooled_gates_passed"] and pooled["all_seeds_accepted"]
        )
        metrics = {
            "contract": "EXP-20261116-002",
            "run_id": run_id,
            "per_seed": per_seed,
            "pooled": pooled,
        }
        (run_dir / "episodes.json").write_text(json.dumps(all_records, indent=2) + "\n")
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        report = render_report(run_id, run_dir, metrics, args)
        (run_dir / "report.md").write_text(report)
        manifest.update({
            "status": "complete",
            "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "raw_episode_count": len(all_records),
            "metrics": "metrics.json",
        })
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps({"run_dir": str(run_dir), "pooled": pooled}, indent=2))
        return 0
    except Exception:
        manifest.update({"status": "failed", "finished_at": dt.datetime.now(dt.timezone.utc).isoformat()})
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        raise


def render_report(run_id: str, run_dir: Path, metrics: dict, args) -> str:
    p = metrics["pooled"]
    gate_rows = [
        ("Contact", p.get("contact_rate"), ">= 0.95"),
        ("Legal serve", p.get("legal_serve_rate"), ">= 0.90"),
        ("Net contact", p.get("net_contact_rate"), "<= 0.05"),
        ("Hit@15", p.get("hit_15cm_rate"), ">= 0.60"),
        ("Mean error (landed subset)", p.get("mean_error"), "<= 0.15"),
        ("P90 error (landed subset)", p.get("p90_error"), "<= 0.25"),
    ]
    lines = [
        "# Stage 0 formal zero-residual baseline",
        "",
        f"- Contract: `EXP-20261116-002`  ",
        f"- Run ID: `{run_id}`  ",
        "- Conclusion label: `Verified` for protocol/coverage; performance gates are comparator facts, not a PPO claim.",
        "",
        "## Coverage",
        f"- Seeds: {len(metrics['per_seed'])} independent processes ({', '.join(metrics['per_seed'])})",
        f"- Episodes: {p['episodes']} total ({args.episodes} per seed)",
        f"- Landing coverage: {p['landing_coverage']:.1%} ({p['valid_landing_episodes']}/{p['episodes']})",
        "",
        "## Pooled metrics",
        "",
        "| Metric | Result | Comparator gate |",
        "|---|---:|---:|",
    ]
    for label, value, gate in gate_rows:
        value_text = "n/a" if value is None else (f"{value:.4f}" if "error" in label else f"{value:.1%}")
        lines.append(f"| {label} | {value_text} | {gate} |")
    lines += [
        "",
        "Mean/P90 are computed on valid far-side landings only; Hit@15 uses all complete episodes as denominator.",
        "",
        "## Raw evidence",
        "",
        f"- Manifest: `{run_dir / 'manifest.json'}`",
        f"- Episodes: `{run_dir / 'episodes.json'}`",
        f"- Metrics: `{run_dir / 'metrics.json'}`",
        f"- Per-seed logs: `{run_dir / 'seeds'}`",
        "",
        "## Scope",
        "",
        "This run does not evaluate residual PPO improvement, other targets, or real-robot transfer.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
