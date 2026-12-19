#!/usr/bin/env python3
"""Orchestrate the sealed EXP-006 smoke or formal independent validation.

Formal mode is the default and is deliberately rigid: seeds 61006/61007/61008,
groups zero then selector for each seed, 200 complete episodes per bucket, six
independent worker processes, then one raw aggregator process.  ``--episodes``
may only reduce the run to a 1- or 2-episode protocol smoke; smoke uses the
preregistered seed 61005 and never invokes the formal aggregator.

This script does not fit or modify the selector.  It validates explicit sealed
model/spec hashes before creating a run directory, records every command, PID,
and exit code, and stops before aggregation if any worker fails.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from frozen_center_residual_selector import (  # noqa: E402
    CONTRACT_ID,
    load_frozen_selector_from_spec,
)


FORMAL_SEEDS = (61006, 61007, 61008)
SMOKE_SEEDS = (61005,)
GROUPS = ("zero", "selector")
FORMAL_EPISODES = 200
MAX_SMOKE_EPISODES = 2
WORKER = ROOT / "scripts/mujoco_rl/eval_center_frozen_selector_worker.py"
AGGREGATOR = ROOT / "scripts/mujoco_rl/aggregate_center_frozen_selector.py"


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_sha256(value: str, name: str) -> str:
    normalized = str(value).lower()
    if len(normalized) != 64 or any(c not in "0123456789abcdef" for c in normalized):
        raise ValueError(f"{name} must be exactly 64 hexadecimal characters")
    return normalized


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _git_snapshot() -> dict[str, Any]:
    probe = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], cwd=ROOT,
        text=True, capture_output=True,
    )
    if probe.returncode != 0:
        return {"git_available": False}
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
    ).strip()
    dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True,
    ))
    return {"git_available": True, "git_commit": commit, "git_dirty": dirty}


def validate_output_directory(path: Path) -> None:
    """Allow a missing or empty directory, reject every non-empty target."""
    if path.exists() and not path.is_dir():
        raise ValueError(f"output path exists and is not a directory: {path}")
    if path.is_dir() and any(path.iterdir()):
        raise ValueError(f"refusing to use non-empty output directory: {path}")


def validate_sealed_inputs(
    model_path: Path,
    model_sha256: str,
    spec_path: Path,
    spec_sha256: str,
) -> dict[str, Any]:
    """Fail closed on explicit hashes, the spec/model link, and all fit sources."""
    model_path = model_path.expanduser().resolve()
    spec_path = spec_path.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"sealed selector model missing: {model_path}")
    if not spec_path.is_file():
        raise FileNotFoundError(f"sealed selector spec missing: {spec_path}")
    expected_model = _require_sha256(model_sha256, "model SHA256")
    expected_spec = _require_sha256(spec_sha256, "spec SHA256")
    actual_model = sha256(model_path)
    actual_spec = sha256(spec_path)
    if actual_model != expected_model:
        raise ValueError(
            f"sealed model hash mismatch: expected {expected_model}, got {actual_model}"
        )
    if actual_spec != expected_spec:
        raise ValueError(
            f"sealed spec hash mismatch: expected {expected_spec}, got {actual_spec}"
        )
    spec = json.loads(spec_path.read_text())
    declared_model = Path(str(spec.get("model_path", "")))
    if not declared_model.is_absolute() or declared_model.resolve() != model_path:
        raise ValueError("selector spec model path differs from --model")
    if spec.get("model_sha256") != expected_model:
        raise ValueError("selector spec model hash differs from --model-sha256")
    selector = load_frozen_selector_from_spec(
        spec_path, expected_spec_sha256=expected_spec, num_envs=1,
    )
    if selector.model.artifact_sha256 != expected_model:
        raise ValueError("strict loader did not preserve the sealed model hash")
    return {
        "model_path": str(model_path),
        "model_sha256": actual_model,
        "model_content_sha256": selector.model.content_sha256(),
        "spec_path": str(spec_path),
        "spec_sha256": actual_spec,
        "source_inputs": selector.model.source_inputs,
    }


def build_plan(
    *,
    output_dir: Path,
    run_id: str,
    model_path: Path,
    model_sha256: str,
    spec_path: Path,
    spec_sha256: str,
    episodes: int,
    python_executable: str = sys.executable,
) -> dict[str, Any]:
    """Build a deterministic execution plan without launching processes."""
    if episodes == FORMAL_EPISODES:
        mode = "formal"
        seeds = FORMAL_SEEDS
        bucket_root = output_dir / "formal"
    elif 1 <= episodes <= MAX_SMOKE_EPISODES:
        mode = "protocol_smoke"
        seeds = SMOKE_SEEDS
        bucket_root = output_dir / "smoke"
    else:
        raise ValueError(
            f"episodes must be {FORMAL_EPISODES} for formal validation or "
            f"1..{MAX_SMOKE_EPISODES} for protocol smoke"
        )
    workers = []
    for seed in seeds:
        for group in GROUPS:
            worker_output = bucket_root / str(seed) / group
            argv = [
                python_executable, str(WORKER),
                "--group", group,
                "--seed", str(seed),
                "--episodes", str(episodes),
                "--model", str(model_path),
                "--model-sha256", model_sha256,
                "--spec", str(spec_path),
                "--spec-sha256", spec_sha256,
                "--output-dir", str(worker_output),
            ]
            workers.append({
                "seed": seed,
                "group": group,
                "output_dir": str(worker_output),
                "argv": argv,
                "command": shlex.join(argv),
                "status": "planned",
                "pid": None,
                "exit_code": None,
            })
    aggregate_output = output_dir / "aggregate"
    aggregate_argv = [
        python_executable, str(AGGREGATOR),
        "--formal-root", str(bucket_root),
        "--output-dir", str(aggregate_output),
        "--run-id", run_id,
    ]
    return {
        "mode": mode,
        "seeds": list(seeds),
        "groups": list(GROUPS),
        "episodes_per_bucket": episodes,
        "bucket_root": str(bucket_root),
        "workers": workers,
        "aggregator": {
            "enabled": mode == "formal",
            "output_dir": str(aggregate_output),
            "argv": aggregate_argv,
            "command": shlex.join(aggregate_argv),
            "status": "planned" if mode == "formal" else "skipped_nonformal_smoke",
            "pid": None,
            "exit_code": None,
        },
    }


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _log(stream, message: str) -> None:
    line = f"[{_utc_now()}] {message}"
    print(line)
    stream.write(line + "\n")
    stream.flush()


def execute_plan(
    *,
    plan: dict[str, Any],
    manifest: dict[str, Any],
    output_dir: Path,
    popen_factory: Callable[..., Any] | None = None,
) -> int:
    """Execute sequential workers and aggregate only after all six succeed."""
    spawn = popen_factory or subprocess.Popen
    manifest_path = output_dir / "manifest.json"
    log_path = output_dir / "run.log"
    with log_path.open("w", encoding="utf-8") as log:
        for index, worker in enumerate(plan["workers"]):
            _log(log, f"launch worker {worker['seed']}/{worker['group']}: {worker['command']}")
            worker["started_at"] = _utc_now()
            process = spawn(worker["argv"], cwd=ROOT)
            worker["pid"] = int(process.pid)
            worker["status"] = "running"
            manifest["workers"] = plan["workers"]
            _write_json(manifest_path, manifest)
            exit_code = int(process.wait())
            worker["exit_code"] = exit_code
            worker["finished_at"] = _utc_now()
            worker["status"] = "complete" if exit_code == 0 else "failed"
            _log(log, f"worker {worker['seed']}/{worker['group']} exit={exit_code}")
            _write_json(manifest_path, manifest)
            if exit_code != 0:
                for pending in plan["workers"][index + 1:]:
                    pending["status"] = "not_started_after_worker_failure"
                plan["aggregator"]["status"] = "not_started_after_worker_failure"
                manifest.update({
                    "status": "worker_failed",
                    "finished_at": _utc_now(),
                    "failed_worker": {
                        "seed": worker["seed"], "group": worker["group"],
                        "exit_code": exit_code,
                    },
                    "workers": plan["workers"],
                    "aggregator": plan["aggregator"],
                })
                _write_json(manifest_path, manifest)
                result = exit_code if exit_code > 0 else 1
                break
        else:
            if not plan["aggregator"]["enabled"]:
                manifest.update({
                    "status": "smoke_complete",
                    "finished_at": _utc_now(),
                    "workers": plan["workers"],
                    "aggregator": plan["aggregator"],
                })
                _write_json(manifest_path, manifest)
                result = 0
            else:
                aggregate = plan["aggregator"]
                _log(log, f"launch aggregator: {aggregate['command']}")
                aggregate["started_at"] = _utc_now()
                process = spawn(aggregate["argv"], cwd=ROOT)
                aggregate["pid"] = int(process.pid)
                aggregate["status"] = "running"
                manifest["aggregator"] = aggregate
                _write_json(manifest_path, manifest)
                exit_code = int(process.wait())
                aggregate["exit_code"] = exit_code
                aggregate["finished_at"] = _utc_now()
                aggregate["status"] = "complete" if exit_code == 0 else "failed"
                _log(log, f"aggregator exit={exit_code}")
                manifest.update({
                    "status": "complete" if exit_code == 0 else "aggregation_failed",
                    "finished_at": _utc_now(),
                    "workers": plan["workers"],
                    "aggregator": aggregate,
                })
                _write_json(manifest_path, manifest)
                result = exit_code if exit_code > 0 else 1
                if exit_code == 0:
                    result = 0
    manifest["run_log_sha256"] = sha256(log_path)
    _write_json(manifest_path, manifest)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--spec-sha256", required=True)
    parser.add_argument(
        "--episodes", type=int, default=FORMAL_EPISODES,
        help="200 for formal validation; only 1 or 2 are allowed for protocol smoke",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="validate sealed inputs and print the plan without creating files/processes",
    )
    args = parser.parse_args(argv)
    if args.episodes != FORMAL_EPISODES and not 1 <= args.episodes <= MAX_SMOKE_EPISODES:
        parser.error(
            f"--episodes must be {FORMAL_EPISODES} or 1..{MAX_SMOKE_EPISODES} for smoke"
        )
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = args.output_dir.expanduser().resolve()
    validate_output_directory(output_dir)
    sealed = validate_sealed_inputs(
        args.model, args.model_sha256, args.spec, args.spec_sha256,
    )
    plan = build_plan(
        output_dir=output_dir,
        run_id=args.run_id,
        model_path=Path(sealed["model_path"]),
        model_sha256=sealed["model_sha256"],
        spec_path=Path(sealed["spec_path"]),
        spec_sha256=sealed["spec_sha256"],
        episodes=args.episodes,
    )
    if args.dry_run:
        print(json.dumps({
            "contract": CONTRACT_ID,
            "run_id": args.run_id,
            "dry_run": True,
            "sealed_inputs": sealed,
            "plan": plan,
        }, indent=2, allow_nan=False))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "contract": CONTRACT_ID,
        "run_id": args.run_id,
        "kind": "frozen_selector_validation_orchestrator",
        "mode": plan["mode"],
        "status": "running",
        "started_at": _utc_now(),
        "pid": os.getpid(),
        "command": shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        "cwd": str(ROOT),
        "python": sys.executable,
        "output_dir": str(output_dir),
        "seeds": plan["seeds"],
        "groups": plan["groups"],
        "episodes_per_bucket": plan["episodes_per_bucket"],
        "expected_worker_count": len(plan["workers"]),
        "sealed_inputs": sealed,
        "orchestrator_sha256": sha256(Path(__file__).resolve()),
        "worker_sha256": sha256(WORKER),
        "aggregator_sha256": sha256(AGGREGATOR),
        "workers": plan["workers"],
        "aggregator": plan["aggregator"],
        **_git_snapshot(),
    }
    _write_json(output_dir / "manifest.json", manifest)
    return execute_plan(
        plan=plan, manifest=manifest, output_dir=output_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
