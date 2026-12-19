#!/usr/bin/env python3
"""Plan or execute the sealed EXP-007 formal smoke/formal validation.

This orchestrator has no fitting entry point.  It validates the sealed
EXP-007 model/spec and passed OOF artifact before planning workers.  Smoke is
exactly seed 63003 x two groups x two episodes.  Formal is exactly held-out
seeds 61009/61010/61011 x two groups x 200 episodes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from eval_exp007_multiseed_selector_worker import (  # noqa: E402
    CONTRACT_ID,
    CONTRACT_PATH,
    CONTRACT_SHA256,
    FORMAL_EPISODES,
    FORMAL_SEEDS,
    SMOKE_EPISODES,
    SMOKE_SEED,
    load_strict_model,
    sha256,
)
from aggregate_exp007_multiseed_selector import (  # noqa: E402
    _pair_audit,
    load_worker_bucket,
)

GROUPS = ("zero", "selector")
WORKER = ROOT / "scripts/mujoco_rl/eval_exp007_multiseed_selector_worker.py"
AGGREGATOR = ROOT / "scripts/mujoco_rl/aggregate_exp007_multiseed_selector.py"


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _git_snapshot() -> dict[str, Any]:
    probe = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=ROOT, capture_output=True)
    if probe.returncode != 0:
        return {"git_available": False}
    return {
        "git_available": True,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)),
    }


def validate_output_directory(path: Path) -> None:
    if path.exists() and not path.is_dir():
        raise ValueError(f"output path is not a directory: {path}")
    if path.is_dir() and any(path.iterdir()):
        raise ValueError(f"refusing non-empty output directory: {path}")


def validate_sealed_inputs(
    model_path: Path, model_sha: str, spec_path: Path, spec_sha: str,
) -> dict[str, Any]:
    model, model_file_sha, content_sha, spec_file_sha, oof = load_strict_model(
        model_path, model_sha, spec_path, spec_sha
    )
    if sha256(CONTRACT_PATH) != CONTRACT_SHA256:
        raise ValueError("EXP-007 contract hash drifted")
    return {
        "model_path": str(model_path.resolve()), "model_sha256": model_file_sha,
        "model_content_sha256": content_sha, "spec_path": str(spec_path.resolve()),
        "spec_sha256": spec_file_sha, "source_inputs": model.source_inputs,
        "oof_pre_gate": oof,
    }


def validate_formal_smoke(
    smoke_root: Path, sealed: dict[str, Any], output_dir: Path,
) -> dict[str, Any]:
    """Require a prior, distinct 63003 zero/selector x2 sealed smoke."""
    smoke_root = smoke_root.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if smoke_root == output_dir or smoke_root in output_dir.parents or output_dir in smoke_root.parents:
        raise ValueError("formal output and sealed smoke must use distinct non-nested run directories")
    buckets = {
        group: load_worker_bucket(
            smoke_root / str(SMOKE_SEED) / group,
            SMOKE_SEED, group, episodes_expected=SMOKE_EPISODES,
        ) for group in GROUPS
    }
    pair = _pair_audit(buckets["zero"], buckets["selector"], SMOKE_SEED)
    for group, bucket in buckets.items():
        manifest = bucket["manifest"]
        expected = {
            "model_file_sha256": sealed["model_sha256"],
            "model_content_sha256": sealed["model_content_sha256"],
            "selector_spec_sha256": sealed["spec_sha256"],
            "oof_pre_gate": sealed["oof_pre_gate"],
        }
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise ValueError(f"63003/{group} smoke {key} differs from sealed input")
    pids = [buckets[group]["manifest"]["pid"] for group in GROUPS]
    if len(set(pids)) != 2:
        raise ValueError("63003 smoke groups were not independent worker processes")
    return {
        "root": str(smoke_root), "seed": SMOKE_SEED,
        "groups": list(GROUPS), "episodes_per_bucket": SMOKE_EPISODES,
        "pairing": pair,
        "worker_pids": pids,
        "worker_manifest_sha256": {
            group: sha256(smoke_root / str(SMOKE_SEED) / group / "manifest.json")
            for group in GROUPS
        },
        "model_file_sha256": sealed["model_sha256"],
        "model_content_sha256": sealed["model_content_sha256"],
        "selector_spec_sha256": sealed["spec_sha256"],
        "oof_file_sha256": sealed["oof_pre_gate"]["sha256"],
        "oof_content_sha256": sealed["oof_pre_gate"]["content_sha256"],
        "passed": True,
    }


def build_plan(
    *, output_dir: Path, run_id: str, model_path: Path, model_sha: str,
    spec_path: Path, spec_sha: str, mode: str,
    smoke_root: Path | None = None,
    python_executable: str = sys.executable,
) -> dict[str, Any]:
    if mode == "smoke":
        seeds, episodes, root = (SMOKE_SEED,), SMOKE_EPISODES, output_dir / "smoke"
    elif mode == "formal":
        seeds, episodes, root = FORMAL_SEEDS, FORMAL_EPISODES, output_dir / "formal"
        if smoke_root is None:
            raise ValueError("formal plan requires a prior sealed smoke root")
    else:
        raise ValueError("mode must be smoke or formal")
    workers = []
    for seed in seeds:
        for group in GROUPS:
            target = root / str(seed) / group
            argv = [
                python_executable, str(WORKER), "--group", group,
                "--seed", str(seed), "--episodes", str(episodes),
                "--model", str(model_path), "--model-sha256", model_sha,
                "--spec", str(spec_path), "--spec-sha256", spec_sha,
                "--output-dir", str(target),
            ]
            workers.append({
                "seed": seed, "group": group, "output_dir": str(target),
                "argv": argv, "command": shlex.join(argv), "status": "planned",
                "pid": None, "exit_code": None,
            })
    aggregate_dir = output_dir / "aggregate"
    aggregate_argv = [
        python_executable, str(AGGREGATOR), "--formal-root", str(root),
        *(["--smoke-root", str(smoke_root.resolve())] if smoke_root is not None else []),
        "--output-dir", str(aggregate_dir), "--run-id", run_id,
    ]
    return {
        "mode": mode, "seeds": list(seeds), "groups": list(GROUPS),
        "episodes_per_bucket": episodes, "bucket_root": str(root), "workers": workers,
        "aggregator": {
            "enabled": mode == "formal", "output_dir": str(aggregate_dir),
            "argv": aggregate_argv, "command": shlex.join(aggregate_argv),
            "status": "planned" if mode == "formal" else "skipped_smoke",
            "pid": None, "exit_code": None,
        },
    }


def execute_plan(
    plan: dict[str, Any], manifest: dict[str, Any], output_dir: Path,
    popen_factory: Callable[..., Any] | None = None,
) -> int:
    spawn = popen_factory or subprocess.Popen
    manifest_path, log_path = output_dir / "manifest.json", output_dir / "run.log"
    with log_path.open("w", encoding="utf-8") as log:
        for index, worker in enumerate(plan["workers"]):
            log.write(f"[{_now()}] launch {worker['seed']}/{worker['group']}\n"); log.flush()
            worker["started_at"] = _now()
            process = spawn(worker["argv"], cwd=ROOT)
            worker.update({"pid": int(process.pid), "status": "running"})
            _write(manifest_path, manifest)
            code = int(process.wait())
            worker.update({
                "exit_code": code, "finished_at": _now(),
                "status": "complete" if code == 0 else "failed",
            })
            _write(manifest_path, manifest)
            if code:
                for pending in plan["workers"][index + 1:]:
                    pending["status"] = "not_started_after_failure"
                plan["aggregator"]["status"] = "not_started_after_failure"
                manifest.update({"status": "worker_failed", "finished_at": _now()})
                result = code
                break
        else:
            aggregate = plan["aggregator"]
            if not aggregate["enabled"]:
                manifest.update({"status": "smoke_complete", "finished_at": _now()})
                result = 0
            else:
                aggregate["started_at"] = _now()
                process = spawn(aggregate["argv"], cwd=ROOT)
                aggregate.update({"pid": int(process.pid), "status": "running"})
                _write(manifest_path, manifest)
                code = int(process.wait())
                aggregate.update({
                    "exit_code": code, "finished_at": _now(),
                    "status": "complete" if code == 0 else "failed",
                })
                manifest.update({
                    "status": "complete" if code == 0 else "aggregation_failed",
                    "finished_at": _now(),
                })
                result = code
        manifest["workers"] = plan["workers"]
        manifest["aggregator"] = plan["aggregator"]
        _write(manifest_path, manifest)
    manifest["run_log_sha256"] = sha256(log_path)
    _write(manifest_path, manifest)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--spec-sha256", required=True)
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument(
        "--smoke-root", type=Path,
        help="required in formal mode: prior sealed 63003 zero/selector x2 bucket root",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "formal" and args.smoke_root is None:
        parser.error("--smoke-root is required in formal mode")
    if args.mode == "smoke" and args.smoke_root is not None:
        parser.error("--smoke-root is only valid in formal mode")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = args.output_dir.resolve()
    validate_output_directory(output_dir)
    sealed = validate_sealed_inputs(args.model, args.model_sha256, args.spec, args.spec_sha256)
    smoke_evidence = (
        validate_formal_smoke(args.smoke_root, sealed, output_dir)
        if args.mode == "formal" else None
    )
    plan = build_plan(
        output_dir=output_dir, run_id=args.run_id,
        model_path=Path(sealed["model_path"]), model_sha=sealed["model_sha256"],
        spec_path=Path(sealed["spec_path"]), spec_sha=sealed["spec_sha256"], mode=args.mode,
        smoke_root=args.smoke_root,
    )
    if args.dry_run:
        print(json.dumps({
            "contract": CONTRACT_ID, "contract_sha256": CONTRACT_SHA256,
            "run_id": args.run_id, "sealed_inputs": sealed,
            "formal_smoke_evidence": smoke_evidence, "plan": plan,
        }, indent=2, allow_nan=False))
        return 0
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "contract": CONTRACT_ID, "contract_sha256": CONTRACT_SHA256,
        "run_id": args.run_id, "kind": "exp007_validation_orchestrator",
        "mode": args.mode, "status": "running", "started_at": _now(),
        "pid": os.getpid(),
        "command": shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        "sealed_inputs": sealed, "seeds": plan["seeds"], "groups": list(GROUPS),
        "model_file_sha256": sealed["model_sha256"],
        "model_content_sha256": sealed["model_content_sha256"],
        "selector_spec_sha256": sealed["spec_sha256"],
        "oof_file_sha256": sealed["oof_pre_gate"]["sha256"],
        "oof_content_sha256": sealed["oof_pre_gate"]["content_sha256"],
        "formal_smoke_evidence": smoke_evidence,
        "episodes_per_bucket": plan["episodes_per_bucket"],
        "expected_worker_count": len(plan["workers"]),
        "orchestrator_sha256": sha256(Path(__file__).resolve()),
        "worker_sha256": sha256(WORKER), "aggregator_sha256": sha256(AGGREGATOR),
        "workers": plan["workers"], "aggregator": plan["aggregator"],
        **_git_snapshot(),
    }
    _write(output_dir / "manifest.json", manifest)
    return execute_plan(plan, manifest, output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
