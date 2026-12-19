#!/usr/bin/env python3
"""Build the sealed, no-glob EXP-007 three-seed development index.

This builder does not copy or mutate raw development artifacts.  It admits one
exact legacy EXP-006 input plus two exact EXP-007 formal seed runs, validates
their provenance and pairing, and writes a small deterministic index for the
later leave-one-seed-out stage.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import shlex
import sys
import traceback
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from collect_exp007_multiseed_development import (  # noqa: E402
    CONDITION_ORDER,
    CONTRACT_ID,
    CONTRACT_SHA256,
    FORBIDDEN_SEEDS,
    FORMAL_EPISODES,
    LEGACY_DEVELOPMENT_SEED,
    NEW_DEVELOPMENT_SEEDS,
    _assert_finite,
    _canonical_sha,
    _git_snapshot,
    _json_dump,
    _sha256,
    _source_paths,
    _strict_load,
    normalize_seed_payload,
)


LEGACY_PATH = ROOT / (
    "artifacts/drop_serve/ppo_center/frozen_selector/"
    "20261116-1648_EXP-20261116-006_observable_development_r3/development.json"
)
LEGACY_SHA256 = "318938d6d255c9c82207c05c1e3e3be029fa87629e81e2b0eb6a8cdc27b9a64a"
DEVELOPMENT_SEEDS = (LEGACY_DEVELOPMENT_SEED, *NEW_DEVELOPMENT_SEEDS)
INDEX_KIND = "exp007_multiseed_development_index"


def _reject_forbidden_seed_values(value: Any, path: str = "payload") -> None:
    """Reject formal-validation seed provenance anywhere in admitted inputs."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{path}.{key}"
            key_lower = str(key).lower()
            # Declaring the deny-list is required provenance, not data use.
            if "seed" in key_lower and key_lower != "forbidden_seeds":
                if isinstance(item, (int, float)) and not isinstance(item, bool):
                    if int(item) in FORBIDDEN_SEEDS and float(item) == int(item):
                        raise ValueError(f"forbidden formal seed at {child}: {item}")
                elif isinstance(item, (list, tuple)):
                    for element in item:
                        if isinstance(element, (int, float)) and not isinstance(element, bool):
                            if int(element) in FORBIDDEN_SEEDS and float(element) == int(element):
                                raise ValueError(
                                    f"forbidden formal seed at {child}: {element}"
                                )
            _reject_forbidden_seed_values(item, child)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_forbidden_seed_values(item, f"{path}[{index}]")


def _load_legacy() -> tuple[dict[str, Any], dict[str, Any]]:
    path = LEGACY_PATH.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"sealed legacy development input missing: {path}")
    actual_sha = _sha256(path)
    if actual_sha != LEGACY_SHA256:
        raise ValueError(
            f"sealed legacy development SHA mismatch: {actual_sha} != {LEGACY_SHA256}"
        )
    raw = _strict_load(path)
    _reject_forbidden_seed_values(raw, "legacy")
    normalized = normalize_seed_payload(
        raw, seed=LEGACY_DEVELOPMENT_SEED, mode="legacy", legacy=True
    )
    source = {
        "seed": LEGACY_DEVELOPMENT_SEED,
        "legacy": True,
        "path": str(path),
        "sha256": actual_sha,
        "normalized_content_sha256": _canonical_sha(normalized),
        "pairing_audit": normalized["pairing_audit"],
    }
    return normalized, source


def _current_source_sha256() -> dict[str, str]:
    """Return the exact source schema sealed by the EXP-007 collector."""
    source = {str(path.relative_to(ROOT)): _sha256(path) for path in _source_paths()}
    contract_key = (
        "docs/research_agent/contracts/"
        "EXP-20261116-007-multiseed-selector-calibration.md"
    )
    if source.get(contract_key) != CONTRACT_SHA256:
        raise ValueError(
            "EXP-007 approved contract hash drifted: "
            f"{source.get(contract_key)} != {CONTRACT_SHA256}"
        )
    return source


def _ensure_not_validation_path(path: Path) -> None:
    lowered = [part.lower() for part in path.resolve().parts]
    if "frozen_selector_validation" in lowered:
        raise ValueError(f"formal validation directory is forbidden as development input: {path}")


def _load_new_seed_run(
    run_dir: Path,
    expected_seed: int,
    expected_sources: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    run_dir = run_dir.expanduser().resolve()
    _ensure_not_validation_path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"seed {expected_seed} run directory missing: {run_dir}")
    manifest_path = run_dir / "manifest.json"
    development_path = run_dir / "development.json"
    run_log_path = run_dir / "run.log"
    for path in (manifest_path, development_path, run_log_path):
        if not path.is_file():
            raise FileNotFoundError(f"seed {expected_seed} input missing: {path}")

    manifest = _strict_load(manifest_path)
    _reject_forbidden_seed_values(manifest, f"manifest[{expected_seed}]")
    required_manifest = {
        "contract": CONTRACT_ID,
        "kind": "exp007_development_seed_run",
        "status": "complete",
        "seed": expected_seed,
        "mode": "formal",
        "episodes_per_condition": FORMAL_EPISODES,
        "condition_count": len(CONDITION_ORDER),
        "episodes_total": len(CONDITION_ORDER) * FORMAL_EPISODES,
        "num_envs": 1,
        "forbidden_seeds": list(FORBIDDEN_SEEDS),
    }
    for key, expected_value in required_manifest.items():
        if manifest.get(key) != expected_value:
            raise ValueError(
                f"seed {expected_seed} manifest {key} mismatch: "
                f"{manifest.get(key)!r} != {expected_value!r}"
            )
    current_sources = dict(expected_sources or _current_source_sha256())
    declared_sources = manifest.get("source_sha256")
    if not isinstance(declared_sources, Mapping):
        raise ValueError(f"seed {expected_seed} manifest lacks source_sha256 schema")
    if dict(declared_sources) != current_sources:
        raise ValueError(
            f"seed {expected_seed} source hashes differ from sealed current sources"
        )
    development_sha = _sha256(development_path)
    run_log_sha = _sha256(run_log_path)
    if manifest.get("development_sha256") != development_sha:
        raise ValueError(f"seed {expected_seed} development SHA mismatch in manifest")
    if manifest.get("output_sha256", {}).get("development.json") != development_sha:
        raise ValueError(f"seed {expected_seed} output SHA mismatch in manifest")
    if manifest.get("run_log_sha256") != run_log_sha:
        raise ValueError(f"seed {expected_seed} run-log SHA mismatch in manifest")

    raw = _strict_load(development_path)
    _reject_forbidden_seed_values(raw, f"development[{expected_seed}]")
    normalized = normalize_seed_payload(
        raw, seed=expected_seed, mode="formal", legacy=False
    )
    if manifest.get("pairing_audit") != normalized["pairing_audit"]:
        raise ValueError(f"seed {expected_seed} pairing audit differs from manifest")
    source = {
        "seed": expected_seed,
        "legacy": False,
        "run_dir": str(run_dir),
        "development_path": str(development_path),
        "development_sha256": development_sha,
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "run_log_path": str(run_log_path),
        "run_log_sha256": run_log_sha,
        "normalized_content_sha256": _canonical_sha(normalized),
        "pairing_audit": normalized["pairing_audit"],
    }
    return normalized, source


def build_index_payload(seed_63001_dir: Path, seed_63002_dir: Path) -> dict[str, Any]:
    """Validate the exact three inputs and return an immutable index payload."""
    normalized_by_seed: dict[int, dict[str, Any]] = {}
    sources: list[dict[str, Any]] = []
    current_sources = _current_source_sha256()
    legacy, legacy_source = _load_legacy()
    normalized_by_seed[LEGACY_DEVELOPMENT_SEED] = legacy
    sources.append(legacy_source)
    for seed, run_dir in zip(NEW_DEVELOPMENT_SEEDS, (seed_63001_dir, seed_63002_dir)):
        normalized, source = _load_new_seed_run(run_dir, seed, current_sources)
        normalized_by_seed[seed] = normalized
        sources.append(source)

    if tuple(normalized_by_seed) != DEVELOPMENT_SEEDS:
        raise AssertionError("development seed order is not sealed")
    pair_map = [
        {"paired_index": pair_index, "development_seed": seed, "seed_episode_index": local}
        for pair_index, (seed, local) in enumerate(
            (seed, local)
            for seed in DEVELOPMENT_SEEDS
            for local in range(FORMAL_EPISODES)
        )
    ]
    folds = [
        {
            "fold": fold,
            "held_out_seed": held_out,
            "train_seeds": [seed for seed in DEVELOPMENT_SEEDS if seed != held_out],
            "held_out_pairs": FORMAL_EPISODES,
            "train_pairs": (len(DEVELOPMENT_SEEDS) - 1) * FORMAL_EPISODES,
        }
        for fold, held_out in enumerate(DEVELOPMENT_SEEDS)
    ]
    index = {
        "contract": CONTRACT_ID,
        "kind": INDEX_KIND,
        "status": "complete",
        "development_seeds": list(DEVELOPMENT_SEEDS),
        "forbidden_seeds": list(FORBIDDEN_SEEDS),
        "condition_order": list(CONDITION_ORDER),
        "condition_count": len(CONDITION_ORDER),
        "episodes_per_seed_condition": FORMAL_EPISODES,
        "paired_groups": len(DEVELOPMENT_SEEDS) * FORMAL_EPISODES,
        "condition_episodes_total": (
            len(DEVELOPMENT_SEEDS) * len(CONDITION_ORDER) * FORMAL_EPISODES
        ),
        "new_condition_episodes": (
            len(NEW_DEVELOPMENT_SEEDS) * len(CONDITION_ORDER) * FORMAL_EPISODES
        ),
        "sources": sources,
        "pair_map": pair_map,
        "split_protocol": {
            "kind": "leave_one_development_seed_out",
            "uses_formal_validation_seeds": False,
            "folds": folds,
        },
    }
    _assert_finite(index, "development_index")
    return index


def build_index(seed_63001_dir: Path, seed_63002_dir: Path, output_dir: Path) -> int:
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    index_path = output_dir / "development_index.json"
    manifest_path = output_dir / "manifest.json"
    log_path = output_dir / "run.log"
    manifest: dict[str, Any] = {
        "contract": CONTRACT_ID,
        "kind": "exp007_development_index_run",
        "status": "initializing",
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": shlex.join(
            [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
        ),
        "cwd": str(ROOT),
        "python": sys.executable,
        "development_seeds": list(DEVELOPMENT_SEEDS),
        "forbidden_seeds": list(FORBIDDEN_SEEDS),
        "builder_sha256": _sha256(Path(__file__).resolve()),
        **_git_snapshot(),
    }
    _json_dump(manifest_path, manifest)
    exit_code = 1
    try:
        with log_path.open("w", encoding="utf-8") as log:
            log.write("EXP-007 fixed three-seed development index build\n")
            index = build_index_payload(seed_63001_dir, seed_63002_dir)
            _json_dump(index_path, index)
            log.write(json.dumps({
                "development_seeds": index["development_seeds"],
                "paired_groups": index["paired_groups"],
                "condition_episodes_total": index["condition_episodes_total"],
            }, indent=2, allow_nan=False) + "\n")
        manifest.update({
            "status": "complete",
            "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "input_sources": index["sources"],
            "output_sha256": {"development_index.json": _sha256(index_path)},
            "run_log_sha256": _sha256(log_path),
        })
        exit_code = 0
    except Exception as exc:
        with log_path.open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        manifest.update({
            "status": "failed",
            "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "error": f"{type(exc).__name__}: {exc}",
            "run_log_sha256": _sha256(log_path),
        })
    _json_dump(manifest_path, manifest)
    return exit_code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-63001-dir", type=Path, required=True)
    parser.add_argument("--seed-63002-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return build_index(args.seed_63001_dir, args.seed_63002_dir, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
