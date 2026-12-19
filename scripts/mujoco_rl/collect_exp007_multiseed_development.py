#!/usr/bin/env python3
"""Collect one sealed EXP-007 development seed.

The EXP-006 collector is deliberately imported as a read-only implementation.
This wrapper adds EXP-007 provenance, strict episode normalization, and a
same-seed pairing audit.  It never accepts a formal-validation seed and never
touches an existing EXP-006 artifact.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from frozen_center_residual_selector import (  # noqa: E402
    ACTION_DIM,
    CONDITION_BY_LABEL,
    CONTRACT_ID as EXP006_CONTRACT_ID,
    OBS_DIM,
    OBS_GATE,
    OBS_RELEASE_SPEED,
    SELECTOR_FEATURE_INDICES,
    SELECTOR_FEATURE_NAMES,
    _action_vector,
    _sha256,
    collect_gate_observations,
)


CONTRACT_ID = "EXP-20261116-007"
CONTRACT_SHA256 = "9bc1f12dbf419ab01a7805a925bd283ce14f7014f951043fdaafd8cdc67ff3bc"
FORMAL_EPISODES = 40
SMOKE_EPISODES = 1
NEW_DEVELOPMENT_SEEDS = (63001, 63002)
# Development must be isolated from both the historical EXP-006 validation
# seeds, the preregistered EXP-007 held-out validation seeds, and its smoke seed.
FORBIDDEN_SEEDS = (61006, 61007, 61008, 61009, 61010, 61011, 63003)
LEGACY_DEVELOPMENT_SEED = 20261116
ALL_DEVELOPMENT_SEEDS = (LEGACY_DEVELOPMENT_SEED, *NEW_DEVELOPMENT_SEEDS)
PAIR_TOLERANCE = 1.0e-12
RELEASE_SPEED_TOLERANCE = 2.0e-6
CONDITION_ORDER = tuple(CONDITION_BY_LABEL)

EXP007_CONTRACT_PATH = ROOT / (
    "docs/research_agent/contracts/"
    "EXP-20261116-007-multiseed-selector-calibration.md"
)
EXP006_COLLECTOR_PATH = ROOT / "scripts/mujoco_rl/frozen_center_residual_selector.py"
BASELINE_PATH = ROOT / "scripts/mujoco_rl/center_residual_baseline.py"
BASE_ENV_PATH = ROOT / (
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py"
)
DROP_SERVE_PATH = ROOT / (
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py"
)
DROP_SERVE_CFG_PATH = ROOT / (
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py"
)
PHYSICAL_SCENE_PATH = ROOT / (
    "deploy/src/models/bin/cfg/model_omnihand/"
    "a3_omnihand_drop_serve_physical_grasp_scene.xml"
)
REFERENCE_PATH = ROOT / (
    "artifacts/drop_serve/physical_grasp/"
    "center_reference_natural_arm_swingy_n00358_hitx_n00545.json"
)


def _json_dump(path: Path, payload: Any) -> None:
    """Write JSON while refusing NaN/Inf instead of silently emitting them."""
    text = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def _strict_load(path: Path) -> Any:
    def reject(value: str) -> None:
        raise ValueError(f"forbidden non-finite JSON constant {value}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _canonical_sha(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _finite_array(value: Any, shape: tuple[int, ...], field: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{field} must be finite shape {shape}, got {array.shape}")
    return array


def _assert_finite(value: Any, path: str) -> None:
    """Reject non-finite values recursively after optional landing normalization."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            _assert_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_finite(item, f"{path}[{index}]")
    elif isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        raise ValueError(f"non-finite value at {path}")


def _normalize_episode(
    episode: Mapping[str, Any], *, seed: int, label: str, local_index: int
) -> dict[str, Any]:
    if not isinstance(episode, Mapping):
        raise ValueError(f"{seed}/{label}/{local_index}: episode is not an object")
    row = copy.deepcopy(dict(episode))
    declared = {
        "condition": label,
        "development_seed": int(seed),
        "seed_episode_index": int(local_index),
        "episode_index": int(local_index),
    }
    for key, expected_value in declared.items():
        if key in row and row[key] != expected_value:
            raise ValueError(
                f"{seed}/{label}/{local_index}: episode {key} provenance mismatch"
            )
    landing_error = row.get("landing_error")
    landing_xy = row.get("landing_xy")
    # The environment historically left an optional landing vector as NaN when
    # no far-side landing occurred.  EXP-007's strict schema uses null for the
    # whole optional landing pair, while required release state remains finite.
    if landing_error is None:
        row["landing_xy"] = None
    else:
        if not math.isfinite(float(landing_error)):
            raise ValueError(f"{seed}/{label}/{local_index}: non-finite landing_error")
        _finite_array(landing_xy, (2,), "landing_xy")
    _finite_array(row.get("release_position"), (3,), "release_position")
    _finite_array(row.get("release_velocity"), (3,), "release_velocity")
    release_time = row.get("release_time")
    if release_time is None or not math.isfinite(float(release_time)):
        raise ValueError(f"{seed}/{label}/{local_index}: release_time is not finite")
    row.update(declared)
    _assert_finite(row, f"episode[{seed}/{label}/{local_index}]")
    return row


def _normalize_gate_record(
    record: Mapping[str, Any], *, seed: int, label: str, local_index: int
) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise ValueError(f"{seed}/{label}/{local_index}: gate record is not an object")
    row = copy.deepcopy(dict(record))
    declared = {
        "condition": label,
        "development_seed": int(seed),
        "seed_episode_index": int(local_index),
        "episode_index": int(local_index),
    }
    for key, expected_value in declared.items():
        if key in row and row[key] != expected_value:
            raise ValueError(
                f"{seed}/{label}/{local_index}: gate {key} provenance mismatch"
            )
    if int(row.get("episode_index", -1)) != local_index:
        raise ValueError(f"{seed}/{label}/{local_index}: gate episode index mismatch")
    if int(row.get("env_id", -1)) != 0:
        raise ValueError(f"{seed}/{label}/{local_index}: expected env_id=0")
    observation = _finite_array(row.get("policy_observation"), (OBS_DIM,), "policy_observation")
    if observation[OBS_GATE] <= 0.5:
        raise ValueError(f"{seed}/{label}/{local_index}: gate is not open")
    features = _finite_array(row.get("selector_features"), (8,), "selector_features")
    expected = observation[list(SELECTOR_FEATURE_INDICES)]
    if not np.array_equal(features, expected):
        raise ValueError(f"{seed}/{label}/{local_index}: feature extraction mismatch")
    speed = float(row.get("confirmed_release_speed_mps", float("nan")))
    if not math.isfinite(speed) or speed < 0.0:
        raise ValueError(f"{seed}/{label}/{local_index}: invalid release speed feature")
    action = _action_vector(label).astype(np.float64)
    declared_action = row.get("action")
    # Development recorder stores the action in its closure only in the
    # episodes, not in the gate record.  If a producer supplies one, validate it.
    if declared_action is not None and not np.array_equal(
        _finite_array(declared_action, (ACTION_DIM,), "gate action"), action
    ):
        raise ValueError(f"{seed}/{label}/{local_index}: action registry mismatch")
    row.update(declared)
    _assert_finite(row, f"gate[{seed}/{label}/{local_index}]")
    return row


def _pairing_audit(conditions: Mapping[str, Mapping[str, Any]], seed: int) -> dict[str, Any]:
    reference = conditions[CONDITION_ORDER[0]]
    episodes_per_condition = len(reference["episodes"])
    observation_max = 0.0
    release_max = 0.0
    speed_max = 0.0
    for label in CONDITION_ORDER:
        current = conditions[label]
        for index, (a, b) in enumerate(zip(reference["gate_records"], current["gate_records"])):
            obs_delta = float(np.max(np.abs(
                np.asarray(a["policy_observation"], dtype=np.float64)
                - np.asarray(b["policy_observation"], dtype=np.float64)
            )))
            observation_max = max(observation_max, obs_delta)
            if obs_delta > PAIR_TOLERANCE:
                raise ValueError(f"{seed}/{label}/{index}: first-open observation mismatch")
            speed_delta = abs(
                float(a["confirmed_release_speed_mps"])
                - float(b["confirmed_release_speed_mps"])
            )
            speed_max = max(speed_max, speed_delta)
            if speed_delta > RELEASE_SPEED_TOLERANCE:
                raise ValueError(f"{seed}/{label}/{index}: release-speed feature mismatch")
        for index, (a, b) in enumerate(zip(reference["episodes"], current["episodes"])):
            release_a = np.asarray(
                list(a["release_position"])
                + list(a["release_velocity"])
                + [a["release_time"]], dtype=np.float64,
            )
            release_b = np.asarray(
                list(b["release_position"])
                + list(b["release_velocity"])
                + [b["release_time"]], dtype=np.float64,
            )
            release_delta = float(np.max(np.abs(release_a - release_b)))
            release_max = max(release_max, release_delta)
            if release_delta > PAIR_TOLERANCE:
                raise ValueError(f"{seed}/{label}/{index}: release event mismatch")
    return {
        "reference_condition": CONDITION_ORDER[0],
        "conditions": len(CONDITION_ORDER),
        "episodes_per_condition": episodes_per_condition,
        "first_open_observation_max_abs_delta": observation_max,
        "release_event_max_abs_delta": release_max,
        "release_speed_feature_max_abs_delta": speed_max,
        "tolerance": PAIR_TOLERANCE,
        "passed": True,
    }


def normalize_seed_payload(
    payload: Mapping[str, Any], *, seed: int, mode: str, legacy: bool = False
) -> dict[str, Any]:
    """Validate one seed and add explicit per-record provenance.

    ``legacy=True`` is only for the one immutable EXP-006 development artifact;
    no arbitrary legacy path is accepted by the index builder.
    """
    if seed in FORBIDDEN_SEEDS:
        raise ValueError(f"formal validation seed {seed} is forbidden in EXP-007 development")
    if seed not in ALL_DEVELOPMENT_SEEDS:
        raise ValueError(f"seed {seed} is not an EXP-007 development seed")
    expected = FORMAL_EPISODES if mode == "formal" else SMOKE_EPISODES
    if mode not in {"formal", "smoke", "legacy"}:
        raise ValueError(f"unknown development mode {mode}")
    if mode == "legacy":
        expected = FORMAL_EPISODES
    if not legacy:
        if payload.get("contract") != CONTRACT_ID:
            raise ValueError("development payload contract mismatch")
        if payload.get("kind") != "exp007_development_first_open_observations":
            raise ValueError("development payload kind mismatch")
        if payload.get("mode") != mode:
            raise ValueError("development payload mode mismatch")
    else:
        if payload.get("kind") != "exp006_development_first_open_observations":
            raise ValueError("legacy payload kind mismatch")
        if payload.get("seed") != LEGACY_DEVELOPMENT_SEED or payload.get("episodes") != 40:
            raise ValueError("legacy development seed/episode count mismatch")
    if int(payload.get("seed", -1)) != seed or int(payload.get("episodes", -1)) != expected:
        raise ValueError(f"development payload seed/episodes mismatch for {seed}")
    if tuple(payload.get("feature_indices", ())) != SELECTOR_FEATURE_INDICES:
        raise ValueError("development feature indices mismatch")
    if tuple(payload.get("feature_names", ())) != SELECTOR_FEATURE_NAMES:
        raise ValueError("development feature names mismatch")
    conditions = payload.get("conditions")
    if not isinstance(conditions, Mapping) or tuple(conditions) != CONDITION_ORDER:
        raise ValueError("development condition registry/order mismatch")

    normalized_conditions: dict[str, Any] = {}
    for label in CONDITION_ORDER:
        condition = conditions[label]
        if not isinstance(condition, Mapping):
            raise ValueError(f"{seed}/{label}: condition is not an object")
        expected_action = _action_vector(label).tolist()
        if condition.get("action") != expected_action:
            raise ValueError(f"{seed}/{label}: action registry mismatch")
        episodes = condition.get("episodes")
        gates = condition.get("gate_records")
        if not isinstance(episodes, list) or not isinstance(gates, list):
            raise ValueError(f"{seed}/{label}: episodes/gate_records must be lists")
        if len(episodes) != expected or len(gates) != expected:
            raise ValueError(f"{seed}/{label}: expected {expected} episode/gate records")
        normalized_episodes = [
            _normalize_episode(row, seed=seed, label=label, local_index=i)
            for i, row in enumerate(episodes)
        ]
        normalized_gates = [
            _normalize_gate_record(row, seed=seed, label=label, local_index=i)
            for i, row in enumerate(gates)
        ]
        for i, (gate, episode) in enumerate(zip(normalized_gates, normalized_episodes)):
            expected_speed = float(np.linalg.norm(np.asarray(episode["release_velocity"])))
            actual_speed = float(gate["confirmed_release_speed_mps"])
            if abs(expected_speed - actual_speed) > RELEASE_SPEED_TOLERANCE:
                raise ValueError(f"{seed}/{label}/{i}: release speed does not pair")
        normalized_conditions[label] = {
            "action": expected_action,
            "metrics": copy.deepcopy(condition.get("metrics", {})),
            "gate_records": normalized_gates,
            "episodes": normalized_episodes,
        }

    normalized = {
        "contract": CONTRACT_ID,
        "kind": "exp007_development_first_open_observations",
        "status": "complete",
        "mode": "formal" if legacy else mode,
        "seed": int(seed),
        "episodes": expected,
        "feature_indices": list(SELECTOR_FEATURE_INDICES),
        "feature_names": list(SELECTOR_FEATURE_NAMES),
        "condition_order": list(CONDITION_ORDER),
        "conditions": normalized_conditions,
    }
    normalized["pairing_audit"] = _pairing_audit(normalized_conditions, seed)
    _assert_finite(normalized, f"development[{seed}]")
    return normalized


def _source_paths() -> list[Path]:
    paths = [
        Path(__file__).resolve(), EXP006_COLLECTOR_PATH, BASELINE_PATH,
        BASE_ENV_PATH, DROP_SERVE_PATH, DROP_SERVE_CFG_PATH,
        PHYSICAL_SCENE_PATH, REFERENCE_PATH, EXP007_CONTRACT_PATH,
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"collector source missing: {missing}")
    actual_contract_sha = _sha256(EXP007_CONTRACT_PATH)
    if actual_contract_sha != CONTRACT_SHA256:
        raise ValueError(
            "EXP-007 approved contract hash drifted: "
            f"{actual_contract_sha} != {CONTRACT_SHA256}"
        )
    return paths


def _git_snapshot() -> dict[str, Any]:
    probe = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], cwd=ROOT,
        text=True, capture_output=True,
    )
    if probe.returncode != 0:
        return {"git_available": False}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True))
    return {"git_available": True, "git_commit": commit, "git_dirty": dirty}


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def collect_seed(seed: int, mode: str, output_dir: Path) -> int:
    if seed not in NEW_DEVELOPMENT_SEEDS:
        raise ValueError(f"collector only accepts new development seeds {NEW_DEVELOPMENT_SEEDS}")
    episodes = FORMAL_EPISODES if mode == "formal" else SMOKE_EPISODES
    if mode not in {"formal", "smoke"}:
        raise ValueError("mode must be smoke or formal")
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    log_path = output_dir / "run.log"
    manifest_path = output_dir / "manifest.json"
    development_path = output_dir / "development.json"
    manifest: dict[str, Any] = {
        "contract": CONTRACT_ID,
        "kind": "exp007_development_seed_run",
        "status": "initializing",
        "seed": seed,
        "mode": mode,
        "episodes_per_condition": episodes,
        "condition_count": len(CONDITION_ORDER),
        "episodes_total": len(CONDITION_ORDER) * episodes,
        "num_envs": 1,
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        "cwd": str(ROOT),
        "python": sys.executable,
        "forbidden_seeds": list(FORBIDDEN_SEEDS),
        "source_sha256": {str(path.relative_to(ROOT)): _sha256(path) for path in _source_paths()},
        **_git_snapshot(),
    }
    _json_dump(manifest_path, manifest)
    exit_code = 1
    with log_path.open("w", encoding="utf-8") as log:
        tee_out, tee_err = _Tee(sys.stdout, log), _Tee(sys.stderr, log)
        with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
            try:
                print(f"EXP-007 collect seed={seed} mode={mode} episodes={episodes}")
                raw = collect_gate_observations(episodes, seed)
                # The sealed EXP-006 implementation deliberately returns its own
                # producer schema.  The wrapper relabels only this in-memory copy
                # before applying the stricter EXP-007 schema and provenance.
                raw = copy.deepcopy(raw)
                raw.update({
                    "contract": CONTRACT_ID,
                    "kind": "exp007_development_first_open_observations",
                    "mode": mode,
                })
                normalized = normalize_seed_payload(raw, seed=seed, mode=mode)
                _json_dump(development_path, normalized)
                manifest.update({
                    "status": "complete",
                    "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "development_sha256": _sha256(development_path),
                    "pairing_audit": normalized["pairing_audit"],
                    "output_sha256": {"development.json": _sha256(development_path)},
                })
                print(json.dumps({
                    "seed": seed, "mode": mode,
                    "episodes_per_condition": episodes,
                    "pairing_audit": normalized["pairing_audit"],
                }, indent=2, allow_nan=False))
                exit_code = 0
            except Exception as exc:
                traceback.print_exc()
                manifest.update({
                    "status": "failed",
                    "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "error": f"{type(exc).__name__}: {exc}",
                })
                exit_code = 1
    manifest["run_log_sha256"] = _sha256(log_path)
    _json_dump(manifest_path, manifest)
    return exit_code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.seed not in NEW_DEVELOPMENT_SEEDS:
        parser.error(f"--seed must be one of {NEW_DEVELOPMENT_SEEDS}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return collect_seed(args.seed, args.mode, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
