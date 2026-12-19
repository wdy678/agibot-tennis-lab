#!/usr/bin/env python3
"""Fail-closed EXP-006 formal aggregation and upstream OOF audit.

This program never runs the simulator and never trusts worker ``metrics.json``
for a performance result.  It validates six immutable worker directories,
recomputes every metric from their raw episode/decision records, audits the
paired pre-action observations, and applies the preregistered EXP-006 gates.
"""

from __future__ import annotations

import argparse
from collections import Counter
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any, Mapping

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from frozen_center_residual_selector import (  # noqa: E402
    ACTION_DIM,
    CONDITION_BY_LABEL,
    CONTRACT_ID,
    FROZEN_CANDIDATE_LABELS,
    OBS_DIM,
    OBS_GATE,
    RIDGE_ALPHA,
    SELECTOR_FEATURE_INDICES,
    SELECTOR_FEATURE_NAMES,
    TARGET_XY,
    cross_validated_observable_selector,
    fit_frozen_model,
    load_frozen_selector_from_spec,
    observable_pre_gate_passes,
)


FORMAL_SEEDS = (61006, 61007, 61008)
GROUPS = ("zero", "selector")
EPISODES_PER_BUCKET = 200
PAIR_TOLERANCE = 1.0e-12
BOOTSTRAP_SEED = 62006
BOOTSTRAP_RESAMPLES = 10_000

# Episode target/error fields originate in the float32 policy/environment
# tensors.  A fixed decimal such as 2.47 therefore returns through JSON as
# 2.4700000286102295.  Keep validation strict, but compare at the precision of
# the producing representation instead of requiring float64 decimal identity.
TARGET_FLOAT32_ATOL = np.abs(
    np.spacing(TARGET_XY.astype(np.float32)).astype(np.float64)
) / 2.0
LANDING_ERROR_FLOAT32_ULPS = 2.0

ABSOLUTE_LIMITS = {
    "contact_rate": (">=", 0.95),
    "legal_serve_rate": (">=", 0.90),
    "net_contact_rate": ("<=", 0.05),
    "hit_15cm_rate": (">=", 0.60),
    "mean_error": ("<=", 0.15),
    "p90_error": ("<=", 0.25),
}
SAFETY_LIMITS = {
    "contact_rate": (">=", 0.95),
    "legal_serve_rate": (">=", 0.90),
    "net_contact_rate": ("<=", 0.05),
}


class ProtocolError(ValueError):
    """A hard EXP-006 coverage, integrity, pairing, or schema failure."""


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reject_constant(value: str) -> None:
    raise ProtocolError(f"JSON contains forbidden non-finite constant {value}")


def load_json(path: str | Path) -> Any:
    path = Path(path)
    if not path.is_file():
        raise ProtocolError(f"required artifact missing: {path.resolve()}")
    try:
        return json.loads(path.read_text(), parse_constant=_reject_constant)
    except ProtocolError:
        raise
    except Exception as exc:
        raise ProtocolError(f"cannot parse JSON {path.resolve()}: {exc}") from exc


def dump_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _rate(episodes: list[dict[str, Any]], key: str) -> float:
    return sum(bool(row[key]) for row in episodes) / len(episodes)


def summarize_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Independent raw-episode recomputation; Hit@K denominator is all episodes."""
    if not episodes:
        raise ProtocolError("cannot summarize an empty episode set")
    errors: list[float] = []
    xs: list[float] = []
    ys: list[float] = []
    speeds: list[float] = []
    paired_speed: list[float] = []
    paired_x: list[float] = []
    for row in episodes:
        velocity = np.asarray(row["release_velocity"], dtype=np.float64)
        speed = float(np.linalg.norm(velocity))
        speeds.append(speed)
        if row["landing_error"] is None:
            continue
        error = float(row["landing_error"])
        xy = np.asarray(row["landing_xy"], dtype=np.float64)
        errors.append(error)
        xs.append(float(xy[0]))
        ys.append(float(xy[1]))
        paired_speed.append(speed)
        paired_x.append(float(xy[0]))
    err = np.asarray(errors, dtype=np.float64)
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    speed = np.asarray(speeds, dtype=np.float64)
    paired_speed_array = np.asarray(paired_speed, dtype=np.float64)
    paired_x_array = np.asarray(paired_x, dtype=np.float64)
    total = len(episodes)
    return {
        "episodes": total,
        "valid_landing_episodes": int(err.size),
        "landing_coverage": float(err.size / total),
        "contact_rate": _rate(episodes, "contact"),
        "net_cross_rate": _rate(episodes, "net_cross"),
        "landed_rate": _rate(episodes, "landed"),
        "legal_serve_rate": _rate(episodes, "legal_serve"),
        "net_contact_rate": _rate(episodes, "net_contact"),
        "hit_15cm_rate": float(np.count_nonzero(err < 0.15) / total),
        "hit_20cm_rate": float(np.count_nonzero(err < 0.20) / total),
        "mean_error": float(err.mean()) if err.size else None,
        "median_error": float(np.median(err)) if err.size else None,
        "p90_error": float(np.percentile(err, 90)) if err.size else None,
        "max_error": float(err.max()) if err.size else None,
        "land_x_mean": float(x.mean()) if x.size else None,
        "land_x_std": float(x.std()) if x.size else None,
        "land_y_mean": float(y.mean()) if y.size else None,
        "land_y_std": float(y.std()) if y.size else None,
        "release_speed_mean": float(speed.mean()),
        "release_speed_std": float(speed.std()),
        "corr_release_speed_vs_land_x": (
            float(np.corrcoef(paired_speed_array, paired_x_array)[0, 1])
            if paired_speed_array.size > 2
            and paired_speed_array.std() > 0.0
            and paired_x_array.std() > 0.0 else None
        ),
        "failure_reason_counts": dict(sorted(Counter(
            str(row.get("failure_reason") or "none") for row in episodes
        ).items())),
    }


def _check(value: float | None, operator: str, limit: float) -> bool:
    if value is None or not math.isfinite(float(value)):
        return False
    return float(value) >= limit if operator == ">=" else float(value) <= limit


def _gate(metrics: Mapping[str, Any], limits: Mapping[str, tuple[str, float]]) -> dict[str, bool]:
    return {
        name: _check(metrics.get(name), operator, limit)
        for name, (operator, limit) in limits.items()
    }


def _finite_vector(value: Any, shape: tuple[int, ...], field: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ProtocolError(f"{field} must be finite shape {shape}, got {array.shape}")
    return array


def _validate_episode(row: Any, seed: int, group: str, index: int) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise ProtocolError(f"{seed}/{group} episode {index} is not an object")
    expected = {
        "contract": CONTRACT_ID, "seed": seed, "group": group,
        "episode_index": index,
    }
    for key, value in expected.items():
        if row.get(key) != value:
            raise ProtocolError(
                f"{seed}/{group} episode {index}: {key}={row.get(key)!r}, expected {value!r}"
            )
    for key in ("contact", "net_cross", "landed", "legal_serve", "net_contact"):
        if type(row.get(key)) is not bool:
            raise ProtocolError(f"{seed}/{group} episode {index}: {key} is not bool")
    if row.get("physical_grasp") is not True:
        raise ProtocolError(f"{seed}/{group} episode {index}: physical_grasp is not true")
    target_xy = _finite_vector(row.get("target_xy"), (2,), "target_xy")
    if not np.all(np.abs(target_xy - TARGET_XY) <= TARGET_FLOAT32_ATOL):
        raise ProtocolError(f"{seed}/{group} episode {index}: target changed")
    _finite_vector(row.get("release_position"), (3,), "release_position")
    _finite_vector(row.get("release_velocity"), (3,), "release_velocity")
    release_time = float(row.get("release_time", np.nan))
    if not math.isfinite(release_time):
        raise ProtocolError(f"{seed}/{group} episode {index}: non-finite release_time")
    landing, error = row.get("landing_xy"), row.get("landing_error")
    if (landing is None) != (error is None):
        raise ProtocolError(f"{seed}/{group} episode {index}: landing/error missingness differs")
    if landing is not None:
        xy = _finite_vector(landing, (2,), "landing_xy")
        actual_error = float(error)
        if not math.isfinite(actual_error) or actual_error < 0.0:
            raise ProtocolError(f"{seed}/{group} episode {index}: invalid landing_error")
        # The environment emits a float32 norm.  Recompute from the episode's
        # actual (fixed-target-validated) coordinates in float64, then allow two
        # float32 ULPs for the producer's subtraction/norm rounding.  This is
        # ~3e-8 m around 0.2 m and far below any physical metric threshold.
        recomputed = float(np.linalg.norm(xy - target_xy))
        error_ulp = abs(float(np.spacing(np.float32(max(actual_error, recomputed)))))
        error_atol = max(2.0 * np.finfo(np.float32).tiny,
                         LANDING_ERROR_FLOAT32_ULPS * error_ulp)
        if abs(actual_error - recomputed) > error_atol:
            raise ProtocolError(
                f"{seed}/{group} episode {index}: landing_error mismatch "
                f"{actual_error} vs {recomputed} (atol={error_atol})"
            )
    return row


def _action_for(label: str) -> np.ndarray:
    spec = CONDITION_BY_LABEL[label]
    action = np.zeros(ACTION_DIM, dtype=np.float64)
    if spec["joint_index"] is not None:
        action[int(spec["joint_index"])] = float(spec["action"])
    return action


def _validate_decision(
    row: Any, seed: int, group: str, index: int, model_sha256: str,
    model_content_sha256: str,
) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise ProtocolError(f"{seed}/{group} decision {index} is not an object")
    expected_keys = {
        "contract", "seed", "group", "episode_index", "first_open_step",
        "first_open_policy_call_index", "action_start_policy_call_index",
        "action_end_policy_call_index", "policy_observation", "feature_indices",
        "selector_features", "out_of_development_range", "selected_label",
        "selected_action", "candidate_predictions", "model_sha256",
        "model_content_sha256",
    }
    if set(row) != expected_keys:
        raise ProtocolError(
            f"{seed}/{group} decision {index}: decision schema changed; "
            f"missing={sorted(expected_keys - set(row))}, extra={sorted(set(row) - expected_keys)}"
        )
    for key, value in {
        "contract": CONTRACT_ID, "seed": seed, "group": group,
        "episode_index": index, "model_sha256": model_sha256,
        "model_content_sha256": model_content_sha256,
    }.items():
        if row.get(key) != value:
            raise ProtocolError(f"{seed}/{group} decision {index}: {key} mismatch")
    observation = _finite_vector(row.get("policy_observation"), (OBS_DIM,), "policy_observation")
    if observation[OBS_GATE] <= 0.5:
        raise ProtocolError(f"{seed}/{group} decision {index}: gate was not open")
    if tuple(row.get("feature_indices", ())) != SELECTOR_FEATURE_INDICES:
        raise ProtocolError(f"{seed}/{group} decision {index}: feature indices changed")
    features = _finite_vector(row.get("selector_features"), (8,), "selector_features")
    if not np.array_equal(features, observation[list(SELECTOR_FEATURE_INDICES)]):
        raise ProtocolError(f"{seed}/{group} decision {index}: feature extraction mismatch")
    outside = row.get("out_of_development_range")
    if not isinstance(outside, list) or len(outside) != 8 or any(type(x) is not bool for x in outside):
        raise ProtocolError(f"{seed}/{group} decision {index}: invalid range mask")
    label = str(row.get("selected_label"))
    if label not in FROZEN_CANDIDATE_LABELS:
        raise ProtocolError(f"{seed}/{group} decision {index}: unknown selected label")
    action = _finite_vector(row.get("selected_action"), (ACTION_DIM,), "selected_action")
    expected_action = np.zeros(ACTION_DIM) if group == "zero" else _action_for(label)
    expected_label = "zero_a" if group == "zero" else label
    if label != expected_label or not np.array_equal(action, expected_action):
        raise ProtocolError(f"{seed}/{group} decision {index}: label/action mapping changed")
    predictions = row.get("candidate_predictions")
    if not isinstance(predictions, list) or len(predictions) != len(FROZEN_CANDIDATE_LABELS):
        raise ProtocolError(f"{seed}/{group} decision {index}: candidate coverage mismatch")
    scores: list[tuple[float, str]] = []
    for expected_candidate, prediction in zip(FROZEN_CANDIDATE_LABELS, predictions):
        if prediction.get("label") != expected_candidate:
            raise ProtocolError(f"{seed}/{group} decision {index}: candidate order changed")
        xy = _finite_vector(prediction.get("predicted_landing_xy"), (2,), "predicted_landing_xy")
        predicted_error = float(prediction.get("predicted_error_m", np.nan))
        recomputed = float(np.linalg.norm(xy - TARGET_XY))
        if not math.isfinite(predicted_error) or abs(predicted_error - recomputed) > 1.0e-10:
            raise ProtocolError(f"{seed}/{group} decision {index}: predicted error mismatch")
        scores.append((predicted_error, expected_candidate))
    if group == "selector" and label != min(scores, key=lambda item: (item[0], item[1]))[1]:
        raise ProtocolError(f"{seed}/{group} decision {index}: selector did not take argmin")
    for key in ("first_open_step", "first_open_policy_call_index",
                "action_start_policy_call_index", "action_end_policy_call_index"):
        if type(row.get(key)) is not int or int(row[key]) < 0:
            raise ProtocolError(f"{seed}/{group} decision {index}: invalid {key}")
    if row["first_open_policy_call_index"] != row["action_start_policy_call_index"]:
        raise ProtocolError(f"{seed}/{group} decision {index}: action did not start at decision")
    if row["action_end_policy_call_index"] <= row["action_start_policy_call_index"]:
        raise ProtocolError(f"{seed}/{group} decision {index}: invalid action window")
    return row


def load_worker_bucket(
    worker_dir: str | Path, seed: int, group: str,
    episodes_expected: int = EPISODES_PER_BUCKET,
) -> dict[str, Any]:
    """Validate one worker directory without trusting its reported metrics."""
    worker_dir = Path(worker_dir).resolve()
    manifest_path = worker_dir / "manifest.json"
    episodes_path = worker_dir / "episodes.json"
    decisions_path = worker_dir / "decision_records.json"
    metrics_path = worker_dir / "metrics.json"
    log_path = worker_dir / "run.log"
    manifest = load_json(manifest_path)
    expected_manifest = {
        "contract": CONTRACT_ID,
        "kind": "single_seed_single_group_worker",
        "status": "complete",
        "seed": seed,
        "group": group,
        "episodes_requested": episodes_expected,
        "episodes_completed": episodes_expected,
        "decision_records": episodes_expected,
        "num_envs": 1,
    }
    for key, value in expected_manifest.items():
        if manifest.get(key) != value:
            raise ProtocolError(
                f"{worker_dir}: manifest {key}={manifest.get(key)!r}, expected {value!r}"
            )
    if type(manifest.get("pid")) is not int or manifest["pid"] <= 0:
        raise ProtocolError(f"{worker_dir}: invalid worker pid")
    if not isinstance(manifest.get("command"), str) or not manifest["command"]:
        raise ProtocolError(f"{worker_dir}: missing worker command")
    try:
        command = shlex.split(manifest["command"])
        command_values = {
            flag: command[command.index(flag) + 1]
            for flag in ("--seed", "--group", "--episodes")
        }
    except (ValueError, IndexError) as exc:
        raise ProtocolError(f"{worker_dir}: malformed worker command") from exc
    if command_values != {
        "--seed": str(seed), "--group": group, "--episodes": str(episodes_expected),
    }:
        raise ProtocolError(f"{worker_dir}: worker command does not match bucket")
    if not isinstance(manifest.get("started_at"), str) or not isinstance(
        manifest.get("finished_at"), str
    ):
        raise ProtocolError(f"{worker_dir}: missing process start/finish timestamps")
    if manifest.get("safety_abort_reason") is not None:
        raise ProtocolError(f"{worker_dir}: safety-aborted bucket is not formal-complete")
    for name, path in {
        "episodes.json": episodes_path,
        "decision_records.json": decisions_path,
        "metrics.json": metrics_path,
    }.items():
        declared = manifest.get("output_sha256", {}).get(name)
        if declared != sha256(path):
            raise ProtocolError(f"{worker_dir}: {name} hash mismatch")
    if manifest.get("run_log_sha256") != sha256(log_path):
        raise ProtocolError(f"{worker_dir}: run.log hash mismatch")
    model_hash = str(manifest.get("model_file_sha256", ""))
    spec_hash = str(manifest.get("selector_spec_sha256", ""))
    content_hash = str(manifest.get("model_content_sha256", ""))
    for name, value in {
        "model_file_sha256": model_hash,
        "selector_spec_sha256": spec_hash,
        "model_content_sha256": content_hash,
    }.items():
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ProtocolError(f"{worker_dir}: malformed {name}")
    input_hashes = manifest.get("input_sha256")
    if not isinstance(input_hashes, dict) or not input_hashes:
        raise ProtocolError(f"{worker_dir}: missing input hashes")
    if any(
        not isinstance(value, str) or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
        for value in input_hashes.values()
    ):
        raise ProtocolError(f"{worker_dir}: malformed input hash table")
    # Parse but never consume worker summary values.
    load_json(metrics_path)
    episodes = load_json(episodes_path)
    decisions = load_json(decisions_path)
    if not isinstance(episodes, list) or len(episodes) != episodes_expected:
        raise ProtocolError(f"{worker_dir}: raw episode coverage mismatch")
    if not isinstance(decisions, list) or len(decisions) != episodes_expected:
        raise ProtocolError(f"{worker_dir}: raw decision coverage mismatch")
    episodes = [
        _validate_episode(row, seed, group, index)
        for index, row in enumerate(episodes)
    ]
    decisions = [
        _validate_decision(row, seed, group, index, model_hash, content_hash)
        for index, row in enumerate(decisions)
    ]
    return {
        "dir": str(worker_dir),
        "manifest": manifest,
        "episodes": episodes,
        "decisions": decisions,
        "metrics": summarize_episodes(episodes),
        "input_files": {
            str(path): sha256(path) for path in
            (manifest_path, episodes_path, decisions_path, metrics_path, log_path)
        },
    }


def _pair_audit(zero: dict[str, Any], selector: dict[str, Any], seed: int) -> dict[str, Any]:
    obs_max = 0.0
    release_max = 0.0
    for index, (zero_decision, selected_decision, zero_ep, selected_ep) in enumerate(zip(
        zero["decisions"], selector["decisions"], zero["episodes"], selector["episodes"]
    )):
        obs_delta = float(np.max(np.abs(
            np.asarray(zero_decision["policy_observation"], dtype=np.float64)
            - np.asarray(selected_decision["policy_observation"], dtype=np.float64)
        )))
        obs_max = max(obs_max, obs_delta)
        if obs_delta > PAIR_TOLERANCE:
            raise ProtocolError(
                f"seed {seed} episode {index}: decision observation delta={obs_delta:.3e}"
            )
        if zero_decision["first_open_step"] != selected_decision["first_open_step"]:
            raise ProtocolError(f"seed {seed} episode {index}: first-open step mismatch")
        release_a = np.asarray(
            list(zero_ep["release_position"]) + list(zero_ep["release_velocity"])
            + [zero_ep["release_time"]], dtype=np.float64,
        )
        release_b = np.asarray(
            list(selected_ep["release_position"]) + list(selected_ep["release_velocity"])
            + [selected_ep["release_time"]], dtype=np.float64,
        )
        release_delta = float(np.max(np.abs(release_a - release_b)))
        release_max = max(release_max, release_delta)
        if release_delta > PAIR_TOLERANCE:
            raise ProtocolError(
                f"seed {seed} episode {index}: release-event delta={release_delta:.3e}"
            )
    return {
        "episodes": len(zero["episodes"]),
        "decision_observation_max_abs_delta": obs_max,
        "release_event_max_abs_delta": release_max,
        "tolerance": PAIR_TOLERANCE,
        "passed": True,
    }


def load_formal_workers(
    formal_root: str | Path,
    seeds: tuple[int, ...] = FORMAL_SEEDS,
    episodes_expected: int = EPISODES_PER_BUCKET,
) -> tuple[dict[tuple[int, str], dict[str, Any]], dict[str, Any]]:
    formal_root = Path(formal_root).resolve()
    buckets = {
        (seed, group): load_worker_bucket(
            formal_root / str(seed) / group, seed, group, episodes_expected
        )
        for seed in seeds for group in GROUPS
    }
    manifests = [bucket["manifest"] for bucket in buckets.values()]
    for field in (
        "model_file_sha256", "model_content_sha256", "selector_spec_sha256",
        "frozen_protocol", "input_sha256",
    ):
        values = {_canonical(manifest[field]) for manifest in manifests}
        if len(values) != 1:
            raise ProtocolError(f"worker manifests disagree on frozen {field}")
    pairs = {
        str(seed): _pair_audit(buckets[(seed, "zero")], buckets[(seed, "selector")], seed)
        for seed in seeds
    }
    return buckets, pairs


def validate_development_oof_artifact(
    development_path: str | Path, oof_path: str | Path,
) -> dict[str, Any]:
    """Deterministically recompute OOF; a plausible summary alone cannot pass."""
    development_path = Path(development_path).resolve()
    oof_path = Path(oof_path).resolve()
    development = load_json(development_path)
    artifact = load_json(oof_path)
    if development.get("kind") != "exp006_development_first_open_observations":
        raise ProtocolError("development replay kind mismatch")
    if development.get("seed") != 20261116 or development.get("episodes") != 40:
        raise ProtocolError("development replay must be seed 20261116 and 40 episodes")
    if tuple(development.get("feature_indices", ())) != SELECTOR_FEATURE_INDICES:
        raise ProtocolError("development replay feature indices mismatch")
    if tuple(development.get("feature_names", ())) != SELECTOR_FEATURE_NAMES:
        raise ProtocolError("development replay feature names mismatch")
    conditions = development.get("conditions")
    if not isinstance(conditions, dict) or set(conditions) != set(CONDITION_BY_LABEL):
        raise ProtocolError("development replay does not contain exactly 18 conditions")
    raw: dict[str, list[dict[str, Any]]] = {}
    gate_records: dict[str, list[dict[str, Any]]] = {}
    for label in CONDITION_BY_LABEL:
        condition = conditions[label]
        if condition.get("action") != _action_for(label).astype(np.float32).tolist():
            raise ProtocolError(f"development action mapping mismatch for {label}")
        raw[label] = condition.get("episodes")
        gate_records[label] = condition.get("gate_records")
        if not isinstance(raw[label], list) or len(raw[label]) != 40:
            raise ProtocolError(f"development episode coverage mismatch for {label}")
        if not isinstance(gate_records[label], list) or len(gate_records[label]) != 40:
            raise ProtocolError(f"development gate coverage mismatch for {label}")
    expected = cross_validated_observable_selector(
        raw, gate_records, folds=5, ridge_alpha=RIDGE_ALPHA
    )
    core_keys = {
        "protocol", "baseline_metrics", "selected_metrics", "delta_hit15_rate",
        "delta_mean_error_m", "folds", "predictions",
    }
    if any(key not in artifact for key in core_keys):
        raise ProtocolError("OOF artifact is missing deterministic core fields")
    actual_core = {key: artifact[key] for key in core_keys}
    expected_core = {key: expected[key] for key in core_keys}
    if _canonical(actual_core) != _canonical(expected_core):
        raise ProtocolError("OOF artifact differs from deterministic development recomputation")
    development_hash = sha256(development_path)
    if artifact.get("contract") != CONTRACT_ID:
        raise ProtocolError("OOF artifact contract mismatch")
    if artifact.get("development_sha256") != development_hash:
        raise ProtocolError("OOF artifact development hash mismatch")
    if artifact.get("pre_gate_pass") is not observable_pre_gate_passes(expected):
        raise ProtocolError("OOF artifact pre-gate flag differs from recomputation")
    if not observable_pre_gate_passes(expected):
        raise ProtocolError("observable OOF pre-gate did not pass")
    return {
        "development_path": str(development_path),
        "development_sha256": development_hash,
        "oof_path": str(oof_path),
        "oof_sha256": sha256(oof_path),
        "pre_gate_pass": True,
        "recomputed_metrics": {
            "baseline_metrics": expected["baseline_metrics"],
            "selected_metrics": expected["selected_metrics"],
            "delta_hit15_rate": expected["delta_hit15_rate"],
            "delta_mean_error_m": expected["delta_mean_error_m"],
        },
    }


def validate_frozen_model_semantics(
    model: Any, development_path: str | Path, oof_path: str | Path,
) -> dict[str, Any]:
    """Refit deterministically and require the sealed model to be that fit."""
    development = load_json(development_path)
    oof = load_json(oof_path)
    conditions = development.get("conditions", {})
    if set(conditions) != set(CONDITION_BY_LABEL):
        raise ProtocolError("cannot refit: development conditions are incomplete")
    raw = {label: conditions[label]["episodes"] for label in CONDITION_BY_LABEL}
    gates = {label: conditions[label]["gate_records"] for label in CONDITION_BY_LABEL}
    try:
        refit = fit_frozen_model(
            raw, gates, oof, source_inputs=dict(model.source_inputs)
        )
    except Exception as exc:
        raise ProtocolError(f"deterministic frozen-model refit failed: {exc}") from exc
    if _canonical(refit.to_dict()) != _canonical(model.to_dict()):
        raise ProtocolError("sealed selector model differs from deterministic development refit")
    return {
        "passed": True,
        "sealed_model_content_sha256": model.content_sha256(),
        "refit_model_content_sha256": refit.content_sha256(),
    }


def _paired_deltas(
    zero: list[dict[str, Any]], selector: list[dict[str, Any]],
) -> dict[str, Any]:
    zero_metrics = summarize_episodes(zero)
    selector_metrics = summarize_episodes(selector)
    error_deltas = [
        float(selected["landing_error"]) - float(reference["landing_error"])
        for reference, selected in zip(zero, selector)
        if reference["landing_error"] is not None and selected["landing_error"] is not None
    ]
    return {
        "delta_hit15_rate": (
            selector_metrics["hit_15cm_rate"] - zero_metrics["hit_15cm_rate"]
        ),
        "delta_aggregate_mean_error_m": (
            selector_metrics["mean_error"] - zero_metrics["mean_error"]
            if selector_metrics["mean_error"] is not None
            and zero_metrics["mean_error"] is not None else None
        ),
        "paired_valid_landing_episodes": len(error_deltas),
        "paired_valid_landing_coverage": len(error_deltas) / len(zero),
        "paired_mean_error_delta_m": (
            float(np.mean(error_deltas)) if error_deltas else None
        ),
    }


def paired_bootstrap(
    zero: list[dict[str, Any]], selector: list[dict[str, Any]],
    resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    if len(zero) != len(selector) or not zero:
        raise ProtocolError("bootstrap requires non-empty paired episode sets")
    rng = np.random.default_rng(seed)
    hit_delta = np.asarray([
        int(selected["landing_error"] is not None and selected["landing_error"] < 0.15)
        - int(reference["landing_error"] is not None and reference["landing_error"] < 0.15)
        for reference, selected in zip(zero, selector)
    ], dtype=np.float64)
    error_delta = np.asarray([
        float(selected["landing_error"]) - float(reference["landing_error"])
        for reference, selected in zip(zero, selector)
        if reference["landing_error"] is not None and selected["landing_error"] is not None
    ], dtype=np.float64)
    hit_samples = np.empty(resamples, dtype=np.float64)
    error_samples = np.empty(resamples, dtype=np.float64) if error_delta.size else None
    for index in range(resamples):
        hit_samples[index] = hit_delta[
            rng.integers(0, hit_delta.size, size=hit_delta.size)
        ].mean()
        if error_samples is not None:
            error_samples[index] = error_delta[
                rng.integers(0, error_delta.size, size=error_delta.size)
            ].mean()
    hit_ci = np.percentile(hit_samples, [2.5, 97.5])
    error_ci = (
        np.percentile(error_samples, [2.5, 97.5]).tolist()
        if error_samples is not None else None
    )
    return {
        "seed": seed,
        "resamples": resamples,
        "hit15_delta_ci95": hit_ci.tolist(),
        "paired_error_delta_ci95_m": error_ci,
        "paired_valid_landing_episodes": int(error_delta.size),
        "paired_valid_landing_coverage": float(error_delta.size / len(zero)),
        "hit15_delta_samples": hit_samples.tolist(),
        "paired_error_delta_samples_m": (
            error_samples.tolist() if error_samples is not None else []
        ),
    }


def audit_decisions_against_model(
    buckets: Mapping[tuple[int, str], dict[str, Any]], model: Any,
) -> dict[str, Any]:
    """Recompute predictions/range masks from the sealed model, not worker output."""
    audited = 0
    max_prediction_delta = 0.0
    for (seed, group), bucket in buckets.items():
        for index, decision in enumerate(bucket["decisions"]):
            features = np.asarray(decision["selector_features"], dtype=np.float64)
            expected_scores = model.score_candidates(features)
            recorded_scores = decision["candidate_predictions"]
            if [row["label"] for row in expected_scores] != [
                row["label"] for row in recorded_scores
            ]:
                raise ProtocolError(f"{seed}/{group}/{index}: sealed-model candidate order differs")
            for expected, recorded in zip(expected_scores, recorded_scores):
                expected_xy = np.asarray(expected["predicted_landing_xy"], dtype=np.float64)
                recorded_xy = np.asarray(recorded["predicted_landing_xy"], dtype=np.float64)
                delta = max(
                    float(np.max(np.abs(expected_xy - recorded_xy))),
                    abs(float(expected["predicted_error_m"]) - float(recorded["predicted_error_m"])),
                )
                max_prediction_delta = max(max_prediction_delta, delta)
                if delta > 1.0e-12:
                    raise ProtocolError(
                        f"{seed}/{group}/{index}: candidate prediction is not from sealed model"
                    )
            expected_mask = np.logical_or(
                features < model.feature_min, features > model.feature_max
            ).tolist()
            if decision["out_of_development_range"] != expected_mask:
                raise ProtocolError(f"{seed}/{group}/{index}: range mask is not from sealed model")
            if group == "selector":
                label, _xy, _error = model.choose(features)
                if decision["selected_label"] != label:
                    raise ProtocolError(f"{seed}/{group}/{index}: action is not sealed-model output")
            audited += 1
    return {
        "decision_records_audited": audited,
        "candidate_prediction_max_abs_delta": max_prediction_delta,
        "passed": True,
    }


def _selector_diagnostics(
    episodes: list[dict[str, Any]], decisions: list[dict[str, Any]],
) -> dict[str, Any]:
    counts = Counter(str(row["selected_label"]) for row in decisions)
    by_candidate: dict[str, Any] = {}
    calibration = []
    for label in FROZEN_CANDIDATE_LABELS:
        indices = [i for i, row in enumerate(decisions) if row["selected_label"] == label]
        if not indices:
            continue
        selected_episodes = [episodes[i] for i in indices]
        by_candidate[label] = summarize_episodes(selected_episodes)
        for i in indices:
            actual = episodes[i]["landing_error"]
            if actual is None:
                continue
            prediction = next(
                row for row in decisions[i]["candidate_predictions"] if row["label"] == label
            )
            calibration.append(float(prediction["predicted_error_m"]) - float(actual))
    masks = np.asarray([
        row["out_of_development_range"] for row in decisions
    ], dtype=bool)
    return {
        "selection_counts": dict(sorted(counts.items())),
        "per_selected_candidate": by_candidate,
        "out_of_range_episode_rate": float(np.any(masks, axis=1).mean()),
        "out_of_range_per_feature_rate": masks.mean(axis=0).tolist(),
        "prediction_error_minus_actual_mean_m": (
            float(np.mean(calibration)) if calibration else None
        ),
        "prediction_calibration_mae_m": (
            float(np.mean(np.abs(calibration))) if calibration else None
        ),
    }


def aggregate_buckets(
    buckets: Mapping[tuple[int, str], dict[str, Any]],
    pairs: Mapping[str, Any],
    seeds: tuple[int, ...] = FORMAL_SEEDS,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Compute all performance decisions only after hard protocol validation."""
    zero_all: list[dict[str, Any]] = []
    selector_all: list[dict[str, Any]] = []
    selector_decisions: list[dict[str, Any]] = []
    per_seed: dict[str, Any] = {}
    for seed in seeds:
        zero = buckets[(seed, "zero")]["episodes"]
        selector = buckets[(seed, "selector")]["episodes"]
        zero_metrics = summarize_episodes(zero)
        selector_metrics = summarize_episodes(selector)
        deltas = _paired_deltas(zero, selector)
        selector_abs = _gate(selector_metrics, ABSOLUTE_LIMITS)
        selector_safety = _gate(selector_metrics, SAFETY_LIMITS)
        per_seed[str(seed)] = {
            "zero": zero_metrics,
            "selector": selector_metrics,
            "relative": deltas,
            "selector_absolute_gates": selector_abs,
            "selector_absolute_pass": all(selector_abs.values()),
            "selector_safety_pass": all(selector_safety.values()),
        }
        zero_all.extend(zero)
        selector_all.extend(selector)
        selector_decisions.extend(buckets[(seed, "selector")]["decisions"])
    zero_pooled = summarize_episodes(zero_all)
    selector_pooled = summarize_episodes(selector_all)
    pooled_relative = _paired_deltas(zero_all, selector_all)
    bootstrap = paired_bootstrap(
        zero_all, selector_all, resamples=bootstrap_resamples, seed=BOOTSTRAP_SEED
    )
    pooled_abs = _gate(selector_pooled, ABSOLUTE_LIMITS)
    pooled_safety = _gate(selector_pooled, SAFETY_LIMITS)
    seed_absolute_count = sum(row["selector_absolute_pass"] for row in per_seed.values())
    remaining_seed_safety = all(
        row["selector_safety_pass"]
        for row in per_seed.values() if not row["selector_absolute_pass"]
    )
    absolute_pass = (
        all(pooled_abs.values()) and seed_absolute_count >= 2 and remaining_seed_safety
    )
    seed_direction_count = sum(
        row["relative"]["delta_hit15_rate"] > 0.0
        and row["relative"]["delta_aggregate_mean_error_m"] is not None
        and row["relative"]["delta_aggregate_mean_error_m"] < 0.0
        for row in per_seed.values()
    )
    no_seed_harm = all(
        row["relative"]["delta_hit15_rate"] >= -0.05 - 1.0e-12
        and row["relative"]["delta_aggregate_mean_error_m"] is not None
        and row["relative"]["delta_aggregate_mean_error_m"] <= 0.01 + 1.0e-12
        for row in per_seed.values()
    )
    all_selector_safety = all(pooled_safety.values()) and all(
        row["selector_safety_pass"] for row in per_seed.values()
    )
    relative_gates = {
        "pooled_hit15_gain_ge_10pp": pooled_relative["delta_hit15_rate"] >= 0.10 - 1.0e-12,
        "pooled_aggregate_mean_error_gain_ge_002m": (
            pooled_relative["delta_aggregate_mean_error_m"] is not None
            and pooled_relative["delta_aggregate_mean_error_m"] <= -0.02 + 1.0e-12
        ),
        "hit15_bootstrap_ci_lower_gt_zero": bootstrap["hit15_delta_ci95"][0] > 0.0,
        "paired_error_bootstrap_ci_upper_lt_zero": (
            bootstrap["paired_error_delta_ci95_m"] is not None
            and bootstrap["paired_error_delta_ci95_m"][1] < 0.0
        ),
        "at_least_two_seeds_improve_both": seed_direction_count >= 2,
        "no_seed_material_harm": no_seed_harm,
        "selector_safety_all_seeds_and_pooled": all_selector_safety,
        "landing_coverage_drop_le_5pp": (
            selector_pooled["landing_coverage"] - zero_pooled["landing_coverage"]
            >= -0.05 - 1.0e-12
        ),
    }
    relative_pass = all(relative_gates.values())
    unsafe = not all_selector_safety
    if unsafe:
        branch = "unsafe"
    elif absolute_pass and relative_pass:
        branch = "independent_p6_and_relative_pass"
    elif relative_pass:
        branch = "relative_pass_but_p6_fail"
    elif absolute_pass:
        branch = "p6_pass_without_relative_replication"
    else:
        branch = "independent_replication_failed"
    metrics = {
        "contract": CONTRACT_ID,
        "protocol_valid": True,
        "coverage": {
            "seeds": list(seeds), "groups": list(GROUPS),
            "episodes_per_bucket": len(buckets[(seeds[0], "zero")]["episodes"]),
            "bucket_count": len(buckets),
            "zero_pooled_episodes": len(zero_all),
            "selector_pooled_episodes": len(selector_all),
        },
        "pairing": dict(pairs),
        "per_seed": per_seed,
        "pooled": {"zero": zero_pooled, "selector": selector_pooled},
        "relative": {
            **pooled_relative,
            "bootstrap_summary": {
                key: bootstrap[key] for key in (
                    "seed", "resamples", "hit15_delta_ci95",
                    "paired_error_delta_ci95_m", "paired_valid_landing_episodes",
                    "paired_valid_landing_coverage",
                )
            },
            "gates": relative_gates,
            "passed": relative_pass,
        },
        "absolute": {
            "pooled_gates": pooled_abs,
            "seed_absolute_pass_count": seed_absolute_count,
            "remaining_seed_safety_pass": remaining_seed_safety,
            "passed": absolute_pass,
        },
        "selector_diagnostics": _selector_diagnostics(selector_all, selector_decisions),
        "decision": {
            "absolute_pass": absolute_pass,
            "relative_pass": relative_pass,
            "branch": branch,
            "conclusion_label": (
                "Verified within tested center-target setup"
                if branch == "independent_p6_and_relative_pass" else "Supported"
            ),
        },
    }
    pooled_episodes = {"zero": zero_all, "selector": selector_all}
    return metrics, bootstrap, pooled_episodes


def _git_snapshot() -> dict[str, Any]:
    probe = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], cwd=ROOT,
        text=True, capture_output=True,
    )
    if probe.returncode != 0:
        return {"git_available": False}
    return {
        "git_available": True,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "git_dirty": bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True
        )),
    }


def render_report(run_id: str, metrics: Mapping[str, Any], output_dir: Path) -> str:
    decision = metrics["decision"]
    pooled = metrics["pooled"]
    relative = metrics["relative"]
    fmt = lambda value, spec: "n/a" if value is None else format(value, spec)
    lines = [
        "# EXP-006 冻结选择器独立验证报告", "", "## 1. 结论", "",
        f"- 合同：`{CONTRACT_ID}`", f"- run ID：`{run_id}`",
        f"- 结论标签：`{decision['conclusion_label']}`",
        f"- 命中的合同判读分支：`{decision['branch']}`", "",
        "## 2. 覆盖与协议", "",
        "- 六个独立 worker 桶均从原始 episodes/decision records 重新验收。",
        f"- zero / selector pooled：`{pooled['zero']['episodes']}` / `{pooled['selector']['episodes']}` episodes。",
        f"- decision observation 配对：`{'通过' if metrics['protocol_valid'] else '失败'}`。", "",
        "## 3. 主要结果", "",
        "| 指标 | Zero | Selector | 差值 |", "|---|---:|---:|---:|",
        f"| Legal | {pooled['zero']['legal_serve_rate']:.1%} | {pooled['selector']['legal_serve_rate']:.1%} | {pooled['selector']['legal_serve_rate']-pooled['zero']['legal_serve_rate']:+.1%} |",
        f"| Net | {pooled['zero']['net_contact_rate']:.1%} | {pooled['selector']['net_contact_rate']:.1%} | {pooled['selector']['net_contact_rate']-pooled['zero']['net_contact_rate']:+.1%} |",
        f"| Hit@15 | {pooled['zero']['hit_15cm_rate']:.1%} | {pooled['selector']['hit_15cm_rate']:.1%} | {relative['delta_hit15_rate']:+.1%} |",
        f"| Mean error | {fmt(pooled['zero']['mean_error'], '.4f')} m | {fmt(pooled['selector']['mean_error'], '.4f')} m | {fmt(relative['delta_aggregate_mean_error_m'], '+.4f')} m |",
        f"| P90 error | {fmt(pooled['zero']['p90_error'], '.4f')} m | {fmt(pooled['selector']['p90_error'], '.4f')} m | — |", "",
        "## 4. 逐 seed", "",
        "| Seed | ΔHit@15 | Δmean error | Selector absolute | Selector safety |",
        "|---:|---:|---:|:---:|:---:|",
    ]
    for seed, row in metrics["per_seed"].items():
        lines.append(
            f"| {seed} | {row['relative']['delta_hit15_rate']:+.1%} | "
            f"{fmt(row['relative']['delta_aggregate_mean_error_m'], '+.4f')} m | "
            f"{'✓' if row['selector_absolute_pass'] else '✗'} | "
            f"{'✓' if row['selector_safety_pass'] else '✗'} |"
        )
    lines += [
        "", "## 5. 原始证据", "",
        f"- manifest：`{output_dir / 'manifest.json'}`",
        f"- pooled episodes：`{output_dir / 'episodes.json'}`",
        f"- metrics：`{output_dir / 'metrics.json'}`",
        f"- bootstrap：`{output_dir / 'bootstrap.json'}`",
        f"- log：`{output_dir / 'run.log'}`", "",
        "## 6. 已测与未测", "",
        "- 已测：固定中心、冻结 8D 一次性离散 residual selector、三个独立 seed。",
        "- 未测：多目标、连续目标、延迟/感知噪声、sim2sim、真机和 PPO。", "",
        "## 7. 下一步", "",
        f"- 合同分支：`{decision['branch']}`。",
        "- 仅当分支为 `independent_p6_and_relative_pass` 且原始证据通过独立复核时，建议更新 PROJECT_STATUS.md。",
    ]
    return "\n".join(lines) + "\n"


def run_aggregation(formal_root: Path, output_dir: Path, run_id: str) -> dict[str, Any]:
    buckets, pairs = load_formal_workers(formal_root)
    first_manifest = buckets[(FORMAL_SEEDS[0], "zero")]["manifest"]
    model_path = Path(first_manifest["model_path"]).resolve()
    spec_path = Path(first_manifest["selector_spec_path"]).resolve()
    model_hash = first_manifest["model_file_sha256"]
    spec_hash = first_manifest["selector_spec_sha256"]
    selector = load_frozen_selector_from_spec(
        spec_path, expected_spec_sha256=spec_hash, num_envs=1
    )
    if selector.model.artifact_sha256 != model_hash or sha256(model_path) != model_hash:
        raise ProtocolError("sealed model/spec no longer match worker manifests")
    decision_model_audit = audit_decisions_against_model(buckets, selector.model)
    sources = selector.model.source_inputs
    if "development" not in sources or "oof_metrics" not in sources:
        raise ProtocolError("sealed model omits development/OOF source artifacts")
    oof_audit = validate_development_oof_artifact(
        sources["development"]["path"], sources["oof_metrics"]["path"]
    )
    frozen_model_refit_audit = validate_frozen_model_semantics(
        selector.model,
        sources["development"]["path"],
        sources["oof_metrics"]["path"],
    )
    metrics, bootstrap, pooled_episodes = aggregate_buckets(buckets, pairs)
    metrics["upstream_oof_audit"] = oof_audit
    metrics["frozen_model_refit_audit"] = frozen_model_refit_audit
    metrics["sealed_model_decision_audit"] = decision_model_audit
    manifest = {
        "contract": CONTRACT_ID,
        "run_id": run_id,
        "kind": "formal_raw_aggregator",
        "status": "complete",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        "formal_root": str(formal_root.resolve()),
        "model_file_sha256": model_hash,
        "selector_spec_sha256": spec_hash,
        "worker_inputs": {
            f"{seed}/{group}": buckets[(seed, group)]["input_files"]
            for seed in FORMAL_SEEDS for group in GROUPS
        },
        "aggregator_sha256": sha256(Path(__file__).resolve()),
        "contract_sha256": sha256(ROOT / (
            "docs/research_agent/contracts/"
            "EXP-20261116-006-center-frozen-selector-independent-validation.md"
        )),
        **_git_snapshot(),
    }
    dump_json(output_dir / "episodes.json", pooled_episodes)
    dump_json(output_dir / "bootstrap.json", bootstrap)
    dump_json(output_dir / "metrics.json", metrics)
    (output_dir / "report.md").write_text(render_report(run_id, metrics, output_dir))
    manifest["output_sha256"] = {
        name: sha256(output_dir / name)
        for name in ("episodes.json", "bootstrap.json", "metrics.json", "report.md")
    }
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise SystemExit(f"refusing to overwrite existing output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    log_path = output_dir / "run.log"
    manifest_path = output_dir / "manifest.json"
    try:
        manifest = run_aggregation(args.formal_root, output_dir, args.run_id)
        log_path.write_text("EXP-006 formal raw aggregation complete\n")
        manifest["run_log_sha256"] = sha256(log_path)
        dump_json(manifest_path, manifest)
        print(json.dumps({
            "output_dir": str(output_dir), "status": "complete",
            "branch": load_json(output_dir / "metrics.json")["decision"]["branch"],
        }, indent=2))
        return 0
    except Exception as exc:
        log_path.write_text(f"{type(exc).__name__}: {exc}\n")
        dump_json(manifest_path, {
            "contract": CONTRACT_ID,
            "run_id": args.run_id,
            "kind": "formal_raw_aggregator",
            "status": "protocol_invalid",
            "error": f"{type(exc).__name__}: {exc}",
            "run_log_sha256": sha256(log_path),
            **_git_snapshot(),
        })
        print(f"protocol_invalid: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
