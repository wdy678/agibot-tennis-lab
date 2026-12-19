#!/usr/bin/env python3
"""Fail-closed raw aggregation for EXP-007 held-out formal validation.

The aggregator never trusts worker metrics.  It validates exactly six fresh
worker buckets, recomputes metrics from raw episode records, audits every
decision against the sealed EXP-007 model, verifies pairability, and applies
the preregistered absolute, relative, tail, safety and severe-degradation gates.
"""

from __future__ import annotations

import argparse
from collections import Counter
import datetime as dt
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

from aggregate_center_frozen_selector import (  # noqa: E402
    ProtocolError,
    dump_json,
    load_json,
    sha256,
    summarize_episodes,
)
from eval_exp007_multiseed_selector_worker import validate_oof_pre_gate  # noqa: E402
from multiseed_center_residual_selector import (  # noqa: E402
    ACTION_DIM,
    CONTRACT_ID,
    CONTRACT_PATH,
    CONTRACT_SHA256,
    FROZEN_CANDIDATE_LABELS,
    OBS_DIM,
    OBS_GATE,
    SELECTOR_FEATURE_INDICES,
    TARGET_XY,
    action_for,
    load_multiseed_selector_from_spec,
)


FORMAL_SEEDS = (61009, 61010, 61011)
GROUPS = ("zero", "selector")
EPISODES_PER_BUCKET = 200
BOOTSTRAP_SEED = 62007
BOOTSTRAP_RESAMPLES = 10_000
PAIR_TOLERANCE = 1.0e-12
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


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _check(value: Any, operator: str, limit: float) -> bool:
    if value is None or not math.isfinite(float(value)):
        return False
    return float(value) >= limit if operator == ">=" else float(value) <= limit


def _gate(metrics: Mapping[str, Any], limits: Mapping[str, tuple[str, float]]) -> dict[str, bool]:
    return {
        name: _check(metrics.get(name), operator, limit)
        for name, (operator, limit) in limits.items()
    }


def _finite(value: Any, shape: tuple[int, ...], field: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ProtocolError(f"{field} must be finite shape {shape}")
    return array


def _validate_episode(row: Any, seed: int, group: str, index: int) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise ProtocolError(f"{seed}/{group}/{index}: episode is not an object")
    expected = {
        "contract": CONTRACT_ID, "contract_sha256": CONTRACT_SHA256,
        "seed": seed, "group": group, "episode_index": index,
    }
    if any(row.get(key) != value for key, value in expected.items()):
        raise ProtocolError(f"{seed}/{group}/{index}: episode provenance mismatch")
    for key in ("contact", "net_cross", "landed", "legal_serve", "net_contact"):
        if type(row.get(key)) is not bool:
            raise ProtocolError(f"{seed}/{group}/{index}: {key} is not bool")
    if row.get("physical_grasp") is not True:
        raise ProtocolError(f"{seed}/{group}/{index}: physical_grasp is not true")
    target = _finite(row.get("target_xy"), (2,), "target_xy")
    if not np.allclose(target, TARGET_XY, rtol=0.0, atol=3.0e-7):
        raise ProtocolError(f"{seed}/{group}/{index}: target changed")
    _finite(row.get("release_position"), (3,), "release_position")
    _finite(row.get("release_velocity"), (3,), "release_velocity")
    if not math.isfinite(float(row.get("release_time", float("nan")))):
        raise ProtocolError(f"{seed}/{group}/{index}: release time is not finite")
    landing, error = row.get("landing_xy"), row.get("landing_error")
    if (landing is None) != (error is None):
        raise ProtocolError(f"{seed}/{group}/{index}: landing/error missingness differs")
    if landing is not None:
        xy = _finite(landing, (2,), "landing_xy")
        actual = float(error)
        expected_error = float(np.linalg.norm(xy - target))
        if not math.isfinite(actual) or abs(actual - expected_error) > 2.0e-6:
            raise ProtocolError(f"{seed}/{group}/{index}: landing error mismatch")
    return row


DECISION_KEYS = {
    "contract", "contract_sha256", "seed", "group", "episode_index",
    "first_open_step", "first_open_policy_call_index",
    "action_start_policy_call_index", "action_end_policy_call_index",
    "gate_open_policy_calls", "policy_observation", "feature_indices",
    "selector_features", "out_of_development_range", "selected_label",
    "selector_recommendation_label", "fallback_reason",
    "best_conservative_gain_m", "selected_action", "candidate_predictions",
    "model_sha256", "model_content_sha256", "selector_spec_sha256",
}


def _validate_decision_shape(
    row: Any, seed: int, group: str, index: int,
    model_sha: str, content_sha: str, spec_sha: str,
) -> dict[str, Any]:
    if not isinstance(row, dict) or set(row) != DECISION_KEYS:
        raise ProtocolError(f"{seed}/{group}/{index}: decision schema changed")
    expected = {
        "contract": CONTRACT_ID, "contract_sha256": CONTRACT_SHA256,
        "seed": seed, "group": group, "episode_index": index,
        "model_sha256": model_sha, "model_content_sha256": content_sha,
        "selector_spec_sha256": spec_sha,
    }
    if any(row.get(key) != value for key, value in expected.items()):
        raise ProtocolError(f"{seed}/{group}/{index}: decision provenance/hash mismatch")
    obs = _finite(row.get("policy_observation"), (OBS_DIM,), "policy_observation")
    features = _finite(row.get("selector_features"), (8,), "selector_features")
    if obs[OBS_GATE] <= 0.5 or not np.array_equal(
        features, obs[list(SELECTOR_FEATURE_INDICES)]
    ):
        raise ProtocolError(f"{seed}/{group}/{index}: decision observation invalid")
    if tuple(row.get("feature_indices", ())) != SELECTOR_FEATURE_INDICES:
        raise ProtocolError(f"{seed}/{group}/{index}: feature indices changed")
    for key in (
        "first_open_step", "first_open_policy_call_index",
        "action_start_policy_call_index", "action_end_policy_call_index",
        "gate_open_policy_calls",
    ):
        if type(row.get(key)) is not int or row[key] < 0:
            raise ProtocolError(f"{seed}/{group}/{index}: invalid {key}")
    if (
        row["first_open_policy_call_index"] != row["action_start_policy_call_index"]
        or row["action_end_policy_call_index"] <= row["action_start_policy_call_index"]
        or row["gate_open_policy_calls"]
        != row["action_end_policy_call_index"] - row["action_start_policy_call_index"]
        or row["gate_open_policy_calls"] not in {5, 6, 7}
    ):
        raise ProtocolError(f"{seed}/{group}/{index}: action window invalid")
    return row


def load_worker_bucket(
    worker_dir: Path, seed: int, group: str,
    episodes_expected: int = EPISODES_PER_BUCKET,
) -> dict[str, Any]:
    worker_dir = worker_dir.resolve()
    files = {name: worker_dir / name for name in (
        "manifest.json", "episodes.json", "decision_records.json", "metrics.json", "run.log"
    )}
    manifest = load_json(files["manifest.json"])
    expected = {
        "contract": CONTRACT_ID, "contract_sha256": CONTRACT_SHA256,
        "kind": "exp007_single_seed_single_group_worker", "status": "complete",
        "seed": seed, "group": group, "episodes_requested": episodes_expected,
        "episodes_completed": episodes_expected, "decision_records": episodes_expected,
        "num_envs": 1,
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ProtocolError(f"{worker_dir}: worker manifest coverage/provenance mismatch")
    if manifest.get("safety_abort_reason") is not None:
        raise ProtocolError(f"{worker_dir}: safety-aborted bucket is incomplete")
    if type(manifest.get("pid")) is not int or manifest["pid"] <= 0:
        raise ProtocolError(f"{worker_dir}: invalid worker PID")
    if not isinstance(manifest.get("started_at"), str) or not isinstance(
        manifest.get("finished_at"), str
    ):
        raise ProtocolError(f"{worker_dir}: missing process timestamps")
    if manifest.get("oof_pre_gate", {}).get("pre_gate_passed") is not True:
        raise ProtocolError(f"{worker_dir}: OOF pre-gate is not sealed passed")
    command = shlex.split(str(manifest.get("command", "")))
    try:
        values = {flag: command[command.index(flag) + 1] for flag in (
            "--seed", "--group", "--episodes"
        )}
    except (ValueError, IndexError) as exc:
        raise ProtocolError(f"{worker_dir}: malformed worker command") from exc
    if values != {"--seed": str(seed), "--group": group, "--episodes": str(episodes_expected)}:
        raise ProtocolError(f"{worker_dir}: worker command does not match bucket")
    for name in ("episodes.json", "decision_records.json", "metrics.json"):
        if manifest.get("output_sha256", {}).get(name) != sha256(files[name]):
            raise ProtocolError(f"{worker_dir}: {name} hash mismatch")
    if manifest.get("run_log_sha256") != sha256(files["run.log"]):
        raise ProtocolError(f"{worker_dir}: run.log hash mismatch")
    for key in ("model_file_sha256", "model_content_sha256", "selector_spec_sha256"):
        value = manifest.get(key)
        if not isinstance(value, str) or len(value) != 64:
            raise ProtocolError(f"{worker_dir}: malformed {key}")
    input_hashes = manifest.get("input_sha256")
    if not isinstance(input_hashes, dict) or not input_hashes:
        raise ProtocolError(f"{worker_dir}: missing frozen input hashes")
    for name, declared in input_hashes.items():
        if (
            not isinstance(declared, str) or len(declared) != 64
            or any(char not in "0123456789abcdef" for char in declared)
        ):
            raise ProtocolError(f"{worker_dir}: malformed input hash for {name}")
        path = Path(name)
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file() or sha256(path) != declared:
            raise ProtocolError(f"{worker_dir}: frozen input drifted: {path}")
    episodes = load_json(files["episodes.json"])
    decisions = load_json(files["decision_records.json"])
    load_json(files["metrics.json"])  # existence/strict JSON only; never trusted
    if (
        not isinstance(episodes, list) or not isinstance(decisions, list)
        or len(episodes) != episodes_expected or len(decisions) != episodes_expected
    ):
        raise ProtocolError(f"{worker_dir}: raw coverage mismatch")
    episodes = [_validate_episode(row, seed, group, i) for i, row in enumerate(episodes)]
    decisions = [
        _validate_decision_shape(
            row, seed, group, i, manifest["model_file_sha256"],
            manifest["model_content_sha256"], manifest["selector_spec_sha256"],
        ) for i, row in enumerate(decisions)
    ]
    return {
        "manifest": manifest, "episodes": episodes, "decisions": decisions,
        "metrics": summarize_episodes(episodes),
        "input_files": {str(path): sha256(path) for path in files.values()},
    }


def _pair_audit(zero: Mapping[str, Any], selector: Mapping[str, Any], seed: int) -> dict[str, Any]:
    obs_max = release_max = 0.0
    for index, (a, b, ep_a, ep_b) in enumerate(zip(
        zero["decisions"], selector["decisions"], zero["episodes"], selector["episodes"]
    )):
        obs_delta = float(np.max(np.abs(
            np.asarray(a["policy_observation"]) - np.asarray(b["policy_observation"])
        )))
        obs_max = max(obs_max, obs_delta)
        if obs_delta > PAIR_TOLERANCE or a["first_open_step"] != b["first_open_step"]:
            raise ProtocolError(f"seed {seed} episode {index}: first-open pairing failed")
        release_a = np.asarray(ep_a["release_position"] + ep_a["release_velocity"] + [ep_a["release_time"]])
        release_b = np.asarray(ep_b["release_position"] + ep_b["release_velocity"] + [ep_b["release_time"]])
        delta = float(np.max(np.abs(release_a - release_b)))
        release_max = max(release_max, delta)
        if delta > PAIR_TOLERANCE:
            raise ProtocolError(f"seed {seed} episode {index}: release pairing failed")
    return {
        "episodes": len(zero["episodes"]),
        "decision_observation_max_abs_delta": obs_max,
        "release_event_max_abs_delta": release_max,
        "tolerance": PAIR_TOLERANCE, "passed": True,
    }


def load_formal_workers(formal_root: Path) -> tuple[dict, dict]:
    buckets = {
        (seed, group): load_worker_bucket(
            formal_root / str(seed) / group, seed, group
        ) for seed in FORMAL_SEEDS for group in GROUPS
    }
    manifests = [bucket["manifest"] for bucket in buckets.values()]
    pids = [manifest["pid"] for manifest in manifests]
    if len(set(pids)) != len(pids):
        raise ProtocolError("formal buckets do not prove six independent worker processes")
    for field in (
        "contract_sha256", "model_file_sha256", "model_content_sha256",
        "selector_spec_sha256", "oof_pre_gate", "frozen_protocol", "input_sha256",
    ):
        if len({_canonical(manifest[field]) for manifest in manifests}) != 1:
            raise ProtocolError(f"workers disagree on frozen {field}")
    pairs = {
        str(seed): _pair_audit(buckets[(seed, "zero")], buckets[(seed, "selector")], seed)
        for seed in FORMAL_SEEDS
    }
    return buckets, pairs


def validate_formal_smoke_root(
    smoke_root: Path, formal_root: Path, formal_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Independently revalidate the sealed 63003 x2 smoke before aggregation."""
    smoke_root, formal_root = smoke_root.resolve(), formal_root.resolve()
    if smoke_root == formal_root or smoke_root in formal_root.parents or formal_root in smoke_root.parents:
        raise ProtocolError("formal and smoke bucket roots must be distinct non-nested runs")
    buckets = {
        group: load_worker_bucket(smoke_root / "63003" / group, 63003, group, 2)
        for group in GROUPS
    }
    fields = (
        "model_file_sha256", "model_content_sha256", "selector_spec_sha256",
        "oof_pre_gate", "frozen_protocol", "input_sha256",
    )
    for group, bucket in buckets.items():
        for field in fields:
            if _canonical(bucket["manifest"].get(field)) != _canonical(formal_manifest.get(field)):
                raise ProtocolError(f"63003/{group} smoke {field} differs from formal seal")
    pids = [buckets[group]["manifest"]["pid"] for group in GROUPS]
    if len(set(pids)) != 2:
        raise ProtocolError("63003 smoke buckets lack independent-process evidence")
    return {
        "root": str(smoke_root), "seed": 63003, "episodes_per_bucket": 2,
        "pairing": _pair_audit(buckets["zero"], buckets["selector"], 63003),
        "worker_pids": pids,
        "manifest_sha256": {
            group: sha256(smoke_root / "63003" / group / "manifest.json")
            for group in GROUPS
        },
        "passed": True,
    }


def audit_decisions(buckets: Mapping, model: Any) -> dict[str, Any]:
    counts = Counter()
    fallbacks = Counter()
    audited = 0
    for (seed, group), bucket in buckets.items():
        for index, row in enumerate(bucket["decisions"]):
            features = np.asarray(row["selector_features"], dtype=np.float64)
            expected = model.decide(features)
            recommendation = expected["selected_label"]
            selected = "zero_a" if group == "zero" else recommendation
            if row["selector_recommendation_label"] != recommendation:
                raise ProtocolError(f"{seed}/{group}/{index}: recommendation differs from model")
            if row["selected_label"] != selected:
                raise ProtocolError(f"{seed}/{group}/{index}: selected label differs from model/control")
            if not np.array_equal(
                np.asarray(row["selected_action"]), action_for(selected).astype(np.float64)
            ):
                raise ProtocolError(f"{seed}/{group}/{index}: action mapping differs")
            for key in (
                "out_of_development_range", "fallback_reason",
                "best_conservative_gain_m", "candidate_predictions",
            ):
                if _canonical(row[key]) != _canonical(expected[key]):
                    raise ProtocolError(f"{seed}/{group}/{index}: {key} differs from model")
            if group == "selector":
                counts[selected] += 1
                fallbacks[str(expected["fallback_reason"] or "none")] += 1
            audited += 1
    return {
        "decision_records_audited": audited,
        "selection_counts": dict(sorted(counts.items())),
        "fallback_counts": dict(sorted(fallbacks.items())),
        "passed": True,
    }


def _paired_relative(zero: list[dict], selector: list[dict]) -> dict[str, Any]:
    a, b = summarize_episodes(zero), summarize_episodes(selector)
    return {
        "delta_hit15_rate": b["hit_15cm_rate"] - a["hit_15cm_rate"],
        "delta_aggregate_mean_error_m": (
            b["mean_error"] - a["mean_error"]
            if a["mean_error"] is not None and b["mean_error"] is not None else None
        ),
    }


def paired_bootstrap(
    zero: list[dict], selector: list[dict], *,
    resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    if len(zero) != len(selector) or not zero:
        raise ProtocolError("paired bootstrap requires equal non-empty groups")
    rng = np.random.default_rng(seed)
    n = len(zero)
    zero_hit = np.asarray([
        row["landing_error"] is not None and row["landing_error"] < 0.15 for row in zero
    ], dtype=np.float64)
    selector_hit = np.asarray([
        row["landing_error"] is not None and row["landing_error"] < 0.15 for row in selector
    ], dtype=np.float64)
    dual_error_delta = np.asarray([
        float(selected["landing_error"]) - float(reference["landing_error"])
        for reference, selected in zip(zero, selector)
        if reference["landing_error"] is not None
        and selected["landing_error"] is not None
    ], dtype=np.float64)
    if dual_error_delta.size == 0:
        raise ProtocolError("paired bootstrap has no dual-valid landing pairs")
    hit_samples = np.empty(resamples)
    mean_samples = np.empty(resamples)
    for iteration in range(resamples):
        indices = rng.integers(0, n, size=n)
        hit_samples[iteration] = (selector_hit[indices] - zero_hit[indices]).mean()
        error_indices = rng.integers(
            0, dual_error_delta.size, size=dual_error_delta.size
        )
        mean_samples[iteration] = dual_error_delta[error_indices].mean()
    return {
        "seed": seed, "resamples": resamples,
        "sampling_unit": "paired complete episode index",
        "error_sampling_unit": "dual-valid episode-pair landing-error delta",
        "dual_valid_landing_pairs": int(dual_error_delta.size),
        "dual_valid_landing_coverage": float(dual_error_delta.size / n),
        "percentile_method": "numpy linear",
        "hit15_delta_ci95": np.percentile(
            hit_samples, [2.5, 97.5], method="linear"
        ).tolist(),
        "paired_mean_error_delta_ci95_m": np.percentile(
            mean_samples, [2.5, 97.5], method="linear"
        ).tolist(),
        "hit15_delta_samples": hit_samples.tolist(),
        "paired_mean_error_delta_samples_m": mean_samples.tolist(),
    }


def aggregate_buckets(
    buckets: Mapping, pairs: Mapping[str, Any], *,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    zero_all, selector_all, per_seed = [], [], {}
    for seed in FORMAL_SEEDS:
        zero = buckets[(seed, "zero")]["episodes"]
        selector = buckets[(seed, "selector")]["episodes"]
        zero_metrics, selector_metrics = summarize_episodes(zero), summarize_episodes(selector)
        relative = _paired_relative(zero, selector)
        absolute = _gate(selector_metrics, ABSOLUTE_LIMITS)
        safety = _gate(selector_metrics, SAFETY_LIMITS)
        per_seed[str(seed)] = {
            "zero": zero_metrics, "selector": selector_metrics, "relative": relative,
            "selector_absolute_gates": absolute,
            "selector_absolute_pass": all(absolute.values()),
            "selector_safety_gates": safety,
            "selector_safety_pass": all(safety.values()),
            "severe_degradation_pass": (
                relative["delta_hit15_rate"] >= -0.05 - 1e-12
                and relative["delta_aggregate_mean_error_m"] is not None
                and relative["delta_aggregate_mean_error_m"] <= 0.01 + 1e-12
            ),
        }
        zero_all.extend(zero)
        selector_all.extend(selector)
    zero_pooled, selector_pooled = summarize_episodes(zero_all), summarize_episodes(selector_all)
    relative = _paired_relative(zero_all, selector_all)
    bootstrap = paired_bootstrap(
        zero_all, selector_all, resamples=bootstrap_resamples, seed=BOOTSTRAP_SEED
    )
    pooled_abs, pooled_safety = (
        _gate(selector_pooled, ABSOLUTE_LIMITS), _gate(selector_pooled, SAFETY_LIMITS)
    )
    absolute_count = sum(row["selector_absolute_pass"] for row in per_seed.values())
    absolute_pass = all(pooled_abs.values()) and absolute_count >= 2 and all(
        row["selector_safety_pass"] for row in per_seed.values()
        if not row["selector_absolute_pass"]
    )
    seed_direction_count = sum(
        row["relative"]["delta_hit15_rate"] > 0
        and row["relative"]["delta_aggregate_mean_error_m"] is not None
        and row["relative"]["delta_aggregate_mean_error_m"] < 0
        for row in per_seed.values()
    )
    safety_pass = all(pooled_safety.values()) and all(
        row["selector_safety_pass"] for row in per_seed.values()
    )
    severe_pass = all(row["severe_degradation_pass"] for row in per_seed.values())
    relative_gates = {
        "pooled_hit15_gain_ge_10pp": relative["delta_hit15_rate"] >= 0.10 - 1e-12,
        "pooled_aggregate_mean_error_gain_ge_002m": (
            relative["delta_aggregate_mean_error_m"] is not None
            and relative["delta_aggregate_mean_error_m"] <= -0.02 + 1e-12
        ),
        "hit15_bootstrap_ci_lower_gt_zero": bootstrap["hit15_delta_ci95"][0] > 0,
        "paired_mean_bootstrap_ci_upper_lt_zero": (
            bootstrap["paired_mean_error_delta_ci95_m"][1] < 0
        ),
        "at_least_two_seeds_improve_both": seed_direction_count >= 2,
        "no_seed_severe_degradation": severe_pass,
        "selector_safety_all_seeds_and_pooled": safety_pass,
        "landing_coverage_drop_le_5pp": (
            selector_pooled["landing_coverage"] - zero_pooled["landing_coverage"]
            >= -0.05 - 1e-12
        ),
    }
    relative_pass = all(relative_gates.values())
    if not safety_pass:
        branch = "unsafe"
    elif absolute_pass and relative_pass:
        branch = "calibration_and_p6_pass"
    elif relative_pass:
        branch = "calibration_relative_only"
    else:
        branch = "calibration_failed"
    metrics = {
        "contract": CONTRACT_ID, "contract_sha256": CONTRACT_SHA256,
        "protocol_valid": True,
        "coverage": {
            "seeds": list(FORMAL_SEEDS), "groups": list(GROUPS),
            "episodes_per_bucket": EPISODES_PER_BUCKET, "bucket_count": 6,
            "zero_pooled_episodes": len(zero_all),
            "selector_pooled_episodes": len(selector_all),
        },
        "pairing": dict(pairs), "per_seed": per_seed,
        "pooled": {"zero": zero_pooled, "selector": selector_pooled},
        "relative": {**relative, "bootstrap_summary": {
            key: bootstrap[key] for key in (
                "seed", "resamples", "sampling_unit", "percentile_method",
                "error_sampling_unit", "dual_valid_landing_pairs",
                "dual_valid_landing_coverage", "hit15_delta_ci95",
                "paired_mean_error_delta_ci95_m",
            )
        }, "gates": relative_gates, "passed": relative_pass},
        "absolute": {
            "pooled_gates": pooled_abs, "seed_absolute_pass_count": absolute_count,
            "passed": absolute_pass,
        },
        "decision": {
            "absolute_pass": absolute_pass, "relative_pass": relative_pass,
            "safety_pass": safety_pass, "severe_degradation_pass": severe_pass,
            "branch": branch,
            "conclusion_label": (
                "Verified within tested center-target setup"
                if branch == "calibration_and_p6_pass" else "Supported"
            ),
        },
    }
    episodes = {"zero": zero_all, "selector": selector_all}
    decisions = {
        group: [
            row for seed in FORMAL_SEEDS for row in buckets[(seed, group)]["decisions"]
        ] for group in GROUPS
    }
    return metrics, bootstrap, episodes, decisions


def _git_snapshot() -> dict[str, Any]:
    probe = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=ROOT, capture_output=True)
    if probe.returncode != 0:
        return {"git_available": False}
    return {
        "git_available": True,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)),
    }


def run_aggregation(
    formal_root: Path, smoke_root: Path, output_dir: Path, run_id: str,
) -> dict[str, Any]:
    if sha256(CONTRACT_PATH) != CONTRACT_SHA256:
        raise ProtocolError("EXP-007 contract hash drifted")
    buckets, pairs = load_formal_workers(formal_root)
    first = buckets[(FORMAL_SEEDS[0], "zero")]["manifest"]
    smoke_evidence = validate_formal_smoke_root(smoke_root, formal_root, first)
    model_path = Path(first["model_path"]).resolve()
    spec_path = Path(first["selector_spec_path"]).resolve()
    if sha256(model_path) != first["model_file_sha256"]:
        raise ProtocolError("sealed model changed after workers")
    selector = load_multiseed_selector_from_spec(
        spec_path, first["selector_spec_sha256"], num_envs=1
    )
    oof = validate_oof_pre_gate(selector.model)
    decision_audit = audit_decisions(buckets, selector.model)
    metrics, bootstrap, episodes, decisions = aggregate_buckets(buckets, pairs)
    metrics["upstream_oof_audit"] = oof
    metrics["sealed_model_decision_audit"] = decision_audit
    metrics["formal_smoke_evidence"] = smoke_evidence
    dump_json(output_dir / "episodes.json", episodes)
    dump_json(output_dir / "decision_records.json", decisions)
    dump_json(output_dir / "bootstrap.json", bootstrap)
    dump_json(output_dir / "metrics.json", metrics)
    report = (
        f"# EXP-007 多 seed selector 正式验证\n\n"
        f"- run: `{run_id}`\n- branch: `{metrics['decision']['branch']}`\n"
        f"- conclusion: `{metrics['decision']['conclusion_label']}`\n"
        f"- coverage: 3 seeds × 2 groups × 200 complete episodes\n"
        f"- 未测：多目标、PPO、sim2sim、真机。\n"
    )
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    manifest = {
        "contract": CONTRACT_ID, "contract_sha256": CONTRACT_SHA256,
        "run_id": run_id, "kind": "exp007_formal_raw_aggregator", "status": "complete",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        "formal_root": str(formal_root.resolve()),
        "formal_smoke_evidence": smoke_evidence,
        "model_file_sha256": first["model_file_sha256"],
        "model_content_sha256": first["model_content_sha256"],
        "selector_spec_sha256": first["selector_spec_sha256"],
        "oof_file_sha256": oof["sha256"],
        "oof_content_sha256": oof["content_sha256"],
        "worker_inputs": {
            f"{seed}/{group}": buckets[(seed, group)]["input_files"]
            for seed in FORMAL_SEEDS for group in GROUPS
        },
        "aggregator_sha256": sha256(Path(__file__).resolve()),
        **_git_snapshot(),
    }
    manifest["output_sha256"] = {
        name: sha256(output_dir / name) for name in (
            "episodes.json", "decision_records.json", "bootstrap.json", "metrics.json", "report.md"
        )
    }
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-root", type=Path, required=True)
    parser.add_argument("--smoke-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise SystemExit(f"refusing to overwrite output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    log_path, manifest_path = output_dir / "run.log", output_dir / "manifest.json"
    try:
        manifest = run_aggregation(
            args.formal_root, args.smoke_root, output_dir, args.run_id
        )
        log_path.write_text("EXP-007 formal raw aggregation complete\n", encoding="utf-8")
        manifest["run_log_sha256"] = sha256(log_path)
        dump_json(manifest_path, manifest)
        return 0
    except Exception as exc:
        log_path.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        dump_json(manifest_path, {
            "contract": CONTRACT_ID, "contract_sha256": CONTRACT_SHA256,
            "run_id": args.run_id, "kind": "exp007_formal_raw_aggregator",
            "status": "protocol_invalid", "error": f"{type(exc).__name__}: {exc}",
            "run_log_sha256": sha256(log_path), **_git_snapshot(),
        })
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
