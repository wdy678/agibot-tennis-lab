#!/usr/bin/env python3
"""EXP-007 frozen multi-seed selector for the center residual controller.

The runtime boundary is intentionally small: the selector receives only the
public 50-D policy observation, makes one decision on the residual gate's
rising edge, and holds the selected EXP-006 action until the gate closes.  It
never receives an environment object, episode extras, or a landing outcome.

Fitting uses three paired development seeds.  The landing model is a fixed
ridge regression:

* baseline: ``[1, z, z_i*z_j (i <= j)]`` (45 columns for eight features);
* per active action axis: ``[a, a^2, a*z]`` (10 columns).

Hyperparameters are part of the artifact contract, not tunable inputs.  A
candidate-specific uncertainty is the LOSO RMSE of predicted *gain over zero*.
At runtime the conservative gain is ``point_gain - uncertainty``.  Any raw
feature outside the development min/max box, or best conservative gain below
0.01 m, falls back to exact zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]

CONTRACT_ID = "EXP-20261116-007"
CONTRACT_SHA256 = (
    "9bc1f12dbf419ab01a7805a925bd283ce14f7014f951043fdaafd8cdc67ff3bc"
)
MODEL_VERSION = 1
SPEC_VERSION = 1
OBS_DIM = 50
ACTION_DIM = 7
OBS_GATE = 49
SELECTOR_FEATURE_INDICES = (20, 21, 22, 23, 24, 25, 31, 48)
SELECTOR_FEATURE_NAMES = (
    "ball_rel_racket_x_m",
    "ball_rel_racket_y_m",
    "ball_rel_racket_z_m",
    "ball_velocity_racket_x_mps",
    "ball_velocity_racket_y_mps",
    "ball_velocity_racket_z_mps",
    "strike_phase",
    "confirmed_release_speed_mps",
)
TARGET_XY = np.asarray([2.47, 0.0], dtype=np.float64)
RIDGE_ALPHA = 1.0e-2
UNCERTAINTY_LAMBDA = 1.0
MIN_CONSERVATIVE_GAIN_M = 0.01
RESIDUAL_SCALE_RAD = 0.015
CLIP_RESIDUAL = 1.0
DEVELOPMENT_SEEDS = (20261116, 63001, 63002)
DEVELOPMENT_EPISODES_PER_SEED = 40
FORMAL_SEEDS_FORBIDDEN_IN_DEVELOPMENT = frozenset({
    61006, 61007, 61008, 61009, 61010, 61011, 63003,
})

STATE_BASIS_DIM = 1 + 8 + 8 * 9 // 2
EFFECT_BASIS_DIM = 2 + 8


def _condition(label: str, joint_index: int | None, action: float) -> dict[str, Any]:
    return {"label": label, "joint_index": joint_index, "action": float(action)}


# The 18 development conditions are frozen by EXP-006/007.  zero_b is a
# pairing replicate only and is never fitted or deployed as a second action.
DEVELOPMENT_CONDITIONS = (
    _condition("zero_a", None, 0.0),
    _condition("zero_b", None, 0.0),
    *(
        _condition(f"j0_{'p' if a > 0 else 'm'}{int(abs(a)*100):03d}", 0, a)
        for a in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0)
    ),
    *(
        _condition(f"j1_{'p' if a > 0 else 'm'}{int(abs(a)*100):03d}", 1, a)
        for a in (-0.5, -0.25, 0.25, 0.5, 1.0)
    ),
    *(
        _condition(f"j2_{'p' if a > 0 else 'm'}{int(abs(a)*100):03d}", 2, a)
        for a in (-1.0, -0.5, -0.25, 0.25, 0.5)
    ),
)
CONDITION_BY_LABEL = {row["label"]: row for row in DEVELOPMENT_CONDITIONS}
DEVELOPMENT_LABELS = tuple(row["label"] for row in DEVELOPMENT_CONDITIONS)
FIT_LABELS = tuple(label for label in DEVELOPMENT_LABELS if label != "zero_b")

# Exact EXP-006 deployable action bank and order.  j0_p025 and j1_m025 remain
# development probes but are not deployable candidates.
FROZEN_CANDIDATE_LABELS = (
    "zero_a",
    "j0_m100", "j0_m050", "j0_m025", "j0_p050", "j0_p100",
    "j1_m050", "j1_p025", "j1_p050", "j1_p100",
    "j2_m100", "j2_m050", "j2_m025", "j2_p025", "j2_p050",
)

CONTRACT_PATH = ROOT / (
    "docs/research_agent/contracts/"
    "EXP-20261116-007-multiseed-selector-calibration.md"
)
REFERENCE_PATH = ROOT / (
    "artifacts/drop_serve/physical_grasp/"
    "center_reference_natural_arm_swingy_n00358_hitx_n00545.json"
)
CRITICAL_SOURCE_PATHS = {
    "implementation": Path(__file__).resolve(),
    "contract": CONTRACT_PATH,
    "reference": REFERENCE_PATH,
    "baseline": ROOT / "scripts/mujoco_rl/center_residual_baseline.py",
    "base_env": ROOT / (
        "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py"
    ),
    "drop_serve": ROOT / (
        "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py"
    ),
    "drop_serve_cfg": ROOT / (
        "source/agibot_tennis_lab/agibot_tennis_lab/"
        "mujoco_envs/tasks/drop_serve_cfg.py"
    ),
    "physical_scene": ROOT / (
        "deploy/src/models/bin/cfg/model_omnihand/"
        "a3_omnihand_drop_serve_physical_grasp_scene.xml"
    ),
}
REQUIRED_SOURCE_INPUTS = frozenset({
    "development",
    "oof_metrics",
    "exp006_model",
    "exp006_spec",
    *CRITICAL_SOURCE_PATHS,
})


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _strict_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def write_strict_json(path: str | Path, payload: Any) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _validate_source_inputs(
    source_inputs: Mapping[str, Mapping[str, str]],
) -> dict[str, dict[str, str]]:
    missing = REQUIRED_SOURCE_INPUTS - set(source_inputs)
    extra = set(source_inputs) - REQUIRED_SOURCE_INPUTS
    if missing or extra:
        raise ValueError(
            f"EXP-007 source inputs mismatch: missing={sorted(missing)}, "
            f"extra={sorted(extra)}"
        )
    result: dict[str, dict[str, str]] = {}
    for name in sorted(REQUIRED_SOURCE_INPUTS):
        item = source_inputs[name]
        if set(item) != {"path", "sha256"}:
            raise ValueError(f"source input {name} must contain path and sha256 only")
        path = Path(item["path"])
        if not path.is_absolute() or not path.is_file():
            raise ValueError(f"source input {name} is not an absolute existing file")
        actual = _sha256(path)
        if actual != item["sha256"]:
            raise ValueError(
                f"source input hash mismatch for {name}: "
                f"expected {item['sha256']}, got {actual}"
            )
        result[name] = {"path": str(path), "sha256": actual}
    if result["contract"]["sha256"] != CONTRACT_SHA256:
        raise ValueError(
            "EXP-007 contract hash differs from the frozen approved contract: "
            f"expected {CONTRACT_SHA256}, got {result['contract']['sha256']}"
        )
    return result


def _policy_tensor(observation: Any) -> torch.Tensor:
    """Extract the public policy tensor; no environment/extras API is accepted."""
    if isinstance(observation, torch.Tensor):
        policy = observation
    elif isinstance(observation, Mapping) or hasattr(observation, "__getitem__"):
        try:
            policy = observation["policy"]
        except (KeyError, TypeError, IndexError) as exc:
            raise TypeError("observation must contain public 'policy' tensor") from exc
    else:
        raise TypeError("observation must be a Tensor or contain a policy Tensor")
    if not isinstance(policy, torch.Tensor):
        raise TypeError("observation['policy'] must be a Tensor")
    if policy.ndim != 2 or policy.shape[1] != OBS_DIM:
        raise ValueError(f"expected policy observation [N,{OBS_DIM}], got {policy.shape}")
    if not torch.isfinite(policy).all():
        raise ValueError("policy observation contains NaN/Inf")
    return policy


def action_for(label: str) -> np.ndarray:
    if label not in FROZEN_CANDIDATE_LABELS:
        raise ValueError(f"{label!r} is not an EXP-007 deployable candidate")
    spec = CONDITION_BY_LABEL[label]
    action = np.zeros(ACTION_DIM, dtype=np.float32)
    if spec["joint_index"] is not None:
        action[int(spec["joint_index"])] = float(spec["action"])
    return action


def _state_basis(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 8 or not np.all(np.isfinite(z)):
        raise ValueError(f"state features must be finite [N,8], got {z.shape}")
    quadratic = [z[:, i:i + 1] * z[:, j:j + 1]
                 for i in range(8) for j in range(i, 8)]
    result = np.column_stack([np.ones(z.shape[0]), z, *quadratic])
    if result.shape[1] != STATE_BASIS_DIM:
        raise RuntimeError("internal state basis dimension error")
    return result


def _effect_basis(z: np.ndarray, action: float) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 8 or not np.all(np.isfinite(z)):
        raise ValueError(f"effect state features must be finite [N,8], got {z.shape}")
    a = np.full((z.shape[0], 1), float(action), dtype=np.float64)
    result = np.column_stack([a, a * a, a * z])
    if result.shape[1] != EFFECT_BASIS_DIM:
        raise RuntimeError("internal effect basis dimension error")
    return result


def _ridge_fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(f"bad ridge shapes: x={x.shape}, y={y.shape}")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("ridge data contain NaN/Inf")
    penalty = np.eye(x.shape[1], dtype=np.float64) * RIDGE_ALPHA
    # The state-basis intercept is unregularized.  Effect bases have no
    # intercept, so their first coefficient remains regularized.
    if x.shape[1] == STATE_BASIS_DIM:
        penalty[0, 0] = 0.0
    return np.linalg.solve(x.T @ x + penalty, x.T @ y)


def _landing(record: Mapping[str, Any]) -> np.ndarray | None:
    if record.get("landing_error") is None:
        return None
    landing = np.asarray(record.get("landing_xy"), dtype=np.float64)
    error = float(record["landing_error"])
    if landing.shape != (2,) or not np.all(np.isfinite(landing)):
        raise ValueError("finite landing_error requires finite landing_xy[2]")
    if not np.isfinite(error) or error < 0.0:
        raise ValueError("landing_error must be finite and non-negative")
    recomputed = float(np.linalg.norm(landing - TARGET_XY))
    if abs(recomputed - error) > 1.0e-4:
        raise ValueError("landing_error is inconsistent with landing_xy/target")
    return landing


def _normalize_seed_mapping(
    value: Mapping[int | str, Any], name: str
) -> dict[int, Any]:
    result: dict[int, Any] = {}
    for key, item in value.items():
        seed = int(key)
        if seed in result:
            raise ValueError(f"duplicate {name} seed {seed}")
        result[seed] = item
    if tuple(sorted(result)) != tuple(sorted(DEVELOPMENT_SEEDS)):
        raise ValueError(
            f"{name} seeds must be exactly {DEVELOPMENT_SEEDS}, got {sorted(result)}"
        )
    if set(result) & FORMAL_SEEDS_FORBIDDEN_IN_DEVELOPMENT:
        raise ValueError("EXP-006 formal seeds are forbidden in EXP-007 fitting")
    return result


def _ordered_observations(records: Sequence[Mapping[str, Any]]) -> np.ndarray:
    if len(records) != DEVELOPMENT_EPISODES_PER_SEED:
        raise ValueError(
            f"first-open coverage {len(records)}/{DEVELOPMENT_EPISODES_PER_SEED}"
        )
    ordered: dict[int, np.ndarray] = {}
    for item in records:
        if int(item.get("env_id", 0)) != 0:
            raise ValueError("EXP-007 development collection must use num_envs=1")
        index = int(item["episode_index"])
        if index in ordered:
            raise ValueError(f"duplicate first-open episode {index}")
        obs = np.asarray(item["policy_observation"], dtype=np.float64)
        if obs.shape != (OBS_DIM,) or not np.all(np.isfinite(obs)):
            raise ValueError(f"episode {index} has invalid public policy observation")
        if obs[OBS_GATE] <= 0.5:
            raise ValueError(f"episode {index} was not recorded at first-open")
        ordered[index] = obs
    if set(ordered) != set(range(DEVELOPMENT_EPISODES_PER_SEED)):
        raise ValueError("first-open episode indices are incomplete")
    return np.asarray([ordered[i] for i in range(DEVELOPMENT_EPISODES_PER_SEED)])


def _prepare_development(
    raw_by_seed: Mapping[int | str, Mapping[str, Sequence[Mapping[str, Any]]]],
    gate_by_seed: Mapping[int | str, Mapping[str, Sequence[Mapping[str, Any]]]],
) -> tuple[
    dict[int, dict[str, list[dict[str, Any]]]],
    dict[int, np.ndarray],
]:
    raw_input = _normalize_seed_mapping(raw_by_seed, "raw development")
    gate_input = _normalize_seed_mapping(gate_by_seed, "gate development")
    raw: dict[int, dict[str, list[dict[str, Any]]]] = {}
    features: dict[int, np.ndarray] = {}
    for seed in DEVELOPMENT_SEEDS:
        if set(raw_input[seed]) != set(DEVELOPMENT_LABELS):
            raise ValueError(f"seed {seed} raw condition set differs from EXP-007")
        if set(gate_input[seed]) != set(DEVELOPMENT_LABELS):
            raise ValueError(f"seed {seed} gate condition set differs from EXP-007")
        raw[seed] = {}
        observations: dict[str, np.ndarray] = {}
        for label in DEVELOPMENT_LABELS:
            rows = [dict(item) for item in raw_input[seed][label]]
            if len(rows) != DEVELOPMENT_EPISODES_PER_SEED:
                raise ValueError(f"seed {seed}/{label} raw coverage is incomplete")
            # Validate all available landing labels now, before any survivor
            # filtering occurs in the regression.
            for row in rows:
                _landing(row)
            raw[seed][label] = rows
            observations[label] = _ordered_observations(gate_input[seed][label])
        reference = observations["zero_a"]
        for label, value in observations.items():
            delta = float(np.max(np.abs(value - reference)))
            if delta > 1.0e-12:
                raise ValueError(
                    f"seed {seed}/{label} first-open pairing failed: {delta:.3e}"
                )
        features[seed] = reference[:, list(SELECTOR_FEATURE_INDICES)]
    return raw, features


@dataclass(frozen=True)
class _CoreModel:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    feature_min: np.ndarray
    feature_max: np.ndarray
    baseline_coef: np.ndarray
    effect_coefs: dict[int, np.ndarray]

    def standardize(self, feature: np.ndarray) -> np.ndarray:
        feature = np.asarray(feature, dtype=np.float64)
        if feature.shape != (8,) or not np.all(np.isfinite(feature)):
            raise ValueError("selector features must be finite shape (8,)")
        return (feature - self.feature_mean) / self.feature_scale

    def predict_landing(self, feature: np.ndarray, label: str) -> np.ndarray:
        spec = CONDITION_BY_LABEL[label]
        z = self.standardize(feature)[None, :]
        value = _state_basis(z) @ self.baseline_coef
        if spec["joint_index"] is not None:
            value += _effect_basis(z, spec["action"]) @ self.effect_coefs[
                int(spec["joint_index"])
            ]
        return value[0]


def _fit_core(
    raw: Mapping[int, Mapping[str, Sequence[Mapping[str, Any]]]],
    features: Mapping[int, np.ndarray],
    seeds: Sequence[int],
) -> _CoreModel:
    if not seeds:
        raise ValueError("at least one development seed is required")
    unique_features = np.concatenate([features[int(seed)] for seed in seeds], axis=0)
    mean = unique_features.mean(axis=0)
    scale = unique_features.std(axis=0)
    scale[scale < 1.0e-9] = 1.0
    z_by_seed = {seed: (features[seed] - mean) / scale for seed in seeds}

    bx, by = [], []
    for seed in seeds:
        for index, row in enumerate(raw[seed]["zero_a"]):
            landing = _landing(row)
            if landing is not None:
                bx.append(_state_basis(z_by_seed[seed][index:index + 1])[0])
                by.append(landing)
    if len(bx) < 2:
        raise ValueError("insufficient valid zero landing rows")
    baseline_coef = _ridge_fit(np.asarray(bx), np.asarray(by))

    effect_coefs: dict[int, np.ndarray] = {}
    for axis in (0, 1, 2):
        ex, ey = [], []
        for seed in seeds:
            for label in FIT_LABELS:
                spec = CONDITION_BY_LABEL[label]
                if spec["joint_index"] != axis:
                    continue
                for index in range(DEVELOPMENT_EPISODES_PER_SEED):
                    base = _landing(raw[seed]["zero_a"][index])
                    moved = _landing(raw[seed][label][index])
                    if base is None or moved is None:
                        continue
                    ex.append(_effect_basis(
                        z_by_seed[seed][index:index + 1], spec["action"]
                    )[0])
                    ey.append(moved - base)
        if len(ex) < EFFECT_BASIS_DIM:
            raise ValueError(f"axis {axis} has insufficient paired valid outcomes")
        effect_coefs[axis] = _ridge_fit(np.asarray(ex), np.asarray(ey))
    return _CoreModel(
        feature_mean=mean,
        feature_scale=scale,
        feature_min=unique_features.min(axis=0),
        feature_max=unique_features.max(axis=0),
        baseline_coef=baseline_coef,
        effect_coefs=effect_coefs,
    )


def _gain(core: _CoreModel, feature: np.ndarray, label: str) -> float:
    zero_error = float(np.linalg.norm(core.predict_landing(feature, "zero_a") - TARGET_XY))
    candidate_error = float(np.linalg.norm(core.predict_landing(feature, label) - TARGET_XY))
    return zero_error - candidate_error


def _calibrate_gain_uncertainty(
    raw: Mapping[int, Mapping[str, Sequence[Mapping[str, Any]]]],
    features: Mapping[int, np.ndarray],
    seeds: Sequence[int],
) -> dict[str, float]:
    """Candidate LOSO RMSE of predicted gain over the paired zero outcome."""
    seeds = tuple(int(seed) for seed in seeds)
    if len(seeds) < 2:
        raise ValueError("gain uncertainty calibration requires at least two seeds")
    residuals: dict[str, list[float]] = {
        label: [] for label in FROZEN_CANDIDATE_LABELS if label != "zero_a"
    }
    for held_seed in seeds:
        train = tuple(seed for seed in seeds if seed != held_seed)
        core = _fit_core(raw, features, train)
        for index in range(DEVELOPMENT_EPISODES_PER_SEED):
            zero = _landing(raw[held_seed]["zero_a"][index])
            if zero is None:
                continue
            zero_error = float(np.linalg.norm(zero - TARGET_XY))
            feature = features[held_seed][index]
            for label in residuals:
                moved = _landing(raw[held_seed][label][index])
                if moved is None:
                    continue
                actual_gain = zero_error - float(np.linalg.norm(moved - TARGET_XY))
                predicted_gain = _gain(core, feature, label)
                residuals[label].append(actual_gain - predicted_gain)
    result = {"zero_a": 0.0}
    for label, values in residuals.items():
        if not values:
            raise ValueError(f"candidate {label} has no LOSO uncertainty labels")
        array = np.asarray(values, dtype=np.float64)
        result[label] = float(np.sqrt(np.mean(array * array)))
    return result


def _score_core(
    core: _CoreModel,
    gain_uncertainty_m: Mapping[str, float],
    feature: np.ndarray,
) -> list[dict[str, Any]]:
    zero_xy = core.predict_landing(feature, "zero_a")
    zero_error = float(np.linalg.norm(zero_xy - TARGET_XY))
    rows = []
    for label in FROZEN_CANDIDATE_LABELS:
        xy = core.predict_landing(feature, label)
        error = float(np.linalg.norm(xy - TARGET_XY))
        point_gain = zero_error - error
        uncertainty = float(gain_uncertainty_m[label])
        rows.append({
            "label": label,
            "predicted_landing_xy": xy.tolist(),
            "predicted_error_m": error,
            "point_gain_over_zero_m": point_gain,
            "gain_uncertainty_m": uncertainty,
            "conservative_gain_m": point_gain - UNCERTAINTY_LAMBDA * uncertainty,
        })
    return rows


def _choose_core(
    core: _CoreModel,
    gain_uncertainty_m: Mapping[str, float],
    feature: np.ndarray,
) -> dict[str, Any]:
    feature = np.asarray(feature, dtype=np.float64)
    if feature.shape != (8,) or not np.all(np.isfinite(feature)):
        raise ValueError("selector features must be finite shape (8,)")
    outside = np.logical_or(feature < core.feature_min, feature > core.feature_max)
    if np.any(outside):
        return {
            "selected_label": "zero_a",
            "fallback_reason": "ood",
            "out_of_development_range": outside.tolist(),
            "candidate_predictions": [],
            "best_conservative_gain_m": None,
        }
    scores = _score_core(core, gain_uncertainty_m, feature)
    nonzero = [row for row in scores if row["label"] != "zero_a"]
    best = min(
        nonzero,
        key=lambda row: (
            -row["conservative_gain_m"],
            row["predicted_error_m"],
            row["label"],
        ),
    )
    gain = float(best["conservative_gain_m"])
    if gain < MIN_CONSERVATIVE_GAIN_M:
        label, reason = "zero_a", "insufficient_conservative_gain"
    else:
        label, reason = str(best["label"]), None
    return {
        "selected_label": label,
        "fallback_reason": reason,
        "out_of_development_range": outside.tolist(),
        "candidate_predictions": scores,
        "best_conservative_gain_m": gain,
    }


def _metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("cannot summarize an empty record set")
    n = len(records)
    errors = np.asarray([
        float(row["landing_error"])
        for row in records if row.get("landing_error") is not None
    ], dtype=np.float64)
    rate = lambda key: sum(bool(row.get(key, False)) for row in records) / n
    return {
        "episodes": n,
        "valid_landing_episodes": int(errors.size),
        "landing_coverage": float(errors.size / n),
        "contact_rate": float(rate("contact")),
        "legal_serve_rate": float(rate("legal_serve")),
        "net_contact_rate": float(rate("net_contact")),
        "hit_15cm_rate": float(np.count_nonzero(errors < 0.15) / n),
        "hit_20cm_rate": float(np.count_nonzero(errors < 0.20) / n),
        "mean_error": float(errors.mean()) if errors.size else None,
        "p90_error": float(np.quantile(errors, 0.90)) if errors.size else None,
    }


def _candidate_safety(
    raw: Mapping[int, Mapping[str, Sequence[Mapping[str, Any]]]],
) -> dict[str, Any]:
    """Report candidate safety separately by development seed and pooled.

    Keeping both levels is important: a pooled-safe candidate can still fail a
    safety gate on one seed.  The report is descriptive and never drops failed
    episodes from its denominator.
    """

    def summarize(
        rows_by_label: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for label in FROZEN_CANDIDATE_LABELS:
            metrics = _metrics(rows_by_label[label])
            result[label] = {
                "episodes": metrics["episodes"],
                "contact_rate": metrics["contact_rate"],
                "legal_serve_rate": metrics["legal_serve_rate"],
                "net_contact_rate": metrics["net_contact_rate"],
                "safe": bool(
                    metrics["contact_rate"] >= 0.95
                    and metrics["legal_serve_rate"] >= 0.90
                    and metrics["net_contact_rate"] <= 0.05
                ),
            }
        return result

    per_seed = {
        str(seed): summarize({
            label: raw[seed][label] for label in FROZEN_CANDIDATE_LABELS
        })
        for seed in DEVELOPMENT_SEEDS
    }
    pooled_rows = {
        label: [
            row for seed in DEVELOPMENT_SEEDS for row in raw[seed][label]
        ]
        for label in FROZEN_CANDIDATE_LABELS
    }
    return {"per_seed": per_seed, "pooled": summarize(pooled_rows)}


def _validate_candidate_safety(payload: Any) -> dict[str, Any]:
    """Strictly validate the sealed per-seed and pooled safety evidence."""
    if not isinstance(payload, Mapping) or set(payload) != {"per_seed", "pooled"}:
        raise ValueError("development safety must contain per_seed and pooled")
    per_seed = payload["per_seed"]
    pooled = payload["pooled"]
    expected_seed_keys = {str(seed) for seed in DEVELOPMENT_SEEDS}
    if not isinstance(per_seed, Mapping) or set(per_seed) != expected_seed_keys:
        raise ValueError("development safety seed coverage mismatch")

    def validate_group(group: Any, expected_episodes: int, name: str) -> None:
        if not isinstance(group, Mapping) or set(group) != set(FROZEN_CANDIDATE_LABELS):
            raise ValueError(f"development safety candidate coverage mismatch for {name}")
        for label in FROZEN_CANDIDATE_LABELS:
            row = group[label]
            required = {
                "episodes", "contact_rate", "legal_serve_rate",
                "net_contact_rate", "safe",
            }
            if not isinstance(row, Mapping) or set(row) != required:
                raise ValueError(f"malformed development safety row {name}/{label}")
            if type(row["episodes"]) is not int or row["episodes"] != expected_episodes:
                raise ValueError(f"development safety episode count mismatch {name}/{label}")
            rates = [
                float(row["contact_rate"]),
                float(row["legal_serve_rate"]),
                float(row["net_contact_rate"]),
            ]
            if any(not np.isfinite(rate) or rate < 0.0 or rate > 1.0 for rate in rates):
                raise ValueError(f"invalid development safety rate {name}/{label}")
            expected_safe = bool(
                rates[0] >= 0.95 and rates[1] >= 0.90 and rates[2] <= 0.05
            )
            if type(row["safe"]) is not bool or row["safe"] != expected_safe:
                raise ValueError(f"development safety flag mismatch {name}/{label}")

    for seed in DEVELOPMENT_SEEDS:
        validate_group(
            per_seed[str(seed)], DEVELOPMENT_EPISODES_PER_SEED, f"seed/{seed}"
        )
    validate_group(
        pooled,
        len(DEVELOPMENT_SEEDS) * DEVELOPMENT_EPISODES_PER_SEED,
        "pooled",
    )
    # Normalize through strict JSON so the sealed model owns a detached,
    # JSON-compatible copy rather than a mutable caller mapping.
    return json.loads(_strict_json_bytes(payload))


def cross_validated_multiseed_selector(
    raw_by_seed: Mapping[int | str, Mapping[str, Sequence[Mapping[str, Any]]]],
    gate_by_seed: Mapping[int | str, Mapping[str, Sequence[Mapping[str, Any]]]],
) -> dict[str, Any]:
    """Three-fold leave-one-development-seed-out EXP-007 pre-gate."""
    raw, features = _prepare_development(raw_by_seed, gate_by_seed)
    selected_all: list[dict[str, Any]] = []
    baseline_all: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    per_seed: dict[str, Any] = {}
    fallback_counts: dict[str, int] = {}
    calibration_errors: list[float] = []
    for held_seed in DEVELOPMENT_SEEDS:
        train = tuple(seed for seed in DEVELOPMENT_SEEDS if seed != held_seed)
        core = _fit_core(raw, features, train)
        uncertainty = _calibrate_gain_uncertainty(raw, features, train)
        selected_seed = []
        fallback_seed: dict[str, int] = {}
        for index in range(DEVELOPMENT_EPISODES_PER_SEED):
            feature = features[held_seed][index]
            decision = _choose_core(core, uncertainty, feature)
            label = str(decision["selected_label"])
            chosen = dict(raw[held_seed][label][index])
            selected_seed.append(chosen)
            reason = decision["fallback_reason"] or "selected_nonzero"
            fallback_seed[reason] = fallback_seed.get(reason, 0) + 1
            fallback_counts[reason] = fallback_counts.get(reason, 0) + 1
            predicted_error = None
            if decision["candidate_predictions"]:
                score = next(
                    row for row in decision["candidate_predictions"]
                    if row["label"] == label
                )
                predicted_error = float(score["predicted_error_m"])
                if chosen.get("landing_error") is not None:
                    calibration_errors.append(
                        abs(predicted_error - float(chosen["landing_error"]))
                    )
            predictions.append({
                "seed": held_seed,
                "episode_index": index,
                "train_seeds": list(train),
                "features": feature.tolist(),
                **decision,
                "predicted_selected_error_m": predicted_error,
                "actual_selected_error_m": chosen.get("landing_error"),
                "contact": bool(chosen.get("contact", False)),
                "legal_serve": bool(chosen.get("legal_serve", False)),
                "net_contact": bool(chosen.get("net_contact", False)),
            })
        baseline_seed = list(raw[held_seed]["zero_a"])
        baseline_metrics = _metrics(baseline_seed)
        selected_metrics = _metrics(selected_seed)
        delta_mean = (
            selected_metrics["mean_error"] - baseline_metrics["mean_error"]
            if selected_metrics["mean_error"] is not None
            and baseline_metrics["mean_error"] is not None else None
        )
        per_seed[str(held_seed)] = {
            "train_seeds": list(train),
            "baseline_metrics": baseline_metrics,
            "selected_metrics": selected_metrics,
            "delta_hit15_rate": (
                selected_metrics["hit_15cm_rate"] - baseline_metrics["hit_15cm_rate"]
            ),
            "delta_mean_error_m": delta_mean,
            "fallback_counts": fallback_seed,
            "gain_uncertainty_m": uncertainty,
        }
        baseline_all.extend(baseline_seed)
        selected_all.extend(selected_seed)

    baseline_metrics = _metrics(baseline_all)
    selected_metrics = _metrics(selected_all)
    delta_mean = (
        selected_metrics["mean_error"] - baseline_metrics["mean_error"]
        if selected_metrics["mean_error"] is not None
        and baseline_metrics["mean_error"] is not None else None
    )
    improve_both = sum(
        row["delta_hit15_rate"] > 0.0
        and row["delta_mean_error_m"] is not None
        and row["delta_mean_error_m"] < 0.0
        for row in per_seed.values()
    )
    return {
        "contract": CONTRACT_ID,
        "contract_sha256": CONTRACT_SHA256,
        "protocol": {
            "development_seeds": list(DEVELOPMENT_SEEDS),
            "episodes_per_seed": DEVELOPMENT_EPISODES_PER_SEED,
            "folding": "leave_one_seed_out",
            "ridge_alpha": RIDGE_ALPHA,
            "uncertainty_lambda": UNCERTAINTY_LAMBDA,
            "minimum_conservative_gain_m": MIN_CONSERVATIVE_GAIN_M,
            "feature_indices": list(SELECTOR_FEATURE_INDICES),
            "state_basis": "[1,z,z_i*z_j(i<=j)]",
            "state_basis_dim": STATE_BASIS_DIM,
            "effect_basis": "per-axis [a,a^2,a*z8]",
            "effect_basis_dim": EFFECT_BASIS_DIM,
            "ood_policy": "any raw feature outside training min/max -> zero_a",
            "hyperparameter_selection": "none; constants preregistered",
        },
        "baseline_metrics": baseline_metrics,
        "selected_metrics": selected_metrics,
        "delta_hit15_rate": (
            selected_metrics["hit_15cm_rate"] - baseline_metrics["hit_15cm_rate"]
        ),
        "delta_mean_error_m": delta_mean,
        "development_seeds_improve_both": int(improve_both),
        "per_seed": per_seed,
        "fallback_counts": fallback_counts,
        "ood_fallback_rate": float(
            fallback_counts.get("ood", 0) / len(selected_all)
        ),
        "zero_fallback_rate": float(
            (
                fallback_counts.get("ood", 0)
                + fallback_counts.get("insufficient_conservative_gain", 0)
            ) / len(selected_all)
        ),
        "prediction_calibration_mae_m": (
            float(np.mean(calibration_errors)) if calibration_errors else None
        ),
        "candidate_safety": _candidate_safety(raw),
        "predictions": predictions,
    }


def multiseed_pre_gate_passes(result: Mapping[str, Any]) -> bool:
    selected = result.get("selected_metrics", {})
    delta_mean = result.get("delta_mean_error_m")
    return bool(
        float(result.get("delta_hit15_rate", -np.inf)) >= 0.10 - 1.0e-12
        and delta_mean is not None
        and float(delta_mean) <= -0.02 + 1.0e-12
        and float(selected.get("contact_rate", -np.inf)) >= 0.95
        and float(selected.get("legal_serve_rate", -np.inf)) >= 0.90
        and float(selected.get("net_contact_rate", np.inf)) <= 0.05
        and int(result.get("development_seeds_improve_both", -1)) >= 2
    )


def validate_multiseed_oof(result: Mapping[str, Any]) -> None:
    if result.get("contract") != CONTRACT_ID:
        raise ValueError("EXP-007 OOF contract ID mismatch")
    if result.get("contract_sha256") != CONTRACT_SHA256:
        raise ValueError("EXP-007 OOF contract hash mismatch")
    protocol = result.get("protocol", {})
    expected = {
        "development_seeds": list(DEVELOPMENT_SEEDS),
        "episodes_per_seed": DEVELOPMENT_EPISODES_PER_SEED,
        "folding": "leave_one_seed_out",
        "ridge_alpha": RIDGE_ALPHA,
        "uncertainty_lambda": UNCERTAINTY_LAMBDA,
        "minimum_conservative_gain_m": MIN_CONSERVATIVE_GAIN_M,
        "feature_indices": list(SELECTOR_FEATURE_INDICES),
        "state_basis": "[1,z,z_i*z_j(i<=j)]",
        "state_basis_dim": STATE_BASIS_DIM,
        "effect_basis": "per-axis [a,a^2,a*z8]",
        "effect_basis_dim": EFFECT_BASIS_DIM,
        "ood_policy": "any raw feature outside training min/max -> zero_a",
        "hyperparameter_selection": "none; constants preregistered",
    }
    if protocol != expected:
        raise ValueError("EXP-007 OOF protocol differs from the frozen definition")
    predictions = result.get("predictions")
    expected_count = len(DEVELOPMENT_SEEDS) * DEVELOPMENT_EPISODES_PER_SEED
    if not isinstance(predictions, list) or len(predictions) != expected_count:
        raise ValueError("EXP-007 OOF prediction coverage mismatch")
    keys = [(int(row["seed"]), int(row["episode_index"])) for row in predictions]
    expected_keys = [
        (seed, index) for seed in DEVELOPMENT_SEEDS
        for index in range(DEVELOPMENT_EPISODES_PER_SEED)
    ]
    if sorted(keys) != sorted(expected_keys) or len(set(keys)) != expected_count:
        raise ValueError("EXP-007 OOF prediction keys are incomplete or duplicated")
    _validate_candidate_safety(result.get("candidate_safety"))
    if not multiseed_pre_gate_passes(result):
        raise ValueError("EXP-007 multi-seed OOF pre-gate did not pass")


@dataclass(frozen=True)
class MultiseedSelectorModel:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    feature_min: np.ndarray
    feature_max: np.ndarray
    baseline_coef: np.ndarray
    effect_coefs: dict[int, np.ndarray]
    gain_uncertainty_m: dict[str, float]
    development_safety: dict[str, Any]
    development_oof_summary: dict[str, Any]
    source_inputs: dict[str, dict[str, str]]
    target_xy: np.ndarray = field(default_factory=lambda: TARGET_XY.copy())
    version: int = MODEL_VERSION
    artifact_sha256: str | None = field(default=None, compare=False, repr=False)

    def _core(self) -> _CoreModel:
        return _CoreModel(
            self.feature_mean,
            self.feature_scale,
            self.feature_min,
            self.feature_max,
            self.baseline_coef,
            self.effect_coefs,
        )

    def decide(self, feature: np.ndarray) -> dict[str, Any]:
        return _choose_core(self._core(), self.gain_uncertainty_m, feature)

    def predict_landing(self, feature: np.ndarray, label: str) -> np.ndarray:
        if label not in FROZEN_CANDIDATE_LABELS:
            raise ValueError(f"unknown candidate {label!r}")
        return self._core().predict_landing(feature, label)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "contract": CONTRACT_ID,
            "contract_sha256": CONTRACT_SHA256,
            "runtime_input": "first-open public 50-D policy observation only",
            "policy_observation_dim": OBS_DIM,
            "action_dim": ACTION_DIM,
            "feature_indices": list(SELECTOR_FEATURE_INDICES),
            "feature_names": list(SELECTOR_FEATURE_NAMES),
            "gate_index_not_a_feature": OBS_GATE,
            "target_xy": self.target_xy.tolist(),
            "ridge_alpha": RIDGE_ALPHA,
            "uncertainty_lambda": UNCERTAINTY_LAMBDA,
            "minimum_conservative_gain_m": MIN_CONSERVATIVE_GAIN_M,
            "state_basis": "[1,z,z_i*z_j(i<=j)]",
            "state_basis_dim": STATE_BASIS_DIM,
            "effect_basis": "per-axis [a,a^2,a*z8]",
            "effect_basis_dim": EFFECT_BASIS_DIM,
            "feature_mean": self.feature_mean.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "feature_min": self.feature_min.tolist(),
            "feature_max": self.feature_max.tolist(),
            "baseline_coef": self.baseline_coef.tolist(),
            "effect_coefs": {
                str(axis): self.effect_coefs[axis].tolist() for axis in (0, 1, 2)
            },
            "gain_uncertainty_m": json.loads(
                _strict_json_bytes(self.gain_uncertainty_m)
            ),
            "uncertainty_definition": (
                "candidate LOSO RMSE(actual gain over zero - predicted gain over zero)"
            ),
            "development_seeds": list(DEVELOPMENT_SEEDS),
            "development_episodes_per_seed": DEVELOPMENT_EPISODES_PER_SEED,
            "development_conditions": list(DEVELOPMENT_LABELS),
            "fit_conditions": list(FIT_LABELS),
            "candidates": list(FROZEN_CANDIDATE_LABELS),
            "candidate_actions": {
                label: action_for(label).tolist() for label in FROZEN_CANDIDATE_LABELS
            },
            "development_safety": json.loads(
                _strict_json_bytes(self.development_safety)
            ),
            "development_oof_summary": json.loads(
                _strict_json_bytes(self.development_oof_summary)
            ),
            "ood_policy": "any raw feature outside inclusive development min/max -> zero_a",
            "gain_fallback_policy": "best conservative gain < 0.01 m -> zero_a",
            "decision_timing": "first gate-open policy observation; hold until gate closes",
            "gate_duration_policy": "natural release-to-contact gate; observed 5-7 calls, not fixed",
            "residual_scale_rad": RESIDUAL_SCALE_RAD,
            "clip_residual": CLIP_RESIDUAL,
            "source_inputs": json.loads(_strict_json_bytes(self.source_inputs)),
        }

    def content_sha256(self) -> str:
        return hashlib.sha256(_strict_json_bytes(self.to_dict())).hexdigest()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MultiseedSelectorModel":
        required = {
            "version", "contract", "contract_sha256", "runtime_input",
            "policy_observation_dim",
            "action_dim", "feature_indices", "feature_names",
            "gate_index_not_a_feature", "target_xy", "ridge_alpha",
            "uncertainty_lambda", "minimum_conservative_gain_m", "state_basis",
            "state_basis_dim", "effect_basis", "effect_basis_dim", "feature_mean",
            "feature_scale", "feature_min", "feature_max", "baseline_coef",
            "effect_coefs", "gain_uncertainty_m", "uncertainty_definition",
            "development_seeds", "development_episodes_per_seed",
            "development_conditions", "fit_conditions", "candidates",
            "candidate_actions", "development_safety", "development_oof_summary",
            "ood_policy", "gain_fallback_policy", "decision_timing",
            "gate_duration_policy", "residual_scale_rad", "clip_residual",
            "source_inputs",
        }
        missing = required - set(payload)
        if missing:
            raise ValueError(f"EXP-007 model missing fields: {sorted(missing)}")
        exact = {
            "version": MODEL_VERSION,
            "contract": CONTRACT_ID,
            "contract_sha256": CONTRACT_SHA256,
            "runtime_input": "first-open public 50-D policy observation only",
            "policy_observation_dim": OBS_DIM,
            "action_dim": ACTION_DIM,
            "feature_indices": list(SELECTOR_FEATURE_INDICES),
            "feature_names": list(SELECTOR_FEATURE_NAMES),
            "gate_index_not_a_feature": OBS_GATE,
            "ridge_alpha": RIDGE_ALPHA,
            "uncertainty_lambda": UNCERTAINTY_LAMBDA,
            "minimum_conservative_gain_m": MIN_CONSERVATIVE_GAIN_M,
            "state_basis": "[1,z,z_i*z_j(i<=j)]",
            "state_basis_dim": STATE_BASIS_DIM,
            "effect_basis": "per-axis [a,a^2,a*z8]",
            "effect_basis_dim": EFFECT_BASIS_DIM,
            "development_seeds": list(DEVELOPMENT_SEEDS),
            "development_episodes_per_seed": DEVELOPMENT_EPISODES_PER_SEED,
            "development_conditions": list(DEVELOPMENT_LABELS),
            "fit_conditions": list(FIT_LABELS),
            "candidates": list(FROZEN_CANDIDATE_LABELS),
            "uncertainty_definition": (
                "candidate LOSO RMSE(actual gain over zero - predicted gain over zero)"
            ),
            "ood_policy": "any raw feature outside inclusive development min/max -> zero_a",
            "gain_fallback_policy": "best conservative gain < 0.01 m -> zero_a",
            "decision_timing": "first gate-open policy observation; hold until gate closes",
            "gate_duration_policy": "natural release-to-contact gate; observed 5-7 calls, not fixed",
            "residual_scale_rad": RESIDUAL_SCALE_RAD,
            "clip_residual": CLIP_RESIDUAL,
        }
        for key, expected in exact.items():
            if payload.get(key) != expected:
                raise ValueError(f"EXP-007 model field {key} differs from frozen contract")
        target = np.asarray(payload["target_xy"], dtype=np.float64)
        if target.shape != (2,) or not np.array_equal(target, TARGET_XY):
            raise ValueError("EXP-007 fixed target mismatch")

        def array(name: str, shape: tuple[int, ...]) -> np.ndarray:
            value = np.asarray(payload[name], dtype=np.float64)
            if value.shape != shape or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be finite shape {shape}")
            return value

        mean = array("feature_mean", (8,))
        scale = array("feature_scale", (8,))
        minimum = array("feature_min", (8,))
        maximum = array("feature_max", (8,))
        if np.any(scale <= 0.0) or np.any(minimum > maximum):
            raise ValueError("invalid feature scales/ranges")
        baseline = array("baseline_coef", (STATE_BASIS_DIM, 2))
        raw_effects = payload["effect_coefs"]
        if set(raw_effects) != {"0", "1", "2"}:
            raise ValueError("effect coefficients must have axes 0,1,2")
        effects = {
            axis: np.asarray(raw_effects[str(axis)], dtype=np.float64)
            for axis in (0, 1, 2)
        }
        if any(
            value.shape != (EFFECT_BASIS_DIM, 2) or not np.all(np.isfinite(value))
            for value in effects.values()
        ):
            raise ValueError("effect coefficient shape/value mismatch")
        uncertainties = {str(k): float(v) for k, v in payload["gain_uncertainty_m"].items()}
        if set(uncertainties) != set(FROZEN_CANDIDATE_LABELS):
            raise ValueError("gain uncertainty labels differ from candidate bank")
        if any(not np.isfinite(v) or v < 0.0 for v in uncertainties.values()):
            raise ValueError("gain uncertainties must be finite and non-negative")
        if uncertainties["zero_a"] != 0.0:
            raise ValueError("zero_a uncertainty must be exactly zero")
        actions = payload["candidate_actions"]
        if set(actions) != set(FROZEN_CANDIDATE_LABELS):
            raise ValueError("candidate action mapping labels mismatch")
        for label in FROZEN_CANDIDATE_LABELS:
            value = np.asarray(actions[label], dtype=np.float64)
            if value.shape != (ACTION_DIM,) or not np.array_equal(
                value, action_for(label).astype(np.float64)
            ):
                raise ValueError(f"candidate action mapping mismatch for {label}")
        safety = _validate_candidate_safety(payload["development_safety"])
        oof = dict(payload["development_oof_summary"])
        if not bool(oof.get("pre_gate_passed", False)):
            raise ValueError("sealed model does not declare a passed development OOF gate")
        sources = dict(payload["source_inputs"])
        if set(sources) != set(REQUIRED_SOURCE_INPUTS):
            raise ValueError("sealed model source declarations are incomplete")
        for name, item in sources.items():
            if set(item) != {"path", "sha256"}:
                raise ValueError(f"malformed source declaration {name}")
        return cls(
            feature_mean=mean,
            feature_scale=scale,
            feature_min=minimum,
            feature_max=maximum,
            baseline_coef=baseline,
            effect_coefs=effects,
            gain_uncertainty_m=uncertainties,
            development_safety=safety,
            development_oof_summary=oof,
            source_inputs=sources,
            target_xy=target,
            version=int(payload["version"]),
        )

    @classmethod
    def from_file(
        cls, path: str | Path, expected_model_sha256: str
    ) -> "MultiseedSelectorModel":
        path = Path(path).resolve()
        actual = _sha256(path)
        if actual != expected_model_sha256:
            raise ValueError(
                f"EXP-007 model hash mismatch: expected {expected_model_sha256}, got {actual}"
            )
        payload = json.loads(path.read_text())
        model = cls.from_dict(payload)
        verified = _validate_source_inputs(model.source_inputs)
        return replace(model, source_inputs=verified, artifact_sha256=actual)


def fit_frozen_multiseed_model(
    raw_by_seed: Mapping[int | str, Mapping[str, Sequence[Mapping[str, Any]]]],
    gate_by_seed: Mapping[int | str, Mapping[str, Sequence[Mapping[str, Any]]]],
    oof_metrics: Mapping[str, Any],
    source_inputs: Mapping[str, Mapping[str, str]],
) -> MultiseedSelectorModel:
    """Fit once after exact deterministic OOF validation and source sealing."""
    verified_sources = _validate_source_inputs(source_inputs)
    recomputed = cross_validated_multiseed_selector(raw_by_seed, gate_by_seed)
    validate_multiseed_oof(recomputed)
    if _strict_json_bytes(recomputed) != _strict_json_bytes(oof_metrics):
        raise ValueError("supplied EXP-007 OOF differs from deterministic recomputation")
    raw, features = _prepare_development(raw_by_seed, gate_by_seed)
    core = _fit_core(raw, features, DEVELOPMENT_SEEDS)
    uncertainty = _calibrate_gain_uncertainty(raw, features, DEVELOPMENT_SEEDS)
    summary = {
        "pre_gate_passed": True,
        "delta_hit15_rate": float(recomputed["delta_hit15_rate"]),
        "delta_mean_error_m": float(recomputed["delta_mean_error_m"]),
        "development_seeds_improve_both": int(
            recomputed["development_seeds_improve_both"]
        ),
        "ood_fallback_rate": float(recomputed["ood_fallback_rate"]),
        "zero_fallback_rate": float(recomputed["zero_fallback_rate"]),
        "prediction_calibration_mae_m": recomputed["prediction_calibration_mae_m"],
        "oof_content_sha256": hashlib.sha256(_strict_json_bytes(recomputed)).hexdigest(),
    }
    return MultiseedSelectorModel(
        feature_mean=core.feature_mean,
        feature_scale=core.feature_scale,
        feature_min=core.feature_min,
        feature_max=core.feature_max,
        baseline_coef=core.baseline_coef,
        effect_coefs=core.effect_coefs,
        gain_uncertainty_m=uncertainty,
        development_safety=_candidate_safety(raw),
        development_oof_summary=summary,
        source_inputs=verified_sources,
    )


class MultiseedCenterResidualSelector:
    """Observation-only EXP-007 deployment controller.

    The action is held for however many policy calls the physical release to
    contact gate remains open.  EXP-006 evidence shows a natural 5--7 call
    duration, so this class intentionally does not impose a fixed counter.
    """

    def __init__(self, model: MultiseedSelectorModel, num_envs: int = 1):
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.model = model
        self.num_envs = int(num_envs)
        self.model_sha256 = model.artifact_sha256 or model.content_sha256()
        self._latched = np.zeros(self.num_envs, dtype=bool)
        self._held_actions = np.zeros((self.num_envs, ACTION_DIM), dtype=np.float32)
        self._active_records: list[int | None] = [None] * self.num_envs
        self._episode_index = np.zeros(self.num_envs, dtype=np.int64)
        self._policy_call_index = np.zeros(self.num_envs, dtype=np.int64)
        self.decision_records: list[dict[str, Any]] = []

    def __call__(self, observation: Any) -> torch.Tensor:
        policy = _policy_tensor(observation)
        if policy.shape[0] != self.num_envs:
            raise ValueError(
                f"selector configured for {self.num_envs} envs, got {policy.shape[0]}"
            )
        cpu = policy.detach().cpu().numpy().astype(np.float64, copy=False)
        output = np.zeros((self.num_envs, ACTION_DIM), dtype=np.float32)
        for env_id in range(self.num_envs):
            gate_open = bool(cpu[env_id, OBS_GATE] > 0.5)
            if not gate_open:
                if self._latched[env_id]:
                    record_index = self._active_records[env_id]
                    if record_index is None:
                        raise RuntimeError("latched selector has no active decision record")
                    record = self.decision_records[record_index]
                    record["action_end_policy_call_index"] = int(
                        self._policy_call_index[env_id]
                    )
                    record["gate_open_policy_calls"] = int(
                        record["action_end_policy_call_index"]
                        - record["action_start_policy_call_index"]
                    )
                    self._episode_index[env_id] += 1
                self._latched[env_id] = False
                self._held_actions[env_id] = 0.0
                self._active_records[env_id] = None
                self._policy_call_index[env_id] += 1
                continue
            if not self._latched[env_id]:
                feature = cpu[env_id, list(SELECTOR_FEATURE_INDICES)]
                decision = self.model.decide(feature)
                label = str(decision["selected_label"])
                action = action_for(label)
                self._held_actions[env_id] = action
                self._latched[env_id] = True
                self.decision_records.append({
                    "contract": CONTRACT_ID,
                    "episode_index": int(self._episode_index[env_id]),
                    "env_id": env_id,
                    "first_open_policy_call_index": int(
                        self._policy_call_index[env_id]
                    ),
                    "action_start_policy_call_index": int(
                        self._policy_call_index[env_id]
                    ),
                    "action_end_policy_call_index": None,
                    "gate_open_policy_calls": None,
                    "policy_observation": cpu[env_id].tolist(),
                    "feature_indices": list(SELECTOR_FEATURE_INDICES),
                    "selector_features": feature.tolist(),
                    **decision,
                    "selected_action": action.tolist(),
                    "model_sha256": self.model_sha256,
                })
                self._active_records[env_id] = len(self.decision_records) - 1
            output[env_id] = self._held_actions[env_id]
            self._policy_call_index[env_id] += 1
        return torch.as_tensor(output, dtype=policy.dtype, device=policy.device)

    def completed_decision_records(self) -> list[dict[str, Any]]:
        unfinished = [
            row["episode_index"] for row in self.decision_records
            if row["action_end_policy_call_index"] is None
        ]
        if unfinished:
            raise RuntimeError(f"selector decisions still active: {unfinished}")
        return json.loads(json.dumps(self.decision_records, allow_nan=False))


def selector_spec_payload(
    model_path: str | Path, model: MultiseedSelectorModel
) -> dict[str, Any]:
    model_path = Path(model_path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    return {
        "version": SPEC_VERSION,
        "contract": CONTRACT_ID,
        "contract_sha256": CONTRACT_SHA256,
        "model_path": str(model_path),
        "model_sha256": _sha256(model_path),
        "model_content_sha256": model.content_sha256(),
        "source_inputs": model.source_inputs,
        "policy_observation_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
        "feature_indices": list(SELECTOR_FEATURE_INDICES),
        "gate_index": OBS_GATE,
        "target_xy": TARGET_XY.tolist(),
        "ridge_alpha": RIDGE_ALPHA,
        "uncertainty_lambda": UNCERTAINTY_LAMBDA,
        "minimum_conservative_gain_m": MIN_CONSERVATIVE_GAIN_M,
        "candidates": list(FROZEN_CANDIDATE_LABELS),
        "candidate_actions": {
            label: action_for(label).tolist() for label in FROZEN_CANDIDATE_LABELS
        },
        "decision_timing": "first gate-open policy observation; hold until gate closes",
        "gate_duration_policy": "natural release-to-contact gate; observed 5-7 calls, not fixed",
        "residual_scale_rad": RESIDUAL_SCALE_RAD,
        "clip_residual": CLIP_RESIDUAL,
    }


def load_multiseed_selector_from_spec(
    spec_path: str | Path,
    expected_spec_sha256: str,
    num_envs: int = 1,
) -> MultiseedCenterResidualSelector:
    spec_path = Path(spec_path).resolve()
    actual_spec_sha256 = _sha256(spec_path)
    if actual_spec_sha256 != expected_spec_sha256:
        raise ValueError(
            f"EXP-007 spec hash mismatch: expected {expected_spec_sha256}, "
            f"got {actual_spec_sha256}"
        )
    payload = json.loads(spec_path.read_text())
    exact = {
        "version": SPEC_VERSION,
        "contract": CONTRACT_ID,
        "contract_sha256": CONTRACT_SHA256,
        "policy_observation_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
        "feature_indices": list(SELECTOR_FEATURE_INDICES),
        "gate_index": OBS_GATE,
        "target_xy": TARGET_XY.tolist(),
        "ridge_alpha": RIDGE_ALPHA,
        "uncertainty_lambda": UNCERTAINTY_LAMBDA,
        "minimum_conservative_gain_m": MIN_CONSERVATIVE_GAIN_M,
        "candidates": list(FROZEN_CANDIDATE_LABELS),
        "decision_timing": "first gate-open policy observation; hold until gate closes",
        "gate_duration_policy": "natural release-to-contact gate; observed 5-7 calls, not fixed",
        "residual_scale_rad": RESIDUAL_SCALE_RAD,
        "clip_residual": CLIP_RESIDUAL,
    }
    for key, expected in exact.items():
        if payload.get(key) != expected:
            raise ValueError(f"EXP-007 spec field {key} differs from frozen contract")
    model_path = Path(payload.get("model_path", ""))
    if not model_path.is_absolute():
        raise ValueError("EXP-007 spec model path must be absolute")
    model = MultiseedSelectorModel.from_file(
        model_path, expected_model_sha256=str(payload.get("model_sha256", ""))
    )
    if payload.get("model_content_sha256") != model.content_sha256():
        raise ValueError("EXP-007 spec/model content hash mismatch")
    if payload.get("source_inputs") != model.source_inputs:
        raise ValueError("EXP-007 spec/model source declarations differ")
    expected_actions = {
        label: action_for(label).tolist() for label in FROZEN_CANDIDATE_LABELS
    }
    if payload.get("candidate_actions") != expected_actions:
        raise ValueError("EXP-007 spec candidate action mapping mismatch")
    return MultiseedCenterResidualSelector(model, num_envs=num_envs)
