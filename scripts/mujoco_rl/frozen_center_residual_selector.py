#!/usr/bin/env python3
"""Frozen, observation-only selector for the center residual controller.

This module deliberately separates fitting from deployment:

* ``GateObservationRecorder`` records the *policy tensor* on the first frame in
  which the residual gate is open.  It has no environment reference and never
  reads episode extras.
* ``fit_frozen_model`` pairs those recorded observations by episode index with
  the already completed EXP-20261116-005 development outcomes.  Landing values
  are labels used only while fitting.
* ``FrozenCenterResidualSelector`` receives only a 50-D policy observation at
  runtime.  It chooses once on the gate's rising edge, holds that preregistered
  discrete action while the gate remains open, and emits exact zero otherwise.

The deployable feature vector is the eight quantities fixed by EXP-006 on the
first-open policy frame: ball position relative to the racket (20:23), ball
velocity expressed in the racket frame (23:26), strike phase (31), and confirmed
release-speed magnitude (48).  Exact
release position, release velocity vector and release time from episode extras
are intentionally forbidden: none is explicitly present in the policy tensor.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]

OBS_DIM = 50
ACTION_DIM = 7
OBS_GATE = 49
OBS_RELEASE_SPEED = 48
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
RIDGE_ALPHA = 1.0e-3
MODEL_VERSION = 1
SPEC_VERSION = 1
CONTRACT_ID = "EXP-20261116-006"
RESIDUAL_SCALE_RAD = 0.015
CLIP_RESIDUAL = 1.0

CONTRACT_PATH = ROOT / (
    "docs/research_agent/contracts/"
    "EXP-20261116-006-center-frozen-selector-independent-validation.md"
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
        "source/agibot_tennis_lab/agibot_tennis_lab/"
        "mujoco_envs/tasks/drop_serve.py"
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
    "development", "oof_metrics", *CRITICAL_SOURCE_PATHS,
})


def _condition(label: str, joint_index: int | None, action: float) -> dict[str, Any]:
    return {
        "label": label,
        "joint_index": joint_index,
        "action": float(action),
    }


# This is the action registry preregistered by EXP-20261116-005.  The fitter may
# remove a condition that failed the development safety gates, but may not add
# an action or change an amplitude.
PREREGISTERED_CONDITIONS = [
    _condition("zero_a", None, 0.0),
    _condition("zero_b", None, 0.0),
    *[_condition(f"j0_{'p' if a > 0 else 'm'}{int(abs(a)*100):03d}", 0, a)
      for a in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0)],
    *[_condition(f"j1_{'p' if a > 0 else 'm'}{int(abs(a)*100):03d}", 1, a)
      for a in (-0.5, -0.25, 0.25, 0.5, 1.0)],
    *[_condition(f"j2_{'p' if a > 0 else 'm'}{int(abs(a)*100):03d}", 2, a)
      for a in (-1.0, -0.5, -0.25, 0.25, 0.5)],
]
CONDITION_BY_LABEL = {row["label"]: row for row in PREREGISTERED_CONDITIONS}

# EXP-006 section 6.2 freezes this exact order and set.  It must never be
# inferred anew from an independent-seed run.
FROZEN_CANDIDATE_LABELS = (
    "zero_a",
    "j0_m100", "j0_m050", "j0_m025", "j0_p050", "j0_p100",
    "j1_m050", "j1_p025", "j1_p050", "j1_p100",
    "j2_m100", "j2_m050", "j2_m025", "j2_p025", "j2_p050",
)


def _policy_tensor(observation: Any) -> torch.Tensor:
    """Return the public policy tensor; no environment/extras API is accepted."""
    if isinstance(observation, torch.Tensor):
        tensor = observation
    elif isinstance(observation, Mapping) or hasattr(observation, "__getitem__"):
        try:
            tensor = observation["policy"]
        except (KeyError, TypeError, IndexError) as exc:
            raise TypeError("observation must contain the public 'policy' tensor") from exc
    else:
        raise TypeError("observation must be a Tensor or contain a 'policy' Tensor")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("observation['policy'] must be a torch.Tensor")
    if tensor.ndim != 2 or tensor.shape[1] != OBS_DIM:
        raise ValueError(f"expected policy observation [N,{OBS_DIM}], got {tuple(tensor.shape)}")
    if not torch.isfinite(tensor).all():
        raise ValueError("policy observation contains NaN/Inf")
    return tensor


class GateObservationRecorder:
    """Zero-action policy that records each environment's first-open frame.

    The recorder intentionally owns no environment object.  Its only input is
    the same policy observation supplied to a deployable controller.
    """

    def __init__(self, num_envs: int = 1, action: np.ndarray | None = None):
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.num_envs = int(num_envs)
        self._gate_was_open = np.zeros(self.num_envs, dtype=bool)
        self._episode_index = np.zeros(self.num_envs, dtype=np.int64)
        self.records: list[dict[str, Any]] = []
        self._action = np.zeros(ACTION_DIM, dtype=np.float32)
        if action is not None:
            candidate = np.asarray(action, dtype=np.float32)
            if candidate.shape != (ACTION_DIM,) or not np.all(np.isfinite(candidate)):
                raise ValueError(f"action must be finite shape ({ACTION_DIM},)")
            self._action[:] = candidate

    def __call__(self, observation: Any) -> torch.Tensor:
        policy = _policy_tensor(observation)
        if policy.shape[0] != self.num_envs:
            raise ValueError(
                f"recorder configured for {self.num_envs} envs, got {policy.shape[0]}"
            )
        cpu = policy.detach().cpu().numpy().astype(np.float64, copy=False)
        gate = cpu[:, OBS_GATE] > 0.5
        for env_id in range(self.num_envs):
            if gate[env_id] and not self._gate_was_open[env_id]:
                row = cpu[env_id].copy()
                self.records.append({
                    "episode_index": int(self._episode_index[env_id]),
                    "env_id": env_id,
                    "policy_observation": row.tolist(),
                    "selector_features": row[list(SELECTOR_FEATURE_INDICES)].tolist(),
                    "confirmed_release_speed_mps": float(row[OBS_RELEASE_SPEED]),
                })
                self._episode_index[env_id] += 1
            self._gate_was_open[env_id] = bool(gate[env_id])
        output = np.zeros((self.num_envs, ACTION_DIM), dtype=np.float32)
        output[gate] = self._action
        return torch.as_tensor(output, dtype=policy.dtype, device=policy.device)


def _ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(f"bad ridge shapes: x={x.shape}, y={y.shape}")
    penalty = np.eye(x.shape[1], dtype=np.float64) * float(alpha)
    penalty[0, 0] = 0.0  # intercept is not regularized
    return np.linalg.solve(x.T @ x + penalty, x.T @ y)


def _landing(record: Mapping[str, Any]) -> np.ndarray | None:
    if record.get("landing_error") is None:
        return None
    value = np.asarray(record.get("landing_xy"), dtype=np.float64)
    if value.shape != (2,) or not np.all(np.isfinite(value)):
        return None
    return value


def _development_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    if not records:
        raise ValueError("condition has no development episodes")
    total = len(records)
    rate = lambda key: sum(bool(row.get(key, False)) for row in records) / total
    return {
        "episodes": total,
        "contact_rate": rate("contact"),
        "legal_serve_rate": rate("legal_serve"),
        "net_contact_rate": rate("net_contact"),
    }


def _safe(metrics: Mapping[str, float]) -> bool:
    return bool(
        metrics["contact_rate"] >= 0.95
        and metrics["legal_serve_rate"] >= 0.90
        and metrics["net_contact_rate"] <= 0.05
    )


def _base_features(z: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(z.shape[0]), z])


def _effect_features(z: np.ndarray, action: float) -> np.ndarray:
    a = np.full((z.shape[0], 1), float(action), dtype=np.float64)
    a2 = a * a
    # Effect is exactly zero for the zero action, matching EXP-005's model.
    return np.column_stack([a, a2, a * z, a2 * z])


@dataclass(frozen=True)
class FrozenSelectorModel:
    """JSON-serializable fitted model with no runtime outcome dependency."""

    feature_mean: np.ndarray
    feature_scale: np.ndarray
    feature_min: np.ndarray
    feature_max: np.ndarray
    base_coef: np.ndarray
    effect_coefs: dict[int, np.ndarray]
    candidates: tuple[str, ...]
    development_safety: dict[str, dict[str, float]]
    source_inputs: dict[str, dict[str, str]] = field(default_factory=dict)
    target_xy: np.ndarray = field(default_factory=lambda: TARGET_XY.copy())
    ridge_alpha: float = RIDGE_ALPHA
    version: int = MODEL_VERSION
    artifact_sha256: str | None = field(default=None, compare=False, repr=False)

    def _standardize(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float64)
        if features.shape != (len(SELECTOR_FEATURE_INDICES),):
            raise ValueError(f"expected {len(SELECTOR_FEATURE_INDICES)} features")
        if not np.all(np.isfinite(features)):
            raise ValueError("selector features contain NaN/Inf")
        return (features - self.feature_mean) / self.feature_scale

    def predict_landing(self, features: np.ndarray, label: str) -> np.ndarray:
        if label not in self.candidates:
            raise ValueError(f"condition {label!r} is not a frozen safe candidate")
        spec = CONDITION_BY_LABEL[label]
        z = self._standardize(features)[None, :]
        predicted = _base_features(z) @ self.base_coef
        if spec["joint_index"] is not None:
            predicted += _effect_features(z, spec["action"]) @ self.effect_coefs[
                int(spec["joint_index"])
            ]
        return predicted[0]

    def choose(self, features: np.ndarray) -> tuple[str, np.ndarray, float]:
        scored = []
        for label in self.candidates:
            landing_xy = self.predict_landing(features, label)
            error = float(np.linalg.norm(landing_xy - self.target_xy))
            scored.append((error, label, landing_xy))
        error, label, landing_xy = min(scored, key=lambda row: (row[0], row[1]))
        return label, landing_xy, error

    def score_candidates(self, features: np.ndarray) -> list[dict[str, Any]]:
        result = []
        for label in self.candidates:
            landing_xy = self.predict_landing(features, label)
            result.append({
                "label": label,
                "predicted_landing_xy": landing_xy.tolist(),
                "predicted_error_m": float(np.linalg.norm(landing_xy - self.target_xy)),
            })
        return result

    def action_for(self, label: str) -> np.ndarray:
        spec = CONDITION_BY_LABEL[label]
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        if spec["joint_index"] is not None:
            action[int(spec["joint_index"])] = float(spec["action"])
        return action

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "contract": CONTRACT_ID,
            "runtime_input": "first-open 50-D policy observation only",
            "feature_indices": list(SELECTOR_FEATURE_INDICES),
            "feature_names": list(SELECTOR_FEATURE_NAMES),
            "gate_index_not_a_feature": OBS_GATE,
            "target_xy": self.target_xy.tolist(),
            "ridge_alpha": self.ridge_alpha,
            "feature_mean": self.feature_mean.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "feature_min": self.feature_min.tolist(),
            "feature_max": self.feature_max.tolist(),
            "base_coef": self.base_coef.tolist(),
            "effect_coefs": {
                str(axis): coef.tolist() for axis, coef in self.effect_coefs.items()
            },
            "candidates": list(self.candidates),
            "candidate_actions": {
                label: self.action_for(label).tolist() for label in self.candidates
            },
            "development_safety": self.development_safety,
            "source_inputs": self.source_inputs,
            "out_of_range_policy": (
                "deterministic ridge extrapolation; record per-feature range mask; "
                "zero_a remains a scored candidate; no test-time adaptation"
            ),
            "tie_break": "minimum predicted error, then candidate label lexicographic",
            "residual_scale_rad": RESIDUAL_SCALE_RAD,
            "clip_residual": CLIP_RESIDUAL,
        }

    def content_sha256(self) -> str:
        payload = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FrozenSelectorModel":
        required = {
            "version", "contract", "runtime_input", "feature_indices", "feature_names",
            "gate_index_not_a_feature", "target_xy", "ridge_alpha", "feature_mean",
            "feature_scale", "feature_min", "feature_max", "base_coef", "effect_coefs",
            "candidates", "candidate_actions", "development_safety", "source_inputs",
            "residual_scale_rad", "clip_residual",
        }
        missing = sorted(required - set(payload))
        if missing:
            raise ValueError(f"frozen model missing required fields: {missing}")
        if int(payload["version"]) != MODEL_VERSION or payload["contract"] != CONTRACT_ID:
            raise ValueError("frozen model version/contract mismatch")
        if payload["runtime_input"] != "first-open 50-D policy observation only":
            raise ValueError("frozen model runtime input contract mismatch")
        if tuple(payload["feature_indices"]) != SELECTOR_FEATURE_INDICES:
            raise ValueError("frozen model uses a different observation feature contract")
        if tuple(payload["feature_names"]) != SELECTOR_FEATURE_NAMES:
            raise ValueError("frozen model feature names differ from EXP-006")
        if int(payload["gate_index_not_a_feature"]) != OBS_GATE:
            raise ValueError("frozen model gate index mismatch")
        if float(payload["ridge_alpha"]) != RIDGE_ALPHA:
            raise ValueError("frozen model ridge alpha differs from EXP-006")
        if float(payload["residual_scale_rad"]) != RESIDUAL_SCALE_RAD:
            raise ValueError("frozen model residual scale differs from EXP-006")
        if float(payload["clip_residual"]) != CLIP_RESIDUAL:
            raise ValueError("frozen model residual clip differs from EXP-006")
        candidates = tuple(str(label) for label in payload["candidates"])
        if candidates != FROZEN_CANDIDATE_LABELS:
            raise ValueError("frozen model candidate set/order differs from EXP-006")
        def array(name: str, shape: tuple[int, ...]) -> np.ndarray:
            value = np.asarray(payload[name], dtype=np.float64)
            if value.shape != shape or not np.all(np.isfinite(value)):
                raise ValueError(f"frozen model {name} must be finite shape {shape}")
            return value
        feature_mean = array("feature_mean", (len(SELECTOR_FEATURE_INDICES),))
        feature_scale = array("feature_scale", (len(SELECTOR_FEATURE_INDICES),))
        feature_min = array("feature_min", (len(SELECTOR_FEATURE_INDICES),))
        feature_max = array("feature_max", (len(SELECTOR_FEATURE_INDICES),))
        if np.any(feature_scale <= 0.0) or np.any(feature_min > feature_max):
            raise ValueError("frozen model feature ranges/scales are invalid")
        base_coef = array("base_coef", (1 + len(SELECTOR_FEATURE_INDICES), 2))
        effect_coefs = {
                int(axis): np.asarray(coef, dtype=np.float64)
                for axis, coef in payload["effect_coefs"].items()
        }
        if set(effect_coefs) != {0, 1, 2}:
            raise ValueError("frozen model effect axes must be exactly 0,1,2")
        for axis, coef in effect_coefs.items():
            if coef.shape != (2 + 2 * len(SELECTOR_FEATURE_INDICES), 2):
                raise ValueError(f"frozen model effect {axis} has invalid shape")
            if not np.all(np.isfinite(coef)):
                raise ValueError(f"frozen model effect {axis} contains NaN/Inf")
        target_xy = array("target_xy", (2,))
        if not np.array_equal(target_xy, TARGET_XY):
            raise ValueError("frozen model target differs from fixed center target")
        actions = payload["candidate_actions"]
        if set(actions) != set(candidates):
            raise ValueError("candidate action mapping does not match candidates")
        for label in candidates:
            action = np.asarray(actions[label], dtype=np.float64)
            expected = _action_vector(label).astype(np.float64)
            if action.shape != (ACTION_DIM,) or not np.all(np.isfinite(action)):
                raise ValueError(f"candidate action {label} has invalid shape/values")
            if not np.array_equal(action, expected):
                raise ValueError(f"candidate action mapping mismatch for {label}")
        safety = dict(payload["development_safety"])
        if any(label not in safety for label in candidates):
            raise ValueError("frozen model safety table omits a candidate")
        if any(not bool(safety[label].get("safe", False)) for label in candidates):
            raise ValueError("frozen model includes an unsafe candidate")
        return cls(
            feature_mean=feature_mean,
            feature_scale=feature_scale,
            feature_min=feature_min,
            feature_max=feature_max,
            base_coef=base_coef,
            effect_coefs=effect_coefs,
            candidates=candidates,
            development_safety=safety,
            source_inputs=dict(payload.get("source_inputs", {})),
            target_xy=target_xy,
            ridge_alpha=float(payload["ridge_alpha"]),
            version=int(payload["version"]),
        )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        expected_model_sha256: str,
    ) -> "FrozenSelectorModel":
        """Load fail-closed and re-hash the model and every declared input."""
        model_path = Path(path).resolve()
        actual_model_sha256 = _sha256(model_path)
        if actual_model_sha256 != expected_model_sha256:
            raise ValueError(
                "frozen model hash mismatch: "
                f"expected {expected_model_sha256}, got {actual_model_sha256}"
            )
        payload = json.loads(model_path.read_text())
        model = cls.from_dict(payload)
        missing = REQUIRED_SOURCE_INPUTS - set(model.source_inputs)
        if missing:
            raise ValueError(f"frozen model source hash declarations missing: {sorted(missing)}")
        for name, source in model.source_inputs.items():
            if set(source) != {"path", "sha256"}:
                raise ValueError(f"frozen source {name} must contain path and sha256 only")
            source_path = Path(source["path"])
            if not source_path.is_absolute():
                raise ValueError(f"frozen source {name} path must be absolute")
            if not source_path.is_file():
                raise FileNotFoundError(f"frozen source {name} missing: {source_path}")
            actual = _sha256(source_path)
            if actual != source["sha256"]:
                raise ValueError(
                    f"frozen source hash mismatch for {name}: "
                    f"expected {source['sha256']}, got {actual}"
                )
        return replace(model, artifact_sha256=actual_model_sha256)


def _ordered_gate_observations(records: list[dict[str, Any]], episodes: int) -> np.ndarray:
    if len(records) != episodes:
        raise ValueError(f"gate observation coverage {len(records)}/{episodes}")
    by_index: dict[int, dict[str, Any]] = {}
    for row in records:
        if int(row.get("env_id", 0)) != 0:
            raise ValueError("EXP-005 fitting requires the single-env development replay")
        index = int(row["episode_index"])
        if index in by_index:
            raise ValueError(f"duplicate gate observation for episode {index}")
        by_index[index] = row
    if set(by_index) != set(range(episodes)):
        raise ValueError("gate observation episode indices are incomplete")

    observations = []
    for index in range(episodes):
        obs = np.asarray(by_index[index]["policy_observation"], dtype=np.float64)
        if obs.shape != (OBS_DIM,) or not np.all(np.isfinite(obs)):
            raise ValueError(f"invalid policy observation at episode {index}")
        if obs[OBS_GATE] <= 0.5:
            raise ValueError(f"episode {index} was not recorded on an open-gate frame")
        observations.append(obs)
    return np.asarray(observations)


def _paired_condition_observations(
    gate_records: Mapping[str, list[dict[str, Any]]], episodes: int
) -> dict[str, np.ndarray]:
    if set(gate_records) != set(CONDITION_BY_LABEL):
        missing = sorted(set(CONDITION_BY_LABEL) - set(gate_records))
        extra = sorted(set(gate_records) - set(CONDITION_BY_LABEL))
        raise ValueError(f"gate-observation condition mismatch: missing={missing}, extra={extra}")
    ordered = {
        label: _ordered_gate_observations(list(gate_records[label]), episodes)
        for label in CONDITION_BY_LABEL
    }
    zero = ordered["zero_a"]
    for label, observations in ordered.items():
        delta = float(np.max(np.abs(observations - zero)))
        if delta > 1.0e-12:
            raise ValueError(
                f"first-open policy observation pairing failed for {label}: "
                f"max delta={delta:.3e}"
            )
    return ordered


def fit_frozen_model(
    raw: Mapping[str, list[dict[str, Any]]],
    gate_records: Mapping[str, list[dict[str, Any]]],
    oof_metrics: Mapping[str, Any],
    ridge_alpha: float = RIDGE_ALPHA,
    source_inputs: dict[str, dict[str, str]] | None = None,
) -> FrozenSelectorModel:
    """Fit on EXP-005 labels but use only first-open policy features as input."""
    if "zero_a" not in raw:
        raise ValueError("EXP-005 raw data is missing zero_a")
    episodes = len(raw["zero_a"])
    validate_observable_oof(oof_metrics, episodes)
    recomputed_oof = cross_validated_observable_selector(
        raw, gate_records, folds=5, ridge_alpha=ridge_alpha
    )
    oof_core_fields = (
        "protocol", "baseline_metrics", "selected_metrics", "delta_hit15_rate",
        "delta_mean_error_m", "folds", "predictions",
    )
    for field_name in oof_core_fields:
        expected = json.dumps(
            recomputed_oof[field_name], sort_keys=True, allow_nan=False
        )
        supplied = json.dumps(
            oof_metrics.get(field_name), sort_keys=True, allow_nan=False
        )
        if supplied != expected:
            raise ValueError(
                f"EXP-006 observable OOF artifact differs from deterministic "
                f"recomputation in {field_name}"
            )
    if source_inputs is not None:
        missing_sources = REQUIRED_SOURCE_INPUTS - set(source_inputs)
        if missing_sources:
            raise ValueError(
                f"frozen fit source hash declarations missing: {sorted(missing_sources)}"
            )
        for name, source in source_inputs.items():
            if set(source) != {"path", "sha256"}:
                raise ValueError(f"frozen fit source {name} is malformed")
            path = Path(source["path"])
            if not path.is_absolute() or not path.is_file():
                raise ValueError(f"frozen fit source {name} is not an absolute file")
            if _sha256(path) != source["sha256"]:
                raise ValueError(f"frozen fit source hash mismatch for {name}")
    if episodes < len(SELECTOR_FEATURE_INDICES) + 2:
        raise ValueError("too few episodes for the eight-feature model")
    for label in CONDITION_BY_LABEL:
        if label not in raw or len(raw[label]) != episodes:
            raise ValueError(f"EXP-005 coverage missing/incomplete for {label}")

    policy_obs = _paired_condition_observations(gate_records, episodes)["zero_a"]
    features = policy_obs[:, list(SELECTOR_FEATURE_INDICES)]
    feature_mean = features.mean(axis=0)
    feature_scale = features.std(axis=0)
    feature_scale[feature_scale < 1.0e-9] = 1.0
    z = (features - feature_mean) / feature_scale

    # Pairing audit: the public release-speed feature should reproduce the
    # magnitude stored in the development zero-run extras.  The episode value
    # is used only for this development integrity check, never at deployment.
    raw_speeds = np.asarray([
        np.linalg.norm(np.asarray(row["release_velocity"], dtype=np.float64))
        for row in raw["zero_a"]
    ])
    observed_speeds = policy_obs[:, OBS_RELEASE_SPEED]
    max_speed_delta = float(np.max(np.abs(raw_speeds - observed_speeds)))
    if max_speed_delta > 1.0e-5:
        raise ValueError(
            "gate-observation replay does not pair with EXP-005 episodes: "
            f"max release-speed delta={max_speed_delta:.3e}"
        )

    valid_zero = [i for i, row in enumerate(raw["zero_a"]) if _landing(row) is not None]
    if len(valid_zero) <= len(SELECTOR_FEATURE_INDICES):
        raise ValueError("insufficient valid zero landings")
    base_y = np.asarray([_landing(raw["zero_a"][i]) for i in valid_zero])
    base_coef = _ridge_fit(_base_features(z[valid_zero]), base_y, ridge_alpha)

    development_safety: dict[str, dict[str, float]] = {}
    for label, spec in CONDITION_BY_LABEL.items():
        metrics = _development_metrics(raw[label])
        metrics["safe"] = _safe(metrics)
        development_safety[label] = metrics
    unsafe_candidates = [
        label for label in FROZEN_CANDIDATE_LABELS
        if not development_safety[label]["safe"]
    ]
    if unsafe_candidates:
        raise ValueError(
            "EXP-006 candidate safety pre-gate failed for "
            f"{unsafe_candidates}; refusing to fit a frozen model"
        )

    effect_coefs: dict[int, np.ndarray] = {}
    for axis in (0, 1, 2):
        xs, ys = [], []
        for label, spec in CONDITION_BY_LABEL.items():
            if spec["joint_index"] != axis:
                continue
            for index in range(episodes):
                base_xy = _landing(raw["zero_a"][index])
                moved_xy = _landing(raw[label][index])
                if base_xy is None or moved_xy is None:
                    continue
                xs.append(_effect_features(z[index:index + 1], spec["action"])[0])
                ys.append(moved_xy - base_xy)
        if not xs:
            raise ValueError(f"axis {axis} has no paired valid landings")
        effect_coefs[axis] = _ridge_fit(np.asarray(xs), np.asarray(ys), ridge_alpha)

    return FrozenSelectorModel(
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        feature_min=features.min(axis=0),
        feature_max=features.max(axis=0),
        base_coef=base_coef,
        effect_coefs=effect_coefs,
        candidates=FROZEN_CANDIDATE_LABELS,
        development_safety=development_safety,
        source_inputs=dict(source_inputs or {}),
        ridge_alpha=float(ridge_alpha),
    )


def _grouped_folds(episodes: int, folds: int = 5, seed: int = 51005):
    if episodes < folds:
        raise ValueError("episodes must be >= folds")
    order = np.random.default_rng(seed).permutation(episodes)
    result = []
    for fold, test in enumerate(np.array_split(order, folds)):
        test = np.sort(test)
        train = np.asarray(
            sorted(set(range(episodes)) - set(test.tolist())), dtype=np.int64
        )
        result.append((fold, train, test))
    return result


def _summarize_selected(records: list[dict[str, Any]]) -> dict[str, float | int | None]:
    total = len(records)
    errors = np.asarray([
        float(row["landing_error"])
        for row in records if row.get("landing_error") is not None
    ], dtype=np.float64)
    rate = lambda key: sum(bool(row.get(key, False)) for row in records) / total
    return {
        "episodes": total,
        "landing_coverage": float(errors.size / total),
        "contact_rate": rate("contact"),
        "legal_serve_rate": rate("legal_serve"),
        "net_contact_rate": rate("net_contact"),
        "hit_15cm_rate": float(np.count_nonzero(errors < 0.15) / total),
        "hit_20cm_rate": float(np.count_nonzero(errors < 0.20) / total),
        "mean_error": float(errors.mean()) if errors.size else None,
        "p90_error": float(np.percentile(errors, 90)) if errors.size else None,
    }


def _fit_fold_model(
    raw: Mapping[str, list[dict[str, Any]]],
    policy_obs: np.ndarray,
    train: np.ndarray,
    ridge_alpha: float,
) -> FrozenSelectorModel:
    features = policy_obs[:, list(SELECTOR_FEATURE_INDICES)]
    feature_mean = features[train].mean(axis=0)
    feature_scale = features[train].std(axis=0)
    feature_scale[feature_scale < 1.0e-9] = 1.0
    z = (features - feature_mean) / feature_scale

    valid_zero = [int(i) for i in train if _landing(raw["zero_a"][int(i)]) is not None]
    base_y = np.asarray([_landing(raw["zero_a"][i]) for i in valid_zero])
    base_coef = _ridge_fit(_base_features(z[valid_zero]), base_y, ridge_alpha)

    effect_coefs = {}
    for axis in (0, 1, 2):
        xs, ys = [], []
        for label, spec in CONDITION_BY_LABEL.items():
            if spec["joint_index"] != axis:
                continue
            for item in train:
                index = int(item)
                base_xy = _landing(raw["zero_a"][index])
                moved_xy = _landing(raw[label][index])
                if base_xy is None or moved_xy is None:
                    continue
                xs.append(_effect_features(z[index:index + 1], spec["action"])[0])
                ys.append(moved_xy - base_xy)
        effect_coefs[axis] = _ridge_fit(np.asarray(xs), np.asarray(ys), ridge_alpha)

    safety = {}
    candidates = []
    train_indices = [int(i) for i in train]
    for label in FROZEN_CANDIDATE_LABELS:
        metrics = _development_metrics([raw[label][i] for i in train_indices])
        metrics["safe"] = _safe(metrics)
        safety[label] = metrics
        if metrics["safe"]:
            candidates.append(label)
    if "zero_a" not in candidates:
        raise ValueError("zero_a failed a development fold safety gate")
    return FrozenSelectorModel(
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        feature_min=features[train].min(axis=0),
        feature_max=features[train].max(axis=0),
        base_coef=base_coef,
        effect_coefs=effect_coefs,
        candidates=tuple(candidates),
        development_safety=safety,
        ridge_alpha=ridge_alpha,
    )


def cross_validated_observable_selector(
    raw: Mapping[str, list[dict[str, Any]]],
    gate_records: Mapping[str, list[dict[str, Any]]],
    folds: int = 5,
    ridge_alpha: float = RIDGE_ALPHA,
) -> dict[str, Any]:
    """EXP-006 development pre-gate using grouped, observation-only OOF."""
    episodes = len(raw.get("zero_a", []))
    if any(label not in raw or len(raw[label]) != episodes for label in CONDITION_BY_LABEL):
        raise ValueError("incomplete EXP-006 development condition coverage")
    paired = _paired_condition_observations(gate_records, episodes)
    policy_obs = paired["zero_a"]
    selected: list[dict[str, Any] | None] = [None] * episodes
    predictions: list[dict[str, Any] | None] = [None] * episodes
    fold_rows = []
    for fold, train, test in _grouped_folds(episodes, folds=folds):
        model = _fit_fold_model(raw, policy_obs, train, ridge_alpha)
        counts: dict[str, int] = {}
        for item in test:
            index = int(item)
            features = policy_obs[index, list(SELECTOR_FEATURE_INDICES)]
            label, predicted_xy, predicted_error = model.choose(features)
            record = dict(raw[label][index])
            record["selected_condition"] = label
            selected[index] = record
            predictions[index] = {
                "episode_index": index,
                "fold": fold,
                "features": features.tolist(),
                "selected_condition": label,
                "predicted_landing_xy": predicted_xy.tolist(),
                "predicted_error_m": predicted_error,
                "actual_landing_xy": record.get("landing_xy"),
                "actual_error_m": record.get("landing_error"),
                "legal_serve": bool(record.get("legal_serve")),
                "net_contact": bool(record.get("net_contact")),
            }
            counts[label] = counts.get(label, 0) + 1
        fold_rows.append({
            "fold": fold,
            "train_indices": train.tolist(),
            "test_indices": test.tolist(),
            "safe_candidates_from_train": list(model.candidates),
            "selection_counts": counts,
        })
    if any(row is None for row in selected):
        raise RuntimeError("OOF predictions did not cover every episode")
    selected_records = [row for row in selected if row is not None]
    baseline_metrics = _summarize_selected(list(raw["zero_a"]))
    selected_metrics = _summarize_selected(selected_records)
    return {
        "protocol": {
            "folds": folds,
            "fold_seed": 51005,
            "ridge_alpha": ridge_alpha,
            "grouped_by_episode_index": True,
            "feature_indices": list(SELECTOR_FEATURE_INDICES),
            "feature_names": list(SELECTOR_FEATURE_NAMES),
        },
        "baseline_metrics": baseline_metrics,
        "selected_metrics": selected_metrics,
        "delta_hit15_rate": (
            selected_metrics["hit_15cm_rate"] - baseline_metrics["hit_15cm_rate"]
        ),
        "delta_mean_error_m": (
            selected_metrics["mean_error"] - baseline_metrics["mean_error"]
            if selected_metrics["mean_error"] is not None
            and baseline_metrics["mean_error"] is not None else None
        ),
        "folds": fold_rows,
        "predictions": predictions,
    }


def observable_pre_gate_passes(result: Mapping[str, Any]) -> bool:
    selected = result.get("selected_metrics", {})
    delta_mean = result.get("delta_mean_error_m")
    return bool(
        result.get("delta_hit15_rate") is not None
        and float(result["delta_hit15_rate"]) >= 0.10 - 1.0e-12
        and delta_mean is not None
        and float(delta_mean) <= -0.02 + 1.0e-12
        and float(selected.get("legal_serve_rate", -np.inf)) >= 0.90
        and float(selected.get("net_contact_rate", np.inf)) <= 0.05
    )


def validate_observable_oof(result: Mapping[str, Any], episodes: int) -> None:
    """Fail closed unless an exact EXP-006 grouped OOF artifact passed."""
    protocol = result.get("protocol", {})
    if int(protocol.get("folds", -1)) != 5:
        raise ValueError("EXP-006 observable OOF must use five folds")
    if int(protocol.get("fold_seed", -1)) != 51005:
        raise ValueError("EXP-006 observable OOF fold seed mismatch")
    if float(protocol.get("ridge_alpha", np.nan)) != RIDGE_ALPHA:
        raise ValueError("EXP-006 observable OOF ridge alpha mismatch")
    if not bool(protocol.get("grouped_by_episode_index", False)):
        raise ValueError("EXP-006 observable OOF was not grouped by episode")
    if tuple(protocol.get("feature_indices", ())) != SELECTOR_FEATURE_INDICES:
        raise ValueError("EXP-006 observable OOF feature contract mismatch")
    if tuple(protocol.get("feature_names", ())) != SELECTOR_FEATURE_NAMES:
        raise ValueError("EXP-006 observable OOF feature names mismatch")
    predictions = result.get("predictions")
    if not isinstance(predictions, list) or len(predictions) != episodes:
        raise ValueError("EXP-006 observable OOF prediction coverage mismatch")
    indices = [int(row["episode_index"]) for row in predictions]
    if sorted(indices) != list(range(episodes)) or len(set(indices)) != episodes:
        raise ValueError("EXP-006 observable OOF episode indices are invalid")
    if not observable_pre_gate_passes(result):
        raise ValueError("EXP-006 observable OOF pre-gate did not pass")


class FrozenCenterResidualSelector:
    """Stateful observation-only controller for a frozen selector model."""

    def __init__(self, model: FrozenSelectorModel, num_envs: int = 1):
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.model = model
        self.num_envs = int(num_envs)
        self._latched = np.zeros(self.num_envs, dtype=bool)
        self._held_actions = np.zeros((self.num_envs, ACTION_DIM), dtype=np.float32)
        self.selected_labels: list[str | None] = [None] * self.num_envs
        self._policy_call_index = np.zeros(self.num_envs, dtype=np.int64)
        self._episode_index = np.zeros(self.num_envs, dtype=np.int64)
        self._active_record_index: list[int | None] = [None] * self.num_envs
        self.decision_records: list[dict[str, Any]] = []
        self.model_sha256 = model.artifact_sha256 or model.content_sha256()

    def reset(self) -> None:
        self._latched[:] = False
        self._held_actions[:] = 0.0
        self.selected_labels[:] = [None] * self.num_envs
        self._policy_call_index[:] = 0
        self._episode_index[:] = 0
        self._active_record_index[:] = [None] * self.num_envs
        self.decision_records.clear()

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
                # Both pre-release and post-contact observations produce exact
                # zero.  The environment gate is monotonic within an episode,
                # so clearing here also arms the next episode's rising edge.
                if self._latched[env_id]:
                    record_index = self._active_record_index[env_id]
                    if record_index is None:
                        raise RuntimeError("latched selector has no decision record")
                    self.decision_records[record_index][
                        "action_end_policy_call_index"
                    ] = int(self._policy_call_index[env_id])
                    self._episode_index[env_id] += 1
                self._latched[env_id] = False
                self._held_actions[env_id] = 0.0
                self.selected_labels[env_id] = None
                self._active_record_index[env_id] = None
                self._policy_call_index[env_id] += 1
                continue
            if not self._latched[env_id]:
                features = cpu[env_id, list(SELECTOR_FEATURE_INDICES)]
                scores = self.model.score_candidates(features)
                winner = min(
                    scores, key=lambda row: (row["predicted_error_m"], row["label"])
                )
                label = str(winner["label"])
                action = self.model.action_for(label)
                self._held_actions[env_id] = action
                self.selected_labels[env_id] = label
                self._latched[env_id] = True
                outside = np.logical_or(
                    features < self.model.feature_min,
                    features > self.model.feature_max,
                )
                self.decision_records.append({
                    "episode_index": int(self._episode_index[env_id]),
                    "env_id": env_id,
                    "gate_first_open_policy_call_index": int(
                        self._policy_call_index[env_id]
                    ),
                    "action_start_policy_call_index": int(
                        self._policy_call_index[env_id]
                    ),
                    "action_end_policy_call_index": None,
                    "policy_observation": cpu[env_id].tolist(),
                    "feature_indices": list(SELECTOR_FEATURE_INDICES),
                    "features": features.tolist(),
                    "out_of_development_range": outside.tolist(),
                    "candidate_predictions": scores,
                    "selected_condition": label,
                    "action": action.tolist(),
                    "model_sha256": self.model_sha256,
                })
                self._active_record_index[env_id] = len(self.decision_records) - 1
            output[env_id] = self._held_actions[env_id]
            self._policy_call_index[env_id] += 1
        return torch.as_tensor(output, dtype=policy.dtype, device=policy.device)

    def completed_decision_records(self) -> list[dict[str, Any]]:
        """Return JSON-ready records only after every selected action ended."""
        unfinished = [
            row["episode_index"] for row in self.decision_records
            if row["action_end_policy_call_index"] is None
        ]
        if unfinished:
            raise RuntimeError(f"selector decisions still active for episodes {unfinished}")
        # JSON round-trip returns a detached deep copy and rejects NaN/Inf.
        return json.loads(json.dumps(self.decision_records, allow_nan=False))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    """Represent optional non-finite diagnostics as JSON null recursively."""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return value


def _write_strict_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False) + "\n")


def _hashed_source(path: Path) -> dict[str, str]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"required frozen source is missing: {resolved}")
    return {"path": str(resolved), "sha256": _sha256(resolved)}


def selector_spec_payload(model_path: Path, model: FrozenSelectorModel) -> dict[str, Any]:
    """Build the immutable deployment spec after the model file is written."""
    resolved = model_path.resolve()
    model_sha256 = _sha256(resolved)
    return {
        "version": SPEC_VERSION,
        "contract": CONTRACT_ID,
        "model_path": str(resolved),
        "model_sha256": model_sha256,
        "source_inputs": model.source_inputs,
        "policy_observation_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
        "feature_indices": list(SELECTOR_FEATURE_INDICES),
        "feature_names": list(SELECTOR_FEATURE_NAMES),
        "gate_index": OBS_GATE,
        "decision_timing": "first gate-open policy observation; hold until gate closes",
        "candidates": list(FROZEN_CANDIDATE_LABELS),
        "candidate_actions": {
            label: model.action_for(label).tolist() for label in FROZEN_CANDIDATE_LABELS
        },
        "target_xy": TARGET_XY.tolist(),
        "ridge_alpha": RIDGE_ALPHA,
        "residual_scale_rad": RESIDUAL_SCALE_RAD,
        "clip_residual": CLIP_RESIDUAL,
    }


def load_frozen_selector_from_spec(
    spec_path: str | Path,
    expected_spec_sha256: str,
    num_envs: int = 1,
) -> FrozenCenterResidualSelector:
    """Strict deployment entry point: validate spec, model, and source hashes."""
    resolved_spec = Path(spec_path).resolve()
    actual_spec_sha256 = _sha256(resolved_spec)
    if actual_spec_sha256 != expected_spec_sha256:
        raise ValueError(
            "selector spec hash mismatch: "
            f"expected {expected_spec_sha256}, got {actual_spec_sha256}"
        )
    payload = json.loads(resolved_spec.read_text())
    if int(payload.get("version", -1)) != SPEC_VERSION:
        raise ValueError("selector spec version mismatch")
    if payload.get("contract") != CONTRACT_ID:
        raise ValueError("selector spec contract mismatch")
    if int(payload.get("policy_observation_dim", -1)) != OBS_DIM:
        raise ValueError("selector spec policy observation dimension mismatch")
    if int(payload.get("action_dim", -1)) != ACTION_DIM:
        raise ValueError("selector spec action dimension mismatch")
    if tuple(payload.get("feature_indices", ())) != SELECTOR_FEATURE_INDICES:
        raise ValueError("selector spec feature contract mismatch")
    if tuple(payload.get("feature_names", ())) != SELECTOR_FEATURE_NAMES:
        raise ValueError("selector spec feature names mismatch")
    if int(payload.get("gate_index", -1)) != OBS_GATE:
        raise ValueError("selector spec gate index mismatch")
    if tuple(payload.get("candidates", ())) != FROZEN_CANDIDATE_LABELS:
        raise ValueError("selector spec candidate set/order mismatch")
    if float(payload.get("ridge_alpha", np.nan)) != RIDGE_ALPHA:
        raise ValueError("selector spec ridge alpha mismatch")
    if float(payload.get("residual_scale_rad", np.nan)) != RESIDUAL_SCALE_RAD:
        raise ValueError("selector spec residual scale mismatch")
    if float(payload.get("clip_residual", np.nan)) != CLIP_RESIDUAL:
        raise ValueError("selector spec residual clip mismatch")
    target = np.asarray(payload.get("target_xy"), dtype=np.float64)
    if target.shape != (2,) or not np.array_equal(target, TARGET_XY):
        raise ValueError("selector spec fixed target mismatch")
    model_path = Path(payload["model_path"])
    if not model_path.is_absolute():
        raise ValueError("selector spec model path must be absolute")
    model = FrozenSelectorModel.from_file(
        model_path, expected_model_sha256=str(payload["model_sha256"])
    )
    if payload.get("source_inputs") != model.source_inputs:
        raise ValueError("selector spec/model source hash declarations differ")
    expected_actions = {
        label: model.action_for(label).tolist() for label in FROZEN_CANDIDATE_LABELS
    }
    if payload.get("candidate_actions") != expected_actions:
        raise ValueError("selector spec candidate action mapping mismatch")
    return FrozenCenterResidualSelector(model, num_envs=num_envs)


def _action_vector(label: str) -> np.ndarray:
    spec = CONDITION_BY_LABEL[label]
    action = np.zeros(ACTION_DIM, dtype=np.float32)
    if spec["joint_index"] is not None:
        action[int(spec["joint_index"])] = float(spec["action"])
    return action


def collect_gate_observations(
    episodes: int,
    seed: int,
    condition_labels: tuple[str, ...] | None = None,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Replay EXP-006 conditions and capture first-open policy frames."""
    import sys

    sys.path.insert(0, str(ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))
    sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))
    from center_residual_baseline import build_center_cfg, evaluate_policy

    labels = condition_labels or tuple(CONDITION_BY_LABEL)
    if any(label not in CONDITION_BY_LABEL for label in labels):
        raise ValueError("unknown development condition")
    conditions: dict[str, Any] = {}
    for label in labels:
        recorder = GateObservationRecorder(num_envs=1, action=_action_vector(label))
        metrics, completed = evaluate_policy(
            build_center_cfg(num_envs=1),
            episodes,
            policy=recorder,
            max_steps=max(400, episodes * 200),
            seed=seed,
            return_episodes=True,
        )
        if len(recorder.records) != episodes or len(completed) != episodes:
            raise RuntimeError(
                f"{label}: first-open coverage={len(recorder.records)}, "
                f"completed={len(completed)}, expected={episodes}"
            )
        conditions[label] = {
            "action": _action_vector(label).tolist(),
            "metrics": metrics,
            "gate_records": recorder.records,
            "episodes": completed,
        }
        if checkpoint_path is not None:
            _write_strict_json(checkpoint_path, {
                "kind": "exp006_development_first_open_observations",
                "status": "partial",
                "seed": seed,
                "episodes": episodes,
                "feature_indices": list(SELECTOR_FEATURE_INDICES),
                "feature_names": list(SELECTOR_FEATURE_NAMES),
                "conditions": conditions,
            })
    return {
        "kind": "exp006_development_first_open_observations",
        "status": "complete",
        "seed": seed,
        "episodes": episodes,
        "feature_indices": list(SELECTOR_FEATURE_INDICES),
        "feature_names": list(SELECTOR_FEATURE_NAMES),
        "conditions": conditions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    collect = sub.add_parser("collect", help="collect first-open public observations")
    collect.add_argument("--episodes", type=int, default=40)
    collect.add_argument("--seed", type=int, default=20261116)
    collect.add_argument("--output", type=Path, required=True)

    fit = sub.add_parser("fit", help="fit and freeze the observation-only model")
    fit.add_argument("--development", type=Path, required=True)
    fit.add_argument("--oof-metrics", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--spec-output", type=Path, required=True)

    oof = sub.add_parser("oof", help="run grouped observable-feature OOF")
    oof.add_argument("--development", type=Path, required=True)
    oof.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    outputs = [args.output]
    if args.command == "fit":
        outputs.append(args.spec_output)
    existing = [path for path in outputs if path.exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite {existing}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "fit":
        args.spec_output.parent.mkdir(parents=True, exist_ok=True)

    if args.command == "collect":
        payload = collect_gate_observations(
            args.episodes, args.seed, checkpoint_path=args.output
        )
        _write_strict_json(args.output, payload)
    elif args.command == "oof":
        development = json.loads(args.development.read_text())
        if development.get("seed") != 20261116 or development.get("episodes") != 40:
            raise SystemExit("EXP-006 OOF requires seed 20261116 and 40 episodes")
        conditions = development["conditions"]
        if set(conditions) != set(CONDITION_BY_LABEL):
            raise SystemExit("EXP-006 OOF requires all 18 protocol conditions")
        raw = {label: value["episodes"] for label, value in conditions.items()}
        gate_records = {
            label: value["gate_records"] for label, value in conditions.items()
        }
        payload = cross_validated_observable_selector(raw, gate_records)
        payload["contract"] = CONTRACT_ID
        payload["development_path"] = str(args.development.resolve())
        payload["development_sha256"] = _sha256(args.development.resolve())
        payload["pre_gate_pass"] = observable_pre_gate_passes(payload)
        _write_strict_json(args.output, payload)
    else:
        development = json.loads(args.development.read_text())
        oof_metrics = json.loads(args.oof_metrics.read_text())
        if development.get("seed") != 20261116 or development.get("episodes") != 40:
            raise SystemExit("EXP-006 final fit requires seed 20261116 and 40 episodes")
        conditions = development["conditions"]
        if set(conditions) != set(CONDITION_BY_LABEL):
            raise SystemExit("EXP-006 final fit requires all 18 protocol conditions")
        development_hash = _sha256(args.development.resolve())
        if oof_metrics.get("contract") != CONTRACT_ID:
            raise SystemExit("OOF artifact contract mismatch")
        if oof_metrics.get("development_sha256") != development_hash:
            raise SystemExit("OOF artifact was not generated from this development file")
        raw = {label: value["episodes"] for label, value in conditions.items()}
        gate_records = {
            label: value["gate_records"] for label, value in conditions.items()
        }
        source_inputs = {
            "development": _hashed_source(args.development),
            "oof_metrics": _hashed_source(args.oof_metrics),
            **{
                name: _hashed_source(path)
                for name, path in CRITICAL_SOURCE_PATHS.items()
            },
        }
        model = fit_frozen_model(
            raw, gate_records, oof_metrics, source_inputs=source_inputs
        )
        payload = model.to_dict()
        _write_strict_json(args.output, payload)
        spec = selector_spec_payload(args.output, model)
        _write_strict_json(args.spec_output, spec)
    print(args.output.resolve())
    if args.command == "fit":
        print(args.spec_output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
