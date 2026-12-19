#!/usr/bin/env python3
"""Run one EXP-006 ``seed x group`` worker in a fresh single-env process.

This file deliberately does not fit a model or aggregate across seeds.  Both
groups load and verify the same sealed selector model.  The ``zero`` group uses
an observation-only first-open recorder and always emits exact zero; the
``selector`` group delegates online decisions to FrozenCenterResidualSelector.

Example (protocol smoke only)::

    python scripts/mujoco_rl/eval_center_frozen_selector_worker.py \
      --group zero --seed 61005 --episodes 2 \
      --model /absolute/path/selector_model.json \
      --model-sha256 <64-hex-sha256> \
      --spec /absolute/path/selector_spec.json \
      --spec-sha256 <64-hex-sha256> \
      --output-dir /absolute/path/smoke/61005/zero
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

import numpy as np
import torch

from center_residual_baseline import (  # noqa: E402
    ACCEPTANCE,
    CLIP_RESIDUAL,
    FROZEN_REFERENCE_PATH,
    RESIDUAL_SCALE,
    ROOT_POS_RANGE,
    ROOT_ROT_RANGE,
    ROOT_VEL_RANGE,
    JOINT_POS_RANGE,
    JOINT_VEL_RANGE,
    SWING_SPEED_FF_GAIN,
    SWING_SPEED_FF_NOMINAL,
    TARGET_XY,
    _check,
    _summarize_episodes,
    build_center_cfg,
)
from frozen_center_residual_selector import (  # noqa: E402
    ACTION_DIM,
    FROZEN_CANDIDATE_LABELS,
    OBS_DIM,
    OBS_GATE,
    SELECTOR_FEATURE_INDICES,
    FrozenCenterResidualSelector,
    FrozenSelectorModel,
    load_frozen_selector_from_spec,
)
from mujoco_envs.base_env import ThreadedVecEnv  # noqa: E402
from mujoco_envs.tasks.drop_serve import DropServeEnv  # noqa: E402


CONTRACT_ID = "EXP-20261116-006"
SAFETY_ABORT_EPISODES = 50
SAFETY_ABORT_LIMITS = {
    "contact_rate": (">=", 0.85),
    "legal_serve_rate": (">=", 0.80),
    "net_contact_rate": ("<=", 0.15),
}


def sha256(path: str | Path) -> str:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _finite_vector(value: Any, shape: tuple[int, ...], field: str) -> list[float]:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise RuntimeError(f"{field} must be finite shape {shape}, got {array}")
    return array.tolist()


def normalize_episode_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize only the environment's documented unavailable sentinels.

    Release state and target data are protocol-critical and always fail closed.
    Only whole-vector NaN sentinels for unavailable landing/pre-strike fields
    become JSON ``null``; partial non-finite vectors are rejected.
    """
    row = dict(record)
    row["target_xy"] = _finite_vector(row.get("target_xy"), (2,), "target_xy")
    row["release_position"] = _finite_vector(
        row.get("release_position"), (3,), "release_position"
    )
    row["release_velocity"] = _finite_vector(
        row.get("release_velocity"), (3,), "release_velocity"
    )
    release_time = float(row.get("release_time", np.nan))
    if not np.isfinite(release_time):
        raise RuntimeError(f"release_time must be finite, got {row.get('release_time')!r}")
    row["release_time"] = release_time

    landing = row.get("landing_xy")
    error = row.get("landing_error")
    if error is None:
        if landing is None:
            row["landing_xy"] = None
        else:
            array = np.asarray(landing, dtype=np.float64)
            if array.shape != (2,) or not np.all(np.isnan(array)):
                raise RuntimeError(
                    "landing_xy must be entirely unavailable when landing_error is null"
                )
            row["landing_xy"] = None
    else:
        error = float(error)
        if not np.isfinite(error) or error < 0.0:
            raise RuntimeError(f"landing_error must be finite and non-negative, got {error}")
        row["landing_xy"] = _finite_vector(landing, (2,), "landing_xy")
        row["landing_error"] = error

    for field in ("prestrike_ball_pos", "prestrike_ball_vel"):
        value = row.get(field)
        if value is None:
            row[field] = None
            continue
        array = np.asarray(value, dtype=np.float64)
        if array.shape != (3,):
            raise RuntimeError(f"{field} must have shape (3,), got {array.shape}")
        finite = np.isfinite(array)
        if np.all(finite):
            row[field] = array.tolist()
        elif np.all(np.isnan(array)):
            row[field] = None
        else:
            raise RuntimeError(f"{field} contains a partial non-finite sentinel: {array}")
    return row


def _assert_json_finite(value: Any, path: str = "payload") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _assert_json_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_json_finite(item, f"{path}[{index}]")
    elif isinstance(value, np.ndarray):
        _assert_json_finite(value.tolist(), path)
    elif isinstance(value, np.generic):
        _assert_json_finite(value.item(), path)
    elif isinstance(value, float) and not np.isfinite(value):
        raise RuntimeError(f"{path} contains non-finite value {value}")


def _json_dump(path: Path, payload: Any) -> None:
    _assert_json_finite(payload)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _policy_tensor(observation: Any) -> torch.Tensor:
    """Extract only the public policy tensor; reject any malformed input."""
    if isinstance(observation, torch.Tensor):
        policy = observation
    elif isinstance(observation, Mapping) or hasattr(observation, "__getitem__"):
        try:
            policy = observation["policy"]
        except (KeyError, TypeError, IndexError) as exc:
            raise TypeError("observation must contain public 'policy' tensor") from exc
    else:
        raise TypeError("observation must be a Tensor or policy mapping")
    if not isinstance(policy, torch.Tensor):
        raise TypeError("observation['policy'] must be a Tensor")
    if policy.shape != (1, OBS_DIM):
        raise ValueError(f"worker requires policy observation [1,{OBS_DIM}]")
    if not torch.isfinite(policy).all():
        raise ValueError("policy observation contains NaN/Inf")
    return policy


class ZeroFirstOpenRecorder:
    """Observation-only zero policy with selector-compatible audit records."""

    def __init__(self, model: FrozenSelectorModel):
        self.model = model
        self.model_content_sha256 = model.content_sha256()
        self.model_sha256 = model.artifact_sha256 or self.model_content_sha256
        self._gate_was_open = False
        self._episode_index = 0
        self._policy_call_index = 0
        self._active_record_index: int | None = None
        self.decision_records: list[dict[str, Any]] = []

    def __call__(self, observation: Any) -> torch.Tensor:
        policy = _policy_tensor(observation)
        row = policy[0].detach().cpu().numpy().astype(np.float64, copy=False)
        gate_open = bool(row[OBS_GATE] > 0.5)
        if gate_open and not self._gate_was_open:
            features = row[list(SELECTOR_FEATURE_INDICES)]
            outside = np.logical_or(
                features < self.model.feature_min,
                features > self.model.feature_max,
            )
            self.decision_records.append({
                "episode_index": self._episode_index,
                "env_id": 0,
                "gate_first_open_policy_call_index": self._policy_call_index,
                "action_start_policy_call_index": self._policy_call_index,
                "action_end_policy_call_index": None,
                "policy_observation": row.tolist(),
                "feature_indices": list(SELECTOR_FEATURE_INDICES),
                "features": features.tolist(),
                "out_of_development_range": outside.tolist(),
                "candidate_predictions": self.model.score_candidates(features),
                "selected_condition": "zero_a",
                "action": [0.0] * ACTION_DIM,
                "model_sha256": self.model_sha256,
            })
            self._active_record_index = len(self.decision_records) - 1
        elif not gate_open and self._gate_was_open:
            if self._active_record_index is None:
                raise RuntimeError("open zero-policy gate has no decision record")
            self.decision_records[self._active_record_index][
                "action_end_policy_call_index"
            ] = self._policy_call_index
            self._active_record_index = None
            self._episode_index += 1
        self._gate_was_open = gate_open
        self._policy_call_index += 1
        return torch.zeros((1, ACTION_DIM), dtype=policy.dtype, device=policy.device)

    def completed_decision_records(self) -> list[dict[str, Any]]:
        unfinished = [
            row["episode_index"] for row in self.decision_records
            if row["action_end_policy_call_index"] is None
        ]
        if unfinished:
            raise RuntimeError(f"zero-policy decisions still active for episodes {unfinished}")
        return json.loads(json.dumps(self.decision_records, allow_nan=False))


def load_strict_model(
    path: str | Path,
    expected_model_sha256: str,
    selector_spec_path: str | Path,
    expected_spec_sha256: str,
) -> tuple[FrozenSelectorModel, dict, str, str, dict, str]:
    """Fail closed on the CLI hash, deployment spec, model, and fit inputs."""
    model_path = Path(path).expanduser().resolve()
    spec_path = Path(selector_spec_path).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"frozen selector model missing: {model_path}")
    if not spec_path.is_file():
        raise FileNotFoundError(f"frozen selector spec missing: {spec_path}")

    expected = str(expected_model_sha256).lower()
    if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
        raise ValueError("expected model SHA256 must be exactly 64 lowercase hex characters")
    expected_spec = str(expected_spec_sha256).lower()
    if len(expected_spec) != 64 or any(
        char not in "0123456789abcdef" for char in expected_spec
    ):
        raise ValueError("expected spec SHA256 must be exactly 64 lowercase hex characters")
    actual_model_sha256 = sha256(model_path)
    if actual_model_sha256 != expected:
        raise ValueError(
            "CLI frozen model hash mismatch: "
            f"expected {expected}, got {actual_model_sha256}"
        )
    actual_spec_sha256 = sha256(spec_path)
    if actual_spec_sha256 != expected_spec:
        raise ValueError(
            "CLI selector spec hash mismatch: "
            f"expected {expected_spec}, got {actual_spec_sha256}"
        )

    spec_payload = json.loads(spec_path.read_text())
    spec_model_path = Path(str(spec_payload.get("model_path", "")))
    if not spec_model_path.is_absolute() or spec_model_path.resolve() != model_path:
        raise ValueError("selector spec model path differs from --model")
    if spec_payload.get("model_sha256") != expected:
        raise ValueError("selector spec model hash differs from --model-sha256")

    # The deployment loader revalidates the spec, model schema, candidate
    # actions, and every source-input hash before exposing the controller.
    selector = load_frozen_selector_from_spec(
        spec_path, expected_spec_sha256=expected_spec, num_envs=1
    )
    model = selector.model
    if model.artifact_sha256 != expected or selector.model_sha256 != expected:
        raise ValueError("strict selector loader did not preserve the sealed model hash")
    payload = json.loads(model_path.read_text())

    if payload.get("runtime_input") != "first-open 50-D policy observation only":
        raise ValueError("model runtime_input is not the EXP-006 public observation contract")
    if tuple(payload.get("feature_indices", ())) != SELECTOR_FEATURE_INDICES:
        raise ValueError("model feature indices differ from EXP-006")
    if tuple(payload.get("candidates", ())) != FROZEN_CANDIDATE_LABELS:
        raise ValueError("model candidate registry differs from EXP-006")
    if abs(float(payload.get("residual_scale_rad", float("nan"))) - RESIDUAL_SCALE) > 1e-12:
        raise ValueError("model residual scale differs from frozen center cfg")
    if abs(float(payload.get("clip_residual", float("nan"))) - CLIP_RESIDUAL) > 1e-12:
        raise ValueError("model residual clip differs from frozen center cfg")
    if model.feature_mean.shape != (8,) or model.feature_scale.shape != (8,):
        raise ValueError("model feature scaler has invalid shape")
    if np.any(~np.isfinite(model.feature_scale)) or np.any(model.feature_scale <= 0):
        raise ValueError("model feature scale must be finite and positive")
    if model.base_coef.shape != (9, 2):
        raise ValueError(f"model base coefficient shape is {model.base_coef.shape}, expected (9,2)")
    if set(model.effect_coefs) != {0, 1, 2}:
        raise ValueError("model must contain exactly axes 0,1,2")
    if any(coef.shape != (18, 2) for coef in model.effect_coefs.values()):
        raise ValueError("model effect coefficient shape must be (18,2) for every axis")
    return (
        model,
        payload,
        actual_model_sha256,
        model.content_sha256(),
        spec_payload,
        actual_spec_sha256,
    )


def normalize_decision_records(
    raw_records: list[dict[str, Any]],
    *,
    group: str,
    seed: int,
    model_file_sha256: str,
    model_content_sha256: str,
) -> list[dict[str, Any]]:
    """Normalize both policies to one strict, pairing-friendly record schema."""
    result = []
    for expected_index, raw in enumerate(raw_records):
        if int(raw.get("episode_index", -1)) != expected_index:
            raise RuntimeError(
                f"decision episode index mismatch: expected {expected_index}, "
                f"got {raw.get('episode_index')}"
            )
        observation = np.asarray(raw.get("policy_observation"), dtype=np.float64)
        features = np.asarray(raw.get("features"), dtype=np.float64)
        action = np.asarray(raw.get("action"), dtype=np.float64)
        predictions = raw.get("candidate_predictions")
        if observation.shape != (OBS_DIM,) or not np.all(np.isfinite(observation)):
            raise RuntimeError(f"episode {expected_index}: invalid 50-D decision observation")
        if features.shape != (8,) or not np.all(np.isfinite(features)):
            raise RuntimeError(f"episode {expected_index}: invalid 8-D selector features")
        if not np.array_equal(features, observation[list(SELECTOR_FEATURE_INDICES)]):
            raise RuntimeError(f"episode {expected_index}: recorded features do not match observation")
        if observation[OBS_GATE] <= 0.5:
            raise RuntimeError(f"episode {expected_index}: decision was not made on an open gate")
        if action.shape != (ACTION_DIM,) or not np.all(np.isfinite(action)):
            raise RuntimeError(f"episode {expected_index}: invalid selected action")
        if not isinstance(predictions, list) or len(predictions) != len(FROZEN_CANDIDATE_LABELS):
            raise RuntimeError(f"episode {expected_index}: incomplete candidate predictions")
        labels = tuple(str(row.get("label")) for row in predictions)
        if labels != FROZEN_CANDIDATE_LABELS:
            raise RuntimeError(f"episode {expected_index}: candidate order/hash contract changed")
        for prediction in predictions:
            landing = np.asarray(prediction.get("predicted_landing_xy"), dtype=np.float64)
            error = float(prediction.get("predicted_error_m", float("nan")))
            if landing.shape != (2,) or not np.all(np.isfinite(landing)) or not np.isfinite(error):
                raise RuntimeError(f"episode {expected_index}: non-finite candidate prediction")
        selected = str(raw.get("selected_condition"))
        if selected not in FROZEN_CANDIDATE_LABELS:
            raise RuntimeError(f"episode {expected_index}: unknown selected label {selected}")
        if group == "zero" and (selected != "zero_a" or np.any(action != 0.0)):
            raise RuntimeError("zero group must record zero_a and exact zero action")
        if raw.get("model_sha256") != model_file_sha256:
            raise RuntimeError(f"episode {expected_index}: runtime sealed model hash changed")
        first_open = int(raw["gate_first_open_policy_call_index"])
        start = int(raw["action_start_policy_call_index"])
        end_value = raw.get("action_end_policy_call_index")
        end = None if end_value is None else int(end_value)
        if start != first_open or (end is not None and end <= start):
            raise RuntimeError(f"episode {expected_index}: invalid action window")
        result.append({
            "contract": CONTRACT_ID,
            "seed": int(seed),
            "group": group,
            "episode_index": expected_index,
            "first_open_step": int(raw["worker_episode_step"]),
            "first_open_policy_call_index": first_open,
            "action_start_policy_call_index": start,
            "action_end_policy_call_index": end,
            "policy_observation": observation.tolist(),
            "feature_indices": list(SELECTOR_FEATURE_INDICES),
            "selector_features": features.tolist(),
            "out_of_development_range": list(raw.get("out_of_development_range", [])),
            "selected_label": selected,
            "selected_action": action.tolist(),
            "candidate_predictions": predictions,
            "model_sha256": model_file_sha256,
            "model_content_sha256": model_content_sha256,
        })
    return result


def _safety_abort_reason(episodes: list[dict[str, Any]]) -> str | None:
    if len(episodes) < SAFETY_ABORT_EPISODES:
        return None
    metrics = _summarize_episodes(episodes[:SAFETY_ABORT_EPISODES])
    failures = []
    for key, (op, limit) in SAFETY_ABORT_LIMITS.items():
        if not _check(key, op, limit, metrics.get(key)):
            failures.append(f"{key}={metrics.get(key)} {op}{limit}")
    return "; ".join(failures) if failures else None


def run_rollout(
    *,
    group: str,
    seed: int,
    episodes_requested: int,
    model: FrozenSelectorModel,
) -> tuple[list[dict], list[dict], dict, str | None]:
    """Run one group without cross-seed aggregation or any model updates."""
    if group not in {"zero", "selector"}:
        raise ValueError("group must be zero or selector")
    if episodes_requested < 1:
        raise ValueError("episodes must be positive")

    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = build_center_cfg(num_envs=1)
    if cfg.num_envs != 1:
        raise RuntimeError("EXP-006 worker is single-environment only")
    policy = (
        ZeroFirstOpenRecorder(model)
        if group == "zero"
        else FrozenCenterResidualSelector(model, num_envs=1)
    )
    env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    completed: list[dict[str, Any]] = []
    residual_step_mean: list[float] = []
    residual_open_value: list[float] = []
    residual_open_weight: list[float] = []
    gate_duty: list[float] = []
    residual_max = 0.0
    max_action_outside_gate = 0.0
    steps = 0
    safety_abort = None
    obs = env.get_observations()
    max_steps = max(400, episodes_requested * 200)
    episode_step = 0
    try:
        while len(completed) < episodes_requested and steps < max_steps:
            public = _policy_tensor(obs)
            decisions_before = len(policy.decision_records)
            actions = policy(obs)
            if len(policy.decision_records) == decisions_before + 1:
                policy.decision_records[-1]["worker_episode_step"] = episode_step
            elif len(policy.decision_records) != decisions_before:
                raise RuntimeError("single-env worker observed multiple decisions in one policy call")
            if actions.shape != (1, ACTION_DIM) or not torch.isfinite(actions).all():
                raise RuntimeError("policy returned malformed or non-finite action")
            if public[0, OBS_GATE].item() <= 0.5:
                max_action_outside_gate = max(
                    max_action_outside_gate, float(actions.abs().max().item())
                )
            obs, _rewards, _dones, extras = env.step(actions)
            steps += 1
            done_this_step = bool(_dones[0].item())
            log = extras.get("log", {})
            if "residual_rad_mean" in log:
                residual_step_mean.append(float(log["residual_rad_mean"]))
                residual_max = max(residual_max, float(log.get("residual_rad_max", 0.0)))
                duty = float(log.get("residual_gate_open_rate", 0.0))
                gate_duty.append(duty)
                if duty > 0:
                    residual_open_value.append(float(log.get("residual_rad_open_mean", 0.0)))
                    residual_open_weight.append(duty)
            for episode in extras.get("episodes", []):
                row = normalize_episode_record(episode)
                row.update({
                    "contract": CONTRACT_ID,
                    "seed": int(seed),
                    "group": group,
                    "episode_index": len(completed),
                })
                completed.append(row)
                if (
                    group == "selector"
                    and len(completed) == SAFETY_ABORT_EPISODES
                ):
                    safety_abort = _safety_abort_reason(completed)
                    if safety_abort:
                        break
            if safety_abort:
                break
            episode_step = 0 if done_this_step else episode_step + 1

        # One observation-only bookkeeping call closes a gate that ended at a
        # terminal reset. Its action is intentionally not applied to the env.
        policy(obs)
    finally:
        env.close()

    if not safety_abort and len(completed) != episodes_requested:
        raise RuntimeError(
            f"complete episode coverage {len(completed)}/{episodes_requested}; "
            f"steps={steps}/{max_steps}"
        )
    if max_action_outside_gate != 0.0:
        raise RuntimeError(f"residual leaked outside gate: {max_action_outside_gate:.3e}")

    raw_decisions = policy.completed_decision_records()
    if len(raw_decisions) != len(completed):
        raise RuntimeError(
            f"decision coverage {len(raw_decisions)}/{len(completed)} complete episodes"
        )
    metrics = _summarize_episodes(completed)
    metrics.update({
        "steps": steps,
        "episodes_requested": episodes_requested,
        "complete_episode_coverage": len(completed) / episodes_requested,
        "decision_record_coverage": len(raw_decisions) / len(completed),
        "residual_rad_mean": (
            float(np.mean(residual_step_mean)) if residual_step_mean else 0.0
        ),
        "residual_rad_window_mean": (
            float(np.average(residual_open_value, weights=residual_open_weight))
            if residual_open_value else 0.0
        ),
        "residual_rad_max": residual_max,
        "gate_open_duty": float(np.mean(gate_duty)) if gate_duty else 0.0,
        "max_action_outside_gate": max_action_outside_gate,
        "safety_abort_reason": safety_abort,
    })
    metrics["gates"] = {
        name: _check(name, op, limit, metrics.get(name))
        for name, (op, limit) in ACCEPTANCE.items()
    }
    metrics["accepted"] = all(metrics["gates"].values()) and safety_abort is None
    return completed, raw_decisions, metrics, safety_abort


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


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


def _input_files(model_path: Path, selector_spec_path: Path) -> list[Path]:
    cfg = build_center_cfg(num_envs=1)
    paths = [
        Path(__file__).resolve(),
        ROOT / "scripts/mujoco_rl/frozen_center_residual_selector.py",
        ROOT / "scripts/mujoco_rl/center_residual_baseline.py",
        ROOT / "docs/research_agent/contracts/EXP-20261116-006-center-frozen-selector-independent-validation.md",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py",
        Path(cfg.model_path).resolve(),
        FROZEN_REFERENCE_PATH.resolve(),
        model_path.resolve(),
        selector_spec_path.resolve(),
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"required worker inputs missing: {missing}")
    return paths


def _path_key(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def build_manifest(
    *, group: str, seed: int, episodes: int, model_path: Path,
    selector_spec_path: Path, model_file_sha256: str,
    model_content_sha256: str, selector_spec_sha256: str,
) -> dict[str, Any]:
    inputs = _input_files(model_path, selector_spec_path)
    manifest = {
        "contract": CONTRACT_ID,
        "kind": "single_seed_single_group_worker",
        "status": "running",
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "pid": os.getpid(),
        "command": shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        "cwd": str(ROOT),
        "python": sys.executable,
        "group": group,
        "seed": seed,
        "episodes_requested": episodes,
        "num_envs": 1,
        "model_path": str(model_path),
        "model_file_sha256": model_file_sha256,
        "model_content_sha256": model_content_sha256,
        "selector_spec_path": str(selector_spec_path),
        "selector_spec_sha256": selector_spec_sha256,
        "frozen_protocol": {
            "target_xy": list(TARGET_XY),
            "reference": str(FROZEN_REFERENCE_PATH),
            "swing_speed_ff_gain": SWING_SPEED_FF_GAIN,
            "swing_speed_ff_nominal": SWING_SPEED_FF_NOMINAL,
            "residual_scale": RESIDUAL_SCALE,
            "clip_residual": CLIP_RESIDUAL,
            "reset_noise": {
                "root_pos_range": ROOT_POS_RANGE,
                "root_rot_range": ROOT_ROT_RANGE,
                "root_vel_range": ROOT_VEL_RANGE,
                "joint_pos_range": JOINT_POS_RANGE,
                "joint_vel_range": JOINT_VEL_RANGE,
            },
            "extra_perturbations": {
                "joint_init": 0.0, "ball_pos": 0.0, "release_time": 0.0,
            },
            "release_velocity_override_mode": "none",
            "feature_indices": list(SELECTOR_FEATURE_INDICES),
            "decision_time": "first public policy observation with gate index 49 > 0.5",
            "hit_denominator": "all_complete_episodes",
            "landing_stats_subset": "valid_landing_episodes_with_coverage",
        },
        "input_sha256": {_path_key(path): sha256(path) for path in inputs},
        **_git_snapshot(),
    }
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("zero", "selector"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--spec-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise SystemExit(f"refusing to overwrite existing output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    log_path = output_dir / "run.log"
    manifest_path = output_dir / "manifest.json"
    manifest: dict[str, Any] = {
        "contract": CONTRACT_ID,
        "status": "initializing",
        "group": args.group,
        "seed": args.seed,
        "episodes_requested": args.episodes,
    }
    exit_code = 1
    with log_path.open("w", encoding="utf-8") as log_file:
        tee_out = Tee(sys.stdout, log_file)
        tee_err = Tee(sys.stderr, log_file)
        with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
            print("$ " + shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]))
            try:
                model_path = args.model.expanduser().resolve()
                selector_spec_path = args.spec.expanduser().resolve()
                (
                    model,
                    _payload,
                    model_file_hash,
                    model_content_hash,
                    _selector_spec_payload,
                    selector_spec_hash,
                ) = load_strict_model(
                    model_path,
                    args.model_sha256,
                    selector_spec_path,
                    args.spec_sha256,
                )
                manifest = build_manifest(
                    group=args.group,
                    seed=args.seed,
                    episodes=args.episodes,
                    model_path=model_path,
                    selector_spec_path=selector_spec_path,
                    model_file_sha256=model_file_hash,
                    model_content_sha256=model_content_hash,
                    selector_spec_sha256=selector_spec_hash,
                )
                _json_dump(manifest_path, manifest)
                completed, raw_decisions, metrics, safety_abort = run_rollout(
                    group=args.group,
                    seed=args.seed,
                    episodes_requested=args.episodes,
                    model=model,
                )
                decisions = normalize_decision_records(
                    raw_decisions,
                    group=args.group,
                    seed=args.seed,
                    model_file_sha256=model_file_hash,
                    model_content_sha256=model_content_hash,
                )
                episodes_path = output_dir / "episodes.json"
                decisions_path = output_dir / "decision_records.json"
                metrics_path = output_dir / "metrics.json"
                _json_dump(episodes_path, completed)
                _json_dump(decisions_path, decisions)
                _json_dump(metrics_path, {
                    "contract": CONTRACT_ID,
                    "group": args.group,
                    "seed": args.seed,
                    "model_file_sha256": model_file_hash,
                    "model_content_sha256": model_content_hash,
                    "metrics": metrics,
                })
                manifest.update({
                    "status": "safety_abort" if safety_abort else "complete",
                    "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "episodes_completed": len(completed),
                    "decision_records": len(decisions),
                    "safety_abort_reason": safety_abort,
                    "output_sha256": {
                        "episodes.json": sha256(episodes_path),
                        "decision_records.json": sha256(decisions_path),
                        "metrics.json": sha256(metrics_path),
                    },
                })
                _json_dump(manifest_path, manifest)
                print(json.dumps({
                    "output_dir": str(output_dir),
                    "status": manifest["status"],
                    "group": args.group,
                    "seed": args.seed,
                    "episodes": len(completed),
                    "metrics": metrics,
                }, indent=2, allow_nan=False))
                exit_code = 2 if safety_abort else 0
            except Exception as exc:
                traceback.print_exc()
                manifest.update({
                    "status": "failed",
                    "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "error": f"{type(exc).__name__}: {exc}",
                })
                _json_dump(manifest_path, manifest)
                exit_code = 1
    # The log is complete only after stdout/stderr redirection closes.
    manifest["run_log_sha256"] = sha256(log_path)
    _json_dump(manifest_path, manifest)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
