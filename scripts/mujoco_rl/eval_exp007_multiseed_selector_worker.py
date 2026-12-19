#!/usr/bin/env python3
"""Run one sealed EXP-007 zero/selector bucket in one fresh environment.

This worker cannot fit or update a model.  It accepts only the preregistered
formal-smoke bucket (seed 63003, two episodes) or a 200-episode held-out bucket
for seeds 61009/61010/61011.  Every run strictly loads the EXP-007 model/spec,
revalidates the sealed OOF pre-gate, and records raw episodes and decisions.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback
from typing import Any, Mapping

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from center_residual_baseline import (  # noqa: E402
    ACCEPTANCE,
    CLIP_RESIDUAL,
    FROZEN_REFERENCE_PATH,
    JOINT_POS_RANGE,
    JOINT_VEL_RANGE,
    RESIDUAL_SCALE,
    ROOT_POS_RANGE,
    ROOT_ROT_RANGE,
    ROOT_VEL_RANGE,
    SWING_SPEED_FF_GAIN,
    SWING_SPEED_FF_NOMINAL,
    TARGET_XY,
    _check,
    _summarize_episodes,
    build_center_cfg,
)
from eval_center_frozen_selector_worker import (  # noqa: E402
    Tee,
    _assert_json_finite,
    _git_snapshot,
    _json_dump,
    _policy_tensor,
    normalize_episode_record,
    sha256,
)
from multiseed_center_residual_selector import (  # noqa: E402
    ACTION_DIM,
    CONTRACT_ID,
    CONTRACT_PATH,
    CONTRACT_SHA256,
    FROZEN_CANDIDATE_LABELS,
    OBS_DIM,
    OBS_GATE,
    SELECTOR_FEATURE_INDICES,
    MultiseedCenterResidualSelector,
    MultiseedSelectorModel,
    action_for,
    load_multiseed_selector_from_spec,
    validate_multiseed_oof,
)
from mujoco_envs.base_env import ThreadedVecEnv  # noqa: E402
from mujoco_envs.tasks.drop_serve import DropServeEnv  # noqa: E402


FORMAL_SEEDS = (61009, 61010, 61011)
SMOKE_SEED = 63003
FORMAL_EPISODES = 200
SMOKE_EPISODES = 2
SAFETY_ABORT_EPISODES = 50
SAFETY_ABORT_LIMITS = {
    "contact_rate": (">=", 0.85),
    "legal_serve_rate": (">=", 0.80),
    "net_contact_rate": ("<=", 0.15),
}


def _strict_load(path: Path) -> Any:
    def reject(value: str) -> None:
        raise ValueError(f"forbidden non-finite JSON constant {value}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _validate_contract_hash() -> None:
    actual = sha256(CONTRACT_PATH)
    if actual != CONTRACT_SHA256:
        raise ValueError(f"EXP-007 contract hash drifted: {actual} != {CONTRACT_SHA256}")


def validate_oof_pre_gate(model: MultiseedSelectorModel) -> dict[str, Any]:
    """Revalidate the exact OOF artifact sealed into the runtime model."""
    source = model.source_inputs.get("oof_metrics")
    if not isinstance(source, Mapping):
        raise ValueError("EXP-007 model omits oof_metrics source")
    path = Path(str(source.get("path", ""))).resolve()
    if not path.is_file() or sha256(path) != source.get("sha256"):
        raise ValueError("EXP-007 sealed OOF source hash mismatch")
    oof = _strict_load(path)
    validate_multiseed_oof(oof)
    content_sha = __import__("hashlib").sha256(_canonical(oof).encode()).hexdigest()
    expected = model.development_oof_summary.get("oof_content_sha256")
    if content_sha != expected:
        raise ValueError("EXP-007 model OOF summary does not match sealed OOF artifact")
    return {
        "pre_gate_passed": True,
        "path": str(path),
        "sha256": source["sha256"],
        "content_sha256": content_sha,
    }


def load_strict_model(
    model_path: Path,
    expected_model_sha256: str,
    spec_path: Path,
    expected_spec_sha256: str,
) -> tuple[MultiseedSelectorModel, str, str, str, dict[str, Any]]:
    _validate_contract_hash()
    model_path = model_path.expanduser().resolve()
    spec_path = spec_path.expanduser().resolve()
    for name, value in {
        "model": expected_model_sha256, "spec": expected_spec_sha256,
    }.items():
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError(f"{name} SHA256 must be 64 lowercase hex characters")
    if sha256(model_path) != expected_model_sha256:
        raise ValueError("EXP-007 CLI model hash mismatch")
    if sha256(spec_path) != expected_spec_sha256:
        raise ValueError("EXP-007 CLI spec hash mismatch")
    selector = load_multiseed_selector_from_spec(
        spec_path, expected_spec_sha256=expected_spec_sha256, num_envs=1
    )
    model = selector.model
    if model.artifact_sha256 != expected_model_sha256:
        raise ValueError("EXP-007 spec did not load the CLI-sealed model")
    oof = validate_oof_pre_gate(model)
    return model, expected_model_sha256, model.content_sha256(), expected_spec_sha256, oof


class ZeroFirstOpenRecorder:
    """Exact-zero policy that records the same EXP-007 counterfactual decision."""

    def __init__(self, model: MultiseedSelectorModel):
        self.model = model
        self.model_sha256 = model.artifact_sha256 or model.content_sha256()
        self._latched = False
        self._episode = 0
        self._call = 0
        self._active: int | None = None
        self.decision_records: list[dict[str, Any]] = []

    def __call__(self, observation: Any) -> torch.Tensor:
        policy = _policy_tensor(observation)
        row = policy[0].detach().cpu().numpy().astype(np.float64, copy=False)
        gate = bool(row[OBS_GATE] > 0.5)
        if gate and not self._latched:
            feature = row[list(SELECTOR_FEATURE_INDICES)]
            decision = self.model.decide(feature)
            self.decision_records.append({
                "contract": CONTRACT_ID,
                "episode_index": self._episode,
                "env_id": 0,
                "first_open_policy_call_index": self._call,
                "action_start_policy_call_index": self._call,
                "action_end_policy_call_index": None,
                "gate_open_policy_calls": None,
                "policy_observation": row.tolist(),
                "feature_indices": list(SELECTOR_FEATURE_INDICES),
                "selector_features": feature.tolist(),
                **decision,
                "selected_label": "zero_a",
                "selected_action": [0.0] * ACTION_DIM,
                "model_sha256": self.model_sha256,
            })
            self._active = len(self.decision_records) - 1
        elif not gate and self._latched:
            if self._active is None:
                raise RuntimeError("zero recorder latched without a decision")
            record = self.decision_records[self._active]
            record["action_end_policy_call_index"] = self._call
            record["gate_open_policy_calls"] = self._call - int(
                record["action_start_policy_call_index"]
            )
            self._episode += 1
            self._active = None
        self._latched = gate
        self._call += 1
        return torch.zeros((1, ACTION_DIM), dtype=policy.dtype, device=policy.device)

    def completed_decision_records(self) -> list[dict[str, Any]]:
        if any(row["action_end_policy_call_index"] is None for row in self.decision_records):
            raise RuntimeError("zero recorder has an unfinished decision")
        return json.loads(json.dumps(self.decision_records, allow_nan=False))


def normalize_decision_records(
    raw_records: list[dict[str, Any]], *, group: str, seed: int,
    model: MultiseedSelectorModel, model_sha256: str,
    model_content_sha256: str, spec_sha256: str,
) -> list[dict[str, Any]]:
    result = []
    for index, raw in enumerate(raw_records):
        if raw.get("episode_index") != index or raw.get("env_id") != 0:
            raise RuntimeError(f"decision {index}: episode/env provenance mismatch")
        observation = np.asarray(raw.get("policy_observation"), dtype=np.float64)
        features = np.asarray(raw.get("selector_features"), dtype=np.float64)
        if observation.shape != (OBS_DIM,) or not np.all(np.isfinite(observation)):
            raise RuntimeError(f"decision {index}: invalid 50-D observation")
        if features.shape != (8,) or not np.array_equal(
            features, observation[list(SELECTOR_FEATURE_INDICES)]
        ):
            raise RuntimeError(f"decision {index}: invalid selector features")
        if observation[OBS_GATE] <= 0.5:
            raise RuntimeError(f"decision {index}: decision gate was closed")
        expected = model.decide(features)
        for key in (
            "fallback_reason", "out_of_development_range",
            "candidate_predictions", "best_conservative_gain_m",
        ):
            if _canonical(raw.get(key)) != _canonical(expected.get(key)):
                raise RuntimeError(f"decision {index}: {key} differs from sealed model")
        recommendation = str(expected["selected_label"])
        selected = str(raw.get("selected_label"))
        required = "zero_a" if group == "zero" else recommendation
        action = np.asarray(raw.get("selected_action"), dtype=np.float64)
        if selected != required or action.shape != (ACTION_DIM,) or not np.array_equal(
            action, action_for(required).astype(np.float64)
        ):
            raise RuntimeError(f"decision {index}: selected label/action mismatch")
        if raw.get("model_sha256") != model_sha256:
            raise RuntimeError(f"decision {index}: runtime model hash mismatch")
        start = raw.get("action_start_policy_call_index")
        first = raw.get("first_open_policy_call_index")
        end = raw.get("action_end_policy_call_index")
        calls = raw.get("gate_open_policy_calls")
        if not all(type(value) is int for value in (start, first, end, calls)):
            raise RuntimeError(f"decision {index}: action-window types invalid")
        if (
            start != first or end <= start or calls != end - start
            or calls not in {5, 6, 7}
        ):
            raise RuntimeError(f"decision {index}: action-window accounting invalid")
        result.append({
            "contract": CONTRACT_ID,
            "contract_sha256": CONTRACT_SHA256,
            "seed": seed,
            "group": group,
            "episode_index": index,
            "first_open_step": int(raw["worker_episode_step"]),
            "first_open_policy_call_index": first,
            "action_start_policy_call_index": start,
            "action_end_policy_call_index": end,
            "gate_open_policy_calls": calls,
            "policy_observation": observation.tolist(),
            "feature_indices": list(SELECTOR_FEATURE_INDICES),
            "selector_features": features.tolist(),
            "out_of_development_range": expected["out_of_development_range"],
            "selected_label": selected,
            "selector_recommendation_label": recommendation,
            "fallback_reason": expected["fallback_reason"],
            "best_conservative_gain_m": expected["best_conservative_gain_m"],
            "selected_action": action.tolist(),
            "candidate_predictions": expected["candidate_predictions"],
            "model_sha256": model_sha256,
            "model_content_sha256": model_content_sha256,
            "selector_spec_sha256": spec_sha256,
        })
    _assert_json_finite(result)
    return result


def _safety_abort_reason(episodes: list[dict[str, Any]]) -> str | None:
    if len(episodes) < SAFETY_ABORT_EPISODES:
        return None
    metrics = _summarize_episodes(episodes[:SAFETY_ABORT_EPISODES])
    failed = [
        f"{name}={metrics.get(name)} {operator}{limit}"
        for name, (operator, limit) in SAFETY_ABORT_LIMITS.items()
        if not _check(name, operator, limit, metrics.get(name))
    ]
    return "; ".join(failed) if failed else None


def run_rollout(
    *, group: str, seed: int, episodes_requested: int, model: MultiseedSelectorModel,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], str | None]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = build_center_cfg(num_envs=1)
    policy = ZeroFirstOpenRecorder(model) if group == "zero" else (
        MultiseedCenterResidualSelector(model, num_envs=1)
    )
    env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    completed: list[dict[str, Any]] = []
    steps = 0
    episode_step = 0
    max_outside = 0.0
    safety_abort = None
    residual_max = 0.0
    obs = env.get_observations()
    try:
        while len(completed) < episodes_requested and steps < max(400, episodes_requested * 200):
            public = _policy_tensor(obs)
            before = len(policy.decision_records)
            actions = policy(obs)
            if len(policy.decision_records) == before + 1:
                policy.decision_records[-1]["worker_episode_step"] = episode_step
            if actions.shape != (1, ACTION_DIM) or not torch.isfinite(actions).all():
                raise RuntimeError("policy returned malformed action")
            if public[0, OBS_GATE].item() <= 0.5:
                max_outside = max(max_outside, float(actions.abs().max().item()))
            obs, _reward, dones, extras = env.step(actions)
            steps += 1
            log = extras.get("log", {})
            residual_max = max(
                residual_max, float(log.get("residual_rad_max", 0.0))
            )
            for episode in extras.get("episodes", []):
                row = normalize_episode_record(episode)
                row.update({
                    "contract": CONTRACT_ID, "contract_sha256": CONTRACT_SHA256,
                    "seed": seed, "group": group, "episode_index": len(completed),
                })
                completed.append(row)
                if group == "selector" and len(completed) == SAFETY_ABORT_EPISODES:
                    safety_abort = _safety_abort_reason(completed)
            if safety_abort:
                break
            episode_step = 0 if bool(dones[0].item()) else episode_step + 1
        policy(obs)  # observation-only close bookkeeping; action is not applied
    finally:
        env.close()
    if max_outside != 0.0:
        raise RuntimeError(f"residual leaked outside gate: {max_outside:.3e}")
    if not safety_abort and len(completed) != episodes_requested:
        raise RuntimeError(f"complete episode coverage {len(completed)}/{episodes_requested}")
    decisions = policy.completed_decision_records()
    if len(decisions) != len(completed):
        raise RuntimeError(f"decision coverage {len(decisions)}/{len(completed)}")
    metrics = _summarize_episodes(completed)
    metrics.update({
        "steps": steps,
        "episodes_requested": episodes_requested,
        "complete_episode_coverage": len(completed) / episodes_requested,
        "decision_record_coverage": len(decisions) / len(completed),
        "residual_rad_max": residual_max,
        "max_action_outside_gate": max_outside,
        "safety_abort_reason": safety_abort,
    })
    metrics["gates"] = {
        name: _check(name, op, limit, metrics.get(name))
        for name, (op, limit) in ACCEPTANCE.items()
    }
    return completed, decisions, metrics, safety_abort


def _path_key(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def _input_paths(model_path: Path, spec_path: Path) -> list[Path]:
    cfg = build_center_cfg(num_envs=1)
    paths = [
        Path(__file__).resolve(),
        ROOT / "scripts/mujoco_rl/eval_center_frozen_selector_worker.py",
        ROOT / "scripts/mujoco_rl/multiseed_center_residual_selector.py",
        ROOT / "scripts/mujoco_rl/center_residual_baseline.py",
        CONTRACT_PATH,
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py",
        Path(cfg.model_path).resolve(), FROZEN_REFERENCE_PATH.resolve(),
        model_path.resolve(), spec_path.resolve(),
    ]
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError("EXP-007 worker has a missing frozen input")
    return paths


def build_manifest(
    *, group: str, seed: int, episodes: int, model_path: Path, spec_path: Path,
    model_sha256: str, model_content_sha256: str, spec_sha256: str,
    oof_pre_gate: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "contract": CONTRACT_ID,
        "contract_sha256": CONTRACT_SHA256,
        "kind": "exp007_single_seed_single_group_worker",
        "status": "running",
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "pid": os.getpid(),
        "command": shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        "cwd": str(ROOT), "python": sys.executable,
        "group": group, "seed": seed, "episodes_requested": episodes, "num_envs": 1,
        "model_path": str(model_path), "model_file_sha256": model_sha256,
        "model_content_sha256": model_content_sha256,
        "selector_spec_path": str(spec_path), "selector_spec_sha256": spec_sha256,
        "oof_pre_gate": dict(oof_pre_gate),
        "frozen_protocol": {
            "target_xy": list(TARGET_XY), "reference": str(FROZEN_REFERENCE_PATH),
            "swing_speed_ff_gain": SWING_SPEED_FF_GAIN,
            "swing_speed_ff_nominal": SWING_SPEED_FF_NOMINAL,
            "residual_scale": RESIDUAL_SCALE, "clip_residual": CLIP_RESIDUAL,
            "reset_noise": {
                "root_pos_range": ROOT_POS_RANGE, "root_rot_range": ROOT_ROT_RANGE,
                "root_vel_range": ROOT_VEL_RANGE, "joint_pos_range": JOINT_POS_RANGE,
                "joint_vel_range": JOINT_VEL_RANGE,
            },
            "extra_perturbations": {"joint_init": 0.0, "ball_pos": 0.0, "release_time": 0.0},
            "release_velocity_override_mode": "none",
            "feature_indices": list(SELECTOR_FEATURE_INDICES),
            "decision_time": "first public policy observation with gate index 49 > 0.5",
            "action_window": "hold until the physical gate closes; no fixed call count",
            "hit_denominator": "all_complete_episodes",
            "landing_stats_subset": "valid_landing_episodes_with_coverage",
        },
        "input_sha256": {
            _path_key(path): sha256(path) for path in _input_paths(model_path, spec_path)
        },
        **_git_snapshot(),
    }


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
    valid = (
        args.seed == SMOKE_SEED and args.episodes == SMOKE_EPISODES
    ) or (
        args.seed in FORMAL_SEEDS and args.episodes == FORMAL_EPISODES
    )
    if not valid:
        parser.error("only seed 63003 x 2 smoke or seeds 61009/10/11 x 200 are allowed")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise SystemExit(f"refusing to overwrite output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    log_path, manifest_path = output_dir / "run.log", output_dir / "manifest.json"
    manifest: dict[str, Any] = {
        "contract": CONTRACT_ID, "contract_sha256": CONTRACT_SHA256,
        "status": "initializing", "seed": args.seed, "group": args.group,
        "episodes_requested": args.episodes,
    }
    code = 1
    with log_path.open("w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            try:
                model_path, spec_path = args.model.resolve(), args.spec.resolve()
                model, model_sha, content_sha, spec_sha, oof = load_strict_model(
                    model_path, args.model_sha256, spec_path, args.spec_sha256
                )
                manifest = build_manifest(
                    group=args.group, seed=args.seed, episodes=args.episodes,
                    model_path=model_path, spec_path=spec_path,
                    model_sha256=model_sha, model_content_sha256=content_sha,
                    spec_sha256=spec_sha, oof_pre_gate=oof,
                )
                _json_dump(manifest_path, manifest)
                episodes, raw, metrics, abort = run_rollout(
                    group=args.group, seed=args.seed,
                    episodes_requested=args.episodes, model=model,
                )
                decisions = normalize_decision_records(
                    raw, group=args.group, seed=args.seed, model=model,
                    model_sha256=model_sha, model_content_sha256=content_sha,
                    spec_sha256=spec_sha,
                )
                episodes_path = output_dir / "episodes.json"
                decisions_path = output_dir / "decision_records.json"
                metrics_path = output_dir / "metrics.json"
                _json_dump(episodes_path, episodes)
                _json_dump(decisions_path, decisions)
                _json_dump(metrics_path, {
                    "contract": CONTRACT_ID, "contract_sha256": CONTRACT_SHA256,
                    "seed": args.seed, "group": args.group,
                    "model_sha256": model_sha, "selector_spec_sha256": spec_sha,
                    "metrics": metrics,
                })
                manifest.update({
                    "status": "safety_abort" if abort else "complete",
                    "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "episodes_completed": len(episodes), "decision_records": len(decisions),
                    "safety_abort_reason": abort,
                    "output_sha256": {
                        "episodes.json": sha256(episodes_path),
                        "decision_records.json": sha256(decisions_path),
                        "metrics.json": sha256(metrics_path),
                    },
                })
                _json_dump(manifest_path, manifest)
                code = 2 if abort else 0
            except Exception as exc:
                traceback.print_exc()
                manifest.update({
                    "status": "failed",
                    "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "error": f"{type(exc).__name__}: {exc}",
                })
                _json_dump(manifest_path, manifest)
    manifest["run_log_sha256"] = sha256(log_path)
    _json_dump(manifest_path, manifest)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
