"""Independent acceptance tests for the EXP-006 raw formal aggregator."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from aggregate_center_frozen_selector import (  # noqa: E402
    BOOTSTRAP_SEED,
    CONTRACT_ID,
    FORMAL_SEEDS,
    GROUPS,
    ProtocolError,
    _validate_episode,
    _action_for,
    _pair_audit,
    aggregate_buckets,
    audit_decisions_against_model,
    load_worker_bucket,
    sha256,
    validate_development_oof_artifact,
    validate_frozen_model_semantics,
)
from frozen_center_residual_selector import (  # noqa: E402
    CONDITION_BY_LABEL,
    FROZEN_CANDIDATE_LABELS,
    OBS_DIM,
    OBS_GATE,
    PREREGISTERED_CONDITIONS,
    REQUIRED_SOURCE_INPUTS,
    SELECTOR_FEATURE_INDICES,
    cross_validated_observable_selector,
    fit_frozen_model,
    observable_pre_gate_passes,
)


def _episode(seed: int, group: str, index: int, error: float) -> dict:
    landing = [2.47 + error, 0.0]
    return {
        "contract": CONTRACT_ID,
        "seed": seed,
        "group": group,
        "episode_index": index,
        "contact": True,
        "net_cross": True,
        "landed": True,
        "legal_serve": True,
        "net_contact": False,
        "physical_grasp": True,
        "target_xy": [2.47, 0.0],
        "release_position": [0.1 + index * 1.0e-6, 0.2, 1.0],
        "release_velocity": [0.3, 0.0, -0.1],
        "release_time": 0.75,
        "landing_xy": landing,
        "landing_error": error,
        "failure_reason": "none",
    }


def _predictions() -> list[dict]:
    return [
        {
            "label": label,
            "predicted_landing_xy": [2.47 + 0.01 * rank, 0.0],
            "predicted_error_m": 0.01 * rank,
        }
        for rank, label in enumerate(FROZEN_CANDIDATE_LABELS)
    ]


def _decision(seed: int, group: str, index: int, model_hash: str = "a" * 64) -> dict:
    observation = np.zeros(OBS_DIM, dtype=np.float64)
    observation[list(SELECTOR_FEATURE_INDICES)] = [
        0.1, -0.1, 0.2, 0.3, -0.2, 0.4, 0.5, 0.6,
    ]
    observation[OBS_GATE] = 1.0
    return {
        "contract": CONTRACT_ID,
        "seed": seed,
        "group": group,
        "episode_index": index,
        "first_open_step": 42,
        "first_open_policy_call_index": index * 100 + 42,
        "action_start_policy_call_index": index * 100 + 42,
        "action_end_policy_call_index": index * 100 + 48,
        "policy_observation": observation.tolist(),
        "feature_indices": list(SELECTOR_FEATURE_INDICES),
        "selector_features": observation[list(SELECTOR_FEATURE_INDICES)].tolist(),
        "out_of_development_range": [False] * 8,
        "selected_label": "zero_a",
        "selected_action": [0.0] * 7,
        "candidate_predictions": _predictions(),
        "model_sha256": model_hash,
        "model_content_sha256": "b" * 64,
    }


def _bucket(seed: int, group: str, error: float, episodes: int = 200) -> dict:
    return {
        "episodes": [_episode(seed, group, index, error) for index in range(episodes)],
        "decisions": [_decision(seed, group, index) for index in range(episodes)],
    }


def test_raw_aggregation_applies_absolute_relative_and_fixed_bootstrap_gates():
    buckets = {}
    for seed in FORMAL_SEEDS:
        buckets[(seed, "zero")] = _bucket(seed, "zero", 0.20)
        buckets[(seed, "selector")] = _bucket(seed, "selector", 0.10)
    pairs = {str(seed): {"passed": True} for seed in FORMAL_SEEDS}

    metrics, bootstrap, pooled = aggregate_buckets(
        buckets, pairs, bootstrap_resamples=200,
    )

    assert metrics["pooled"]["zero"]["episodes"] == 600
    assert metrics["pooled"]["selector"]["episodes"] == 600
    assert metrics["pooled"]["zero"]["hit_15cm_rate"] == 0.0
    assert metrics["pooled"]["selector"]["hit_15cm_rate"] == 1.0
    assert metrics["absolute"]["passed"] is True
    assert metrics["relative"]["passed"] is True
    assert metrics["decision"]["branch"] == "independent_p6_and_relative_pass"
    assert bootstrap["seed"] == BOOTSTRAP_SEED
    assert bootstrap["resamples"] == 200
    assert bootstrap["hit15_delta_ci95"] == [1.0, 1.0]
    assert np.allclose(bootstrap["paired_error_delta_ci95_m"], [-0.1, -0.1])
    assert len(pooled["zero"]) == len(pooled["selector"]) == 600


def test_pair_audit_rejects_pre_action_observation_or_release_drift():
    zero = _bucket(61006, "zero", 0.20, episodes=2)
    selector = _bucket(61006, "selector", 0.10, episodes=2)
    assert _pair_audit(zero, selector, 61006)["passed"] is True

    selector["decisions"][1]["policy_observation"][20] += 1.0e-6
    with pytest.raises(ProtocolError, match="decision observation delta"):
        _pair_audit(zero, selector, 61006)

    selector = _bucket(61006, "selector", 0.10, episodes=2)
    selector["episodes"][0]["release_velocity"][0] += 1.0e-6
    with pytest.raises(ProtocolError, match="release-event delta"):
        _pair_audit(zero, selector, 61006)


def test_sealed_model_audit_rejects_worker_prediction_tampering():
    class FakeSealedModel:
        feature_min = np.full(8, -1.0)
        feature_max = np.full(8, 1.0)

        @staticmethod
        def score_candidates(_features):
            return _predictions()

        @staticmethod
        def choose(_features):
            return "zero_a", np.asarray([2.47, 0.0]), 0.0

    bucket = _bucket(61006, "selector", 0.10, episodes=2)
    buckets = {(61006, "selector"): bucket}
    assert audit_decisions_against_model(buckets, FakeSealedModel())["passed"] is True
    bucket["decisions"][0]["candidate_predictions"][0]["predicted_error_m"] = 0.01
    with pytest.raises(ProtocolError, match="not from sealed model"):
        audit_decisions_against_model(buckets, FakeSealedModel())

def _write_worker_dir(path: Path, episodes: int = 200) -> None:
    seed, group = 61006, "zero"
    path.mkdir(parents=True)
    raw_episodes = [_episode(seed, group, index, 0.20) for index in range(episodes)]
    decisions = [_decision(seed, group, index) for index in range(episodes)]
    (path / "episodes.json").write_text(json.dumps(raw_episodes))
    (path / "decision_records.json").write_text(json.dumps(decisions))
    # Deliberately false summary: the loader must parse but never trust it.
    (path / "metrics.json").write_text(json.dumps({"metrics": {"hit_15cm_rate": 1.0}}))
    (path / "run.log").write_text("synthetic worker\n")
    outputs = {
        name: sha256(path / name)
        for name in ("episodes.json", "decision_records.json", "metrics.json")
    }
    manifest = {
        "contract": CONTRACT_ID,
        "kind": "single_seed_single_group_worker",
        "status": "complete",
        "seed": seed,
        "group": group,
        "episodes_requested": episodes,
        "episodes_completed": episodes,
        "decision_records": episodes,
        "num_envs": 1,
        "pid": 1234,
        "command": "python worker.py --seed 61006 --group zero --episodes 200",
        "started_at": "2026-11-16T00:00:00+00:00",
        "finished_at": "2026-11-16T00:01:00+00:00",
        "safety_abort_reason": None,
        "model_file_sha256": "a" * 64,
        "model_content_sha256": "b" * 64,
        "selector_spec_sha256": "c" * 64,
        "input_sha256": {"frozen": "d" * 64},
        "frozen_protocol": {"feature_indices": list(SELECTOR_FEATURE_INDICES)},
        "output_sha256": outputs,
        "run_log_sha256": sha256(path / "run.log"),
    }
    (path / "manifest.json").write_text(json.dumps(manifest))


def test_worker_loader_recomputes_raw_metrics_and_rejects_coverage(tmp_path):
    worker = tmp_path / "61006" / "zero"
    _write_worker_dir(worker)
    loaded = load_worker_bucket(worker, 61006, "zero")
    assert loaded["metrics"]["hit_15cm_rate"] == 0.0

    episodes_path = worker / "episodes.json"
    raw = json.loads(episodes_path.read_text())[:-1]
    episodes_path.write_text(json.dumps(raw))
    manifest = json.loads((worker / "manifest.json").read_text())
    manifest["output_sha256"]["episodes.json"] = sha256(episodes_path)
    (worker / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ProtocolError, match="raw episode coverage mismatch"):
        load_worker_bucket(worker, 61006, "zero")


def test_real_61005_smoke_float32_target_and_error_are_accepted():
    """Regression for the exact float32 values emitted by the real worker."""
    smoke_root = ROOT / (
        "artifacts/drop_serve/ppo_center/frozen_selector_validation/"
        "20261116-1719_EXP-20261116-006_pairing_smoke/smoke/61005"
    )
    assert smoke_root.is_dir(), f"required real protocol-smoke artifact missing: {smoke_root}"
    validated = 0
    for group in GROUPS:
        rows = json.loads((smoke_root / group / "episodes.json").read_text())
        assert len(rows) == 2
        for index, row in enumerate(rows):
            assert row["target_xy"][0] == float(np.float32(2.47))
            assert _validate_episode(row, 61005, group, index) is row
            validated += 1
    assert validated == 4


def test_episode_float32_tolerance_remains_fail_closed():
    row = _episode(61006, "zero", 0, 0.20)
    row["target_xy"][0] = float(np.float32(2.47))
    row["landing_xy"] = [float(np.float32(2.67)), 0.0]
    row["landing_error"] = float(np.linalg.norm(
        np.asarray(row["landing_xy"]) - np.asarray(row["target_xy"])
    ))
    assert _validate_episode(row, 61006, "zero", 0) is row

    changed_target = dict(row, target_xy=[float(np.float32(2.47)) + 1.0e-6, 0.0])
    with pytest.raises(ProtocolError, match="target changed"):
        _validate_episode(changed_target, 61006, "zero", 0)

    changed_error = dict(row, landing_error=row["landing_error"] + 1.0e-6)
    with pytest.raises(ProtocolError, match="landing_error mismatch"):
        _validate_episode(changed_error, 61006, "zero", 0)


def _development_payload(episodes: int = 40) -> dict:
    conditions: dict[str, dict] = {}
    observations = []
    for index, value in enumerate(np.linspace(-1.0, 1.0, episodes)):
        speed = 0.30 + 0.02 * value
        observation = np.zeros(OBS_DIM, dtype=np.float64)
        observation[list(SELECTOR_FEATURE_INDICES)] = [
            value, 0.02 * value, -0.1, speed, 0.0, -0.5, 0.15, speed,
        ]
        observation[OBS_GATE] = 1.0
        observations.append({
            "episode_index": index,
            "env_id": 0,
            "policy_observation": observation.tolist(),
        })
    for spec in PREREGISTERED_CONDITIONS:
        records = []
        for index, value in enumerate(np.linspace(-1.0, 1.0, episodes)):
            speed = 0.30 + 0.02 * value
            landing = np.asarray([2.47 + 0.25 * value, 0.0])
            if spec["joint_index"] == 0:
                landing[0] -= 0.25 * spec["action"]
            elif spec["joint_index"] == 1:
                landing[1] += 0.04 * spec["action"]
            elif spec["joint_index"] == 2:
                landing[0] += 0.03 * spec["action"]
            records.append({
                "contact": True,
                "legal_serve": True,
                "net_contact": False,
                "landing_xy": landing.tolist(),
                "landing_error": float(np.linalg.norm(landing - [2.47, 0.0])),
                "release_velocity": [speed, 0.0, 0.0],
            })
        conditions[spec["label"]] = {
            "action": _action_for(spec["label"]).astype(np.float32).tolist(),
            "episodes": records,
            "gate_records": [dict(row) for row in observations],
        }
    return {
        "kind": "exp006_development_first_open_observations",
        "seed": 20261116,
        "episodes": episodes,
        "feature_indices": list(SELECTOR_FEATURE_INDICES),
        "feature_names": [
            "ball_rel_racket_x_m", "ball_rel_racket_y_m", "ball_rel_racket_z_m",
            "ball_velocity_racket_x_mps", "ball_velocity_racket_y_mps",
            "ball_velocity_racket_z_mps", "strike_phase",
            "confirmed_release_speed_mps",
        ],
        "conditions": conditions,
    }


def test_oof_artifact_must_equal_deterministic_development_recomputation(tmp_path):
    development = _development_payload()
    development_path = tmp_path / "development.json"
    development_path.write_text(json.dumps(development))
    raw = {
        label: development["conditions"][label]["episodes"]
        for label in CONDITION_BY_LABEL
    }
    gates = {
        label: development["conditions"][label]["gate_records"]
        for label in CONDITION_BY_LABEL
    }
    oof = cross_validated_observable_selector(raw, gates)
    assert observable_pre_gate_passes(oof)
    oof.update({
        "contract": CONTRACT_ID,
        "development_path": str(development_path.resolve()),
        "development_sha256": sha256(development_path),
        "pre_gate_pass": True,
    })
    oof_path = tmp_path / "oof.json"
    oof_path.write_text(json.dumps(oof))
    assert validate_development_oof_artifact(
        development_path, oof_path
    )["pre_gate_pass"] is True

    dummy_source = tmp_path / "source.txt"
    dummy_source.write_text("frozen input\n")
    source_inputs = {
        name: {
            "path": str(dummy_source.resolve()),
            "sha256": sha256(dummy_source),
        }
        for name in REQUIRED_SOURCE_INPUTS
    }
    source_inputs["development"] = {
        "path": str(development_path.resolve()),
        "sha256": sha256(development_path),
    }
    source_inputs["oof_metrics"] = {
        "path": str(oof_path.resolve()),
        "sha256": sha256(oof_path),
    }
    model = fit_frozen_model(raw, gates, oof, source_inputs=source_inputs)
    assert validate_frozen_model_semantics(
        model, development_path, oof_path
    )["passed"] is True
    changed_coef = model.base_coef.copy()
    changed_coef[0, 0] += 1.0e-4
    with pytest.raises(ProtocolError, match="differs from deterministic development refit"):
        validate_frozen_model_semantics(
            replace(model, base_coef=changed_coef), development_path, oof_path
        )

    # A plausible-looking passing summary with missing fold semantics must fail.
    tampered = json.loads(oof_path.read_text())
    tampered["folds"] = []
    oof_path.write_text(json.dumps(tampered))
    with pytest.raises(ProtocolError, match="deterministic development recomputation"):
        validate_development_oof_artifact(development_path, oof_path)
