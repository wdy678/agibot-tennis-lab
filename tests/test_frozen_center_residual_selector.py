"""Unit tests for the observation-only frozen center selector."""

from __future__ import annotations

import json
from dataclasses import replace
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from frozen_center_residual_selector import (  # noqa: E402
    ACTION_DIM,
    CONDITION_BY_LABEL,
    FROZEN_CANDIDATE_LABELS,
    GateObservationRecorder,
    FrozenCenterResidualSelector,
    FrozenSelectorModel,
    OBS_DIM,
    OBS_GATE,
    OBS_RELEASE_SPEED,
    PREREGISTERED_CONDITIONS,
    SELECTOR_FEATURE_INDICES,
    SELECTOR_FEATURE_NAMES,
    REQUIRED_SOURCE_INPUTS,
    _json_safe,
    cross_validated_observable_selector,
    fit_frozen_model,
    load_frozen_selector_from_spec,
    observable_pre_gate_passes,
    selector_spec_payload,
)


def _synthetic_development(episodes: int = 20):
    observations, gate_records = [], []
    raw = {row["label"]: [] for row in PREREGISTERED_CONDITIONS}
    s_values = np.linspace(-1.0, 1.0, episodes)
    for index, s in enumerate(s_values):
        speed = 0.30 + 0.02 * s
        obs = np.zeros(OBS_DIM, dtype=np.float64)
        obs[list(SELECTOR_FEATURE_INDICES)] = [
            s, 0.02*s, -0.1, speed, 0.0, -0.5, 0.15, speed,
        ]
        obs[OBS_RELEASE_SPEED] = speed
        obs[OBS_GATE] = 1.0
        observations.append(obs)
        gate_records.append({
            "episode_index": index,
            "env_id": 0,
            "policy_observation": obs.tolist(),
        })
        base = np.asarray([2.47 + 0.25*s, 0.0])
        for spec in PREREGISTERED_CONDITIONS:
            landing = base.copy()
            if spec["joint_index"] == 0:
                landing[0] -= 0.25 * spec["action"]
            elif spec["joint_index"] == 1:
                landing[1] += 0.04 * spec["action"]
            elif spec["joint_index"] == 2:
                landing[0] += 0.03 * spec["action"]
            raw[spec["label"]].append({
                "contact": True,
                "legal_serve": True,
                "net_contact": False,
                "landing_xy": landing.tolist(),
                "landing_error": float(np.linalg.norm(landing - [2.47, 0.0])),
                "release_velocity": [speed, 0.0, 0.0],
            })
    gate_by_condition = {
        spec["label"]: [dict(row) for row in gate_records]
        for spec in PREREGISTERED_CONDITIONS
    }
    return raw, gate_by_condition, observations


def _oof(raw, records):
    result = cross_validated_observable_selector(raw, records, folds=5)
    assert observable_pre_gate_passes(result)
    return result


def _fit(raw, records):
    return fit_frozen_model(raw, records, _oof(raw, records))


def test_feature_contract_uses_only_first_open_policy_values():
    assert SELECTOR_FEATURE_INDICES == (20, 21, 22, 23, 24, 25, 31, 48)
    assert len(SELECTOR_FEATURE_NAMES) == 8
    assert OBS_RELEASE_SPEED in SELECTOR_FEATURE_INDICES
    assert OBS_GATE not in SELECTOR_FEATURE_INDICES
    assert len(PREREGISTERED_CONDITIONS) == 18
    assert "zero_b" in CONDITION_BY_LABEL
    assert "zero_b" not in FROZEN_CANDIDATE_LABELS


def test_recorder_captures_each_rising_edge_once_and_gates_constant_action():
    constant = np.asarray([0.5, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    recorder = GateObservationRecorder(num_envs=1, action=constant)
    obs = torch.zeros(1, OBS_DIM)
    for gate in (0.0, 0.0, 1.0, 1.0, 0.0, 1.0):
        obs[0, OBS_GATE] = gate
        action = recorder({"policy": obs.clone(), "landing_xy": [999, 999]})
        expected = torch.as_tensor(constant)[None, :] if gate else torch.zeros(1, ACTION_DIM)
        assert torch.equal(action, expected)
    assert [row["episode_index"] for row in recorder.records] == [0, 1]
    assert all(len(row["policy_observation"]) == OBS_DIM for row in recorder.records)
    assert not hasattr(recorder, "env")


def test_fit_rejects_unpaired_gate_observations():
    raw, records, _ = _synthetic_development()
    oof = _oof(raw, records)
    for condition_records in records.values():
        condition_records[0]["policy_observation"][OBS_RELEASE_SPEED] += 0.1
    try:
        fit_frozen_model(raw, records, oof)
    except ValueError as exc:
        assert "differs from deterministic recomputation" in str(exc) or "does not pair" in str(exc)
    else:
        raise AssertionError("unpaired replay must be rejected")


def test_selector_chooses_once_holds_to_contact_and_is_zero_outside_gate():
    raw, records, observations = _synthetic_development()
    model = _fit(raw, records)
    selector = FrozenCenterResidualSelector(model, num_envs=1)

    pre = torch.as_tensor(observations[-1], dtype=torch.float32)[None, :]
    pre[0, OBS_GATE] = 0.0
    assert torch.equal(selector({"policy": pre}), torch.zeros(1, ACTION_DIM))

    first_open = pre.clone()
    first_open[0, OBS_GATE] = 1.0
    chosen = selector({"policy": first_open})
    assert torch.count_nonzero(chosen).item() == 1
    first_label = selector.selected_labels[0]
    assert first_label in model.candidates

    # A contradictory next observation cannot reselect while the gate is open.
    still_open = torch.as_tensor(observations[0], dtype=torch.float32)[None, :]
    still_open[0, OBS_GATE] = 1.0
    assert torch.equal(selector({"policy": still_open}), chosen)
    assert selector.selected_labels[0] == first_label

    post_contact = still_open.clone()
    post_contact[0, OBS_GATE] = 0.0
    assert torch.equal(selector({"policy": post_contact}), torch.zeros(1, ACTION_DIM))
    assert selector.selected_labels[0] is None
    assert len(selector.decision_records) == 1
    record = selector.completed_decision_records()[0]
    assert record["action_end_policy_call_index"] is not None
    assert len(record["policy_observation"]) == OBS_DIM
    assert record["feature_indices"] == list(SELECTOR_FEATURE_INDICES)
    assert len(record["candidate_predictions"]) == len(FROZEN_CANDIDATE_LABELS)
    assert record["model_sha256"] == model.content_sha256()

    # The next episode may make a fresh choice on its own rising edge.
    next_open = still_open.clone()
    next_open[0, OBS_GATE] = 1.0
    next_action = selector({"policy": next_open})
    assert torch.count_nonzero(next_action).item() == 1
    assert not torch.equal(next_action, chosen)
    assert not hasattr(selector, "env")


def test_runtime_ignores_future_labels_and_nonfeature_observation_fields():
    raw, records, observations = _synthetic_development()
    model = _fit(raw, records)
    obs = torch.as_tensor(observations[-1], dtype=torch.float32)[None, :]

    a = FrozenCenterResidualSelector(model)({
        "policy": obs.clone(),
        "landing_xy": [-999.0, 999.0],
        "landing_error": 1000.0,
    })
    changed = obs.clone()
    changed[0, 0:20] = 1234.0
    changed[0, 26:31] = -4321.0
    changed[0, 32:48] = 777.0
    # Restore the gate: index 49 is intentionally part of runtime logic.
    changed[0, OBS_GATE] = 1.0
    b = FrozenCenterResidualSelector(model)({
        "policy": changed,
        "landing_xy": [2.47, 0.0],
        "legal_serve": True,
    })
    assert torch.equal(a, b)


def test_model_json_roundtrip_preserves_predictions(tmp_path):
    raw, records, observations = _synthetic_development()
    model = _fit(raw, records)
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(model.to_dict()))
    loaded = FrozenSelectorModel.from_dict(json.loads(path.read_text()))
    features = observations[-1][list(SELECTOR_FEATURE_INDICES)]
    assert loaded.choose(features)[0] == model.choose(features)[0]
    for label in model.candidates:
        np.testing.assert_allclose(
            loaded.predict_landing(features, label),
            model.predict_landing(features, label),
            rtol=0.0,
            atol=1e-12,
        )
        assert label in CONDITION_BY_LABEL

    malformed = model.to_dict()
    malformed["base_coef"] = malformed["base_coef"][:-1]
    try:
        FrozenSelectorModel.from_dict(malformed)
    except ValueError as exc:
        assert "base_coef" in str(exc)
    else:
        raise AssertionError("strict loader must reject a malformed coefficient shape")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_strict_spec_loader_checks_model_and_all_source_hashes(tmp_path):
    raw, records, _ = _synthetic_development()
    model = _fit(raw, records)
    source = tmp_path / "source.txt"
    source.write_text("frozen source\n")
    sources = {
        name: {"path": str(source.resolve()), "sha256": _sha(source)}
        for name in REQUIRED_SOURCE_INPUTS
    }
    model = replace(model, source_inputs=sources)
    model_path = tmp_path / "selector_model.json"
    model_path.write_text(json.dumps(model.to_dict(), allow_nan=False))
    spec_path = tmp_path / "selector_spec.json"
    spec_path.write_text(json.dumps(selector_spec_payload(model_path, model)))

    spec_hash = _sha(spec_path)
    selector = load_frozen_selector_from_spec(spec_path, spec_hash)
    assert selector.model.artifact_sha256 == _sha(model_path)

    source.write_text("changed source\n")
    try:
        load_frozen_selector_from_spec(spec_path, spec_hash)
    except ValueError as exc:
        assert "source hash mismatch" in str(exc)
    else:
        raise AssertionError("strict loader must fail when a source changes")

    source.write_text("frozen source\n")
    model_path.write_text(model_path.read_text() + "\n")
    try:
        load_frozen_selector_from_spec(spec_path, spec_hash)
    except ValueError as exc:
        assert "model hash mismatch" in str(exc)
    else:
        raise AssertionError("strict loader must fail when the model artifact changes")


def test_grouped_oof_covers_each_episode_without_fold_leakage():
    raw, records, _ = _synthetic_development(episodes=20)
    result = cross_validated_observable_selector(raw, records, folds=5)
    assert len(result["predictions"]) == 20
    seen = set()
    for fold in result["folds"]:
        train, test = set(fold["train_indices"]), set(fold["test_indices"])
        assert train.isdisjoint(test)
        seen.update(test)
    assert seen == set(range(20))
    assert result["protocol"]["feature_indices"] == list(SELECTOR_FEATURE_INDICES)
    assert result["protocol"]["feature_names"] == list(SELECTOR_FEATURE_NAMES)
    assert observable_pre_gate_passes(result)


def test_json_safe_converts_nonfinite_optional_diagnostics_to_null():
    safe = _json_safe({
        "finite": [1.0, np.float32(2.0)],
        "missing": [float("nan"), np.float64("inf"), -float("inf")],
        "array": np.asarray([3.0, np.nan]),
    })
    assert safe == {
        "finite": [1.0, 2.0],
        "missing": [None, None, None],
        "array": [3.0, None],
    }
    json.dumps(safe, allow_nan=False)
