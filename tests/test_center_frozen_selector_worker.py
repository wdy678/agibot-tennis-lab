"""Protocol tests for the single-seed EXP-006 formal worker."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from eval_center_frozen_selector_worker import (  # noqa: E402
    OBS_DIM,
    OBS_GATE,
    SELECTOR_FEATURE_INDICES,
    ZeroFirstOpenRecorder,
    _json_dump,
    _safety_abort_reason,
    load_strict_model,
    normalize_decision_records,
    normalize_episode_record,
    sha256,
)
from frozen_center_residual_selector import (  # noqa: E402
    ACTION_DIM,
    FROZEN_CANDIDATE_LABELS,
    REQUIRED_SOURCE_INPUTS,
    FrozenSelectorModel,
    selector_spec_payload,
)


def _model(source_inputs=None) -> FrozenSelectorModel:
    base_coef = np.zeros((9, 2), dtype=np.float64)
    base_coef[0] = [2.47, 0.0]
    return FrozenSelectorModel(
        feature_mean=np.zeros(8, dtype=np.float64),
        feature_scale=np.ones(8, dtype=np.float64),
        feature_min=np.full(8, -1.0, dtype=np.float64),
        feature_max=np.full(8, 1.0, dtype=np.float64),
        base_coef=base_coef,
        effect_coefs={
            axis: np.zeros((18, 2), dtype=np.float64) for axis in (0, 1, 2)
        },
        candidates=FROZEN_CANDIDATE_LABELS,
        development_safety={
            label: {"safe": True} for label in FROZEN_CANDIDATE_LABELS
        },
        source_inputs={} if source_inputs is None else source_inputs,
    )


def _observation(gate: float = 1.0) -> torch.Tensor:
    obs = torch.zeros(1, OBS_DIM, dtype=torch.float32)
    obs[0, list(SELECTOR_FEATURE_INDICES)] = torch.tensor(
        [0.1, -0.1, 0.2, 0.3, -0.2, 0.4, 0.5, 0.6]
    )
    obs[0, OBS_GATE] = gate
    return obs


def test_zero_worker_records_first_open_and_never_emits_action():
    model = _model()
    recorder = ZeroFirstOpenRecorder(model)
    for gate in (0.0, 1.0, 1.0, 0.0):
        action = recorder({"policy": _observation(gate), "future_label": 999})
        assert torch.equal(action, torch.zeros(1, ACTION_DIM))

    assert len(recorder.decision_records) == 1
    row = recorder.decision_records[0]
    assert row["selected_condition"] == "zero_a"
    assert row["action"] == [0.0] * ACTION_DIM
    assert len(row["policy_observation"]) == 50
    assert len(row["features"]) == 8
    assert len(row["candidate_predictions"]) == len(FROZEN_CANDIDATE_LABELS)
    assert row["action_end_policy_call_index"] > row["action_start_policy_call_index"]


def test_normalized_decision_schema_preserves_full_public_evidence():
    model = _model()
    recorder = ZeroFirstOpenRecorder(model)
    recorder({"policy": _observation(1.0)})
    recorder({"policy": _observation(0.0)})
    recorder.decision_records[0]["worker_episode_step"] = 45

    normalized = normalize_decision_records(
        recorder.decision_records,
        group="zero",
        seed=61005,
        model_file_sha256=model.content_sha256(),
        model_content_sha256=model.content_sha256(),
    )
    assert len(normalized) == 1
    row = normalized[0]
    assert row["first_open_step"] == 45
    assert row["first_open_policy_call_index"] == 0
    assert len(row["policy_observation"]) == 50
    assert row["selector_features"] == [
        row["policy_observation"][index] for index in SELECTOR_FEATURE_INDICES
    ]
    assert row["model_sha256"] == model.content_sha256()
    assert row["model_content_sha256"] == model.content_sha256()


def test_normalizer_fails_closed_on_feature_or_model_hash_drift():
    model = _model()
    recorder = ZeroFirstOpenRecorder(model)
    recorder({"policy": _observation(1.0)})
    recorder({"policy": _observation(0.0)})
    row = recorder.decision_records[0]
    row["worker_episode_step"] = 45
    row["features"][0] += 0.01
    with pytest.raises(RuntimeError, match="features do not match"):
        normalize_decision_records(
            [row], group="zero", seed=1,
            model_file_sha256=model.content_sha256(),
            model_content_sha256=model.content_sha256(),
        )


def test_strict_loader_verifies_declared_sources_and_protocol(tmp_path):
    source_inputs = {}
    source_paths = {}
    for name in sorted(REQUIRED_SOURCE_INPUTS):
        source = tmp_path / f"{name}.source"
        source.write_text(f"sealed {name} input\n")
        source_paths[name] = source
        source_inputs[name] = {
            "path": str(source.resolve()),
            "sha256": sha256(source),
        }
    model = _model(source_inputs)
    model_path = tmp_path / "selector_model.json"
    model_path.write_text(json.dumps(model.to_dict()))
    model_hash = sha256(model_path)
    spec_path = tmp_path / "selector_spec.json"
    spec_path.write_text(json.dumps(selector_spec_payload(model_path, model)))
    spec_hash = sha256(spec_path)

    loaded, payload, file_hash, content_hash, spec, loaded_spec_hash = load_strict_model(
        model_path, model_hash, spec_path, spec_hash
    )
    assert loaded.candidates == FROZEN_CANDIDATE_LABELS
    assert loaded.artifact_sha256 == model_hash
    assert payload["feature_indices"] == list(SELECTOR_FEATURE_INDICES)
    assert spec["model_sha256"] == model_hash
    assert loaded_spec_hash == spec_hash
    assert file_hash == model_hash
    assert content_hash == model.content_sha256()

    source_paths["development"].write_text("tampered\n")
    with pytest.raises(ValueError, match="source hash mismatch"):
        load_strict_model(model_path, model_hash, spec_path, spec_hash)


def test_strict_loader_rejects_unsealed_cli_hashes(tmp_path):
    model_path = tmp_path / "selector_model.json"
    spec_path = tmp_path / "selector_spec.json"
    model_path.write_text("{}")
    spec_path.write_text("{}")
    with pytest.raises(ValueError, match="CLI frozen model hash mismatch"):
        load_strict_model(model_path, "0" * 64, spec_path, sha256(spec_path))
    with pytest.raises(ValueError, match="CLI selector spec hash mismatch"):
        load_strict_model(model_path, sha256(model_path), spec_path, "0" * 64)


def _episode(*, contact=True, legal=True, net=False):
    return {
        "contact": contact,
        "net_cross": legal,
        "landed": legal,
        "legal_serve": legal,
        "net_contact": net,
        "landing_error": 0.1 if legal else None,
        "landing_xy": [2.47, 0.1] if legal else None,
        "release_velocity": [0.3, 0.0, 0.0],
    }


def test_safety_abort_is_checked_at_fifty_complete_episodes():
    assert _safety_abort_reason([_episode()] * 49) is None
    unsafe = [_episode(contact=False, legal=False, net=True)] * 50
    reason = _safety_abort_reason(unsafe)
    assert reason is not None
    assert "contact_rate" in reason and "legal_serve_rate" in reason
    assert "net_contact_rate" in reason


def _raw_episode():
    return {
        "target_xy": [float(np.float32(2.47)), 0.0],
        "release_position": [1.0, 2.0, 3.0],
        "release_velocity": [0.1, 0.2, -0.3],
        "release_time": 0.75,
        "landing_xy": [float("nan"), float("nan")],
        "landing_error": None,
        "prestrike_ball_pos": [float("nan")] * 3,
        "prestrike_ball_vel": [float("nan")] * 3,
    }


def test_episode_normalizer_maps_only_documented_unavailable_vectors_to_null(tmp_path):
    output = tmp_path / "episodes.json"
    payload = [normalize_episode_record(_raw_episode())]

    _json_dump(output, payload)

    text = output.read_text()
    assert "NaN" not in text and "Infinity" not in text
    decoded = json.loads(text, parse_constant=lambda value: pytest.fail(value))
    assert decoded[0]["landing_xy"] is None
    assert decoded[0]["landing_error"] is None
    assert decoded[0]["prestrike_ball_pos"] is None
    assert decoded[0]["prestrike_ball_vel"] is None


@pytest.mark.parametrize("field", ["target_xy", "release_position", "release_velocity"])
def test_episode_normalizer_rejects_nonfinite_protocol_vectors(field):
    row = _raw_episode()
    row[field][0] = float("nan")
    with pytest.raises(RuntimeError, match=field):
        normalize_episode_record(row)


def test_episode_normalizer_rejects_nonfinite_release_time():
    row = _raw_episode()
    row["release_time"] = float("inf")
    with pytest.raises(RuntimeError, match="release_time"):
        normalize_episode_record(row)


def test_episode_normalizer_rejects_partial_optional_sentinels():
    row = _raw_episode()
    row["prestrike_ball_pos"] = [float("nan"), 0.0, float("nan")]
    with pytest.raises(RuntimeError, match="partial non-finite"):
        normalize_episode_record(row)


@pytest.mark.parametrize("field", ["landing_xy", "prestrike_ball_pos", "prestrike_ball_vel"])
def test_episode_normalizer_rejects_all_infinite_optional_vectors(field):
    row = _raw_episode()
    row[field] = [float("inf")] * len(row[field])
    with pytest.raises(RuntimeError, match=field):
        normalize_episode_record(row)


def test_episode_normalizer_rejects_landing_error_missingness_mismatch():
    row = _raw_episode()
    row["landing_xy"] = [2.5, 0.0]
    with pytest.raises(RuntimeError, match="landing_xy must be entirely unavailable"):
        normalize_episode_record(row)


def test_episode_normalizer_preserves_finite_record():
    row = _raw_episode()
    row.update({
        "landing_xy": [2.5, 0.1],
        "landing_error": 0.1044,
        "prestrike_ball_pos": [1.0, 2.0, 3.0],
        "prestrike_ball_vel": [0.1, 0.2, 0.3],
    })
    normalized = normalize_episode_record(row)
    assert normalized["landing_xy"] == row["landing_xy"]
    assert normalized["landing_error"] == row["landing_error"]
    assert normalized["prestrike_ball_pos"] == row["prestrike_ball_pos"]


def test_strict_json_writer_rejects_unclassified_nonfinite_value(tmp_path):
    with pytest.raises(RuntimeError, match=r"payload\.diagnostic\[1\]"):
        _json_dump(tmp_path / "bad.json", {"diagnostic": [0.0, float("nan")]})
