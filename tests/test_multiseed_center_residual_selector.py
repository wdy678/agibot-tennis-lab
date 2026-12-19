"""Contract tests for the frozen EXP-007 multi-seed selector."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

import multiseed_center_residual_selector as m  # noqa: E402


def _synthetic_development():
    raw = {}
    gates = {}
    for seed_index, seed in enumerate(m.DEVELOPMENT_SEEDS):
        raw[seed] = {label: [] for label in m.DEVELOPMENT_LABELS}
        gates[seed] = {label: [] for label in m.DEVELOPMENT_LABELS}
        for episode in range(m.DEVELOPMENT_EPISODES_PER_SEED):
            # This is intentionally a nonlinear public-observation relation.
            s = -1.0 + 2.0 * episode / (m.DEVELOPMENT_EPISODES_PER_SEED - 1)
            u = (episode % 7 - 3) / 3.0
            features = np.asarray([
                0.06 * s + 0.002 * seed_index,
                -0.02 + 0.01 * u,
                0.04 + 0.005 * s * s,
                0.12 + 0.03 * s,
                0.48 + 0.02 * u,
                -0.32 + 0.02 * s,
                0.22 + 0.01 * u,
                0.29 + 0.025 * s + 0.002 * seed_index,
            ])
            obs = np.zeros(m.OBS_DIM, dtype=np.float64)
            obs[list(m.SELECTOR_FEATURE_INDICES)] = features
            obs[m.OBS_GATE] = 1.0
            gate = {
                "episode_index": episode,
                "env_id": 0,
                "policy_observation": obs.tolist(),
            }
            # The baseline error varies strongly with the public state.  Axis 0
            # actions cancel it; candidate effects remain seed invariant so LOSO
            # uncertainty stays low and the development gate passes.
            base_x = 2.47 + 0.205 * s + 0.045 * s * s
            base_y = 0.015 * u
            for label in m.DEVELOPMENT_LABELS:
                spec = m.CONDITION_BY_LABEL[label]
                x, y = base_x, base_y
                if spec["joint_index"] == 0:
                    x -= 0.205 * float(spec["action"])
                elif spec["joint_index"] == 1:
                    y += 0.04 * float(spec["action"])
                elif spec["joint_index"] == 2:
                    x += 0.035 * float(spec["action"])
                landing = np.asarray([x, y])
                raw[seed][label].append({
                    "contact": True,
                    "legal_serve": True,
                    "net_contact": False,
                    "landing_xy": landing.tolist(),
                    "landing_error": float(np.linalg.norm(landing - m.TARGET_XY)),
                })
                gates[seed][label].append({
                    "episode_index": gate["episode_index"],
                    "env_id": gate["env_id"],
                    "policy_observation": list(gate["policy_observation"]),
                })
    return raw, gates


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_inputs(tmp_path: Path) -> dict[str, dict[str, str]]:
    result = {}
    for index, name in enumerate(sorted(m.REQUIRED_SOURCE_INPUTS)):
        if name == "contract":
            result[name] = {
                "path": str(m.CONTRACT_PATH.resolve()),
                "sha256": m.CONTRACT_SHA256,
            }
            continue
        path = tmp_path / f"source_{index}_{name}.txt"
        path.write_text(f"{name}\n")
        result[name] = {"path": str(path.resolve()), "sha256": _sha(path)}
    return result


def _passing_oof(raw, gates):
    result = m.cross_validated_multiseed_selector(raw, gates)
    assert m.multiseed_pre_gate_passes(result), result
    return result


def _fit(tmp_path: Path):
    raw, gates = _synthetic_development()
    oof = _passing_oof(raw, gates)
    return m.fit_frozen_multiseed_model(
        raw, gates, oof, _source_inputs(tmp_path)
    ), raw, gates, oof


def test_frozen_feature_action_and_basis_contract():
    assert m.CONTRACT_SHA256 == (
        "9bc1f12dbf419ab01a7805a925bd283ce14f7014f951043fdaafd8cdc67ff3bc"
    )
    assert _sha(m.CONTRACT_PATH) == m.CONTRACT_SHA256
    assert m.SELECTOR_FEATURE_INDICES == (20, 21, 22, 23, 24, 25, 31, 48)
    assert m.OBS_GATE == 49
    assert m.OBS_GATE not in m.SELECTOR_FEATURE_INDICES
    assert m.RIDGE_ALPHA == 1.0e-2
    assert m.UNCERTAINTY_LAMBDA == 1.0
    assert m.MIN_CONSERVATIVE_GAIN_M == 0.01
    assert m.STATE_BASIS_DIM == 45
    assert m.EFFECT_BASIS_DIM == 10
    z = np.arange(16, dtype=np.float64).reshape(2, 8) / 10
    assert m._state_basis(z).shape == (2, 45)
    np.testing.assert_array_equal(
        m._state_basis(z)[:, :9], np.column_stack([np.ones(2), z])
    )
    assert m._effect_basis(z, 0.0).shape == (2, 10)
    np.testing.assert_array_equal(m._effect_basis(z, 0.0), np.zeros((2, 10)))
    assert len(m.DEVELOPMENT_LABELS) == 18
    assert "zero_b" not in m.FROZEN_CANDIDATE_LABELS
    assert len(m.FROZEN_CANDIDATE_LABELS) == 15
    assert np.max(np.abs(np.stack([
        m.action_for(label) for label in m.FROZEN_CANDIDATE_LABELS
    ]))) <= 1.0


def test_loso_is_three_seed_grouped_and_passes_synthetic_gate():
    raw, gates = _synthetic_development()
    result = _passing_oof(raw, gates)
    assert result["protocol"]["folding"] == "leave_one_seed_out"
    assert len(result["predictions"]) == 120
    assert result["delta_hit15_rate"] >= 0.10
    assert result["delta_mean_error_m"] <= -0.02
    assert result["development_seeds_improve_both"] >= 2
    assert set(result["per_seed"]) == {str(s) for s in m.DEVELOPMENT_SEEDS}
    for held_seed, row in result["per_seed"].items():
        assert int(held_seed) not in row["train_seeds"]
        assert len(row["train_seeds"]) == 2
        assert set(row["gain_uncertainty_m"]) == set(m.FROZEN_CANDIDATE_LABELS)
    safety = result["candidate_safety"]
    assert set(safety) == {"per_seed", "pooled"}
    assert set(safety["per_seed"]) == {str(s) for s in m.DEVELOPMENT_SEEDS}
    for seed in m.DEVELOPMENT_SEEDS:
        seed_rows = safety["per_seed"][str(seed)]
        assert set(seed_rows) == set(m.FROZEN_CANDIDATE_LABELS)
        assert all(
            row["episodes"] == m.DEVELOPMENT_EPISODES_PER_SEED
            for row in seed_rows.values()
        )
    assert set(safety["pooled"]) == set(m.FROZEN_CANDIDATE_LABELS)
    assert all(
        row["episodes"]
        == len(m.DEVELOPMENT_SEEDS) * m.DEVELOPMENT_EPISODES_PER_SEED
        for row in safety["pooled"].values()
    )


def test_candidate_safety_exposes_single_seed_failure_without_hiding_in_pool():
    raw, gates = _synthetic_development()
    seed = m.DEVELOPMENT_SEEDS[0]
    label = "j2_p050"
    # Four failures make this seed unsafe, while the 116/120 pooled successes
    # still pass all pooled safety thresholds.  Both facts must remain visible.
    for row in raw[seed][label][:4]:
        row["contact"] = False
        row["legal_serve"] = False
    result = m.cross_validated_multiseed_selector(raw, gates)
    safety = result["candidate_safety"]
    assert safety["per_seed"][str(seed)][label]["contact_rate"] == pytest.approx(0.9)
    assert safety["per_seed"][str(seed)][label]["safe"] is False
    assert safety["pooled"][label]["contact_rate"] == pytest.approx(116 / 120)
    assert safety["pooled"][label]["safe"] is True


def test_development_pairing_and_seed_contract_fail_closed():
    raw, gates = _synthetic_development()
    gates[m.DEVELOPMENT_SEEDS[0]]["j0_m100"][3]["policy_observation"][20] += 1e-8
    with pytest.raises(ValueError, match="first-open pairing failed"):
        m.cross_validated_multiseed_selector(raw, gates)

    raw, gates = _synthetic_development()
    raw[61006] = raw.pop(m.DEVELOPMENT_SEEDS[0])
    gates[61006] = gates.pop(m.DEVELOPMENT_SEEDS[0])
    with pytest.raises(ValueError, match="seeds must be exactly"):
        m.cross_validated_multiseed_selector(raw, gates)

    for forbidden in (61006, 61007, 61008, 61009, 61010, 61011, 63003):
        assert forbidden in m.FORMAL_SEEDS_FORBIDDEN_IN_DEVELOPMENT


def test_fit_requires_exact_passed_oof_and_complete_source_hashes(tmp_path):
    raw, gates = _synthetic_development()
    oof = _passing_oof(raw, gates)
    sources = _source_inputs(tmp_path)
    changed = json.loads(json.dumps(oof))
    changed["delta_hit15_rate"] += 0.01
    with pytest.raises(ValueError, match="deterministic recomputation"):
        m.fit_frozen_multiseed_model(raw, gates, changed, sources)

    missing = dict(sources)
    missing.pop("exp006_model")
    with pytest.raises(ValueError, match="source inputs mismatch"):
        m.fit_frozen_multiseed_model(raw, gates, oof, missing)

    path = Path(sources["development"]["path"])
    path.write_text("drift\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        m.fit_frozen_multiseed_model(raw, gates, oof, sources)


def test_ood_and_low_gain_fall_back_to_exact_zero(tmp_path):
    model, *_ = _fit(tmp_path)
    midpoint = (model.feature_min + model.feature_max) / 2.0
    ood = midpoint.copy()
    ood[0] = model.feature_max[0] + 1e-12
    decision = model.decide(ood)
    assert decision["selected_label"] == "zero_a"
    assert decision["fallback_reason"] == "ood"
    assert decision["candidate_predictions"] == []
    np.testing.assert_array_equal(m.action_for(decision["selected_label"]), np.zeros(7))

    conservative = replace(
        model,
        gain_uncertainty_m={
            label: (0.0 if label == "zero_a" else 100.0)
            for label in m.FROZEN_CANDIDATE_LABELS
        },
    )
    decision = conservative.decide(midpoint)
    assert decision["selected_label"] == "zero_a"
    assert decision["fallback_reason"] == "insufficient_conservative_gain"
    assert decision["best_conservative_gain_m"] < 0.01


@pytest.mark.parametrize("open_calls", [5, 6, 7])
def test_runtime_chooses_once_holds_for_natural_gate_and_zeroes_outside(
    tmp_path, open_calls
):
    model, *_ = _fit(tmp_path)
    selector = m.MultiseedCenterResidualSelector(model)
    obs = torch.zeros(1, m.OBS_DIM)
    feature = torch.as_tensor(
        (model.feature_min + model.feature_max) / 2.0, dtype=torch.float32
    )
    obs[0, list(m.SELECTOR_FEATURE_INDICES)] = feature
    assert torch.equal(selector({"policy": obs}), torch.zeros(1, m.ACTION_DIM))

    obs[0, m.OBS_GATE] = 1.0
    first = selector({"policy": obs})
    assert torch.isfinite(first).all()
    for _ in range(open_calls - 1):
        changed = obs.clone()
        changed[0, list(m.SELECTOR_FEATURE_INDICES)] = feature.flip(0)
        assert torch.equal(selector({"policy": changed}), first)
    assert len(selector.decision_records) == 1

    obs[0, m.OBS_GATE] = 0.0
    assert torch.equal(selector({"policy": obs}), torch.zeros(1, m.ACTION_DIM))
    record = selector.completed_decision_records()[0]
    assert record["gate_open_policy_calls"] == open_calls
    assert record["action_end_policy_call_index"] is not None
    assert record["feature_indices"] == list(m.SELECTOR_FEATURE_INDICES)
    assert len(record["policy_observation"]) == m.OBS_DIM
    assert not hasattr(selector, "env")


def test_runtime_ignores_extras_and_nonfeature_policy_values(tmp_path):
    model, *_ = _fit(tmp_path)
    obs = torch.zeros(1, m.OBS_DIM)
    obs[0, list(m.SELECTOR_FEATURE_INDICES)] = torch.as_tensor(
        (model.feature_min + model.feature_max) / 2.0, dtype=torch.float32
    )
    obs[0, m.OBS_GATE] = 1.0
    a = m.MultiseedCenterResidualSelector(model)({
        "policy": obs.clone(), "landing_xy": [999, 999], "episode": {"private": 1}
    })
    changed = obs.clone()
    nonfeatures = sorted(set(range(m.OBS_DIM)) - set(m.SELECTOR_FEATURE_INDICES) - {m.OBS_GATE})
    changed[0, nonfeatures] = 1234.0
    b = m.MultiseedCenterResidualSelector(model)({
        "policy": changed, "landing_xy": [2.47, 0.0]
    })
    assert torch.equal(a, b)


def test_model_spec_strict_roundtrip_and_hash_fail_closed(tmp_path):
    model, *_ = _fit(tmp_path)
    model_path = tmp_path / "selector_model.json"
    m.write_strict_json(model_path, model.to_dict())
    loaded = m.MultiseedSelectorModel.from_file(model_path, _sha(model_path))
    assert loaded.to_dict()["contract_sha256"] == m.CONTRACT_SHA256
    assert set(loaded.development_safety) == {"per_seed", "pooled"}
    point = (model.feature_min + model.feature_max) / 2.0
    assert loaded.decide(point)["selected_label"] == model.decide(point)["selected_label"]

    spec_path = tmp_path / "selector_spec.json"
    m.write_strict_json(spec_path, m.selector_spec_payload(model_path, loaded))
    selector = m.load_multiseed_selector_from_spec(spec_path, _sha(spec_path))
    assert selector.model.artifact_sha256 == _sha(model_path)

    with pytest.raises(ValueError, match="spec hash mismatch"):
        m.load_multiseed_selector_from_spec(spec_path, "0" * 64)

    payload = json.loads(model_path.read_text())
    payload["gain_uncertainty_m"]["j0_m100"] = float("nan")
    model_path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="gain uncertainties"):
        m.MultiseedSelectorModel.from_file(model_path, _sha(model_path))


def test_strict_loader_rejects_action_mapping_and_source_drift(tmp_path):
    model, *_ = _fit(tmp_path)
    payload = model.to_dict()
    payload["candidate_actions"]["j0_m100"][0] = 0.0
    with pytest.raises(ValueError, match="action mapping"):
        m.MultiseedSelectorModel.from_dict(payload)

    payload = model.to_dict()
    del payload["development_safety"]["per_seed"][str(m.DEVELOPMENT_SEEDS[0])]
    with pytest.raises(ValueError, match="safety seed coverage"):
        m.MultiseedSelectorModel.from_dict(payload)

    payload = model.to_dict()
    payload["contract_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="frozen contract"):
        m.MultiseedSelectorModel.from_dict(payload)

    model_path = tmp_path / "selector_model.json"
    m.write_strict_json(model_path, model.to_dict())
    source_path = Path(model.source_inputs["development"]["path"])
    source_path.write_text("drift after seal\n")
    with pytest.raises(ValueError, match="source input hash mismatch"):
        m.MultiseedSelectorModel.from_file(model_path, _sha(model_path))
