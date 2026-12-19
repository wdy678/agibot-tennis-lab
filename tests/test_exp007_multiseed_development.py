"""Offline protocol tests for EXP-007 multi-seed development inputs."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

import build_exp007_development_index as index_builder  # noqa: E402
import collect_exp007_multiseed_development as collector  # noqa: E402
from collect_exp007_multiseed_development import (  # noqa: E402
    CONDITION_ORDER,
    CONTRACT_ID,
    FORMAL_EPISODES,
    FORBIDDEN_SEEDS,
    OBS_DIM,
    OBS_GATE,
    SELECTOR_FEATURE_INDICES,
    SELECTOR_FEATURE_NAMES,
    _action_vector,
    _json_dump,
    _sha256,
    normalize_seed_payload,
    parse_args,
)


def _raw_payload(seed: int, episodes: int, *, exp007: bool = True) -> dict:
    conditions = {}
    for label in CONDITION_ORDER:
        completed, gates = [], []
        for episode_index in range(episodes):
            speed = 0.45 + 0.001 * episode_index
            observation = np.zeros(OBS_DIM, dtype=np.float64)
            observation[list(SELECTOR_FEATURE_INDICES)] = [
                0.10 + 0.001 * episode_index,
                -0.02,
                0.03,
                speed,
                -0.01,
                -0.50,
                0.15,
                speed,
            ]
            observation[OBS_GATE] = 1.0
            gates.append({
                "episode_index": episode_index,
                "env_id": 0,
                "policy_observation": observation.tolist(),
                "selector_features": observation[list(SELECTOR_FEATURE_INDICES)].tolist(),
                "confirmed_release_speed_mps": speed,
            })
            no_landing = episode_index == 0
            completed.append({
                "contact": True,
                "legal_serve": not no_landing,
                "net_contact": False,
                "landing_xy": (
                    [float("nan"), float("nan")]
                    if no_landing and exp007 else None if no_landing else [2.47, 0.0]
                ),
                "landing_error": None if no_landing else 0.0,
                "release_position": [1.0, 0.0, 0.8],
                "release_velocity": [speed, 0.0, 0.0],
                "release_time": 0.1,
            })
        conditions[label] = {
            "action": _action_vector(label).tolist(),
            "metrics": {"contact_rate": 1.0},
            "gate_records": gates,
            "episodes": completed,
        }
    payload = {
        "kind": (
            "exp007_development_first_open_observations"
            if exp007 else "exp006_development_first_open_observations"
        ),
        "status": "complete",
        "seed": seed,
        "episodes": episodes,
        "feature_indices": list(SELECTOR_FEATURE_INDICES),
        "feature_names": list(SELECTOR_FEATURE_NAMES),
        "conditions": conditions,
    }
    if exp007:
        payload.update({"contract": CONTRACT_ID, "mode": "formal" if episodes == 40 else "smoke"})
    return payload


def _write_new_run(run_dir: Path, seed: int) -> dict:
    run_dir.mkdir()
    normalized = normalize_seed_payload(
        _raw_payload(seed, FORMAL_EPISODES), seed=seed, mode="formal"
    )
    development_path = run_dir / "development.json"
    log_path = run_dir / "run.log"
    _json_dump(development_path, normalized)
    log_path.write_text(f"synthetic seed {seed}\n", encoding="utf-8")
    manifest = {
        "contract": CONTRACT_ID,
        "kind": "exp007_development_seed_run",
        "status": "complete",
        "seed": seed,
        "mode": "formal",
        "episodes_per_condition": FORMAL_EPISODES,
        "condition_count": len(CONDITION_ORDER),
        "episodes_total": len(CONDITION_ORDER) * FORMAL_EPISODES,
        "num_envs": 1,
        "forbidden_seeds": list(FORBIDDEN_SEEDS),
        "source_sha256": index_builder._current_source_sha256(),
        "development_sha256": _sha256(development_path),
        "output_sha256": {"development.json": _sha256(development_path)},
        "run_log_sha256": _sha256(log_path),
        "pairing_audit": normalized["pairing_audit"],
    }
    _json_dump(run_dir / "manifest.json", manifest)
    return normalized


def test_smoke_normalization_is_strict_paired_and_explicit() -> None:
    normalized = normalize_seed_payload(
        _raw_payload(63001, 1), seed=63001, mode="smoke"
    )
    assert normalized["episodes"] == 1
    assert normalized["pairing_audit"]["episodes_per_condition"] == 1
    assert normalized["pairing_audit"]["passed"] is True
    for label, condition in normalized["conditions"].items():
        episode = condition["episodes"][0]
        gate = condition["gate_records"][0]
        assert episode["landing_xy"] is None
        assert episode["development_seed"] == 63001
        assert episode["condition"] == label
        assert gate["development_seed"] == 63001
        json.dumps(condition, allow_nan=False)


def test_approved_contract_hash_is_literal_and_enforced(monkeypatch) -> None:
    assert collector.CONTRACT_SHA256 == (
        "9bc1f12dbf419ab01a7805a925bd283ce14f7014f951043fdaafd8cdc67ff3bc"
    )
    assert collector._sha256(collector.EXP007_CONTRACT_PATH) == collector.CONTRACT_SHA256
    monkeypatch.setattr(collector, "CONTRACT_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="contract hash drifted"):
        collector._source_paths()


def test_formal_normalization_has_18_by_40_and_provenance() -> None:
    normalized = normalize_seed_payload(
        _raw_payload(63002, FORMAL_EPISODES), seed=63002, mode="formal"
    )
    assert len(normalized["conditions"]) == 18
    assert sum(len(row["episodes"]) for row in normalized["conditions"].values()) == 720
    last = normalized["conditions"][CONDITION_ORDER[-1]]["episodes"][-1]
    assert (last["development_seed"], last["seed_episode_index"]) == (63002, 39)


def test_normalization_rejects_pairing_and_provenance_mismatch() -> None:
    bad_pair = _raw_payload(63001, 1)
    bad_pair["conditions"][CONDITION_ORDER[-1]]["gate_records"][0][
        "policy_observation"
    ][20] += 0.1
    bad_pair["conditions"][CONDITION_ORDER[-1]]["gate_records"][0][
        "selector_features"
    ][0] += 0.1
    with pytest.raises(ValueError, match="first-open observation mismatch"):
        normalize_seed_payload(bad_pair, seed=63001, mode="smoke")

    bad_provenance = _raw_payload(63001, 1)
    bad_provenance["conditions"][CONDITION_ORDER[0]]["episodes"][0][
        "development_seed"
    ] = 61006
    with pytest.raises(ValueError, match="provenance mismatch"):
        normalize_seed_payload(bad_provenance, seed=63001, mode="smoke")


def test_normalization_rejects_action_and_required_nonfinite() -> None:
    bad_action = _raw_payload(63001, 1)
    bad_action["conditions"][CONDITION_ORDER[-1]]["action"][0] = 0.123
    with pytest.raises(ValueError, match="action registry mismatch"):
        normalize_seed_payload(bad_action, seed=63001, mode="smoke")

    bad_release = _raw_payload(63001, 1)
    bad_release["conditions"][CONDITION_ORDER[0]]["episodes"][0][
        "release_velocity"
    ][0] = float("nan")
    with pytest.raises(ValueError, match="release_velocity"):
        normalize_seed_payload(bad_release, seed=63001, mode="smoke")


@pytest.mark.parametrize("seed", [61006, 61009, 63003])
def test_collector_cli_rejects_formal_validation_seed(seed: int) -> None:
    with pytest.raises(SystemExit):
        parse_args([
            "--seed", str(seed), "--mode", "smoke", "--output-dir", "/tmp/unused",
        ])


def test_fixed_index_accepts_exact_three_seed_inputs(tmp_path: Path, monkeypatch) -> None:
    legacy_path = tmp_path / "sealed_legacy.json"
    _json_dump(legacy_path, _raw_payload(20261116, FORMAL_EPISODES, exp007=False))
    monkeypatch.setattr(index_builder, "LEGACY_PATH", legacy_path)
    monkeypatch.setattr(index_builder, "LEGACY_SHA256", _sha256(legacy_path))
    run_63001, run_63002 = tmp_path / "seed63001", tmp_path / "seed63002"
    _write_new_run(run_63001, 63001)
    _write_new_run(run_63002, 63002)

    index = index_builder.build_index_payload(run_63001, run_63002)
    assert index["development_seeds"] == [20261116, 63001, 63002]
    assert index["paired_groups"] == 120
    assert index["condition_episodes_total"] == 2160
    assert index["new_condition_episodes"] == 1440
    assert [row["held_out_seed"] for row in index["split_protocol"]["folds"]] == [
        20261116, 63001, 63002,
    ]
    assert len(index["pair_map"]) == 120
    assert [row["seed"] for row in index["sources"]] == [20261116, 63001, 63002]
    json.dumps(index, allow_nan=False)


def test_fixed_index_rejects_hash_tamper_and_validation_path(
    tmp_path: Path, monkeypatch
) -> None:
    legacy_path = tmp_path / "sealed_legacy.json"
    _json_dump(legacy_path, _raw_payload(20261116, FORMAL_EPISODES, exp007=False))
    monkeypatch.setattr(index_builder, "LEGACY_PATH", legacy_path)
    monkeypatch.setattr(index_builder, "LEGACY_SHA256", _sha256(legacy_path))
    run_63001, run_63002 = tmp_path / "seed63001", tmp_path / "seed63002"
    _write_new_run(run_63001, 63001)
    _write_new_run(run_63002, 63002)
    with (run_63001 / "development.json").open("a", encoding="utf-8") as stream:
        stream.write(" \n")
    with pytest.raises(ValueError, match="development SHA mismatch"):
        index_builder.build_index_payload(run_63001, run_63002)

    validation = tmp_path / "frozen_selector_validation" / "seed63001"
    validation.parent.mkdir()
    validation.mkdir()
    with pytest.raises(ValueError, match="formal validation directory"):
        index_builder._load_new_seed_run(validation, 63001)


def test_index_rejects_forbidden_seed_in_record_provenance(
    tmp_path: Path, monkeypatch
) -> None:
    legacy_path = tmp_path / "sealed_legacy.json"
    _json_dump(legacy_path, _raw_payload(20261116, FORMAL_EPISODES, exp007=False))
    monkeypatch.setattr(index_builder, "LEGACY_PATH", legacy_path)
    monkeypatch.setattr(index_builder, "LEGACY_SHA256", _sha256(legacy_path))
    run_63001, run_63002 = tmp_path / "seed63001", tmp_path / "seed63002"
    normalized = _write_new_run(run_63001, 63001)
    _write_new_run(run_63002, 63002)
    poisoned = copy.deepcopy(normalized)
    poisoned["conditions"][CONDITION_ORDER[0]]["gate_records"][0][
        "development_seed"
    ] = 61008
    _json_dump(run_63001 / "development.json", poisoned)
    manifest = json.loads((run_63001 / "manifest.json").read_text(encoding="utf-8"))
    development_sha = _sha256(run_63001 / "development.json")
    manifest["development_sha256"] = development_sha
    manifest["output_sha256"]["development.json"] = development_sha
    _json_dump(run_63001 / "manifest.json", manifest)
    with pytest.raises(ValueError, match="forbidden formal seed"):
        index_builder.build_index_payload(run_63001, run_63002)


def test_index_rejects_missing_or_drifted_source_hashes(tmp_path: Path) -> None:
    run_dir = tmp_path / "seed63001"
    _write_new_run(run_dir, 63001)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("source_sha256")
    _json_dump(manifest_path, manifest)
    with pytest.raises(ValueError, match="lacks source_sha256"):
        index_builder._load_new_seed_run(run_dir, 63001)

    manifest["source_sha256"] = index_builder._current_source_sha256()
    key = "scripts/mujoco_rl/center_residual_baseline.py"
    manifest["source_sha256"][key] = "0" * 64
    _json_dump(manifest_path, manifest)
    with pytest.raises(ValueError, match="source hashes differ"):
        index_builder._load_new_seed_run(run_dir, 63001)
