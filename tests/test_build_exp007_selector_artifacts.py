"""Synthetic, offline tests for the EXP-007 OOF/fit artifact builder."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

import build_exp007_selector_artifacts as builder  # noqa: E402
import collect_exp007_multiseed_development as collector  # noqa: E402
import multiseed_center_residual_selector as selector  # noqa: E402


def _episode(seed_index: int, episode: int, label: str, improving: bool) -> tuple[dict, dict]:
    s = -1.0 + 2.0 * episode / (selector.DEVELOPMENT_EPISODES_PER_SEED - 1)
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
    obs = np.zeros(selector.OBS_DIM, dtype=np.float64)
    obs[list(selector.SELECTOR_FEATURE_INDICES)] = features
    obs[selector.OBS_GATE] = 1.0
    base_x = 2.47 + 0.205 * s + 0.045 * s * s
    base_y = 0.015 * u
    spec = selector.CONDITION_BY_LABEL[label]
    x, y = base_x, base_y
    if improving and spec["joint_index"] == 0:
        x -= 0.205 * float(spec["action"])
    elif improving and spec["joint_index"] == 1:
        y += 0.04 * float(spec["action"])
    elif improving and spec["joint_index"] == 2:
        x += 0.035 * float(spec["action"])
    landing = np.asarray([x, y])
    speed = float(features[-1])
    record = {
        "contact": True,
        "legal_serve": True,
        "net_contact": False,
        "landing_xy": landing.tolist(),
        "landing_error": float(np.linalg.norm(landing - selector.TARGET_XY)),
        "release_position": [1.0, 0.0, 0.8],
        "release_velocity": [speed, 0.0, 0.0],
        "release_time": 0.1,
    }
    gate = {
        "episode_index": episode,
        "env_id": 0,
        "policy_observation": obs.tolist(),
        "selector_features": features.tolist(),
        "confirmed_release_speed_mps": speed,
    }
    return record, gate


def _payload(seed: int, improving: bool, legacy: bool) -> dict:
    seed_index = selector.DEVELOPMENT_SEEDS.index(seed)
    conditions = {}
    for label in collector.CONDITION_ORDER:
        episodes, gates = zip(*[
            _episode(seed_index, episode, label, improving)
            for episode in range(collector.FORMAL_EPISODES)
        ])
        conditions[label] = {
            "action": collector._action_vector(label).tolist(),
            "metrics": {},
            "episodes": list(episodes),
            "gate_records": list(gates),
        }
    payload = {
        "kind": (
            "exp006_development_first_open_observations"
            if legacy else "exp007_development_first_open_observations"
        ),
        "status": "complete",
        "seed": seed,
        "episodes": collector.FORMAL_EPISODES,
        "feature_indices": list(selector.SELECTOR_FEATURE_INDICES),
        "feature_names": list(selector.SELECTOR_FEATURE_NAMES),
        "conditions": conditions,
    }
    if not legacy:
        payload.update({"contract": selector.CONTRACT_ID, "mode": "formal"})
    return payload


def _write_index_run(tmp_path: Path, improving: bool = True) -> Path:
    source_declarations = []
    for seed in selector.DEVELOPMENT_SEEDS:
        legacy = seed == selector.DEVELOPMENT_SEEDS[0]
        seed_dir = tmp_path / f"source_{seed}"
        seed_dir.mkdir()
        raw_payload = _payload(seed, improving, legacy)
        normalized = collector.normalize_seed_payload(
            raw_payload,
            seed=seed,
            mode="legacy" if legacy else "formal",
            legacy=legacy,
        )
        development_path = seed_dir / "development.json"
        # The sealed legacy index points to the historical EXP-006 raw file;
        # new EXP-007 seed runs point to normalized strict-JSON artifacts.
        collector._json_dump(development_path, raw_payload if legacy else normalized)
        if legacy:
            source_declarations.append({
                "seed": seed,
                "legacy": True,
                "path": str(development_path.resolve()),
                "sha256": collector._sha256(development_path),
                "normalized_content_sha256": collector._canonical_sha(normalized),
                "pairing_audit": normalized["pairing_audit"],
            })
            continue
        log_path = seed_dir / "run.log"
        log_path.write_text(f"synthetic {seed}\n", encoding="utf-8")
        source_manifest = {
            "source_sha256": builder._current_source_sha256(),
            "development_sha256": collector._sha256(development_path),
        }
        source_manifest_path = seed_dir / "manifest.json"
        collector._json_dump(source_manifest_path, source_manifest)
        source_declarations.append({
            "seed": seed,
            "legacy": False,
            "run_dir": str(seed_dir.resolve()),
            "development_path": str(development_path.resolve()),
            "development_sha256": collector._sha256(development_path),
            "manifest_path": str(source_manifest_path.resolve()),
            "manifest_sha256": collector._sha256(source_manifest_path),
            "run_log_path": str(log_path.resolve()),
            "run_log_sha256": collector._sha256(log_path),
            "normalized_content_sha256": collector._canonical_sha(normalized),
            "pairing_audit": normalized["pairing_audit"],
        })
    index = {
        "contract": selector.CONTRACT_ID,
        "kind": builder.INDEX_KIND,
        "status": "complete",
        "development_seeds": list(selector.DEVELOPMENT_SEEDS),
        "forbidden_seeds": list(collector.FORBIDDEN_SEEDS),
        "condition_order": list(collector.CONDITION_ORDER),
        "condition_count": len(collector.CONDITION_ORDER),
        "episodes_per_seed_condition": collector.FORMAL_EPISODES,
        "paired_groups": 120,
        "condition_episodes_total": 2160,
        "new_condition_episodes": 1440,
        "sources": source_declarations,
        "pair_map": builder._expected_pair_map(),
        "split_protocol": {
            "kind": "leave_one_development_seed_out",
            "uses_formal_validation_seeds": False,
            "folds": builder._expected_folds(),
        },
    }
    run_dir = tmp_path / "index_run"
    run_dir.mkdir()
    index_path = run_dir / "development_index.json"
    log_path = run_dir / "run.log"
    collector._json_dump(index_path, index)
    log_path.write_text("synthetic index\n", encoding="utf-8")
    manifest = {
        "contract": selector.CONTRACT_ID,
        "kind": "exp007_development_index_run",
        "status": "complete",
        "development_seeds": list(selector.DEVELOPMENT_SEEDS),
        "forbidden_seeds": list(collector.FORBIDDEN_SEEDS),
        "input_sources": source_declarations,
        "output_sha256": {"development_index.json": collector._sha256(index_path)},
        "run_log_sha256": collector._sha256(log_path),
    }
    collector._json_dump(run_dir / "manifest.json", manifest)
    return run_dir


def test_pass_writes_evidence_and_seals_model_spec(tmp_path: Path) -> None:
    index_run = _write_index_run(tmp_path)
    output = tmp_path / "artifact_run"
    assert builder.build_artifacts(index_run, output) == 0
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["pre_gate_passed"] is True
    assert manifest["research_branch"] == "development_pre_gate_passed"
    assert manifest["formal_validation_seeds_used"] == []
    assert manifest["deployable_artifacts_written"] == [
        "selector_model.json", "selector_spec.json",
    ]
    for name in (
        "raw_loaded_source_map.json", "oof_metrics.json", "decision_records.json",
        "candidate_safety.json", "selector_model.json", "selector_spec.json",
        "manifest.json", "run.log", "report.md",
    ):
        assert (output / name).is_file()
    oof = json.loads((output / "oof_metrics.json").read_text())
    assert oof["contract_sha256"] == selector.CONTRACT_SHA256
    assert len(oof["predictions"]) == 120
    assert set(oof["candidate_safety"]) == {"per_seed", "pooled"}


def test_failed_pre_gate_is_valid_negative_run_and_does_not_seal(tmp_path: Path) -> None:
    index_run = _write_index_run(tmp_path, improving=False)
    output = tmp_path / "artifact_run"
    assert builder.build_artifacts(index_run, output) == 0
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["research_branch"] == "calibration_failed"
    assert manifest["pre_gate_passed"] is False
    assert manifest["deployable_artifacts_written"] == []
    assert (output / "oof_metrics.json").is_file()
    assert not (output / "selector_model.json").exists()
    assert not (output / "selector_spec.json").exists()


def test_hash_drift_fails_closed_without_deployable_artifacts(tmp_path: Path) -> None:
    index_run = _write_index_run(tmp_path)
    index = json.loads((index_run / "development_index.json").read_text())
    source_path = Path(index["sources"][1]["development_path"])
    with source_path.open("a", encoding="utf-8") as stream:
        stream.write(" \n")
    output = tmp_path / "artifact_run"
    assert builder.build_artifacts(index_run, output) == 1
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["research_branch"] == "protocol_invalid"
    assert "source hash drift" in manifest["error"]
    assert not (output / "selector_model.json").exists()
    assert not (output / "selector_spec.json").exists()


def test_formal_seed_leakage_fails_closed(tmp_path: Path) -> None:
    index_run = _write_index_run(tmp_path)
    index_path = index_run / "development_index.json"
    index = json.loads(index_path.read_text())
    index["unexpected_formal_seed"] = 61009
    collector._json_dump(index_path, index)
    manifest_path = index_run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["output_sha256"]["development_index.json"] = collector._sha256(index_path)
    collector._json_dump(manifest_path, manifest)
    output = tmp_path / "artifact_run"
    assert builder.build_artifacts(index_run, output) == 1
    failed = json.loads((output / "manifest.json").read_text())
    assert "forbidden formal seed" in failed["error"]
    assert not (output / "selector_spec.json").exists()


def test_late_seal_failure_rolls_back_model_spec_and_temporaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_run = _write_index_run(tmp_path)

    def fail_spec(*_args, **_kwargs):
        raise RuntimeError("injected late spec construction failure")

    monkeypatch.setattr(builder, "selector_spec_payload", fail_spec)
    output = tmp_path / "artifact_run"
    assert builder.build_artifacts(index_run, output) == 1
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["research_branch"] == "protocol_invalid"
    assert manifest["deployable_artifacts_written"] == []
    assert "injected late spec construction failure" in manifest["error"]
    assert not (output / "selector_model.json").exists()
    assert not (output / "selector_spec.json").exists()
    assert not list(output.glob(".selector_*.tmp"))


def test_cli_accepts_only_index_run_and_output() -> None:
    args = builder.parse_args([
        "--development-index-run", "/tmp/index",
        "--output-dir", "/tmp/output",
    ])
    assert args.development_index_run == Path("/tmp/index")
    assert args.output_dir == Path("/tmp/output")
