"""Offline-only tests for the EXP-007 formal worker/aggregator/orchestrator."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

import aggregate_exp007_multiseed_selector as aggregate  # noqa: E402
import eval_exp007_multiseed_selector_worker as worker  # noqa: E402
import run_exp007_multiseed_selector_validation as orchestrator  # noqa: E402
from multiseed_center_residual_selector import (  # noqa: E402
    ACTION_DIM,
    CONTRACT_SHA256,
    OBS_DIM,
    OBS_GATE,
    SELECTOR_FEATURE_INDICES,
    action_for,
)


class FakeModel:
    artifact_sha256 = "a" * 64

    def content_sha256(self):
        return "b" * 64

    def decide(self, feature):
        feature = np.asarray(feature)
        outside = bool(feature[0] > 1.0)
        if outside:
            return {
                "selected_label": "zero_a", "fallback_reason": "ood",
                "out_of_development_range": [True] + [False] * 7,
                "candidate_predictions": [], "best_conservative_gain_m": None,
            }
        predictions = [
            {
                "label": "zero_a", "predicted_landing_xy": [2.65, 0.0],
                "predicted_error_m": 0.18, "point_gain_over_zero_m": 0.0,
                "gain_uncertainty_m": 0.0, "conservative_gain_m": 0.0,
            },
            {
                "label": "j0_m100", "predicted_landing_xy": [2.55, 0.0],
                "predicted_error_m": 0.08, "point_gain_over_zero_m": 0.1,
                "gain_uncertainty_m": 0.01, "conservative_gain_m": 0.09,
            },
        ]
        return {
            "selected_label": "j0_m100", "fallback_reason": None,
            "out_of_development_range": [False] * 8,
            "candidate_predictions": predictions, "best_conservative_gain_m": 0.09,
        }


def _raw_decision(model, *, group="selector", ood=False, index=0):
    obs = np.zeros(OBS_DIM)
    obs[OBS_GATE] = 1.0
    if ood:
        obs[SELECTOR_FEATURE_INDICES[0]] = 2.0
    feature = obs[list(SELECTOR_FEATURE_INDICES)]
    decision = model.decide(feature)
    label = "zero_a" if group == "zero" else decision["selected_label"]
    return {
        "contract": "EXP-20261116-007", "episode_index": index, "env_id": 0,
        "first_open_policy_call_index": 10 + 20 * index,
        "action_start_policy_call_index": 10 + 20 * index,
        "action_end_policy_call_index": 16 + 20 * index, "gate_open_policy_calls": 6,
        "worker_episode_step": 40, "policy_observation": obs.tolist(),
        "feature_indices": list(SELECTOR_FEATURE_INDICES),
        "selector_features": feature.tolist(), **decision,
        "selected_label": label, "selected_action": action_for(label).tolist(),
        "model_sha256": "a" * 64,
    }


@pytest.mark.parametrize("group", ["zero", "selector"])
@pytest.mark.parametrize("ood", [False, True])
def test_decision_normalization_recomputes_model_and_preserves_hashes(group, ood):
    model = FakeModel()
    rows = worker.normalize_decision_records(
        [_raw_decision(model, group=group, ood=ood)], group=group, seed=63003,
        model=model, model_sha256="a" * 64, model_content_sha256="b" * 64,
        spec_sha256="c" * 64,
    )
    row = rows[0]
    assert row["contract_sha256"] == CONTRACT_SHA256
    assert row["selector_spec_sha256"] == "c" * 64
    assert row["gate_open_policy_calls"] == 6
    assert row["selected_label"] == (
        "zero_a" if group == "zero" or ood else "j0_m100"
    )
    assert row["selector_recommendation_label"] == (
        "zero_a" if ood else "j0_m100"
    )


def test_decision_normalization_rejects_window_or_prediction_tamper():
    model = FakeModel()
    bad = _raw_decision(model)
    bad["gate_open_policy_calls"] = 5
    with pytest.raises(RuntimeError, match="action-window"):
        worker.normalize_decision_records(
            [bad], group="selector", seed=63003, model=model,
            model_sha256="a" * 64, model_content_sha256="b" * 64,
            spec_sha256="c" * 64,
        )
    bad = _raw_decision(model)
    bad["candidate_predictions"][0]["predicted_error_m"] = 9.0
    with pytest.raises(RuntimeError, match="candidate_predictions"):
        worker.normalize_decision_records(
            [bad], group="selector", seed=63003, model=model,
            model_sha256="a" * 64, model_content_sha256="b" * 64,
            spec_sha256="c" * 64,
        )
    bad = _raw_decision(model)
    bad["action_end_policy_call_index"] = 14
    bad["gate_open_policy_calls"] = 4
    with pytest.raises(RuntimeError, match="action-window"):
        worker.normalize_decision_records(
            [bad], group="selector", seed=63003, model=model,
            model_sha256="a" * 64, model_content_sha256="b" * 64,
            spec_sha256="c" * 64,
        )


@pytest.mark.parametrize(
    "seed,episodes,valid",
    [(63003, 2, True), (63003, 1, False), (61009, 200, True),
     (61011, 199, False), (61006, 200, False)],
)
def test_worker_cli_has_exact_smoke_and_formal_buckets(seed, episodes, valid):
    argv = [
        "--group", "zero", "--seed", str(seed), "--episodes", str(episodes),
        "--model", "m", "--model-sha256", "a" * 64,
        "--spec", "s", "--spec-sha256", "b" * 64, "--output-dir", "o",
    ]
    if valid:
        args = worker.parse_args(argv)
        assert (args.seed, args.episodes) == (seed, episodes)
    else:
        with pytest.raises(SystemExit):
            worker.parse_args(argv)


def test_orchestrator_plans_exact_smoke_and_formal_without_launch(tmp_path):
    common = {
        "output_dir": tmp_path, "run_id": "run", "model_path": Path("/m"),
        "model_sha": "a" * 64, "spec_path": Path("/s"), "spec_sha": "b" * 64,
        "python_executable": "/python",
    }
    smoke = orchestrator.build_plan(**common, mode="smoke")
    assert smoke["seeds"] == [63003]
    assert smoke["episodes_per_bucket"] == 2
    assert len(smoke["workers"]) == 2 and not smoke["aggregator"]["enabled"]
    formal = orchestrator.build_plan(
        **common, mode="formal", smoke_root=tmp_path / "prior-smoke" / "smoke"
    )
    assert formal["seeds"] == [61009, 61010, 61011]
    assert formal["episodes_per_bucket"] == 200
    assert len(formal["workers"]) == 6 and formal["aggregator"]["enabled"]
    assert all("--episodes 200" in row["command"] for row in formal["workers"])
    assert "--smoke-root" in formal["aggregator"]["command"]


def test_orchestrator_formal_cli_requires_prior_smoke_root():
    base = [
        "--run-id", "r", "--output-dir", "o", "--model", "m",
        "--model-sha256", "a" * 64, "--spec", "s", "--spec-sha256", "b" * 64,
    ]
    with pytest.raises(SystemExit):
        orchestrator.parse_args([*base, "--mode", "formal"])
    args = orchestrator.parse_args([
        *base, "--mode", "formal", "--smoke-root", "sealed-smoke",
    ])
    assert args.smoke_root == Path("sealed-smoke")
    with pytest.raises(SystemExit):
        orchestrator.parse_args([
            *base, "--mode", "smoke", "--smoke-root", "sealed-smoke",
        ])


def test_formal_smoke_evidence_requires_matching_seals_and_independent_pids(
    tmp_path, monkeypatch
):
    smoke_root, output = tmp_path / "smoke-run" / "smoke", tmp_path / "formal-run"
    for group in ("zero", "selector"):
        path = smoke_root / "63003" / group
        path.mkdir(parents=True)
        (path / "manifest.json").write_text("{}\n")
    sealed = {
        "model_sha256": "a" * 64, "model_content_sha256": "b" * 64,
        "spec_sha256": "c" * 64,
        "oof_pre_gate": {
            "pre_gate_passed": True, "sha256": "d" * 64,
            "content_sha256": "e" * 64,
        },
    }
    def bucket(path, seed, group, episodes_expected):
        return {"manifest": {
            "pid": 11 if group == "zero" else 12,
            "model_file_sha256": "a" * 64,
            "model_content_sha256": "b" * 64,
            "selector_spec_sha256": "c" * 64,
            "oof_pre_gate": sealed["oof_pre_gate"],
        }}
    monkeypatch.setattr(orchestrator, "load_worker_bucket", bucket)
    monkeypatch.setattr(orchestrator, "_pair_audit", lambda *args: {"passed": True})
    evidence = orchestrator.validate_formal_smoke(smoke_root, sealed, output)
    assert evidence["worker_pids"] == [11, 12]
    assert evidence["oof_content_sha256"] == "e" * 64

    def duplicate_pid(path, seed, group, episodes_expected):
        result = bucket(path, seed, group, episodes_expected)
        result["manifest"]["pid"] = 11
        return result
    monkeypatch.setattr(orchestrator, "load_worker_bucket", duplicate_pid)
    with pytest.raises(ValueError, match="independent"):
        orchestrator.validate_formal_smoke(smoke_root, sealed, output)


def _episode(seed, group, index, error):
    return {
        "contract": "EXP-20261116-007", "contract_sha256": CONTRACT_SHA256,
        "seed": seed, "group": group, "episode_index": index,
        "contact": True, "net_cross": True, "landed": True,
        "legal_serve": True, "net_contact": False, "physical_grasp": True,
        "failure_reason": None, "target_xy": [2.47, 0.0],
        "release_position": [1.0, 0.0, 0.8],
        "release_velocity": [0.45 + index * 1e-6, 0.0, 0.0], "release_time": 0.1,
        "landing_xy": [2.47 + error, 0.0], "landing_error": error,
    }


def _performance_buckets(harm_seed=None):
    result = {}
    for seed in aggregate.FORMAL_SEEDS:
        zero_errors = [0.10] * 80 + [0.20] * 120
        selected_errors = [0.10] * 140 + [0.18] * 60
        if seed == harm_seed:
            selected_errors = [0.10] * 60 + [0.22] * 140
        for group, errors in (("zero", zero_errors), ("selector", selected_errors)):
            result[(seed, group)] = {
                "episodes": [_episode(seed, group, i, error) for i, error in enumerate(errors)],
                "decisions": [],
            }
    return result


def test_aggregate_applies_absolute_relative_bootstrap_and_severe_gates():
    pairs = {str(seed): {"passed": True} for seed in aggregate.FORMAL_SEEDS}
    metrics, bootstrap, episodes, decisions = aggregate.aggregate_buckets(
        _performance_buckets(), pairs, bootstrap_resamples=500,
    )
    assert metrics["decision"]["branch"] == "calibration_and_p6_pass"
    assert metrics["coverage"] == {
        "seeds": [61009, 61010, 61011], "groups": ["zero", "selector"],
        "episodes_per_bucket": 200, "bucket_count": 6,
        "zero_pooled_episodes": 600, "selector_pooled_episodes": 600,
    }
    assert bootstrap["seed"] == 62007
    assert bootstrap["sampling_unit"] == "paired complete episode index"
    assert metrics["relative"]["gates"]["no_seed_severe_degradation"]
    assert len(episodes["zero"]) == 600 and decisions == {"zero": [], "selector": []}

    harmed, *_ = aggregate.aggregate_buckets(
        _performance_buckets(harm_seed=61011), pairs, bootstrap_resamples=200,
    )
    assert not harmed["per_seed"]["61011"]["severe_degradation_pass"]
    assert not harmed["relative"]["gates"]["no_seed_severe_degradation"]
    assert harmed["decision"]["branch"] == "calibration_failed"


def test_paired_bootstrap_is_fixed_and_uses_aggregate_survivor_means():
    zero = [_episode(1, "zero", 0, 0.10), _episode(1, "zero", 1, 0.30)]
    selector = [_episode(1, "selector", 0, 0.05), _episode(1, "selector", 1, 0.10)]
    a = aggregate.paired_bootstrap(zero, selector, resamples=50)
    b = aggregate.paired_bootstrap(zero, selector, resamples=50)
    assert a == b and a["seed"] == 62007
    assert len(a["hit15_delta_samples"]) == 50
    assert len(a["paired_mean_error_delta_samples_m"]) == 50
    assert a["dual_valid_landing_pairs"] == 2
    assert a["dual_valid_landing_coverage"] == 1.0

    zero_missing = copy.deepcopy(zero)
    zero_missing[1]["landing_xy"] = zero_missing[1]["landing_error"] = None
    missing = aggregate.paired_bootstrap(zero_missing, selector, resamples=20)
    assert missing["dual_valid_landing_pairs"] == 1
    assert missing["dual_valid_landing_coverage"] == 0.5
    assert set(np.round(missing["paired_mean_error_delta_samples_m"], 8)) == {-0.05}


def test_literal_contract_hash_and_raw_schemas_are_frozen():
    assert CONTRACT_SHA256 == "9bc1f12dbf419ab01a7805a925bd283ce14f7014f951043fdaafd8cdc67ff3bc"
    assert worker.sha256(worker.CONTRACT_PATH) == CONTRACT_SHA256
    assert aggregate.BOOTSTRAP_SEED == 62007
    assert aggregate.BOOTSTRAP_RESAMPLES == 10_000
    assert aggregate.EPISODES_PER_BUCKET == 200
    assert aggregate.FORMAL_SEEDS == (61009, 61010, 61011)
    assert {"model_sha256", "selector_spec_sha256", "candidate_predictions"} <= aggregate.DECISION_KEYS


def test_aggregator_rejects_duplicate_worker_pids(monkeypatch, tmp_path):
    fake_manifest = {
        "pid": 77, "contract_sha256": CONTRACT_SHA256,
        "model_file_sha256": "a" * 64, "model_content_sha256": "b" * 64,
        "selector_spec_sha256": "c" * 64,
        "oof_pre_gate": {"pre_gate_passed": True},
        "frozen_protocol": {"fixed": True}, "input_sha256": {"x": "d" * 64},
    }
    monkeypatch.setattr(aggregate, "load_worker_bucket", lambda *args, **kwargs: {
        "manifest": copy.deepcopy(fake_manifest), "episodes": [], "decisions": [],
    })
    with pytest.raises(aggregate.ProtocolError, match="independent"):
        aggregate.load_formal_workers(tmp_path)


def test_aggregator_rejects_action_window_outside_natural_5_to_7_calls():
    model = FakeModel()
    raw = _raw_decision(model)
    normalized = worker.normalize_decision_records(
        [raw], group="selector", seed=61009, model=model,
        model_sha256="a" * 64, model_content_sha256="b" * 64,
        spec_sha256="c" * 64,
    )[0]
    normalized["action_end_policy_call_index"] = normalized[
        "action_start_policy_call_index"
    ] + 8
    normalized["gate_open_policy_calls"] = 8
    with pytest.raises(aggregate.ProtocolError, match="action window"):
        aggregate._validate_decision_shape(
            normalized, 61009, "selector", 0,
            "a" * 64, "b" * 64, "c" * 64,
        )
