"""Acceptance tests for the EXP-006 validation process orchestrator."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from run_center_frozen_selector_validation import (  # noqa: E402
    FORMAL_EPISODES,
    FORMAL_SEEDS,
    GROUPS,
    SMOKE_SEEDS,
    build_plan,
    execute_plan,
    main,
    parse_args,
    sha256,
    validate_output_directory,
    validate_sealed_inputs,
)


def _plan(tmp_path: Path, episodes: int) -> dict:
    return build_plan(
        output_dir=tmp_path,
        run_id="20261116-2200_EXP-20261116-006_test",
        model_path=tmp_path / "selector_model.json",
        model_sha256="a" * 64,
        spec_path=tmp_path / "selector_spec.json",
        spec_sha256="b" * 64,
        episodes=episodes,
        python_executable="/frozen/python",
    )


def _manifest(plan: dict) -> dict:
    return {
        "contract": "EXP-20261116-006",
        "status": "running",
        "workers": plan["workers"],
        "aggregator": plan["aggregator"],
    }


class _FakePopenFactory:
    def __init__(self, exit_codes: list[int]):
        self.exit_codes = list(exit_codes)
        self.calls: list[list[str]] = []

    def __call__(self, argv, cwd):
        index = len(self.calls)
        self.calls.append(list(argv))
        code = self.exit_codes[index]
        return SimpleNamespace(pid=8000 + index, wait=lambda: code)


def test_formal_plan_is_exact_six_independent_workers_then_aggregator(tmp_path):
    plan = _plan(tmp_path, FORMAL_EPISODES)
    assert plan["mode"] == "formal"
    assert plan["seeds"] == list(FORMAL_SEEDS)
    assert plan["groups"] == list(GROUPS)
    assert len(plan["workers"]) == 6
    assert [(row["seed"], row["group"]) for row in plan["workers"]] == [
        (seed, group) for seed in FORMAL_SEEDS for group in GROUPS
    ]
    assert len({row["output_dir"] for row in plan["workers"]}) == 6
    for row in plan["workers"]:
        assert row["argv"][0] == "/frozen/python"
        assert row["argv"][row["argv"].index("--episodes") + 1] == "200"
        assert row["argv"][row["argv"].index("--model-sha256") + 1] == "a" * 64
        assert row["argv"][row["argv"].index("--spec-sha256") + 1] == "b" * 64
    assert plan["aggregator"]["enabled"] is True


def test_episode_override_is_smoke_only_and_never_enables_aggregator(tmp_path):
    for episodes in (1, 2):
        plan = _plan(tmp_path, episodes)
        assert plan["mode"] == "protocol_smoke"
        assert plan["seeds"] == list(SMOKE_SEEDS)
        assert len(plan["workers"]) == 2
        assert plan["aggregator"]["enabled"] is False
        assert plan["aggregator"]["status"] == "skipped_nonformal_smoke"
    for invalid in (0, 3, 199, 201):
        with pytest.raises(ValueError, match="episodes must be"):
            _plan(tmp_path, invalid)
    with pytest.raises(SystemExit):
        parse_args([
            "--run-id", "bad", "--output-dir", str(tmp_path),
            "--model", "model", "--model-sha256", "a" * 64,
            "--spec", "spec", "--spec-sha256", "b" * 64,
            "--episodes", "20",
        ])


def test_nonempty_output_directory_is_rejected(tmp_path):
    missing = tmp_path / "missing"
    validate_output_directory(missing)
    empty = tmp_path / "empty"
    empty.mkdir()
    validate_output_directory(empty)
    (empty / "old.json").write_text("{}")
    with pytest.raises(ValueError, match="non-empty"):
        validate_output_directory(empty)


def test_worker_failure_stops_remaining_workers_and_skips_aggregation(tmp_path):
    plan = _plan(tmp_path, FORMAL_EPISODES)
    manifest = _manifest(plan)
    tmp_path.mkdir(exist_ok=True)
    factory = _FakePopenFactory([0, 7])
    result = execute_plan(
        plan=plan, manifest=manifest, output_dir=tmp_path,
        popen_factory=factory,
    )
    assert result == 7
    assert len(factory.calls) == 2
    assert manifest["status"] == "worker_failed"
    assert manifest["aggregator"]["status"] == "not_started_after_worker_failure"
    assert all(
        row["status"] == "not_started_after_worker_failure"
        for row in manifest["workers"][2:]
    )
    saved = json.loads((tmp_path / "manifest.json").read_text())
    assert saved["run_log_sha256"] == sha256(tmp_path / "run.log")


def test_all_formal_workers_succeed_before_aggregator_launch(tmp_path):
    plan = _plan(tmp_path, FORMAL_EPISODES)
    manifest = _manifest(plan)
    tmp_path.mkdir(exist_ok=True)
    factory = _FakePopenFactory([0] * 7)
    result = execute_plan(
        plan=plan, manifest=manifest, output_dir=tmp_path,
        popen_factory=factory,
    )
    assert result == 0
    assert len(factory.calls) == 7
    assert all(row["status"] == "complete" for row in manifest["workers"])
    assert manifest["aggregator"]["status"] == "complete"
    assert "aggregate_center_frozen_selector.py" in factory.calls[-1][1]


def test_smoke_success_runs_two_workers_without_aggregator(tmp_path):
    plan = _plan(tmp_path, episodes=2)
    manifest = _manifest(plan)
    tmp_path.mkdir(exist_ok=True)
    factory = _FakePopenFactory([0, 0])
    result = execute_plan(
        plan=plan, manifest=manifest, output_dir=tmp_path,
        popen_factory=factory,
    )
    assert result == 0
    assert len(factory.calls) == 2
    assert manifest["status"] == "smoke_complete"
    assert manifest["aggregator"]["status"] == "skipped_nonformal_smoke"


def test_sealed_input_validation_checks_explicit_hashes_and_spec_link(
    tmp_path, monkeypatch,
):
    model = tmp_path / "selector_model.json"
    spec = tmp_path / "selector_spec.json"
    model.write_text('{"model": true}\n')
    model_hash = sha256(model)
    spec.write_text(json.dumps({
        "model_path": str(model.resolve()),
        "model_sha256": model_hash,
    }))
    spec_hash = sha256(spec)
    fake_model = SimpleNamespace(
        artifact_sha256=model_hash,
        content_sha256=lambda: "c" * 64,
        source_inputs={"development": {"path": "/frozen", "sha256": "d" * 64}},
    )
    monkeypatch.setattr(
        "run_center_frozen_selector_validation.load_frozen_selector_from_spec",
        lambda path, expected_spec_sha256, num_envs: SimpleNamespace(model=fake_model),
    )
    result = validate_sealed_inputs(model, model_hash, spec, spec_hash)
    assert result["model_sha256"] == model_hash
    assert result["spec_sha256"] == spec_hash
    with pytest.raises(ValueError, match="model hash mismatch"):
        validate_sealed_inputs(model, "0" * 64, spec, spec_hash)
    with pytest.raises(ValueError, match="spec hash mismatch"):
        validate_sealed_inputs(model, model_hash, spec, "0" * 64)


def test_dry_run_prints_plan_without_creating_output_or_process(
    tmp_path, monkeypatch, capsys,
):
    output = tmp_path / "dry-run-output"
    model = tmp_path / "model.json"
    spec = tmp_path / "spec.json"
    monkeypatch.setattr(
        "run_center_frozen_selector_validation.validate_sealed_inputs",
        lambda *args: {
            "model_path": str(model.resolve()),
            "model_sha256": "a" * 64,
            "model_content_sha256": "c" * 64,
            "spec_path": str(spec.resolve()),
            "spec_sha256": "b" * 64,
            "source_inputs": {},
        },
    )
    monkeypatch.setattr(
        "run_center_frozen_selector_validation.subprocess.Popen",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("dry-run must not spawn a process")
        ),
    )
    result = main([
        "--run-id", "20261116-2200_EXP-20261116-006_dry",
        "--output-dir", str(output),
        "--model", str(model), "--model-sha256", "a" * 64,
        "--spec", str(spec), "--spec-sha256", "b" * 64,
        "--dry-run",
    ])
    assert result == 0
    assert not output.exists()
    printed = json.loads(capsys.readouterr().out)
    assert printed["dry_run"] is True
    assert len(printed["plan"]["workers"]) == 6
