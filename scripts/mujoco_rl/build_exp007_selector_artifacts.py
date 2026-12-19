#!/usr/bin/env python3
"""Build EXP-007 OOF evidence and, only after a passed pre-gate, seal a model.

The only research-data input is one completed ``development_index`` run
directory.  The index fixes all three development seeds and their source
hashes.  This program never discovers inputs with globs and never accepts a
formal-validation seed or an arbitrary EXP-006 model from the command line.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import shlex
import sys
import traceback
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from build_exp007_development_index import (  # noqa: E402
    DEVELOPMENT_SEEDS,
    INDEX_KIND,
    _current_source_sha256,
    _reject_forbidden_seed_values,
)
from collect_exp007_multiseed_development import (  # noqa: E402
    CONDITION_ORDER,
    CONTRACT_ID,
    CONTRACT_SHA256,
    FORBIDDEN_SEEDS,
    FORMAL_EPISODES,
    _assert_finite,
    _canonical_sha,
    _git_snapshot,
    _json_dump,
    _sha256,
    _strict_load,
    normalize_seed_payload,
)
from multiseed_center_residual_selector import (  # noqa: E402
    CONTRACT_PATH,
    CRITICAL_SOURCE_PATHS,
    MultiseedSelectorModel,
    REQUIRED_SOURCE_INPUTS,
    cross_validated_multiseed_selector,
    fit_frozen_multiseed_model,
    load_multiseed_selector_from_spec,
    multiseed_pre_gate_passes,
    selector_spec_payload,
    write_strict_json,
)


ARTIFACT_KIND = "exp007_multiseed_selector_oof_and_fit"
EXP006_DIR = ROOT / (
    "artifacts/drop_serve/ppo_center/frozen_selector/"
    "20261116-1648_EXP-20261116-006_observable_development_r3"
)
EXP006_MODEL_PATH = EXP006_DIR / "selector_model.json"
EXP006_MODEL_SHA256 = (
    "bddb902e74bfbf9899ac30290308793cf0d7cfb187adde9ea69adca6840b6351"
)
EXP006_SPEC_PATH = EXP006_DIR / "selector_spec.json"
EXP006_SPEC_SHA256 = (
    "766669d1301f877aa4636d7db04f5aa70509243c832958b24edb657caa303ac1"
)


def _hashed_source(path: Path, expected_sha256: str | None = None) -> dict[str, str]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = _sha256(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(
            f"sealed source hash mismatch for {path}: {actual} != {expected_sha256}"
        )
    return {"path": str(path), "sha256": actual}


def _expected_pair_map() -> list[dict[str, int]]:
    return [
        {
            "paired_index": pair_index,
            "development_seed": seed,
            "seed_episode_index": local,
        }
        for pair_index, (seed, local) in enumerate(
            (seed, local)
            for seed in DEVELOPMENT_SEEDS
            for local in range(FORMAL_EPISODES)
        )
    ]


def _expected_folds() -> list[dict[str, Any]]:
    return [
        {
            "fold": fold,
            "held_out_seed": held_out,
            "train_seeds": [seed for seed in DEVELOPMENT_SEEDS if seed != held_out],
            "held_out_pairs": FORMAL_EPISODES,
            "train_pairs": (len(DEVELOPMENT_SEEDS) - 1) * FORMAL_EPISODES,
        }
        for fold, held_out in enumerate(DEVELOPMENT_SEEDS)
    ]


def _validate_index_schema(index: Mapping[str, Any]) -> None:
    expected = {
        "contract": CONTRACT_ID,
        "kind": INDEX_KIND,
        "status": "complete",
        "development_seeds": list(DEVELOPMENT_SEEDS),
        "forbidden_seeds": list(FORBIDDEN_SEEDS),
        "condition_order": list(CONDITION_ORDER),
        "condition_count": len(CONDITION_ORDER),
        "episodes_per_seed_condition": FORMAL_EPISODES,
        "paired_groups": len(DEVELOPMENT_SEEDS) * FORMAL_EPISODES,
        "condition_episodes_total": (
            len(DEVELOPMENT_SEEDS) * len(CONDITION_ORDER) * FORMAL_EPISODES
        ),
        "new_condition_episodes": (
            (len(DEVELOPMENT_SEEDS) - 1) * len(CONDITION_ORDER) * FORMAL_EPISODES
        ),
        "pair_map": _expected_pair_map(),
        "split_protocol": {
            "kind": "leave_one_development_seed_out",
            "uses_formal_validation_seeds": False,
            "folds": _expected_folds(),
        },
    }
    for key, value in expected.items():
        if index.get(key) != value:
            raise ValueError(f"development index field {key} differs from frozen schema")
    sources = index.get("sources")
    if not isinstance(sources, list) or [row.get("seed") for row in sources] != list(
        DEVELOPMENT_SEEDS
    ):
        raise ValueError("development index source seed coverage/order mismatch")
    _reject_forbidden_seed_values(index, "development_index")


def load_development_index_run(
    index_run_dir: Path,
) -> tuple[
    dict[int, dict[str, list[dict[str, Any]]]],
    dict[int, dict[str, list[dict[str, Any]]]],
    dict[str, Any],
]:
    """Load and revalidate all raw sources fixed by one index run."""
    if _sha256(CONTRACT_PATH) != CONTRACT_SHA256:
        raise ValueError("EXP-007 Approved contract hash drifted")
    index_run_dir = index_run_dir.expanduser().resolve()
    if not index_run_dir.is_dir():
        raise FileNotFoundError(index_run_dir)
    index_path = index_run_dir / "development_index.json"
    manifest_path = index_run_dir / "manifest.json"
    log_path = index_run_dir / "run.log"
    for path in (index_path, manifest_path, log_path):
        if not path.is_file():
            raise FileNotFoundError(f"development index run input missing: {path}")
    index = _strict_load(index_path)
    manifest = _strict_load(manifest_path)
    _validate_index_schema(index)
    manifest_expected = {
        "contract": CONTRACT_ID,
        "kind": "exp007_development_index_run",
        "status": "complete",
        "development_seeds": list(DEVELOPMENT_SEEDS),
        "forbidden_seeds": list(FORBIDDEN_SEEDS),
    }
    for key, expected in manifest_expected.items():
        if manifest.get(key) != expected:
            raise ValueError(f"development index manifest {key} mismatch")
    if manifest.get("output_sha256", {}).get("development_index.json") != _sha256(
        index_path
    ):
        raise ValueError("development index hash differs from manifest")
    if manifest.get("run_log_sha256") != _sha256(log_path):
        raise ValueError("development index run.log hash differs from manifest")
    if manifest.get("input_sources") != index["sources"]:
        raise ValueError("development index sources differ from manifest")

    current_sources = _current_source_sha256()
    raw_by_seed: dict[int, dict[str, list[dict[str, Any]]]] = {}
    gate_by_seed: dict[int, dict[str, list[dict[str, Any]]]] = {}
    loaded_sources: list[dict[str, Any]] = []
    for expected_seed, source in zip(DEVELOPMENT_SEEDS, index["sources"]):
        legacy = expected_seed == DEVELOPMENT_SEEDS[0]
        expected_keys = (
            {
                "seed", "legacy", "path", "sha256", "normalized_content_sha256",
                "pairing_audit",
            }
            if legacy else {
                "seed", "legacy", "run_dir", "development_path",
                "development_sha256", "manifest_path", "manifest_sha256",
                "run_log_path", "run_log_sha256", "normalized_content_sha256",
                "pairing_audit",
            }
        )
        if not isinstance(source, Mapping) or set(source) != expected_keys:
            raise ValueError(f"malformed development source declaration for {expected_seed}")
        if source["seed"] != expected_seed or bool(source["legacy"]) != legacy:
            raise ValueError(f"development source provenance mismatch for {expected_seed}")
        source_path = Path(
            str(source["path"] if legacy else source["development_path"])
        ).resolve()
        declared_sha = str(source["sha256"] if legacy else source["development_sha256"])
        if _sha256(source_path) != declared_sha:
            raise ValueError(f"development source hash drift for seed {expected_seed}")
        if not legacy:
            source_manifest_path = Path(str(source["manifest_path"])).resolve()
            source_log_path = Path(str(source["run_log_path"])).resolve()
            if _sha256(source_manifest_path) != source["manifest_sha256"]:
                raise ValueError(f"development source manifest hash drift for {expected_seed}")
            if _sha256(source_log_path) != source["run_log_sha256"]:
                raise ValueError(f"development source run.log hash drift for {expected_seed}")
            source_manifest = _strict_load(source_manifest_path)
            if source_manifest.get("source_sha256") != current_sources:
                raise ValueError(f"development source code hashes drift for {expected_seed}")
            if source_manifest.get("development_sha256") != declared_sha:
                raise ValueError(f"development source manifest data hash mismatch for {expected_seed}")
        payload = _strict_load(source_path)
        _reject_forbidden_seed_values(payload, f"development_source[{expected_seed}]")
        normalized = normalize_seed_payload(
            payload,
            seed=expected_seed,
            mode="legacy" if legacy else "formal",
            legacy=legacy,
        )
        if _canonical_sha(normalized) != source["normalized_content_sha256"]:
            raise ValueError(f"normalized development content hash drift for {expected_seed}")
        if normalized["pairing_audit"] != source["pairing_audit"]:
            raise ValueError(f"development pairing audit drift for {expected_seed}")
        raw_by_seed[expected_seed] = {
            label: normalized["conditions"][label]["episodes"]
            for label in CONDITION_ORDER
        }
        gate_by_seed[expected_seed] = {
            label: normalized["conditions"][label]["gate_records"]
            for label in CONDITION_ORDER
        }
        loaded_sources.append({
            "seed": expected_seed,
            "legacy": legacy,
            "path": str(source_path),
            "sha256": declared_sha,
            "normalized_content_sha256": source["normalized_content_sha256"],
        })
    source_map = {
        "contract": CONTRACT_ID,
        "contract_sha256": CONTRACT_SHA256,
        "development_index_run_dir": str(index_run_dir),
        "development_index": _hashed_source(index_path),
        "development_index_manifest": _hashed_source(manifest_path),
        "development_index_run_log": _hashed_source(log_path),
        "development_seeds": list(DEVELOPMENT_SEEDS),
        "forbidden_seeds": list(FORBIDDEN_SEEDS),
        "sources": loaded_sources,
    }
    _assert_finite(source_map, "raw_loaded_source_map")
    return raw_by_seed, gate_by_seed, source_map


def _model_source_inputs(index_path: Path, oof_path: Path) -> dict[str, dict[str, str]]:
    result = {
        "development": _hashed_source(index_path),
        "oof_metrics": _hashed_source(oof_path),
        "exp006_model": _hashed_source(EXP006_MODEL_PATH, EXP006_MODEL_SHA256),
        "exp006_spec": _hashed_source(EXP006_SPEC_PATH, EXP006_SPEC_SHA256),
        **{name: _hashed_source(path) for name, path in CRITICAL_SOURCE_PATHS.items()},
    }
    if set(result) != set(REQUIRED_SOURCE_INPUTS):
        raise RuntimeError("internal EXP-007 model source schema mismatch")
    if result["contract"]["sha256"] != CONTRACT_SHA256:
        raise ValueError("EXP-007 contract source hash differs from Approved contract")
    return result


def _report(branch: str, passed: bool, source_map: Mapping[str, Any]) -> str:
    conclusion = (
        "开发 LOSO 预门通过，模型与 spec 已封存。"
        if passed else "开发 LOSO 预门未通过；按合同停止，未生成可部署 model/spec。"
    )
    return f"""# EXP-007 OOF 与封存报告

## 1. 结论

- 合同：`{CONTRACT_ID}`（SHA256 `{CONTRACT_SHA256}`）
- 结论标签：`Supported`
- 一句话结果：{conclusion}
- 命中的合同判读分支：`{branch}`

## 2. 实际执行

- 输入：唯一 development index run `{source_map['development_index_run_dir']}`
- 开发 seeds：`{list(DEVELOPMENT_SEEDS)}`
- 正式 seed：未读取、未使用
- 仿真：未启动（纯离线确定性 OOF/fit）

## 3. 原始证据

- `raw_loaded_source_map.json`
- `oof_metrics.json`
- `decision_records.json`
- `candidate_safety.json`
- `manifest.json`
- `run.log`

## 4. 已测与未测

- 已测：三开发 seed 的预注册 LOSO、候选安全性、hash/配对/覆盖。
- 未测：EXP-007 独立正式 seed；本报告不更新 G1，也不证明 P6 通过。

## 5. 下一步

- 仅当分支为 `development_pre_gate_passed` 时，封存 model/spec 可进入合同规定的正式 smoke。
- 是否更新 `PROJECT_STATUS.md`：否；当前只是开发预门。
"""


def _atomic_seal_model_and_spec(
    output_dir: Path, model: MultiseedSelectorModel
) -> dict[str, str]:
    """Validate a complete temporary pair before publishing either artifact.

    The deployment spec contains an absolute model path, so its validation
    twin points at the temporary model.  The publish payload is required to be
    byte-for-byte equivalent except for that path.  If either final rename or
    the final strict reload fails, both final names are removed.
    """
    final_model = output_dir / "selector_model.json"
    final_spec = output_dir / "selector_spec.json"
    temp_model = output_dir / ".selector_model.json.tmp"
    temp_spec = output_dir / ".selector_spec.json.tmp"
    validation_spec = output_dir / ".selector_spec.validate.json.tmp"
    paths = (final_model, final_spec, temp_model, temp_spec, validation_spec)
    if any(path.exists() for path in paths):
        raise FileExistsError("EXP-007 seal target or temporary path already exists")
    try:
        write_strict_json(temp_model, model.to_dict())
        temp_model_sha = _sha256(temp_model)
        sealed_temp_model = MultiseedSelectorModel.from_file(
            temp_model, temp_model_sha
        )
        validation_payload = selector_spec_payload(temp_model, sealed_temp_model)
        write_strict_json(validation_spec, validation_payload)
        validation_spec_sha = _sha256(validation_spec)
        load_multiseed_selector_from_spec(validation_spec, validation_spec_sha)

        publish_payload = json.loads(json.dumps(validation_payload, allow_nan=False))
        publish_payload["model_path"] = str(final_model.resolve())
        publish_comparison = dict(publish_payload)
        publish_comparison["model_path"] = validation_payload["model_path"]
        if publish_comparison != validation_payload:
            raise RuntimeError("publish spec differs from validated spec beyond model_path")
        write_strict_json(temp_spec, publish_payload)

        temp_model.replace(final_model)
        temp_spec.replace(final_spec)
        model_sha = _sha256(final_model)
        spec_sha = _sha256(final_spec)
        load_multiseed_selector_from_spec(final_spec, spec_sha)
        return {
            "selector_model.json": model_sha,
            "selector_spec.json": spec_sha,
        }
    except Exception:
        final_spec.unlink(missing_ok=True)
        final_model.unlink(missing_ok=True)
        raise
    finally:
        validation_spec.unlink(missing_ok=True)
        temp_spec.unlink(missing_ok=True)
        temp_model.unlink(missing_ok=True)


def build_artifacts(index_run_dir: Path, output_dir: Path) -> int:
    """Create one new immutable run directory; return nonzero on protocol error."""
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    manifest_path = output_dir / "manifest.json"
    log_path = output_dir / "run.log"
    manifest: dict[str, Any] = {
        "contract": CONTRACT_ID,
        "contract_sha256": CONTRACT_SHA256,
        "kind": ARTIFACT_KIND,
        "status": "initializing",
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        "cwd": str(ROOT),
        "python": sys.executable,
        "index_run_dir": str(index_run_dir.expanduser().resolve()),
        "builder_sha256": _sha256(Path(__file__).resolve()),
        **_git_snapshot(),
    }
    _json_dump(manifest_path, manifest)
    try:
        with log_path.open("w", encoding="utf-8") as log:
            log.write("EXP-007 offline development OOF/fit artifact build\n")
            raw, gates, source_map = load_development_index_run(index_run_dir)
            source_map_path = output_dir / "raw_loaded_source_map.json"
            _json_dump(source_map_path, source_map)
            oof = cross_validated_multiseed_selector(raw, gates)
            oof_path = output_dir / "oof_metrics.json"
            decisions_path = output_dir / "decision_records.json"
            safety_path = output_dir / "candidate_safety.json"
            _json_dump(oof_path, oof)
            _json_dump(decisions_path, oof["predictions"])
            _json_dump(safety_path, oof["candidate_safety"])
            passed = bool(multiseed_pre_gate_passes(oof))
            branch = "development_pre_gate_passed" if passed else "calibration_failed"
            sealed: dict[str, str] = {}
            if passed:
                model = fit_frozen_multiseed_model(
                    raw,
                    gates,
                    oof,
                    _model_source_inputs(
                        Path(source_map["development_index"]["path"]), oof_path
                    ),
                )
                sealed = _atomic_seal_model_and_spec(output_dir, model)
            report_path = output_dir / "report.md"
            report_path.write_text(_report(branch, passed, source_map), encoding="utf-8")
            log.write(json.dumps({
                "branch": branch,
                "pre_gate_passed": passed,
                "delta_hit15_rate": oof["delta_hit15_rate"],
                "delta_mean_error_m": oof["delta_mean_error_m"],
                "sealed": sealed,
            }, indent=2, allow_nan=False) + "\n")
        output_names = [
            "raw_loaded_source_map.json", "oof_metrics.json",
            "decision_records.json", "candidate_safety.json", "report.md",
        ]
        output_sha = {name: _sha256(output_dir / name) for name in output_names}
        output_sha.update(sealed)
        manifest.update({
            "status": "complete",
            "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "research_branch": branch,
            "pre_gate_passed": passed,
            "development_seeds": list(DEVELOPMENT_SEEDS),
            "formal_validation_seeds_used": [],
            "source_map": source_map,
            "output_sha256": output_sha,
            "run_log_sha256": _sha256(log_path),
            "deployable_artifacts_written": sorted(sealed),
        })
        _json_dump(manifest_path, manifest)
        return 0
    except Exception as exc:
        # This directory is new for this invocation, so these can only be our
        # own partial outputs.  Never leave a half-published deployable pair.
        for name in (
            "selector_spec.json", "selector_model.json",
            ".selector_spec.validate.json.tmp", ".selector_spec.json.tmp",
            ".selector_model.json.tmp",
        ):
            (output_dir / name).unlink(missing_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        manifest.update({
            "status": "failed",
            "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "research_branch": "protocol_invalid",
            "error": f"{type(exc).__name__}: {exc}",
            "run_log_sha256": _sha256(log_path),
            "deployable_artifacts_written": [],
        })
        _json_dump(manifest_path, manifest)
        return 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-index-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return build_artifacts(args.development_index_run, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
