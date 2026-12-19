#!/usr/bin/env python3
"""Paired multi-amplitude identification for the three selected residual axes.

The protocol preserves episode-index pairing across all conditions.  Its
cross-validation split is grouped by episode index, so the same release state
can never appear in both fitting and validation data.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

import mujoco
import numpy as np
import torch

from center_residual_baseline import (
    FROZEN_REFERENCE_PATH,
    RESIDUAL_SCALE,
    _summarize_episodes,
    build_center_cfg,
    evaluate_policy,
)
from eval_center_residual_authority import (
    Tee,
    audit_pairing,
    ci_excludes_zero,
    hindsight_oracle,
    paired_summary,
    safe,
    sha256,
)
from mujoco_envs.adapters import RIGHT_ARM_JOINT_NAMES

CONTRACT_ID = "EXP-20261116-005"
TARGET_XY = np.array([2.47, 0.0], dtype=np.float64)
RIDGE_ALPHA = 1.0e-3
CV_FOLDS = 5


def _condition(label: str, joint_index: int | None, action: float) -> dict:
    return {
        "label": label,
        "joint_index": joint_index,
        "joint_name": None if joint_index is None else RIGHT_ARM_JOINT_NAMES[joint_index],
        "action": float(action),
        "residual_rad": float(action * RESIDUAL_SCALE),
    }


CONDITIONS = [
    _condition("zero_a", None, 0.0),
    _condition("zero_b", None, 0.0),
    *[_condition(f"j0_{'p' if a > 0 else 'm'}{int(abs(a)*100):03d}", 0, a)
      for a in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0)],
    *[_condition(f"j1_{'p' if a > 0 else 'm'}{int(abs(a)*100):03d}", 1, a)
      for a in (-0.5, -0.25, 0.25, 0.5, 1.0)],
    *[_condition(f"j2_{'p' if a > 0 else 'm'}{int(abs(a)*100):03d}", 2, a)
      for a in (-1.0, -0.5, -0.25, 0.25, 0.5)],
]
CONDITION_BY_LABEL = {c["label"]: c for c in CONDITIONS}


def constant_policy(joint_index: int | None, action: float):
    if joint_index is None:
        return None

    def policy(obs):
        batch = obs["policy"].shape[0]
        actions = torch.zeros(batch, len(RIGHT_ARM_JOINT_NAMES), dtype=torch.float32)
        actions[:, joint_index] = float(action)
        return actions

    return policy


def run_condition(spec: dict, episodes: int, seed: int):
    started = time.time()
    metrics, records = evaluate_policy(
        build_center_cfg(num_envs=1),
        episodes,
        policy=constant_policy(spec["joint_index"], spec["action"]),
        max_steps=max(400, episodes * 200),
        seed=seed,
        return_episodes=True,
    )
    print(
        f"{spec['label']:<12s} joint={str(spec['joint_index']):>4s} "
        f"rad={spec['residual_rad']:+.5f} ep={episodes} "
        f"legal={metrics['legal_serve_rate']:.3f} net={metrics['net_contact_rate']:.3f} "
        f"hit15={metrics['hit_15cm_rate']:.3f} "
        f"mean={metrics['mean_error'] if metrics['mean_error'] is not None else float('nan'):.4f} "
        f"elapsed={time.time()-started:.1f}s",
        flush=True,
    )
    return metrics, records


def release_state(ep: dict) -> np.ndarray:
    state = np.asarray(
        list(ep["release_position"]) + list(ep["release_velocity"]) + [ep["release_time"]],
        dtype=np.float64,
    )
    if state.shape != (7,) or not np.all(np.isfinite(state)):
        raise ValueError(f"invalid release state: {state}")
    return state


def landing(ep: dict) -> np.ndarray | None:
    value = ep.get("landing_xy")
    if value is None or ep.get("landing_error") is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    return arr if arr.shape == (2,) and np.all(np.isfinite(arr)) else None


def grouped_folds(episodes: int, folds: int = CV_FOLDS, seed: int = 51005) -> list[dict]:
    if episodes < folds:
        raise ValueError(f"episodes={episodes} must be >= folds={folds}")
    rng = np.random.default_rng(seed)
    order = rng.permutation(episodes)
    result = []
    for fold, test in enumerate(np.array_split(order, folds)):
        test = np.sort(test)
        train = np.asarray(sorted(set(range(episodes)) - set(test.tolist())), dtype=np.int64)
        result.append({"fold": fold, "train": train, "test": test})
    return result


def _ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float = RIDGE_ALPHA) -> np.ndarray:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(f"bad ridge shapes: {x.shape}, {y.shape}")
    penalty = np.eye(x.shape[1], dtype=np.float64) * alpha
    if x.shape[1] and np.allclose(x[:, 0], 1.0):
        penalty[0, 0] = 0.0
    return np.linalg.solve(x.T @ x + penalty, x.T @ y)


def _fit_state_scaler(states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = states.mean(axis=0)
    scale = states.std(axis=0)
    scale[scale < 1.0e-9] = 1.0
    return mean, scale


def _baseline_features(states: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    z = (states - mean) / scale
    return np.column_stack([np.ones(z.shape[0]), z])


def _effect_features(states: np.ndarray, action: float, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Response is exactly zero at action zero; allow state-dependent curvature."""
    z = (states - mean) / scale
    a = np.full((z.shape[0], 1), float(action), dtype=np.float64)
    a2 = a * a
    return np.column_stack([a, a2, a * z, a2 * z])


def _condition_labels_for_axis(joint_index: int) -> list[str]:
    return [c["label"] for c in CONDITIONS if c["joint_index"] == joint_index]


def _subset_metrics(records: list[dict], indices: np.ndarray) -> dict:
    return _summarize_episodes([records[int(i)] for i in indices])


def fit_fold_models(raw: dict[str, list[dict]], train: np.ndarray) -> dict:
    zero = raw["zero_a"]
    valid_zero = [int(i) for i in train if landing(zero[int(i)]) is not None]
    states = np.asarray([release_state(zero[i]) for i in valid_zero])
    targets = np.asarray([landing(zero[i]) for i in valid_zero])
    mean, scale = _fit_state_scaler(states)
    base_coef = _ridge_fit(_baseline_features(states, mean, scale), targets)

    effect_coefs = {}
    for joint_index in (0, 1, 2):
        xs, ys = [], []
        for label in _condition_labels_for_axis(joint_index):
            spec = CONDITION_BY_LABEL[label]
            for i in train:
                base_xy, moved_xy = landing(zero[int(i)]), landing(raw[label][int(i)])
                if base_xy is None or moved_xy is None:
                    continue
                state = release_state(zero[int(i)])[None, :]
                xs.append(_effect_features(state, spec["action"], mean, scale)[0])
                ys.append(moved_xy - base_xy)
        effect_coefs[joint_index] = _ridge_fit(np.asarray(xs), np.asarray(ys))
    return {"state_mean": mean, "state_scale": scale, "base_coef": base_coef,
            "effect_coefs": effect_coefs}


def predict_landing(models: dict, state: np.ndarray, spec: dict) -> np.ndarray:
    state = np.asarray(state, dtype=np.float64)[None, :]
    mean, scale = models["state_mean"], models["state_scale"]
    base = _baseline_features(state, mean, scale) @ models["base_coef"]
    if spec["joint_index"] is None:
        return base[0]
    effect = _effect_features(state, spec["action"], mean, scale) @ models["effect_coefs"][spec["joint_index"]]
    return (base + effect)[0]


def cross_validated_selector(raw: dict[str, list[dict]], episodes: int) -> dict:
    zero = raw["zero_a"]
    selected_records: list[dict | None] = [None] * episodes
    predictions: list[dict | None] = [None] * episodes
    fold_summaries = []
    for split in grouped_folds(episodes):
        train, test = split["train"], split["test"]
        models = fit_fold_models(raw, train)
        candidates = ["zero_a"]
        for spec in CONDITIONS:
            label = spec["label"]
            if spec["joint_index"] is None:
                continue
            if safe(_subset_metrics(raw[label], train)):
                candidates.append(label)

        counts = {label: 0 for label in candidates}
        for i in test:
            state = release_state(zero[int(i)])
            scored = []
            for label in candidates:
                predicted_xy = predict_landing(models, state, CONDITION_BY_LABEL[label])
                scored.append((float(np.linalg.norm(predicted_xy - TARGET_XY)), label, predicted_xy))
            predicted_error, label, predicted_xy = min(scored, key=lambda item: (item[0], item[1]))
            chosen = dict(raw[label][int(i)])
            chosen["selected_condition"] = label
            chosen["predicted_landing_xy"] = predicted_xy.tolist()
            chosen["predicted_error"] = predicted_error
            selected_records[int(i)] = chosen
            predictions[int(i)] = {
                "episode_index": int(i),
                "fold": int(split["fold"]),
                "selected_condition": label,
                "predicted_landing_xy": predicted_xy.tolist(),
                "predicted_error": predicted_error,
                "actual_landing_xy": chosen.get("landing_xy"),
                "actual_error": chosen.get("landing_error"),
                "legal_serve": bool(chosen.get("legal_serve")),
                "net_contact": bool(chosen.get("net_contact")),
            }
            counts[label] += 1
        fold_summaries.append({
            "fold": int(split["fold"]),
            "train_indices": train.tolist(),
            "test_indices": test.tolist(),
            "safe_candidates_from_train": candidates,
            "selection_counts": {k: v for k, v in counts.items() if v},
        })

    if any(record is None for record in selected_records):
        raise RuntimeError("OOF selector did not cover every episode")
    selected = [record for record in selected_records if record is not None]
    selected_metrics = _summarize_episodes(selected)
    baseline_metrics = _summarize_episodes(zero)
    selected_counts = {}
    for record in selected:
        label = record["selected_condition"]
        selected_counts[label] = selected_counts.get(label, 0) + 1
    return {
        "protocol": {
            "folds": CV_FOLDS,
            "ridge_alpha": RIDGE_ALPHA,
            "grouped_by_episode_index": True,
            "features": "release_position+release_velocity+release_time; per-axis action/action^2 interactions",
        },
        "baseline_metrics": baseline_metrics,
        "selected_metrics": selected_metrics,
        "delta_hit15_rate": selected_metrics["hit_15cm_rate"] - baseline_metrics["hit_15cm_rate"],
        "delta_mean_error_m": (
            selected_metrics["mean_error"] - baseline_metrics["mean_error"]
            if selected_metrics["mean_error"] is not None and baseline_metrics["mean_error"] is not None
            else None
        ),
        "delta_p90_error_m": (
            selected_metrics["p90_error"] - baseline_metrics["p90_error"]
            if selected_metrics["p90_error"] is not None and baseline_metrics["p90_error"] is not None
            else None
        ),
        "selection_counts": selected_counts,
        "folds": fold_summaries,
        "predictions": predictions,
    }


def _linear_response(rows: list[dict]) -> dict:
    x = np.asarray([row["residual_rad"] for row in rows], dtype=np.float64)
    y = np.asarray([row["paired"]["delta_landing_xy_mean_m"] for row in rows], dtype=np.float64)
    denom = float(x @ x)
    beta = (x[:, None] * y).sum(axis=0) / denom
    predicted = x[:, None] * beta[None, :]
    sse = float(np.square(y - predicted).sum())
    sst = float(np.square(y).sum())
    return {
        "slope_xy_m_per_rad": beta.tolist(),
        "r2_about_zero": float(1.0 - sse / sst) if sst > 0 else None,
        "rmse_condition_mean_m": float(np.sqrt(np.square(y - predicted).mean())),
    }


def _direction_summary(rows: list[dict]) -> dict:
    rows = sorted(rows, key=lambda r: abs(r["residual_rad"]))
    terminal = np.asarray(rows[-1]["paired"]["delta_landing_xy_mean_m"], dtype=np.float64)
    norm = float(np.linalg.norm(terminal))
    unit = terminal / norm if norm > 0 else np.zeros(2)
    projections = [float(np.asarray(r["paired"]["delta_landing_xy_mean_m"]) @ unit) for r in rows]
    monotonic = all(b >= a - 0.01 for a, b in zip(projections, projections[1:]))
    detectable = any(
        r["safe"] and (
            ci_excludes_zero(r["paired"]["delta_x_mean_ci95_m"])
            or ci_excludes_zero(r["paired"]["delta_y_mean_ci95_m"])
        )
        for r in rows
    )
    return {
        "labels": [r["label"] for r in rows],
        "all_tested_amplitudes_safe": all(r["safe"] for r in rows),
        "detectable_safe_effect": detectable,
        "projected_mean_shifts_m": projections,
        "monotonic_with_0p01m_tolerance": monotonic,
        "terminal_mean_shift_m": norm,
    }


def predictive_gain_passes(cv: dict) -> bool:
    """Apply preregistered gates without rejecting exact count-boundary hits."""
    cm = cv["selected_metrics"]
    eps = 1.0e-12
    return bool(
        cv["delta_hit15_rate"] >= 0.10 - eps
        and cv["delta_mean_error_m"] is not None
        and cv["delta_mean_error_m"] <= -0.02 + eps
        and cm["legal_serve_rate"] >= 0.90 - eps
        and cm["net_contact_rate"] <= 0.05 + eps
    )


def summarize_raw(raw: dict[str, list[dict]], run_id: str, episodes: int) -> dict:
    expected = {c["label"] for c in CONDITIONS}
    if set(raw) != expected:
        raise RuntimeError(f"raw condition set mismatch: {sorted(set(raw) ^ expected)}")
    if any(len(records) != episodes for records in raw.values()):
        raise RuntimeError("raw episode coverage is incomplete")
    zero = raw["zero_a"]
    pairing = audit_pairing(zero, raw["zero_b"], compare_outcome=True)
    conditions = {}
    for index, spec in enumerate(CONDITIONS):
        label = spec["label"]
        records = raw[label]
        if spec["joint_index"] is not None:
            audit_pairing(zero, records, compare_outcome=False)
        metrics = _summarize_episodes(records)
        row = {**spec, "metrics": metrics, "safe": safe(metrics)}
        if spec["joint_index"] is not None:
            row["paired"] = paired_summary(zero, records, bootstrap_seed=5000 + index * 10)
        conditions[label] = row

    axes = {}
    safe_detectable_directions = 0
    for joint_index in (0, 1, 2):
        rows = [conditions[label] for label in _condition_labels_for_axis(joint_index)]
        directions = {}
        for sign, name in ((-1, "negative"), (1, "positive")):
            signed = [row for row in rows if np.sign(row["action"]) == sign]
            directions[name] = _direction_summary(signed)
            if directions[name]["all_tested_amplitudes_safe"] and directions[name]["detectable_safe_effect"]:
                safe_detectable_directions += 1
        axes[RIGHT_ARM_JOINT_NAMES[joint_index]] = {
            "joint_index": joint_index,
            "linear_response": _linear_response(rows),
            "directions": directions,
        }

    cv = cross_validated_selector(raw, episodes)
    predictive_gain = predictive_gain_passes(cv)
    if safe_detectable_directions < 2:
        branch = "insufficient_or_unsafe"
        next_step = "停止当前残差路线，回到reference、phase、swing-speed或拍面姿态控制变量。"
    elif predictive_gain:
        branch = "predictive_gain"
        next_step = "冻结模型与候选动作设计，另建独立seed正式验证合同；不自动启动PPO。"
    else:
        branch = "authority_but_not_predictive"
        next_step = "控制权存在但释放状态预测不足；检查状态特征或时序动作，不增加PPO迭代。"

    globally_safe = ["zero_a"] + [
        label for label, row in conditions.items()
        if row["joint_index"] is not None and row["safe"]
    ]
    return {
        "contract": CONTRACT_ID,
        "run_id": run_id,
        "pairing": pairing,
        "conditions": conditions,
        "axes": axes,
        "cross_validation": cv,
        "hindsight_oracle": hindsight_oracle(raw, globally_safe),
        "decision": {
            "safe_detectable_direction_count": safe_detectable_directions,
            "branch": branch,
            "predictive_gain_passed": predictive_gain,
            "next_step": next_step,
        },
    }


def render_report(run_id: str, result: dict, run_dir: Path) -> str:
    zero = result["conditions"]["zero_a"]["metrics"]
    cv = result["cross_validation"]
    selected = cv["selected_metrics"]
    lines = [
        "# 中心目标低维 residual 多幅度系统辨识",
        "",
        f"- 合同：`{CONTRACT_ID}`",
        f"- Run ID：`{run_id}`",
        f"- 结论标签：`Supported`（开发seed内的严格分组交叉验证）",
        f"- 判读分支：`{result['decision']['branch']}`",
        "",
        "## 多幅度结果",
        "",
        "| 条件 | residual | Safe | Legal | Net | Hit@15 | Mean shift | Δerror |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for label, row in result["conditions"].items():
        if row["joint_index"] is None:
            continue
        m, p = row["metrics"], row["paired"]
        lines.append(
            f"| {label} | {row['residual_rad']:+.5f} rad | {'✓' if row['safe'] else '✗'} "
            f"| {m['legal_serve_rate']:.1%} | {m['net_contact_rate']:.1%} "
            f"| {m['hit_15cm_rate']:.1%} | {p['mean_shift_norm_m']:.4f} m "
            f"| {p['delta_error_mean_m']:+.4f} m |"
        )
    lines += [
        "",
        "## 严格 out-of-fold 选择器",
        "",
        "| 指标 | 零残差 | OOF选择器 | 差值 |",
        "|---|---:|---:|---:|",
        f"| Legal | {zero['legal_serve_rate']:.1%} | {selected['legal_serve_rate']:.1%} | {selected['legal_serve_rate']-zero['legal_serve_rate']:+.1%} |",
        f"| Net | {zero['net_contact_rate']:.1%} | {selected['net_contact_rate']:.1%} | {selected['net_contact_rate']-zero['net_contact_rate']:+.1%} |",
        f"| Hit@15 | {zero['hit_15cm_rate']:.1%} | {selected['hit_15cm_rate']:.1%} | {cv['delta_hit15_rate']:+.1%} |",
        f"| Mean error | {zero['mean_error']:.4f} m | {selected['mean_error']:.4f} m | {cv['delta_mean_error_m']:+.4f} m |",
        f"| P90 error | {zero['p90_error']:.4f} m | {selected['p90_error']:.4f} m | {cv['delta_p90_error_m']:+.4f} m |",
        "",
        f"动作选择分布：`{json.dumps(cv['selection_counts'], ensure_ascii=False)}`",
        "",
        "## 判读",
        "",
        f"- 安全且可测方向数：`{result['decision']['safe_detectable_direction_count']}`",
        f"- 下一步：{result['decision']['next_step']}",
        "- 事后oracle仅是可达性上限；OOF选择器才是本轮可预测性证据。",
        "- 本轮没有独立seed，不能宣布控制器正式通过。",
        "",
        "## 原始证据",
        "",
        f"- `{run_dir / 'manifest.json'}`",
        f"- `{run_dir / 'episodes.json'}`",
        f"- `{run_dir / 'metrics.json'}`",
        f"- `{run_dir / 'run.log'}`",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261116)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--output-root", default="artifacts/drop_serve/ppo_center/multiamplitude")
    ap.add_argument("--repro-only", action="store_true")
    ap.add_argument("--episodes-input", default=None)
    args = ap.parse_args()

    if len(CONDITIONS) != 18 or len(CONDITION_BY_LABEL) != len(CONDITIONS):
        raise RuntimeError("condition protocol must contain 18 unique conditions")
    run_id = args.run_id or dt.datetime.now().strftime("%Y%m%d-%H%M_EXP-20261116-005_multiamplitude")
    run_dir = ROOT / args.output_root / run_id
    if run_dir.exists():
        raise SystemExit(f"refusing to overwrite {run_dir}")
    run_dir.mkdir(parents=True)
    run_log = (run_dir / "run.log").open("w", buffering=1)
    sys.stdout = Tee(sys.__stdout__, run_log)
    sys.stderr = Tee(sys.__stderr__, run_log)

    input_files = [
        Path(__file__).resolve(),
        ROOT / "docs/research_agent/contracts/EXP-20261116-005-center-residual-multiamplitude.md",
        ROOT / "scripts/mujoco_rl/eval_center_residual_authority.py",
        ROOT / "scripts/mujoco_rl/center_residual_baseline.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py",
        FROZEN_REFERENCE_PATH,
        ROOT / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_physical_grasp_scene.xml",
    ]
    if args.episodes_input:
        input_files.append(Path(args.episodes_input).resolve())
    manifest = {
        "contract": CONTRACT_ID,
        "run_id": run_id,
        "status": "running",
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": " ".join([sys.executable, str(Path(__file__))] + sys.argv[1:]),
        "git_available": False,
        "python": sys.executable,
        "platform": platform.platform(),
        "versions": {"numpy": np.__version__, "torch": torch.__version__, "mujoco": mujoco.__version__},
        "protocol": {
            "episodes_per_condition": args.episodes,
            "seed": args.seed,
            "num_envs": 1,
            "residual_scale": RESIDUAL_SCALE,
            "conditions": CONDITIONS,
            "cv_folds": CV_FOLDS,
            "ridge_alpha": RIDGE_ALPHA,
            "repro_only": args.repro_only,
        },
        "input_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in input_files},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    raw: dict[str, list[dict]] = {}
    try:
        if args.episodes_input:
            if args.repro_only:
                raise ValueError("--episodes-input cannot be combined with --repro-only")
            raw = json.loads(Path(args.episodes_input).read_text())
            print(f"Loaded {sum(len(x) for x in raw.values())} raw episodes from {args.episodes_input}")
        else:
            specs = CONDITIONS[:2] if args.repro_only else CONDITIONS
            for spec in specs:
                _, records = run_condition(spec, args.episodes, args.seed)
                raw[spec["label"]] = records
                if spec["label"] == "zero_b":
                    pairing = audit_pairing(raw["zero_a"], raw["zero_b"], compare_outcome=True)
                    print(f"zero/zero pairing PASS: {json.dumps(pairing)}", flush=True)
                elif spec["joint_index"] is not None:
                    audit_pairing(raw["zero_a"], records, compare_outcome=False)
                (run_dir / "episodes.partial.json").write_text(json.dumps(raw, indent=2) + "\n")

        if args.repro_only:
            result = {
                "contract": CONTRACT_ID,
                "run_id": run_id,
                "pairing": audit_pairing(raw["zero_a"], raw["zero_b"], compare_outcome=True),
                "conditions": {label: {"metrics": _summarize_episodes(records)} for label, records in raw.items()},
            }
        else:
            result = summarize_raw(raw, run_id, args.episodes)

        (run_dir / "episodes.json").write_text(json.dumps(raw, indent=2) + "\n")
        (run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        if not args.repro_only:
            (run_dir / "report.md").write_text(render_report(run_id, result, run_dir))
        partial = run_dir / "episodes.partial.json"
        if partial.exists():
            partial.unlink()
        manifest.update({
            "status": "complete",
            "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "condition_count": len(raw),
            "raw_episode_count": sum(len(x) for x in raw.values()),
        })
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(result.get("decision", result["pairing"]), indent=2), flush=True)
        print(f"Saved: {run_dir}", flush=True)
        return 0
    except Exception as exc:
        manifest.update({
            "status": "failed",
            "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "error": repr(exc),
        })
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if raw:
            (run_dir / "episodes.partial.json").write_text(json.dumps(raw, indent=2) + "\n")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
