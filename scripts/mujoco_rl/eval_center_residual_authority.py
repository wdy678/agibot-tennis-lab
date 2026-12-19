#!/usr/bin/env python3
"""Paired full-budget authority scan for the gated center residual action.

Every condition starts a fresh single environment with the same RNG seed.  The
right arm receives zero residual before release, so release time/position/
velocity must match episode-by-episode.  We refuse to summarize authority if
that pairing invariant fails.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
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
from mujoco_envs.adapters import RIGHT_ARM_JOINT_NAMES

CONTRACT_ID = "EXP-20261116-004"
AMPLITUDE_ACTION = 1.0
SAFETY = {
    "contact_rate": (">=", 0.95),
    "legal_serve_rate": (">=", 0.90),
    "net_contact_rate": ("<=", 0.05),
}
VECTOR_PAIR_KEYS = ("release_position", "release_velocity")
SCALAR_PAIR_KEYS = ("release_time",)
PAIR_ATOL = 1.0e-10


class Tee:
    """Mirror formal-run stdout/stderr into run.log without hiding progress."""

    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, text):
        self.stream.write(text)
        self.log_file.write(text)
        self.log_file.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log_file.flush()

    def isatty(self):
        return False


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def constant_policy(joint_index: int | None, sign: int = 0):
    if joint_index is None:
        return None

    def policy(obs):
        batch = obs["policy"].shape[0]
        actions = torch.zeros(batch, len(RIGHT_ARM_JOINT_NAMES), dtype=torch.float32)
        actions[:, joint_index] = float(sign) * AMPLITUDE_ACTION
        return actions

    return policy


def run_condition(label: str, joint_index: int | None, sign: int, episodes: int, seed: int):
    started = time.time()
    metrics, records = evaluate_policy(
        build_center_cfg(num_envs=1),
        episodes,
        policy=constant_policy(joint_index, sign),
        # The shared evaluator's default loop budget is tuned for a vector env
        # (``max_steps * num_envs``).  This protocol intentionally uses one env
        # for exact pairing, so budget explicitly per requested episode.
        max_steps=max(400, episodes * 200),
        seed=seed,
        return_episodes=True,
    )
    print(
        f"{label:<28s} ep={episodes} legal={metrics['legal_serve_rate']:.3f} "
        f"net={metrics['net_contact_rate']:.3f} hit15={metrics['hit_15cm_rate']:.3f} "
        f"mean={metrics['mean_error'] if metrics['mean_error'] is not None else float('nan'):.4f} "
        f"reswin={metrics['residual_rad_window_mean']:.6f} "
        f"elapsed={time.time()-started:.1f}s",
        flush=True,
    )
    return metrics, records


def _finite_vector(ep: dict, key: str) -> np.ndarray:
    value = np.asarray(ep.get(key), dtype=np.float64)
    if value.shape != (3,) or not np.all(np.isfinite(value)):
        raise ValueError(f"invalid {key}: {ep.get(key)!r}")
    return value


def audit_pairing(reference: list[dict], candidate: list[dict], *, compare_outcome: bool) -> dict:
    if len(reference) != len(candidate):
        raise ValueError(f"pair length mismatch: {len(reference)} != {len(candidate)}")
    max_release_delta = {key: 0.0 for key in (*VECTOR_PAIR_KEYS, *SCALAR_PAIR_KEYS)}
    max_landing_delta = 0.0
    outcome_mismatches = 0
    for index, (ref, cand) in enumerate(zip(reference, candidate)):
        for key in VECTOR_PAIR_KEYS:
            delta = float(np.max(np.abs(_finite_vector(ref, key) - _finite_vector(cand, key))))
            max_release_delta[key] = max(max_release_delta[key], delta)
            if delta > PAIR_ATOL:
                raise RuntimeError(f"pair {index} {key} differs by {delta:.3e}")
        for key in SCALAR_PAIR_KEYS:
            a, b = float(ref[key]), float(cand[key])
            delta = abs(a - b)
            max_release_delta[key] = max(max_release_delta[key], delta)
            if delta > PAIR_ATOL:
                raise RuntimeError(f"pair {index} {key} differs by {delta:.3e}")
        if compare_outcome:
            for key in ("contact", "legal_serve", "net_contact", "failure_reason"):
                outcome_mismatches += int(ref.get(key) != cand.get(key))
            a, b = ref.get("landing_xy"), cand.get("landing_xy")
            if a is None or b is None:
                if a != b:
                    outcome_mismatches += 1
            else:
                delta = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
                max_landing_delta = max(max_landing_delta, delta)
                if delta > PAIR_ATOL:
                    outcome_mismatches += 1
    if compare_outcome and outcome_mismatches:
        raise RuntimeError(
            f"zero/zero replay is not deterministic: {outcome_mismatches} outcome mismatches, "
            f"max landing delta {max_landing_delta:.3e}"
        )
    return {
        "pairs": len(reference),
        "max_release_delta": max_release_delta,
        "max_landing_delta": max_landing_delta,
        "outcome_mismatches": outcome_mismatches,
        "passed": True,
    }


def _landing(ep: dict) -> np.ndarray | None:
    value = ep.get("landing_xy")
    error = ep.get("landing_error")
    if value is None or error is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    return arr if arr.shape == (2,) and np.all(np.isfinite(arr)) else None


def _bootstrap_mean_ci(values: np.ndarray, seed: int, resamples: int = 10000) -> list[float] | None:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    rng = np.random.default_rng(seed)
    means = np.empty(resamples, dtype=np.float64)
    for start in range(0, resamples, 1000):
        stop = min(start + 1000, resamples)
        indices = rng.integers(0, values.size, size=(stop - start, values.size))
        means[start:stop] = values[indices].mean(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def paired_summary(reference: list[dict], candidate: list[dict], bootstrap_seed: int) -> dict:
    delta_xy, delta_error = [], []
    delta_hit, delta_legal, delta_net = [], [], []
    for ref, cand in zip(reference, candidate):
        rxy, cxy = _landing(ref), _landing(cand)
        if rxy is not None and cxy is not None:
            delta_xy.append(cxy - rxy)
            delta_error.append(float(cand["landing_error"]) - float(ref["landing_error"]))
        delta_hit.append(float(cand.get("landing_error") is not None and cand["landing_error"] < 0.15)
                         - float(ref.get("landing_error") is not None and ref["landing_error"] < 0.15))
        delta_legal.append(float(bool(cand.get("legal_serve"))) - float(bool(ref.get("legal_serve"))))
        delta_net.append(float(bool(cand.get("net_contact"))) - float(bool(ref.get("net_contact"))))

    xy = np.asarray(delta_xy, dtype=np.float64).reshape((-1, 2))
    error = np.asarray(delta_error, dtype=np.float64)
    mean_xy = xy.mean(axis=0) if xy.size else np.array([np.nan, np.nan])
    return {
        "paired_episodes": len(reference),
        "valid_landing_pairs": int(xy.shape[0]),
        "valid_landing_pair_coverage": float(xy.shape[0] / len(reference)),
        "delta_landing_xy_mean_m": mean_xy.tolist(),
        "delta_landing_xy_median_m": (
            np.median(xy, axis=0).tolist() if xy.size else [None, None]
        ),
        "mean_shift_norm_m": float(np.linalg.norm(mean_xy)) if xy.size else None,
        "delta_x_mean_ci95_m": _bootstrap_mean_ci(xy[:, 0], bootstrap_seed) if xy.size else None,
        "delta_y_mean_ci95_m": _bootstrap_mean_ci(xy[:, 1], bootstrap_seed + 1) if xy.size else None,
        "delta_error_mean_m": float(error.mean()) if error.size else None,
        "delta_error_mean_ci95_m": _bootstrap_mean_ci(error, bootstrap_seed + 2),
        "delta_hit15_rate": float(np.mean(delta_hit)),
        "delta_legal_rate": float(np.mean(delta_legal)),
        "delta_net_contact_rate": float(np.mean(delta_net)),
    }


def safe(metrics: dict) -> bool:
    for key, (op, limit) in SAFETY.items():
        value = metrics[key]
        if (op == ">=" and value < limit) or (op == "<=" and value > limit):
            return False
    return True


def centered_joint_summary(
    plus: dict,
    minus: dict,
    zero_records: list[dict],
    plus_records: list[dict],
    minus_records: list[dict],
) -> dict:
    differences = []
    symmetry = []
    for zero, p, m in zip(zero_records, plus_records, minus_records):
        zxy, pxy, mxy = _landing(zero), _landing(p), _landing(m)
        if zxy is None or pxy is None or mxy is None:
            continue
        differences.append((pxy - mxy) / (2.0 * RESIDUAL_SCALE))
        symmetry.append(pxy + mxy - 2.0 * zxy)
    diff = np.asarray(differences, dtype=np.float64).reshape((-1, 2))
    sym = np.asarray(symmetry, dtype=np.float64).reshape((-1, 2))
    return {
        "triplet_pairs": int(diff.shape[0]),
        "secant_dlanding_drad_mean_m_per_rad": (
            diff.mean(axis=0).tolist() if diff.size else [None, None]
        ),
        "secant_dlanding_drad_median_m_per_rad": (
            np.median(diff, axis=0).tolist() if diff.size else [None, None]
        ),
        "antisymmetry_error_mean_norm_m": (
            float(np.linalg.norm(sym, axis=1).mean()) if sym.size else None
        ),
        "both_directions_safe": bool(plus["safe"] and minus["safe"]),
    }


def ci_excludes_zero(ci: list[float] | None) -> bool:
    return bool(ci is not None and (ci[0] > 0.0 or ci[1] < 0.0))


def hindsight_oracle(raw: dict[str, list[dict]], conditions: list[str]) -> dict:
    """Optimistic reachability bound; never present it as a deployable policy."""
    episodes = len(raw[conditions[0]])
    selected_errors = []
    selected_conditions = []
    for episode_index in range(episodes):
        candidates = []
        for condition in conditions:
            ep = raw[condition][episode_index]
            error = ep.get("landing_error")
            if error is not None and bool(ep.get("legal_serve")):
                candidates.append((float(error), condition))
        if candidates:
            error, condition = min(candidates)
            selected_errors.append(error)
            selected_conditions.append(condition)
        else:
            selected_conditions.append("none")
    errors = np.asarray(selected_errors, dtype=np.float64)
    counts = {condition: selected_conditions.count(condition) for condition in sorted(set(selected_conditions))}
    return {
        "label": "hindsight_only_not_deployable",
        "conditions": conditions,
        "episodes": episodes,
        "valid_landing_coverage": float(errors.size / episodes),
        "hit_15cm_rate": float(np.count_nonzero(errors < 0.15) / episodes),
        "mean_error_m": float(errors.mean()) if errors.size else None,
        "p90_error_m": float(np.percentile(errors, 90)) if errors.size else None,
        "selection_counts": counts,
    }


def summarize_raw(raw: dict[str, list[dict]], run_id: str, episodes: int) -> dict:
    expected = {"zero_a", "zero_b"}
    expected.update(
        f"j{joint_index}_{suffix}"
        for joint_index in range(len(RIGHT_ARM_JOINT_NAMES))
        for suffix in ("minus", "plus")
    )
    if set(raw) != expected:
        raise RuntimeError(f"raw condition set mismatch: {sorted(set(raw) ^ expected)}")
    if any(len(records) != episodes for records in raw.values()):
        raise RuntimeError("raw episode coverage is incomplete")

    zero_a, zero_b = raw["zero_a"], raw["zero_b"]
    result = {
        "contract": CONTRACT_ID,
        "run_id": run_id,
        "pairing": audit_pairing(zero_a, zero_b, compare_outcome=True),
        "conditions": {
            "zero_a": {"metrics": _summarize_episodes(zero_a)},
            "zero_b": {"metrics": _summarize_episodes(zero_b)},
        },
        "joints": {},
    }

    safe_rows = []
    for joint_index, joint_name in enumerate(RIGHT_ARM_JOINT_NAMES):
        for sign, suffix in ((-1, "minus"), (1, "plus")):
            label = f"j{joint_index}_{suffix}"
            records = raw[label]
            audit_pairing(zero_a, records, compare_outcome=False)
            metrics = _summarize_episodes(records)
            paired = paired_summary(zero_a, records, 1000 + joint_index * 10 + sign)
            detected = (
                ci_excludes_zero(paired["delta_x_mean_ci95_m"])
                or ci_excludes_zero(paired["delta_y_mean_ci95_m"])
            )
            row = {
                "joint_index": joint_index,
                "joint_name": joint_name,
                "sign": sign,
                "safe": safe(metrics),
                "effect_detected": detected,
                "expected_residual_rad_window": RESIDUAL_SCALE,
                "metrics": metrics,
                "paired": paired,
            }
            result["conditions"][label] = row
            shift = paired["mean_shift_norm_m"]
            if row["safe"] and detected and shift is not None:
                safe_rows.append((shift, label))

        minus_label, plus_label = f"j{joint_index}_minus", f"j{joint_index}_plus"
        result["joints"][joint_name] = centered_joint_summary(
            result["conditions"][plus_label],
            result["conditions"][minus_label],
            zero_a,
            raw[plus_label],
            raw[minus_label],
        )

    max_shift, max_label = max(safe_rows, default=(0.0, "none"))
    symmetric_strong_axes = []
    for joint_name, joint in result["joints"].items():
        if not joint["both_directions_safe"]:
            continue
        index = RIGHT_ARM_JOINT_NAMES.index(joint_name)
        p = result["conditions"][f"j{index}_plus"]["paired"]["mean_shift_norm_m"] or 0.0
        m = result["conditions"][f"j{index}_minus"]["paired"]["mean_shift_norm_m"] or 0.0
        # Record strong bidirectional candidates; the next multi-amplitude run,
        # rather than an arbitrary threshold here, decides local linearity.
        if max(p, m) > 0.08:
            symmetric_strong_axes.append(joint_name)

    if max_shift < 0.03:
        branch = "insufficient_authority"
        next_step = "停止当前7D residual PPO，转向 reference/phase/swing-speed/racket-pose 控制变量。"
    elif max_shift <= 0.08:
        branch = "moderate_authority"
        next_step = "对最有效2–3个方向测试 ±0.00375/±0.0075/±0.015 rad 并拟合局部模型。"
    elif symmetric_strong_axes:
        branch = "strong_bidirectional_authority"
        next_step = "对强双向候选做多幅度复验，随后拟合低维有界线性控制器与 oracle 上限。"
    else:
        branch = "strong_one_sided_authority"
        next_step = "控制权强但双向安全性不足；先减小反方向幅度并做多幅度复验，不恢复 PPO。"
    result["decision"] = {
        "max_safe_mean_shift_m": float(max_shift),
        "condition": max_label,
        "branch": branch,
        "strong_bidirectional_candidates": symmetric_strong_axes,
        "next_step": next_step,
    }
    safe_conditions = ["zero_a"] + [
        label for label, row in result["conditions"].items()
        if not label.startswith("zero") and row["safe"]
    ]
    result["oracle_upper_bounds"] = {
        "shoulder_pitch_only": hindsight_oracle(
            raw, ["zero_a", "j0_minus", "j0_plus"]
        ),
        "selected_three_axes": hindsight_oracle(
            raw, ["zero_a", "j0_minus", "j0_plus", "j1_plus", "j2_minus"]
        ),
        "all_safe_full_amplitude": hindsight_oracle(raw, safe_conditions),
    }
    return result


def render_report(run_id: str, result: dict, run_dir: Path) -> str:
    lines = [
        "# 中心目标 residual 控制权扫描",
        "",
        f"- 合同：`{CONTRACT_ID}`",
        f"- Run ID：`{run_id}`",
        f"- Zero/zero 可配对性：`{'PASS' if result['pairing']['passed'] else 'FAIL'}`",
        "- 结论标签：`Verified` 仅适用于本次满预算控制权 screen。",
        "",
        "## 逐方向结果",
        "",
        "| 关节 | 符号 | Safe | Legal | Net | Hit@15 | Mean shift | Δerror |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for label, row in result["conditions"].items():
        if label.startswith("zero"):
            continue
        m, p = row["metrics"], row["paired"]
        lines.append(
            f"| {row['joint_name']} | {row['sign']:+d} | {'✓' if row['safe'] else '✗'} "
            f"| {m['legal_serve_rate']:.1%} | {m['net_contact_rate']:.1%} "
            f"| {m['hit_15cm_rate']:.1%} | {p['mean_shift_norm_m']:.4f} m "
            f"| {p['delta_error_mean_m']:.4f} m |"
        )
    d = result["decision"]
    oracle = result["oracle_upper_bounds"]["selected_three_axes"]
    lines += [
        "",
        "## 判读",
        "",
        f"- 最大安全成对均值位移：`{d['max_safe_mean_shift_m']:.4f} m`（{d['condition']}）",
        f"- 分支：`{d['branch']}`",
        f"- 下一步：{d['next_step']}",
        "",
        "## 可达性上界（事后 oracle，不是可部署策略）",
        "",
        f"在 `shoulder_pitch ± / shoulder_roll + / shoulder_yaw - / zero` 中，"
        f"逐 episode 事后选择误差最小的安全结果：Hit@15 `{oracle['hit_15cm_rate']:.1%}`，"
        f"Mean `{oracle['mean_error_m']:.4f} m`，P90 `{oracle['p90_error_m']:.4f} m`。",
        "该结果只证明动作集合存在足够控制权；下一阶段必须用释放状态预测动作，不能把 oracle 当成控制器效果。",
        "",
        "满幅 `±0.015 rad` 是全范围控制权测试；局部线性只在后续多幅度复验中判定。",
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
    ap.add_argument("--output-root", default="artifacts/drop_serve/ppo_center/authority_scan")
    ap.add_argument("--repro-only", action="store_true")
    ap.add_argument(
        "--episodes-input",
        default=None,
        help="deterministically re-aggregate an existing raw episodes JSON without simulation",
    )
    args = ap.parse_args()

    run_id = args.run_id or dt.datetime.now().strftime("%Y%m%d-%H%M_EXP-20261116-004_authority")
    run_dir = ROOT / args.output_root / run_id
    if run_dir.exists():
        raise SystemExit(f"refusing to overwrite {run_dir}")
    run_dir.mkdir(parents=True)
    run_log = (run_dir / "run.log").open("w", buffering=1)
    sys.stdout = Tee(sys.__stdout__, run_log)
    sys.stderr = Tee(sys.__stderr__, run_log)

    input_files = [
        Path(__file__).resolve(),
        ROOT / "docs/research_agent/contracts/EXP-20261116-004-center-residual-authority.md",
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
            "amplitude_action": AMPLITUDE_ACTION,
            "amplitude_rad": RESIDUAL_SCALE * AMPLITUDE_ACTION,
            "joint_names": RIGHT_ARM_JOINT_NAMES,
            "repro_only": args.repro_only,
        },
        "input_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in input_files},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    raw: dict[str, list[dict]] = {}
    result = {"contract": CONTRACT_ID, "run_id": run_id, "conditions": {}}
    try:
        if args.episodes_input:
            raw = json.loads(Path(args.episodes_input).read_text())
            if args.repro_only:
                raise ValueError("--episodes-input cannot be combined with --repro-only")
            print(f"Loaded {sum(len(x) for x in raw.values())} raw episodes from {args.episodes_input}")
        else:
            _, zero_a = run_condition("zero_a", None, 0, args.episodes, args.seed)
            _, zero_b = run_condition("zero_b", None, 0, args.episodes, args.seed)
            raw["zero_a"], raw["zero_b"] = zero_a, zero_b
            pairing = audit_pairing(zero_a, zero_b, compare_outcome=True)
            print(f"zero/zero pairing PASS: {json.dumps(pairing)}", flush=True)

        if not args.repro_only and not args.episodes_input:
            for joint_index, joint_name in enumerate(RIGHT_ARM_JOINT_NAMES):
                for sign in (-1, 1):
                    label = f"j{joint_index}_{'plus' if sign > 0 else 'minus'}"
                    metrics, records = run_condition(label, joint_index, sign, args.episodes, args.seed)
                    audit_pairing(zero_a, records, compare_outcome=False)
                    raw[label] = records
        if args.repro_only:
            result = {
                "contract": CONTRACT_ID,
                "run_id": run_id,
                "pairing": audit_pairing(raw["zero_a"], raw["zero_b"], compare_outcome=True),
                "conditions": {
                    "zero_a": {"metrics": _summarize_episodes(raw["zero_a"])},
                    "zero_b": {"metrics": _summarize_episodes(raw["zero_b"])},
                },
            }
        else:
            result = summarize_raw(raw, run_id, args.episodes)

        (run_dir / "episodes.json").write_text(json.dumps(raw, indent=2) + "\n")
        (run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        if not args.repro_only:
            (run_dir / "report.md").write_text(render_report(run_id, result, run_dir))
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
