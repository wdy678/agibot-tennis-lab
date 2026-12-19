#!/usr/bin/env python3
"""EXP-20261118-008: paired timing-authority screen for the center residual action.

The single intervention is *when* a constant residual is allowed to act inside the
release-to-contact authority window.  Action, amplitude, joint, physics, reference,
target, noise, episode lifecycle and metric implementation stay frozen, so every
reported difference is attributable to the phase window.

Rollouts go through ``center_residual_baseline.evaluate_policy`` unchanged, because
that is the protocol EXP-20261116-004/005/006 were measured under; this script only
adds the phase window and the read-only per-step residual record.

Modes
    self-check : replay j2_m050 / full_gate at the EXP-005 development seed and
                 require episode-by-episode agreement with the archived raw records.
    smoke      : every window code path on one probe, a few episodes.
    screen     : 3 probes x 4 windows + zero_a/zero_b for one seed.
    confirm    : zero and one frozen candidate at held-out precision.
    aggregate  : deterministic re-computation over already archived episodes.json.

Usage
    python scripts/mujoco_rl/screen_center_residual_timing.py --mode screen --seed 64001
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
    PAIR_ATOL,
    Tee,
    audit_pairing,
    ci_excludes_zero,
    paired_summary,
    sha256,
)
from mujoco_envs.adapters import RIGHT_ARM_JOINT_NAMES

CONTRACT_ID = "EXP-20261118-008"
EPISODES_PER_CONDITION = 40
CONFIRMATION_EPISODES = 80
SHIFT_LIMIT_M = 0.05
BOOTSTRAP_BASE = 7000
MAX_STEPS_PER_EPISODE = 200

# phase = (t - effective_release_time) / t_post, the same open-loop quantity the
# policy reads in obs[31].  None keeps the EXP-005 event-only gating byte-identical.
WINDOWS: dict[str, tuple[float, float] | None] = {
    "full_gate": None,
    "early_gate": (0.10, 0.35),
    "middle_gate": (0.35, 0.60),
    "late_gate": (0.60, 0.85),
}

# Frozen from the EXP-20261116-005 raw records: safe, paired shift >= 0.05 m with a
# bootstrap CI excluding zero (contract 0).  No joint, sign or amplitude search.
PROBES = (
    {"label": "j2_m050", "joint_index": 2, "action": -0.50},
    {"label": "j1_p050", "joint_index": 1, "action": 0.50},
    {"label": "j2_m100", "joint_index": 2, "action": -1.00},
)

SAFETY = {
    "contact_rate": (">=", 0.95),
    "legal_serve_rate": (">=", 0.90),
    "net_contact_rate": ("<=", 0.05),
}

EXP005_EPISODES_PATH = ROOT / (
    "artifacts/drop_serve/ppo_center/multiamplitude/"
    "20261116-1500_EXP-20261116-005_multiamplitude_final/episodes.json"
)


def build_timing_cfg(window: str, num_envs: int = 1):
    """Frozen center baseline config plus the phase window; the only new variable."""
    if window not in WINDOWS:
        raise ValueError(f"unknown window {window!r}; expected one of {sorted(WINDOWS)}")
    cfg = build_center_cfg(num_envs=num_envs)
    cfg.residual_phase_window = WINDOWS[window]
    cfg.residual_step_log = True
    if abs(float(cfg.residual_scale) - 0.015) > 0.0:
        raise RuntimeError(
            f"residual_scale must stay 0.015 rad/unit, got {cfg.residual_scale}"
        )
    if not bool(cfg.residual_gating):
        raise RuntimeError("residual_gating must stay True for this protocol")
    return cfg


def constant_policy(joint_index: int, action: float):
    def policy(obs):
        batch = obs["policy"].shape[0]
        actions = torch.zeros(batch, len(RIGHT_ARM_JOINT_NAMES), dtype=torch.float32)
        actions[:, joint_index] = float(action)
        return actions

    return policy


def condition_label(probe_label: str, window: str) -> str:
    return f"{probe_label}__{window}"


def ALL_SCREEN_LABELS() -> list[str]:
    labels = ["zero_a", "zero_b"]
    for probe in PROBES:
        for window in WINDOWS:
            labels.append(condition_label(probe["label"], window))
    return labels


def run_condition(
    label: str,
    window: str,
    episodes: int,
    seed: int,
    joint_index: int | None,
    action: float,
) -> tuple[dict, list[dict]]:
    started = time.time()
    policy = (
        None if joint_index is None
        else constant_policy(joint_index, action)
    )
    metrics, records = evaluate_policy(
        build_timing_cfg(window),
        episodes,
        policy=policy,
        max_steps=max(400, episodes * MAX_STEPS_PER_EPISODE),
        seed=seed,
        return_episodes=True,
    )
    authorized = [len(ep.get("residual_authorized_steps", [])) for ep in records]
    leak = max(
        (float(ep.get("residual_cmd_outside_authorized_max_rad", 0.0)) for ep in records),
        default=0.0,
    )
    if leak != 0.0:
        raise RuntimeError(
            f"{label}: residual commanded outside the authorized window ({leak:.3e} rad)"
        )
    print(
        f"{label:<24s} win={window:<11s} rad={(0.0 if joint_index is None else action * RESIDUAL_SCALE):+.5f} "
        f"ep={episodes} auth=[{min(authorized) if authorized else 0},"
        f"{max(authorized) if authorized else 0}] "
        f"legal={metrics['legal_serve_rate']:.3f} net={metrics['net_contact_rate']:.3f} "
        f"hit15={metrics['hit_15cm_rate']:.3f} "
        f"mean={metrics['mean_error'] if metrics['mean_error'] is not None else float('nan'):.4f} "
        f"leak={leak:.1e} elapsed={time.time() - started:.1f}s",
        flush=True,
    )
    return metrics, records


def safety_pass(metrics: dict) -> bool:
    for key, (op, limit) in SAFETY.items():
        value = metrics[key]
        if value is None:
            return False
        if (op == ">=" and value < limit) or (op == "<=" and value > limit):
            return False
    return True


def _has_landing(ep: dict) -> bool:
    """A landed episode is a finite ``landing_xy`` paired with a finite error."""
    xy, error = ep.get("landing_xy"), ep.get("landing_error")
    finite_xy = xy is not None and np.all(
        np.isfinite(np.asarray(xy, dtype=np.float64).reshape(-1))
    )
    finite_error = error is not None and np.isfinite(float(error))
    return bool(finite_xy and finite_error)


def _coverage_or_raise(raw: dict[str, list[dict]], labels: list[str], episodes: int) -> dict:
    """Enforce bucket coverage and data integrity, and report landing coverage.

    Contract 7.1 forbids unexpected NaN, but a ball that never reaches the far
    side is a legal outcome that the frozen EXP-004/005 archive encodes as a
    non-finite ``landing_xy`` with ``landing_error is None`` - 8 of that run's 18
    conditions contain such episodes.  So integrity means "no half-recorded
    landing", not "every episode landed"; the surviving-landing fraction is
    reported per condition instead of being used as a filter, because every rate
    metric keeps all complete episodes as its denominator.
    """
    if sorted(raw) != sorted(labels):
        raise RuntimeError(
            f"condition coverage mismatch: missing={sorted(set(labels) - set(raw))} "
            f"extra={sorted(set(raw) - set(labels))}"
        )
    coverage = {}
    for label, records in raw.items():
        if len(records) != episodes:
            raise RuntimeError(f"{label}: {len(records)} episodes, expected {episodes}")
        landed = 0
        for index, ep in enumerate(records):
            for key in ("release_position", "release_velocity", "release_time"):
                value = ep.get(key)
                if value is None:
                    raise RuntimeError(f"{label}[{index}] missing {key}")
                if not np.all(np.isfinite(np.asarray(value, dtype=np.float64).reshape(-1))):
                    raise RuntimeError(f"{label}[{index}] non-finite {key}: {value!r}")
            xy, error = ep.get("landing_xy"), ep.get("landing_error")
            finite_xy = xy is not None and np.all(
                np.isfinite(np.asarray(xy, dtype=np.float64).reshape(-1))
            )
            finite_error = error is not None and np.isfinite(float(error))
            if finite_xy != finite_error:
                raise RuntimeError(
                    f"{label}[{index}] half-recorded landing: "
                    f"landing_xy={xy!r} landing_error={error!r}"
                )
            landed += int(_has_landing(ep))
        coverage[label] = {
            "episodes": episodes,
            "landed_episodes": landed,
            "valid_landing_coverage": landed / episodes,
        }
    return coverage


def primary_axis(mean_xy: list[float] | None) -> int | None:
    """Index of the dominant displacement component; None when there is no signal."""
    if mean_xy is None:
        return None
    values = [abs(float(v)) if v is not None and np.isfinite(v) else 0.0 for v in mean_xy]
    if max(values) == 0.0:
        return None
    return int(np.argmax(values))


def _axis_sign(mean_xy: list[float] | None, axis: int | None) -> float:
    """Signed direction on the primary axis; 0.0 marks an unusable estimate."""
    if mean_xy is None or axis is None:
        return 0.0
    value = mean_xy[axis]
    if value is None or not np.isfinite(float(value)):
        return 0.0
    return float(np.sign(float(value)))


def self_check(episodes: int, seed: int) -> dict:
    """Prove the new window code leaves the archived EXP-005 trajectory untouched."""
    if not EXP005_EPISODES_PATH.is_file():
        raise FileNotFoundError(f"EXP-005 raw episodes missing: {EXP005_EPISODES_PATH}")
    archived = json.loads(EXP005_EPISODES_PATH.read_text())["j2_m050"]
    if len(archived) < episodes:
        raise RuntimeError(
            f"EXP-005 archive holds {len(archived)} episodes, need {episodes}"
        )
    _, replayed = run_condition(
        "self_check/j2_m050__full_gate", "full_gate", episodes, seed, 2, -0.50
    )
    max_landing_delta = 0.0
    mismatches = []
    for index, (old, new) in enumerate(zip(archived[:episodes], replayed)):
        for key in ("release_position", "release_velocity"):
            delta = float(np.max(np.abs(np.asarray(old[key]) - np.asarray(new[key]))))
            if delta > PAIR_ATOL:
                mismatches.append((index, key, delta))
        delta = abs(float(old["release_time"]) - float(new["release_time"]))
        if delta > PAIR_ATOL:
            mismatches.append((index, "release_time", delta))
        old_xy, new_xy = old.get("landing_xy"), new.get("landing_error")
        max_landing_delta = max(
            max_landing_delta,
            float(np.max(np.abs(np.asarray(old["landing_xy"]) - np.asarray(new["landing_xy"]))))
            if old_xy is not None and new_xy is not None else 0.0,
        )
        for key in ("landing_error", "contact", "legal_serve", "net_contact", "failure_reason"):
            if old.get(key) != new.get(key):
                mismatches.append((index, key, (old.get(key), new.get(key))))
    if mismatches:
        raise RuntimeError(
            f"protocol self-check failed on {len(mismatches)} fields, first={mismatches[:5]}"
        )
    return {
        "passed": True,
        "seed": seed,
        "episodes": episodes,
        "reference_file": str(EXP005_EPISODES_PATH),
        "pair_atol": PAIR_ATOL,
        "max_landing_delta_m": max_landing_delta,
        "meaning": "j2_m050 / full_gate reproduces EXP-20261116-005 exactly; the "
                   "phase-window code path is inert when no window is selected.",
    }


def smoke(episodes: int, seed: int) -> dict:
    windows = {}
    for window in WINDOWS:
        metrics, records = run_condition(
            f"smoke/j2_m050__{window}", window, episodes, seed, 2, -0.50
        )
        steps = [ep.get("residual_authorized_steps", []) for ep in records]
        counts = [len(s) for s in steps]
        phases = [r["phase"] for s in steps for r in s]
        windows[window] = {
            "authorized_steps_min": min(counts),
            "authorized_steps_max": max(counts),
            "episodes_with_authorized_steps": sum(1 for c in counts if c),
            "authorized_phase_min": min(phases, default=None),
            "authorized_phase_max": max(phases, default=None),
            "residual_cmd_outside_authorized_max_rad": max(
                float(ep.get("residual_cmd_outside_authorized_max_rad", 0.0)) for ep in records
            ),
            "residual_delivered_outside_authorized_max_rad": max(
                float(ep.get("residual_delivered_outside_authorized_max_rad", 0.0)) for ep in records
            ),
            "metrics": {k: metrics[k] for k in (
                "contact_rate", "legal_serve_rate", "net_contact_rate",
                "hit_15cm_rate", "mean_error", "landing_coverage",
            )},
        }
    # WP0 measured the event-only window at 6-7 policy steps; a residual can shift
    # that slightly, and a narrow bin legitimately catches no step at all in an
    # episode whose swing is stretched, so only the aggregate reachability is checked.
    limits = {
        "full_gate": (4, 10),
        "early_gate": (0, 4),
        "middle_gate": (0, 4),
        "late_gate": (0, 5),
    }
    problems = []
    for window, (low, high) in limits.items():
        row = windows[window]
        if not (low <= row["authorized_steps_max"] <= high):
            problems.append(f"{window}: authorized steps up to {row['authorized_steps_max']} "
                            f"outside [{low},{high}]")
        if row["episodes_with_authorized_steps"] == 0:
            problems.append(f"{window}: no episode received a single authorized step")
        if row["residual_cmd_outside_authorized_max_rad"] != 0.0:
            problems.append(f"{window}: non-zero commanded residual outside the window")
        if window != "full_gate" and row["authorized_phase_min"] is not None:
            lo, hi = WINDOWS[window]
            if not (lo - 1e-6 <= row["authorized_phase_min"]
                    and row["authorized_phase_max"] < hi + 1e-6):
                problems.append(f"{window}: phases {row['authorized_phase_min']}.."
                                f"{row['authorized_phase_max']} outside {WINDOWS[window]}")
    return {"passed": not problems, "problems": problems, "episodes_per_window": episodes,
            "seed": seed, "windows": windows}


def summarize_seed(raw: dict[str, list[dict]], seed: int, episodes: int) -> dict:
    labels = ALL_SCREEN_LABELS()
    coverage = _coverage_or_raise(raw, labels, episodes)
    zero = raw["zero_a"]
    pairing = audit_pairing(zero, raw["zero_b"], compare_outcome=True)
    conditions = {}
    probe_by_label = {p["label"]: p for p in PROBES}
    for index, label in enumerate(labels):
        records = raw[label]
        metrics = _summarize_episodes(records)
        row: dict = {"metrics": metrics, "safe": safety_pass(metrics),
                     "landing_coverage": coverage[label]}
        if "__" in label:
            probe_label, window = label.split("__")
            probe = probe_by_label[probe_label]
            audit_pairing(zero, records, compare_outcome=False)
            row.update({
                "probe": probe_label,
                "window": window,
                "joint_index": probe["joint_index"],
                "joint_name": RIGHT_ARM_JOINT_NAMES[probe["joint_index"]],
                "action": probe["action"],
                "residual_rad": probe["action"] * RESIDUAL_SCALE,
                "phase_window": WINDOWS[window],
                "paired": paired_summary(zero, records, BOOTSTRAP_BASE + index * 10),
            })
            row["paired"]["primary_axis"] = primary_axis(
                row["paired"]["delta_landing_xy_mean_m"]
            )
        conditions[label] = row
    return {
        "seed": seed,
        "episodes_per_condition": episodes,
        "condition_count": len(labels),
        "zero_zero_pairing": pairing,
        "landing_coverage": coverage,
        "conditions": conditions,
    }


def _concat(raw: dict[str, list[dict]], label: str) -> list[dict]:
    out = []
    for seed_raw in raw.values():
        out.extend(seed_raw[label])
    return out


def pool_seed_summaries(
    per_seed: dict[str, dict],
    raw: dict[str, dict[str, list[dict]]],
    episodes: int,
) -> dict:
    """Pooled paired statistics plus the contract 7 decision logic."""
    labels = ALL_SCREEN_LABELS()
    pooled_conditions = {}
    for index, label in enumerate(labels):
        if "__" not in label:
            continue
        zero_all = _concat(raw, "zero_a")
        cand_all = _concat(raw, label)
        pooled = paired_summary(zero_all, cand_all, BOOTSTRAP_BASE + 500 + index * 10)
        per_seed_paired = {
            seed_key: per_seed[seed_key]["conditions"][label]["paired"]
            for seed_key in sorted(per_seed)
        }
        mean_xy = pooled["delta_landing_xy_mean_m"]
        axis = primary_axis(mean_xy)
        shifts = [p["mean_shift_norm_m"] for p in per_seed_paired.values()]
        axes = [p["primary_axis"] for p in per_seed_paired.values()]
        ci_key = "delta_x_mean_ci95_m" if axis == 0 else "delta_y_mean_ci95_m"
        ci_excludes = axis is not None and ci_excludes_zero(pooled[ci_key])
        safe_all = [per_seed[s]["conditions"][label]["safe"] for s in sorted(per_seed)]
        shift_all_ok = all(
            s is not None and s >= SHIFT_LIMIT_M for s in shifts
        )
        sign_ok = axis is not None and len(set(axes)) == 1 and axes[0] == axis
        axis_mean_signs = [
            _axis_sign(per_seed_paired[s]["delta_landing_xy_mean_m"], axis)
            for s in sorted(per_seed_paired)
        ] if axis is not None else []
        sign_ok = bool(sign_ok and len(set(axis_mean_signs)) == 1 and 0.0 not in axis_mean_signs)
        full_label = condition_label(label.split("__")[0], "full_gate")
        full_axis = primary_axis(
            per_seed[sorted(per_seed)[0]]["conditions"][full_label]["paired"]
            ["delta_landing_xy_mean_m"]
        )
        direction_matches_full = (
            axis is not None and (full_axis == axis or full_axis is None)
        )
        pooled_conditions[label] = {
            "probe": label.split("__")[0],
            "window": label.split("__")[1],
            "pooled_paired": pooled,
            "pooled_mean_shift_norm_m": pooled["mean_shift_norm_m"],
            "per_seed_mean_shift_norm_m": {s: shifts[i] for i, s in enumerate(sorted(per_seed))},
            "per_seed_safe": {s: safe_all[i] for i, s in enumerate(sorted(per_seed))},
            "safe_on_all_dev_seeds": all(safe_all),
            "shift_ge_limit_on_all_dev_seeds": shift_all_ok,
            "primary_axis": axis,
            "primary_axis_ci_excludes_zero_pooled": ci_excludes,
            "primary_axis_ci_m": pooled[ci_key],
            "direction_consistent_across_dev_seeds": sign_ok,
            "direction_consistent_with_full_gate": direction_matches_full,
        }

    qualifying = [
        label for label, row in pooled_conditions.items()
        if row["safe_on_all_dev_seeds"]
        and row["shift_ge_limit_on_all_dev_seeds"]
        and row["direction_consistent_across_dev_seeds"]
        and row["primary_axis_ci_excludes_zero_pooled"]
    ]
    narrow_qualifying = [l for l in qualifying if l.split("__")[1] != "full_gate"]
    unsafe_on_both_dev_seeds = [
        label for label, row in pooled_conditions.items()
        if not any(row["per_seed_safe"].values())
    ]
    # Contract 9 reads the branches in order of what they forbid.  "unsafe" is only
    # the answer when the conditions that do carry enough authority are the unsafe
    # ones; an unsafe probe with no displacement says nothing about safety margin.
    shift_capable = [
        label for label, row in pooled_conditions.items()
        if row["shift_ge_limit_on_all_dev_seeds"]
    ]
    direction_flipped = [
        label for label in shift_capable
        if pooled_conditions[label]["safe_on_all_dev_seeds"]
        and not pooled_conditions[label]["direction_consistent_across_dev_seeds"]
    ]
    unsafe_but_capable = [
        label for label in shift_capable if label in unsafe_on_both_dev_seeds
    ]
    if qualifying and narrow_qualifying:
        branch = "timing_authority_pass"
    elif qualifying:
        branch = "authority_only_full_gate"
    elif direction_flipped:
        branch = "seed_inconsistent"
    elif unsafe_but_capable:
        branch = "unsafe"
    else:
        branch = "insufficient_authority"
    ranked = sorted(
        qualifying,
        key=lambda label: (pooled_conditions[label]["pooled_mean_shift_norm_m"] or 0.0),
        reverse=True,
    )
    late_early_ratios = {}
    for probe in PROBES:
        late = pooled_conditions.get(condition_label(probe["label"], "late_gate"), {})
        early = pooled_conditions.get(condition_label(probe["label"], "early_gate"), {})
        late_shift = late.get("pooled_mean_shift_norm_m")
        early_shift = early.get("pooled_mean_shift_norm_m")
        if late_shift is not None and early_shift:
            late_early_ratios[probe["label"]] = late_shift / early_shift
        else:
            late_early_ratios[probe["label"]] = None
    return {
        "pooled_conditions": pooled_conditions,
        "decision": {
            "branch": branch,
            "qualifying_conditions": qualifying,
            "narrow_window_qualifying": narrow_qualifying,
            "ranked_by_pooled_mean_shift": ranked,
            "top_candidate": ranked[0] if ranked else None,
            "unsafe_on_both_dev_seeds": unsafe_on_both_dev_seeds,
            "unsafe_but_shift_capable": unsafe_but_capable,
            "shift_limit_m": SHIFT_LIMIT_M,
            "late_over_early_mean_shift_ratio": late_early_ratios,
        },
    }


def run_screen_or_confirm(labels: list[str], window_of, probe_of, episodes: int, seed: int):
    raw: dict[str, list[dict]] = {}
    for label in labels:
        if label.startswith("zero"):
            metrics, records = run_condition(label, "full_gate", episodes, seed, None, 0.0)
        else:
            probe = probe_of(label)
            window = window_of(label)
            metrics, records = run_condition(
                label, window, episodes, seed, probe["joint_index"], probe["action"]
            )
        raw[label] = records
    return raw


def probe_for_label(label: str) -> dict:
    probe_label = label.split("__")[0]
    for probe in PROBES:
        if probe["label"] == probe_label:
            return probe
    raise KeyError(f"probe for {label!r} is not in the frozen set")


def window_for_label(label: str) -> str:
    if "__" not in label:
        return "full_gate"
    return label.split("__")[1]


FROZEN_INPUT_HASHES = {
    "artifacts/drop_serve/physical_grasp/center_reference_natural_arm_swingy_n00358_hitx_n00545.json":
        "17166c30ccd1",
    "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_physical_grasp_scene.xml":
        "580d6cb4b462",
    "scripts/mujoco_rl/center_residual_baseline.py": "5f86d500c365",
    "scripts/mujoco_rl/eval_center_residual_authority.py": "746d3ca53baf",
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py": "3b23735b6797",
}


def _abs_path(path: str | None) -> Path | None:
    if path is None:
        return None
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def recompute_screen(
    source_root: Path,
    seeds: list[int],
    episodes: int,
    output_root: Path,
    base_manifest: dict,
) -> dict:
    """Re-derive per-seed summaries from archived raw episodes; runs no simulation.

    The screen run kept its full ``episodes.partial.json`` and only lost the
    post-sampling summary, so re-summarising the archived records preserves the
    1120 sampled episodes as the evidence base instead of paying to resample them.
    """
    if not seeds:
        raise RuntimeError("recompute-screen needs at least one seed")
    index = {}
    for seed in seeds:
        source = source_root / f"seed{seed}" / "episodes.partial.json"
        if not source.is_file():
            raise FileNotFoundError(f"missing archived raw episodes: {source}")
        records = json.loads(source.read_text())
        summary = summarize_seed(records, seed, episodes)
        seed_dir = output_root / f"seed{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        (seed_dir / "episodes.json").write_text(json.dumps(records, indent=2) + "\n")
        (seed_dir / "metrics.json").write_text(
            json.dumps({"seed_summary": summary}, indent=2) + "\n"
        )
        (seed_dir / "manifest.json").write_text(json.dumps({
            **base_manifest,
            "mode": "recompute-screen",
            "status": "recomputed_from_archived_raw",
            "seed": seed,
            "derived_from": {"path": str(source), "sha256": sha256(source)},
            "simulated": False,
            "condition_count": len(records),
            "raw_episode_count": sum(len(v) for v in records.values()),
            "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        }, indent=2) + "\n")
        leak = max(
            float(ep.get("residual_cmd_outside_authorized_max_rad", 0.0))
            for rows in records.values() for ep in rows
        )
        index[f"seed{seed}"] = {
            "dir": str(seed_dir),
            "raw_episode_count": sum(len(v) for v in records.values()),
            "zero_zero_pairing_passed": summary["zero_zero_pairing"]["passed"],
            "residual_cmd_outside_authorized_max_rad": leak,
            "minimum_valid_landing_coverage": min(
                row["valid_landing_coverage"]
                for row in summary["landing_coverage"].values()
            ),
        }
        print(f"recomputed seed{seed}: {index[f'seed{seed}']}", flush=True)
    return {"source_root": str(source_root), "seeds": index}


def aggregate(
    screen_root: Path,
    seeds: list[int],
    episodes: int,
    self_check_dir: Path,
    confirm_dir: Path | None,
) -> dict:
    """Deterministic pooled re-computation over the archived per-seed episodes."""
    raw: dict[str, list[dict]] = {}
    per_seed: dict[str, dict] = {}
    for seed in seeds:
        path = screen_root / f"seed{seed}" / "episodes.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing screen episodes: {path}")
        records = json.loads(path.read_text())
        key = f"seed{seed}"
        raw[key] = records
        per_seed[key] = summarize_seed(records, seed, episodes)

    pooled = pool_seed_summaries(per_seed, raw, episodes)
    leak = max(
        float(ep.get("residual_cmd_outside_authorized_max_rad", 0.0))
        for seed_raw in raw.values()
        for records in seed_raw.values()
        for ep in records
    )
    self_check = json.loads((self_check_dir / "metrics.json").read_text())["self_check"]
    confirmation = None
    if confirm_dir is not None:
        confirmation = json.loads((confirm_dir / "metrics.json").read_text())["confirmation"]

    top = pooled["decision"]["top_candidate"]
    gates: dict[str, bool] = {}
    gates["1_coverage_and_release_state"] = all(
        summary["landing_coverage"].get(label, {}).get("episodes") == episodes
        for summary in per_seed.values()
        for label in ALL_SCREEN_LABELS()
    )
    gates["2_frozen_input_hashes"] = all(
        sha256(ROOT / rel).startswith(expected)
        for rel, expected in FROZEN_INPUT_HASHES.items()
    )
    gates["3_protocol_self_check"] = bool(self_check["passed"])
    gates["4_zero_zero_pairing"] = all(
        per_seed[key]["zero_zero_pairing"]["passed"] for key in per_seed
    )
    gates["5_no_residual_leak"] = leak == 0.0
    if top is not None:
        row = pooled["pooled_conditions"][top]
        gates["6_candidate_safe_both_seeds"] = row["safe_on_all_dev_seeds"]
        gates["7_shift_ge_0p05m_both_seeds"] = row["shift_ge_limit_on_all_dev_seeds"]
        gates["8_direction_consistent"] = row["direction_consistent_across_dev_seeds"]
        gates["9_pooled_ci_excludes_zero"] = row["primary_axis_ci_excludes_zero_pooled"]
    else:
        gates["6_candidate_safe_both_seeds"] = False
        gates["7_shift_ge_0p05m_both_seeds"] = False
        gates["8_direction_consistent"] = False
        gates["9_pooled_ci_excludes_zero"] = False
    if confirmation is not None:
        confirm_mean = confirmation["paired"]["delta_landing_xy_mean_m"]
        confirm_axis = primary_axis(confirm_mean)
        expected_axis = (
            pooled["pooled_conditions"][top]["primary_axis"] if top is not None else None
        )
        gates["10_confirmation_safe_and_direction"] = bool(
            confirmation["candidate_safe"]
            and top is not None
            and confirm_axis is not None
            and confirm_axis == expected_axis
            and _axis_sign(
                confirm_mean, confirm_axis
            ) == _axis_sign(
                pooled["pooled_conditions"][top]["pooled_paired"]["delta_landing_xy_mean_m"],
                expected_axis,
            )
        )
    protocol_gates = [k for k in gates if k[0] in "12345"]
    return {
        "contract": CONTRACT_ID,
        "screen_root": str(screen_root),
        "seeds": list(seeds),
        "episodes_per_condition": episodes,
        "condition_count": len(ALL_SCREEN_LABELS()),
        "raw_episode_count": sum(
            len(records)
            for seed_raw in raw.values()
            for records in seed_raw.values()
        ),
        "self_check": self_check,
        "per_seed": per_seed,
        "pooled": pooled,
        "confirmation": confirmation,
        "residual_cmd_outside_authorized_max_rad": leak,
        "hard_gates": gates,
        "protocol_invalid": any(not gates[k] for k in protocol_gates),
        "decision": {**pooled["decision"], "top_candidate": top},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True,
                    choices=("self-check", "smoke", "screen", "recompute-screen",
                             "confirm", "aggregate"))
    ap.add_argument("--episodes", type=int, default=EPISODES_PER_CONDITION)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", default=None,
                    help="recompute-screen/aggregate: comma-separated dev seeds")
    ap.add_argument("--screen-root", default=None, help="run dir holding seed<id>/")
    ap.add_argument("--self-check-dir", default=None, help="aggregate: self-check run dir")
    ap.add_argument("--confirm-dir", default=None, help="aggregate: confirmation run dir")
    ap.add_argument("--candidate", default=None, help="confirm mode: frozen condition label")
    ap.add_argument("--run-root", default=None)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()
    if args.mode not in ("aggregate", "recompute-screen") and args.seed is None:
        raise SystemExit(f"--mode {args.mode} requires --seed")

    run_id = args.run_id or dt.datetime.now().strftime(
        "%Y%m%d-%H%M_EXP-20261118-008_" + args.mode.replace("-", "_")
    )
    root = Path(args.run_root) if args.run_root else (
        ROOT / "artifacts/drop_serve/ppo_center/timing_authority" / run_id
    )
    if args.mode in ("screen", "confirm"):
        run_dir = root / f"seed{args.seed}"
    elif args.mode == "aggregate":
        run_dir = root / "aggregate"
    else:
        run_dir = root
    if run_dir.exists():
        raise SystemExit(f"refusing to overwrite {run_dir}")
    run_dir.mkdir(parents=True)
    log_file = (run_dir / "run.log").open("w", buffering=1)
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    input_files = [
        Path(__file__).resolve(),
        ROOT / "scripts/mujoco_rl/center_residual_baseline.py",
        ROOT / "scripts/mujoco_rl/eval_center_residual_authority.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/adapters.py",
        FROZEN_REFERENCE_PATH,
        ROOT / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_physical_grasp_scene.xml",
        ROOT / "docs/research_agent/contracts/EXP-20261118-008-center-residual-timing-authority.md",
    ]
    if args.mode == "self-check":
        input_files.append(EXP005_EPISODES_PATH)
    cfg_probe = build_timing_cfg("full_gate")
    manifest = {
        "contract": CONTRACT_ID,
        "run_id": run_id,
        "mode": args.mode,
        "status": "running",
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": " ".join([sys.executable, str(Path(__file__).resolve())] + sys.argv[1:]),
        "git_available": False,
        "python": sys.executable,
        "platform": platform.platform(),
        "versions": {
            "numpy": np.__version__, "torch": torch.__version__, "mujoco": mujoco.__version__
        },
        "protocol": {
            "seed": args.seed,
            "episodes_per_condition": args.episodes,
            "num_envs": 1,
            "windows": {k: list(v) if v else None for k, v in WINDOWS.items()},
            "probes": [
                {**p, "joint_name": RIGHT_ARM_JOINT_NAMES[p["joint_index"]],
                 "residual_rad": p["action"] * RESIDUAL_SCALE} for p in PROBES
            ],
            "safety_gates": {k: list(v) for k, v in SAFETY.items()},
            "shift_limit_m": SHIFT_LIMIT_M,
            "pair_atol": PAIR_ATOL,
            "bootstrap_seed_base": BOOTSTRAP_BASE,
            "candidate": args.candidate,
            "residual_scale": cfg_probe.residual_scale,
            "clip_residual": cfg_probe.clip_residual,
            "residual_gating": cfg_probe.residual_gating,
            "residual_step_log": cfg_probe.residual_step_log,
            "swing_speed_ff_gain": cfg_probe.swing_speed_ff_gain,
            "release_speed_ff_gain": cfg_probe.release_speed_ff_gain,
            "target_xy": list(cfg_probe.fixed_target),
        },
        "input_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in input_files},
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    raw: dict[str, list[dict]] = {}
    try:
        if args.mode == "self-check":
            result = {"self_check": self_check(args.episodes, args.seed)}
        elif args.mode == "smoke":
            result = {"smoke": smoke(args.episodes, args.seed)}
            if not result["smoke"]["passed"]:
                raise RuntimeError(f"smoke failed: {result['smoke']['problems']}")
        elif args.mode == "screen":
            raw = run_screen_or_confirm(
                ALL_SCREEN_LABELS(), window_for_label, probe_for_label, args.episodes, args.seed
            )
            result = {"seed_summary": summarize_seed(raw, args.seed, args.episodes)}
        elif args.mode == "recompute-screen":
            if not args.screen_root or not args.seeds:
                raise SystemExit("--mode recompute-screen requires --screen-root and --seeds")
            result = {"recomputed": recompute_screen(
                _abs_path(args.screen_root),
                [int(s) for s in args.seeds.split(",")],
                args.episodes,
                run_dir,
                manifest,
            )}
        elif args.mode == "aggregate":
            if not args.screen_root or not args.seeds or not args.self_check_dir:
                raise SystemExit(
                    "--mode aggregate requires --screen-root, --seeds and --self-check-dir"
                )
            result = aggregate(
                _abs_path(args.screen_root),
                [int(s) for s in args.seeds.split(",")],
                args.episodes,
                _abs_path(args.self_check_dir),
                _abs_path(args.confirm_dir),
            )
            print(json.dumps(result["hard_gates"], indent=2), flush=True)
            print(json.dumps(result["decision"], indent=2), flush=True)
            if result["protocol_invalid"]:
                raise RuntimeError("protocol_invalid: see hard_gates")
        elif args.mode == "confirm":
            if not args.candidate:
                raise SystemExit("--mode confirm requires --candidate <probe__window>")
            raw = run_screen_or_confirm(
                ["zero_a", args.candidate],
                window_for_label, probe_for_label, args.episodes, args.seed,
            )
            pairing = audit_pairing(
                raw["zero_a"], raw[args.candidate], compare_outcome=False
            )
            cand_metrics = _summarize_episodes(raw[args.candidate])
            paired = paired_summary(
                raw["zero_a"], raw[args.candidate], BOOTSTRAP_BASE + 9000
            )
            axis = primary_axis(paired["delta_landing_xy_mean_m"])
            result = {
                "confirmation": {
                    "seed": args.seed,
                    "candidate": args.candidate,
                    "episodes": args.episodes,
                    "zero_metrics": _summarize_episodes(raw["zero_a"]),
                    "candidate_metrics": cand_metrics,
                    "candidate_safe": safety_pass(cand_metrics),
                    "zero_candidate_pairing": pairing,
                    "paired": paired,
                    "primary_axis": axis,
                    "primary_axis_sign": (
                        float(np.sign(paired["delta_landing_xy_mean_m"][axis]))
                        if axis is not None else None
                    ),
                    "primary_axis_ci_m": (
                        paired["delta_x_mean_ci95_m"] if axis == 0
                        else paired["delta_y_mean_ci95_m"]
                    ),
                }
            }
        if raw:
            (run_dir / "episodes.json").write_text(json.dumps(raw, indent=2) + "\n")
        (run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        counts: dict = {
            "condition_count": len(raw) or result.get("condition_count"),
            "raw_episode_count": (
                sum(len(v) for v in raw.values()) if raw else result.get("raw_episode_count")
            ),
        }
        if not raw:
            counts["simulated"] = False
        if args.mode == "recompute-screen":
            counts["recomputed_seed_dirs"] = sorted(result["recomputed"]["seeds"])
        manifest.update({
            "status": "complete",
            "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            **counts,
        })
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(result, indent=2, default=str)[:6000], flush=True)
        print(f"Saved: {run_dir}", flush=True)
        return 0
    except Exception as exc:
        manifest.update({
            "status": "failed",
            "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "error": repr(exc),
        })
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        if raw:
            (run_dir / "episodes.partial.json").write_text(json.dumps(raw, indent=2) + "\n")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
