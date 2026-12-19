"""EXP-20261118-009: does the frozen center-target evaluator separate zero from known-good?

One question, three conditions, 100 episodes each:

* ``zero_a``       -- the frozen baseline with a zero residual command (reference arm);
* ``zero_b``       -- the same config on an independent episode stream (``+100`` on the
                      dev seed), which is what actually measures the noise floor;
* ``positive_late`` -- EXP-008's frozen top-1 ``j2_m100__late_gate`` (-0.015 rad on
                      joint 2, phase in [0.60, 0.85)).

The positive control is an instrument, not a candidate controller: EXP-008 showed the
same action takes Hit@15 from ~45 % to 0-5 % and adds ~0.199 m of mean error.  It is
used here only because a large, already-verified displacement is the cleanest way to
ask whether the evaluator can see a real effect at all, and whether a zero-versus-zero
replicate stays inside the pre-registered minimum meaningful gain (MEIG).

EXP-008 could not answer the floor question: its ``zero_a`` and ``zero_b`` shared a
seed, so their difference was exactly zero -- a determinism check, not a noise estimate.
This tool therefore keeps the two statistics separate: paired inference (same seed) for
the positive control, independent-sample inference (offset seed) for the floor.

Modes: ``smoke`` (20 episodes, wiring), ``seed`` (the 3-condition triple for one dev
seed), ``aggregate`` (deterministic recompute over the seed dirs -> floors, MEIG
judgement, hard gates, branch).  Nothing here trains or loads a policy.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import platform
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/agibot_tennis_lab/agibot_tennis_lab"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from center_residual_baseline import (  # noqa: E402
    FROZEN_REFERENCE_PATH,
    RESIDUAL_SCALE,
    _summarize_episodes,
    evaluate_policy,
)
from eval_center_residual_authority import (  # noqa: E402
    PAIR_ATOL,
    Tee,
    audit_pairing,
    ci_excludes_zero,
    paired_summary,
    sha256,
)
from screen_center_residual_timing import (  # noqa: E402
    WINDOWS,
    _coverage_or_raise,
    build_timing_cfg,
    constant_policy,
    safety_pass,
)
from mujoco_envs.adapters import RIGHT_ARM_JOINT_NAMES  # noqa: E402

CONTRACT_ID = "EXP-20261118-009"
ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = ROOT / "artifacts/drop_serve/ppo_center/evaluator_calibration"
CONTRACT_PATH = ROOT / (
    "docs/research_agent/contracts/EXP-20261118-009-center-ppo-evaluator-calibration.md"
)

CONDITIONS = ("zero_a", "zero_b", "positive_late")
DEV_SEEDS = (64101, 64102, 64103)
INDEPENDENT_SEED_OFFSET = 100  # zero_b only; declared, frozen, never data-driven
HELD_OUT_SEEDS = (65001, 65002, 65003)  # reserved for the formal PPO evaluation
EPISODES_PER_CONDITION = 100
SMOKE_EPISODES = {"zero_a": 5, "zero_b": 5, "positive_late": 10}

# Pre-registered in contract 009 section 7 and frozen before any new sample was taken.
MEIG_HIT15 = 0.05      # +5.0 percentage points, absolute rate difference
MEIG_MEAN_ERROR_M = 0.020

SAFETY = {
    "contact_rate": (">=", 0.95),
    "legal_serve_rate": (">=", 0.90),
    "net_contact_rate": ("<=", 0.05),  # frozen here; 8 % was never approved
}

POSITIVE_CONTROL = {
    "label": "j2_m100__late_gate",
    "joint_index": 2,
    "action": -1.00,
    "window": "late_gate",
}
POSITIVE_RAD = POSITIVE_CONTROL["action"] * RESIDUAL_SCALE

MAX_STEPS_PER_EPISODE = 200
BOOTSTRAP_BASE = 8000
RESAMPLES = 10000

# Written by the corrected env (EXP-009 instrument change).  Reading the retired names
# instead would silently return zero, so the tool checks for these keys explicitly.
STEP_DIAGNOSTIC_KEY = "ctrl_minus_current_clamped_reference_max_abs_rad"
EPISODE_DIAGNOSTIC_KEY = "residual_ctrl_minus_reference_outside_authorized_max_rad"
LEAK_KEY = "residual_cmd_outside_authorized_max_rad"


def check_seed_allowed(seed: int, label: str) -> None:
    if seed in HELD_OUT_SEEDS:
        raise RuntimeError(
            f"seed {seed} ({label}) is reserved held-out for the formal PPO evaluation"
        )
    allowed = set(DEV_SEEDS) | {s + INDEPENDENT_SEED_OFFSET for s in DEV_SEEDS}
    if seed not in allowed:
        raise RuntimeError(
            f"seed {seed} ({label}) is not in the frozen EXP-009 set {sorted(allowed)}"
        )


def config_for(label: str):
    if label in ("zero_a", "zero_b"):
        return build_timing_cfg("full_gate"), None
    if label == "positive_late":
        return (
            build_timing_cfg(POSITIVE_CONTROL["window"]),
            constant_policy(POSITIVE_CONTROL["joint_index"], POSITIVE_CONTROL["action"]),
        )
    raise KeyError(f"{label!r} is not a frozen EXP-009 condition")


def seed_for(label: str, dev_seed: int) -> int:
    return dev_seed + INDEPENDENT_SEED_OFFSET if label == "zero_b" else dev_seed


def run_condition(label: str, dev_seed: int, episodes: int) -> list[dict]:
    """Roll one frozen condition and refuse records the protocol cannot interpret."""
    cfg, policy = config_for(label)
    seed = seed_for(label, dev_seed)
    check_seed_allowed(seed, label)
    _, records = evaluate_policy(
        cfg,
        episodes,
        policy=policy,
        max_steps=max(400, episodes * MAX_STEPS_PER_EPISODE),
        seed=seed,
        return_episodes=True,
    )
    if len(records) != episodes:
        raise RuntimeError(f"{label}: {len(records)}/{episodes} complete episodes")
    for index, ep in enumerate(records):
        if LEAK_KEY not in ep or EPISODE_DIAGNOSTIC_KEY not in ep:
            raise RuntimeError(
                f"{label}[{index}] missing the corrected residual keys; the environment "
                "predates the EXP-009 instrument change"
            )
    leak = max(float(ep[LEAK_KEY]) for ep in records)
    if leak != 0.0:
        raise RuntimeError(f"{label}: residual commanded outside the authorized window ({leak:.3e} rad)")
    used = [
        max(
            (float(row["residual_cmd_max_abs_rad"]) for row in ep["residual_authorized_steps"]),
            default=0.0,
        )
        for ep in records
    ]
    expected = abs(POSITIVE_RAD) if label == "positive_late" else 0.0
    if min(used) < expected - 1e-9 or max(used) > expected + 1e-9:
        raise RuntimeError(
            f"{label}: authorized budget {min(used):.6f}-{max(used):.6f} rad does not "
            f"match the frozen {expected:.6f} rad"
        )
    print(
        f"{label:<14s} seed={seed} ep={episodes} leak=0.000e+00 "
        f"legal={_summarize_episodes(records)['legal_serve_rate']:.3f} "
        f"net={_summarize_episodes(records)['net_contact_rate']:.3f} "
        f"hit15={_summarize_episodes(records)['hit_15cm_rate']:.3f} "
        f"mean={_summarize_episodes(records)['mean_error']}",
        flush=True,
    )
    return records


def run_triple(dev_seed: int, episodes: dict[str, int] | int) -> dict[str, list[dict]]:
    per = (
        {label: episodes for label in CONDITIONS}
        if isinstance(episodes, int)
        else episodes
    )
    raw: dict[str, list[dict]] = {}
    for label in CONDITIONS:
        if per[label]:
            raw[label] = run_condition(label, dev_seed, per[label])
    return raw


def _hits(records: list[dict]) -> np.ndarray:
    """Per-episode Hit@15 over *all* complete episodes; a miss is a zero, not a gap."""
    out = []
    for ep in records:
        error = ep.get("landing_error")
        out.append(float(error is not None and np.isfinite(float(error)) and float(error) < 0.15))
    return np.asarray(out, dtype=np.float64)


def _errors(records: list[dict]) -> np.ndarray:
    out = []
    for ep in records:
        error = ep.get("landing_error")
        if error is not None and np.isfinite(float(error)):
            out.append(float(error))
    return np.asarray(out, dtype=np.float64)


def independent_diff_ci(reference: np.ndarray, replicate: np.ndarray, bootstrap_seed: int) -> dict:
    """Difference of two independent sample means with a bootstrap CI on the difference.

    Paired inference is invalid here: the two arms come from different episode streams,
    so there is nothing to pair.  Resampling each arm separately and differencing the
    resampled means keeps the CI honest about both sources of spread.
    """
    reference = np.asarray(reference, dtype=np.float64)
    replicate = np.asarray(replicate, dtype=np.float64)
    if reference.size == 0 or replicate.size == 0:
        raise RuntimeError("cannot compare empty samples")
    rng = np.random.default_rng(bootstrap_seed)
    first = np.empty(RESAMPLES)
    second = np.empty(RESAMPLES)
    for start in range(0, RESAMPLES, 1000):
        stop = min(start + 1000, RESAMPLES)
        first[start:stop] = reference[
            rng.integers(0, reference.size, size=(stop - start, reference.size))
        ].mean(axis=1)
        second[start:stop] = replicate[
            rng.integers(0, replicate.size, size=(stop - start, replicate.size))
        ].mean(axis=1)
    diff = second - first
    low, high = np.percentile(diff, [2.5, 97.5])
    return {
        "reference_mean": float(reference.mean()),
        "replicate_mean": float(replicate.mean()),
        "diff": float(replicate.mean() - reference.mean()),
        "ci95": [float(low), float(high)],
        "half_width": float((high - low) / 2.0),
        "n_reference": int(reference.size),
        "n_replicate": int(replicate.size),
    }


def condition_row(records: list[dict], label: str, dev_seed: int | None) -> dict:
    metrics = _summarize_episodes(records)
    row = {
        "condition": label,
        "dev_seed": dev_seed,
        "sim_seed": seed_for(label, dev_seed) if dev_seed is not None else None,
        "episodes": len(records),
        "residual_cmd_outside_authorized_max_rad": max(float(ep[LEAK_KEY]) for ep in records),
        "control_path_diagnostic_max_rad": max(
            float(ep[EPISODE_DIAGNOSTIC_KEY]) for ep in records
        ),
        "authorized_steps_total": sum(len(ep["residual_authorized_steps"]) for ep in records),
        "safe": safety_pass(metrics),
    }
    row.update({k: v for k, v in metrics.items() if k not in ("gates", "accepted")})
    return row


def independent_halfwidth(n_per_arm: int, p: float) -> float:
    """95% half-width of a difference of two independent rates, per arm ``n_per_arm``.

    The two arms each contribute ``p(1-p)/n``, hence the factor 2.  Only the normal
    approximation is claimed; it is checked against the bootstrap number next to it.
    """
    if n_per_arm <= 0:
        raise ValueError(f"n_per_arm must be positive, got {n_per_arm}")
    if not 0.0 < float(p) < 1.0:
        raise ValueError(f"rate must be interior to (0, 1), got {p}")
    return float(1.96 * math.sqrt(2.0 * float(p) * (1.0 - float(p)) / float(n_per_arm)))


def required_n_per_arm(target_halfwidth: float, p: float) -> int:
    """Episodes **per arm** for a two-independent-sample CI no wider than the target."""
    if not 0.0 < float(target_halfwidth) < 1.0:
        raise ValueError(f"half-width target must be interior, got {target_halfwidth}")
    return int(
        math.ceil((1.96 ** 2) * 2.0 * float(p) * (1.0 - float(p)) / float(target_halfwidth) ** 2)
    )


def noise_floor_planning(
    rate_a: float, rate_b: float, *, episodes_per_condition: int, seed_count: int
) -> dict:
    """What the *independent* (unpaired) floor costs, computed from the measured rates.

    This block exists because the first EXP-009 report recommended "128 ep/seed" for a
    5 pp CI and that number is roughly 2x low: the formula solves for episodes **per
    arm**, and 128 per seed times 3 seeds is 384 per arm, which still leaves a ~7 pp
    half-width.  Any future agent reading this run must see the arithmetic, not the
    anecdote.
    """
    p = 0.5 * (float(rate_a) + float(rate_b))
    per_arm = required_n_per_arm(MEIG_HIT15, p)
    per_seed = int(math.ceil(per_arm / seed_count))
    sampled_per_arm = episodes_per_condition * seed_count
    twelve8_per_arm = 128 * seed_count
    return {
        "pooled_independent_rate_mean": p,
        "target_ci95_halfwidth_rate": MEIG_HIT15,
        "episodes_per_arm_required": per_arm,
        "episodes_per_seed_per_arm_required": per_seed,
        "episodes_total_both_arms_required": 2 * per_arm,
        "episodes_per_arm_as_sampled": sampled_per_arm,
        "theory_halfwidth_as_sampled": independent_halfwidth(sampled_per_arm, p),
        "bootstrap_halfwidth_as_sampled_note": "see pooled_zero_vs_zero_floor.hit_15cm_rate",
        "halfwidth_at_128_episodes_per_seed": independent_halfwidth(twelve8_per_arm, p),
        "claim_128_per_seed_reaches_5pp": bool(
            independent_halfwidth(twelve8_per_arm, p) <= MEIG_HIT15
        ),
        "claim_128_per_seed_is_insufficient_because": (
            f"128/seed x {seed_count} seeds = {twelve8_per_arm}/arm gives half-width "
            f"{independent_halfwidth(twelve8_per_arm, p) * 100:.1f} pp, not 5 pp"
        ),
        "route_note": (
            "the paired route (same seed, same episode stream, release state byte-identical) "
            "removes the toss variance from the comparison entirely; independent held-out "
            "runs stay in use only for absolute performance"
        ),
    }


def annotate_pairing(audit: dict, *, compare_outcome: bool) -> dict:
    """Make it impossible to read an uncomputed landing delta as agreement.

    ``audit_pairing`` leaves ``max_landing_delta`` and ``outcome_mismatches`` at their
    initial values when ``compare_outcome=False``, which is exactly how a zero-versus-probe
    audit ends up reporting "landings identical".  The pairing claim EXP-009 is entitled to
    is about the *release state* only; anything about landings must be measured, not
    defaulted.
    """
    annotated = dict(audit)
    annotated["outcome_comparison_skipped"] = not compare_outcome
    if compare_outcome:
        return annotated
    for key in ("max_landing_delta", "outcome_mismatches"):
        annotated[key] = None
    annotated["outcome_fields_meaning"] = (
        "max_landing_delta and outcome_mismatches were NOT computed: the arms are a zero "
        "and a non-zero residual, their landings are expected to differ.  Only "
        "max_release_delta is evidence, and it is what licenses paired inference."
    )
    return annotated


def per_seed_result(raw: dict[str, list[dict]], dev_seed: int, episodes: dict[str, int]) -> dict:
    # The corrected EXP-008 coverage semantics: a ball that never reached the far side
    # is a legal outcome, a half-recorded landing is corruption and must raise.
    coverage = {
        label: _coverage_or_raise({label: records}, [label], episodes[label])[label]
        for label, records in raw.items()
    }
    rows = {label: condition_row(raw[label], label, dev_seed) for label in raw}
    out = {
        "dev_seed": dev_seed,
        "episodes_per_condition": episodes,
        "landing_coverage": coverage,
        "conditions": rows,
    }
    if {"zero_a", "positive_late"} <= set(raw):
        if len(raw["zero_a"]) == len(raw["positive_late"]):
            out["positive_vs_zero_paired"] = paired_summary(
                raw["zero_a"], raw["positive_late"], BOOTSTRAP_BASE + 10 + dev_seed
            )
            out["positive_vs_zero_pairing"] = annotate_pairing(
                audit_pairing(raw["zero_a"], raw["positive_late"], compare_outcome=False),
                compare_outcome=False,
            )
        else:
            # Only the smoke uses unequal buckets, so there is nothing to pair there.
            out["positive_vs_zero_pairing"] = {"passed": True, "skipped": "bucket lengths differ"}
    if {"zero_a", "zero_b"} <= set(raw) and len(raw["zero_a"]) == len(raw["zero_b"]):
        out["zero_vs_zero_floor"] = {
            "hit_15cm_rate": independent_diff_ci(
                _hits(raw["zero_a"]), _hits(raw["zero_b"]), BOOTSTRAP_BASE + 100 + dev_seed
            ),
            "mean_error_m": independent_diff_ci(
                _errors(raw["zero_a"]), _errors(raw["zero_b"]), BOOTSTRAP_BASE + 200 + dev_seed
            ),
        }
    return out


def rank_conditions(rows: list[dict]) -> list[str]:
    """Contract 009 section 7: safety gates first, then Hit@15, mean error, P90.

    Ties (identical to the printed precision) prefer the smaller residual budget and
    then the earlier insertion, so the ordering is a pure function of the input.
    """
    def key(item: tuple[int, dict]):
        order, row = item
        return (
            0 if row.get("safe") else 1,
            -float(row.get("hit_15cm_rate") or 0.0),
            float(row.get("mean_error")) if row.get("mean_error") is not None else float("inf"),
            float(row.get("p90_error")) if row.get("p90_error") is not None else float("inf"),
            float(row.get("residual_budget_rad") or 0.0),
            order,
        )

    return [row["condition"] for _, row in sorted(enumerate(rows), key=key)]


def _pooled_records(seed_dirs: dict[int, dict[str, list[dict]]], label: str) -> list[dict]:
    out: list[dict] = []
    for dev_seed in sorted(seed_dirs):
        out.extend(seed_dirs[dev_seed][label])
    return out


def aggregate(
    seed_dirs: dict[int, dict[str, list[dict]]],
    episodes: int,
    manifests: dict[int, dict],
) -> dict:
    """Deterministic summary from raw episodes; runs no simulation."""
    per_seed = {
        str(seed): per_seed_result(raw, seed, {label: episodes for label in raw})
        for seed, raw in sorted(seed_dirs.items())
    }
    rows = []
    for seed, raw in sorted(seed_dirs.items()):
        for label, records in raw.items():
            rows.append(condition_row(records, label, seed))
    pooled_rows = {}
    for label in CONDITIONS:
        records = _pooled_records(seed_dirs, label)
        if records:
            pooled_rows[label] = condition_row(records, label, None)

    positive_paired = paired_summary(
        _pooled_records(seed_dirs, "zero_a"),
        _pooled_records(seed_dirs, "positive_late"),
        BOOTSTRAP_BASE + 500,
    )
    floor_pooled = {
        "hit_15cm_rate": independent_diff_ci(
            _hits(_pooled_records(seed_dirs, "zero_a")),
            _hits(_pooled_records(seed_dirs, "zero_b")),
            BOOTSTRAP_BASE + 600,
        ),
        "mean_error_m": independent_diff_ci(
            _errors(_pooled_records(seed_dirs, "zero_a")),
            _errors(_pooled_records(seed_dirs, "zero_b")),
            BOOTSTRAP_BASE + 700,
        ),
    }
    floor_by_seed = {
        seed: per_seed[str(seed)]["zero_vs_zero_floor"] for seed in sorted(seed_dirs)
    }
    floor_hit15 = max(abs(f["hit_15cm_rate"]["diff"]) for f in floor_by_seed.values())
    floor_mean = max(abs(f["mean_error_m"]["diff"]) for f in floor_by_seed.values())

    mean_xy = positive_paired["delta_landing_xy_mean_m"]
    axis = 0 if abs(mean_xy[0]) >= abs(mean_xy[1]) else 1
    axis_ci = (
        positive_paired["delta_x_mean_ci95_m"] if axis == 0
        else positive_paired["delta_y_mean_ci95_m"]
    )
    signs = []
    detected_seeds = 0
    for seed in sorted(seed_dirs):
        paired = per_seed[str(seed)].get("positive_vs_zero_paired")
        if paired is None:
            continue
        m = paired["delta_landing_xy_mean_m"]
        a = 0 if abs(m[0]) >= abs(m[1]) else 1
        ci = paired["delta_x_mean_ci95_m"] if a == 0 else paired["delta_y_mean_ci95_m"]
        signs.append(float(np.sign(m[a])))
        detected_seeds += int(ci_excludes_zero(ci))
    direction_consistent = bool(signs) and len(set(signs)) == 1
    pairing_passed = all(
        per_seed[str(seed)]["positive_vs_zero_pairing"]["passed"]
        for seed in sorted(seed_dirs)
        if "positive_vs_zero_pairing" in per_seed[str(seed)]
    )
    positive_safe_every_seed = all(
        per_seed[str(seed)]["conditions"]["positive_late"]["safe"]
        for seed in sorted(seed_dirs)
        if "positive_late" in per_seed[str(seed)]["conditions"]
    )

    coverage_ok = all(
        len(raw.get(label, [])) == episodes
        for raw in seed_dirs.values()
        for label in CONDITIONS
    ) and len(seed_dirs) == len(DEV_SEEDS)
    leak_zero = all(
        row["residual_cmd_outside_authorized_max_rad"] == 0.0 for row in rows
    )
    denominators_ok = all(
        abs(
            row["hit_15cm_rate"]
            - float(np.count_nonzero(_hits(
                [e for e in _pooled_records(seed_dirs, row["condition"])]
            ))) / row["episodes"]
        ) < 1e-12
        for row in pooled_rows.values()
    )
    zero_vs_zero_covers_zero = all(
        not ci_excludes_zero(floor_pooled[key]["ci95"]) for key in floor_pooled
    )
    positive_detected = bool(
        ci_excludes_zero(axis_ci)
        and direction_consistent
        and detected_seeds >= 2
    )
    floor_below_meig = bool(floor_hit15 < MEIG_HIT15 and floor_mean < MEIG_MEAN_ERROR_M)

    ranking_input = [
        {**row, "residual_budget_rad": abs(POSITIVE_RAD) if row["condition"] == "positive_late" else 0.0}
        for row in pooled_rows.values()
    ]
    ranking = rank_conditions(ranking_input)
    ranking_repeated = rank_conditions([dict(row) for row in ranking_input])

    env_hashes = {
        m["input_sha256"].get(
            "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py"
        )
        for m in manifests.values()
    }
    manifest_complete = bool(
        sorted(manifests) == sorted(seed_dirs)
        and len(env_hashes) == 1 and all(env_hashes)
        and all(
            m.get("status") == "complete"
            and m.get("git_available") is False
            and m.get("contract") == CONTRACT_ID
            and m.get("command")
            and len(m.get("input_sha256", {})) >= 8
            for m in manifests.values()
        )
    )

    gates = {
        "1_coverage_3x3x100": bool(coverage_ok),
        "2_commanded_residual_exactly_zero": bool(leak_zero),
        "3_positive_control_safe_every_seed": bool(positive_safe_every_seed),
        "4_zero_vs_zero_covers_zero": bool(zero_vs_zero_covers_zero),
        "5_positive_control_detected": bool(positive_detected),
        "6_floor_below_meig": bool(floor_below_meig),
        "7_ranking_deterministic": bool(ranking == ranking_repeated),
        "8_manifest_complete": bool(manifest_complete),
        "9_hit_at_k_denominator_is_all_episodes": bool(denominators_ok),
    }
    protocol_gates = ("1_coverage_3x3x100", "2_commanded_residual_exactly_zero",
                      "8_manifest_complete", "9_hit_at_k_denominator_is_all_episodes")
    protocol_invalid = any(not gates[name] for name in protocol_gates)
    if protocol_invalid:
        branch = "protocol_invalid"
    elif not pairing_passed:
        branch = "pairing_invalid"
    elif not positive_detected:
        branch = "positive_control_not_detected"
    elif not floor_below_meig:
        branch = "too_noisy"
    else:
        branch = "evaluator_valid"
    return {
        "contract": CONTRACT_ID,
        "episodes_per_condition": episodes,
        "dev_seeds": [int(s) for s in sorted(seed_dirs)],
        "condition_count": len(CONDITIONS),
        "raw_episode_count": sum(len(r) for raw in seed_dirs.values() for r in raw.values()),
        "protocol_frozen": {
            "meig_hit_15cm_rate": MEIG_HIT15,
            "meig_mean_error_m": MEIG_MEAN_ERROR_M,
            "safety_gates": {k: list(v) for k, v in SAFETY.items()},
            "pair_atol": PAIR_ATOL,
            "bootstrap_base": BOOTSTRAP_BASE,
            "resample_count": RESAMPLES,
            "independent_seed_offset": INDEPENDENT_SEED_OFFSET,
            "positive_control": {
                **POSITIVE_CONTROL,
                "joint_name": RIGHT_ARM_JOINT_NAMES[POSITIVE_CONTROL["joint_index"]],
                "residual_rad": POSITIVE_RAD,
                "phase_window": list(WINDOWS[POSITIVE_CONTROL["window"]]),
            },
            "held_out_seeds_untouched": list(HELD_OUT_SEEDS),
        },
        "per_seed": per_seed,
        "pooled_conditions": pooled_rows,
        "pooled_positive_vs_zero_paired": positive_paired,
        "pooled_positive_primary_axis": {"axis": int(axis), "ci95_m": axis_ci},
        "pooled_zero_vs_zero_floor": floor_pooled,
        "floor_by_seed": floor_by_seed,
        "floor_summary": {
            "hit_15cm_rate_max_abs_diff": float(floor_hit15),
            "mean_error_max_abs_diff_m": float(floor_mean),
            "meig_hit_15cm_rate": MEIG_HIT15,
            "meig_mean_error_m": MEIG_MEAN_ERROR_M,
            "floor_below_meig": bool(floor_below_meig),
        },
        "noise_floor_planning": noise_floor_planning(
            pooled_rows["zero_a"]["hit_15cm_rate"],
            pooled_rows["zero_b"]["hit_15cm_rate"],
            episodes_per_condition=episodes,
            seed_count=len(seed_dirs),
        ),
        "positive_control_detection": {
            "detected_seed_count": int(detected_seeds),
            "seed_count": int(len(signs)),
            "direction_consistent": bool(direction_consistent),
            "primary_axis_signs": signs,
            "pooled_ci_excludes_zero": bool(ci_excludes_zero(axis_ci)),
        },
        "pairing": {
            "passed": bool(pairing_passed),
            "per_seed": {
                str(seed): per_seed[str(seed)].get("positive_vs_zero_pairing")
                for seed in sorted(seed_dirs)
            },
        },
        "checkpoint_ranking": {
            "rule": "safe -> pooled Hit@15 -> pooled mean error -> pooled P90 -> smaller residual -> earlier",
            "order": ranking,
            "recompute_identical": bool(ranking == ranking_repeated),
        },
        "hard_gates": gates,
        "protocol_invalid": bool(protocol_invalid),
        "decision": {"branch": branch},
    }


def smoke(episodes: dict[str, int], dev_seed: int) -> dict:
    raw = run_triple(dev_seed, episodes)
    result = per_seed_result(raw, dev_seed, episodes)
    problems = []
    for label, records in raw.items():
        for index, ep in enumerate(records):
            if EPISODE_DIAGNOSTIC_KEY not in ep or LEAK_KEY not in ep:
                problems.append(f"{label}[{index}] missing corrected residual keys")
            for row in ep["residual_authorized_steps"]:
                if STEP_DIAGNOSTIC_KEY not in row:
                    problems.append(f"{label}[{index}] step log missing the corrected key")
    if result["conditions"]["positive_late"]["authorized_steps_total"] == 0:
        problems.append("positive control authorised no step")
    return {"dev_seed": dev_seed, "episodes": episodes, "passed": not problems,
            "problems": problems, "per_seed": result}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=("smoke", "seed", "aggregate"))
    ap.add_argument("--seed", type=int, default=None, help="dev seed, one of 64101-64103")
    ap.add_argument("--episodes", type=int, default=EPISODES_PER_CONDITION)
    ap.add_argument("--seed-roots", default=None,
                    help="aggregate: comma-separated seed run dirs")
    ap.add_argument("--run-root", default=None)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()

    if args.mode in ("smoke", "seed") and args.seed is None:
        raise SystemExit(f"--mode {args.mode} requires --seed")
    if args.mode == "seed":
        check_seed_allowed(args.seed, "dev seed")
    if args.mode == "aggregate" and not args.seed_roots:
        raise SystemExit("--mode aggregate requires --seed-roots")

    run_id = args.run_id or dt.datetime.now().strftime(
        "%Y%m%d-%H%M_EXP-20261118-009_" + args.mode
    )
    root = Path(args.run_root) if args.run_root else RUN_ROOT / run_id
    run_dir = root / f"seed{args.seed}" if args.mode in ("smoke", "seed") else root
    if run_dir.exists():
        raise SystemExit(f"refusing to overwrite {run_dir}")
    run_dir.mkdir(parents=True)
    log_file = (run_dir / "run.log").open("w", buffering=1)
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    cfg_probe = build_timing_cfg("full_gate")
    input_files = [
        Path(__file__).resolve(),
        ROOT / "scripts/mujoco_rl/center_residual_baseline.py",
        ROOT / "scripts/mujoco_rl/eval_center_residual_authority.py",
        ROOT / "scripts/mujoco_rl/screen_center_residual_timing.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/adapters.py",
        ROOT / "tests/test_residual_log_semantics.py",
        FROZEN_REFERENCE_PATH,
        ROOT / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_physical_grasp_scene.xml",
        CONTRACT_PATH,
    ]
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
        "versions": {"numpy": np.__version__, "torch": torch.__version__, "mujoco": mujoco.__version__},
        "protocol": {
            "dev_seed": args.seed,
            "conditions": list(CONDITIONS),
            "episodes_per_condition": args.episodes,
            "num_envs": 1,
            "independent_seed_offset": INDEPENDENT_SEED_OFFSET,
            "held_out_seeds_untouched": list(HELD_OUT_SEEDS),
            "meig": {"hit_15cm_rate": MEIG_HIT15, "mean_error_m": MEIG_MEAN_ERROR_M},
            "safety_gates": {k: list(v) for k, v in SAFETY.items()},
            "positive_control": {
                **POSITIVE_CONTROL,
                "joint_name": RIGHT_ARM_JOINT_NAMES[POSITIVE_CONTROL["joint_index"]],
                "residual_rad": POSITIVE_RAD,
            },
            "pair_atol": PAIR_ATOL,
            "bootstrap_base": BOOTSTRAP_BASE,
            "residual_scale": cfg_probe.residual_scale,
            "clip_residual": cfg_probe.clip_residual,
            "residual_gating": cfg_probe.residual_gating,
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
        if args.mode == "smoke":
            result = {"smoke": smoke(SMOKE_EPISODES, args.seed)}
            if not result["smoke"]["passed"]:
                raise RuntimeError(f"smoke failed: {result['smoke']['problems']}")
        elif args.mode == "seed":
            raw = run_triple(args.seed, args.episodes)
            result = {"seed_summary": per_seed_result(raw, args.seed,
                                                      {l: args.episodes for l in raw})}
        else:
            seed_dirs: dict[int, dict[str, list[dict]]] = {}
            manifests: dict[int, dict] = {}
            for text in args.seed_roots.split(","):
                directory = Path(text).resolve()
                payload = json.loads((directory / "episodes.json").read_text())
                if set(payload) != set(CONDITIONS):
                    raise RuntimeError(f"{directory} holds {sorted(payload)}, expected {list(CONDITIONS)}")
                seed_manifest = json.loads((directory / "manifest.json").read_text())
                dev_seed = int(seed_manifest["protocol"]["dev_seed"])
                seed_dirs[dev_seed] = payload
                manifests[dev_seed] = seed_manifest
                result_seed = json.loads((directory / "metrics.json").read_text())
                if result_seed["seed_summary"]["landing_coverage"].keys() != payload.keys():
                    raise RuntimeError(f"{directory}: metrics do not cover every sampled condition")
            if sorted(seed_dirs) != list(DEV_SEEDS):
                raise RuntimeError(f"aggregate needs dev seeds {list(DEV_SEEDS)}, got {sorted(seed_dirs)}")
            result = {"aggregate": aggregate(seed_dirs, args.episodes, manifests)}
            result["aggregate"]["seed_run_dirs"] = {
                str(seed): str(Path(t).resolve()) for seed, t in zip(sorted(seed_dirs), args.seed_roots.split(","))
            }
            print(json.dumps(result["aggregate"]["hard_gates"], indent=2), flush=True)
            print(json.dumps(result["aggregate"]["decision"], indent=2), flush=True)
            if result["aggregate"]["protocol_invalid"]:
                raise RuntimeError("protocol_invalid: see hard_gates")
        if raw:
            (run_dir / "episodes.json").write_text(json.dumps(raw, indent=2) + "\n")
        (run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        if args.mode == "seed":
            counts = {
                "condition_count": len(raw),
                "raw_episode_count": sum(len(v) for v in raw.values()),
            }
        elif args.mode == "smoke":
            counts = {
                "condition_count": len(result["smoke"]["per_seed"]["conditions"]),
                "raw_episode_count": sum(result["smoke"]["episodes"].values()),
            }
        else:
            counts = {
                "condition_count": result["aggregate"]["condition_count"],
                "raw_episode_count": result["aggregate"]["raw_episode_count"],
                "simulated": False,
                "seed_run_dirs": sorted(result["aggregate"]["seed_run_dirs"]),
            }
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
        raise


if __name__ == "__main__":
    raise SystemExit(main())
