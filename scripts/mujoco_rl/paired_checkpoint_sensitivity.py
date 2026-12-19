"""EXP-20261118-009-R1: can the *paired* estimator resolve near-zero policy differences?

EXP-009 showed the independent-sample floor at 100 ep/seed is 12 pp on Hit@15, i.e. wider
than the pre-registered MEIG, and that buying the same precision unpaired costs 768
episodes **per arm**.  This contract tests the alternative the user chose instead:
compare arms **pair by pair on the same seed and the same episode index stream**.  The
legality of that comparison rests on one measured fact -- a post-release residual cannot
change the release state, so episode *i* of arm X and episode *i* of arm Y share every
degree of freedom up to the ball leaving the hand.

Four conditions, all on the same dev seed, rolled sequentially inside one process:

* ``zero_a`` -- the reference arm, zero residual command;
* ``zero_c`` -- the identical zero config a second time in the same process (paired null);
* ``near_a`` -- ``j2_m025__full_gate``  = -0.00375 rad on `right_shoulder_yaw_joint`;
* ``near_b`` -- ``j1_m050__full_gate``  = -0.00750 rad on `right_shoulder_roll_joint`.

The two probes are frozen by the user's ruling; nothing here searches joints, amplitudes
or windows.  Modes: ``smoke`` (40 ep, wiring), ``determinism`` (10 ep zero in a fresh
process, compared with the EXP-009 archive), ``seed`` (the 4-condition quad for one dev
seed), ``aggregate`` (deterministic recompute -> gates 1-11, branch).  Nothing trains.

Branch names are pre-registered in contract §9 and only these strings may be emitted, so
that "the evaluator is blind" can never be written down unless gate 6 actually failed.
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

from calibrate_center_evaluator import (  # noqa: E402
    EPISODE_DIAGNOSTIC_KEY,
    LEAK_KEY,
    STEP_DIAGNOSTIC_KEY,
    annotate_pairing,
    independent_diff_ci,
    required_n_per_arm,
)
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
    sha256,
)
from screen_center_residual_timing import (  # noqa: E402
    SAFETY,
    _coverage_or_raise,
    build_timing_cfg,
    constant_policy,
    safety_pass,
)
from mujoco_envs.adapters import RIGHT_ARM_JOINT_NAMES  # noqa: E402

CONTRACT_ID = "EXP-20261118-009-R1"
ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = ROOT / "artifacts/drop_serve/ppo_center/paired_sensitivity"
CONTRACT_PATH = ROOT / (
    "docs/research_agent/contracts/EXP-20261118-009-R1-paired-checkpoint-selection.md"
)
EXP009_FORMAL_ROOT = ROOT / (
    "artifacts/drop_serve/ppo_center/evaluator_calibration/"
    "20261118-1910_EXP-20261118-009_formal"
)

CONDITIONS = ("zero_a", "zero_c", "near_a", "near_b")
NEAR_ARMS = ("near_a", "near_b")
DEV_SEEDS = (64101, 64102, 64103)
HELD_OUT_SEEDS = (65001, 65002, 65003)
EPISODES_PER_CONDITION = 100
SMOKE_EPISODES = {label: 10 for label in CONDITIONS}          # 40 episodes
DETERMINISM_EPISODES = 10                                     # 3 x 10 = 30 episodes
DECLARED_EPISODE_TOTAL = len(CONDITIONS) * len(DEV_SEEDS) * EPISODES_PER_CONDITION

MEIG_HIT15 = 0.05
MEIG_MEAN_ERROR_M = 0.020
HALF_MEIG_HIT15 = MEIG_HIT15 / 2.0            # gate 6: 0.025
HALF_MEIG_MEAN_ERROR_M = MEIG_MEAN_ERROR_M / 2.0  # gate 6: 0.0100
COVERAGE_MIN = 0.95                           # gate 11
INDEPENDENT_RATIO_MAX = 0.5                   # gate 7
MIN_CONSISTENT_SEEDS = 2                      # gate 5

# Frozen by the user's 2026-11-18 ruling.  Joint names verified against both
# RIGHT_ARM_JOINT_NAMES and the EXP-005 archive's own ``joint_name`` field.
PROBES = {
    "near_a": {"label": "j2_m025__full_gate", "joint_index": 2, "action": -0.25},
    "near_b": {"label": "j1_m050__full_gate", "joint_index": 1, "action": -0.50},
}
PROBE_RAD = {name: entry["action"] * RESIDUAL_SCALE for name, entry in PROBES.items()}

# Safety thresholds are imported, not restated, so this run cannot quietly disagree with
# the frozen protocol that ``safety_pass`` enforces.

# EXP-009's measured independent-sample floor, quoted only as a diagnostic reference so the
# reader can place this run; gate 7 is computed from this run's own data.
EXP009_INDEPENDENT_HALF_WIDTH = {"hit_15cm_rate": 0.07995262597313486, "mean_error_m": 0.019906515344405212}

MAX_STEPS_PER_EPISODE = 200
BOOTSTRAP_BASE = 8000
RESAMPLES = 10000
POOL_SEED = BOOTSTRAP_BASE + 900


def check_seed_allowed(seed: int, label: str) -> None:
    """R1 has no replicate arm: every condition runs on the dev seed itself."""
    if seed in HELD_OUT_SEEDS:
        raise RuntimeError(f"seed {seed} ({label}) is reserved held-out for the formal PPO evaluation")
    if seed not in DEV_SEEDS:
        raise RuntimeError(f"seed {seed} ({label}) is not in the frozen EXP-009-R1 dev set {list(DEV_SEEDS)}")


def config_for(label: str):
    """Every R1 condition shares the ``full_gate`` config; only the policy differs."""
    if label in ("zero_a", "zero_c"):
        return build_timing_cfg("full_gate"), None
    if label in PROBES:
        probe = PROBES[label]
        return build_timing_cfg("full_gate"), constant_policy(probe["joint_index"], probe["action"])
    raise KeyError(f"{label!r} is not a frozen EXP-009-R1 condition")


def seed_for(label: str, dev_seed: int) -> int:
    check_seed_allowed(dev_seed, label)
    return dev_seed


def authorized_budget_rad(label: str) -> float:
    if label in PROBES:
        return abs(PROBE_RAD[label])
    if label in ("zero_a", "zero_c"):
        return 0.0
    raise KeyError(f"{label!r} is not a frozen EXP-009-R1 condition")


def run_condition(label: str, dev_seed: int, episodes: int) -> list[dict]:
    """Roll one frozen condition and refuse records the protocol cannot interpret."""
    cfg, policy = config_for(label)
    seed = seed_for(label, dev_seed)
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
    expected = authorized_budget_rad(label)
    if min(used) < expected - 1e-9 or max(used) > expected + 1e-9:
        raise RuntimeError(
            f"{label}: authorized budget {min(used):.6f}-{max(used):.6f} rad does not match "
            f"the frozen {expected:.6f} rad"
        )
    metrics = _summarize_episodes(records)
    print(
        f"{label:<8s} seed={seed} ep={episodes} leak=0.000e+00 "
        f"legal={metrics['legal_serve_rate']:.3f} net={metrics['net_contact_rate']:.3f} "
        f"hit15={metrics['hit_15cm_rate']:.3f} mean={metrics['mean_error']}",
        flush=True,
    )
    return records


def run_quad(dev_seed: int, episodes: dict[str, int] | int) -> dict[str, list[dict]]:
    """All arms of one seed inside one process, so the episode index stream is shared."""
    per = {label: episodes for label in CONDITIONS} if isinstance(episodes, int) else episodes
    raw: dict[str, list[dict]] = {}
    for label in CONDITIONS:
        if per[label]:
            raw[label] = run_condition(label, dev_seed, per[label])
    return raw


def hits(records: list[dict]) -> np.ndarray:
    """Per-episode Hit@15 over *all* complete episodes; a miss is a zero, not a gap."""
    out = []
    for ep in records:
        error = ep.get("landing_error")
        out.append(float(error is not None and np.isfinite(float(error)) and float(error) < 0.15))
    return np.asarray(out, dtype=np.float64)


def paired_hit_ci(reference: list[dict], candidate: list[dict], bootstrap_seed: int) -> dict:
    """Paired bootstrap on the per-episode hit indicator (denominator = every episode)."""
    ref, cand = hits(reference), hits(candidate)
    if ref.size != cand.size:
        raise RuntimeError(f"pair length mismatch: {ref.size} != {cand.size}")
    if ref.size == 0:
        return _no_pairs(0.0, 0, "rate")
    return _paired_bootstrap(ref, cand, bootstrap_seed, unit="rate")


def _no_pairs(coverage: float, dropped: int, unit: str) -> dict:
    """A contrast with nothing to difference.

    Every key a downstream gate reads is present and *None* rather than a comfortable zero:
    an unmeasurable half width must never look like a passing one.  The coverage gate (11)
    is what turns this state into ``protocol_invalid``.
    """
    return {
        "reference_mean": None,
        "candidate_mean": None,
        "diff": None,
        "ci95": None,
        "half_width": None,
        "ci_excludes_zero": False,
        "delta_sd": None,
        "n_pairs": 0,
        "valid_pair_coverage": coverage,
        "dropped_pairs": dropped,
        "unit": unit,
        "estimator": "paired_bootstrap",
        "note": "no pair had a finite landing error in both arms",
    }


def paired_error_ci(reference: list[dict], candidate: list[dict], bootstrap_seed: int) -> dict:
    """Paired bootstrap on the error difference, restricted to pairs that both landed.

    The coverage of that restriction is gate 11, so it is returned with the interval
    instead of being reported elsewhere; a low coverage silently shrinking the CI is the
    survivorship failure this contract exists to avoid.
    """
    ref, cand = [], []
    for a, b in zip(reference, candidate):
        ea, eb = a.get("landing_error"), b.get("landing_error")
        if ea is None or eb is None:
            continue
        if not (np.isfinite(float(ea)) and np.isfinite(float(eb))):
            continue
        ref.append(float(ea))
        cand.append(float(eb))
    pairs = len(ref)
    coverage = float(pairs / len(reference)) if reference else 0.0
    if pairs == 0:
        return _no_pairs(coverage, len(reference), "m")
    result = _paired_bootstrap(
        np.asarray(ref, dtype=np.float64), np.asarray(cand, dtype=np.float64),
        bootstrap_seed, unit="m",
    )
    result["valid_pair_coverage"] = coverage
    result["dropped_pairs"] = len(reference) - pairs
    return result


def _paired_bootstrap(reference: np.ndarray, candidate: np.ndarray, bootstrap_seed: int, *, unit: str) -> dict:
    """Resample episode indices once and apply them to both arms -- that is the pairing."""
    delta = candidate - reference
    size = delta.size
    rng = np.random.default_rng(bootstrap_seed)
    means = np.empty(RESAMPLES, dtype=np.float64)
    for start in range(0, RESAMPLES, 1000):
        stop = min(start + 1000, RESAMPLES)
        means[start:stop] = delta[
            rng.integers(0, size, size=(stop - start, size))
        ].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "reference_mean": float(reference.mean()),
        "candidate_mean": float(candidate.mean()),
        "diff": float(delta.mean()),
        "ci95": [float(low), float(high)],
        "half_width": float((high - low) / 2.0),
        "ci_excludes_zero": bool(ci_excludes_zero([float(low), float(high)])),
        "delta_sd": float(delta.std(ddof=1)) if size > 1 else None,
        "n_pairs": int(size),
        "unit": unit,
        "estimator": "paired_bootstrap",
    }


def unpaired_hit_ci(reference: list[dict], candidate: list[dict], bootstrap_seed: int) -> dict:
    """The same two arms scored as if they were independent -- gate 7's denominator."""
    return independent_diff_ci(hits(reference), hits(candidate), bootstrap_seed) | {
        "estimator": "independent_bootstrap"
    }


def unpaired_error_ci(reference: list[dict], candidate: list[dict], bootstrap_seed: int) -> dict:
    def landed(arm: list[dict]) -> np.ndarray:
        return np.asarray(
            [float(e["landing_error"]) for e in arm
             if e.get("landing_error") is not None and np.isfinite(float(e["landing_error"]))],
            dtype=np.float64,
        )

    ref, cand = landed(reference), landed(candidate)
    if ref.size == 0 or cand.size == 0:
        return {"diff": None, "ci95": None, "half_width": None, "estimator": "independent_bootstrap"}
    return independent_diff_ci(ref, cand, bootstrap_seed) | {"estimator": "independent_bootstrap"}


def paired_contrast(reference: list[dict], candidate: list[dict], bootstrap_seed: int) -> dict:
    """Both estimators of the same contrast, so gate 7 is a like-for-like ratio."""
    if len(reference) != len(candidate):
        raise RuntimeError(f"pair length mismatch: {len(reference)} != {len(candidate)}")
    if not reference:
        raise RuntimeError("cannot contrast empty arms")
    paired = {
        "hit_15cm_rate": paired_hit_ci(reference, candidate, bootstrap_seed),
        "mean_error_m": paired_error_ci(reference, candidate, bootstrap_seed + 1),
    }
    unpaired = {
        "hit_15cm_rate": unpaired_hit_ci(reference, candidate, bootstrap_seed + 2),
        "mean_error_m": unpaired_error_ci(reference, candidate, bootstrap_seed + 3),
    }
    ratios = {}
    for key in paired:
        hw_p = paired[key]["half_width"]
        hw_i = unpaired[key]["half_width"]
        undefined = hw_p is None or hw_i is None or hw_i <= 0.0
        ratios[key] = {
            "paired_half_width": hw_p,
            "unpaired_half_width": hw_i,
            "ratio": None if undefined else float(hw_p / hw_i),
            "meets_half_of_unpaired": bool(
                not undefined and hw_p <= INDEPENDENT_RATIO_MAX * hw_i
            ),
            "note": (
                "ratio undefined: a half width could not be measured on both estimators"
                if undefined else ""
            ),
        }
    return {"paired": paired, "unpaired": unpaired, "variance_ratio": ratios}


def condition_row(records: list[dict], label: str, dev_seed: int | None) -> dict:
    metrics = _summarize_episodes(records)
    row = {
        "condition": label,
        "dev_seed": dev_seed,
        "sim_seed": seed_for(label, dev_seed) if dev_seed is not None else None,
        "probe": PROBES.get(label, {}).get("label"),
        "joint_name": (
            RIGHT_ARM_JOINT_NAMES[PROBES[label]["joint_index"]] if label in PROBES else None
        ),
        "residual_rad": PROBE_RAD.get(label, 0.0),
        "episodes": len(records),
        "residual_cmd_outside_authorized_max_rad": max(float(ep[LEAK_KEY]) for ep in records),
        "control_path_diagnostic_max_rad": max(float(ep[EPISODE_DIAGNOSTIC_KEY]) for ep in records),
        "authorized_steps_total": sum(len(ep["residual_authorized_steps"]) for ep in records),
        "safe": safety_pass(metrics),
    }
    row.update({k: v for k, v in metrics.items() if k not in ("gates", "accepted")})
    return row


def _release_audit(reference: list[dict], candidate: list[dict]) -> dict:
    """Release-state pairing only: outcome fields are explicitly marked not compared.

    ``audit_pairing`` raises the moment a release degree of freedom drifts past
    ``PAIR_ATOL``.  That is the right verdict for gate 2, but crashing here would throw
    away the raw episodes that were just sampled, so the failure is captured, written into
    the summary as ``passed=False`` with the auditor's own message, and turned into
    ``protocol_invalid`` by the pre-registered branch table.
    """
    try:
        audit = audit_pairing(reference, candidate, compare_outcome=False)
    except (RuntimeError, ValueError, KeyError) as exc:
        audit = {
            "pairs": min(len(reference), len(candidate)),
            "max_release_delta": None,
            "passed": False,
            "failure": repr(exc),
        }
    return annotate_pairing(audit, compare_outcome=False)


def per_seed_result(raw: dict[str, list[dict]], dev_seed: int, episodes: dict[str, int]) -> dict:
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
        "pairing_release_state": {},
        "contrasts": {},
    }
    if "zero_a" in raw:
        for label in CONDITIONS:
            if label == "zero_a" or label not in raw:
                continue
            if len(raw[label]) != len(raw["zero_a"]):
                raise RuntimeError(
                    f"seed {dev_seed}: {label} holds {len(raw[label])} episodes against "
                    f"zero_a's {len(raw['zero_a'])}; R1 forbids unequal buckets"
                )
            out["pairing_release_state"][label] = _release_audit(raw["zero_a"], raw[label])
            out["contrasts"][label] = paired_contrast(
                raw["zero_a"], raw[label], BOOTSTRAP_BASE + 10 + dev_seed
            )
    return out


def calibration_arm(pooled: dict[str, dict]) -> str:
    """Contract §5: the near arm whose pooled |Δmean error| is closest to MEIG.

    The rule reads effect sizes, never significance, so it cannot drift into a search over
    which arm happens to support the hypothesis.  Ties go to ``near_a``.  An arm with no
    valid landing pair gets the worst possible distance (it is unmeasurable, not close to
    zero) and the coverage gate decides the run.
    """
    def distance(label: str) -> float:
        diff = pooled["contrasts"][label]["paired"]["mean_error_m"]["diff"]
        return float("inf") if diff is None else abs(abs(float(diff)) - MEIG_MEAN_ERROR_M)

    return min(NEAR_ARMS, key=lambda label: (distance(label), NEAR_ARMS.index(label)))


def required_pairs_for_halfwidth(delta_sd: float, target_half_width: float) -> int:
    """Episodes/seed needed for a paired 95 % CI this narrow, from the measured spread."""
    if delta_sd <= 0.0:
        raise ValueError(f"paired delta sd must be positive, got {delta_sd}")
    if not 0.0 < float(target_half_width) < 1.0:
        raise ValueError(f"half-width target must be interior, got {target_half_width}")
    return int(math.ceil((1.96 * float(delta_sd) / float(target_half_width)) ** 2))


def sensitivity_planning(pooled: dict, arm: str, episodes_per_seed: int) -> dict:
    """How precise the paired estimator actually was, and what more episodes would buy."""
    out = {}
    for key, target in (
        ("hit_15cm_rate", HALF_MEIG_HIT15),
        ("mean_error_m", HALF_MEIG_MEAN_ERROR_M),
    ):
        block = pooled["contrasts"][arm]["paired"][key]
        sd = block["delta_sd"]
        half_width = block["half_width"]
        entry = {
            "paired_delta_sd": sd,
            "paired_half_width": half_width,
            "gate_target_half_width": target,
            "half_width_meets_target": bool(half_width is not None and half_width <= target),
            "pairs_as_sampled": block["n_pairs"],
            "episodes_per_seed_as_sampled": episodes_per_seed,
        }
        if sd and sd > 0.0:
            entry["episodes_per_seed_required_for_target"] = required_pairs_for_halfwidth(sd, target)
        if key == "hit_15cm_rate" and sd and sd > 0.0:
            entry["unpaired_episodes_per_arm_required_for_target"] = required_n_per_arm(
                target, min(max(block["reference_mean"], 1e-6), 1 - 1e-6)
            )
        out[key] = entry
    return out


def cross_run_determinism(seed_dirs: dict[int, dict[str, list[dict]]]) -> dict:
    """Compare this run's ``zero_a`` with EXP-009's archived arm, episode by episode.

    This is the check EXP-009 could not afford: same seed and same config in a *different*
    process.  It is reported next to the within-process ``zero_a`` vs ``zero_c`` null so the
    two are never conflated.
    """
    out = {"compared_seeds": [], "missing_seed_dirs": [], "max_release_delta": {},
           "max_landing_delta": None, "mismatched_episodes": 0, "compared_episodes": 0,
           "available": False}
    if not EXP009_FORMAL_ROOT.is_dir():
        out["error"] = f"EXP-009 archive not found at {EXP009_FORMAL_ROOT}"
        return out
    release_keys = ("release_position", "release_velocity")
    max_release = {key: 0.0 for key in (*release_keys, "release_time")}
    max_landing = 0.0
    for dev_seed, raw in sorted(seed_dirs.items()):
        path = EXP009_FORMAL_ROOT / f"seed{dev_seed}" / "episodes.json"
        if not path.is_file():
            out["missing_seed_dirs"].append(str(path))
            continue
        archived = json.loads(path.read_text())["zero_a"]
        pairs = min(len(archived), len(raw["zero_a"]))
        for index in range(pairs):
            a, b = archived[index], raw["zero_a"][index]
            for key in release_keys:
                delta = float(np.max(np.abs(
                    np.asarray(a[key], dtype=np.float64) - np.asarray(b[key], dtype=np.float64)
                )))
                max_release[key] = max(max_release[key], delta)
            delta_t = abs(float(a["release_time"]) - float(b["release_time"]))
            max_release["release_time"] = max(max_release["release_time"], delta_t)
            out["compared_episodes"] += 1
            xy_a, xy_b = a.get("landing_xy"), b.get("landing_xy")
            both = (
                xy_a is not None and xy_b is not None
                and np.all(np.isfinite(np.asarray(xy_a, dtype=np.float64)))
                and np.all(np.isfinite(np.asarray(xy_b, dtype=np.float64)))
            )
            if both:
                max_landing = max(max_landing, float(np.max(np.abs(np.asarray(xy_a) - np.asarray(xy_b)))))
            elif (xy_a is None) != (xy_b is None):
                out["mismatched_episodes"] += 1
        out["compared_seeds"].append(int(dev_seed))
    out["max_release_delta"] = max_release
    out["max_landing_delta"] = max_landing
    out["available"] = bool(out["compared_seeds"])
    out["bit_identical_across_processes"] = bool(
        out["available"] and max(out["max_release_delta"].values()) == 0.0
        and out["max_landing_delta"] == 0.0 and out["mismatched_episodes"] == 0
    )
    return out


GATE_NAMES = (
    "1_coverage_12_of_12_buckets_1200_episodes",
    "2_release_state_paired_identical",
    "3_commanded_residual_exactly_zero_outside_window",
    "4_paired_null_covers_zero",
    "5_calibration_arm_detected",
    "6_paired_halfwidth_below_half_meig",
    "7_paired_beats_independent_same_data",
    "8_manifest_complete",
    "9_hit_at_k_denominator_is_all_episodes",
    "10_safety_unchanged",
    "11_valid_error_pair_coverage_at_least_95pct",
)

# Contract §9 branch 1.  Gate 2 is a data-validity gate, not an inference outcome: without
# paired release state there is nothing to pair, so it belongs here and there is
# deliberately no separate branch string for it (§12.3).
PROTOCOL_GATES = (
    "1_coverage_12_of_12_buckets_1200_episodes",
    "2_release_state_paired_identical",
    "3_commanded_residual_exactly_zero_outside_window",
    "8_manifest_complete",
    "9_hit_at_k_denominator_is_all_episodes",
    "10_safety_unchanged",
    "11_valid_error_pair_coverage_at_least_95pct",
)

BRANCHES = (
    "protocol_invalid",
    "paired_null_biased",
    "paired_blind_at_meig",
    "pairing_no_variance_advantage",
    "stimulus_too_weak",
    "effects_outside_meig_band",
    "paired_protocol_valid",
)


def decision_branch(gates: dict[str, bool], band: dict) -> str:
    """Contract §9, top-down, first hit wins.

    Pre-registered names only -- in particular ``paired_blind_at_meig`` is reachable *only*
    through gate 6, so a weak stimulus can never be reported as an evaluator that is blind.
    """
    if any(not gates[name] for name in PROTOCOL_GATES):
        return "protocol_invalid"
    if not gates["4_paired_null_covers_zero"]:
        return "paired_null_biased"
    if not gates["6_paired_halfwidth_below_half_meig"]:
        return "paired_blind_at_meig"
    if not gates["7_paired_beats_independent_same_data"]:
        return "pairing_no_variance_advantage"
    if not gates["5_calibration_arm_detected"]:
        return "stimulus_too_weak"
    if band["above_two_meig"] is True:
        return "effects_outside_meig_band"
    return "paired_protocol_valid"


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
    pooled_raw = {
        label: [ep for seed in sorted(seed_dirs) for ep in seed_dirs[seed][label]]
        for label in CONDITIONS
    }
    pooled = {
        "pairs": episodes * len(seed_dirs),
        # Contract §7 pins the pooled paired bootstrap base at 8000+900 for every pooled
        # contrast; ``paired_contrast`` derives the other estimators' seeds from it.
        "contrasts": {
            label: paired_contrast(pooled_raw["zero_a"], pooled_raw[label], POOL_SEED)
            for label in NEAR_ARMS
        },
        "null_contrast": (
            paired_contrast(pooled_raw["zero_a"], pooled_raw["zero_c"], POOL_SEED)
            if len(pooled_raw["zero_a"]) == len(pooled_raw["zero_c"]) else None
        ),
    }
    rows = [row for seed in sorted(seed_dirs) for row in per_seed[str(seed)]["conditions"].values()]
    pooled_rows = {label: condition_row(pooled_raw[label], label, None) for label in CONDITIONS}
    arm = calibration_arm(pooled)

    def sign(block: dict) -> float | None:
        diff = block["diff"]
        return None if diff is None else float(np.sign(float(diff)))

    directions = {
        label: {
            metric: {
                "signs": [
                    sign(per_seed[str(seed)]["contrasts"][label]["paired"][metric])
                    for seed in sorted(seed_dirs)
                ]
            }
            for metric in ("hit_15cm_rate", "mean_error_m")
        }
        for label in NEAR_ARMS
    }
    for label in NEAR_ARMS:
        for metric, block in directions[label].items():
            signs = [s for s in block["signs"] if s not in (None, 0.0)]
            block["unmeasured_seed_count"] = sum(1 for s in block["signs"] if s is None)
            block["consistent_seed_count"] = (
                max(signs.count(1.0), signs.count(-1.0)) if signs else 0
            )
            block["meets_two_of_three"] = bool(block["consistent_seed_count"] >= MIN_CONSISTENT_SEEDS)

    null_paired = pooled["null_contrast"]["paired"] if pooled["null_contrast"] else None
    null_identical = bool(
        null_paired
        and null_paired["hit_15cm_rate"]["diff"] == 0.0
        and null_paired["mean_error_m"]["diff"] == 0.0
    )
    gate4 = bool(
        null_paired
        and not ci_excludes_zero(null_paired["hit_15cm_rate"]["ci95"])
        and not ci_excludes_zero(null_paired["mean_error_m"]["ci95"])
    )
    arm_paired = pooled["contrasts"][arm]["paired"]
    gate5 = bool(
        arm_paired["hit_15cm_rate"]["ci_excludes_zero"]
        and arm_paired["mean_error_m"]["ci_excludes_zero"]
        and directions[arm]["hit_15cm_rate"]["meets_two_of_three"]
        and directions[arm]["mean_error_m"]["meets_two_of_three"]
    )
    gate6 = bool(
        arm_paired["hit_15cm_rate"]["half_width"] is not None
        and arm_paired["hit_15cm_rate"]["half_width"] <= HALF_MEIG_HIT15
        and arm_paired["mean_error_m"]["half_width"] is not None
        and arm_paired["mean_error_m"]["half_width"] <= HALF_MEIG_MEAN_ERROR_M
    )
    gate7 = bool(
        pooled["contrasts"][arm]["variance_ratio"]["hit_15cm_rate"]["meets_half_of_unpaired"]
        and pooled["contrasts"][arm]["variance_ratio"]["mean_error_m"]["meets_half_of_unpaired"]
    )
    def magnitude(key: str) -> float | None:
        diff = arm_paired[key]["diff"]
        return None if diff is None else abs(float(diff))

    hit_delta, err_delta = magnitude("hit_15cm_rate"), magnitude("mean_error_m")
    unmeasurable = hit_delta is None or err_delta is None
    band = {
        "calibration_arm": arm,
        "calibration_arm_distance_to_meig_m": (
            float("inf") if err_delta is None else abs(err_delta - MEIG_MEAN_ERROR_M)
        ),
        "pooled_delta_hit_15cm_rate": arm_paired["hit_15cm_rate"]["diff"],
        "pooled_delta_mean_error_m": arm_paired["mean_error_m"]["diff"],
        "meig_hit_15cm_rate": MEIG_HIT15,
        "meig_mean_error_m": MEIG_MEAN_ERROR_M,
        "half_meig_hit_15cm_rate": HALF_MEIG_HIT15,
        "half_meig_mean_error_m": HALF_MEIG_MEAN_ERROR_M,
        "above_two_meig": (
            None if unmeasurable
            else bool(hit_delta > 2.0 * MEIG_HIT15 or err_delta > 2.0 * MEIG_MEAN_ERROR_M)
        ),
        "below_half_meig": (
            None if unmeasurable
            else bool(err_delta < 0.5 * MEIG_MEAN_ERROR_M and hit_delta < 0.5 * MEIG_HIT15)
        ),
        "note": (
            "effect size not measurable: a pooled contrast had no valid landing pair"
            if unmeasurable else ""
        ),
    }
    coverage_ok = bool(
        sorted(seed_dirs) == sorted(DEV_SEEDS)
        and episodes == EPISODES_PER_CONDITION
        and all(
            len(raw.get(label, [])) == EPISODES_PER_CONDITION
            for raw in seed_dirs.values()
            for label in CONDITIONS
        )
        and sum(len(r) for raw in seed_dirs.values() for r in raw.values())
        == DECLARED_EPISODE_TOTAL
    )
    leak_zero = all(row["residual_cmd_outside_authorized_max_rad"] == 0.0 for row in rows)
    release_ok = all(
        block["passed"]
        for seed in sorted(seed_dirs)
        for block in per_seed[str(seed)]["pairing_release_state"].values()
    )
    error_coverage = {
        label: {
            "per_seed": {
                str(seed): per_seed[str(seed)]["contrasts"][label]["paired"]["mean_error_m"]["valid_pair_coverage"]
                for seed in sorted(seed_dirs)
            },
            "pooled": pooled["contrasts"][label]["paired"]["mean_error_m"]["valid_pair_coverage"],
        }
        for label in NEAR_ARMS
    }
    coverage_gate = all(
        block["pooled"] >= COVERAGE_MIN
        and all(value >= COVERAGE_MIN for value in block["per_seed"].values())
        for block in error_coverage.values()
    )
    denominators_ok = all(
        row["hit_15cm_rate"] is not None
        and abs(
            row["hit_15cm_rate"]
            - float(np.count_nonzero(hits(pooled_raw[row["condition"]]))) / row["episodes"]
        ) < 1e-12
        for row in pooled_rows.values()
    )
    safety_ok = all(row["safe"] for row in rows)
    env_hashes = {
        m.get("input_sha256", {}).get(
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
        "1_coverage_12_of_12_buckets_1200_episodes": coverage_ok,
        "2_release_state_paired_identical": bool(release_ok),
        "3_commanded_residual_exactly_zero_outside_window": bool(leak_zero),
        "4_paired_null_covers_zero": bool(gate4),
        "5_calibration_arm_detected": bool(gate5),
        "6_paired_halfwidth_below_half_meig": bool(gate6),
        "7_paired_beats_independent_same_data": bool(gate7),
        "8_manifest_complete": bool(manifest_complete),
        "9_hit_at_k_denominator_is_all_episodes": bool(denominators_ok),
        "10_safety_unchanged": bool(safety_ok),
        "11_valid_error_pair_coverage_at_least_95pct": bool(coverage_gate),
    }
    branch = decision_branch(gates, band)
    protocol_invalid = branch == "protocol_invalid"

    return {
        "contract": CONTRACT_ID,
        "episodes_per_condition": episodes,
        "dev_seeds": [int(s) for s in sorted(seed_dirs)],
        "condition_count": len(CONDITIONS),
        "raw_episode_count": sum(len(r) for raw in seed_dirs.values() for r in raw.values()),
        "declared_episode_total": DECLARED_EPISODE_TOTAL,
        "protocol_frozen": {
            "conditions": list(CONDITIONS),
            "probes": {
                name: {
                    **PROBES[name],
                    "joint_name": RIGHT_ARM_JOINT_NAMES[PROBES[name]["joint_index"]],
                    "residual_rad": PROBE_RAD[name],
                    "window": "full_gate",
                }
                for name in NEAR_ARMS
            },
            "meig_hit_15cm_rate": MEIG_HIT15,
            "meig_mean_error_m": MEIG_MEAN_ERROR_M,
            "gate6_halfwidth_hit_15cm_rate": HALF_MEIG_HIT15,
            "gate6_halfwidth_mean_error_m": HALF_MEIG_MEAN_ERROR_M,
            "gate7_max_paired_to_unpaired_ratio": INDEPENDENT_RATIO_MAX,
            "gate11_min_valid_error_pair_coverage": COVERAGE_MIN,
            "min_consistent_seeds": MIN_CONSISTENT_SEEDS,
            "safety_gates": {k: list(v) for k, v in SAFETY.items()},
            "pair_atol": PAIR_ATOL,
            "bootstrap_base": BOOTSTRAP_BASE,
            "pool_bootstrap_seed": POOL_SEED,
            "resample_count": RESAMPLES,
            "exp009_independent_half_widths_diagnostic_only": EXP009_INDEPENDENT_HALF_WIDTH,
            "held_out_seeds_untouched": list(HELD_OUT_SEEDS),
        },
        "calibration_arm": arm,
        "calibration_arm_selection_rule": (
            "near arm with pooled |Δmean error| closest to MEIG 0.020 m; ties -> near_a"
        ),
        "per_seed": per_seed,
        "pooled_conditions": pooled_rows,
        "pooled_contrasts": pooled["contrasts"],
        "pooled_null_contrast": pooled["null_contrast"],
        "paired_null_bit_identical_within_process": null_identical,
        "cross_run_determinism": cross_run_determinism(seed_dirs),
        "direction_consistency": directions,
        "meig_band_position": band,
        "valid_error_pair_coverage": error_coverage,
        "sensitivity_planning": sensitivity_planning(pooled, arm, episodes),
        "hard_gates": gates,
        "protocol_invalid": bool(protocol_invalid),
        "decision": {"branch": branch},
    }


def determinism(dev_seed: int, episodes: int) -> tuple[dict, list[dict]]:
    """Re-roll the zero config in a fresh process and diff it against the EXP-009 archive."""
    cfg, _ = config_for("zero_a")
    _, records = evaluate_policy(
        cfg, episodes, policy=None,
        max_steps=max(400, episodes * MAX_STEPS_PER_EPISODE),
        seed=dev_seed, return_episodes=True,
    )
    if len(records) != episodes:
        raise RuntimeError(f"zero: {len(records)}/{episodes} complete episodes")
    comparison = cross_run_determinism({dev_seed: {"zero_a": records}})
    return {
        "dev_seed": dev_seed,
        "episodes": len(records),
        "vs_exp009_archive": comparison,
        "conditions": {"zero_a": condition_row(records, "zero_a", dev_seed)},
    }, records


def smoke(episodes: dict[str, int], dev_seed: int) -> tuple[dict, dict[str, list[dict]]]:
    """Wiring and field semantics only -- contract §8.2, no verdict lives here."""
    raw = run_quad(dev_seed, episodes)
    result = per_seed_result(raw, dev_seed, episodes)
    problems = []
    for label, records in raw.items():
        for index, ep in enumerate(records):
            if EPISODE_DIAGNOSTIC_KEY not in ep or LEAK_KEY not in ep:
                problems.append(f"{label}[{index}] missing corrected residual keys")
            for row in ep["residual_authorized_steps"]:
                if STEP_DIAGNOSTIC_KEY not in row:
                    problems.append(f"{label}[{index}] step log missing the corrected key")
    for label in NEAR_ARMS:
        if result["conditions"][label]["authorized_steps_total"] == 0:
            problems.append(f"{label} authorized no step")
        if abs(result["conditions"][label]["residual_rad"]) != authorized_budget_rad(label):
            problems.append(f"{label} residual budget drifted")
    if result["pairing_release_state"]:
        for label, block in result["pairing_release_state"].items():
            if not block["passed"]:
                problems.append(f"{label} release state is not paired: {block.get('failure')}")
            elif block["outcome_comparison_skipped"] is not True:
                problems.append(f"{label} pairing record does not mark the outcome skip")
    return {"dev_seed": dev_seed, "episodes": episodes, "passed": not problems,
            "problems": problems, "per_seed": result}, raw


def build_manifest(args, run_id: str, run_dir: Path) -> dict:
    cfg_zero, _ = config_for("zero_a")
    # The manifest must state the episodes this invocation will actually roll, so a smoke
    # run can never be read as a formal one (contract §7 coverage check).
    effective_episodes = {
        "smoke": SMOKE_EPISODES["zero_a"],
        "determinism": DETERMINISM_EPISODES,
    }.get(args.mode, args.episodes)
    input_files = [
        Path(__file__).resolve(),
        ROOT / "scripts/mujoco_rl/calibrate_center_evaluator.py",
        ROOT / "scripts/mujoco_rl/center_residual_baseline.py",
        ROOT / "scripts/mujoco_rl/eval_center_residual_authority.py",
        ROOT / "scripts/mujoco_rl/screen_center_residual_timing.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py",
        ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/adapters.py",
        ROOT / "tests/test_paired_checkpoint_sensitivity.py",
        FROZEN_REFERENCE_PATH,
        ROOT / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_physical_grasp_scene.xml",
        CONTRACT_PATH,
    ]
    return {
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
            "episodes_per_condition": effective_episodes,
            "declared_episode_total": DECLARED_EPISODE_TOTAL
            if args.mode == "seed"
            else effective_episodes * (1 if args.mode == "determinism" else len(CONDITIONS)),
            "num_envs": 1,
            "probes": {
                name: {**PROBES[name], "residual_rad": PROBE_RAD[name], "window": "full_gate"}
                for name in NEAR_ARMS
            },
            "held_out_seeds_untouched": list(HELD_OUT_SEEDS),
            "meig": {"hit_15cm_rate": MEIG_HIT15, "mean_error_m": MEIG_MEAN_ERROR_M},
            "gate6_halfwidth": {"hit_15cm_rate": HALF_MEIG_HIT15, "mean_error_m": HALF_MEIG_MEAN_ERROR_M},
            "gate7_max_ratio": INDEPENDENT_RATIO_MAX,
            "gate11_min_coverage": COVERAGE_MIN,
            "safety_gates": {k: list(v) for k, v in SAFETY.items()},
            "pair_atol": PAIR_ATOL,
            "bootstrap_base": BOOTSTRAP_BASE,
            "residual_scale": cfg_zero.residual_scale,
            "clip_residual": cfg_zero.clip_residual,
            "residual_gating": cfg_zero.residual_gating,
            "residual_phase_window": cfg_zero.residual_phase_window,
            "swing_speed_ff_gain": cfg_zero.swing_speed_ff_gain,
            "release_speed_ff_gain": cfg_zero.release_speed_ff_gain,
            "target_xy": list(cfg_zero.fixed_target),
        },
        "input_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in input_files},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=("smoke", "determinism", "seed", "aggregate"))
    ap.add_argument("--seed", type=int, default=None, help="dev seed, one of 64101-64103")
    ap.add_argument("--episodes", type=int, default=EPISODES_PER_CONDITION)
    ap.add_argument("--seed-roots", default=None, help="aggregate: comma-separated seed run dirs")
    ap.add_argument("--run-root", default=None)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()

    if args.mode in ("smoke", "seed", "determinism") and args.seed is None:
        raise SystemExit(f"--mode {args.mode} requires --seed")
    if args.seed is not None:
        check_seed_allowed(args.seed, f"--mode {args.mode} seed")
    if args.mode == "aggregate" and not args.seed_roots:
        raise SystemExit("--mode aggregate requires --seed-roots")
    if args.mode == "seed" and args.episodes != EPISODES_PER_CONDITION:
        raise SystemExit(
            f"formal runs are frozen at {EPISODES_PER_CONDITION} episodes/condition; "
            f"got {args.episodes} (R1 forbids adding or dropping samples)"
        )

    run_id = args.run_id or dt.datetime.now().strftime(
        "%Y%m%d-%H%M_EXP-20261118-009-R1_" + args.mode
    )
    root = Path(args.run_root) if args.run_root else RUN_ROOT / run_id
    run_dir = root / f"seed{args.seed}" if args.mode in ("smoke", "seed", "determinism") else root
    if run_dir.exists():
        raise SystemExit(f"refusing to overwrite {run_dir}")
    run_dir.mkdir(parents=True)
    log_file = (run_dir / "run.log").open("w", buffering=1)
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    manifest = build_manifest(args, run_id, run_dir)
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    raw: dict[str, list[dict]] = {}

    def persist(records: dict[str, list[dict]]) -> None:
        """Write the raw episodes before any summary can raise.

        The summary stage is where the release audit and the coverage checks live; losing
        400 sampled episodes to a summary-time exception would also destroy the very
        evidence the failure needs to be read from.
        """
        (run_dir / "episodes.json").write_text(json.dumps(records, indent=2) + "\n")

    try:
        if args.mode == "smoke":
            result_block, raw = smoke(SMOKE_EPISODES, args.seed)
            persist(raw)
            result = {"smoke": result_block}
            if not result_block["passed"]:
                raise RuntimeError(f"smoke failed: {result_block['problems']}")
            counts = {"condition_count": len(result_block["per_seed"]["conditions"]),
                      "raw_episode_count": sum(len(v) for v in raw.values()), "simulated": True}
        elif args.mode == "determinism":
            result_block, records = determinism(args.seed, DETERMINISM_EPISODES)
            raw = {"zero_a": records}
            persist(raw)
            result = {"determinism": result_block}
            if not result_block["vs_exp009_archive"]["available"]:
                raise RuntimeError("EXP-009 archive unavailable for the determinism check")
            counts = {"condition_count": 1, "raw_episode_count": len(records), "simulated": True}
        elif args.mode == "seed":
            raw = run_quad(args.seed, args.episodes)
            persist(raw)
            result = {"seed_summary": per_seed_result(
                raw, args.seed, {label: args.episodes for label in raw})}
            counts = {"condition_count": len(raw),
                      "raw_episode_count": sum(len(v) for v in raw.values()), "simulated": True}
        else:
            seed_dirs: dict[int, dict[str, list[dict]]] = {}
            manifests: dict[int, dict] = {}
            run_dirs: dict[int, str] = {}
            for text in [t.strip() for t in args.seed_roots.split(",") if t.strip()]:
                directory = Path(text).resolve()
                payload = json.loads((directory / "episodes.json").read_text())
                if set(payload) != set(CONDITIONS):
                    raise RuntimeError(
                        f"{directory} holds {sorted(payload)}, expected {list(CONDITIONS)}"
                    )
                seed_manifest = json.loads((directory / "manifest.json").read_text())
                dev_seed = int(seed_manifest["protocol"]["dev_seed"])
                if dev_seed in seed_dirs:
                    raise RuntimeError(f"seed {dev_seed} appears twice in --seed-roots")
                seed_dirs[dev_seed] = payload
                manifests[dev_seed] = seed_manifest
                run_dirs[dev_seed] = str(directory)
                stored = json.loads((directory / "metrics.json").read_text())
                if stored["seed_summary"]["landing_coverage"].keys() != payload.keys():
                    raise RuntimeError(f"{directory}: metrics do not cover every sampled condition")
            if sorted(seed_dirs) != list(DEV_SEEDS):
                raise RuntimeError(f"aggregate needs dev seeds {list(DEV_SEEDS)}, got {sorted(seed_dirs)}")
            summary = aggregate(seed_dirs, args.episodes, manifests)
            summary["seed_run_dirs"] = {str(seed): run_dirs[seed] for seed in sorted(run_dirs)}
            result = {"aggregate": summary}
            print(json.dumps(summary["hard_gates"], indent=2), flush=True)
            print(json.dumps(summary["decision"], indent=2), flush=True)
            counts = {"condition_count": summary["condition_count"],
                      "raw_episode_count": summary["raw_episode_count"],
                      "simulated": False,
                      "seed_run_dirs": sorted(summary["seed_run_dirs"])}
        (run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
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
