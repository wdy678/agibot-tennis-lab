"""EXP-20261118-009-R2: offline refit of the development-time checkpoint ranker.

Zero episodes are simulated.  The tool re-reads archived per-episode results, scores
three pre-registered continuous full-episode statistics and decides whether one of them
qualifies as a *coarse checkpoint prioritizer* under the hard gates of
docs/research_agent/contracts/EXP-20261118-009-R2-offline-evaluator-refit.md.

Layer C (one physics-hash family) carries every hard gate.  Layers A/B are cross-version
diagnostics only.  Duplicated zero-policy buckets are integrity evidence only and are
never counted in a sample size, variance, CI, power or false-positive computation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from screen_center_residual_timing import SAFETY  # frozen safety gate, imported not restated
from calibrate_center_evaluator import (  # frozen constants and seed policy
    BOOTSTRAP_BASE,
    DEV_SEEDS,
    HELD_OUT_SEEDS,
    MEIG_HIT15,
    MEIG_MEAN_ERROR_M,
    RESAMPLES,
    check_seed_allowed,
)

CONTRACT_ID = "EXP-20261118-009-R2"
CONTRACT_REL = (
    "docs/research_agent/contracts/EXP-20261118-009-R2-offline-evaluator-refit.md"
)
DEFAULT_OUTPUT_ROOT = Path("artifacts/drop_serve/ppo_center/evaluator_refit")
STORED_AGGREGATE_REL = (
    "artifacts/drop_serve/ppo_center/evaluator_calibration/"
    "20261118-2203_EXP-20261118-009_aggregate_recomputed/metrics.json"
)
TARGET_XY = (2.47, 0.0)

PAIR_ATOL = 1e-10
# archives store target_xy as float32, so the frozen centre 2.47 arrives as 2.4700000286...
TARGET_TOL_M = 1e-6
N_BUCKET_C = 100
POOL_SEED = BOOTSTRAP_BASE + 900  # 8900, same pooled base as EXP-009-R1
PERMUTATION_TRIALS = 2_000
POWER_TRIALS = 2_000
N_GRID_MEASURED = (10, 20, 30, 50, 100)
N_GRID_EXTRAPOLATED = (150, 300)
OPERATING_N = 30
POWER_TARGET = 0.95
ALPHA_NOMINAL = 0.05
WILSON_UB_LIMIT = 0.075
KENDALL_TAU_MIN = 0.90
Z95 = 1.959963984540054

ERROR_CAP_M = 0.50
SOFT_CENTER_M = 0.15
SOFT_WIDTHS_M = {"C1_soft_hit_w005": 0.05, "C2_soft_hit_w010": 0.10}
SCORE_IDS = ("C1_soft_hit_w005", "C2_soft_hit_w010", "C3_winsor_err")
SCORE_FORMULAS = {
    "C1_soft_hit_w005": "s_i = g_i / (1 + exp((e_i - 0.15)/0.05)); g_i = 1 iff landed and legal_serve",
    "C2_soft_hit_w010": "s_i = g_i / (1 + exp((e_i - 0.15)/0.10)); g_i = 1 iff landed and legal_serve",
    "C3_winsor_err": "s_i = 1 - min(e_i, 0.50)/0.50; g_i = 1 iff landed and legal_serve, else s_i = 0",
}
LAYER_C_UNIQUE_ARMS = ("zero_a", "zero_b", "positive_late", "near_a", "near_b")
LAYER_C_INTEGRITY_ARMS = ("zero_a", "zero_c")  # R1 copies of EXP-009 zero_a
EXPECTED_C = {
    "stored_buckets": 21,
    "stored_records": 2_100,
    "unique_buckets": 15,
    "unique_trajectories": 1_500,
    "integrity_only_buckets": 6,
    "integrity_only_records": 600,
}
LAYER_C_SOURCES = (
    {
        "archive": "artifacts/drop_serve/ppo_center/evaluator_calibration/"
                   "20261118-1910_EXP-20261118-009_formal",
        "run": "EXP-20261118-009_formal",
        "seeds": DEV_SEEDS,
        "file": "episodes.json",
        "integrity_only_arms": (),
    },
    {
        "archive": "artifacts/drop_serve/ppo_center/paired_sensitivity/"
                   "20261118-2307_EXP-20261118-009-R1_formal",
        "run": "EXP-20261118-009-R1_formal",
        "seeds": DEV_SEEDS,
        "file": "episodes.json",
        "integrity_only_arms": LAYER_C_INTEGRITY_ARMS,
    },
)
LAYER_B_SOURCES = (
    {
        "archive": "artifacts/drop_serve/ppo_center/timing_authority/"
                   "20261118-1540_EXP-20261118-008_screen",
        "run": "EXP-20261118-008_screen",
        "seeds": (64001, 64002),
        "file": "episodes.partial.json",
    },
    {
        "archive": "artifacts/drop_serve/ppo_center/timing_authority/"
                   "20261118-1655_EXP-20261118-008_confirmation_seed64003",
        "run": "EXP-20261118-008_confirmation_seed64003",
        "seeds": (64003,),
        "file": "episodes.json",
    },
)
LAYER_A_SOURCE = {
    "archive": "artifacts/drop_serve/ppo_center/frozen_selector_validation/"
               "20261116-174517_EXP-20261116-006_independent_validation_r4",
    "run": "EXP-20261116-006_independent_validation_r4",
    "file": "aggregate/episodes.json",
}
CODE_HASH_FILES = (
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py",
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py",
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py",
    "scripts/mujoco_rl/calibrate_center_evaluator.py",
    "scripts/mujoco_rl/screen_center_residual_timing.py",
    "scripts/mujoco_rl/paired_checkpoint_sensitivity.py",
)
ASSET_HASH_FILES = (
    "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_physical_grasp_scene.xml",
    "artifacts/drop_serve/physical_grasp/"
    "center_reference_natural_arm_swingy_n00358_hitx_n00545.json",
)
# --- v2: development-time policy ensemble selector thresholds (pre-registered) ---
NEAR_ZERO_GAP = 0.01
CLEAR_DEGRADATION_GAP = 0.05
SCREENING_ACC_MIN = 0.95
TOP3_RECALL_MIN = 0.90
K_TOP = 3
PANEL_N_PER_SEED = OPERATING_N
PANEL_TRIALS = 2_000
SCREEN_PANEL_TRIALS = 200
PANELS = {
    "P-C": {
        "layer": "C",
        "physics_stratum": "current",
        "members": ("zero_a", "zero_b", "positive_late", "near_a", "near_b"),
        "note": "R1 zero_a/zero_c are integrity copies and are not panel members",
    },
    "P-B": {
        "layer": "B",
        "physics_stratum": "EXP-008 drop_serve.py d190cced",
        "members": None,  # every archived arm of the screen, filled at load time
        "note": "14 fixed-residual policies x 2 seeds; real multi-policy screening panel",
    },
    "P-A": {
        "layer": "A",
        "physics_stratum": "EXP-006 drop_serve.py 9037123b",
        "members": ("zero", "selector"),
        "note": "cross_physics_real_policy_pair (user 2026-11-19 v2 ruling)",
    },
}
BRANCHES = (
    "protocol_invalid",
    "no_candidate_qualifies",
    "cross_version_only",
    "candidate_needs_larger_n",
    "ensemble_selector_qualifies",
)


class ProtocolError(RuntimeError):
    """The contract cannot be evaluated as pre-registered."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ProtocolError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_bool(value: Any, name: str, where: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    raise ProtocolError(f"{where}: field {name} is not boolean ({value!r})")


# --------------------------------------------------------------------- scores


def episode_scores(error: float, gated: bool) -> Dict[str, float]:
    """One value per complete episode; ungated (illegal / no landing) episodes score 0."""
    if not gated:
        return {sid: 0.0 for sid in SCORE_IDS}
    out = {"C3_winsor_err": 1.0 - min(error, ERROR_CAP_M) / ERROR_CAP_M}
    for sid, width in SOFT_WIDTHS_M.items():
        out[sid] = 1.0 / (1.0 + math.exp((error - SOFT_CENTER_M) / width))
    return {sid: out[sid] for sid in SCORE_IDS}


@dataclass
class Bucket:
    arm: str
    seed: int
    run: str
    layer: str
    integrity_only: bool
    n: int
    error: np.ndarray
    has_error: np.ndarray
    hit15: np.ndarray
    landed: np.ndarray
    legal: np.ndarray
    contact: np.ndarray
    net: np.ndarray
    release_pos: np.ndarray
    release_vel: np.ndarray
    release_time: np.ndarray
    index: np.ndarray
    scores: Dict[str, np.ndarray] = field(repr=False)

    def summary(self) -> Dict[str, Any]:
        denom = float(self.n)
        valid = self.has_error
        errs = self.error[valid]
        return {
            "episodes": self.n,
            "contact_rate": float(np.count_nonzero(self.contact)) / denom,
            "legal_serve_rate": float(np.count_nonzero(self.legal)) / denom,
            "net_contact_rate": float(np.count_nonzero(self.net)) / denom,
            "landed_rate": float(np.count_nonzero(self.landed)) / denom,
            "hit_15cm_rate": float(np.count_nonzero(self.hit15)) / denom,
            "mean_error": float(np.mean(errs)) if errs.size else None,
            "p90_error": float(np.percentile(errs, 90)) if errs.size else None,
            "valid_landing_episodes": int(np.count_nonzero(valid)),
            "landing_coverage": float(np.count_nonzero(valid)) / denom,
            "score_mean": {sid: float(np.mean(self.scores[sid])) for sid in SCORE_IDS},
            "score_per_episode_sd": {
                sid: float(np.std(self.scores[sid], ddof=1)) for sid in SCORE_IDS
            },
        }


def build_bucket(
    arm: str,
    seed: int,
    run: str,
    layer: str,
    integrity_only: bool,
    records: Sequence[Mapping[str, Any]],
    expect_n: int | None,
) -> Bucket:
    n = len(records)
    _require(n > 0, f"{run}/{arm}/seed{seed}: empty bucket")
    _require(
        int(seed) not in HELD_OUT_SEEDS,
        f"{run}/{arm}/seed{seed}: held-out seed reached an input path",
    )
    if expect_n is not None:
        _require(
            n == expect_n,
            f"{run}/{arm}/seed{seed}: bucket length {n} != declared {expect_n}",
        )
    error = np.full(n, np.nan)
    has_error = np.zeros(n, dtype=bool)
    hit15 = np.zeros(n, dtype=bool)
    landed = np.zeros(n, dtype=bool)
    legal = np.zeros(n, dtype=bool)
    contact = np.zeros(n, dtype=bool)
    net = np.zeros(n, dtype=bool)
    rpos = np.full((n, 3), np.nan)
    rvel = np.full((n, 3), np.nan)
    rtime = np.full(n, np.nan)
    scores: Dict[str, np.ndarray] = {sid: np.zeros(n) for sid in SCORE_IDS}
    for i, rec in enumerate(records):
        where = f"{run}/{arm}/seed{seed}[{i}]"
        for name in ("landed", "legal_serve", "contact", "net_contact"):
            if name not in rec:
                raise ProtocolError(f"{where}: missing required field {name}")
        tgt = rec.get("target_xy")
        if tgt is not None:
            _require(
                abs(float(tgt[0]) - TARGET_XY[0]) < TARGET_TOL_M
                and abs(float(tgt[1]) - TARGET_XY[1]) < TARGET_TOL_M,
                f"{where}: target_xy {list(tgt)} is not the frozen center target {list(TARGET_XY)}",
            )
        lan = _as_bool(rec["landed"], "landed", where)
        leg = _as_bool(rec["legal_serve"], "legal_serve", where)
        raw = rec.get("landing_error")
        if lan != (raw is not None):
            raise ProtocolError(
                f"{where}: half-record, landed={lan} landing_error={raw!r} "
                f"(failure_reason={rec.get('failure_reason')!r})"
            )
        landed[i], legal[i] = lan, leg
        contact[i] = _as_bool(rec["contact"], "contact", where)
        net[i] = _as_bool(rec["net_contact"], "net_contact", where)
        gated = bool(lan and leg)
        value = float(raw) if raw is not None else None
        if value is not None:
            _require(math.isfinite(value), f"{where}: non-finite landing_error {value!r}")
            error[i] = value
            has_error[i] = True
            hit15[i] = bool(gated and value <= 0.15)
        vals = episode_scores(value if value is not None else float("inf"), gated)
        for sid in SCORE_IDS:
            _require(math.isfinite(vals[sid]), f"{where}: score {sid} is not finite")
            scores[sid][i] = vals[sid]
        if rec.get("release_position") is not None:
            rpos[i] = [float(v) for v in rec["release_position"]]
        if rec.get("release_velocity") is not None:
            rvel[i] = [float(v) for v in rec["release_velocity"]]
        if rec.get("release_time") is not None:
            rtime[i] = float(rec["release_time"])
    return Bucket(
        arm=arm, seed=int(seed), run=run, layer=layer, integrity_only=integrity_only, n=n,
        error=error, has_error=has_error, hit15=hit15, landed=landed, legal=legal,
        contact=contact, net=net, release_pos=rpos, release_vel=rvel, release_time=rtime,
        index=np.arange(n, dtype=np.int64), scores=scores,
    )


def pool(buckets: Sequence[Bucket], arm: str, layer: str, integrity_only: bool = False) -> Bucket:
    n = sum(b.n for b in buckets)
    return Bucket(
        arm=arm, seed=0, run="pooled", layer=layer, integrity_only=integrity_only, n=n,
        error=np.concatenate([b.error for b in buckets]),
        has_error=np.concatenate([b.has_error for b in buckets]),
        hit15=np.concatenate([b.hit15 for b in buckets]),
        landed=np.concatenate([b.landed for b in buckets]),
        legal=np.concatenate([b.legal for b in buckets]),
        contact=np.concatenate([b.contact for b in buckets]),
        net=np.concatenate([b.net for b in buckets]),
        release_pos=np.concatenate([b.release_pos for b in buckets]),
        release_vel=np.concatenate([b.release_vel for b in buckets]),
        release_time=np.concatenate([b.release_time for b in buckets]),
        index=np.arange(n, dtype=np.int64),
        scores={sid: np.concatenate([b.scores[sid] for b in buckets]) for sid in SCORE_IDS},
    )


# --------------------------------------------------------------------- loading


def _condition_map(path: Path) -> Dict[str, List[Mapping[str, Any]]]:
    _require(path.is_file(), f"missing archive file {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        raise ProtocolError(f"{path}: expected a condition-keyed mapping, got a list")
    if all(isinstance(v, list) for v in payload.values()):
        return {str(k): list(v) for k, v in payload.items() if isinstance(v, list)}
    if "episodes" in payload and isinstance(payload["episodes"], list):
        grouped: Dict[str, List[Mapping[str, Any]]] = {}
        for rec in payload["episodes"]:
            grouped.setdefault(str(rec.get("condition", "unknown")), []).append(rec)
        return grouped
    raise ProtocolError(f"{path}: unrecognised episode schema")


def load_layer_c(repo_root: Path, strict_seeds: bool = True) -> Tuple[Dict[Tuple[str, int], Bucket], Dict[Tuple[str, int], Bucket], Dict[str, Any]]:
    unique: Dict[Tuple[str, int], Bucket] = {}
    integrity: Dict[Tuple[str, int], Bucket] = {}
    files: Dict[str, str] = {}
    stored_buckets = 0
    stored_records = 0
    for source in LAYER_C_SOURCES:
        archive = repo_root / source["archive"]
        for seed in source["seeds"]:
            seed = int(seed)
            if strict_seeds:
                check_seed_allowed(seed, f"{source['run']} dev_seed")
                _require(seed not in HELD_OUT_SEEDS, f"held-out seed {seed} reached layer C input")
            path = archive / f"seed{seed}" / source["file"]
            files[str(path.relative_to(repo_root))] = sha256_file(path)
            conditions = _condition_map(path)
            for arm, records in sorted(conditions.items()):
                stored_buckets += 1
                stored_records += len(records)
                integrity_only = arm in source["integrity_only_arms"]
                bucket = build_bucket(
                    arm=arm, seed=seed, run=source["run"], layer="C",
                    integrity_only=integrity_only, records=records, expect_n=N_BUCKET_C,
                )
                key = (arm, seed)
                if integrity_only:
                    _require(key not in integrity, f"duplicate integrity bucket {key}")
                    integrity[key] = bucket
                else:
                    _require(key not in unique, f"duplicate unique bucket {key} in layer C")
                    unique[key] = bucket
    _require(stored_buckets == EXPECTED_C["stored_buckets"], f"stored buckets {stored_buckets}")
    _require(stored_records == EXPECTED_C["stored_records"], f"stored records {stored_records}")
    _require(len(unique) == EXPECTED_C["unique_buckets"], f"unique buckets {len(unique)}")
    _require(len(integrity) == EXPECTED_C["integrity_only_buckets"], f"integrity buckets {len(integrity)}")
    unique_total = sum(b.n for b in unique.values())
    integrity_total = sum(b.n for b in integrity.values())
    _require(unique_total == EXPECTED_C["unique_trajectories"], f"unique trajectories {unique_total}")
    _require(integrity_total == EXPECTED_C["integrity_only_records"], f"integrity records {integrity_total}")
    arms = sorted({arm for arm, _ in unique})
    _require(
        arms == sorted(LAYER_C_UNIQUE_ARMS),
        f"layer C unique arms {arms} != pre-registered {sorted(LAYER_C_UNIQUE_ARMS)}",
    )
    accounting = {
        "stored_buckets": stored_buckets,
        "stored_records": stored_records,
        "unique_buckets": len(unique),
        "unique_trajectories": unique_total,
        "integrity_only_buckets": len(integrity),
        "integrity_only_records": integrity_total,
        "unique_arms": arms,
        "integrity_only_arms": sorted({arm for arm, _ in integrity}),
    }
    return unique, integrity, accounting


def load_diagnostic_layers(repo_root: Path) -> Tuple[Dict[Tuple[str, int], Bucket], Dict[Tuple[str, int], Bucket]]:
    layer_b: Dict[Tuple[str, int], Bucket] = {}
    for source in LAYER_B_SOURCES:
        archive = repo_root / source["archive"]
        for seed in source["seeds"]:
            seed = int(seed)
            path = archive / f"seed{seed}" / source["file"]
            if not path.is_file():
                path = archive / source["file"]
            for arm, records in sorted(_condition_map(path).items()):
                bucket = build_bucket(
                    arm=arm, seed=seed, run=source["run"], layer="B",
                    integrity_only=False, records=records, expect_n=None,
                )
                key = (arm, seed)
                _require(key not in layer_b, f"duplicate layer B bucket {key}")
                layer_b[key] = bucket
    layer_a: Dict[Tuple[str, int], Bucket] = {}
    path = repo_root / LAYER_A_SOURCE["archive"] / LAYER_A_SOURCE["file"]
    grouped: Dict[Tuple[str, int], List[Mapping[str, Any]]] = {}
    for rec in _flatten_layer_a(path):
        arm = str(rec.get("condition", rec.get("arm")))
        seed = int(rec["seed"])
        grouped.setdefault((arm, seed), []).append(rec)
    for (arm, seed), records in sorted(grouped.items()):
        layer_a[(arm, seed)] = build_bucket(
            arm=arm, seed=seed, run=LAYER_A_SOURCE["run"], layer="A",
            integrity_only=False, records=records, expect_n=None,
        )
    return layer_b, layer_a


def _flatten_layer_a(path: Path) -> List[Mapping[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and all(isinstance(v, list) for v in payload.values()):
        rows: List[Mapping[str, Any]] = []
        for arm, records in payload.items():
            for rec in records:
                merged = dict(rec)
                merged.setdefault("condition", arm)
                rows.append(merged)
        return rows
    if isinstance(payload, dict) and isinstance(payload.get("episodes"), list):
        return list(payload["episodes"])
    raise ProtocolError(f"{path}: unrecognised layer A schema")


# --------------------------------------------------------------------- statistics helpers


def safety_check(summary: Mapping[str, Any]) -> Dict[str, Any]:
    checks: Dict[str, Dict[str, Any]] = {}
    ok = True
    for metric, spec in SAFETY.items():
        op, limit = spec[0], spec[1]
        value = summary[metric]
        if op == ">=":
            passed = value >= limit
        elif op == "<=":
            passed = value <= limit
        else:
            raise ProtocolError(f"unknown safety operator {op!r}")
        checks[metric] = {"value": value, "operator": op, "limit": limit, "passed": bool(passed)}
        ok = ok and bool(passed)
    return {"safe": bool(ok), "checks": checks}


def wilson_upper_bound(successes: int, trials: int, z: float = Z95) -> float:
    _require(trials > 0, "Wilson bound needs trials > 0")
    phat = successes / trials
    denom = 1.0 + z * z / trials
    center = phat + z * z / (2.0 * trials)
    margin = z * math.sqrt(max(phat * (1.0 - phat) / trials + z * z / (4.0 * trials * trials), 0.0))
    return (center + margin) / denom


def welch_ci(diff_mean: float, var_a: float, var_b: float, n_a: int, n_b: int) -> Tuple[float, float, float]:
    se = math.sqrt(max(var_a, 0.0) / n_a + max(var_b, 0.0) / n_b)
    half = Z95 * se
    return diff_mean - half, diff_mean + half, half


def paired_ci(diffs: np.ndarray) -> Dict[str, float]:
    m = int(diffs.size)
    _require(m >= 2, f"paired CI needs m >= 2, got {m}")
    mean = float(diffs.mean())
    se = float(diffs.std(ddof=1) / math.sqrt(m))
    half = Z95 * se
    return {
        "mean_diff": mean,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "half_width": half,
        "excludes_zero": bool(mean - half > 0.0 or mean + half < 0.0),
        "pairs": m,
    }


def bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator, resamples: int = RESAMPLES) -> Dict[str, float]:
    idx = rng.integers(0, values.size, size=(resamples, values.size))
    draws = values[idx].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"boot_ci_low": float(lo), "boot_ci_high": float(hi),
            "boot_half_width": float((hi - lo) / 2.0), "resamples": int(resamples)}


def rank_with_ties(names: Sequence[str], values: Mapping[str, float]) -> Dict[str, Any]:
    """Descending score; equal scores stay tied (no tie-break); members sorted by name."""
    order = sorted(names, key=lambda a: (-values[a], a))
    groups: List[List[str]] = []
    for name in order:
        if groups and abs(values[groups[-1][0]] - values[name]) < 1e-15:
            groups[-1].append(name)
            groups[-1].sort()
        else:
            groups.append([name])
    ranks = {name: i + 1 for i, group in enumerate(groups) for name in group}
    return {"ranking_groups": groups, "rank": ranks, "best_group": groups[0] if groups else [],
            "last_group": groups[-1] if groups else []}


def kendall_tau(order_a: Sequence[str], order_b: Sequence[str]) -> float:
    _require(set(order_a) == set(order_b), f"kendall universe mismatch {set(order_a)} vs {set(order_b)}")
    pos = {name: i for i, name in enumerate(order_b)}
    items = list(order_a)
    conc = disc = 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            x, y = pos[items[i]], pos[items[j]]
            conc += x < y
            disc += x > y
    total = len(items) * (len(items) - 1) // 2
    return 1.0 if total == 0 else (conc - disc) / total


def same_stream_pairs(tables: Mapping[Tuple[str, int], Bucket]) -> Dict[str, Any]:
    """Data-driven: per seed, two buckets are same-stream iff every episode index matches and
    release position/velocity agree field-by-field within PAIR_ATOL."""
    out: Dict[str, Any] = {}
    by_seed: Dict[int, List[str]] = {}
    for arm, seed in tables:
        by_seed.setdefault(seed, []).append(arm)
    for seed, arms in sorted(by_seed.items()):
        pairs: Dict[str, Any] = {}
        ordered = sorted(arms)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1:]:
                ta, tb = tables[(a, seed)], tables[(b, seed)]
                if ta.n != tb.n or not np.array_equal(ta.index, tb.index):
                    pairs[f"{a}|{b}"] = {"same_stream": False, "reason": "index streams differ"}
                    continue
                finite = np.isfinite(ta.release_pos).all() and np.isfinite(tb.release_pos).all() \
                    and np.isfinite(ta.release_vel).all() and np.isfinite(tb.release_vel).all()
                if not finite:
                    pairs[f"{a}|{b}"] = {"same_stream": False, "reason": "release state not recorded"}
                    continue
                dp = float(np.max(np.abs(ta.release_pos - tb.release_pos)))
                dv = float(np.max(np.abs(ta.release_vel - tb.release_vel)))
                dt = float(np.max(np.abs(ta.release_time - tb.release_time))) if (
                    np.isfinite(ta.release_time).all() and np.isfinite(tb.release_time).all()) else None
                pairs[f"{a}|{b}"] = {
                    "same_stream": bool(dp <= PAIR_ATOL and dv <= PAIR_ATOL),
                    "max_release_position_delta_m": dp,
                    "max_release_velocity_delta_m_s": dv,
                    "max_release_time_delta_s": dt,
                    "atol": PAIR_ATOL,
                }
        out[str(seed)] = pairs
    return out


# --------------------------------------------------------------------- gate machinery


def permutation_false_positive(
    pool_a: Bucket, pool_b: Bucket, score_id: str, n: int, trials: int, rng: np.random.Generator
) -> Dict[str, Any]:
    """Merge the two zero-policy streams within one seed, then randomly relabel.

    Both groups are disjoint draws from the single pooled zero-policy population, so the
    expected difference is zero by construction; the accidental gap between the two
    archived arms cannot be baked into the null.
    """
    values = np.concatenate([pool_a.scores[score_id], pool_b.scores[score_id]])
    total = int(values.size)
    _require(2 * n <= total, f"permutation n={n}/arm exceeds pooled zero population {total}")
    rejects = 0
    diffs = np.empty(trials)
    halves = np.empty(trials)
    for t in range(trials):
        perm = rng.permutation(total)
        left = values[perm[:n]]
        right = values[perm[n:2 * n]]
        lo, hi, half = welch_ci(
            float(left.mean() - right.mean()),
            float(left.var(ddof=1)), float(right.var(ddof=1)), n, n,
        )
        diffs[t] = float(left.mean()) - float(right.mean())
        halves[t] = half
        rejects += lo > 0.0 or hi < 0.0
    centered = np.abs(diffs - diffs.mean())
    return {
        "score_id": score_id,
        "n_per_arm": n,
        "trials": trials,
        "rejects": int(rejects),
        "false_positive_rate": rejects / trials,
        "wilson_95_upper_bound": wilson_upper_bound(rejects, trials),
        "pooled_zero_population": total,
        "null_mean_diff": float(diffs.mean()),
        "null_abs_p975": float(np.percentile(centered, 97.5)),
        "mean_welch_half_width": float(halves.mean()),
    }


def paired_power_curve(
    buckets: Mapping[Tuple[str, int], Bucket],
    base: str,
    cand: str,
    score_id: str,
    seeds: Sequence[int],
    trials: int,
    rng: np.random.Generator,
    grid: Iterable[int],
    metric: str = "score",
) -> List[Dict[str, Any]]:
    """Ranking accuracy of the large-effect pair as a function of per-seed episode count.

    ``n <= bucket length`` is measured (sub-sampled without replacement, paired by stream
    index); larger values are bootstrap-with-replacement extrapolation and never gate.
    """
    rows: List[Dict[str, Any]] = []
    per_seed_len = min(buckets[(base, s)].n for s in seeds)
    for n in grid:
        extrapolated = n > per_seed_len
        correct = decided = 0
        widths: List[float] = []
        for _ in range(trials):
            parts_a: List[np.ndarray] = []
            parts_b: List[np.ndarray] = []
            for s in seeds:
                va = _series(buckets[(base, s)], score_id, metric)
                vb = _series(buckets[(cand, s)], score_id, metric)
                if extrapolated:
                    sel_a = rng.choice(va.size, size=n, replace=True)
                    sel_b = rng.choice(vb.size, size=n, replace=True)
                else:
                    sel = rng.choice(va.size, size=n, replace=False)
                    sel_a = sel_b = sel
                parts_a.append(va[sel_a])
                parts_b.append(vb[sel_b])
            stats = paired_ci(np.concatenate(parts_a) - np.concatenate(parts_b))
            widths.append(stats["half_width"])
            correct += stats["mean_diff"] > 0.0
            decided += stats["mean_diff"] > 0.0 and stats["excludes_zero"]
        rows.append({
            "n_per_seed": n,
            "pooled_pairs": n * len(seeds),
            "trials": trials,
            "regime": "bootstrap_extrapolation" if extrapolated else "measured",
            "direction_correct_rate": correct / trials,
            "decided_correct_rate": decided / trials,
            "mean_paired_half_width": float(np.mean(widths)),
        })
    return rows


def _series(bucket: Bucket, score_id: str, metric: str) -> np.ndarray:
    if metric == "score":
        return bucket.scores[score_id]
    _require(metric == "hit15", f"unknown power metric {metric}")
    return bucket.hit15.astype(float)


def first_n_reaching(curve: Sequence[Mapping[str, Any]], key: str, target: float = POWER_TARGET) -> int | None:
    for cell in curve:
        if cell["regime"] == "measured" and cell[key] >= target:
            return int(cell["n_per_seed"])
    return None


# --------------------------------------------------------------------- analysis


def analyze_layer_c(unique: Mapping[Tuple[str, int], Bucket], integrity: Mapping[Tuple[str, int], Bucket],
                    accounting: Mapping[str, Any], mode: str) -> Dict[str, Any]:
    trials = PERMUTATION_TRIALS if mode == "formal" else 200
    power_trials = POWER_TRIALS if mode == "formal" else 200
    seeds = tuple(sorted({s for _, s in unique}))
    arms = sorted({a for a, _ in unique})
    pooled = {arm: pool([unique[(arm, s)] for s in seeds], arm, "C") for arm in arms}
    scope_tables: Dict[str, Mapping[Tuple[str, int], Bucket]] = {
        f"seed{seed}": {(arm, seed): unique[(arm, seed)] for arm in arms} for seed in seeds
    }

    pairing = same_stream_pairs(unique)
    safety_pooled = {arm: safety_check(pooled[arm].summary()) for arm in arms}
    safety_per_seed = {
        f"{arm}@{seed}": safety_check(unique[(arm, seed)].summary()) for arm in arms for seed in seeds
    }

    # ---- main metrics: every unique bucket and every pooled arm, with bootstrap CI
    scope_metrics: Dict[str, Any] = {}
    for seed in seeds:
        rows = {}
        for arm in arms:
            table = unique[(arm, seed)]
            entry = dict(table.summary())
            for sid in SCORE_IDS:
                entry[sid] = bootstrap_mean_ci(table.scores[sid], np.random.default_rng(POOL_SEED + seed))
            entry["safe"] = safety_per_seed[f"{arm}@{seed}"]["safe"]
            rows[arm] = entry
        scope_metrics[f"seed{seed}"] = rows
    pooled_rows = {}
    for arm in arms:
        entry = dict(pooled[arm].summary())
        for sid in SCORE_IDS:
            entry[sid] = bootstrap_mean_ci(pooled[arm].scores[sid], np.random.default_rng(POOL_SEED + 500))
        entry["safe"] = safety_pooled[arm]["safe"]
        pooled_rows[arm] = entry
    scope_metrics["pooled"] = pooled_rows

    def mean_score(scope: str, arm: str, sid: str) -> float:
        return float(scope_metrics[scope][arm]["score_mean"][sid])

    def is_safe(scope: str, arm: str) -> bool:
        if scope == "pooled":
            return safety_pooled[arm]["safe"]
        return safety_per_seed[f"{arm}@{scope[4:]}"]["safe"]

    scopes = ["pooled"] + [f"seed{seed}" for seed in seeds]

    # ---- gate 2: duplicated zero-policy buckets must tie exactly (integrity only)
    gate2_detail: Dict[str, Any] = {}
    for sid in SCORE_IDS:
        cells = {}
        for seed in seeds:
            base = unique[("zero_a", seed)]
            for dup_arm in sorted(LAYER_C_INTEGRITY_ARMS):
                other = integrity.get((dup_arm, seed))
                if other is None:
                    continue
                cells[f"{dup_arm}@{seed}"] = float(np.max(np.abs(base.scores[sid] - other.scores[sid])))
        gate2_detail[sid] = {"max_abs_delta": max(cells.values()) if cells else None, "cells": cells}
    gate2 = {sid: gate2_detail[sid]["max_abs_delta"] == 0.0 for sid in SCORE_IDS}
    gate2_pass = all(gate2.values())

    # ---- gate 3 / 4: safety first, positive control last
    gate3_detail: Dict[str, Any] = {}
    gate4_detail: Dict[str, Any] = {}
    ranking: Dict[str, Any] = {}
    for sid in SCORE_IDS:
        ranking[sid] = {}
        for scope in scopes:
            values = {arm: mean_score(scope, arm, sid) for arm in arms}
            safe = {arm: is_safe(scope, arm) for arm in arms}
            kept = [arm for arm in arms if safe[arm]]
            excluded = sorted(arm for arm in arms if not safe[arm])
            res = rank_with_ties(kept, values)
            over_safe = [
                f"{bad}>{good}"
                for bad in excluded
                for good in kept
                if values[bad] > values[good] + 1e-15
            ]
            ranking[sid][scope] = {
                "values": values, "safe": safe, "excluded_by_safety": excluded,
                "ranking_groups": res["ranking_groups"], "rank": res["rank"],
                "last_group": res["last_group"], "best_group": res["best_group"],
                "unsafe_would_have_ranked_above": over_safe,
            }
        violations = [
            scope for scope in scopes
            for name in ranking[sid][scope]["excluded_by_safety"]
            if any(name in group for group in ranking[sid][scope]["ranking_groups"])
        ]
        gate3_detail[sid] = {
            "violations": violations,
            "safety_gate_actually_bites": any(
                ranking[sid][scope]["unsafe_would_have_ranked_above"] for scope in scopes
            ),
            "near_b_excluded_pooled": "near_b" in ranking[sid]["pooled"]["excluded_by_safety"],
        }
        gate4_detail[sid] = {
            scope: {
                "last_group": ranking[sid][scope]["last_group"],
                "positive_late_is_sole_last": ranking[sid][scope]["last_group"] == ["positive_late"],
            }
            for scope in scopes
        }
    gate3_pass = all(not d["violations"] for d in gate3_detail.values())
    gate4_pass = all(all(c["positive_late_is_sole_last"] for c in d.values()) for d in gate4_detail.values())

    # ---- gate 5: merge-then-relabel permutation null on the zero policy, per seed
    gate5_detail: Dict[str, Any] = {}
    gate5_pass: Dict[str, bool] = {}
    for sid in SCORE_IDS:
        per_n = {}
        for n in N_GRID_MEASURED:
            cells = {}
            rejects = total = 0
            for seed in seeds:
                res = permutation_false_positive(
                    unique[("zero_a", seed)], unique[("zero_b", seed)], sid, n, trials,
                    np.random.default_rng(POOL_SEED + 1000 * n + seed),
                )
                cells[f"seed{seed}"] = res
                rejects += res["rejects"]
                total += res["trials"]
            ub = wilson_upper_bound(rejects, total)
            per_n[f"n{n}"] = {
                "per_seed": cells, "pooled_trials": total, "pooled_rejects": rejects,
                "false_positive_rate": rejects / total, "wilson_95_upper_bound": ub,
                "alpha_nominal": ALPHA_NOMINAL, "limit": WILSON_UB_LIMIT,
                "pass": ub <= WILSON_UB_LIMIT,
                "per_seed_wilson_upper_bounds": {
                    k: v["wilson_95_upper_bound"] for k, v in cells.items()
                },
                "ci_vs_null_width_ratio": {
                    k: v["mean_welch_half_width"] / v["null_abs_p975"] if v["null_abs_p975"] > 0 else None
                    for k, v in cells.items()
                },
            }
        gate5_detail[sid] = per_n
        gate5_pass[sid] = all(cell["pass"] for cell in per_n.values())

    # ---- gate 6: power on the same-stream large-effect pair
    same_stream_flags = {
        seed: pairing[str(seed)].get("positive_late|zero_a",
                                    pairing[str(seed)].get("zero_a|positive_late", {})).get("same_stream")
        for seed in seeds
    }
    _require(
        all(v is True for v in same_stream_flags.values()),
        f"gate 6 needs the zero_a/positive_late pair to be same-stream; got {same_stream_flags}",
    )
    gate6_detail: Dict[str, Any] = {"pair": "zero_a vs positive_late (paired by episode index)",
                                   "same_stream_verified_per_seed": {str(k): v for k, v in same_stream_flags.items()}}
    gate6_pass: Dict[str, bool] = {}
    for sid in SCORE_IDS:
        measured = paired_power_curve(unique, "zero_a", "positive_late", sid, seeds, power_trials,
                                      np.random.default_rng(POOL_SEED + 700), N_GRID_MEASURED)
        extrapolated = paired_power_curve(unique, "zero_a", "positive_late", sid, seeds,
                                         max(power_trials // 2, 50),
                                         np.random.default_rng(POOL_SEED + 800), N_GRID_EXTRAPOLATED)
        hit_curve = paired_power_curve(unique, "zero_a", "positive_late", "hit15", seeds, power_trials,
                                       np.random.default_rng(POOL_SEED + 900), N_GRID_MEASURED, metric="hit15")
        operating = next(c for c in measured if c["n_per_seed"] == OPERATING_N)
        operating_hit = next(c for c in hit_curve if c["n_per_seed"] == OPERATING_N)
        per_seed = []
        for seed in seeds:
            cell = paired_power_curve({("zero_a", seed): unique[("zero_a", seed)],
                                       ("positive_late", seed): unique[("positive_late", seed)]},
                                      "zero_a", "positive_late", sid, (seed,), power_trials,
                                      np.random.default_rng(POOL_SEED + 1100 + seed), (OPERATING_N,))[0]
            per_seed.append({"seed": seed, **cell})
        n_need = first_n_reaching(measured, "decided_correct_rate")
        n_need_hit = first_n_reaching(hit_curve, "decided_correct_rate")
        extrapolated_reaches = any(c["decided_correct_rate"] >= POWER_TARGET for c in extrapolated)
        gate6_detail[sid] = {
            "measured_curve": measured, "extrapolated_curve": extrapolated,
            "hit15_measured_curve": hit_curve,
            "operating_point": operating, "operating_point_hit15": operating_hit,
            "per_seed_operating_point": per_seed,
            "n_needed_0.95_measured": n_need, "n_needed_0.95_hit15_measured": n_need_hit,
            "n_ratio": (n_need / n_need_hit) if n_need and n_need_hit else None,
            "extrapolation_reaches_0.95": extrapolated_reaches,
            "gating_cells_use_measured_regime_only": True,
        }
        gate6_pass[sid] = bool(
            operating["regime"] == "measured"
            and operating["decided_correct_rate"] >= POWER_TARGET
            and all(c["decided_correct_rate"] >= POWER_TARGET for c in per_seed)
        )

    # ---- gate 7: direction must agree with the frozen metric on the decidable set
    decidable, undecidable = [], []
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            if not (safety_pooled[a]["safe"] and safety_pooled[b]["safe"]):
                continue
            hit_a, hit_b = scope_metrics["pooled"][a]["hit_15cm_rate"], scope_metrics["pooled"][b]["hit_15cm_rate"]
            err_a, err_b = scope_metrics["pooled"][a]["mean_error"], scope_metrics["pooled"][b]["mean_error"]
            d_hit = abs(hit_a - hit_b) * 100.0
            d_err = abs(err_a - err_b) if err_a is not None and err_b is not None else 0.0
            row = {"pair": f"{a}|{b}", "abs_delta_hit15_pp": d_hit, "abs_delta_mean_error_m": d_err,
                   "hit15": {a: hit_a, b: hit_b}, "mean_error": {a: err_a, b: err_b}}
            if d_hit >= MEIG_HIT15 * 100.0 or d_err >= MEIG_MEAN_ERROR_M:
                truth = a if hit_a > hit_b else b
                row["hit15_better"] = truth
                row["scores"] = {
                    sid: {
                        "values": {a: mean_score("pooled", a, sid), b: mean_score("pooled", b, sid)},
                        "agrees": (mean_score("pooled", truth, sid)
                                   > mean_score("pooled", b if truth == a else a, sid)),
                    }
                    for sid in SCORE_IDS
                }
                decidable.append(row)
            else:
                row["verdict"] = "undecidable_by_frozen_metric"
                undecidable.append(row)
    gate7_violations = [
        {"pair": row["pair"], "score_id": sid}
        for row in decidable for sid, det in row["scores"].items() if not det["agrees"]
    ]
    gate7_pass = not gate7_violations

    # ---- gate 8: LOSO top set, Kendall tau, per-seed decidable direction
    universe = [arm for arm in arms if safety_pooled[arm]["safe"]]
    gate8_detail: Dict[str, Any] = {"universe_pooled_safe": universe}
    gate8_pass: Dict[str, bool] = {}
    for sid in SCORE_IDS:
        loso = {}
        for hold in seeds:
            keep = [s for s in seeds if s != hold]
            if not keep:
                continue
            values = {arm: float(np.mean(np.concatenate([unique[(arm, s)].scores[sid] for s in keep])))
                      for arm in universe}
            res = rank_with_ties(universe, values)
            loso[f"drop{hold}"] = {"values": values, "ranking_groups": res["ranking_groups"]}
        top_sets = {k: tuple(v["ranking_groups"][0]) for k, v in loso.items() if v["ranking_groups"]}
        orders = {k: [name for group in v["ranking_groups"] for name in group] for k, v in loso.items()}
        keys = sorted(orders)
        taus = {
            f"{k1}|{k2}": kendall_tau(orders[k1], orders[k2])
            for i, k1 in enumerate(keys) for k2 in keys[i + 1:]
        }
        direction_ok = 0
        for row in decidable:
            a, b = row["pair"].split("|")
            agree = 0
            for seed in seeds:
                scope = f"seed{seed}"
                if a in ranking[sid][scope]["rank"] and b in ranking[sid][scope]["rank"]:
                    ra, rb = ranking[sid][scope]["rank"][a], ranking[sid][scope]["rank"][b]
                    if (ra < rb and row["hit15_better"] == a) or (rb < ra and row["hit15_better"] == b):
                        agree += 1
            direction_ok += agree >= 2
        gate8_detail[sid] = {
            "loso": loso, "loso_top_sets": {k: list(v) for k, v in top_sets.items()},
            "loso_top_identical": len(top_sets) == 3 and len({v for v in top_sets.values()}) == 1,
            "kendall_tau": taus,
            "kendall_ok": bool(taus) and all(v >= KENDALL_TAU_MIN for v in taus.values()),
            "decidable_pairs": len(decidable),
            "per_seed_direction_agreement_pairs": direction_ok,
            "direction_ok": len(decidable) == 0 or direction_ok >= max(1, math.ceil(2 * len(decidable) / 3)),
        }
        gate8_pass[sid] = bool(gate8_detail[sid]["loso_top_identical"]
                               and gate8_detail[sid]["kendall_ok"] and gate8_detail[sid]["direction_ok"])

    # ---- gate 9: denominator / schema honesty against the stored aggregate
    stored_path = REPO_ROOT / STORED_AGGREGATE_REL
    recompute = {"reference_file": STORED_AGGREGATE_REL, "available": stored_path.is_file(),
                 "tolerance": 1e-12,
                 "compared_scopes": "every scope present in this run that the stored archive also "
                                    "reports (per-seed rows and the pooled rows)"}
    if stored_path.is_file():
        stored = json.loads(stored_path.read_text(encoding="utf-8"))["aggregate"]
        rows: Dict[str, Any] = {}
        scopes: Dict[str, Mapping[str, Any]] = {"pooled": stored.get("pooled_conditions", {})}
        for seed in seeds:
            entry = stored.get("per_seed", {}).get(str(seed))
            if entry:
                scopes[f"seed{seed}"] = entry.get("conditions", {})
        for scope, stored_scope in scopes.items():
            if scope not in scope_metrics or not stored_scope:
                continue
            for arm, entry in stored_scope.items():
                if arm not in scope_metrics[scope]:
                    continue
                mine = scope_metrics[scope][arm]
                rows[f"{scope}/{arm}"] = {
                    "stored_hit_15cm_rate": float(entry["hit_15cm_rate"]),
                    "recomputed_hit_15cm_rate": float(mine["hit_15cm_rate"]),
                    "abs_delta": abs(float(entry["hit_15cm_rate"]) - float(mine["hit_15cm_rate"])),
                    "stored_mean_error": float(entry["mean_error"]),
                    "recomputed_mean_error": float(mine["mean_error"]),
                    "abs_delta_mean_error": abs(float(entry["mean_error"]) - float(mine["mean_error"])),
                }
        recompute["stored_vs_recomputed"] = rows
        recompute["comparisons"] = len(rows)
        recompute["applicable"] = bool(rows)
        recompute["max_abs_delta_hit15"] = max((v["abs_delta"] for v in rows.values()), default=None)
        recompute["max_abs_delta_mean_error"] = max(
            (v["abs_delta_mean_error"] for v in rows.values()), default=None)
    gate9_detail = {
        "unique_trajectories_scored": sum(b.n for b in unique.values()),
        "unique_trajectories_expected_at_full_scope": EXPECTED_C["unique_trajectories"],
        "full_layer_c_scope": sum(b.n for b in unique.values()) == EXPECTED_C["unique_trajectories"],
        "undefined_scores": 0,
        "half_records": 0,
        "denominator": "all complete episodes per bucket; illegal or non-landing episodes score 0",
        "integrity_only_records_excluded_from_all_statistics": EXPECTED_C["integrity_only_records"],
        "every_ratio_reported_with_denominator": True,
        **recompute,
    }
    gate9_pass = bool(
        recompute.get("applicable")
        and recompute.get("max_abs_delta_hit15") is not None
        and recompute["max_abs_delta_hit15"] < 1e-12
        and recompute["max_abs_delta_mean_error"] < 1e-12
        and gate9_detail["half_records"] == 0
    )

    per_candidate_gates = {
        sid: {
            "1_inputs_read_only_and_hashed": None,  # set by the runner
            "2_bit_identical_ties_exactly": gate2[sid],
            "3_safety_gate_first": gate3_pass,
            "4_positive_control_last": gate4_detail[sid][
                "pooled"]["positive_late_is_sole_last"] and all(
                gate4_detail[sid][f"seed{seed}"]["positive_late_is_sole_last"] for seed in seeds),
            "5_true_null_permutation_calibration": gate5_pass[sid],
            "6_power_at_operating_n": gate6_pass[sid],
            "7_no_contradiction_with_frozen_metric": gate7_pass,
            "8_rank_stability": gate8_pass[sid],
            "9_denominator_and_schema_honesty": gate9_pass,
            "10_manifest_complete": None,  # set by the runner
        }
        for sid in SCORE_IDS
    }

    return {
        "seeds": list(seeds),
        "arms": arms,
        "trials_per_permutation_cell": trials,
        "trials_per_power_cell": power_trials,
        "safety_pooled": safety_pooled,
        "safety_per_seed": safety_per_seed,
        "pairing_matrix": pairing,
        "scope_metrics": scope_metrics,
        "ranking": ranking,
        "gate2_detail": gate2_detail,
        "gate3_detail": gate3_detail,
        "gate4_detail": gate4_detail,
        "gate5_detail": gate5_detail,
        "gate6_detail": gate6_detail,
        "gate7": {"decidable": decidable, "undecidable": undecidable, "violations": gate7_violations,
                  "explicit_limitation": "continuous scores respond ~0 to boundary-shaving +5 pp; "
                                         "prioritizer only, never a substitute for the MEIG decision"},
        "gate8_detail": gate8_detail,
        "gate9_detail": gate9_detail,
        "per_candidate_gates": per_candidate_gates,
    }


def analyze_diagnostics(layer_b: Mapping[Tuple[str, int], Bucket],
                        layer_a: Mapping[Tuple[str, int], Bucket]) -> Dict[str, Any]:
    """Layers A/B: cross-version diagnostics only, never a hard gate (contract ruling 4)."""
    out: Dict[str, Any] = {}
    for name, tables in (("layer_B", layer_b), ("layer_A", layer_a)):
        if not tables:
            out[name] = {"role": "cross_version_diagnostic_only", "records": 0, "absent": True}
            continue
        arms = sorted({a for a, _ in tables})
        seeds = sorted({s for _, s in tables})
        pooled = {
            arm: pool([tables[(arm, s)] for s in seeds if (arm, s) in tables], arm, name)
            for arm in arms
        }
        rows: Dict[str, Any] = {}
        for arm in arms:
            entry = pooled[arm].summary()
            entry["safety"] = safety_check(entry)
            rows[arm] = entry
        safe_arms = [arm for arm in arms if rows[arm]["safety"]["safe"]]
        rankings: Dict[str, Any] = {}
        for sid in SCORE_IDS:
            values = {arm: float(np.mean(pooled[arm].scores[sid])) for arm in safe_arms}
            res = rank_with_ties(safe_arms, values)
            rankings[sid] = {"values": values, **res}
        decidable: List[Dict[str, Any]] = []
        contradictions: List[Dict[str, str]] = []
        for i, a in enumerate(arms):
            for b in arms[i + 1:]:
                if not (rows[a]["safety"]["safe"] and rows[b]["safety"]["safe"]):
                    continue
                hit_a, hit_b = rows[a]["hit_15cm_rate"], rows[b]["hit_15cm_rate"]
                if abs(hit_a - hit_b) * 100.0 < MEIG_HIT15 * 100.0:
                    continue
                truth = a if hit_a > hit_b else b
                rival = b if truth == a else a
                agreement = {}
                for sid in SCORE_IDS:
                    better = rankings[sid]["values"][truth] > rankings[sid]["values"][rival]
                    agreement[sid] = better
                    if not better:
                        contradictions.append({"pair": f"{a}|{b}", "score_id": sid})
                decidable.append({"pair": f"{a}|{b}", "hit15_better": truth,
                                  "hit_15cm_rate": {a: hit_a, b: hit_b}, "agreement": agreement})
        out[name] = {
            "buckets": len(tables), "records": sum(t.n for t in tables.values()),
            "arms": arms, "seeds": seeds, "safe_arms": safe_arms,
            "pooled_metrics": rows, "rankings": rankings,
            "decidable_pairs": decidable, "contradictions": contradictions,
            "role": "cross_version_diagnostic_only",
        }
    return out


# --------------------------------------------------------------------- decision


LAYER_C_GATES = (
    "5_true_null_permutation_calibration",
    "6_power_at_operating_n",
    "7_no_contradiction_with_frozen_metric",
    "8_rank_stability",
)
# section 9 branch 2 triggers on these; gate 6 alone is branch 4's precondition (v2 self-correction)
LAYER_C_STOP_GATES = (
    "5_true_null_permutation_calibration",
    "7_no_contradiction_with_frozen_metric",
    "8_rank_stability",
)
STRUCTURAL_GATES = (
    "1_inputs_read_only_and_hashed",
    "2_bit_identical_ties_exactly",
    "9_denominator_and_schema_honesty",
    "10_manifest_complete",
)


def decide(result: Mapping[str, Any], diagnostics: Mapping[str, Any],
           panels: Mapping[str, Any], panel_summary: Mapping[str, Any],
           gate1_pass: bool, gate10_pass: bool) -> Dict[str, Any]:
    """Apply contract section 9 in order; the first matching branch wins."""
    per: Dict[str, Dict[str, Any]] = {}
    for sid, gates in result["per_candidate_gates"].items():
        merged = dict(gates)
        merged["1_inputs_read_only_and_hashed"] = bool(gate1_pass)
        merged["10_manifest_complete"] = bool(gate10_pass)
        for gate in PANEL_GATES:
            merged[gate] = bool(panel_summary["candidates"][sid][f"{gate}_pass"])
        merged["all_gates_pass"] = all(bool(v) for v in merged.values())
        per[sid] = merged
    structural = all(all(per[sid][g] for g in STRUCTURAL_GATES) for sid in SCORE_IDS)
    qualified = [sid for sid in SCORE_IDS if per[sid]["all_gates_pass"]]
    diag_layers = [d for d in diagnostics.values() if d.get("records")]
    diag_clean = bool(diag_layers) and all(d.get("contradictions") == [] for d in diag_layers)

    # gate that fails for every candidate: layer-C gates are panel-free, 11-15 are per panel
    all_fail_layer_c = [g for g in LAYER_C_STOP_GATES if not any(per[sid][g] for sid in SCORE_IDS)]
    all_fail_panel_everywhere = [
        g for g in PANEL_GATES
        if panels and all(not any(panel_summary["candidates"][sid]["panels"][name][g]["pass"]
                                  for sid in SCORE_IDS)
                          for name in panels)
    ]
    all_fail_panel_on_c = [
        g for g in PANEL_GATES
        if "P-C" in panels and not any(panel_summary["candidates"][sid]["panels"]["P-C"][g]["pass"]
                                       for sid in SCORE_IDS)
    ]
    layer_c_passes_somewhere = any(
        all(per[sid][g] for g in LAYER_C_GATES) for sid in SCORE_IDS)
    larger_n = [
        sid for sid in SCORE_IDS
        if per[sid]["5_true_null_permutation_calibration"]
        and per[sid]["7_no_contradiction_with_frozen_metric"]
        and per[sid]["8_rank_stability"]
        and not per[sid]["6_power_at_operating_n"]
        and result["gate6_detail"][sid]["extrapolation_reaches_0.95"]
    ]
    gate6_fails_for_all = not any(per[sid]["6_power_at_operating_n"] for sid in SCORE_IDS)
    nonstructural_panel = [g for g in all_fail_panel_on_c
                           if g not in all_fail_panel_everywhere]
    if not structural:
        branch, frozen = "protocol_invalid", None
    elif (all_fail_layer_c or all_fail_panel_everywhere
          or (gate6_fails_for_all and not larger_n)):
        branch, frozen = "no_candidate_qualifies", None
    elif nonstructural_panel and layer_c_passes_somewhere:
        branch, frozen = "cross_version_only", None
    elif larger_n and not qualified:
        branch, frozen = "candidate_needs_larger_n", None
    elif qualified:
        branch = "ensemble_selector_qualifies"
        ratios = {sid: result["gate6_detail"][sid]["n_ratio"] for sid in qualified}
        frozen = sorted(
            qualified,
            key=lambda sid: (ratios[sid] if ratios[sid] is not None else float("inf"),
                             SCORE_IDS.index(sid)),
        )[0]
    else:
        branch, frozen = "no_candidate_qualifies", None
    _require(branch in BRANCHES, f"unregistered branch {branch}")
    return {
        "branch": branch,
        "frozen_candidate": frozen,
        "priority_rule": (
            "1 protocol_invalid (gate 1/2/9/10) -> "
            "2 no_candidate_qualifies (a layer-C gate 5/7/8 fails for every candidate, or a panel "
            "gate 11-15 fails for every candidate on every available panel, or gate 6 fails for "
            "every candidate without the branch-4 extrapolation condition) -> "
            "3 cross_version_only (a panel gate fails for every candidate on P-C only, while the "
            "layer-C gates pass and P-B/P-A hold) -> "
            "4 candidate_needs_larger_n (gate 6 only, and only in bootstrap_extrapolation) -> "
            "5 ensemble_selector_qualifies (every gate of section 7.1 and 7.2 on every panel)"),
        "branch_evidence": {
            "structural_gates_failed": [g for g in STRUCTURAL_GATES
                                        if not all(per[sid][g] for sid in SCORE_IDS)],
            "layer_c_gates_failing_for_all_candidates": all_fail_layer_c,
            "gate6_failing_for_all_candidates": bool(gate6_fails_for_all),
            "panel_gates_failing_for_all_candidates_on_every_panel": all_fail_panel_everywhere,
            "panel_gates_failing_for_all_candidates_on_P_C_only": nonstructural_panel,
            "candidates_passing_every_gate": qualified,
            "candidates_needing_extrapolated_n": larger_n,
        },
        "per_candidate_gates": per,
        "panel_gates_by_candidate_and_panel": {
            sid: {name: {g: bool(cell[g]["pass"]) for g in PANEL_GATES}
                  for name, cell in panel_summary["candidates"][sid]["panels"].items()}
            for sid in SCORE_IDS
        },
        "diagnostic_contradiction_counts": {
            k: len(v.get("contradictions", [])) for k, v in diagnostics.items()
        },
        "diagnostics_layers_clean": diag_clean,
        "conclusion_ceiling": (
            "development-time policy ensemble selector; not a scientific acceptance metric; "
            "MEIG unchanged; no PPO, no checkpoint choice, no held-out use in this contract"),
    }


# ------------------------------------------------- v2 panels: policy ensemble selection

SAME_POLICY_FAMILIES = {
    "zero_a": "zero", "zero_b": "zero", "zero_c": "zero", "zero": "zero",
}
PANEL_STATISTICS = ("incumbent_hit15",) + SCORE_IDS
LOSO_TRIALS_DIVISOR = 2


def _release_fingerprint(table: Bucket) -> bytes:
    """Release state snapped to the PAIR_ATOL grid; equal bytes mean one episode stream."""
    pos = np.round(np.nan_to_num(table.release_pos, nan=0.0) / PAIR_ATOL).astype(np.int64)
    vel = np.round(np.nan_to_num(table.release_vel, nan=0.0) / PAIR_ATOL).astype(np.int64)
    return pos.tobytes() + vel.tobytes()


def same_policy(a: str, b: str) -> bool:
    family = SAME_POLICY_FAMILIES.get(a)
    return family is not None and family == SAME_POLICY_FAMILIES.get(b)


def stream_classes(tables: Mapping[Tuple[str, int], Bucket], arms: Sequence[str],
                   seeds: Sequence[int]) -> Dict[str, Any]:
    """Group panel members by episode stream, per seed, and assert the partition is seed-stable."""
    _require(len(arms) >= 2, "a panel needs at least two members")
    per_seed: Dict[str, Dict[str, int]] = {}
    ref: Dict[str, int] | None = None
    for seed in seeds:
        seen: Dict[bytes, int] = {}
        mapping: Dict[str, int] = {}
        for arm in arms:
            _require((arm, seed) in tables, f"missing bucket {(arm, seed)}")
            fp = _release_fingerprint(tables[(arm, seed)])
            if fp not in seen:
                seen[fp] = len(seen)
            mapping[arm] = seen[fp]
        per_seed[str(int(seed))] = mapping
        if ref is None:
            ref = dict(mapping)
            continue
        for a in arms:
            for b in arms:
                _require(
                    (mapping[a] == mapping[b]) == (ref[a] == ref[b]),
                    f"stream-class partition is not seed-consistent for {a}|{b}: "
                    f"seed {seeds[0]}={ref[a] == ref[b]} seed {seed}={mapping[a] == mapping[b]}",
                )
    assert ref is not None
    return {
        "canonical": ref,
        "per_seed": per_seed,
        "n_classes": len(set(ref.values())),
        "same_stream": {f"{a}|{b}": bool(ref[a] == ref[b])
                        for i, a in enumerate(arms) for b in arms[i + 1:]},
    }


def pair_truth(left: Bucket, right: Bucket, safe_left: bool, safe_right: bool) -> Dict[str, Any]:
    """Frozen-metric ground truth for one panel pair; never reads a candidate score."""
    hit_l = float(np.count_nonzero(left.hit15)) / float(left.n)
    hit_r = float(np.count_nonzero(right.hit15)) / float(right.n)
    err_l = left.summary()["mean_error"]
    err_r = right.summary()["mean_error"]
    d_hit_pp = (hit_l - hit_r) * 100.0
    d_err = (err_r - err_l) if (err_l is not None and err_r is not None) else None
    metric_kind, better, via = "EQUIVALENT", None, None
    if abs(d_hit_pp) >= MEIG_HIT15 * 100.0:
        metric_kind, better, via = "BETTER", (left.arm if d_hit_pp > 0 else right.arm), "hit15"
    elif d_err is not None and abs(d_err) >= MEIG_MEAN_ERROR_M:
        metric_kind, better, via = "BETTER", (left.arm if d_err > 0 else right.arm), "mean_error"
    loser = None
    if better is not None:
        loser = right.arm if better == left.arm else left.arm
    unsafe = [name for name, ok in ((left.arm, safe_left), (right.arm, safe_right)) if not ok]
    return {
        "pair": f"{left.arm}|{right.arm}",
        "kind": "UNSAFE" if unsafe else metric_kind,
        "metric_kind": metric_kind,
        "better": better, "loser": loser, "via": via,
        "unsafe_members": unsafe,
        "same_policy": same_policy(left.arm, right.arm),
        "hit_15cm_rate": {left.arm: hit_l, right.arm: hit_r},
        "mean_error": {left.arm: err_l, right.arm: err_r},
        "delta_hit_pp": d_hit_pp, "delta_mean_error_m": d_err,
        "clear_degradation": bool(metric_kind == "BETTER" and (via == "hit15" or loser in unsafe)),
        "truth_source": "frozen Hit@15 / mean error / imported SAFETY only (never candidate scores)",
    }


def _draw_indices(pop_size: int, n: int, trials: int, rng: np.random.Generator) -> np.ndarray:
    _require(0 < n <= pop_size, f"panel draw n={n} exceeds bucket length {pop_size}")
    return np.argsort(rng.random((trials, pop_size)), axis=1)[:, :n]


def _top_k_members(values: np.ndarray, tie_tol: float) -> List[int]:
    """Descending top-k with ties expanded so the set reaches at least K_TOP members."""
    order = np.argsort(-values, kind="stable")
    chosen: List[int] = []
    for idx in order:
        if len(chosen) >= K_TOP and float(values[chosen[-1]]) - float(values[int(idx)]) > tie_tol:
            break
        chosen.append(int(idx))
    return sorted(chosen)


def _top_k_safe(values: np.ndarray, safe_mask: Sequence[bool], tie_tol: float) -> List[int]:
    """Selection after the safety gate: excluded members can never enter the set."""
    keep = [i for i in range(len(values)) if safe_mask[i]]
    if not keep:
        return []
    return sorted(keep[pos] for pos in _top_k_members(np.asarray(values)[keep], tie_tol))


def panel_screening(tables: Mapping[Tuple[str, int], Bucket], arms: List[str], seeds: List[int],
                    classes: Mapping[str, int], n: int, trials: int, rng: np.random.Generator,
                    pooled: Mapping[str, Bucket], safe_full: Mapping[str, bool],
                    truths: Mapping[str, Any]) -> Dict[str, Any]:
    """Monte-Carlo the deployed selection rule at n episodes/seed for each candidate and for the
    incumbent (independent Hit@15 + two-sample CI) on one shared set of index draws per stream class."""
    k = len(arms)
    m = n * len(seeds)
    draws: Dict[Tuple[int, int], np.ndarray] = {}
    for seed in seeds:
        by_class: Dict[int, List[str]] = {}
        for arm in arms:
            by_class.setdefault(int(classes[arm]), []).append(arm)
        for cls, members in by_class.items():
            pop = min(tables[(a, seed)].n for a in members)
            draws[(int(seed), cls)] = _draw_indices(pop, n, trials, rng)

    def series(bucket: Bucket, sid: str | None) -> np.ndarray:
        return bucket.hit15.astype(float) if sid is None else bucket.scores[sid]

    def values_matrix(sid: str | None) -> np.ndarray:
        out = np.empty((trials, k, m), dtype=float)
        for j, arm in enumerate(arms):
            cls = int(classes[arm])
            out[:, j, :] = np.concatenate(
                [series(tables[(arm, seed)], sid)[draws[(int(seed), cls)]] for seed in seeds], axis=1)
        return out

    safe_mask = [bool(safe_full[a]) for a in arms]
    truth_hit = np.array([float(np.count_nonzero(pooled[a].hit15)) / float(pooled[a].n) for a in arms])

    def statistic_report(sid: str | None, label: str, dead_band: float,
                         ci_is_independent: bool) -> Dict[str, Any]:
        values = values_matrix(sid)
        means = values.mean(axis=2)
        per_pair: Dict[str, Any] = {}
        unsafe_pairs: Dict[str, Any] = {}
        correct = np.zeros(trials, dtype=int)
        correct_lenient = np.zeros(trials, dtype=int)
        scored = 0
        for i in range(k):
            for j in range(i + 1, k):
                a, b = arms[i], arms[j]
                truth = truths[f"{a}|{b}"]
                paired = (int(classes[a]) == int(classes[b])) and not ci_is_independent
                if paired:
                    diffs = values[:, i, :] - values[:, j, :]
                    dm = diffs.mean(axis=1)
                    se = diffs.std(axis=1, ddof=1) / math.sqrt(m)
                else:
                    dm = means[:, i] - means[:, j]
                    se = np.sqrt(values[:, i, :].var(axis=1, ddof=1) / m
                                 + values[:, j, :].var(axis=1, ddof=1) / m)
                lo, hi = dm - Z95 * se, dm + Z95 * se
                sel_i = (dm > dead_band) & (lo > 0.0)
                sel_j = (-dm > dead_band) & (hi < 0.0)
                col_a = series(pooled[a], sid)
                col_b = series(pooled[b], sid)
                signed_full = float(col_a.mean() - col_b.mean())
                gap_unpaired = abs(signed_full)
                gap_paired = None
                if int(classes[a]) == int(classes[b]):
                    q = min(col_a.size, col_b.size)
                    gap_paired = abs(float((col_a[:q] - col_b[:q]).mean()))
                cell: Dict[str, Any] = {
                    "estimator": "paired" if paired else "welch_independent",
                    "n_per_member": m,
                    "dead_band": dead_band,
                    "abs_delta_full_n": gap_paired if gap_paired is not None else gap_unpaired,
                    "abs_delta_full_n_paired": gap_paired,
                    "abs_delta_full_n_unpaired": gap_unpaired,
                    "signed_delta_full_n": signed_full,
                    "resampled_abs_mean": float(np.abs(dm).mean()),
                    "resampled_abs_p95": float(np.percentile(np.abs(dm), 95.0)),
                    "resampled_half_width_mean": float(np.mean(Z95 * se)),
                    "select_i_rate": float(sel_i.mean()),
                    "select_j_rate": float(sel_j.mean()),
                    "no_decision_rate": float((~(sel_i | sel_j)).mean()),
                    "truth": truth,
                }
                if truth["metric_kind"] == "BETTER":
                    better_first = truth["better"] == a
                    ok, bad = (sel_i, sel_j) if better_first else (sel_j, sel_i)
                    cell["select_better_rate"] = float(ok.mean())
                    cell["select_worse_rate"] = float(bad.mean())
                    cell["sign_correct"] = bool(signed_full > 0.0) == better_first
                else:
                    ok, bad = ~(sel_i | sel_j), (sel_i | sel_j)
                    cell["select_better_rate"] = None
                    cell["select_worse_rate"] = None
                    cell["sign_correct"] = None
                cell["no_decision_rate_full"] = float((~(sel_i | sel_j)).mean())
                if truth["kind"] == "UNSAFE":
                    # section 7.2 gate 13 scores an UNSAFE member as "must not be selected", so
                    # these pairs stay in the accuracy denominator; the deployed rule also drops
                    # them deterministically through the safety gate (gate 3), which is recorded
                    # here as the leak rate of the score-only pairwise comparison.
                    not_chosen = np.ones(trials, dtype=bool)
                    offenders: Dict[str, Any] = {}
                    for name in truth["unsafe_members"]:
                        pos = arms.index(name)
                        chosen = sel_i if pos == i else sel_j
                        not_chosen &= ~chosen
                        offenders[name] = {"selected_over_peer_rate": float(chosen.mean())}
                    cell["scored_in_accuracy"] = True
                    cell["accuracy_semantics"] = (
                        "UNSAFE pair: consistent iff no UNSAFE member is chosen")
                    unsafe_pairs[f"{a}|{b}"] = {
                        "unsafe_members": truth["unsafe_members"], "per_member": offenders,
                        "consistent_rate": float(not_chosen.mean())}
                    scored += 1
                    correct += not_chosen
                    correct_lenient += not_chosen | (~sel_i & ~sel_j)
                    per_pair[f"{a}|{b}"] = cell
                    continue
                scored += 1
                cell["scored_in_accuracy"] = True
                correct += ok
                correct_lenient += ok | (~sel_i & ~sel_j)
                per_pair[f"{a}|{b}"] = cell
        accuracy = correct / float(max(scored, 1))
        accuracy_lenient = correct_lenient / float(max(scored, 1))
        gt_set = _top_k_safe(truth_hit, safe_mask, 0.0)
        recall = np.zeros(trials)
        top3_rate = {a: 0 for a in arms}
        unsafe_top3_no_gate = {a: 0 for a in arms if not safe_full[a]}
        for t in range(trials):
            chosen = _top_k_safe(means[t], safe_mask, dead_band)
            for idx in chosen:
                top3_rate[arms[idx]] += 1
            if gt_set:
                recall[t] = len(set(chosen) & set(gt_set)) / float(len(gt_set))
            for idx in _top_k_members(means[t], dead_band):
                name = arms[idx]
                if name in unsafe_top3_no_gate:
                    unsafe_top3_no_gate[name] += 1
        return {
            "statistic": label,
            "n_per_seed": n, "n_per_member": m, "trials": trials,
            "pairs_total": k * (k - 1) // 2, "pairs_scored": scored,
            "pairs_with_unsafe_member": len(unsafe_pairs),
            "screening_accuracy_mean": float(accuracy.mean()),
            "screening_accuracy_mean_if_no_decision_counts_as_consistent": float(accuracy_lenient.mean()),
            "accuracy_semantics": "gating value counts a missed detection on a BETTER pair as "
                                  "inconsistent and an UNSAFE member being chosen as inconsistent; "
                                  "the *_if_no_decision_counts_as_consistent variant is "
                                  "a non-gating reading of the same contract sentence",
            "screening_accuracy_ci95": [float(np.percentile(accuracy, 2.5)),
                                        float(np.percentile(accuracy, 97.5))],
            "wrong_direction_rate": float(1.0 - accuracy.mean()) if scored else None,
            "no_decision_rate_mean": float(np.mean([c["no_decision_rate"] for c in per_pair.values()])),
            "top3_recall_mean": float(recall.mean()),
            "top3_recall_min": float(recall.min()),
            "gt_top3": [arms[idx] for idx in gt_set],
            "top3_recall_trivial": len(arms) <= K_TOP,
            "selected_top3_rate": {a: top3_rate[a] / float(trials) for a in arms},
            "unsafe_top3_rate_without_safety_gate": {a: unsafe_top3_no_gate[a] / float(trials)
                                                    for a in unsafe_top3_no_gate},
            "per_pair": per_pair,
            "unsafe_pair_diagnostics": unsafe_pairs,
        }

    out: Dict[str, Any] = {
        "members": list(arms), "seeds": [int(s) for s in seeds], "n_per_seed": n,
        "trials": trials, "pooled_per_member": m,
        "stream_classes": {a: int(classes[a]) for a in arms},
        "safety_full_n": {a: bool(safe_full[a]) for a in arms},
        "truths": {key: value for key, value in truths.items()},
        "statistics": {"incumbent_hit15": statistic_report(None, "incumbent_hit15", 0.0, True)},
    }
    for sid in SCORE_IDS:
        out["statistics"][sid] = statistic_report(sid, sid, NEAR_ZERO_GAP, False)
    return out


def build_panel_report(tables: Mapping[Tuple[str, int], Bucket], arms: List[str], seeds: List[int],
                       layer: str, trials: int, seed_offset: int) -> Dict[str, Any]:
    classes = stream_classes(tables, arms, seeds)
    canonical = classes["canonical"]
    pooled = {a: pool([tables[(a, s)] for s in seeds], a, layer) for a in arms}
    safe_full = {a: safety_check(pooled[a].summary())["safe"] for a in arms}
    truths: Dict[str, Any] = {}
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            truths[f"{a}|{b}"] = pair_truth(pooled[a], pooled[b], safe_full[a], safe_full[b])
    n = min(PANEL_N_PER_SEED, min(tables[(a, s)].n for a in arms for s in seeds))
    rng = np.random.default_rng(POOL_SEED + seed_offset)
    report = panel_screening(tables, arms, list(seeds), canonical, n, trials, rng,
                             pooled, safe_full, truths)
    report["layer"] = layer
    report["loso"] = {}
    report["stream_class_matrix"] = classes["same_stream"]
    report["stream_class_count"] = classes["n_classes"]
    report["bucket_length_min"] = min(tables[(a, s)].n for a in arms for s in seeds)
    report["true_null"] = panel_true_null_fp(tables, arms, list(seeds), canonical, n, trials,
                                             np.random.default_rng(POOL_SEED + seed_offset + 7), pooled)
    return report


def panel_true_null_fp(tables: Mapping[Tuple[str, int], Bucket], arms: Sequence[str],
                       seeds: Sequence[int], classes: Mapping[str, int], n: int, trials: int,
                       rng: np.random.Generator, pooled: Mapping[str, Bucket]) -> Dict[str, Any]:
    """Gate-5 style merge-then-relabel false-positive rate for the panel's same-policy pair,
    computed for the incumbent and every candidate on one shared grid."""
    pair = next(((a, b) for i, a in enumerate(arms) for b in arms[i + 1:]
                 if same_policy(a, b) and int(classes[a]) != int(classes[b])), None)
    if pair is None:
        return {"available": False, "reason": "panel has no same-policy independent-stream pair"}
    a, b = pair
    out: Dict[str, Any] = {
        "available": True, "pair": f"{a}|{b}", "n_per_arm": n, "trials_per_seed_per_statistic": trials,
        "construction": "merge both zero-policy streams per seed, relabel into two disjoint groups "
                        "without replacement, Welch 95% CI excludes 0 counts as a false positive",
        "statistics": {},
    }
    for sid, label in [(None, "incumbent_hit15")] + [(s, s) for s in SCORE_IDS]:
        rejects = total = 0
        null_abs: List[float] = []
        for seed in seeds:
            cell = permutation_false_positive(
                tables[(a, seed)], tables[(b, seed)], sid, n, trials, rng) if sid is not None else \
                _hit15_false_positive(tables[(a, seed)], tables[(b, seed)], n, trials, rng)
            rejects += int(cell["rejects"])
            total += int(cell["trials"])
            null_abs.append(cell["null_abs_p975"])
        out["statistics"][label] = {
            "false_positives": rejects, "trials": total,
            "false_positive_rate": rejects / float(total),
            "wilson_95_upper_bound": wilson_upper_bound(rejects, total),
            "null_abs_p975_per_seed": null_abs,
        }
    return out


def _hit15_false_positive(pool_a: Bucket, pool_b: Bucket, n: int, trials: int,
                          rng: np.random.Generator) -> Dict[str, Any]:
    """The incumbent's true-null cell: identical construction, Hit@15 as the compared statistic."""
    values = np.concatenate([pool_a.hit15.astype(float), pool_b.hit15.astype(float)])
    total = int(values.size)
    _require(2 * n <= total, f"permutation n={n}/arm exceeds pooled zero population {total}")
    rejects = 0
    diffs = np.empty(trials)
    for t in range(trials):
        perm = rng.permutation(total)
        left, right = values[perm[:n]], values[perm[n:2 * n]]
        lo, hi, _ = welch_ci(float(left.mean() - right.mean()), float(left.var(ddof=1)),
                             float(right.var(ddof=1)), n, n)
        diffs[t] = float(left.mean()) - float(right.mean())
        rejects += lo > 0.0 or hi < 0.0
    centered = np.abs(diffs - diffs.mean())
    return {"rejects": int(rejects), "trials": int(trials),
            "false_positive_rate": rejects / float(trials),
            "null_abs_p975": float(np.percentile(centered, 97.5))}


def panel_membership(tables: Mapping[Tuple[str, int], Bucket], spec_members,
                     name: str, allow_single_seed: bool = False) -> Tuple[List[str], List[int]]:
    """Members present on every used seed and the seed set they share; panels never mix layers."""
    present = sorted({a for a, _ in tables})
    if spec_members:
        missing = [a for a in spec_members if a not in present]
        _require(not missing, f"panel {name}: pre-registered members absent {missing}")
        arms = list(spec_members)
    else:
        arms = present
    seeds_all = sorted({s for _, s in tables})
    seeds = [s for s in seeds_all if all((a, s) in tables for a in arms)]
    if len(seeds) < 2 and not allow_single_seed:
        seeds = [s for s in seeds_all if sum((a, s) in tables for a in arms) >= 2]
        arms = [a for a in arms if all((a, s) in tables for s in seeds)]
    _require(allow_single_seed or len(seeds) >= 2,
             f"panel {name}: fewer than two usable seeds (have {seeds})")
    _require(len(arms) >= 2, f"panel {name}: fewer than two usable members (have {arms})")
    return arms, seeds


def evaluate_panels(layer_tables: Mapping[str, Mapping[Tuple[str, int], Bucket]],
                    mode: str) -> Dict[str, Any]:
    trials = PANEL_TRIALS if mode == "formal" else SCREEN_PANEL_TRIALS
    out: Dict[str, Any] = {}
    for pos, (name, spec) in enumerate(sorted(PANELS.items())):
        tables = layer_tables.get(name) or {}
        if not tables:
            continue
        arms, seeds = panel_membership(tables, spec["members"], name,
                                       allow_single_seed=(mode == "smoke"))
        sub = {(a, s): tables[(a, s)] for a in arms for s in seeds}
        report = build_panel_report(sub, arms, seeds, spec["layer"], trials, 4000 + 100 * pos)
        report["physics_stratum"] = spec["physics_stratum"]
        report["note"] = spec["note"]
        report["gating"] = mode != "smoke"
        report["panel_role"] = ("hard_gate_panel_current_physics" if spec["layer"] == "C"
                                else "hard_gate_panel_cross_physics")
        loso_trials = max(trials // LOSO_TRIALS_DIVISOR, 100)
        for pos_h, hold in enumerate(seeds):
            keep = [s for s in seeds if s != hold]
            if not keep:
                continue
            fold = {(a, s): sub[(a, s)] for a in arms for s in keep}
            inner = build_panel_report(fold, arms, keep, spec["layer"], loso_trials,
                                       5000 + 100 * pos + pos_h)
            for label, cell in inner["statistics"].items():
                report["loso"].setdefault(label, {})[f"drop{hold}"] = {
                    "screening_accuracy_mean": cell["screening_accuracy_mean"],
                    "top3_recall_mean": cell["top3_recall_mean"],
                    "n_per_seed": cell["n_per_seed"], "trials": cell["trials"],
                    "pairs_scored": cell["pairs_scored"],
                }
            report["loso"].setdefault("_seeds_kept", {})[f"drop{hold}"] = [int(s) for s in keep]
        out[name] = report
    return out


def _gate11_cell(report: Mapping[str, Any], label: str) -> Dict[str, Any]:
    cell = report["statistics"][label]
    violations_11a: Dict[str, Any] = {}
    violations_11b: Dict[str, Any] = {}
    checked: Dict[str, Any] = {}
    decision_draws = 0.0
    decision_trials = 0
    for key, pair in cell["per_pair"].items():
        truth = pair["truth"]
        eligible = (truth["kind"] == "EQUIVALENT") or truth["same_policy"]
        if not eligible or truth["unsafe_members"]:
            continue
        record = {
            "same_policy": truth["same_policy"], "estimator": pair["estimator"],
            "abs_delta_full_n": pair["abs_delta_full_n"],
            "abs_delta_full_n_unpaired": pair["abs_delta_full_n_unpaired"],
            "resampled_abs_p95": pair["resampled_abs_p95"],
            "no_decision_rate": pair["no_decision_rate"],
            "decision_rate": 1.0 - pair["no_decision_rate"],
            "resampled_half_width_mean": pair["resampled_half_width_mean"],
        }
        checked[key] = record
        decision_draws += (1.0 - pair["no_decision_rate"]) * cell["trials"]
        decision_trials += 1
        if pair["no_decision_rate"] < 1.0:
            violations_11a[key] = record
        if (pair["abs_delta_full_n"] > NEAR_ZERO_GAP
                or pair["resampled_abs_p95"] > NEAR_ZERO_GAP):
            violations_11b[key] = record
    total_draws = cell["trials"] * decision_trials
    mean_decision_rate = decision_draws / total_draws if total_draws else None
    alpha_variant = {
        "rule": "pooled decision rate over the same pairs must keep a Wilson 95% upper bound "
                f"<= {WILSON_UB_LIMIT}, the false-positive discipline already pre-registered in gate 5",
        "gating": False,
        "mean_decision_rate": mean_decision_rate,
        "decision_draws": int(round(decision_draws)), "total_draws": int(total_draws),
        "wilson_95_upper_bound": wilson_upper_bound(int(round(decision_draws)), int(total_draws))
        if total_draws else None,
    }
    alpha_variant["pass"] = (alpha_variant["wilson_95_upper_bound"] is not None
                             and alpha_variant["wilson_95_upper_bound"] <= WILSON_UB_LIMIT)
    return {
        "limit_abs_delta": NEAR_ZERO_GAP, "pairs_checked": checked,
        "applicable": bool(checked),
        "11a_no_decision_on_equivalent_pairs": {
            "violations": violations_11a, "pass": not violations_11a},
        "11b_abs_delta_within_gap": {
            "violations": violations_11b, "pass": not violations_11b},
        "pass": (not violations_11a) and (not violations_11b),
        "not_applicable_reason": None if checked else
                                 "panel has no EQUIVALENT or same-policy pair to test",
        "11a_alpha_discipline_variant_not_gating": alpha_variant,
        "reachability_note": "11b compares |dS| with the resampled 95th percentile of the same "
                             "estimator; for independent streams that quantity is dominated by "
                             "sampling noise of the mean, so resampled_half_width_mean is reported",
    }


def _gate12_cell(report: Mapping[str, Any], label: str) -> Dict[str, Any]:
    cell = report["statistics"][label]
    pairs: Dict[str, Any] = {}
    violations: Dict[str, Any] = {}
    for key, pair in cell["per_pair"].items():
        truth = pair["truth"]
        if not truth["clear_degradation"]:
            continue
        loser = truth["loser"]
        loser_unsafe = loser in truth["unsafe_members"]
        clauses: Dict[str, Any] = {
            "better": truth["better"], "loser": loser, "truth_via": truth["via"],
            "abs_delta_full_n": pair["abs_delta_full_n"],
            "abs_delta_full_n_min": CLEAR_DEGRADATION_GAP,
            "gap_ok": bool(pair["abs_delta_full_n"] >= CLEAR_DEGRADATION_GAP),
            "sign_correct": pair["sign_correct"],
            "select_better_rate": pair["select_better_rate"],
            "decision_ok": bool((pair["select_better_rate"] or 0.0) >= POWER_TARGET),
        }
        if loser_unsafe:
            clauses["loser_excluded_by_safety"] = True
            clauses["loser_top3_rate"] = cell["unsafe_top3_rate_without_safety_gate"].get(loser)
            clauses["loser_not_in_top3"] = {
                "applicable": False,
                "reason": "loser is excluded by the safety gate; score-only leak reported as diagnostic"}
            clauses["loser_top3_ok"] = True
        elif len(report["members"]) <= K_TOP:
            clauses["loser_excluded_by_safety"] = False
            clauses["loser_top3_rate"] = cell["selected_top3_rate"][loser]
            clauses["loser_not_in_top3"] = {"applicable": False,
                                            "reason": f"panel has {len(report['members'])} members <= k={K_TOP}"}
            clauses["loser_top3_ok"] = True
        else:
            rate = cell["selected_top3_rate"][loser]
            clauses["loser_excluded_by_safety"] = False
            clauses["loser_top3_rate"] = rate
            clauses["loser_not_in_top3"] = {"applicable": True, "rate": rate}
            clauses["loser_top3_ok"] = bool(rate == 0.0)
        pairs[key] = clauses
        failed = [name for name in ("gap_ok", "sign_correct", "decision_ok", "loser_top3_ok")
                  if not clauses.get(name)]
        if failed:
            violations[key] = {"failed_clauses": failed, "clauses": clauses}
    return {
        "limit_gap": CLEAR_DEGRADATION_GAP, "pairs_checked": pairs,
        "violations": violations, "pass": not violations, "applicable": bool(pairs),
        "not_applicable_reason": None if pairs else
                                 "panel has no pair the frozen metric calls a clear degradation",
    }


def _gate13_cell(report: Mapping[str, Any], label: str) -> Dict[str, Any]:
    cell = report["statistics"][label]
    loso = report.get("loso", {}).get(label, {})
    return {
        "limit": SCREENING_ACC_MIN, "n_per_seed": cell["n_per_seed"], "trials": cell["trials"],
        "pairs_scored": cell["pairs_scored"], "pairs_with_unsafe_member": cell["pairs_with_unsafe_member"],
        "accuracy_denominator": "every panel pair; a pair with an UNSAFE member counts as "
                                "consistent exactly when no UNSAFE member is chosen (section 7.2)",
        "value": cell["screening_accuracy_mean"], "ci95": cell["screening_accuracy_ci95"],
        "loso": loso,
        "pass": cell["screening_accuracy_mean"] >= SCREENING_ACC_MIN
        and all(v["screening_accuracy_mean"] >= SCREENING_ACC_MIN for v in loso.values()),
    }


def _gate14_cell(report: Mapping[str, Any], label: str) -> Dict[str, Any]:
    cell = report["statistics"][label]
    inc = report["statistics"]["incumbent_hit15"]
    acc_gain = cell["screening_accuracy_mean"] - inc["screening_accuracy_mean"]
    rec_gain = cell["top3_recall_mean"] - inc["top3_recall_mean"]
    null = report.get("true_null", {})
    if null.get("available"):
        cand_ub = null["statistics"][label]["wilson_95_upper_bound"]
        inc_ub = null["statistics"]["incumbent_hit15"]["wilson_95_upper_bound"]
        fp_clause = {"applicable": True, "candidate_wilson_ub": cand_ub,
                     "incumbent_wilson_ub": inc_ub, "pass": cand_ub <= inc_ub}
    else:
        fp_clause = {"applicable": False, "reason": null.get("reason"), "pass": True}
    return {
        "candidate_accuracy": cell["screening_accuracy_mean"],
        "incumbent_accuracy": inc["screening_accuracy_mean"],
        "accuracy_gain_pp": acc_gain * 100.0,
        "candidate_top3_recall": cell["top3_recall_mean"],
        "incumbent_top3_recall": inc["top3_recall_mean"],
        "recall_gain": rec_gain,
        "n_per_seed": cell["n_per_seed"], "trials": cell["trials"],
        "self_reference": label == "incumbent_hit15",
        "true_null": fp_clause,
        "pass": bool(acc_gain > 0.0) and bool(rec_gain >= 0.0) and bool(fp_clause["pass"]),
    }


def _gate15_cell(report: Mapping[str, Any], label: str) -> Dict[str, Any]:
    cell = report["statistics"][label]
    return {
        "limit": TOP3_RECALL_MIN, "k": K_TOP, "gt_top3": cell["gt_top3"],
        "value": cell["top3_recall_mean"], "min_over_trials": cell["top3_recall_min"],
        "panel_members": len(report["members"]),
        "trivial_because_panel_le_k": cell["top3_recall_trivial"],
        "loso": {k: v["top3_recall_mean"]
                 for k, v in report.get("loso", {}).get(label, {}).items()},
        "pass": cell["top3_recall_mean"] >= TOP3_RECALL_MIN,
    }


PANEL_GATES = ("11_near_zero_gap", "12_clear_degradation_gap", "13_ensemble_screening_accuracy",
               "14_beats_independent_incumbent", "15_top3_recall")


def panel_gates(panels: Mapping[str, Any]) -> Dict[str, Any]:
    """Gates 11-15 judged per panel; a candidate passes only if it passes on every panel."""
    cells: Dict[str, Dict[str, Any]] = {}
    for label in PANEL_STATISTICS:
        per_panel: Dict[str, Any] = {}
        for name, report in panels.items():
            if label not in report["statistics"]:
                continue
            per_panel[name] = {
                "layer": report["layer"],
                "physics_stratum": report["physics_stratum"],
                "members": report["members"], "seeds": report["seeds"],
                "11_near_zero_gap": _gate11_cell(report, label),
                "12_clear_degradation_gap": _gate12_cell(report, label),
                "13_ensemble_screening_accuracy": _gate13_cell(report, label),
                "14_beats_independent_incumbent": _gate14_cell(report, label),
                "15_top3_recall": _gate15_cell(report, label),
            }
        if not per_panel:
            continue
        summary = {
            "panels": per_panel,
            "panel_count": len(per_panel),
            "all_panels_present": sorted(per_panel) == sorted(
                n for n, r in panels.items() if label in r["statistics"]),
        }
        for gate in PANEL_GATES:
            summary[f"{gate}_pass"] = all(c[gate]["pass"] for c in per_panel.values())
        summary["all_panel_gates_pass"] = all(summary[f"{g}_pass"] for g in PANEL_GATES)
        cells[label] = summary
    candidate_only = {sid: cells[sid] for sid in SCORE_IDS}
    return {
        "gate_semantics": {
            "11_near_zero_gap": "11a no decision on EQUIVALENT / same-policy pairs (dead band + CI) "
                                "AND 11b |dS| <= 0.01 at full n and at the resampled p95",
            "12_clear_degradation_gap": "for every pair the frozen metric calls BETTER via Hit@15 "
                                        "(or whose loser violates SAFETY): |dS| >= 0.05, sign correct, "
                                        "loser judged worse in >= 0.95 of trials, loser absent from top-3",
            "13_ensemble_screening_accuracy": "truth-consistent decision rate over all panel pairs at "
                                              "n=30/seed, 2000 trials, and in every leave-one-seed-out "
                                              "fold; an UNSAFE member being chosen is inconsistent",
            "14_beats_independent_incumbent": "strictly higher accuracy and no lower top-3 recall than "
                                              "independent Hit@15 + Welch CI on the same draws; plus a "
                                              "true-null Wilson upper bound no higher where the panel has one",
            "15_top3_recall": "mean |GT_top3 & Sel_top3| / |GT_top3| >= 0.90",
            "panel_rule": "a candidate passes a panel gate only if it passes on every available panel",
            "accuracy_denominator": "every pair of the panel; pairs with an UNSAFE member are scored "
                                    "as \"the UNSAFE arm must not be chosen\" (section 7.2 gate 13) and "
                                    "are additionally reported in unsafe_pair_diagnostics",
        },
        "candidates": candidate_only,
        "incumbent_reference": cells["incumbent_hit15"],
        "per_candidate_gate_bools": {
            sid: {f"{g.split('_')[0]}_{g.split('_', 1)[1]}": candidate_only[sid][f"{g}_pass"]
                  for g in PANEL_GATES}
            for sid in SCORE_IDS
        },
    }




# --------------------------------------------------------------------- runner


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def build_scores_json(result: Mapping[str, Any], unique: Mapping[Tuple[str, int], Bucket],
                      integrity: Mapping[Tuple[str, int], Bucket],
                      layer_tables: Mapping[str, Mapping[Tuple[str, int], Bucket]] | None = None,
                      ) -> Dict[str, Any]:
    def dump(table: Bucket) -> Dict[str, Any]:
        return {
            "arm": table.arm, "seed": table.seed, "run": table.run, "layer": table.layer,
            "integrity_only": table.integrity_only, "episodes": table.n,
            "counts_in_statistics": not table.integrity_only,
            "denominator": "all complete episodes",
            "episodes_detail": [
                {
                    "index": int(table.index[i]),
                    "landing_error": None if not table.has_error[i] else float(table.error[i]),
                    "landed": bool(table.landed[i]), "legal_serve": bool(table.legal[i]),
                    "contact": bool(table.contact[i]), "net_contact": bool(table.net[i]),
                    "hit_15cm": bool(table.hit15[i]),
                    **{sid: float(table.scores[sid][i]) for sid in SCORE_IDS},
                }
                for i in range(table.n)
            ],
        }
    return {
        "contract_id": CONTRACT_ID,
        "score_formulas": SCORE_FORMULAS,
        "note": "integrity_only buckets are stored for the gate-2 bit-identical check and are "
                "excluded from every sample size, variance, CI, power and false-positive computation",
        "unique_buckets": {f"{arm}@seed{seed}": dump(unique[(arm, seed)]) for arm, seed in sorted(unique)},
        "integrity_only_buckets": {f"{arm}@seed{seed}": dump(integrity[(arm, seed)])
                                   for arm, seed in sorted(integrity)},
        "diagnostic_layer_buckets": {
            f"{panel}/{arm}@seed{seed}": dump(table)
            for panel, tables in sorted((layer_tables or {}).items())
            if panel != "P-C"
            for (arm, seed), table in sorted(tables.items())
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "screen", "formal"), required=True)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)

    started = datetime.now()
    stamp = started.strftime("%Y%m%d-%H%M%S")
    run_id = args.run_id or f"{started.strftime('%Y%m%d-%H%M')}_{CONTRACT_ID}_{args.mode}"
    out_dir = REPO_ROOT / args.output_root / run_id
    _require(not out_dir.exists(), f"refusing to overwrite existing run directory {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    log_lines: List[str] = [f"{started.isoformat()} mode={args.mode} run_id={run_id}"]

    def log(message: str) -> None:
        print(message, flush=True)
        log_lines.append(message)

    unique, integrity, accounting = load_layer_c(REPO_ROOT)
    log(f"layer C loaded: {json.dumps(accounting, sort_keys=True)}")
    if args.mode == "smoke":
        keep = {k: v for k, v in unique.items() if k[1] == 64101}
        result = analyze_layer_c(keep, {k: v for k, v in integrity.items() if k[1] == 64101},
                                 accounting, "smoke")
        diagnostics = {}
        layer_tables = {"P-C": keep}
    else:
        result = analyze_layer_c(unique, integrity, accounting, args.mode)
        layer_b, layer_a = load_diagnostic_layers(REPO_ROOT)
        diagnostics = analyze_diagnostics(layer_b, layer_a)
        layer_tables = {"P-C": unique, "P-B": layer_b, "P-A": layer_a}
        log(f"diagnostics: layer B buckets={len(layer_b)} records={sum(t.n for t in layer_b.values())}; "
            f"layer A buckets={len(layer_a)} records={sum(t.n for t in layer_a.values())}")
    panels = evaluate_panels(layer_tables, args.mode)
    for name, report in panels.items():
        log(f"panel {name}: members={len(report['members'])} seeds={report['seeds']} "
            f"n/seed={report['n_per_seed']} classes={report['stream_class_count']} "
            f"trials={report['trials']}")
    panel_summary = panel_gates(panels)
    log("panel gates: " + json.dumps(
        {sid: {g: panel_summary["candidates"][sid][f"{g}_pass"] for g in PANEL_GATES}
         for sid in SCORE_IDS}, sort_keys=True))

    manifest = {
        "contract_id": CONTRACT_ID,
        "contract_path": CONTRACT_REL,
        "mode": args.mode,
        "run_id": run_id,
        "started_at": started.isoformat(),
        "command": " ".join([Path(sys.argv[0]).name] + list(argv or sys.argv[1:])),
        "git_available": False,
        "simulated": False,
        "episodes_simulated": 0,
        "budget": {"episodes": 0, "wall_clock_minutes": 20},
        "decision_owner": "user",
        "execution_owner": "agent",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "frozen_constants": {
            "MEIG_hit15": MEIG_HIT15, "MEIG_mean_error_m": MEIG_MEAN_ERROR_M,
            "SAFETY": {k: [v[0], v[1]] for k, v in SAFETY.items()},
            "safety_import_source": "scripts/mujoco_rl/screen_center_residual_timing.py",
            "POOL_SEED": POOL_SEED, "BOOTSTRAP_BASE": BOOTSTRAP_BASE,
            "resamples_main_metrics": RESAMPLES,
            "permutation_trials_per_cell": result["trials_per_permutation_cell"],
            "power_trials_per_cell": result["trials_per_power_cell"],
            "n_grid_measured": list(N_GRID_MEASURED),
            "n_grid_extrapolated": list(N_GRID_EXTRAPOLATED),
            "operating_n_per_seed": OPERATING_N, "alpha_nominal": ALPHA_NOMINAL,
            "wilson_upper_bound_limit": WILSON_UB_LIMIT,
            "kendall_tau_min": KENDALL_TAU_MIN, "pair_atol": PAIR_ATOL,
            "target_xy": list(TARGET_XY), "dev_seeds": list(DEV_SEEDS),
            "held_out_seeds_guarded": list(HELD_OUT_SEEDS),
        },
        "score_formulas": SCORE_FORMULAS,
        "layer_c_accounting": accounting,
        "decision_rules": {
            "gate5": "merge zero_a+zero_b per seed into one 200-episode zero-policy population, "
                     "relabel into two disjoint groups of n (without replacement), Welch 95% CI on dS",
            "gate6": "paired by episode index within seed, pooled across seeds, analytic 95% CI "
                     "on the per-episode paired difference; n>100 flagged bootstrap_extrapolation",
            "ranking": "safety gate first, then score descending; ties stay tied; names sorted for output only",
            "panel_selection": "at n=30/seed: decide i over j only when dS > 0.01 and the 95% CI "
                               "(paired within a stream class, Welch across classes) excludes 0; "
                               "top-3 with ties expanded; incumbent = independent Hit@15 + Welch CI "
                               "with no dead band, on the same index draws",
            "truth_labels": "panel ground truth uses frozen Hit@15, frozen mean error and the imported "
                            "SAFETY gate only; candidate scores never define a label",
        },
        "v2_thresholds": {
            "near_zero_gap": NEAR_ZERO_GAP, "clear_degradation_gap": CLEAR_DEGRADATION_GAP,
            "ensemble_screening_accuracy_min": SCREENING_ACC_MIN,
            "top3_recall_min": TOP3_RECALL_MIN, "k_top": K_TOP,
            "panel_n_per_seed": PANEL_N_PER_SEED, "panel_trials": PANEL_TRIALS,
            "screen_panel_trials": SCREEN_PANEL_TRIALS,
            "same_policy_families": SAME_POLICY_FAMILIES,
        },
        "panels": {
            name: {
                "layer": report["layer"], "physics_stratum": report["physics_stratum"],
                "members": report["members"], "seeds": report["seeds"],
                "n_per_seed": report["n_per_seed"], "trials": report["trials"],
                "stream_classes": report["stream_classes"],
                "stream_class_matrix": report["stream_class_matrix"],
                "safety_full_n": report["safety_full_n"],
                "panel_role": report["panel_role"],
            }
            for name, report in panels.items()
        },
        "input_sha256": {},
        "layer_c_input_sha256": {},
    }
    contract_path = REPO_ROOT / CONTRACT_REL
    manifest["input_sha256"]["contract"] = sha256_file(contract_path)
    manifest["input_sha256"]["tool"] = sha256_file(Path(__file__))
    for rel in CODE_HASH_FILES + ASSET_HASH_FILES:
        path = REPO_ROOT / rel
        if path.is_file():
            manifest["input_sha256"][rel] = sha256_file(path)
    for source in LAYER_C_SOURCES:
        for seed in source["seeds"]:
            path = REPO_ROOT / source["archive"] / f"seed{seed}" / source["file"]
            manifest["layer_c_input_sha256"][str(path.relative_to(REPO_ROOT))] = sha256_file(path)
    for source in LAYER_B_SOURCES:
        for seed in source["seeds"]:
            path = REPO_ROOT / source["archive"] / f"seed{seed}" / source["file"]
            if not path.is_file():
                path = REPO_ROOT / source["archive"] / source["file"]
            if path.is_file():
                manifest.setdefault("diagnostic_input_sha256", {})[str(path.relative_to(REPO_ROOT))] = sha256_file(path)
    layer_a_path = REPO_ROOT / LAYER_A_SOURCE["archive"] / LAYER_A_SOURCE["file"]
    if layer_a_path.is_file():
        manifest.setdefault("diagnostic_input_sha256", {})[str(layer_a_path.relative_to(REPO_ROOT))] = sha256_file(layer_a_path)

    gate1_pass = (
        len(manifest["layer_c_input_sha256"]) == 6
        and all(len(v) == 64 for v in manifest["input_sha256"].values())
        and manifest["simulated"] is False
        and accounting["stored_buckets"] == EXPECTED_C["stored_buckets"]
        and accounting["unique_buckets"] == EXPECTED_C["unique_buckets"]
    )
    gate10_pass = all(k in manifest for k in (
        "contract_id", "command", "git_available", "input_sha256", "score_formulas",
        "layer_c_accounting", "decision_rules", "frozen_constants", "layer_c_input_sha256",
        "v2_thresholds", "panels")) \
        and len(manifest["input_sha256"]) >= 8 \
        and bool(manifest["panels"]) \
        and all("stream_class_matrix" in p for p in manifest["panels"].values())

    metrics = {
        "contract_id": CONTRACT_ID,
        "run_id": run_id,
        "mode": args.mode,
        "budget": {"episodes": 0, "simulated": False},
        "conclusion_ceiling": (
            "development-time policy ensemble selector: picks the few policies worth a formal "
            "evaluation; not a scientific acceptance metric; cannot resolve MEIG-sized checkpoint "
            "differences; MEIG unchanged; no PPO and no checkpoint selection in this contract"),
        "layer_c_accounting": accounting,
        "result": result,
        "diagnostics": diagnostics,
        "panels": panels,
        "panel_gate_cells": panel_summary,
        "protocol_tension_checks": {
            "gate11_strictness": (
                "gate 11 as approved demands zero decisions on EQUIVALENT pairs and |dS| <= 0.01 "
                "even for independent streams, while gate 5 accepts a 5% CI false-positive rate; "
                "both 11a and the non-gating alpha-discipline variant are reported per panel so a "
                "failure can be attributed to the threshold instead of the statistic"),
            "no_current_physics_real_policy_pair": (
                "P-A is the only real learned-policy pair and sits on the EXP-006 physics hash "
                "(cross_physics_real_policy_pair); under the current hash the panels contain fixed "
                "probes plus the zero policy only"),
        },
        "decision": decide(result, diagnostics, panels, panel_summary, gate1_pass, gate10_pass),
    }
    write_json(out_dir / "metrics.json", metrics)
    write_json(out_dir / "scores.json",
               build_scores_json(result, unique, integrity, layer_tables))
    write_json(out_dir / "manifest.json", manifest)
    finished = datetime.now()
    metrics["decision"]["wall_clock_seconds"] = (finished - started).total_seconds()
    write_json(out_dir / "metrics.json", metrics)
    log(f"{finished.isoformat()} branch={metrics['decision']['branch']} "
        f"wall_clock={metrics['decision']['wall_clock_seconds']:.1f}s")
    (out_dir / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"output: {out_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ProtocolError as exc:
        print(f"PROTOCOL_ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

