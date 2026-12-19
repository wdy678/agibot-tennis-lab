#!/usr/bin/env python3
"""EXP-20261119-010-B: collect decision-time records for the pre-registered revision (b).

One question only (contract section 1): does the ball/racket state sampled at the last
pre-strike decision step, expanded with the 35 fixed square columns of section 5.3, predict
the zero-action landing point better than ``|release_velocity|`` does.  Nothing here trains
or controls anything -- every episode is the frozen zero-residual center serve, and the only
intervention is what the model space *is*; the recording interface is byte-identical to the
parent batch's (contract section 4.3 forbids touching it).

Modes (contract section 6.1; each writes a new directory and never overwrites):

* ``smoke``    -- S2a', 15 episodes, dev seed 64101.  Schema plus the R-gate, which is a
                  bit-level regression of the *edited* collector against the EXP-009
                  ``zero_a`` archive.  These 15 episodes are *never* part of a fitting or
                  test pool.
* ``screen``   -- S2b', 25 episodes, seed 64312.  Engineering pre-gates plus a preview of
                  the gain.  Preview only: no threshold judgement, no feature selection,
                  no continue/abort decision (user ruling, approval record).
* ``formal``   -- S2c', 80 episodes per seed, seeds 64304/64305/64306, one process each.
                  These 240 episodes are the only data the LOSO analysis may use.
* ``rgate``    -- compare an existing smoke directory against the EXP-009 archive
                  without running anything.

This file is frozen before sampling: its SHA256 goes into ``hash_layer_revision_b.json`` and
the analysis refuses a run whose manifest hash differs from the file on disk.  The sampling
gate itself is fail-closed (contract section 8 S1a'-3): a missing frozen record, a missing
key inside it, or any hash inequality -- including the contract text -- stops the run.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from center_residual_baseline import (  # noqa: E402
    FROZEN_REFERENCE_PATH,
    build_center_cfg,
    evaluate_policy,
)
from eval_center_residual_authority import Tee, sha256  # noqa: E402

CONTRACT_ID = "EXP-20261119-010-B"
RUN_ROOT = ROOT / "artifacts/drop_serve/release_state_observability/EXP-20261119-010-B"
HASH_LAYER_D_PATH = RUN_ROOT / "hash_layer_revision_b.json"
APPROVAL_RECORD_PATH = RUN_ROOT / "approval_record_b.json"
MODEL_SPACE_PATH = RUN_ROOT / "frozen_model_space_revision_b.json"
# EXP-20261119-010-B section 4.3(2): the operative text is the revision-(b) contract and
# its parent is the protocol correction P1, which is in turn a child of the v2 contract.
# The binding is prospective as always: ``input_sha256.contract`` records the hash of the
# text that was in force when the episodes were produced, and the parent batch's artifacts
# keep their own (older) bindings untouched.
CONTRACT_PATH = ROOT / (
    "docs/research_agent/contracts/EXP-20261119-010-B-revision-b-quadratic-state.md"
)
PARENT_CONTRACT_PATH = ROOT / (
    "docs/research_agent/contracts/EXP-20261119-010-P1-protocol-correction.md"
)
RGATE_REFERENCE = ROOT / (
    "artifacts/drop_serve/ppo_center/evaluator_calibration/"
    "20261118-1910_EXP-20261118-009_formal/seed64101/episodes.json"
)

# Frozen by contract section 6.1.  64101 is reused from EXP-009/R1 deliberately so the
# R-gate has a bit-level reference; it is therefore excluded from every analysis pool.
# 64301-64303 and 64311 are the parent batch's dev seeds: produced, but banned from this
# pool (section 10), so this batch uses only seeds it has never spent.
SMOKE_SEED = 64101
SMOKE_EPISODES = 15
SCREEN_SEED = 64312
SCREEN_EPISODES = 25
FORMAL_SEEDS = (64304, 64305, 64306)
FORMAL_EPISODES_PER_SEED = 80
HELD_OUT_SEEDS = (65001, 65002, 65003)
PARENT_BATCH_SEEDS = (64301, 64302, 64303, 64311)
MAX_STEPS_PER_EPISODE = 200

# Contract section 6.2: the fields the R-gate compares, positionally, against the
# EXP-009 zero_a archive prefix.  Lists are compared element-wise.
RGATE_FIELDS = (
    "release_time",
    "release_position",
    "release_velocity",
    "landing_xy",
    "landing_error",
    "contact",
    "near_side_bounce",
    "net_contact",
    "net_cross",
    "far_side_bounce",
    "landed",
    "legal_serve",
    "serve_state",
    "failure_reason",
    "residual_cmd_outside_authorized_max_rad",
)

# Contract section 6.4: the only reason codes a missing snapshot may carry.
DECISION_REASON_CODES = (
    "release_not_confirmed",
    "terminated_before_decision",
    "gate_window_absent",
    "snapshot_write_defect",
)
STOP_REASON_CODES = ("gate_window_absent", "snapshot_write_defect")

# EXP-20261119-010-P1 item E2: the closed key set of one decision snapshot, measured off
# the S2a artifact (26 keys / 68 scalar slots / 2 string slots) rather than off the parent
# contract's field table, which had omitted the two ``*_sensor_raw`` diagnostics.  The
# last two entries are recorded evidence of the T2 frame-convention verdict and are
# explicitly NOT features: they sit in the analyzer's FORBIDDEN_FEATURES set and in the
# test suite's denylist.  test_decision_snapshot_interface.py T12 fails if the environment
# ever emits a key outside this set or stops emitting one inside it.
SNAPSHOT_SCHEMA_KEYS = (
    "decision_status", "step_index", "t_abs_s", "t_rel_s", "phase",
    "ball_pos_world", "ball_vel_world",
    "racket_site_pos_world", "racket_site_linvel_world", "racket_site_angvel_site",
    "racket_site_xmat_flat",
    "ball_pos_rel_racket", "ball_vel_rel_racket", "face_normal_world", "n_dot",
    "tt_contact_est", "tt_contact_status",
    "steps_to_late_gate_start",
    "residual_gate", "commanded_action", "q_ref_right_arm",
    "release_pos", "release_vel", "t_rel_at_decision",
    "racket_site_linvel_sensor_raw", "racket_site_angvel_sensor_raw",
)
DIAGNOSTIC_ONLY_SNAPSHOT_KEYS = ("racket_site_linvel_sensor_raw",
                                 "racket_site_angvel_sensor_raw")

# EXP-20261119-010-P1 item E1: the H-5 cross-check anchor is the *decision step*, which is
# what the field's own definition ("decision step -> first late-gate authorised step") and
# its derivation both say.  The parent contract's section 6.3 amendment note named
# ``gate_rising_edge_step`` instead; on the S2a data that anchor gives 4 or 5 against a
# stored value that is constantly 2, so it measures a different quantity.
H5_ANCHOR = "decision_snapshot.step_index"


# ── strict JSON (contract section 6.5) ───────────────────────────────────────

def json_safe(value):
    """Replace non-finite floats with ``null`` recursively.

    Bare ``NaN`` is not an RFC 8259 token: Python and jq tolerate it, ``JSON.parse`` and
    ``serde_json`` reject the whole document.  Missingness is therefore written as
    ``null`` plus a companion status field.  No existing artifact is ever rewritten.
    """
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    raise TypeError(f"json_safe refuses to guess a serialization for {type(value)}: {value!r}")


def write_strict_json(path: Path, payload) -> None:
    """Write JSON that any strict parser accepts, into a file that must not exist yet."""
    if path.exists():
        raise FileExistsError(f"formal artifacts are never overwritten: {path}")
    text = json.dumps(json_safe(payload), indent=2, allow_nan=False, sort_keys=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")


# ── configuration and provenance ─────────────────────────────────────────────

def assert_seed_allowed(seed: int, mode: str) -> None:
    if seed in HELD_OUT_SEEDS:
        raise RuntimeError(f"seed {seed} is held out for the formal PPO evaluation and is forbidden")
    if seed in PARENT_BATCH_SEEDS:
        raise RuntimeError(
            f"seed {seed} belongs to the parent batch EXP-20261119-010; contract B "
            "section 10 forbids it in this pool")
    allowed = {SMOKE_SEED: "smoke", SCREEN_SEED: "screen"}
    for formal in FORMAL_SEEDS:
        allowed[formal] = "formal"
    if allowed.get(seed) != mode:
        raise RuntimeError(f"seed {seed} is not the frozen seed for mode {mode} (allowed: {allowed})")


def build_snapshot_cfg(*, decision_snapshot_log: bool, residual_step_log: bool):
    cfg = build_center_cfg(num_envs=1, residual_gating=True)
    cfg.decision_snapshot_log = decision_snapshot_log
    cfg.residual_step_log = residual_step_log
    return cfg


def layer_d_hashes() -> dict[str, str]:
    """Every file whose bytes decide what a record means -- no optional entries.

    Contract section 8 S1a'-3 asks for full tracking of the frozen set.  The parent record
    covered seven paths and left its own freeze tool untracked, which is the gap the user
    pointed at when the C batch was approved; this revision also names the two 0-episode
    test files, so the enumeration is nine.  A tracked path that does not exist is an error
    rather than a skip, because silently dropping a file is how a gate becomes vacuous.
    """
    tracked = (
        "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py",
        "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py",
        "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py",
        "scripts/mujoco_rl/center_residual_baseline.py",
        "scripts/mujoco_rl/collect_release_state_observability.py",
        "scripts/mujoco_rl/analyze_release_state_observability.py",
        "scripts/mujoco_rl/test_decision_snapshot_interface.py",
        "scripts/mujoco_rl/freeze_exp010b_revision.py",
        "scripts/mujoco_rl/test_model_space_revision_b.py",
    )
    missing = [rel for rel in tracked if not (ROOT / rel).is_file()]
    if missing:
        raise RuntimeError(f"tracked file(s) absent, refusing to hash a partial set: {missing}")
    return {rel: sha256(ROOT / rel) for rel in tracked}


def check_layer_d_binding() -> dict[str, str]:
    """H-10'/section 8 S1a'-3: refuse to sample unless every binding agrees, fail-closed.

    Three independent parties must state the same contract text hash before one episode is
    simulated: the bytes on disk, the frozen record ``hash_layer_revision_b.json`` and the
    user approval record.  The third is the sampling-time stand-in for
    ``manifest.input_sha256.contract`` -- that manifest does not exist yet, so the analyzer
    checks the manifest leg in ``gate_h10`` instead.  Anything absent, unlisted or unequal
    raises: the parent batch's version of this function skipped a tracked file that had no
    entry in the frozen record, which made the gate fail open.
    """
    if not HASH_LAYER_D_PATH.is_file():
        raise RuntimeError(f"missing {HASH_LAYER_D_PATH}; sampling is not authorised")
    frozen = json.loads(HASH_LAYER_D_PATH.read_text())
    current = layer_d_hashes()
    contract_on_disk = sha256(CONTRACT_PATH)
    if frozen.get("contract_sha256") != contract_on_disk:
        raise RuntimeError(
            f"the contract text on disk ({contract_on_disk}) is not the hash the frozen "
            f"record binds ({frozen.get('contract_sha256')}); contract B section 10 forbids "
            "editing the contract after freezing")
    if not APPROVAL_RECORD_PATH.is_file():
        raise RuntimeError(f"missing {APPROVAL_RECORD_PATH}; sampling is not authorised")
    approval = json.loads(APPROVAL_RECORD_PATH.read_text())
    if approval.get("status") != "Approved":
        raise RuntimeError(f"approval record says {approval.get('status')!r}, not Approved")
    if approval.get("contract_sha256_bound_by_this_record") != contract_on_disk:
        raise RuntimeError(
            "the approval record binds a different contract text than the one on disk")
    frozen_map = frozen.get("post_change_sha256")
    if not isinstance(frozen_map, dict):
        raise RuntimeError(f"{HASH_LAYER_D_PATH} carries no post_change_sha256 map")
    unbound = sorted(set(current) - set(frozen_map))
    if unbound:
        raise RuntimeError(f"tracked file(s) with no entry in the frozen record: {unbound}")
    stale = sorted(set(frozen_map) - set(current))
    if stale:
        raise RuntimeError(f"the frozen record binds file(s) no longer tracked: {stale}")
    mismatched = {
        rel: (frozen_map[rel], current[rel])
        for rel in current if frozen_map[rel] != current[rel]
    }
    if mismatched:
        raise RuntimeError(f"layer-D code drifted since freezing: {mismatched}")
    return frozen


def manifest(run_id: str, mode: str, seed: int, episodes: int, command: str) -> dict:
    import mujoco

    return {
        "contract": CONTRACT_ID,
        "run_id": run_id,
        "mode": mode,
        "command": command,
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_available": False,
        "python": sys.executable,
        "platform": platform.platform(),
        "versions": {
            "numpy": np.__version__,
            "torch": torch.__version__,
            "mujoco": mujoco.__version__,
        },
        "protocol": {
            "seed": seed,
            "condition": "zero_a",
            "declared_episode_total": episodes,
            "num_envs": 1,
            "decision_snapshot_log": True,
            "residual_step_log": True,
            "decision_phase_band": [0.45, 0.55],
            "late_gate_phase_start": 0.60,
            "held_out_seeds_untouched": list(HELD_OUT_SEEDS),
            "pool_membership": (
                "excluded from every fitting and test pool (R-gate reference seed)"
                if mode == "smoke"
                else ("preview only, never used for thresholds" if mode == "screen"
                      else "formal LOSO fold")
            ),
        },
        "input_sha256": {
            "contract": sha256(CONTRACT_PATH),
            "parent_contract": sha256(PARENT_CONTRACT_PATH),
            "frozen_reference": sha256(FROZEN_REFERENCE_PATH),
            "rgate_archive": sha256(RGATE_REFERENCE) if RGATE_REFERENCE.is_file() else None,
            # Section 5.3 pins the 77-column space in its own artifact and section 7.3 H-10'
            # requires the runs to say which pin they were sampled under; the approval
            # record is the authority that made these bytes sampleable.
            "frozen_model_space": (sha256(MODEL_SPACE_PATH)
                                   if MODEL_SPACE_PATH.is_file() else None),
            "approval_record": (sha256(APPROVAL_RECORD_PATH)
                                if APPROVAL_RECORD_PATH.is_file() else None),
        },
        "code_sha256": layer_d_hashes(),
        "status": "running",
    }


# ── R-gate ───────────────────────────────────────────────────────────────────

def _rgate_missing(value) -> bool:
    """``null``, ``NaN`` and an all-missing vector are one and the same absence.

    The layer-C archive stores a non-landing ``landing_xy`` as ``[NaN, NaN]`` while a
    strict-JSON artifact writes ``[null, null]`` (or ``null`` after a driver change), so
    the comparison must normalise all three spellings before measuring a difference.
    """
    if value is None:
        return True
    if isinstance(value, (list, tuple)):
        return all(_rgate_missing(v) for v in value)
    if isinstance(value, (bool, str, int, np.integer)):
        return False
    if isinstance(value, (float, np.floating)):
        return not math.isfinite(float(value))
    return False


def _rgate_delta(field: str, new, old) -> float | str:
    """0.0 for equal, else the discrepancy.  ``null`` and ``NaN`` are the same absence.

    A NaN-vs-NaN list element must not fall through to ``abs(nan - nan)``, which is NaN
    and therefore compares false against every threshold: an absent landing would look
    bit-identical to a present one.  Elements recurse through this same function so the
    absence rule is applied per coordinate.
    """
    if isinstance(new, bool) or isinstance(old, bool):
        return 0.0 if bool(new) == bool(old) else 1.0
    if isinstance(new, str) or isinstance(old, str):
        return 0.0 if str(new) == str(old) else f"{new!r} != {old!r}"
    new_missing = _rgate_missing(new)
    old_missing = _rgate_missing(old)
    if new_missing or old_missing:
        return 0.0 if (new_missing and old_missing) else 1.0
    if isinstance(new, (list, tuple)) or isinstance(old, (list, tuple)):
        if not (isinstance(new, (list, tuple)) and isinstance(old, (list, tuple))):
            return 1.0
        if len(new) != len(old):
            return 1.0
        worst = 0.0
        for a, b in zip(new, old):
            delta = _rgate_delta(field, a, b)
            magnitude = delta if isinstance(delta, float) else float("inf")
            worst = max(worst, magnitude)
        return worst
    return float(abs(float(new) - float(old)))


def run_rgate(new_episodes: list[dict], archive_path: Path, n: int) -> dict:
    """Positional prefix comparison against the EXP-009 zero_a archive (section 6.2)."""
    archive = json.loads(archive_path.read_text())
    reference = archive["zero_a"][:n] if isinstance(archive, dict) else archive[:n]
    if len(new_episodes) < n:
        raise RuntimeError(f"R-gate needs {n} episodes, have {len(new_episodes)}")
    per_field = {field: 0.0 for field in RGATE_FIELDS}
    worst: dict[str, object] = {}
    for i, (new_ep, old_ep) in enumerate(zip(new_episodes[:n], reference)):
        for field in RGATE_FIELDS:
            if field not in new_ep:
                raise RuntimeError(f"episode {i} lacks the R-gate field {field}")
            if field not in old_ep:
                raise RuntimeError(f"archive episode {i} lacks the R-gate field {field}")
            delta = _rgate_delta(field, new_ep[field], old_ep.get(field))
            magnitude = delta if isinstance(delta, float) else float("inf")
            if magnitude > per_field[field]:
                per_field[field] = magnitude
                worst[field] = {"episode": i, "new": new_ep[field], "archive": old_ep.get(field),
                                "delta": delta}
    nonzero = {f: v for f, v in per_field.items() if v != 0.0}
    return {
        "episodes_compared": n,
        "fields": list(RGATE_FIELDS),
        "max_abs_delta_per_field": per_field,
        "worst_episode_per_field": worst,
        "bit_identical": not nonzero,
        "failed_fields": sorted(nonzero),
        "reference_archive": str(archive_path),
        "note": (
            "null and NaN are the same absence (contract 6.5); the archive side of "
            "landing_xy carries bare NaN for non-landing episodes"
        ),
    }


# ── accounting over the raw records ──────────────────────────────────────────

def decision_accounting(episodes: list[dict]) -> dict:
    """H-1 bookkeeping, measured rather than asserted.

    ``snapshot_write_attempt_rate`` is the fraction of episodes that carry either a
    snapshot or a ``missing:<closed reason>`` status; contract 6.4 makes an open-set
    code or a status-less episode a hard error instead of letting it dilute the rate.
    """
    if not episodes:
        raise ValueError("decision_accounting needs at least one complete episode")
    recorded = 0
    attempts = 0
    reasons: dict[str, int] = {}
    for ep in episodes:
        status = ep.get("decision_status")
        if status == "recorded":
            recorded += 1
            attempts += 1
            continue
        if not (isinstance(status, str) and status.startswith("missing:")):
            raise RuntimeError(
                f"episode carries neither a snapshot nor a missing status: {status!r}"
            )
        reason = ep.get("decision_missing_reason")
        if reason not in DECISION_REASON_CODES:
            raise RuntimeError(f"open-set decision reason code: {reason!r} in {status!r}")
        attempts += 1
        reasons[reason] = reasons.get(reason, 0) + 1
    stop_hits = {r: reasons[r] for r in STOP_REASON_CODES if r in reasons}
    commands = [
        (ep["decision_snapshot"] or {}).get("commanded_action")
        for ep in episodes if ep.get("decision_snapshot") is not None
    ]
    max_abs_cmd = max(
        (float(np.max(np.abs(np.asarray(c, dtype=np.float64)))) for c in commands), default=0.0
    )
    total = len(episodes)
    return {
        "episodes": total,
        "snapshot_write_attempt_rate": attempts / total,
        "recorded_rate": recorded / total,
        "decision_missing_rate": (total - recorded) / total,
        "missing_reason_counts": reasons,
        "stop_condition_codes": stop_hits,
        "snapshot_commanded_action_max_abs_rad": max_abs_cmd,
        "band_hit_count_values": sorted({
            ep["decision_timing"]["decision_band_hit_count"]
            for ep in episodes if ep.get("decision_timing")
        }),
        "protocol_stop": bool(stop_hits),
    }


# ── run ──────────────────────────────────────────────────────────────────────

def execute(mode: str, run_id: str, formal_seed: int | None = None) -> dict:
    if mode == "formal":
        if formal_seed is None:
            raise RuntimeError("formal mode requires --formal-seed; run one process per seed")
        seed, episodes = formal_seed, FORMAL_EPISODES_PER_SEED
    elif mode == "smoke":
        seed, episodes = SMOKE_SEED, SMOKE_EPISODES
    elif mode == "screen":
        seed, episodes = SCREEN_SEED, SCREEN_EPISODES
    else:
        raise RuntimeError(f"unknown mode {mode}")
    assert_seed_allowed(seed, mode)
    return _run(mode, run_id, seed, episodes)


def _run(mode: str, run_id: str, seed: int, episodes: int) -> dict:
    frozen = check_layer_d_binding()
    out_dir = RUN_ROOT / f"{run_id}_{mode}_seed{seed}"
    if out_dir.exists():
        raise FileExistsError(f"new run directory required: {out_dir}")
    out_dir.mkdir(parents=True)
    log_file = (out_dir / "run.log").open("w")
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)

    command = " ".join([sys.executable, str(Path(__file__).relative_to(ROOT)), *sys.argv[1:]])
    entry = manifest(run_id, mode, seed, episodes, command)
    print(f"[{CONTRACT_ID}] {mode} seed={seed} episodes={episodes} run_id={run_id}")

    cfg = build_snapshot_cfg(decision_snapshot_log=True, residual_step_log=True)
    metrics, records = evaluate_policy(
        cfg, num_episodes=episodes, policy=None,
        # evaluate_policy's budget is TOTAL windows, not per episode; the sibling
        # drivers all scale it by the requested episode count.
        max_steps=max(400, episodes * MAX_STEPS_PER_EPISODE),
        seed=seed, return_episodes=True,
    )
    if len(records) != episodes:
        raise RuntimeError(f"driver returned {len(records)} records, declared {episodes}")

    for i, ep in enumerate(records):
        ep["seed"] = seed
        ep["run_id"] = run_id
        ep["condition"] = "zero_a"
        ep["episode_index"] = i

    entry["simulated_episode_total"] = len(records)
    entry["decision_accounting"] = decision_accounting(records)
    entry["test_step_total_file"] = str(RUN_ROOT / "s1a_test_report.json")
    entry["layer_d_frozen_sha256"] = frozen["post_change_sha256"]
    entry["metrics"] = metrics
    if mode == "smoke":
        entry["rgate"] = run_rgate(records, RGATE_REFERENCE, SMOKE_EPISODES)
        print(f"[rgate] bit_identical={entry['rgate']['bit_identical']} "
              f"failed={entry['rgate']['failed_fields']}")
    write_strict_json(out_dir / "episodes.json", {"zero_a": records})
    entry["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    entry["status"] = "complete"
    write_strict_json(out_dir / "metrics.json", metrics)
    write_strict_json(out_dir / "manifest.json", entry)
    if entry["decision_accounting"]["protocol_stop"]:
        print("[STOP] a structural decision reason code fired; sampling halts per contract 6.4")
    elif mode == "smoke" and not entry["rgate"]["bit_identical"]:
        print("[STOP] R-gate failed; do not proceed to screen or formal")
    print(f"[{CONTRACT_ID}] wrote {out_dir}")
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "screen", "formal", "rgate"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--formal-seed", type=int, default=None)
    parser.add_argument("--smoke-dir", default=None, help="rgate mode: directory to re-check")
    args = parser.parse_args()
    if args.mode == "rgate":
        smoke = Path(args.smoke_dir)
        records = json.loads((smoke / "episodes.json").read_text())["zero_a"]
        report = run_rgate(records, RGATE_REFERENCE, len(records))
        print(json.dumps(report, indent=2))
        return
    if args.run_id is None:
        args.run_id = dt.datetime.now().strftime("%Y%m%d-%H%M") + f"_{CONTRACT_ID}"
    execute(args.mode, args.run_id, formal_seed=args.formal_seed)


if __name__ == "__main__":
    main()
