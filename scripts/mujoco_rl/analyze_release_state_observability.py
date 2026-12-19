#!/usr/bin/env python3
"""EXP-20261119-010-B S1b: the pre-frozen LOSO analyzer for the revision-(b) test.

Written and hashed *before* any S2c' episode is sampled (contract section 8, S1b') so that
no threshold, feature list or fitting choice can be tuned against the formal data.  It
answers one question (contract section 1): does the decision-time state expanded by the 35
fixed square columns of section 5.3 predict the zero-action landing point better than
``|release_velocity|`` does.

Modes:

* ``--selftest``       deterministic synthetic records (zero simulated episodes) that prove
                       the pipeline works *and* that every hard gate is able to fail.  This
                       is the only mode that can run before S2a'.
* ``model_space_payload`` (no CLI flag) is the single enumeration of the 77 columns, with
                       their source block, axis, unit and transform.  The S1b' freeze tool is
                       the only writer of ``frozen_model_space_revision_b.json``, and it calls
                       this function, so there is no second table to disagree with.  The
                       parent batch's appendix-A manifest is inherited read-only; this file
                       no longer emits one, because two live copies of one whitelist is how a
                       later batch fits columns it does not declare.
* ``formal``           load the three S2c' run directories plus the S2a' R-gate evidence and
                       produce the gate table, the M1-M4b ladder, the five square ablations,
                       placebo, block holdout, bootstrap intervals and reporting diagnostics.
                       It refuses to run before the S1a'/S1b' artifacts are on disk.

Every fitting choice is fixed here: raw (unstandardised) design columns, unpenalised
intercept, ridge alpha taken from ``ALPHA_GRID`` by 5 contiguous inner folds over training
rows in episode order, paired per-episode bootstrap with 2000 draws, and a placebo that
permutes whole 42-dimensional snapshot rows inside each fold and only *then* expands the
squares (contract 7.3 H-8': the opposite order would break the internal consistency between
a squared column and its own linear column and would not measure this batch's increment).
Randomised steps use seeds 20261120 (bootstrap) and 20261121 (placebo) -- fresh streams,
because 20261119 was spent on the parent batch, whose results are already known.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from collect_release_state_observability import (  # noqa: E402
    APPROVAL_RECORD_PATH,
    CONTRACT_ID,
    FORMAL_EPISODES_PER_SEED,
    FORMAL_SEEDS,
    HELD_OUT_SEEDS,
    PARENT_BATCH_SEEDS,
    RGATE_REFERENCE,
    RUN_ROOT,
    SMOKE_EPISODES,
    SNAPSHOT_SCHEMA_KEYS,
    decision_accounting,
    json_safe,
    layer_d_hashes,
    sha256,
    write_strict_json,
)

CONTRACT_PATH = ROOT / (
    "docs/research_agent/contracts/EXP-20261119-010-B-revision-b-quadratic-state.md"
)
PARENT_CONTRACT_PATH = ROOT / (
    "docs/research_agent/contracts/EXP-20261119-010-P1-protocol-correction.md"
)
S1A_REPORT_PATH = RUN_ROOT / "s1a_test_report.json"
HASH_LAYER_D_PATH = RUN_ROOT / "hash_layer_revision_b.json"
MODEL_SPACE_PATH = RUN_ROOT / "frozen_model_space_revision_b.json"
PREFLIGHT_PATH = RUN_ROOT / "b_preflight.json"
# Section 4.1 inherits the appendix-A whitelist product unchanged, so the analyzer reads the
# parent's bytes instead of re-emitting a copy under the new root -- two live copies of one
# whitelist is how a later batch ends up fitting different columns than it claims.
INHERITED_FEATURE_MANIFEST = ROOT / (
    "artifacts/drop_serve/release_state_observability/EXP-20261119-010/"
    "frozen_feature_manifest.json"
)

# EXP-20261119-010-P1 item E1: the H-5 cross-check is anchored on the decision step, not
# on the gate rising edge.  The three quantities below are the frozen operating point of
# the parent contract section 5 (sim_dt 0.00025 x decimation 80 = one 50 Hz control
# period; the post-strike ballistic window t_post), and gate_h5 additionally refuses a
# run whose manifest advertises a different ``late_gate_phase_start``, so a constant here
# cannot silently disagree with the sampled data.
CONTROL_PERIOD_S = 0.020
T_POST_S = 0.17
LATE_GATE_PHASE_START = 0.60
PERIOD_IN_PHASE = CONTROL_PERIOD_S / T_POST_S

# Evidence names keep the parent batch's role-based spelling inside this batch's own run
# root, because the collector's manifest points at ``RUN_ROOT/s1a_test_report.json`` and a
# rename would leave every manifest citing a file that does not exist.  ``EXP010_EVIDENCE_TAG``
# lets a later protocol correction re-run the same checks into a *new* file instead of
# rewriting history.
EVIDENCE_TAG = os.environ.get("EXP010_EVIDENCE_TAG", "s1b").lower()
SELFTEST_NAME = f"{EVIDENCE_TAG}_selftest.json"

SEED_FOR_BOOTSTRAP = 20261120             # contract 010-B 7.2 (paired per-episode bootstrap)
SEED_FOR_PERMUTATION = 20261121           # contract 010-B 7.3 H-8' (placebo)
SEED_FOR_SYNTHETIC = 20261120             # the zero-episode selftest world only
ALPHA_GRID = np.logspace(-6.0, 6.0, 25)   # contract 7.4: alpha by inner CV
INNER_CV_FOLDS = 5
BOOTSTRAP_DRAWS = 2000
BLOCK_EPISODES = 20                       # contract 7.3 H-9
MAX_DECISION_MISSING_RATE = 0.02          # contract 7.3 H-1
MIN_LANDING_COVERAGE = 0.90               # contract 7.3 H-1
CENTRE_TARGET = np.array([2.47, 0.00])    # approved D-1a operating point

# ── appendix A: the single source of truth for the 42 whitelisted columns ───

R1 = "release_pos"
R2 = "release_vel"
R3 = "t_rel_at_decision"
S1 = "ball_pos_world"
S2 = "ball_vel_world"
S3 = "racket_site_pos_world"
S4 = "racket_site_linvel_world"
S5 = "racket_site_angvel_site"
S6 = "ball_pos_rel_racket"
S7 = "ball_vel_rel_racket"
S8 = "face_normal_world"
S9 = "n_dot"
S10 = "tt_contact_est"
S11 = "phase"
S12 = "steps_to_late_gate_start"
S13 = "q_ref_right_arm"

#: (block id, field, dim, unit/frame, provenance) -- appendix A, verbatim.
FEATURE_BLOCKS: tuple[tuple[str, str, int, str, str], ...] = (
    ("R1", R1, 3, "m", "snapshot release_pos (== top level release_position)"),
    ("R2", R2, 3, "m/s", "snapshot release_vel (== top level release_velocity)"),
    ("R3", R3, 1, "s", "snapshot t_rel_at_decision"),
    ("S1", S1, 3, "m", "snapshot, world frame"),
    ("S2", S2, 3, "m/s", "snapshot, world frame"),
    ("S3", S3, 3, "m", "snapshot, world frame"),
    ("S4", S4, 3, "m/s", "snapshot, world frame (T2: the frame sensor is world)"),
    ("S5", S5, 3, "rad/s", "snapshot, site frame (world reading rotated by site_xmat.T)"),
    ("S6", S6, 3, "m", "snapshot, racket site frame (F14)"),
    ("S7", S7, 3, "m/s", "snapshot, racket site frame (F14)"),
    ("S8", S8, 3, "unit", "snapshot, site +Y axis in world"),
    ("S9", S9, 1, "m", "snapshot, signed normal gap minus r_ball"),
    ("S10", S10, 1, "s", "snapshot, appendix B frozen-face root -- see D-4, not a countdown"),
    ("S11", S11, 1, "unit", "snapshot phase_at_action"),
    ("S12", S12, 1, "control periods", "snapshot, open-loop derivation"),
    ("S13", S13, 7, "rad", "snapshot, reference joint state at the decision step"),
)
M4_NAMES: tuple[str, ...] = tuple(row[1] for row in FEATURE_BLOCKS)
FIELD_WIDTH: dict[str, int] = {row[1]: row[2] for row in FEATURE_BLOCKS}
FIELD_UNIT: dict[str, str] = {row[1]: row[3] for row in FEATURE_BLOCKS}
BLOCK_ID: dict[str, str] = {row[1]: row[0] for row in FEATURE_BLOCKS}
M4_DIM = sum(row[2] for row in FEATURE_BLOCKS)
#: M2 is the pre-registered baseline B1: the scalar speed of the release vector.
M2_NAMES = ("release_speed",)
M3_NAMES = (R1, R2)

# ── appendix A' / contract B 5.2-5.3: the fixed square block, 42 -> 77 ──────

#: The inclusion predicate of section 5.2, stated once.  It reads the *unit column* of
#: appendix A and nothing else -- no coefficient, no old fold, no measured gain.  Keeping it
#: as data means the rule can be re-derived by a verifier from the same table the columns
#: come from.
SQUARE_UNITS = ("m", "m/s", "rad/s", "rad")

#: Section 5.2's exclusions, each justified by a structural property of the protocol.  They
#: are recorded so that a reader can see the rule was applied, not the result picked.
SQUARE_EXCLUSIONS = {
    R3: ("s", "time scalar: the decision band is 0.10 wide and the phase grid step is "
              "0.117647, so the protocol itself pins this column inside a +-3 % window; "
              "x^2 is affine-redundant with x"),
    S10: ("s", "time scalar, and appendix B already computes it as a second-order root of "
               "the same whitelisted quantities, so it is not an independent physical "
               "quantity; per D-4 it is a deterministic contact-geometry feature only"),
    S11: ("unit", "dimensionless and pinned to a narrow window by the decision band"),
    S12: ("control periods", "dimensionless discrete count; on the measured support "
                             "{1, 2} x^2 == 3x - 2 holds exactly, so it is collinear"),
    S8: ("unit", "unit normal: the closure sum_i n_i^2 = 1 makes any squared component "
                 "affine-dependent on the other two (rank defect), and a direction cosine "
                 "is not an amplitude"),
}

AXIS_LABELS_3 = ("x", "y", "z")


def column_labels(field: str) -> tuple[str, ...]:
    """The per-component names of one block: ``x/y/z``, ``1..7``, or the bare scalar."""
    width = FIELD_WIDTH[field]
    if width == 1:
        return (field,)
    if width == 3:
        return tuple(f"{field}_{axis}" for axis in AXIS_LABELS_3)
    return tuple(f"{field}_{i}" for i in range(1, width + 1))


COLUMN_TO_FIELD: dict[str, str] = {n: f for f in M4_NAMES for n in column_labels(f)}

M4_COLUMN_NAMES: tuple[str, ...] = tuple(n for f in M4_NAMES for n in column_labels(f))

#: Selected by ``SQUARE_UNITS`` alone; in appendix-A order, which is section 5.3's table order.
SQUARE_BLOCKS: tuple[str, ...] = tuple(f for f in M4_NAMES if FIELD_UNIT[f] in SQUARE_UNITS)
SQUARED_NAMES: tuple[str, ...] = tuple(f"sq_{n}" for f in SQUARE_BLOCKS
                                       for n in column_labels(f))
M4B_NAMES: tuple[str, ...] = M4_NAMES + SQUARE_BLOCKS
M4B_COLUMN_NAMES: tuple[str, ...] = M4_COLUMN_NAMES + SQUARED_NAMES
M4B_DIM = sum(FIELD_WIDTH[f] for f in M4B_NAMES)

#: Section 7.4.1: the five pre-registered subtractions, named by appendix-A block id so the
#: report cannot drift from the contract sentence.  The value is the set of blocks whose
#: *squares* are dropped; the 42 linear columns always stay.
SQUARE_ABLATIONS: dict[str, tuple[str, ...]] = {
    "M4b_no_sq_S1_S2": ("S1", "S2"),
    "M4b_no_sq_S4_S5": ("S4", "S5"),
    "M4b_no_sq_S6_S7": ("S6", "S7"),
    "M4b_no_sq_S13": ("S13",),
    "M4b_no_squares": tuple(BLOCK_ID[f] for f in SQUARE_BLOCKS),
}


def ablated_columns(dropped_block_ids: tuple[str, ...]) -> tuple[str, ...]:
    keep = tuple(f for f in SQUARE_BLOCKS if BLOCK_ID[f] not in set(dropped_block_ids))
    return M4_COLUMN_NAMES + tuple(n for n in SQUARED_NAMES if COLUMN_TO_FIELD[n[3:]] in keep)


class ModelSpaceError(RuntimeError):
    """A design column that is neither an appendix-A column nor one of its own squares.

    Section 5.3 makes this a hard stop rather than a warning: an interaction column, a
    square of a block the unit rule excluded, or a column renamed after the fact all mean
    the model space is no longer the one the contract froze.
    """


def column_provenance(name: str) -> dict:
    """Resolve one column name back to exactly one appendix-A field, or raise.

    A product of two different fields -- the interaction columns section 10 forbids -- has
    no entry in ``COLUMN_TO_FIELD`` and therefore cannot be resolved here.  That is the
    structural test, so a fabricated name like ``sq_release_pos_x__ball_vel_world_y`` is
    refused rather than scored.
    """
    squared = name.startswith("sq_")
    base = name[3:] if squared else name
    field = COLUMN_TO_FIELD.get(base)
    if field is None:
        raise ModelSpaceError(f"{name!r} does not resolve to one appendix-A column")
    if squared:
        if FIELD_UNIT[field] not in SQUARE_UNITS:
            raise ModelSpaceError(f"{name!r}: unit {FIELD_UNIT[field]!r} is outside the "
                                  f"section 5.2 rule {SQUARE_UNITS}")
        if field not in SQUARE_BLOCKS:
            raise ModelSpaceError(f"{name!r}: {field} is not in the frozen square block")
    return {"name": name, "source_block": BLOCK_ID[field], "field": field,
            "unit": FIELD_UNIT[field], "transform": "x -> x^2" if squared else "x",
            "kind": "squared" if squared else "linear"}


def model_space_columns() -> tuple[str, ...]:
    return M4B_COLUMN_NAMES


def model_space_payload() -> dict:
    """The section 5.3 table as data: 77 columns, each with source block, axis, unit, transform."""
    columns = []
    for index, name in enumerate(M4B_COLUMN_NAMES):
        entry = column_provenance(name)
        base = name[3:] if name.startswith("sq_") else name
        entry["index"] = index
        entry["axis"] = base.removeprefix(entry["field"]).removeprefix("_") or None
        columns.append(entry)
    if len(columns) != M4B_DIM or M4B_DIM != 77:
        raise RuntimeError(f"section 5.3 says 77 columns, enumeration gives {len(columns)}")
    return {
        "contract": CONTRACT_ID, "stage": "S1b-prime", "git_available": False,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_of_truth": "scripts/mujoco_rl/analyze_release_state_observability.py "
                           "FEATURE_BLOCKS + SQUARE_UNITS",
        "n_linear": len(M4_COLUMN_NAMES), "n_squared": len(SQUARED_NAMES),
        "n_total": M4B_DIM,
        "inclusion_rule": {
            "statement": "square every component whose appendix-A unit is in the list",
            "units": list(SQUARE_UNITS),
            "reads": "the unit column only -- no coefficient, no old fold, no measured gain",
        },
        "excluded_blocks": {
            BLOCK_ID[field]: {"field": field, "unit": unit, "why": why}
            for field, (unit, why) in SQUARE_EXCLUSIONS.items()},
        "explicit_interaction_columns": 0,
        "disclosed_span_caveat": (
            "S6/S7 are difference-defined (R^T (p_ball - p_site)), so (S6_x)^2 spans an "
            "a*b term inside the space even though no explicit interaction column is added; "
            "contract section 5.4 keeps them and names H-8' as the control"),
        "column_order": list(M4B_COLUMN_NAMES),
        "columns": columns,
        "models": {
            "M4b": {"kind": "ridge", "dim": M4B_DIM,
                    "features": list(M4B_COLUMN_NAMES)},
            **{name: {"kind": "ridge", "dim": len(ablated_columns(dropped)),
                      "drops_squared_blocks": list(dropped),
                      "features": list(ablated_columns(dropped))}
               for name, dropped in SQUARE_ABLATIONS.items()},
        },
    }


def frozen_model_space_from(payload: dict) -> dict:
    """Verify a model-space payload against the enumeration in this module, or raise.

    This is the check ``frozen_model_space`` applies to the disk artifact, factored out so
    the selftest can hand it a deliberately broken payload before S1b' writes the real one.
    Order is part of the contract (section 5.3 fixes the column order), so a shuffled list
    with the right contents still refuses: the design matrix is built by position.
    """
    if tuple(payload.get("column_order", ())) != M4B_COLUMN_NAMES:
        raise ModelSpaceError(
            "the model space lists a different column order than the analyzer enumerates; "
            f"expected {len(M4B_COLUMN_NAMES)} columns, got {list(payload.get('column_order', ()))[:3]}...")
    counts = (payload.get("n_linear"), payload.get("n_squared"), payload.get("n_total"))
    if counts != (len(M4_COLUMN_NAMES), len(SQUARED_NAMES), M4B_DIM):
        raise ModelSpaceError(f"model space dimension mismatch: {counts} is not "
                              f"{(len(M4_COLUMN_NAMES), len(SQUARED_NAMES), M4B_DIM)}")
    if payload.get("explicit_interaction_columns") != 0:
        raise ModelSpaceError("the frozen model space admits interaction columns")
    per_column = payload.get("columns")
    if not isinstance(per_column, list) or len(per_column) != M4B_DIM:
        raise ModelSpaceError("the model space carries no per-column provenance table")
    for entry in per_column:
        expected = column_provenance(entry["name"])
        if entry["index"] != M4B_COLUMN_NAMES.index(entry["name"]):
            raise ModelSpaceError(f"{entry['name']} is listed at index {entry['index']}")
        for key, value in expected.items():
            if entry.get(key) != value:
                raise ModelSpaceError(f"{entry['name']}: provenance {key}={entry.get(key)!r} "
                                      f"is not the analyzer's {value!r}")
    return payload


def frozen_model_space() -> dict:
    """The pinned model space: the disk artifact once S1b' has written it, else the module.

    Formal analysis requires the artifact (``main`` refuses without it); the selftest runs
    before the freeze and falls back to the in-module enumeration, which the freeze tool
    then has to reproduce byte for byte.
    """
    if MODEL_SPACE_PATH.is_file():
        payload = frozen_model_space_from(strict_load(MODEL_SPACE_PATH))
        payload["source"] = "frozen_artifact"
        return payload
    payload = model_space_payload()
    payload["source"] = "module_enumeration_pre_freeze"
    return payload


def verify_inherited_appendix_a() -> dict:
    """Contract 4.1: appendix A is inherited from the parent batch, unchanged.

    The parent's ``frozen_feature_manifest.json`` is the only live copy of the 42-column
    whitelist, so this re-derives its hash and its per-block table from ``FEATURE_BLOCKS``
    and refuses if anything moved.  There is deliberately no second emitter in this batch:
    two copies of one whitelist is how a later run fits columns it does not declare.
    """
    manifest = strict_load(INHERITED_FEATURE_MANIFEST)
    canonical = json.dumps([[block_id, field, width, unit, provenance]
                            for block_id, field, width, unit, provenance in FEATURE_BLOCKS])
    if sha256_text(canonical) != manifest["whitelist_sha256"]:
        raise RuntimeError("appendix A moved: this analyzer's FEATURE_BLOCKS no longer "
                           "reproduce the parent batch's whitelist hash")
    if manifest["m4_dim"] != M4_DIM:
        raise RuntimeError(f"the inherited manifest says {manifest['m4_dim']} dims, "
                           f"the analyzer enumerates {M4_DIM}")
    for block_id, field, width, unit, provenance in FEATURE_BLOCKS:
        entry = manifest["blocks"][block_id]
        if (entry["field"], entry["dim"], entry["unit"], entry["provenance"]) != (
                field, width, unit, provenance):
            raise RuntimeError(f"block {block_id} differs from the inherited manifest")
    return {
        "path": str(INHERITED_FEATURE_MANIFEST.relative_to(ROOT)),
        "sha256": sha256(INHERITED_FEATURE_MANIFEST),
        "whitelist_sha256": manifest["whitelist_sha256"],
        "m4_dim": M4_DIM,
        "n_blocks": len(FEATURE_BLOCKS),
        "emitter": "parent batch EXP-20261119-010 (no re-emission in this revision)",
    }

#: H-3 denylist: the WP1 section 6 forbidden channels plus every post-strike field.
FORBIDDEN_FEATURES = frozenset({
    "prestrike_ball_pos", "prestrike_ball_vel", "t_hit", "landing_xy", "landing_error",
    "landed", "legal_serve", "net_contact", "net_cross", "far_side_bounce",
    "near_side_bounce", "contact", "serve_state", "failure_reason", "success",
    "target_xy", "target_idx", "episode_length_steps", "episode_termination_reason",
    "hand_contact_count", "post_release_hand_contacts", "residual_authorized_steps",
    "residual_cmd_outside_authorized_max_rad",
    "residual_ctrl_minus_reference_outside_authorized_max_rad",
    "decision_status", "decision_missing_reason", "physical_grasp",
    "seed", "run_id", "condition", "episode_index",
    "racket_site_linvel_sensor_raw", "racket_site_angvel_sensor_raw",
    "racket_site_xmat_flat", "residual_gate", "commanded_action", "tt_contact_status",
    "t_abs_s",
})
DECISION_TIMING_FIELDS = (
    "gate_rising_edge_step", "late_gate_start_step", "authorized_step_count",
    "decision_band_hit_count", "terminal_phase",
)
IDENTITY_FIELDS = ("seed", "run_id", "condition", "episode_index")
STOP_CODES = ("gate_window_absent", "snapshot_write_defect")
CLASSIFICATION_LABELS = ("legal_serve", "net_contact", "landed")


class FeatureMissingError(RuntimeError):
    """A whitelisted snapshot column is absent on an episode the analysis must use.

    Imputing it would be a post-hoc fitting choice made after seeing the formal data, and
    dropping the episode would be survivor bias, so the only legal response is to stop.
    """


def strict_load(path: Path):
    """Read a WP2 artifact with a strict parser so a bare NaN cannot hide in plain sight."""
    def reject(token):
        raise ValueError(f"non-strict JSON token {token!r} in {path}")
    return json.loads(path.read_text(), parse_constant=reject)


# ── record loading ──────────────────────────────────────────────────────────

def discover_formal_runs(run_root: Path) -> dict[int, dict]:
    """Exactly one completed S2c directory per formal seed, else refuse to analyse."""
    found: dict[int, dict] = {}
    for directory in sorted(run_root.glob("*_formal_seed*")):
        episodes_path = directory / "episodes.json"
        manifest_path = directory / "manifest.json"
        if not episodes_path.is_file():
            continue
        manifest = strict_load(manifest_path)
        if manifest.get("status") != "complete":
            raise RuntimeError(f"run {directory.name} is {manifest.get('status')!r}, not complete")
        seed = manifest["protocol"]["seed"]
        if seed in found:
            raise RuntimeError(
                f"two formal directories for seed {seed}: {found[seed]['dir'].name} and "
                f"{directory.name}; pick one and analyse a new directory")
        found[seed] = {"dir": directory, "manifest": manifest,
                       "records": strict_load(episodes_path)["zero_a"]}
    missing = [s for s in FORMAL_SEEDS if s not in found]
    extra = [s for s in found if s not in FORMAL_SEEDS]
    if missing or extra:
        raise RuntimeError(f"the formal pool must be exactly {list(FORMAL_SEEDS)}; "
                           f"missing={missing} unexpected={extra}")
    return {seed: found[seed] for seed in FORMAL_SEEDS}


def load_smoke_rgate(run_root: Path) -> dict:
    """H-2 evidence as recorded by S2a; this analyzer never re-runs physics."""
    for directory in reversed(sorted(run_root.glob("*_smoke_seed*"))):
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = strict_load(manifest_path)
        if manifest.get("mode") == "smoke" and "rgate" in manifest:
            return {"run_dir": directory.name, "status": manifest.get("status"),
                    **manifest["rgate"]}
    raise RuntimeError(f"no S2a smoke run with an rgate block under {run_root}; "
                       "H-2 has no evidence, so formal analysis is not permitted")


# ── feature extraction ──────────────────────────────────────────────────────

def snapshot_column(record: dict, field: str) -> np.ndarray:
    width = FIELD_WIDTH[field]
    if field in (R1, R2, R3):
        snapshot = record.get("decision_snapshot")
        if snapshot is None:
            raise FeatureMissingError(f"{field}: the episode has no snapshot")
        value = snapshot[field]
    else:
        value = record["decision_snapshot"][field]
    vector = (np.atleast_1d(np.asarray(value, dtype=np.float64))
              if value is not None else None)
    if vector is None:
        raise FeatureMissingError(
            f"{field} of episode {record.get('episode_index')} is null; imputing it would be "
            "a post-hoc fitting choice and dropping it would be survivor bias")
    if vector.size != width:
        raise FeatureMissingError(f"{field}: expected {width} components, got {vector.size}")
    if not np.all(np.isfinite(vector)):
        raise FeatureMissingError(
            f"{field} of episode {record.get('episode_index')}: non-finite {vector.tolist()}")
    return vector


def build_matrix(records: list[dict], names: tuple[str, ...]) -> np.ndarray:
    return np.vstack([np.concatenate([snapshot_column(record, field) for field in names])
                      for record in records])


def square_matrix(records: list[dict], blocks: tuple[str, ...]) -> np.ndarray:
    """The x -> x^2 block of section 5.3, taken component by component.

    Squares are always re-derived from whatever the record's snapshot holds.  That is what
    makes the H-8' placebo order correct without a second code path: ``permute_feature_rows``
    writes the shuffled 42 values back into the snapshot, so the squares of a permuted row
    are the squares of *that* row, never an independently shuffled column.
    """
    return build_matrix(records, blocks) ** 2


def square_blocks_for(model: str) -> tuple[str, ...]:
    """The square blocks a model name selects; raises for a name that is not registered."""
    if model == "M4b":
        return SQUARE_BLOCKS
    if model not in SQUARE_ABLATIONS:
        raise RuntimeError(f"unknown M4b-family model {model!r}")
    dropped = set(SQUARE_ABLATIONS[model])
    return tuple(f for f in SQUARE_BLOCKS if BLOCK_ID[f] not in dropped)


def design(records: list[dict], model: str) -> np.ndarray:
    if model == "M1":
        return np.ones((len(records), 1))
    if model == "M2":
        speed = np.linalg.norm(
            np.array([record["release_velocity"] for record in records], dtype=np.float64),
            axis=1)
        return speed[:, None]
    if model.startswith("M4b"):
        squares = square_blocks_for(model)
        linear = build_matrix(records, M4_NAMES)
        if not squares:
            return linear                      # M4b_no_squares is M4 by construction
        return np.hstack([linear, square_matrix(records, squares)])
    return build_matrix(records, {
        "M3": M3_NAMES,
        "M4": M4_NAMES,
    }[model])


MODEL_FEATURES = {
    "M1": (), "M2": M2_NAMES, "M3": M3_NAMES, "M4": M4_NAMES,
    # The M4b family is named by explicit column, not by block: provenance has to show all
    # 77 (and which of them survived an ablation), because the contract's whole claim is that
    # the column set is fixed in advance.
    "M4b": M4B_COLUMN_NAMES,
    **{name: ablated_columns(dropped) for name, dropped in SQUARE_ABLATIONS.items()},
}
MODEL_KIND = {"M1": "const", "M2": "ols", "M3": "ridge", "M4": "ridge"}
MODEL_KIND.update({name: "ridge" for name in MODEL_FEATURES if name.startswith("M4b")})


def valid_landing(record: dict) -> bool:
    value = record.get("landing_xy")
    if value is None:
        return False
    return all(component is not None and math.isfinite(float(component))
               for component in value)


def is_recorded(record: dict) -> bool:
    return record.get("decision_status") == "recorded"


def landing_targets(records: list[dict]) -> np.ndarray:
    return np.array([[float(r["landing_xy"][0]), float(r["landing_xy"][1])] for r in records],
                    dtype=np.float64)


# ── the four pre-registered models ──────────────────────────────────────────

def ridge_fit(X: np.ndarray, Y: np.ndarray, alpha: float) -> np.ndarray:
    """Unpenalised intercept: center, solve on the centered block, recover the intercept."""
    xm, ym = X.mean(axis=0), Y.mean(axis=0)
    Xc, Yc = X - xm, Y - ym
    gram = Xc.T @ Xc + alpha * np.eye(X.shape[1])
    W = np.linalg.solve(gram, Xc.T @ Yc)
    return np.vstack([W, ym - xm @ W])


def select_alpha(X: np.ndarray, Y: np.ndarray) -> tuple[float, float]:
    """5 contiguous inner folds over training rows in episode order; joint SSE over axes."""
    count = X.shape[0]
    if count < INNER_CV_FOLDS * 2:
        raise RuntimeError(f"inner CV needs at least {INNER_CV_FOLDS * 2} training rows")
    edges = np.linspace(0, count, INNER_CV_FOLDS + 1).astype(int)
    errors = np.zeros(len(ALPHA_GRID))
    for fold in range(INNER_CV_FOLDS):
        test = np.arange(edges[fold], edges[fold + 1])
        keep = np.ones(count, dtype=bool)
        keep[test] = False
        Xtr, Ytr, Xte, Yte = X[keep], Y[keep], X[test], Y[test]
        for i, alpha in enumerate(ALPHA_GRID):
            weight = ridge_fit(Xtr, Ytr, float(alpha))
            errors[i] += float(np.sum((Xte @ weight[:-1] + weight[-1] - Yte) ** 2))
    best = int(np.argmin(errors))
    if not np.isfinite(errors[best]):
        raise RuntimeError("inner CV produced a non-fitted alpha; design matrix is degenerate")
    return float(ALPHA_GRID[best]), float(errors[best])


class Model:
    """One fitted model.  ``name`` carries the feature set so provenance is never implicit."""

    def __init__(self, name: str, X: np.ndarray, Y: np.ndarray):
        self.name = name
        self.kind = MODEL_KIND[name]
        self.feature_names = MODEL_FEATURES[name]
        self.train_rows = int(X.shape[0])
        if self.kind == "ridge":
            self.alpha, self.cv_sse = select_alpha(X, Y)
            self.weight = ridge_fit(X, Y, self.alpha)
        elif self.kind == "ols":
            self.alpha, self.cv_sse = 0.0, None
            self.weight = ridge_fit(X, Y, 0.0)
        elif self.kind == "const":
            self.alpha, self.cv_sse = None, None
            self.weight = np.array([Y.mean(axis=0)])
        else:
            raise RuntimeError(f"unknown model kind {self.kind}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.kind == "const":
            return np.tile(self.weight[-1], (X.shape[0], 1))
        return X @ self.weight[:-1] + self.weight[-1]

    def provenance(self) -> dict:
        return {"model": self.name, "kind": self.kind, "features": list(self.feature_names),
                "n_features": int(self.weight.shape[0] - 1),
                "alpha": self.alpha, "inner_cv_sse": self.cv_sse,
                "train_rows": self.train_rows}


def rmse_xy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((y_pred - y_true) ** 2, axis=1))))


# ── LOSO evaluation ─────────────────────────────────────────────────────────

def permute_feature_rows(records: list[dict], rng: np.random.Generator) -> list[dict]:
    """H-8: shuffle whole 42-D M4 rows inside one fold; targets stay attached.

    The release columns are shuffled together with the snapshot columns on purpose.  A
    placebo that kept R1-R3 in place would still hold M3's genuine information and would
    therefore measure the wrong thing; the contract question is whether the *fit* carries
    signal once the state-to-episode correspondence is destroyed.
    """
    X = build_matrix(records, M4_NAMES)
    rng.shuffle(X)
    out = []
    for row, record in zip(X, records):
        snapshot = dict(record["decision_snapshot"])
        offset = 0
        for field in M4_NAMES:
            width = FIELD_WIDTH[field]
            snapshot[field] = row[offset:offset + width].tolist()
            offset += width
        clone = dict(record)
        clone["decision_snapshot"] = snapshot
        out.append(clone)
    return out


def fold_eval(pools: dict[int, list[dict]], target_seed: int, model: str,
              permute: bool = False, rng: np.random.Generator | None = None) -> dict:
    """Fit on the two other seeds, predict the held-out seed, and keep per-episode errors."""
    train = [r for seed in FORMAL_SEEDS if seed != target_seed for r in pools[seed]]
    test = pools[target_seed]
    train_fit = [r for r in train if is_recorded(r) and valid_landing(r)]
    test_fit = [r for r in test if is_recorded(r) and valid_landing(r)]
    if permute:
        if rng is None:
            raise RuntimeError("permutation requires a generator")
        train_fit = permute_feature_rows(train_fit, rng)
        test_fit = permute_feature_rows(test_fit, rng)
    fitted = Model(model, design(train_fit, model), landing_targets(train_fit))
    y_test = landing_targets(test_fit)
    pred = fitted.predict(design(test_fit, model))
    return {
        "seed": target_seed, "model": model,
        "n_test_episodes": len(test), "n_analyzed": len(test_fit),
        "n_excluded_not_recorded": sum(1 for r in test if not is_recorded(r)),
        "n_excluded_no_landing": sum(1 for r in test
                                     if is_recorded(r) and not valid_landing(r)),
        "rmse_xy": rmse_xy(y_test, pred),
        "rmse_x": float(np.sqrt(np.mean((pred[:, 0] - y_test[:, 0]) ** 2))),
        "rmse_y": float(np.sqrt(np.mean((pred[:, 1] - y_test[:, 1]) ** 2))),
        "rmse_of_landing_error": float(np.sqrt(np.mean(
            (np.linalg.norm(pred - CENTRE_TARGET, axis=1)
             - np.linalg.norm(y_test - CENTRE_TARGET, axis=1)) ** 2))),
        "per_episode_xy_sq": per_episode_squared(y_test, pred),
        "provenance": fitted.provenance(),
    }


def per_episode_squared(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.sum((y_pred - y_true) ** 2, axis=1)


# ── H-9 same-seed block holdout ─────────────────────────────────────────────

def block_holdout(records: list[dict], model: str) -> dict:
    """Contiguous 20-episode blocks inside one seed, alternating train/test parity."""
    count = len(records)
    n_blocks = count // BLOCK_EPISODES
    if n_blocks * BLOCK_EPISODES != count:
        raise RuntimeError(f"{model}: {count} episodes is not a whole number of "
                           f"{BLOCK_EPISODES}-episode blocks, so H-9 is undefined here")
    blocks = [records[i * BLOCK_EPISODES:(i + 1) * BLOCK_EPISODES] for i in range(n_blocks)]
    predictions, truths = [], []
    for parity in (0, 1):
        train = [r for b, block in enumerate(blocks) if b % 2 != parity for r in block]
        test = [r for b, block in enumerate(blocks) if b % 2 == parity for r in block]
        train_fit = [r for r in train if is_recorded(r) and valid_landing(r)]
        test_fit = [r for r in test if is_recorded(r) and valid_landing(r)]
        fitted = Model(model, design(train_fit, model), landing_targets(train_fit))
        predictions.append(fitted.predict(design(test_fit, model)))
        truths.append(landing_targets(test_fit))
    y_pred = np.vstack(predictions)
    y_true = np.vstack(truths)
    return {"rmse_xy": rmse_xy(y_true, y_pred), "n_analyzed": int(y_true.shape[0])}


# ── classification diagnostics (contract 7.4.2, report only) ────────────────

def zscore(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Logistic fitting on raw 42-D units diverges; standardisation is stated and bounded."""
    mean, sd = train.mean(axis=0), train.std(axis=0)
    sd[sd == 0.0] = 1.0
    return (train - mean) / sd, (test - mean) / sd


def logistic_fit(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    X1 = np.hstack([X, np.ones((X.shape[0], 1))])
    weight = np.zeros(X1.shape[1])
    penalty = alpha * np.eye(X1.shape[1])
    penalty[-1, -1] = 0.0
    for _ in range(60):
        p = 1.0 / (1.0 + np.exp(-np.clip(X1 @ weight, -30.0, 30.0)))
        w = np.clip(p * (1.0 - p), 1e-8, None)
        grad = X1.T @ (p - y) + penalty @ weight
        hessian = X1.T @ (X1 * w[:, None]) + penalty
        step = np.linalg.solve(hessian, grad)
        if not np.all(np.isfinite(step)):
            raise RuntimeError("logistic Newton step went non-finite; rescale or stop")
        weight = weight - step
        if float(np.max(np.abs(step))) < 1e-10:
            break
    return weight


def logistic_predict(X: np.ndarray, weight: np.ndarray) -> np.ndarray:
    X1 = np.hstack([X, np.ones((X.shape[0], 1))])
    return 1.0 / (1.0 + np.exp(-np.clip(X1 @ weight, -30.0, 30.0)))


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(-score, kind="stable")
    ordered = y[order]
    tp = np.cumsum(ordered)
    precision = tp / (np.arange(len(ordered)) + 1.0)
    recall = tp / max(float(tp[-1]), 1.0)
    previous = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - previous) * precision))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    total = float(len(y))
    ece = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            ece += (float(mask.sum()) / total) * abs(
                float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def classification_fold(pools: dict[int, list[dict]], target_seed: int, model: str) -> dict:
    """Denominator = every complete episode of the held-out seed (AGENTS.md section 5)."""
    train = [r for seed in FORMAL_SEEDS if seed != target_seed for r in pools[seed]]
    test = pools[target_seed]
    if model == "M4":
        train = [r for r in train if is_recorded(r)]
        test = [r for r in test if is_recorded(r)]
    out: dict[str, object] = {"model": model, "seed": target_seed, "n_episodes": len(test)}
    if model == "M1":
        X_train = X_test = None
    else:
        X_train_raw, X_test_raw = design(train, model), design(test, model)
        X_train, X_test = zscore(X_train_raw, X_test_raw)
    for label in CLASSIFICATION_LABELS:
        y_train = np.array([float(bool(r[label])) for r in train])
        y_test = np.array([float(bool(r[label])) for r in test])
        if model == "M1":
            out[label] = {"base_rate_held_out": float(y_test.mean()) if len(y_test) else None,
                          "predictor": "base rate", "ece_10bin": None, "brier": None,
                          "recall_at_0p5": None, "pr_auc": None,
                          "confusion": {"tn": int((y_test == 0).sum()), "fp": 0, "fn": 0,
                                        "tp": int((y_test == 1).sum())}}
            continue
        try:
            alpha, _ = select_alpha(X_train, y_train[:, None])
            p = logistic_predict(X_test, logistic_fit(X_train, y_train, alpha))
        except (np.linalg.LinAlgError, ValueError) as error:
            # Report only: a separable/singular label must not abort the regression gates,
            # and it must not be silently dropped either.
            out[label] = {"error": f"{type(error).__name__}: {error}",
                          "base_rate_held_out": float(y_test.mean()) if len(y_test) else None}
            continue
        pred = p >= 0.5
        positives = int((y_test == 1).sum())
        out[label] = {
            "alpha": alpha,
            "base_rate_held_out": float(y_test.mean()) if len(y_test) else None,
            "ece_10bin": expected_calibration_error(y_test, p),
            "brier": float(np.mean((p - y_test) ** 2)),
            "recall_at_0p5": (float(((pred) & (y_test == 1)).sum()) / positives
                              if positives else None),
            "pr_auc": average_precision(y_test, p),
            "confusion": {"tn": int(((~pred) & (y_test == 0)).sum()),
                          "fp": int(((pred) & (y_test == 0)).sum()),
                          "fn": int(((~pred) & (y_test == 1)).sum()),
                          "tp": int(((pred) & (y_test == 1)).sum())},
        }
    return out


# ── bootstrap and reachability (contract 7.5) ───────────────────────────────

def paired_bootstrap(err_model: np.ndarray, err_base: np.ndarray,
                     draws: int = BOOTSTRAP_DRAWS, seed: int = SEED_FOR_BOOTSTRAP) -> dict:
    if len(err_model) != len(err_base) or len(err_model) == 0:
        raise RuntimeError("paired bootstrap needs two equal non-empty error vectors")
    rng = np.random.default_rng(seed)
    n = len(err_model)
    indices = rng.integers(0, n, size=(draws, n))
    ratios = 1.0 - np.sqrt(err_model[indices].mean(axis=1)) / np.sqrt(err_base[indices].mean(axis=1))
    return {
        "draws": draws, "seed": seed, "n_episodes": n,
        "delta_point": 1.0 - math.sqrt(float(err_model.mean()))
                       / math.sqrt(float(err_base.mean())),
        "ci95": [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))],
        "bootstrap_sd": float(ratios.std(ddof=1)),
        "prior_se_rel_rmse_ratio": float(1.0 / math.sqrt(2.0 * n)),
        "positive_in_every_draw": bool(np.all(ratios > 0.0)),
    }


# ── hard gates ──────────────────────────────────────────────────────────────

def make_gate(name: str, threshold: str, passed: bool, detail: dict) -> dict:
    """A gate row is data, not prose: the detail carries the numbers that decided it."""
    return {"gate": name, "threshold": threshold, "pass": bool(passed), "detail": detail}


def gate_h1(pools: dict[int, list[dict]], per_seed: dict[int, dict]) -> tuple[bool, dict]:
    detail: dict[str, dict] = {}
    passed = True
    for seed, summary in per_seed.items():
        accounting = summary["decision_accounting"]
        ok = (accounting["episodes"] == FORMAL_EPISODES_PER_SEED
              and accounting["snapshot_write_attempt_rate"] == 1.0
              and accounting["decision_missing_rate"] <= MAX_DECISION_MISSING_RATE
              and not accounting["stop_condition_codes"]
              and summary["landing_coverage"] >= MIN_LANDING_COVERAGE)
        passed = passed and ok
        detail[str(seed)] = {**accounting, "landing_coverage": summary["landing_coverage"],
                             "pass": ok}
    return passed, detail


def gate_h2(rgate: dict) -> tuple[bool, dict]:
    failed = sorted(f for f, v in rgate["max_abs_delta_per_field"].items() if v != 0.0)
    return (bool(rgate["bit_identical"]) and not failed), {
        "smoke_run_dir": rgate["run_dir"], "smoke_status": rgate.get("status"),
        "episodes_compared": rgate["episodes_compared"], "failed_fields": failed,
        "max_abs_delta_per_field": rgate["max_abs_delta_per_field"],
        "reference_archive": rgate.get("reference_archive", str(RGATE_REFERENCE)),
        "flag_on_off_bit_identity": (
            "unit test T3 (test_T3_recording_is_lazy_bit_for_bit) covers the qpos/qvel/ctrl "
            "bit identity; this analyzer never re-runs physics"),
    }


LEGAL_FEATURE_NAMES = (frozenset(M4_NAMES) | frozenset(M4_COLUMN_NAMES)
                       | frozenset(SQUARED_NAMES) | frozenset({"release_speed"}))


def gate_h3(feature_names: tuple[str, ...], records: list[dict]) -> tuple[bool, dict]:
    """H-3': no future leak, no off-whitelist column, zero action, closed snapshot schema.

    Two legality tests run side by side.  ``off_whitelist`` is the set test; ``unresolvable``
    is the structural test, and it is what refuses an explicit interaction column: a name
    that is not exactly one appendix-A component, optionally squared, cannot be traced back
    to a single source field (section 5.3 makes that assertion fatal rather than advisory).
    """
    off_whitelist = [n for n in feature_names if n not in LEGAL_FEATURE_NAMES]
    unresolvable: list[str] = []
    for name in feature_names:
        if name == "release_speed" or name in M4_NAMES:
            continue                      # M2's derived scalar; block-level names are table rows
        try:
            column_provenance(name)
        except ModelSpaceError as error:
            unresolvable.append(str(error))
    forbidden = sorted(set(feature_names) & FORBIDDEN_FEATURES)
    identity = sorted(n for n in feature_names if n in IDENTITY_FIELDS)
    timing = sorted(n for n in feature_names if n in DECISION_TIMING_FIELDS
                    or n.startswith("decision_timing."))
    cmd_max = 0.0
    residual_max = 0.0
    release_mismatch = 0.0
    schema_violations: list[dict] = []
    declared = set(SNAPSHOT_SCHEMA_KEYS)
    for record in records:
        snapshot = record.get("decision_snapshot")
        if snapshot is not None:
            keys = set(snapshot)
            extra = sorted(keys - declared)
            missing = sorted(declared - keys)
            if extra or missing:
                schema_violations.append({
                    "episode_index": record.get("episode_index"),
                    "undeclared_keys": extra, "absent_declared_keys": missing})
            cmd_max = max(cmd_max, float(np.max(np.abs(np.asarray(
                snapshot["commanded_action"], dtype=np.float64)))))
            for snap_field, top_field in ((R1, "release_position"), (R2, "release_velocity")):
                release_mismatch = max(
                    release_mismatch,
                    float(np.max(np.abs(np.asarray(snapshot[snap_field], dtype=np.float64)
                                        - np.asarray(record[top_field], dtype=np.float64)))))
        residual_max = max(residual_max,
                           float(record.get("residual_cmd_outside_authorized_max_rad", 0.0)))
        for row in record.get("residual_authorized_steps") or []:
            residual_max = max(residual_max, float(row["residual_cmd_max_abs_rad"]))
    passed = (not off_whitelist and not unresolvable and not forbidden and not identity
              and not timing and cmd_max == 0.0 and residual_max == 0.0
              and release_mismatch == 0.0 and not schema_violations)
    return passed, {
        "n_feature_names": len(feature_names),
        "m4_dim": M4_DIM, "m4b_dim": M4B_DIM,
        "n_squared_columns": sum(1 for n in feature_names if n in SQUARED_NAMES),
        "off_whitelist": off_whitelist, "unresolvable_columns": unresolvable,
        "explicit_interaction_columns": len(unresolvable),
        "forbidden_hits": forbidden,
        "identity_hits": identity, "decision_timing_hits": timing,
        "snapshot_schema_violations": schema_violations,
        "declared_snapshot_keys": len(declared),
        "snapshot_commanded_action_max_abs_rad": cmd_max,
        "commanded_residual_max_abs_rad": residual_max,
        "release_copy_max_abs_mismatch": release_mismatch,
    }


def gate_h4(records: list[dict]) -> tuple[bool, dict]:
    hits = sorted({int(r["decision_timing"]["decision_band_hit_count"]) for r in records
                   if r.get("decision_timing")})
    orphans = [int(r["episode_index"]) for r in records
               if r.get("decision_status") == "recorded" and r.get("decision_snapshot") is None]
    return (hits == [1] and not orphans), {
        "decision_band_hit_count_values": hits,
        "recorded_without_snapshot": orphans,
        "write_point_before_mj_step": (
            "unit test T6 plus the in-code assertion that the write happens before the "
            "physics loop; the counter is the observable part here"),
    }


def gate_h5(records: list[dict]) -> tuple[bool, dict]:
    """EXP-20261119-010-P1 item E1: the three-way H-5 identity, anchored on the decision step.

    ``steps_to_late_gate_start`` is the number of control periods between the *decision
    step* and the first authorised step at or after ``late_gate_phase_start``, so the only
    two derivations that can validate it are the open-loop one from the recorded phase and
    ``late_gate_start_step - step_index``.  ``late_gate_start_step -
    gate_rising_edge_step`` (the anchor the parent contract's section 6.3 note named)
    measures periods from the gate opening instead; on the S2a archive it is 4 or 5 where
    the stored value is constantly 2, and that mismatch is the reason the amendment exists.
    """
    checked = 0
    mismatches: list[dict] = []
    distribution: dict[str, int] = {}
    for record in records:
        snapshot, timing = record.get("decision_snapshot"), record.get("decision_timing")
        if snapshot is None or timing is None:
            continue
        checked += 1
        steps = snapshot["steps_to_late_gate_start"]
        derived = timing["late_gate_start_step"] - snapshot["step_index"]
        expected = int(max(0.0, math.ceil(
            (LATE_GATE_PHASE_START - float(snapshot["phase"])) / PERIOD_IN_PHASE)))
        if steps is None:
            mismatches.append({"episode_index": int(record["episode_index"]),
                               "snapshot_steps": None,
                               "timing_derived": derived,
                               "why": "steps_to_late_gate_start is null"})
            continue
        distribution[str(int(steps))] = distribution.get(str(int(steps)), 0) + 1
        if int(steps) < 1 or derived != int(steps) or expected != int(steps):
            mismatches.append({"episode_index": int(record["episode_index"]),
                               "snapshot_steps": int(steps), "timing_derived": int(derived),
                               "phase_derived": expected})
    return (checked > 0 and not mismatches), {
        "snapshots_checked": checked, "mismatches": mismatches,
        "anchor": "decision_snapshot.step_index (EXP-20261119-010-P1 E1)",
        "steps_to_late_gate_start_distribution": distribution,
        "stratification_equal_one": distribution.get("1", 0),
    }


def h5_rising_edge_anchor_mismatches(records: list[dict]) -> int:
    """Diagnostic for the superseded anchor: episodes where the parent wording disagrees.

    Kept as an addressable function rather than a comment so the amendment's premise stays
    checkable against any archive without re-deriving arithmetic by hand.
    """
    return sum(1 for record in records
               if record.get("decision_snapshot") and record.get("decision_timing")
               and (record["decision_timing"]["late_gate_start_step"]
                    - record["decision_timing"]["gate_rising_edge_step"])
               != record["decision_snapshot"]["steps_to_late_gate_start"])


#: Contract B section 4.2: the sampling-side files this batch may not touch, as literals.
#: The frozen record also lists them; pinning the values here means a re-frozen record
#: cannot quietly bless a physics change that happened before the freeze.
SAMPLING_SIDE_FROZEN_SHA256 = {
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py":
        "93b5261a7b309d8cff59e08843edd3dc75de626557cf22c9a33be7d65d833d60",
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py":
        "9355fc4246887df065417098fc9e1a25c582095e196b1fa0ef6b9093ebdc34ca",
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py":
        "3b23735b679735a45080a2aeac0574ecbc8a245936717b143a4f2b362b454e47",
    "scripts/mujoco_rl/center_residual_baseline.py":
        "5f86d500c365c3da031974d8d77dd807b0b87afbb98bb81f0f41b78b92adc948",
}
POOL_SEEDS_EXPECTED = tuple(FORMAL_SEEDS)


def gate_h10(runs: dict[int, dict], frozen: dict, current: dict) -> tuple[bool, dict]:
    """H-10': layer binding, run hygiene and the three-way contract-hash agreement.

    The parent batch's version of this gate checked two files per run and skipped a tracked
    path that had no entry in the frozen record.  Both were fail-open, so the whole map is
    compared now, the four sampling-side files are pinned to the contract's own literals,
    and the contract text has to be the same string in three places: on disk, in the frozen
    record, and in each run manifest.
    """
    problems: list[str] = []
    contract_on_disk = sha256(CONTRACT_PATH)
    if frozen.get("contract_sha256") != contract_on_disk:
        problems.append(f"frozen record binds {frozen.get('contract_sha256')!r} while the "
                        f"contract on disk is {contract_on_disk}")
    for rel, expected in SAMPLING_SIDE_FROZEN_SHA256.items():
        if frozen["post_change_sha256"].get(rel) != expected:
            problems.append(f"the frozen record does not carry the section 4.2 value for {rel}")
        if current.get(rel) != expected:
            problems.append(f"{rel} on disk differs from section 4.2")
    for rel, value in current.items():
        if frozen["post_change_sha256"].get(rel) != value:
            problems.append(f"tracked file {rel} is not what the frozen record bound")
    for seed, run in runs.items():
        manifest, code = run["manifest"], run["manifest"]["code_sha256"]
        for rel in SAMPLING_SIDE_FROZEN_SHA256:
            if code.get(rel) != SAMPLING_SIDE_FROZEN_SHA256[rel]:
                problems.append(f"seed {seed}: {rel} is not the section 4.2 value")
        for rel, value in current.items():
            if code.get(rel) != value:
                problems.append(f"seed {seed}: {rel} was sampled with bytes that are no "
                                "longer the frozen ones")
        protocol = manifest["protocol"]
        if protocol["num_envs"] != 1:
            problems.append(f"seed {seed}: num_envs={protocol['num_envs']}")
        if protocol["condition"] != "zero_a":
            problems.append(f"seed {seed}: condition={protocol['condition']}")
        if protocol["seed"] != seed:
            problems.append(f"seed {seed}: manifest seed differs from its directory")
        if protocol["declared_episode_total"] != len(run["records"]):
            problems.append(f"seed {seed}: declared {protocol['declared_episode_total']} but "
                            f"{len(run['records'])} records (budget accounting deviation)")
        if manifest.get("git_available") is not False:
            problems.append(f"seed {seed}: git_available is not recorded as false")
        if protocol["held_out_seeds_untouched"] != list(HELD_OUT_SEEDS):
            problems.append(f"seed {seed}: held-out seed list differs")
        if manifest["input_sha256"].get("contract") != contract_on_disk:
            problems.append(f"seed {seed}: the contract hash in its manifest is not the text "
                            "on disk (three-way binding failed)")
        parent = manifest["input_sha256"].get("parent_contract")
        if parent is None:
            problems.append(f"seed {seed}: manifest predates EXP-20261119-010-P1, so it "
                            "binds the superseded text and may not enter a formal pool")
        elif parent != sha256(PARENT_CONTRACT_PATH):
            problems.append(f"seed {seed}: parent contract hash differs from the file on disk")
        if protocol["seed"] in PARENT_BATCH_SEEDS:
            problems.append(f"seed {seed}: a parent-batch seed may not enter this pool "
                            "(contract B section 10)")
        if protocol.get("late_gate_phase_start") != LATE_GATE_PHASE_START:
            problems.append(f"seed {seed}: late_gate_phase_start "
                            f"{protocol.get('late_gate_phase_start')} != the frozen "
                            f"{LATE_GATE_PHASE_START} that H-5 assumes")
        if list(protocol.get("decision_phase_band") or []) != [0.45, 0.55]:
            problems.append(f"seed {seed}: decision_phase_band differs from the frozen "
                            f"[0.45, 0.55], so H-5's phase arithmetic is about a "
                            f"different decision step")
        if set(protocol["pool_membership"] or "") == set():
            problems.append(f"seed {seed}: pool membership is not recorded")
    drifted = sorted(rel for rel, value in current.items()
                     if rel in frozen["post_change_sha256"]
                     and frozen["post_change_sha256"][rel] != value)
    if drifted:
        problems.append(f"layer-D code drifted after freezing: {drifted}")
    pool_is_layer_d_only = sorted(runs) == list(FORMAL_SEEDS)
    pool_is_new_seeds = tuple(runs) == POOL_SEEDS_EXPECTED and not (
        set(runs) & set(PARENT_BATCH_SEEDS))
    return (not problems and pool_is_layer_d_only and pool_is_new_seeds), {
        "problems": problems, "pool_is_layer_d_only": pool_is_layer_d_only,
        "pool_seeds_expected": list(POOL_SEEDS_EXPECTED),
        "pool_is_revision_b_seeds_only": pool_is_new_seeds,
        "no_layer_B_C_mixing": pool_is_layer_d_only,
        "contract_hash_three_way": {
            "on_disk": contract_on_disk,
            "frozen_record": frozen.get("contract_sha256"),
            "per_manifest": {str(seed): run["manifest"]["input_sha256"].get("contract")
                             for seed, run in runs.items()},
        },
        "sampling_side_files_pinned_to_section_4_2": len(SAMPLING_SIDE_FROZEN_SHA256),
    }


# ── the analysis ────────────────────────────────────────────────────────────

def validate_records(pools: dict[int, list[dict]]) -> None:
    for seed, records in pools.items():
        indices = [int(r["episode_index"]) for r in records]
        if indices != list(range(len(records))):
            raise RuntimeError(f"seed {seed}: episode_index is not 0..{len(records) - 1} in order")
        for record in records:
            if int(record["seed"]) != seed or record["condition"] != "zero_a":
                raise RuntimeError(
                    f"seed {seed}: a record claims {record['seed']}/{record['condition']}")
            if valid_landing(record) and record.get("landed") is False:
                raise RuntimeError(f"seed {seed}: episode {record['episode_index']} has a "
                                   "finite landing_xy but landed=False; the two definitions "
                                   "of the valid subset disagree and must be reconciled "
                                   "before analysis")


def analyse(runs: dict[int, dict], rgate: dict, frozen: dict, current: dict,
            model_space: dict | None = None) -> dict:
    """One pass over the whole gate set.  ``model_space`` defaults to the pinned artifact."""
    if model_space is None:
        model_space = frozen_model_space()
    pools = {seed: run["records"] for seed, run in runs.items()}
    validate_records(pools)
    per_seed = {}
    for seed, records in pools.items():
        per_seed[seed] = {
            "decision_accounting": decision_accounting(records),
            "landing_coverage": sum(1 for r in records if valid_landing(r)) / len(records),
            "termination_reasons": sorted({r["episode_termination_reason"] for r in records}),
        }
    all_records = [r for seed in FORMAL_SEEDS for r in pools[seed]]
    analyzed = [r for r in all_records if is_recorded(r) and valid_landing(r)]

    h1_pass, h1_detail = gate_h1(pools, per_seed)
    h2_pass, h2_detail = gate_h2(rgate)
    h3_pass, h3_detail = gate_h3(M4B_COLUMN_NAMES, all_records)
    h4_pass, h4_detail = gate_h4(analyzed)
    h5_pass, h5_detail = gate_h5(analyzed)
    h10_pass, h10_detail = gate_h10(runs, frozen, current)

    # Section 5.3: the design matrix is reconstructable from the pinned model space, and
    # every one of its 77 columns resolves to an appendix-A column or to that column's own
    # square.  A mismatch raises out of column_provenance rather than softening the gate.
    space = model_space
    h3_detail["model_space_source"] = space["source"]
    h3_detail["model_space_pinned_total"] = space["n_total"]
    h3_detail["m4b_matrix_shape"] = list(design(analyzed, "M4b").shape)
    if h3_detail["m4b_matrix_shape"][1] != M4B_DIM or M4B_DIM != space["n_total"]:
        raise RuntimeError(f"the 77-column design matrix came out as "
                           f"{h3_detail['m4b_matrix_shape']}")

    ladder: dict[str, dict] = {}
    base = {}
    for model in ("M1", "M2", "M3", "M4", "M4b"):
        rows = [fold_eval(pools, seed, model) for seed in FORMAL_SEEDS]
        base[model] = {row["seed"]: row for row in rows}
        ladder[model] = {
            "folds": [{k: v for k, v in row.items()
                       if k not in ("per_episode_xy_sq",)} for row in rows],
            "rmse_xy": {str(row["seed"]): row["rmse_xy"] for row in rows},
        }

    folds = {}
    for seed in FORMAL_SEEDS:
        # M4b is the decision model (section 5.1); M4 stays reported next to it so the
        # revision's own increment is visible, but no gate reads M4.
        m4b, m2 = base["M4b"][seed]["rmse_xy"], base["M2"][seed]["rmse_xy"]
        m4, m3, m1 = (base["M4"][seed]["rmse_xy"], base["M3"][seed]["rmse_xy"],
                      base["M1"][seed]["rmse_xy"])
        folds[str(seed)] = {
            "rmse_xy_M4b": m4b, "rmse_xy_M2": m2, "rmse_xy_M3": m3, "rmse_xy_M1": m1,
            "rmse_xy_M4_linear_only": m4,
            "delta_vs_M2": 1.0 - m4b / m2, "delta_vs_M3": 1.0 - m4b / m3,
            "delta_vs_M1": 1.0 - m4b / m1, "delta_vs_M4": 1.0 - m4b / m4,
            "delta_vs_M2_M4_linear_only": 1.0 - m4 / m2,
            "rmse_x_M4b": base["M4b"][seed]["rmse_x"], "rmse_y_M4b": base["M4b"][seed]["rmse_y"],
            "rmse_x_M4": base["M4"][seed]["rmse_x"], "rmse_y_M4": base["M4"][seed]["rmse_y"],
            "rmse_x_M2": base["M2"][seed]["rmse_x"], "rmse_y_M2": base["M2"][seed]["rmse_y"],
            "n_analyzed": base["M4b"][seed]["n_analyzed"],
            "landing_coverage": per_seed[seed]["landing_coverage"],
        }

    boot = {str(seed): paired_bootstrap(base["M4b"][seed]["per_episode_xy_sq"],
                                        base["M2"][seed]["per_episode_xy_sq"],
                                        seed=SEED_FOR_BOOTSTRAP)
            for seed in FORMAL_SEEDS}
    pooled = paired_bootstrap(
        np.concatenate([base["M4b"][s]["per_episode_xy_sq"] for s in FORMAL_SEEDS]),
        np.concatenate([base["M2"][s]["per_episode_xy_sq"] for s in FORMAL_SEEDS]),
        seed=SEED_FOR_BOOTSTRAP)

    h6_pass = sum(1 for row in folds.values() if row["delta_vs_M2"] >= 0.20) >= 2
    h7_pass = all(row["rmse_xy_M4b"] <= 1.05 * row["rmse_xy_M2"] for row in folds.values())

    rng = np.random.default_rng(SEED_FOR_PERMUTATION)
    placebo = {}
    for seed in FORMAL_SEEDS:
        row = fold_eval(pools, seed, "M4b", permute=True, rng=rng)
        placebo[str(seed)] = {"rmse_xy": row["rmse_xy"],
                              "delta_vs_M2": 1.0 - row["rmse_xy"] / base["M2"][seed]["rmse_xy"]}
    h8_pass = sum(1 for row in placebo.values() if row["delta_vs_M2"] <= 0.05) >= 2

    within = {}
    for seed in FORMAL_SEEDS:
        m4b = block_holdout(pools[seed], "M4b")
        m2 = block_holdout(pools[seed], "M2")
        d_within = 1.0 - m4b["rmse_xy"] / m2["rmse_xy"]
        cross = sum(folds[str(s)]["delta_vs_M2"] for s in FORMAL_SEEDS if s != seed) / 2.0
        within[str(seed)] = {"delta_within": d_within, "delta_cross_seed_mean": cross,
                             "gap_pp": (d_within - cross) * 100.0,
                             "n_analyzed": m4b["n_analyzed"]}
    h9_pass = all(row["gap_pp"] <= 10.0 for row in within.values())

    ablations = {}
    for model in SQUARE_ABLATIONS:
        rows = []
        for seed in FORMAL_SEEDS:
            row = fold_eval(pools, seed, model)
            rows.append({"seed": seed, "rmse_xy": row["rmse_xy"],
                         "delta_vs_M2": 1.0 - row["rmse_xy"] / base["M2"][seed]["rmse_xy"],
                         "alpha": row["provenance"]["alpha"],
                         "n_features": row["provenance"]["n_features"]})
        ablations[model] = {"per_fold": rows,
                            "mean_delta_vs_M2": float(np.mean([r["delta_vs_M2"] for r in rows]))}

    stratified = stratify_by_steps(pools, base)
    tails = per_seed_tails(pools)
    snapshot_stats = snapshot_distributions(analyzed)
    classification = {f"{model}_seed{seed}": classification_fold(pools, seed, model)
                      for seed in FORMAL_SEEDS for model in ("M1", "M2", "M4")}

    n_valid = [base["M4b"][seed]["n_analyzed"] for seed in FORMAL_SEEDS]
    reachability = {
        "se_rel_prior_per_fold": [float(1.0 / math.sqrt(2.0 * n)) for n in n_valid],
        "n_valid_per_fold": n_valid,
        "landing_coverage_per_fold": {str(s): per_seed[s]["landing_coverage"]
                                      for s in FORMAL_SEEDS},
        "statement": (
            "H-6' (20 % in >=2/3 folds) is roughly a reachable event when the true reduction "
            "is about 30 % and close to a coin flip when it is about 20 %; the threshold is "
            "not adjusted either way -- a grey result goes to branch 2, which in this batch "
            "closes the route (contract B section 9, one_shot_revision)."),
    }

    protocol_rows = [
        make_gate("H-1 coverage", "80 ep/seed, attempt rate 1.0, missing <=0.02, "
                  "stop codes 0, coverage >=0.90", h1_pass, h1_detail),
        make_gate("H-2 recording laziness", "R-gate 15 fields delta strictly 0.0, "
                  "re-measured with the revision-B collector", h2_pass, h2_detail),
        make_gate("H-3 no future leak, zero action", "all 77 M4b columns resolve to an "
                  "appendix-A column or its own square, no explicit interaction column, "
                  "denylist empty, commanded and residual 0.0, release copies equal, "
                  "snapshot keys exactly the 26 declared by EXP-20261119-010-P1 E2",
                  h3_pass, h3_detail),
        make_gate("H-4 snapshot written once", "decision_band_hit_count == 1 for every episode",
                  h4_pass, h4_detail),
        make_gate("H-5 timing separation", "steps >= 1 for 100 % and equal to both "
                  "derivations from the decision step (P1 E1: phase formula and "
                  "late_gate_start_step - step_index)", h5_pass, h5_detail),
        make_gate("H-10 layer and pool consistency", "section 4.2 sampling-side hashes, "
                  "every tracked file equal to the S1b' record, three-way contract hash, "
                  "pool exactly 64304/64305/64306, num_envs 1, one process per seed, "
                  "git_available false", h10_pass, h10_detail),
    ]
    protocol_pass = all(row["pass"] for row in protocol_rows)
    result_rows = protocol_rows + [
        make_gate("H-6 main gain", "delta_vs_M2(M4b) >= 0.20 in >= 2/3 folds", h6_pass, folds),
        make_gate("H-7 no fold degrades", "RMSE(M4b) <= 1.05 x RMSE(M2) in all folds",
                  h7_pass, folds),
        make_gate("H-8 placebo", "delta_perm(M4b, rows permuted before squaring) <= 0.05 "
                  "in >= 2/3 folds", h8_pass, placebo),
        make_gate("H-9 non-identity", "within-seed gap <= 10 pp", h9_pass, within),
    ]

    if not protocol_pass:
        branch = 1
    elif (not h6_pass or not h7_pass) and h8_pass and h9_pass:
        branch = 2
    elif pooled["delta_point"] < 0.05 or not h8_pass:
        branch = 3
    elif h6_pass and h7_pass and h8_pass and h9_pass:
        branch = 4
    else:
        branch = 3

    return {
        "contract": CONTRACT_ID,
        "mode": "formal",
        "git_available": False,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "main_model": "M4b",
        "model_space": {"source": model_space["source"],
                        "n_linear": model_space["n_linear"],
                        "n_squared": model_space["n_squared"],
                        "n_total": model_space["n_total"],
                        "explicit_interaction_columns":
                            model_space["explicit_interaction_columns"]},
        "random_seeds": {"bootstrap": SEED_FOR_BOOTSTRAP,
                         "permutation": SEED_FOR_PERMUTATION,
                         "synthetic_selftest_world": SEED_FOR_SYNTHETIC},
        "placebo_order": "whole 42-D snapshot rows permuted first, squares expanded after "
                         "(contract B 7.3 H-8')",
        "pool": {str(seed): {"run_dir": runs[seed]["dir"].name,
                             "episodes": len(pools[seed]),
                             "declared": runs[seed]["manifest"]["protocol"]
                             ["declared_episode_total"],
                             "simulated": runs[seed]["manifest"].get("simulated_episode_total")}
                 for seed in FORMAL_SEEDS},
        "per_seed": {str(k): v for k, v in per_seed.items()},
        "analysis_set": {"episodes_total": len(all_records), "episodes_analyzed": len(analyzed)},
        "gates": result_rows,
        "protocol_pass": protocol_pass,
        "hard_gates": {row["gate"]: row["pass"] for row in result_rows},
        "folds": folds,
        "ladder": ladder,
        "pooled_delta_vs_M2": pooled,
        "bootstrap_per_fold": boot,
        "placebo": placebo,
        "block_holdout": within,
        "ablations": ablations,
        "stratified_by_steps_to_late_gate": stratified,
        "tails": tails,
        "snapshot_field_distributions": snapshot_stats,
        "classification": classification,
        "reachability": reachability,
        "branch": branch,
        "conclusion_ceiling": (
            "Supported: decision-time state carries predictive information beyond "
            "|release_velocity| (no G1 claim, no PPO authorisation, no MPC authorisation)"
            if branch == 4 else
            "no observability conclusion may be announced from this batch "
            f"(branch {branch}, contract section 9)"),
    }


def stratify_by_steps(pools: dict[int, list[dict]], base: dict) -> dict:
    """Contract 7.4.3 and B 7.4.2: the O3 tail (steps == 1) reported apart from steps >= 2.

    The fitted model is the decision model M4b; the stratum delta is relative to the whole
    fold's M2 denominator because a 20-episode stratum cannot support its own baseline.
    """
    out: dict[str, list[dict]] = {}
    for label, predicate in (("steps_eq_1", lambda s: s == 1),
                             ("steps_ge_2", lambda s: s is not None and s >= 2)):
        rows = []
        for seed in FORMAL_SEEDS:
            train = [r for s in FORMAL_SEEDS if s != seed
                     for r in pools[s] if is_recorded(r) and valid_landing(r)]
            test = [r for r in pools[seed]
                    if is_recorded(r) and valid_landing(r)
                    and predicate(r["decision_snapshot"][S12])]
            if len(test) < 4 or len(train) < 8:
                rows.append({"seed": seed, "n": len(test), "note": "stratum too small to fit",
                             "rmse_xy_M4b": None, "delta_vs_M2": None})
                continue
            fitted = Model("M4b", design(train, "M4b"), landing_targets(train))
            rmse = rmse_xy(landing_targets(test), fitted.predict(design(test, "M4b")))
            rows.append({"seed": seed, "n": len(test), "rmse_xy_M4b": rmse,
                         "alpha": fitted.alpha,
                         "rmse_xy_M2_in_stratum": None,
                         "delta_vs_M2": 1.0 - rmse / base["M2"][seed]["rmse_xy"],
                         "note": "M2 denominator is the full-fold RMSE, so this stratum "
                                 "delta is relative to the whole fold, not the stratum"})
        out[label] = rows
    return out


def per_seed_tails(pools: dict[int, list[dict]]) -> dict:
    out = {}
    for seed in FORMAL_SEEDS:
        errors = [float(r["landing_error"]) for r in pools[seed] if valid_landing(r)]
        reasons: dict[str, int] = {}
        for record in pools[seed]:
            key = record["failure_reason"] or "none"
            reasons[key] = reasons.get(key, 0) + 1
        out[str(seed)] = {
            "n_landing": len(errors),
            "landing_error_p50": float(np.percentile(errors, 50)),
            "landing_error_p90": float(np.percentile(errors, 90)),
            "landing_error_max": float(np.max(errors)),
            "failure_reason_counts": reasons,
        }
    return out


def snapshot_distributions(records: list[dict]) -> dict:
    out = {}
    for field in (S10, S9, S12, S11):
        values = np.array([float(r["decision_snapshot"][field]) for r in records
                           if r["decision_snapshot"][field] is not None], dtype=np.float64)
        out[field] = quantiles(values)
    rel = np.linalg.norm(np.array([r["decision_snapshot"][S7] for r in records]), axis=1)
    out["norm_ball_vel_rel_racket"] = quantiles(rel)
    ball_speed = np.linalg.norm(np.array([r["decision_snapshot"][S2] for r in records]), axis=1)
    out["norm_ball_vel_world"] = quantiles(ball_speed)
    return out


def quantiles(values: np.ndarray) -> dict:
    if values.size == 0:
        return {"n": 0}
    return {"n": int(values.size), "mean": float(values.mean()), "min": float(values.min()),
            "p10": float(np.percentile(values, 10)), "p50": float(np.percentile(values, 50)),
            "p90": float(np.percentile(values, 90)), "max": float(values.max())}


# ── selftest: synthetic records, zero simulated episodes ────────────────────

def synthetic_pools(seed: int = SEED_FOR_SYNTHETIC,
                    episodes_per_seed: int = FORMAL_EPISODES_PER_SEED,
                    missing_records: int = 0) -> dict[int, list[dict]]:
    """A world where appendix A' really does carry information, built without physics.

    ``landing`` is a fixed linear map of the release vector plus a fixed linear map of the
    decision-time state *plus a fixed quadratic map of three whitelisted components*, so M4
    captures the first part and only M4b can capture the second.  That is deliberate: the
    selftest has to show H-6' passing for the 77-column model, not merely that the code
    still runs.  What the generator does not model is irrelevant here: this exercises
    fitting, provenance, gates and reporting.
    """
    rng = np.random.default_rng(seed)
    pools: dict[int, list[dict]] = {}
    for pool_seed in FORMAL_SEEDS:
        records = []
        for index in range(episodes_per_seed):
            release_pos = np.array([0.20, 0.00, 1.10]) + rng.normal(0.0, 0.004, 3)
            release_vel = np.array([-0.09, -0.11, -0.20]) + rng.normal(0.0, 0.012, 3)
            ball_pos = release_pos + 0.08 * release_vel + np.array([0.0, 0.0, -0.031])
            ball_vel = release_vel + np.array([0.0, 0.0, -0.78])
            site_pos = np.array([0.15, -0.10, 0.95]) + rng.normal(0.0, 0.003, 3)
            site_lin = np.array([0.10, -0.20, 0.90]) + rng.normal(0.0, 0.02, 3)
            site_ang = rng.normal(0.0, 1.0, 3)
            face = np.array([0.02, 0.90, -0.43])
            face = face / np.linalg.norm(face)
            rel_pos, rel_vel = ball_pos - site_pos, ball_vel - site_lin
            n_dot = float(face @ rel_pos) - 0.02
            tt = 0.13 + 0.01 * rng.normal()
            # EXP-20261119-010-P1 E1: the synthetic world has to satisfy the corrected H-5
            # triple identity, so phase and steps_to_late_gate_start are generated together
            # rather than as independent literals.  0.4691 -> 2 periods, 0.5000 -> 1, both
            # inside the frozen [0.45, 0.55) decision band.
            steps = 2 if index % 17 else 1
            phase = 0.4691 if steps == 2 else 0.5000
            t_rel = round(phase * T_POST_S, 4)
            q_ref = (np.array([-0.1, 0.2, -0.05, 0.7, 0.1, -0.2, 0.0])
                     + rng.normal(0.0, 0.01, 7))
            # The quadratic part of this synthetic world is the squares of S5 (racket site
            # angular velocity, rad/s): zero-mean, so the 42 linear columns carry no signal
            # about it and only the squared block can pick it up.
            quad = np.square(site_ang) - 1.0
            landing = (CENTRE_TARGET
                       + 0.55 * release_vel[:2]
                       + 0.40 * rel_vel[:2]
                       + 0.20 * (ball_pos[:2] - CENTRE_TARGET)
                       + 0.30 * n_dot * np.array([1.0, -1.0])
                       + 0.25 * (tt - 0.13) * np.array([1.0, 1.0])
                       + 0.02 * q_ref[[0, 3]]
                       + 0.015 * quad[:2]
                       + rng.normal(0.0, 0.008, 2))
            snapshot = {
                "step_index": 49, "t_abs_s": round(0.9003 + t_rel, 4),
                "t_rel_s": t_rel, "phase": phase,
                "decision_status": "recorded", R1: release_pos.tolist(),
                R2: release_vel.tolist(), R3: t_rel, S1: ball_pos.tolist(),
                S2: ball_vel.tolist(), S3: site_pos.tolist(), S4: site_lin.tolist(),
                S5: site_ang.tolist(), S6: rel_pos.tolist(), S7: rel_vel.tolist(),
                S8: face.tolist(), S9: n_dot, S10: float(tt), S11: phase, S12: steps,
                S13: q_ref.tolist(), "commanded_action": [0.0] * 7, "residual_gate": True,
                "tt_contact_status": "ok", "release_pos": release_pos.tolist(),
                "release_vel": release_vel.tolist(), "t_rel_at_decision": t_rel,
                "steps_to_late_gate_start": steps,
                # EXP-20261119-010-P1 E2: the emitted schema is 26 keys, so the synthetic
                # archive mirrors it, diagnostics included; the denylist keeps them out of
                # every feature matrix.
                "racket_site_linvel_sensor_raw": site_lin.tolist(),
                "racket_site_angvel_sensor_raw": site_ang.tolist(),
                "racket_site_xmat_flat": np.tile(np.eye(3), 3).reshape(-1).tolist(),
            }
            records.append({
                "seed": pool_seed, "run_id": f"selftest_seed{pool_seed}",
                "condition": "zero_a", "episode_index": index,
                "decision_status": "recorded", "decision_missing_reason": None,
                "landing_xy": landing.tolist(),
                "landing_error": float(np.linalg.norm(landing - CENTRE_TARGET)),
                "release_position": release_pos.tolist(),
                "release_velocity": release_vel.tolist(),
                "release_time": 0.9003,
                "legal_serve": bool(index % 3), "net_contact": bool(index % 7 == 0),
                "landed": True, "contact": True, "episode_length_steps": 120,
                "episode_termination_reason": "landed", "failure_reason": "",
                "residual_cmd_outside_authorized_max_rad": 0.0,
                "residual_authorized_steps": [
                    {"step": 47 + k, "phase": 0.4 + 0.1 * k, "residual_cmd_rad": [0.0] * 7,
                     "residual_cmd_max_abs_rad": 0.0,
                     "ctrl_minus_current_clamped_reference_max_abs_rad": 0.10}
                    for k in range(6)],
                "decision_timing": {"gate_rising_edge_step": 47,
                                    "late_gate_start_step": 49 + steps,
                                    "authorized_step_count": 6,
                                    "decision_band_hit_count": 1, "terminal_phase": 1.0},
                "decision_snapshot": snapshot,
            })
        for index in range(missing_records):
            record = records[index]
            record["decision_status"] = "missing:terminated_before_decision"
            record["decision_missing_reason"] = "terminated_before_decision"
            record["decision_snapshot"] = None
        pools[pool_seed] = records
    return pools


def _summarise(gate: dict) -> dict:
    """A bounded view of a failing gate, so a selftest crash stays readable."""
    summary = {}
    for key, value in gate.get("detail", {}).items():
        if isinstance(value, list):
            summary[key] = {"n": len(value), "first": value[:2]}
        elif isinstance(value, dict) and len(value) > 4:
            summary[key] = {"n": len(value)}
        else:
            summary[key] = value
    return {"gate": gate["gate"], "detail": summary}


def selftest() -> dict:
    """Run the pipeline on synthetic records, then break it on purpose."""
    if M4_DIM != 42 or len(M4_NAMES) != 16:
        raise RuntimeError(f"appendix A must be 16 blocks totalling 42 dims, got "
                           f"{len(M4_NAMES)} blocks / {M4_DIM} dims")
    # Section 5.2/5.3 as an executable claim: the square block is the unit rule applied to
    # appendix A, in table order, and it lands on exactly 35 columns / a 77-column space.
    if len(SQUARE_BLOCKS) != 11 or len(SQUARED_NAMES) != 35 or M4B_DIM != 77:
        raise RuntimeError(f"section 5.3 says 11 blocks / 35 columns / 77 dims, got "
                           f"{len(SQUARE_BLOCKS)} / {len(SQUARED_NAMES)} / {M4B_DIM}")
    if tuple(BLOCK_ID[f] for f in SQUARE_BLOCKS) != ("R1", "R2", "S1", "S2", "S3", "S4",
                                                     "S5", "S6", "S7", "S9", "S13"):
        raise RuntimeError(f"the unit rule selected {SQUARE_BLOCKS}, which is not the "
                           "enumeration of section 5.3")
    if set(SQUARE_EXCLUSIONS) != set(M4_NAMES) - set(SQUARE_BLOCKS):
        raise RuntimeError("the excluded blocks documented in section 5.2 are not the blocks "
                           "the unit rule leaves out")
    if len(M4_COLUMN_NAMES) != 42 or len(M4B_COLUMN_NAMES) != 77:
        raise RuntimeError("the per-component column enumeration does not match the contract")
    if any(name in FORBIDDEN_FEATURES for name in M4B_COLUMN_NAMES):
        raise RuntimeError("a column of the 77-column space is on the H-3 denylist")
    if set(M4_NAMES) & FORBIDDEN_FEATURES:
        raise RuntimeError("the whitelist intersects the H-3 denylist")
    if "release_speed" in FORBIDDEN_FEATURES:
        raise RuntimeError("M2's derived scalar must not be denylisted")

    pools = synthetic_pools()
    runs = synthetic_runs(pools)
    rgate = synthetic_rgate()
    current = layer_d_hashes()
    frozen = frozen_hashes() if HASH_LAYER_D_PATH.is_file() else synthetic_frozen_record(current)
    result = analyse(runs, rgate, frozen, current)
    if not result["protocol_pass"]:
        failing = [g["gate"] for g in result["gates"] if not g["pass"]]
        raise RuntimeError(f"selftest protocol gates should pass: {failing}; "
                           f"first detail entries: "
                           f"{[_summarise(g) for g in result['gates'] if not g['pass']]}")
    if result["pooled_delta_vs_M2"]["delta_point"] <= 0.05:
        raise RuntimeError("the synthetic world carries state information but M4b gained "
                           "nothing")
    if not result["hard_gates"]["H-6 main gain"]:
        raise RuntimeError("M4b should clear H-6 in the synthetic world")
    if not result["hard_gates"]["H-8 placebo"]:
        raise RuntimeError("the placebo must not reproduce the gain; H-8 is not discriminating")
    if result["branch"] != 4:
        raise RuntimeError(f"synthetic world should land on branch 4, got {result['branch']}")
    csv_rows = verify_csv_writers(result)
    if min(csv_rows.values()) < 1:
        raise RuntimeError(f"an S3' CSV table came out empty: {csv_rows}")

    all_records = [r for seed in FORMAL_SEEDS for r in pools[seed]]
    controls = {
        "H-1 fails on coverage": gate_h1(pools, {s: {**a, "landing_coverage": 0.5}
                                                 for s, a in
                                                 _per_seed(pools).items()})[0] is False,
        "H-1 fails on missing snapshots": gate_h1(
            pools, _per_seed(synthetic_pools(missing_records=5)))[0] is False,
        "H-2 fails on a nonzero R-gate": gate_h2({**rgate, "bit_identical": False,
                                                  "max_abs_delta_per_field": {"landing_xy": 1e-9}}
                                                 )[0] is False,
        "H-3 fails on a future feature": gate_h3(M4B_COLUMN_NAMES + ("prestrike_ball_pos",),
                                                 all_records)[0] is False,
        "H-3 fails on a nonzero residual": gate_h3(
            M4B_COLUMN_NAMES, _inject_residual(pools))[0] is False,
        "H-3 fails on an explicit interaction column": gate_h3(
            M4B_COLUMN_NAMES + ("sq_release_pos_x__ball_vel_world_y",), all_records)[0] is False,
        "H-3 fails on a square of a block the unit rule excluded": gate_h3(
            M4B_COLUMN_NAMES + ("sq_phase",), all_records)[0] is False,
        "H-3 fails on an off-whitelist square": gate_h3(
            M4B_COLUMN_NAMES + ("sq_landing_error",), all_records)[0] is False,
        "H-4 fails on a double write": gate_h4(_inject_band_count(pools, 2))[0] is False,
        "H-5 fails on a disagreeing derivation": gate_h5(_inject_steps(pools, 5))[0] is False,
        "H-5 fails when phase and step derivation disagree separately": gate_h5(
            _inject_phase(pools))[0] is False,
        "H-3 fails on an undeclared snapshot key": gate_h3(
            M4B_COLUMN_NAMES, _inject_undeclared_key(pools))[0] is False,
        "H-3 fails on a missing declared snapshot key": gate_h3(
            M4B_COLUMN_NAMES, _drop_declared_key(pools))[0] is False,
        # Not a gate failure but the amendment's premise, kept executable: with the parent
        # contract's rising-edge anchor every synthetic episode disagrees, exactly as every
        # S2a episode did, which is why EXP-20261119-010-P1 E1 replaced the anchor.
        "superseded H-5 anchor rejects 100 % of records":
            h5_rising_edge_anchor_mismatches(all_records)
            == sum(len(pools[s]) for s in FORMAL_SEEDS),
        "H-9 rejects a partial block": _raises(lambda: block_holdout(pools[FORMAL_SEEDS[0]][:25],
                                                                     "M4b")),
        "null feature raises": _raises(lambda: build_matrix(
            _inject_null_feature(pools), M4_NAMES)),
        "null feature raises through the squared block too": _raises(lambda: design(
            _inject_null_feature(pools), "M4b")),
        "strict reader rejects bare NaN": _raises(lambda: json.loads(
            '{"a": NaN}', parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(token)))),
        "unpaired bootstrap raises": _raises(lambda: paired_bootstrap(
            np.ones(3), np.ones(4))),
        # The fail-closed bindings this batch was required to add (contract 8 S1a'-3).  The
        # live files are hashed by the real collector gate; only the two artifacts it reads
        # are substituted, so each control fires on exactly one leg of the three-way bind.
        "an untracked file in the frozen record raises": _raises(
            lambda: check_layer_d_binding_with(_drop_frozen_key(frozen))),
        "a frozen record binding an untracked file raises": _raises(
            lambda: check_layer_d_binding_with(_add_frozen_key(frozen))),
        "a misbound contract hash raises": _raises(
            lambda: check_layer_d_binding_with(
                {**_clone(frozen), "contract_sha256": "0" * 64})),
        "an approval record that is not Approved raises": _raises(
            lambda: check_layer_d_binding_with(frozen, {"status": "Draft"})),
        "the substituted gate passes on a consistent pair": (
            check_layer_d_binding_with(frozen) is not None),
        "a second square column order raises": _raises(lambda: column_provenance(
            "sq_release_pos_x_y")),
        "a model space artifact with a shuffled order raises": _raises(
            lambda: frozen_model_space_from(_shuffled_space(model_space_payload()))),
        "the model space payload survives its own verification": (
            frozen_model_space_from(model_space_payload())["n_total"] == 77),
        "appendix A still reproduces the inherited whitelist hash": (
            verify_inherited_appendix_a()["m4_dim"] == 42),
        "an unknown M4b model name raises": _raises(
            lambda: design(all_records, "M4b_no_sq_S17")) and _raises(
            lambda: design(all_records, "M4c")),
        "the no-squares ablation is exactly the linear space": np.array_equal(
            design(analyzed_of(pools), "M4b_no_squares"),
            design(analyzed_of(pools), "M4")),
        "the full space is the linear block plus 35 squares": np.array_equal(
            design(analyzed_of(pools), "M4b"),
            np.hstack([design(analyzed_of(pools), "M4"),
                       build_matrix(analyzed_of(pools), SQUARE_BLOCKS) ** 2])),
    }
    failed = [name for name, ok in controls.items() if not ok]
    if failed:
        raise RuntimeError(f"negative controls that did not fire: {failed}")
    return {
        "contract": CONTRACT_ID, "stage": EVIDENCE_TAG.upper(), "git_available": False,
        "contract_text_bound": sha256(CONTRACT_PATH),
        "parent_contract_text_bound": sha256(PARENT_CONTRACT_PATH),
        "frozen_record_source": frozen.get("source", "hash_layer_revision_b.json"),
        "research_episodes": 0, "simulated_episodes": 0,
        "synthetic": {
            "branch": result["branch"], "protocol_pass": result["protocol_pass"],
            "hard_gates": result["hard_gates"],
            "m4_dim": M4_DIM, "m4b_dim": M4B_DIM,
            "n_squared_columns": len(SQUARED_NAMES),
            "model_space_source": result["model_space"]["source"],
            "pooled_delta_vs_M2": result["pooled_delta_vs_M2"],
            "delta_vs_M2_per_fold": {k: round(v["delta_vs_M2"], 4)
                                     for k, v in result["folds"].items()},
            "delta_vs_M3_per_fold": {k: round(v["delta_vs_M3"], 4)
                                     for k, v in result["folds"].items()},
            "delta_vs_M2_M4_linear_only_per_fold": {
                k: round(v["delta_vs_M2_M4_linear_only"], 4)
                for k, v in result["folds"].items()},
            "placebo_per_fold": {k: round(v["delta_vs_M2"], 4)
                                 for k, v in result["placebo"].items()},
            "ablation_mean_delta": {k: round(v["mean_delta_vs_M2"], 4)
                                    for k, v in result["ablations"].items()},
            "s3_csv_rows": csv_rows,
        },
        "negative_controls": controls,
    }


def synthetic_runs(pools: dict[int, list[dict]]) -> dict[int, dict]:
    hashes = layer_d_hashes()
    return {seed: {"dir": Path(f"selftest_seed{seed}"), "records": pools[seed],
                   "manifest": {
                       "protocol": {"seed": seed, "num_envs": 1, "condition": "zero_a",
                                    "declared_episode_total": len(pools[seed]),
                                    "decision_phase_band": [0.45, 0.55],
                                    "late_gate_phase_start": LATE_GATE_PHASE_START,
                                    "held_out_seeds_untouched": list(HELD_OUT_SEEDS),
                                    "pool_membership": "selftest"},
                       "simulated_episode_total": len(pools[seed]),
                       "code_sha256": hashes, "git_available": False,
                       "input_sha256": {"contract": sha256(CONTRACT_PATH),
                                        "parent_contract": sha256(PARENT_CONTRACT_PATH)},
                       "status": "complete"}}
            for seed in FORMAL_SEEDS}


def synthetic_rgate() -> dict:
    return {"run_dir": "selftest", "status": "complete", "bit_identical": True,
            "episodes_compared": SMOKE_EPISODES, "reference_archive": str(RGATE_REFERENCE),
            "max_abs_delta_per_field": {"release_time": 0.0, "landing_xy": 0.0,
                                         "contact": 0.0}}


def _per_seed(pools: dict[int, list[dict]]) -> dict[int, dict]:
    return {seed: {"decision_accounting": decision_accounting(records),
                   "landing_coverage": sum(1 for r in records if valid_landing(r)) / len(records),
                   "termination_reasons": []}
            for seed, records in pools.items()}


def _all(pools) -> list[dict]:
    return [r for seed in FORMAL_SEEDS for r in pools[seed]]


def _inject_residual(pools):
    records = _clone(_all(pools))
    records[0]["residual_authorized_steps"][0]["residual_cmd_max_abs_rad"] = 1e-9
    return records


def _inject_band_count(pools, count: int) -> list[dict]:
    records = _clone(_all(pools))
    records[0]["decision_timing"]["decision_band_hit_count"] = count
    return records


def _inject_steps(pools, steps: int) -> list[dict]:
    records = _clone(_all(pools))
    records[0]["decision_snapshot"]["steps_to_late_gate_start"] = steps
    return records


def _inject_null_feature(pools) -> list[dict]:
    records = _clone(_all(pools))
    records[0]["decision_snapshot"][S10] = None
    return records


def _inject_undeclared_key(pools) -> list[dict]:
    records = _clone(_all(pools))
    records[0]["decision_snapshot"]["landing_xy"] = [0.0, 0.0]
    return records


def _drop_declared_key(pools) -> list[dict]:
    records = _clone(_all(pools))
    del records[0]["decision_snapshot"]["racket_site_angvel_sensor_raw"]
    return records


def _inject_phase(pools) -> list[dict]:
    """Move only the phase, so the third H-5 equality is exercised on its own.

    The injected value is chosen from the record's own stored count, one period too far,
    so the step derivation still agrees while the open-loop formula does not.
    """
    records = _clone(_all(pools))
    snapshot = records[0]["decision_snapshot"]
    snapshot["phase"] = round(
        LATE_GATE_PHASE_START - (int(snapshot["steps_to_late_gate_start"]) + 0.5)
        * PERIOD_IN_PHASE, 6)
    return records


def _clone(records: list[dict]) -> list[dict]:
    return json.loads(json.dumps(records))


def _raises(fn) -> bool:
    try:
        fn()
    except Exception:
        return True
    return False


def analyzed_of(pools: dict[int, list[dict]]) -> list[dict]:
    """The rows a fold would actually fit: recorded snapshot plus a usable landing."""
    return [record for seed in FORMAL_SEEDS for record in pools[seed]
            if is_recorded(record) and valid_landing(record)]


def _shuffled_space(payload: dict) -> dict:
    """A payload with the right 77 names in the wrong order -- section 5.3 says order is frozen."""
    broken = _clone({key: value for key, value in payload.items() if key != "columns"})
    permutation = list(range(len(payload["column_order"])))
    permutation.reverse()
    broken["column_order"] = [payload["column_order"][i] for i in permutation]
    broken["columns"] = [dict(column) for column in payload["columns"]]
    return broken


def _drop_frozen_key(frozen: dict) -> dict:
    """The parent batch's fail-open case: one tracked file with no entry in the record."""
    broken = _clone(frozen)
    dropped = sorted(broken["post_change_sha256"])[0]
    del broken["post_change_sha256"][dropped]
    return broken


def _add_frozen_key(frozen: dict) -> dict:
    """The mirror case: the record binds a file no longer tracked by the collector."""
    broken = _clone(frozen)
    broken["post_change_sha256"]["scripts/mujoco_rl/deleted_tool.py"] = "0" * 64
    return broken


def check_layer_d_binding_with(frozen: dict, approval: dict | None = None) -> dict:
    """Run the collector's real sampling gate against a substituted pair of artifacts.

    ``check_layer_d_binding`` reads the frozen record and the approval record from disk, and
    neither exists until S1b' has run -- but the fail-closed behaviour contract section 8
    asks for has to be proven before that.  Both paths are redirected into a scratch
    directory holding the crafted payloads, while ``layer_d_hashes()`` still reads the live
    files: that asymmetry is exactly what the two structural controls test.  The real
    function is called, not a copy of its logic, so the test cannot drift away from the gate.
    """
    import collect_release_state_observability as collector

    if approval is None:
        approval = {"status": "Approved",
                    "contract_sha256_bound_by_this_record": frozen["contract_sha256"]}
    with tempfile.TemporaryDirectory() as scratch:
        frozen_path, approval_path = Path(scratch) / "frozen.json", Path(scratch) / "approval.json"
        frozen_path.write_text(json.dumps(frozen))
        approval_path.write_text(json.dumps(approval))
        paths = (collector.HASH_LAYER_D_PATH, collector.APPROVAL_RECORD_PATH)
        collector.HASH_LAYER_D_PATH, collector.APPROVAL_RECORD_PATH = frozen_path, approval_path
        try:
            return collector.check_layer_d_binding()
        finally:
            collector.HASH_LAYER_D_PATH, collector.APPROVAL_RECORD_PATH = paths


# ── frozen record used by the gates ─────────────────────────────────────────

def frozen_hashes() -> dict:
    """The S1b' pin, or nothing.  Formal analysis without it is the fail-open case the user
    pointed at when approving the C batch, so this no longer falls back to live hashes."""
    if HASH_LAYER_D_PATH.is_file():
        return strict_load(HASH_LAYER_D_PATH)
    raise RuntimeError(f"missing {HASH_LAYER_D_PATH}; the frozen record is a precondition "
                       "of formal analysis (contract B 7.3 H-10')")


def synthetic_frozen_record(current: dict) -> dict:
    """Stand-in frozen record for the zero-episode world, used only before S1b' has run.

    The selftest has to exercise the whole binding path a week before the bytes it binds are
    final, so it hands ``analyse`` a record of the same shape with the same contract text
    hash; ``selftest()`` reports which of the two it used, and after S1b' the real record is
    picked up automatically.
    """
    return {
        "contract": CONTRACT_ID, "stage": EVIDENCE_TAG.upper(), "git_available": False,
        "contract_sha256": sha256(CONTRACT_PATH),
        "parent_contract_sha256": sha256(PARENT_CONTRACT_PATH),
        "post_change_sha256": current,
        "source": "synthetic_stand_in_pre_S1b_prime",
    }


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ── entry point ─────────────────────────────────────────────────────────────

def gate_markdown(result: dict) -> str:
    lines = ["| gate | threshold | pass |", "|---|---|---|"]
    for row in result["gates"]:
        lines.append(f"| {row['gate']} | {row['threshold']} | "
                     f"{'PASS' if row['pass'] else 'FAIL'} |")
    lines += ["", f"- branch fired (contract section 9): **{result['branch']}**",
              f"- protocol_pass: {result['protocol_pass']}",
              f"- pooled delta vs M2: {result['pooled_delta_vs_M2']['delta_point']:.4f} "
              f"CI95 {result['pooled_delta_vs_M2']['ci95']}",
              f"- conclusion ceiling: {result['conclusion_ceiling']}"]
    return "\n".join(lines) + "\n"


def _csv(path: Path, header: list[str], rows: list[list]) -> None:
    if path.exists():
        raise FileExistsError(f"analysis artifacts are never overwritten: {path}")
    lines = [",".join(header)]

    def cell(value):
        if value is None:
            return ""
        if isinstance(value, float):
            return f"{value:.10g}"
        return str(value).replace(",", ";")

    for row in rows:
        lines.append(",".join(cell(value) for value in row))
    path.write_text("\n".join(lines) + "\n")


def write_analysis_artifacts(out_dir: Path, result: dict) -> dict[str, int]:
    """Contract section 11 deliverable 3: metrics.json plus the four CSV tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    write_strict_json(out_dir / "metrics.json", result)

    per_fold, placebo_rows, ablation_rows, calibration_rows = [], [], [], []
    for seed in FORMAL_SEEDS:
        fold = result["folds"][str(seed)]
        for model in ("M1", "M2", "M3", "M4", "M4b"):
            row = next(entry for entry in result["ladder"][model]["folds"]
                       if entry["seed"] == seed)
            # the delta columns describe the decision model only; the M4 row keeps the
            # parent batch's increment visible without pretending to be judged
            decision = model == "M4b"
            per_fold.append([seed, model, row["rmse_xy"], row["rmse_x"], row["rmse_y"],
                             row["rmse_of_landing_error"], row["n_analyzed"],
                             row["n_excluded_not_recorded"], row["n_excluded_no_landing"],
                             fold["landing_coverage"], row["provenance"]["alpha"],
                             fold["delta_vs_M2"] if decision else None,
                             fold["delta_vs_M3"] if decision else None,
                             fold["delta_vs_M1"] if decision else None,
                             fold["delta_vs_M2_M4_linear_only"] if decision else None])
        placebo_rows.append([seed, result["placebo"][str(seed)]["rmse_xy"],
                             result["placebo"][str(seed)]["delta_vs_M2"],
                             fold["delta_vs_M2"],
                             result["block_holdout"][str(seed)]["delta_within"],
                             result["block_holdout"][str(seed)]["gap_pp"]])
        for label in SQUARE_ABLATIONS:
            row = next(e for e in result["ablations"][label]["per_fold"] if e["seed"] == seed)
            stratum = result["stratified_by_steps_to_late_gate"]["steps_eq_1"][
                list(FORMAL_SEEDS).index(seed)]
            ablation_rows.append([seed, label, row["n_features"], row["alpha"], row["rmse_xy"],
                                  row["delta_vs_M2"], stratum["n"]])
    for key, entry in sorted(result["classification"].items()):
        if "error" in entry:
            calibration_rows.append([key, None, "error", None, None, None, None, None,
                                     None, None, None, entry["error"]])
            continue
        for label in CLASSIFICATION_LABELS:
            block = entry[label]
            base_rate = block.get("base_rate_held_out")
            if "error" in block:
                calibration_rows.append([entry["model"], entry["seed"], label, base_rate,
                                         None, None, None, None, None, None, None,
                                         f"error: {block['error']}"])
                continue
            confusion = block["confusion"]
            calibration_rows.append([entry["model"], entry["seed"], label, base_rate,
                                     block["ece_10bin"], block["brier"],
                                     block["recall_at_0p5"], block["pr_auc"],
                                     confusion["tp"], confusion["fp"], confusion["fn"],
                                     confusion["tn"]])

    _csv(out_dir / "per_fold.csv",
         ["seed", "model", "rmse_xy", "rmse_x", "rmse_y", "rmse_of_landing_error",
          "n_analyzed", "n_excluded_not_recorded", "n_excluded_no_landing",
          "landing_coverage", "alpha", "delta_vs_M2", "delta_vs_M3", "delta_vs_M1",
          "delta_vs_M2_M4_linear_only"],
         per_fold)
    _csv(out_dir / "placebo.csv",
         ["seed", "rmse_xy_permuted", "delta_vs_M2_permuted", "delta_vs_M2_real",
          "delta_within_seed_blocks", "within_minus_cross_gap_pp"], placebo_rows)
    _csv(out_dir / "ablations.csv",
         ["seed", "ablation", "n_features", "alpha", "rmse_xy", "delta_vs_M2",
          "n_in_steps_eq_1_stratum"], ablation_rows)
    _csv(out_dir / "calibration.csv",
         ["model", "seed", "label", "base_rate", "ece_10bin", "brier", "recall_at_0p5",
          "pr_auc", "tp", "fp", "fn", "tn"], calibration_rows)
    return {"per_fold_rows": len(per_fold), "placebo_rows": len(placebo_rows),
            "ablation_rows": len(ablation_rows), "calibration_rows": len(calibration_rows)}


def verify_csv_writers(result: dict) -> dict:
    """Exercise the S3 deliverable path without leaving anything behind (zero episodes)."""
    with tempfile.TemporaryDirectory() as scratch:
        out_dir = Path(scratch)
        counts = write_analysis_artifacts(out_dir, result)
        for name, header_cells in (("per_fold.csv", 15), ("placebo.csv", 6),
                                   ("ablations.csv", 7), ("calibration.csv", 12)):
            lines = (out_dir / name).read_text().strip().splitlines()
            if len(lines) < 2:
                raise RuntimeError(f"{name} has no data rows")
            if len(lines[0].split(",")) != header_cells:
                raise RuntimeError(f"{name} header width changed")
            if any(len(line.split(",")) != header_cells for line in lines[1:]):
                raise RuntimeError(f"{name} has a ragged row")
        strict_load(out_dir / "metrics.json")
        return counts


def require_s1_artifacts() -> dict:
    """S1a'/S1b' deliverables are preconditions of the formal analysis (contract 8, 11).

    The parent batch could be analysed from live bytes alone.  Here the pinned model space,
    the preflight and the 0-episode test report have to be on disk, because a formal run
    whose sampling gate was never frozen is not evidence of anything.
    """
    required = {"s1a_test_report": S1A_REPORT_PATH, "preflight": PREFLIGHT_PATH,
                "frozen_record": HASH_LAYER_D_PATH, "model_space": MODEL_SPACE_PATH}
    missing = {label: str(path) for label, path in required.items() if not path.is_file()}
    if missing:
        raise RuntimeError(f"formal analysis refused, S1 artifacts absent: {missing}")
    return {label: sha256(path) for label, path in required.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("formal",), default="formal")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--run-root", default=str(RUN_ROOT))
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    if args.selftest:
        payload = selftest()
        text = json.dumps(json_safe(payload), indent=2)
        print(text)
        target = Path(args.run_root) / SELFTEST_NAME
        if target.exists():
            target.unlink()  # a regeneration of a zero-episode check, never a formal artifact
        write_strict_json(target, payload)
        return

    s1_artifacts = require_s1_artifacts()
    run_root = Path(args.run_root)
    runs = discover_formal_runs(run_root)
    rgate = load_smoke_rgate(run_root)
    result = analyse(runs, rgate, frozen_hashes(), layer_d_hashes(),
                    model_space=frozen_model_space())
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_root = Path(args.out_dir) if args.out_dir else run_root / f"{stamp}_{CONTRACT_ID}_S3"
    out_dir = out_root / "analysis"
    counts = write_analysis_artifacts(out_dir, result)
    write_strict_json(out_root / "gates.json", {
        "contract": CONTRACT_ID, "branch": result["branch"],
        "protocol_pass": result["protocol_pass"], "hard_gates": result["hard_gates"],
        "folds": result["folds"], "pooled_delta_vs_M2": result["pooled_delta_vs_M2"],
        "s1_artifacts_sha256": s1_artifacts})
    gate_table = out_root / "gate_table.md"
    if gate_table.exists():
        raise FileExistsError(f"analysis directories are never overwritten: {gate_table}")
    gate_table.write_text(gate_markdown(result))
    print(json.dumps(json_safe({"branch": result["branch"],
                                "hard_gates": result["hard_gates"],
                                "folds": result["folds"],
                                "csv_rows": counts,
                                "pooled_delta_vs_M2": result["pooled_delta_vs_M2"]}),
                     indent=2))
    print(f"wrote {out_root}")


if __name__ == "__main__":
    main()
