#!/usr/bin/env python3
"""Freeze EXP-20261119-010-B: the revision-(b) record, the model space and the preflight.

Three artifacts, all zero-episode, all written once and never overwritten:

* ``hash_layer_revision_b.json``   -- binds the contract text, the nine tracked code files,
  the approval record, the inherited appendix-A manifest and the two evidence files.  The
  collector's sampling gate reads it and refuses to simulate unless its ``contract_sha256``
  is the text on disk and every tracked file still hashes to what is recorded here.
* ``frozen_model_space_revision_b.json`` -- the 77 columns of section 5.3 with their source
  block, axis, unit and transform, emitted by the analyzer's own ``model_space_payload`` so
  there is exactly one enumeration in the repository.
* ``b_preflight.json``              -- section 7.5 reachability (formula only), the
  seed-to-mode allowlist, the section 4.2 zero-drift check, the absence of any run directory
  under this batch's root and the 280-episode accounting.

``--verify`` recomputes all three from the current bytes and compares, writing nothing.  It
is the command contract appendix B gives a verifier.

Why the record lives here instead of in a snippet: the layer record is what binds every
downstream run to one code and document state, so it has to be reproducible without running
a simulation.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from collect_release_state_observability import (  # noqa: E402
    APPROVAL_RECORD_PATH,
    CONTRACT_ID,
    CONTRACT_PATH,
    FORMAL_EPISODES_PER_SEED,
    FORMAL_SEEDS,
    HELD_OUT_SEEDS,
    PARENT_BATCH_SEEDS,
    PARENT_CONTRACT_PATH,
    RGATE_REFERENCE,
    RUN_ROOT,
    SCREEN_EPISODES,
    SCREEN_SEED,
    SMOKE_EPISODES,
    SMOKE_SEED,
    SNAPSHOT_SCHEMA_KEYS,
    json_safe,
    layer_d_hashes,
    sha256,
    write_strict_json,
)
import analyze_release_state_observability as A  # noqa: E402

PARENT_RUN_ROOT = ROOT / "artifacts/drop_serve/release_state_observability/EXP-20261119-010"
PARENT_LAYER_D = PARENT_RUN_ROOT / "hash_layer_d.json"
S1A_REPORT_PATH = RUN_ROOT / "s1a_test_report.json"
SELFTEST_PATH = RUN_ROOT / "s1b_selftest.json"
RECORD_PATH = RUN_ROOT / "hash_layer_revision_b.json"
MODEL_SPACE_PATH = RUN_ROOT / "frozen_model_space_revision_b.json"
PREFLIGHT_PATH = RUN_ROOT / "b_preflight.json"

# The three files this revision is allowed to change, and the two it creates.  Anything else
# that moved is a footprint violation and the record refuses to be written.
EDITABLE = (
    "scripts/mujoco_rl/collect_release_state_observability.py",
    "scripts/mujoco_rl/analyze_release_state_observability.py",
    "scripts/mujoco_rl/test_decision_snapshot_interface.py",
)
NEW_TOOL_FILES = (
    "scripts/mujoco_rl/freeze_exp010b_revision.py",
    "scripts/mujoco_rl/test_model_space_revision_b.py",
)
# Contract 8 S1a'-4 asks for the existing regressions to run, not merely to be asserted as
# having run, so the record quotes the log instead of a literal.
REGRESSION_LOG = RUN_ROOT / "s1a_regression_run.log"
REGRESSION_COMMAND = ('CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider '
                      "tests/ scripts/tests/")

# Section 7.5's registered approximation and the contract's own prior for a fold's usable
# count.  n_valid comes from the contract text, not from a measurement of this batch.
RELATIVE_SE_FORMULA = "SE_rel[RMSE ratio] ~ 1 / sqrt(2 * n_valid)"
N_VALID_PRIOR = 78
DELTA_LADDER = (0.20, 0.25, 0.30)
H6_THRESHOLD = 0.20
FOLDS = len(FORMAL_SEEDS)


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def reachability_table() -> dict:
    """The section 7.5 table, derived from the formula alone.

    Per-fold probability that the *measured* delta clears 0.20 when the true reduction is
    ``delta``, treating the estimate as normal with the registered relative standard error;
    the joint column is the probability that at least two of three folds clear it, folds
    treated as independent draws (the approximation the parent contract registered).  No
    measured quantity from the parent batch enters here except ``n_valid``, which section
    7.5 itself states.
    """
    se_rel = 1.0 / math.sqrt(2.0 * N_VALID_PRIOR)
    normal = statistics.NormalDist()
    rows = []
    for delta in DELTA_LADDER:
        p = normal.cdf((delta - H6_THRESHOLD) / se_rel)
        joint = sum(math.comb(FOLDS, k) * p ** k * (1 - p) ** (FOLDS - k)
                    for k in range(2, FOLDS + 1))
        rows.append({"true_delta": delta, "z": (delta - H6_THRESHOLD) / se_rel,
                     "per_fold_pass_probability": p,
                     "at_least_two_of_three_pass_probability": joint})
    return {
        "formula": RELATIVE_SE_FORMULA,
        "n_valid_prior": N_VALID_PRIOR,
        "se_rel": se_rel,
        "h6_threshold": H6_THRESHOLD,
        "folds": FOLDS,
        "rows": rows,
        "reads_as": (
            "a true reduction of 0.20 is roughly a coin flip per fold and about a coin flip "
            "jointly; 0.30 is the first value the design clears with reasonable confidence. "
            "The threshold is not moved: a grey result goes to contract section 9 branch 2, "
            "which in this batch closes the route."),
        "data_used": "none -- no coefficient, no old fold, no measured delta",
    }


def verify_footprint(current: dict[str, str]) -> dict:
    """Section 4.2/4.3: the sampling side is byte-frozen and only three files may have moved."""
    if len(SNAPSHOT_SCHEMA_KEYS) != 26 or len(set(SNAPSHOT_SCHEMA_KEYS)) != 26:
        raise RuntimeError("the approval record froze a closed 26-key snapshot schema, the "
                           "collector now declares something else")
    for rel in (*EDITABLE, *NEW_TOOL_FILES, *A.SAMPLING_SIDE_FROZEN_SHA256):
        if rel not in current:
            raise RuntimeError(f"missing tracked file {rel}")
    inherited = PARENT_LAYER_D.is_file() and _read(PARENT_LAYER_D)["post_change_sha256"]
    if not inherited:
        raise RuntimeError(f"missing the parent layer-D record {PARENT_LAYER_D}")
    drifted = {rel: (inherited[rel], current.get(rel))
               for rel in A.SAMPLING_SIDE_FROZEN_SHA256
               if current.get(rel) != A.SAMPLING_SIDE_FROZEN_SHA256[rel]}
    if drifted:
        raise RuntimeError(f"contract 4.2 files changed; refusing to freeze: {drifted}")
    changed = {rel: (inherited[rel], current[rel]) for rel in EDITABLE
               if current[rel] != inherited[rel]}
    if len(changed) != len(EDITABLE):
        raise RuntimeError(f"expected exactly the three editable files to differ from layer D, "
                           f"got {sorted(changed)}")
    untouched_elsewhere = {rel: (inherited.get(rel), current.get(rel))
                           for rel in current
                           if rel not in A.SAMPLING_SIDE_FROZEN_SHA256 and rel not in EDITABLE
                           and rel in inherited and inherited[rel] == current[rel]}
    if untouched_elsewhere:
        raise RuntimeError(f"the freeze record is stale, these tracked files never moved: "
                           f"{sorted(untouched_elsewhere)}")
    return {
        "sampling_side_frozen_verified": dict(A.SAMPLING_SIDE_FROZEN_SHA256),
        "layer_D_pre_change_sha256": {rel: inherited[rel] for rel in EDITABLE},
        "changed_from_layer_D": sorted(changed),
        "new_tool_files": list(NEW_TOOL_FILES),
        "parent_layer_D_sha256": sha256(PARENT_LAYER_D),
    }


def budget_accounting() -> dict:
    approval = _read(APPROVAL_RECORD_PATH)
    planned = {
        "S2a_prime_rgate": SMOKE_EPISODES,
        "S2b_prime_screen": SCREEN_EPISODES,
        "S2c_prime_formal": FOLDS * FORMAL_EPISODES_PER_SEED,
    }
    total = sum(planned.values())
    if total != 280 or approval["budget"]["total_planned_episodes"] != 280:
        raise RuntimeError(f"episode accounting is not the approved 280: {planned}")
    if approval["budget"]["episodes_by_stage"]["S2c_prime_formal"] != planned["S2c_prime_formal"]:
        raise RuntimeError("the formal allocation differs from the approval record")
    if approval["status"] != "Approved":
        raise RuntimeError(f"approval record says {approval['status']!r}")
    if approval["contract_sha256_bound_by_this_record"] != sha256(CONTRACT_PATH):
        raise RuntimeError("the approval record binds a different contract text")
    return {
        "ceiling_episodes": 280,
        "episodes_by_stage": planned,
        "total_planned_episodes": total,
        "test_step_total_not_counted": True,
        "approval_record": {"path": str(APPROVAL_RECORD_PATH.relative_to(ROOT)),
                            "sha256": sha256(APPROVAL_RECORD_PATH),
                            "status": approval["status"]},
        "d1_ruling": approval["d1_ruling"],
        "supplementary_interpretation_verbatim":
            approval["supplementary_interpretation_verbatim"],
    }


def preflight(current: dict[str, str]) -> dict:
    seeds = {"rgate_smoke": SMOKE_SEED, "screen": SCREEN_SEED, "formal": list(FORMAL_SEEDS),
             "formal_process_count": FOLDS,
             "held_out_sealed_and_forbidden": list(HELD_OUT_SEEDS),
             "parent_batch_seeds_banned_from_this_pool": list(PARENT_BATCH_SEEDS)}
    existing = sorted(p.name for p in RUN_ROOT.glob("*_seed*") if p.is_dir())
    produced = [p.name for p in RUN_ROOT.glob("*/episodes.json")]
    if existing:
        raise RuntimeError(f"run directories already exist under {RUN_ROOT}: {existing}")
    if produced:
        raise RuntimeError(f"episodes already exist under {RUN_ROOT}: {produced}")
    if not RGATE_REFERENCE.is_file():
        raise RuntimeError(f"missing the R-gate reference archive {RGATE_REFERENCE}")
    return {
        "contract": CONTRACT_ID,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "generated_by": "scripts/mujoco_rl/freeze_exp010b_revision.py",
        "git_available": False,
        "research_episodes_at_preflight": 0,
        "seed_to_mode_allowlist": {"smoke": [SMOKE_SEED], "screen": [SCREEN_SEED],
                                   "formal": list(FORMAL_SEEDS)},
        "seeds": seeds,
        "sampling_side_files_zero_drift": dict(A.SAMPLING_SIDE_FROZEN_SHA256),
        "sampling_side_files_verified": {rel: current[rel]
                                         for rel in A.SAMPLING_SIDE_FROZEN_SHA256},
        "no_run_directory_yet_under_this_root": not existing,
        "run_root": str(RUN_ROOT.relative_to(ROOT)),
        "rgate_reference": {"path": str(RGATE_REFERENCE.relative_to(ROOT)),
                            "sha256": sha256(RGATE_REFERENCE)},
        "budget": budget_accounting(),
        "reachability": reachability_table(),
        "model_space": {"path": str(MODEL_SPACE_PATH.relative_to(ROOT)),
                        "n_total": A.M4B_DIM,
                        "column_order_sha256": sha256_text(
                            json.dumps(list(A.M4B_COLUMN_NAMES)))},
        "refuse_if": [
            "any 0-episode suite fails", "any hash in this record drifts before sampling",
            "the R-gate shows a nonzero field delta", "gate_window_absent or "
            "snapshot_write_defect appears", "a coverage bucket is missing",
            "H-3' column provenance fails", "alpha saturates at a grid endpoint alongside an "
            "H-6' boundary judgement (disclosed, not re-decided)",
            "a process cannot be recovered inside its single budgeted retry",
        ],
    }


def sha256_text(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def regression_totals() -> dict:
    """The last pytest summary line of the log, bound by hash -- not a typed-in claim.

    Contract 8 S1a'-4 wants the existing regressions *run*, so the record quotes the log it
    came from.  A hand-written count is exactly the kind of claim a verifier cannot check.
    """
    if not REGRESSION_LOG.is_file():
        raise RuntimeError(f"missing {REGRESSION_LOG}; run the existing regressions before "
                           "freezing the record")
    lines = [line.strip() for line in REGRESSION_LOG.read_text().splitlines()
             if " passed" in line or " failed" in line or " error" in line]
    if not lines:
        raise RuntimeError(f"{REGRESSION_LOG.name} carries no pytest summary line")
    summary = lines[-1]
    if " failed" in summary or " error" in summary:
        raise RuntimeError(f"the existing regressions did not pass: {summary}")
    suites = _read(S1A_REPORT_PATH)["suites"]
    return {"command": REGRESSION_COMMAND, "summary": summary,
            "log": str(REGRESSION_LOG.relative_to(ROOT)),
            "log_sha256": sha256(REGRESSION_LOG),
            "zero_episode_suites": {name: suites[name]["summary"] for name in suites}}


def build_record(current: dict[str, str], footprint: dict) -> dict:
    s1a, s1b = _read(S1A_REPORT_PATH), _read(SELFTEST_PATH)
    if s1a.get("research_episodes") or s1b.get("research_episodes"):
        raise RuntimeError("an S1 evidence file reports nonzero research episodes")
    if not s1b["negative_controls"].get("the substituted gate passes on a consistent pair"):
        raise RuntimeError("the selftest did not demonstrate the fail-closed gate")
    if not all(s1b["negative_controls"].values()):
        raise RuntimeError(f"negative controls that did not fire: "
                           f"{[k for k, v in s1b['negative_controls'].items() if not v]}")
    manifest = _read(A.INHERITED_FEATURE_MANIFEST)
    inherited = A.verify_inherited_appendix_a()
    space = A.model_space_payload()
    return {
        "contract": CONTRACT_ID,
        "stage": "S1b-prime",
        "layer": "D(B) = layer D(P1) with the three revision-B tool files; the sampling side "
                 "of section 4.2 is byte-identical",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "generated_by": "scripts/mujoco_rl/freeze_exp010b_revision.py",
        "git_available": False,
        "git_note": "this directory is not a git worktree, so only SHA256 is recorded; "
                    "no commit id exists",
        "contract_sha256": sha256(CONTRACT_PATH),
        "parent_contract_sha256": sha256(PARENT_CONTRACT_PATH),
        "contract_sections_bound": ["4.1", "4.2", "4.3", "5.2", "5.3", "5.5", "6.1", "6.2",
                                    "6.3", "7.2", "7.3", "7.4", "7.5", "8", "9", "10", "11",
                                    "appendix A'", "appendix B'"],
        "pre_change_sha256": footprint["layer_D_pre_change_sha256"],
        "post_change_sha256": current,
        "allowed_change_footprint": list(EDITABLE),
        **footprint,
        "one_shot_revision": True,
        "model_space": {
            "path": str(MODEL_SPACE_PATH.relative_to(ROOT)),
            "sha256": sha256(MODEL_SPACE_PATH),
            "n_linear": space["n_linear"], "n_squared": space["n_squared"],
            "n_total": space["n_total"],
            "column_order_sha256": sha256_text(json.dumps(space["column_order"])),
            "explicit_interaction_columns": space["explicit_interaction_columns"],
            "inclusion_rule": space["inclusion_rule"],
            "excluded_blocks": sorted(space["excluded_blocks"]),
            "ablations": sorted(space["models"]),
        },
        "inherited_feature_manifest": {
            "path": inherited["path"], "sha256": inherited["sha256"],
            "whitelist_sha256": manifest["whitelist_sha256"], "m4_dim": manifest["m4_dim"],
            "note": "read-only input of contract 4.1; this batch does not emit a copy",
        },
        "approval_record": budget_accounting()["approval_record"],
        "budget": budget_accounting(),
        "evidence": {
            "s1a_test_report": {"path": str(S1A_REPORT_PATH.relative_to(ROOT)),
                                "sha256": sha256(S1A_REPORT_PATH),
                                "research_episodes": s1a["research_episodes"],
                                "test_step_total": s1a["test_step_total"],
                                "test_step_total_provenance":
                                    s1a["test_step_total_provenance"],
                                "suites": s1a["suites"],
                                "deviations": s1a["deviations_from_the_parent_pattern"]},
            "s1b_selftest": {"path": str(SELFTEST_PATH.relative_to(ROOT)),
                             "sha256": sha256(SELFTEST_PATH),
                             "research_episodes": s1b["research_episodes"],
                             "synthetic": s1b["synthetic"],
                             "negative_controls_passed": sum(
                                 1 for v in s1b["negative_controls"].values() if v),
                             "negative_controls_total": len(s1b["negative_controls"])},
        },
        "random_seeds": {"bootstrap": A.SEED_FOR_BOOTSTRAP,
                         "permutation": A.SEED_FOR_PERMUTATION,
                         "synthetic_world": A.SEED_FOR_SYNTHETIC,
                         "note": "20261119 was spent on the parent batch; these are fresh "
                                  "streams so the placebo draws cannot be the parent's"},
        "invariants_recomputed_here": {
            "decision_phase_band": [0.45, 0.55],
            "late_gate_phase_start": A.LATE_GATE_PHASE_START,
            "t_post_s": A.T_POST_S,
            "control_period_s": A.CONTROL_PERIOD_S,
            "h6_threshold": H6_THRESHOLD, "h7_ratio": 1.05, "h8_threshold": 0.05,
            "h9_gap_pp": 10.0,
            "alpha_grid": "logspace(-6, 6, 25)", "inner_cv_folds": A.INNER_CV_FOLDS,
            "bootstrap_draws": A.BOOTSTRAP_DRAWS, "block_episodes": A.BLOCK_EPISODES,
            "raw_columns_standardised": False,
            "snapshot_schema_keys": len(SNAPSHOT_SCHEMA_KEYS),
        },
        "regression_totals": regression_totals(),
        "not_authorised": ["WP3", "MPC", "PPO", "held-out seeds 65001-65003",
                           "any sampling outside the 280 in section 8",
                           "a third revision of this protocol"],
    }


def write_all() -> dict:
    for path in (S1A_REPORT_PATH, SELFTEST_PATH):
        if not path.is_file():
            raise RuntimeError(f"missing the 0-episode evidence {path}; run S1a' first")
    for path in (RECORD_PATH, MODEL_SPACE_PATH, PREFLIGHT_PATH):
        if path.exists():
            raise FileExistsError(f"freeze artifacts are append-only: {path}")
    current = layer_d_hashes()
    footprint = verify_footprint(current)
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    write_strict_json(MODEL_SPACE_PATH, A.model_space_payload())
    write_strict_json(RECORD_PATH, build_record(current, footprint))
    write_strict_json(PREFLIGHT_PATH, preflight(current))
    return {"written": [str(p.relative_to(ROOT)) for p in
                        (MODEL_SPACE_PATH, RECORD_PATH, PREFLIGHT_PATH)],
            "contract_sha256": sha256(CONTRACT_PATH),
            "post_change_sha256": current}


def verify_all() -> dict:
    """Recompute the three artifacts from the current bytes and compare -- writes nothing."""
    current = layer_d_hashes()
    record = _read(RECORD_PATH)
    problems: list[str] = []
    if record["contract_sha256"] != sha256(CONTRACT_PATH):
        problems.append("the contract text on disk is not what the record bound")
    if record["parent_contract_sha256"] != sha256(PARENT_CONTRACT_PATH):
        problems.append("the P1 contract text on disk is not what the record bound")
    for rel, value in current.items():
        if record["post_change_sha256"].get(rel) != value:
            problems.append(f"{rel} drifted after freezing")
    for rel in EDITABLE:
        if rel not in current:
            problems.append(f"{rel} is gone")
    for rel, expected in A.SAMPLING_SIDE_FROZEN_SHA256.items():
        if current.get(rel) != expected:
            problems.append(f"{rel} is no longer the section 4.2 value")
    if sha256(MODEL_SPACE_PATH) != record["model_space"]["sha256"]:
        problems.append("the model space artifact changed")
    if sha256(APPROVAL_RECORD_PATH) != record["approval_record"]["sha256"]:
        problems.append("the approval record changed")
    if sha256(A.INHERITED_FEATURE_MANIFEST) != record["inherited_feature_manifest"]["sha256"]:
        problems.append("the inherited appendix-A manifest changed")
    try:
        A.verify_inherited_appendix_a()
        A.frozen_model_space()
        A.check_layer_d_binding_with(record)
    except Exception as error:
        problems.append(f"re-verification raised: {type(error).__name__}: {error}")
    return {"contract": CONTRACT_ID, "problems": problems, "ok": not problems,
            "artifacts": {str(p.relative_to(ROOT)): sha256(p) for p in
                          (RECORD_PATH, MODEL_SPACE_PATH, PREFLIGHT_PATH,
                           APPROVAL_RECORD_PATH)},
            "tracked_files": len(current)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true",
                        help="recompute and compare, writing nothing")
    args = parser.parse_args()
    payload = verify_all() if args.verify else write_all()
    print(json.dumps(json_safe(payload), indent=2, sort_keys=True))
    if args.verify and not payload["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
