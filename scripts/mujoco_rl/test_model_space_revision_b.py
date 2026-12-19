#!/usr/bin/env python3
"""EXP-20261119-010-B S1a': the 77-column model space, proven without a single episode.

Contract section 8 names this file.  It pins the five claims revision (b) rests on, in the
order a verifier will want to check them:

1. the space is 42 appendix-A columns plus the 35 squares of section 5.3, in that order,
   and the square block is recomputable from appendix A's *unit column* alone;
2. there is no interaction column anywhere -- a fabricated product of two columns is refused
   rather than scored;
3. the squares are re-derived from the record's own snapshot, so the H-8' placebo necessarily
   permutes the 42-D rows *before* expanding them (the forbidden order, shuffling the squared
   columns independently, is shown to be a different and inconsistent design);
4. the columns enter the ridge solve raw and unstandardised, with an unpenalised intercept;
5. the sampling gate is fail-closed in every direction, which is the gap the user pointed at
   when the C batch was approved.

``--write-report`` runs this suite plus the inherited interface suite and writes
``s1a_test_report.json`` into this batch's run root.  The interface suite is invoked with
``-k "not ZZ_export"`` because its own exporter writes into the *parent* batch's frozen
directory; contract section 10 forbids rewriting that, so the parent's environment-side
measurements are carried into this report as an explicitly labelled inheritance instead.

Zero research episodes: nothing here opens a simulation.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from collect_release_state_observability import (  # noqa: E402
    APPROVAL_RECORD_PATH,
    CONTRACT_ID,
    FORMAL_EPISODES_PER_SEED,
    FORMAL_SEEDS,
    HELD_OUT_SEEDS,
    PARENT_BATCH_SEEDS,
    RUN_ROOT,
    SCREEN_EPISODES,
    SCREEN_SEED,
    SMOKE_EPISODES,
    SMOKE_SEED,
    SNAPSHOT_SCHEMA_KEYS,
    assert_seed_allowed,
    layer_d_hashes,
    sha256,
    write_strict_json,
)
import analyze_release_state_observability as A  # noqa: E402
from analyze_release_state_observability import (  # noqa: E402
    INHERITED_FEATURE_MANIFEST,
    MODEL_SPACE_PATH,
    M4B_COLUMN_NAMES,
    M4B_DIM,
    M4_COLUMN_NAMES,
    M4_DIM,
    R1,
    R3,
    S6,
    S7,
    S8,
    S10,
    S11,
    S12,
    SQUARE_ABLATIONS,
    SQUARE_BLOCKS,
    SQUARE_EXCLUSIONS,
    SQUARE_UNITS,
    SQUARED_NAMES,
    Model,
    ModelSpaceError,
    _add_frozen_key,
    _drop_frozen_key,
    analyzed_of,
    build_matrix,
    check_layer_d_binding_with,
    column_provenance,
    design,
    frozen_model_space,
    frozen_model_space_from,
    gate_h3,
    landing_targets,
    model_space_payload,
    permute_feature_rows,
    synthetic_frozen_record,
    synthetic_pools,
    verify_inherited_appendix_a,
)

#: contract 4.2, quoted as literals so a silent edit of a sampling-side file fails here and
#: not only inside H-10' after 240 episodes have been spent.
SAMPLING_SIDE_FROZEN = {
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py":
        "93b5261a7b309d8cff59e08843edd3dc75de626557cf22c9a33be7d65d833d60",
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py":
        "9355fc4246887df065417098fc9e1a25c582095e196b1fa0ef6b9093ebdc34ca",
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py":
        "3b23735b679735a45080a2aeac0574ecbc8a245936717b143a4f2b362b454e47",
    "scripts/mujoco_rl/center_residual_baseline.py":
        "5f86d500c365c3da031974d8d77dd807b0b87afbb98bb81f0f41b78b92adc948",
}
PARENT_RUN_ROOT = ROOT / "artifacts/drop_serve/release_state_observability/EXP-20261119-010"
PARENT_S1A_REPORT = PARENT_RUN_ROOT / "s1a_test_report.json"
INTERFACE_EXPORT = "test_ZZ_export_interface_resolution"

_CACHE: dict = {}


def _rows(count: int = 0) -> list[dict]:
    """Deterministic synthetic records (contract 6.6: test data, never a research pool)."""
    if "rows" not in _CACHE:
        _CACHE["rows"] = analyzed_of(synthetic_pools())
    rows = _CACHE["rows"]
    return rows if count == 0 else rows[:count]


# ── 1. the space and the rule that selected it ──────────────────────────────

def test_space_is_42_linear_plus_35_fixed_squares_in_section_5_3_order():
    assert A.M4_DIM == 42 == sum(A.FIELD_WIDTH[f] for f in A.M4_NAMES)
    assert len(A.M4_NAMES) == 16 and len(M4_COLUMN_NAMES) == 42
    assert len(SQUARE_BLOCKS) == 11 and len(SQUARED_NAMES) == 35
    assert M4B_DIM == 77 and len(M4B_COLUMN_NAMES) == 77
    assert M4B_COLUMN_NAMES == M4_COLUMN_NAMES + SQUARED_NAMES
    # section 5.3's table order: appendix-A order inside the linear block, then the same
    # appendix-A order inside the square block
    assert SQUARED_NAMES == tuple(f"sq_{name}" for field in SQUARE_BLOCKS
                                 for name in A.column_labels(field))
    for position, name in enumerate(M4B_COLUMN_NAMES):
        entry = column_provenance(name)
        assert entry["name"] == name
        assert entry["kind"] == ("squared" if name.startswith("sq_") else "linear")
        assert position < 42 or entry["kind"] == "squared"


def test_square_block_is_recomputable_from_the_unit_column_alone():
    """No measured quantity may appear in the selection: the rule is the unit table."""
    units = {row[1]: row[3] for row in A.FEATURE_BLOCKS}
    order = [row[1] for row in A.FEATURE_BLOCKS]
    assert SQUARE_UNITS == ("m", "m/s", "rad/s", "rad")
    assert tuple(f for f in order if units[f] in SQUARE_UNITS) == SQUARE_BLOCKS
    for field in SQUARE_BLOCKS:
        assert units[field] in SQUARE_UNITS


def test_the_five_excluded_blocks_are_the_ones_section_5_2_names():
    assert set(SQUARE_EXCLUSIONS) == {R3, S10, S11, S12, S8}
    assert set(SQUARE_EXCLUSIONS) == set(field for field in A.M4_NAMES
                                         if A.FIELD_UNIT[field] not in SQUARE_UNITS)
    for field, (unit, why) in SQUARE_EXCLUSIONS.items():
        assert A.FIELD_UNIT[field] == unit, f"{field}: the documented unit is not appendix A's"
        assert len(why) > 30, f"{field}: section 5.2 requires a structural reason"


def test_relative_and_normal_columns_keep_their_squares_with_a_disclosed_caveat():
    """Section 5.4: the implicit a*b span of ``sq_S6/sq_S7`` is disclosed, not acted on.

    Dropping those six columns would shrink 77 to 71 on the strength of a model-behaviour
    argument, which is exactly the result-driven selection section 10 forbids, so the rule
    keeps them and H-8' carries the control.
    """
    for field in (S6, S7):
        assert A.FIELD_UNIT[field] in SQUARE_UNITS
        assert field in SQUARE_BLOCKS
    caveat = model_space_payload()["disclosed_span_caveat"]
    assert "S6" in caveat and "S7" in caveat and "H-8" in caveat
    assert SQUARE_ABLATIONS["M4b_no_sq_S6_S7"] == ("S6", "S7")


# ── 2. no interaction columns ───────────────────────────────────────────────

def test_no_interaction_column_exists_or_resolves():
    assert "__" not in "".join(M4B_COLUMN_NAMES)
    assert model_space_payload()["explicit_interaction_columns"] == 0
    for name in M4B_COLUMN_NAMES:
        entry = column_provenance(name)
        assert entry["field"] in A.M4_NAMES
        assert entry["transform"] in ("x", "x -> x^2")
        # every squared column is the square of one whitelisted component and nothing else
        if entry["kind"] == "squared":
            base = name[3:]
            assert base in A.column_labels(entry["field"]), f"{name} is not one component"
            assert name == "sq_" + base
        else:
            assert name in A.M4_COLUMN_NAMES


def test_fabricated_columns_are_refused_not_scored():
    refused = ("sq_release_pos_x__ball_vel_world_y",   # explicit interaction
               "sq_release_pos_x_y",                  # two axes of one field
               "sq_phase",                            # unit-rule excluded (S11)
               "sq_t_rel_at_decision",                # unit-rule excluded (R3)
               "sq_tt_contact_est",                   # unit-rule excluded (S10)
               "sq_steps_to_late_gate_start",         # unit-rule excluded (S12)
               "sq_face_normal_world_x",              # unit-normal closure (S8)
               "sq_racket_site_xmat_flat",            # denylisted diagnostic
               "sq_landing_error",                    # post-strike outcome
               "release_pos_x_y",                     # a linear fabrication
               "ball_vel_world_w")                    # an out-of-range axis
    for name in refused:
        with pytest.raises(ModelSpaceError):
            column_provenance(name)


def test_the_seventy_seven_columns_are_not_on_the_h3_denylist():
    assert not set(M4B_COLUMN_NAMES) & A.FORBIDDEN_FEATURES
    for name in M4B_COLUMN_NAMES:
        field = column_provenance(name)["field"]
        assert field in SNAPSHOT_SCHEMA_KEYS, f"{name} comes from an undeclared key"
    ok, detail = gate_h3(M4B_COLUMN_NAMES, _rows())
    assert ok, detail


# ── 3. the H-8' placebo order ───────────────────────────────────────────────

def _square_source_indices() -> list[int]:
    """Linear-column position each of the 35 squared columns is the square *of*.

    The map is not contiguous: the unit-rule exclusions (R3, S8-S12) sit inside the linear
    block, so ``sq_x`` at square position j is linear position ``idx[j]``.  Section 5.3's
    order is what makes this list a contract fact rather than an implementation detail, so it
    is recomputed from the frozen names here instead of being asserted by eye.
    """
    return [M4_COLUMN_NAMES.index(name[3:]) for name in SQUARED_NAMES]


def test_placebo_permutes_42_d_rows_then_expands_the_squares():
    rows = _rows(60)
    before = design(rows, "M4b")
    permuted = permute_feature_rows(rows, np.random.default_rng(20261121))
    X = design(permuted, "M4b")
    assert X.shape == before.shape == (60, 77)
    idx = _square_source_indices()
    # the expansion follows the permuted row, it is not an independent shuffle
    assert np.array_equal(X[:, M4_DIM:], X[:, idx] ** 2)
    assert np.array_equal(X[:, M4_DIM:], build_matrix(permuted, SQUARE_BLOCKS) ** 2)
    # the row correspondence really was destroyed
    assert not np.array_equal(X[:, :M4_DIM], before[:, :M4_DIM])
    # ...while the targets stayed attached to their own episode
    assert [r["landing_xy"] for r in permuted] == [r["landing_xy"] for r in rows]


def test_the_forbidden_order_would_measure_a_different_object():
    """Shuffling the squared columns independently breaks the row's internal consistency."""
    wide = design(_rows(60), "M4b").copy()
    rng = np.random.default_rng(20261121)
    squares = rng.permuted(wide[:, M4_DIM:], axis=0)
    assert not np.array_equal(squares, wide[:, M4_DIM:])
    assert not np.allclose(squares, wide[:, _square_source_indices()] ** 2)


def test_squares_are_rederived_from_the_record_itself():
    """Writing a component into the snapshot is the only input: both columns follow it."""
    rows = _rows(8)
    original = design(rows, "M4b").copy()
    mutated = json.loads(json.dumps(rows))
    mutated[0]["decision_snapshot"][S7] = [9.0, 9.0, 9.0]
    changed = np.abs(design(mutated, "M4b") - original).max(axis=0)
    linear_offset = sum(A.FIELD_WIDTH[f] for f in A.M4_NAMES[:A.M4_NAMES.index(S7)])
    square_offset = M4_DIM + sum(A.FIELD_WIDTH[f]
                                 for f in SQUARE_BLOCKS[:SQUARE_BLOCKS.index(S7)])
    for axis in range(3):
        x = original[0, linear_offset + axis]
        assert changed[linear_offset + axis] == abs(9.0 - x)
        assert changed[square_offset + axis] == abs(81.0 - x * x)
        # the quadratic channel moves on a different scale, which is the whole premise of (b)
        assert changed[square_offset + axis] != changed[linear_offset + axis]
    # every other column is untouched, so no square leaks across blocks
    touched = set(range(linear_offset, linear_offset + 3)) | set(range(square_offset,
                                                                       square_offset + 3))
    assert [j for j in range(M4B_DIM) if changed[j] > 0 and j not in touched] == []


# ── 4. fitting invariants ───────────────────────────────────────────────────

def test_columns_enter_the_ridge_solve_raw_and_unstandardised():
    rows = _rows(24)
    X = design(rows, "M4b")
    assert np.array_equal(X, np.hstack([build_matrix(rows, A.M4_NAMES),
                                        build_matrix(rows, SQUARE_BLOCKS) ** 2]))
    provenance = Model("M4b", X, landing_targets(rows)).provenance()
    assert provenance["n_features"] == 77
    assert provenance["features"] == list(M4B_COLUMN_NAMES)
    assert provenance["kind"] == "ridge"
    assert A.INNER_CV_FOLDS == 5 and A.BOOTSTRAP_DRAWS == 2000
    assert A.BLOCK_EPISODES == 20 and A.CENTRE_TARGET.tolist() == [2.47, 0.0]
    assert len(A.ALPHA_GRID) == 25 and float(A.ALPHA_GRID[0]) == 1e-6
    # unpenalised intercept: predicting at the training centroid returns the training mean
    centroid = X.mean(axis=0)
    assert np.allclose(Model("M4b", X, landing_targets(rows)).predict(centroid[None, :]),
                       landing_targets(rows).mean(axis=0))


def test_the_five_registered_ablations_subtract_only_squares():
    assert set(SQUARE_ABLATIONS) == {"M4b_no_sq_S1_S2", "M4b_no_sq_S4_S5", "M4b_no_sq_S6_S7",
                                     "M4b_no_sq_S13", "M4b_no_squares"}
    expected_dims = {"M4b_no_sq_S1_S2": 71, "M4b_no_sq_S4_S5": 71,
                     "M4b_no_sq_S6_S7": 71, "M4b_no_sq_S13": 70, "M4b_no_squares": 42}
    rows = _rows(24)
    for model, dim in expected_dims.items():
        columns = model_space_payload()["models"][model]["features"]
        assert len(columns) == dim, model
        assert columns[:M4_DIM] == list(M4_COLUMN_NAMES), f"{model} lost a linear column"
        assert design(rows, model).shape[1] == dim
    assert np.array_equal(design(rows, "M4b_no_squares"), design(rows, "M4"))


def test_an_unknown_model_name_raises_instead_of_defaulting():
    rows = _rows(24)
    with pytest.raises(RuntimeError):
        design(rows, "M4b_no_sq_S99")
    with pytest.raises(KeyError):        # not registered, so the lookup refuses
        design(rows, "M5")
    with pytest.raises(KeyError):
        Model("M4b_plus", design(rows, "M4b"), landing_targets(rows))


# ── 5. the fail-closed bindings ─────────────────────────────────────────────

def test_sampling_gate_refuses_every_way_the_binding_can_be_loose():
    frozen = synthetic_frozen_record(layer_d_hashes())
    assert check_layer_d_binding_with(frozen)["contract_sha256"] == frozen["contract_sha256"]
    with pytest.raises(RuntimeError, match="no entry in the frozen record"):
        check_layer_d_binding_with(_drop_frozen_key(frozen))
    with pytest.raises(RuntimeError, match="no longer tracked"):
        check_layer_d_binding_with(_add_frozen_key(frozen))
    with pytest.raises(RuntimeError, match="not the hash the frozen record binds"):
        check_layer_d_binding_with({**frozen, "contract_sha256": "0" * 64})
    with pytest.raises(RuntimeError, match="not Approved"):
        check_layer_d_binding_with(frozen, {"status": "Draft"})
    with pytest.raises(RuntimeError, match="different contract text"):
        check_layer_d_binding_with(frozen, {"status": "Approved",
                                            "contract_sha256_bound_by_this_record": "0" * 64})


def test_layer_d_tracking_covers_the_whole_frozen_set():
    tracked = layer_d_hashes()
    assert len(tracked) == 9
    for name in ("test_model_space_revision_b.py", "freeze_exp010b_revision.py",
                 "analyze_release_state_observability.py",
                 "collect_release_state_observability.py",
                 "test_decision_snapshot_interface.py"):
        assert any(rel.endswith(name) for rel in tracked), name


def test_sampling_side_files_are_still_the_contract_4_2_bytes():
    for rel, expected in SAMPLING_SIDE_FROZEN.items():
        assert sha256(ROOT / rel) == expected, rel


def test_the_two_scripts_name_the_same_artifacts():
    """The analyzer re-declares the collector's artifact paths; the two may not diverge.

    Both scripts are tracked by the frozen record, so a path that moved in only one of them
    would leave the sampler writing evidence the analyzer then refuses to find -- or, worse,
    reading an older file.  Comparing the resolved paths is the cheap version of that check.
    """
    import collect_release_state_observability as C
    for name in ("APPROVAL_RECORD_PATH", "CONTRACT_PATH", "HASH_LAYER_D_PATH",
                 "MODEL_SPACE_PATH", "PARENT_CONTRACT_PATH", "RUN_ROOT",
                 "RGATE_REFERENCE", "SMOKE_EPISODES", "FORMAL_SEEDS"):
        assert getattr(A, name) == getattr(C, name), name


def test_the_frozen_model_space_artifact_matches_the_module_once_it_exists():
    if not MODEL_SPACE_PATH.is_file():
        pytest.skip("written by S1b'; the module enumeration is checked by the other tests")
    assert frozen_model_space()["source"] == "frozen_artifact"
    payload = model_space_payload()
    payload.pop("generated_at")
    disk = json.loads(MODEL_SPACE_PATH.read_text())
    disk.pop("generated_at")
    assert disk == payload


# ── 6. seeds, budget and inherited appendix A ───────────────────────────────

def test_seeds_and_budget_are_the_approved_allocation():
    assert CONTRACT_ID == "EXP-20261119-010-B"
    assert FORMAL_SEEDS == (64304, 64305, 64306)
    assert SCREEN_SEED == 64312 and SMOKE_SEED == 64101
    assert FORMAL_EPISODES_PER_SEED == 80
    assert SMOKE_EPISODES + SCREEN_EPISODES + 3 * FORMAL_EPISODES_PER_SEED == 280
    assert PARENT_BATCH_SEEDS == (64301, 64302, 64303, 64311)
    for seed in PARENT_BATCH_SEEDS + HELD_OUT_SEEDS:
        with pytest.raises(RuntimeError):
            assert_seed_allowed(seed, "formal")
    for seed, mode in ((SMOKE_SEED, "smoke"), (SCREEN_SEED, "screen")):
        assert_seed_allowed(seed, mode)
        with pytest.raises(RuntimeError):
            assert_seed_allowed(seed, "formal" if mode == "screen" else "screen")
    approval = json.loads(APPROVAL_RECORD_PATH.read_text())
    assert approval["status"] == "Approved"
    assert approval["budget"]["total_planned_episodes"] == 280
    assert approval["seeds"]["formal"] == list(FORMAL_SEEDS)
    assert approval["invariants_frozen_by_approval"]["raw_columns_standardised"] is False
    assert approval["invariants_frozen_by_approval"]["model_space"].startswith("M4b")


def test_random_streams_are_fresh_and_deterministic():
    assert (A.SEED_FOR_BOOTSTRAP, A.SEED_FOR_PERMUTATION) == (20261120, 20261121)
    assert 20261119 not in (A.SEED_FOR_BOOTSTRAP, A.SEED_FOR_PERMUTATION, A.SEED_FOR_SYNTHETIC)
    a = permute_feature_rows(_rows(40), np.random.default_rng(A.SEED_FOR_PERMUTATION))
    b = permute_feature_rows(_rows(40), np.random.default_rng(A.SEED_FOR_PERMUTATION))
    assert np.array_equal(design(a, "M4b"), design(b, "M4b"))


def test_appendix_A_is_inherited_from_the_parent_batch_unchanged():
    entry = verify_inherited_appendix_a()
    assert entry["m4_dim"] == 42 and entry["n_blocks"] == 16
    assert entry["whitelist_sha256"] == (json.loads(INHERITED_FEATURE_MANIFEST.read_text())
                                         ["whitelist_sha256"])
    assert entry["sha256"] == sha256(INHERITED_FEATURE_MANIFEST)


def test_the_model_space_payload_is_strict_json_and_self_verifying():
    payload = model_space_payload()
    assert frozen_model_space_from(payload)["n_total"] == 77
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "space.json"
        write_strict_json(path, payload)
        assert frozen_model_space_from(json.loads(path.read_text()))["n_total"] == 77
        shuffled = json.loads(path.read_text())
        shuffled["column_order"] = list(reversed(shuffled["column_order"]))
        with pytest.raises(ModelSpaceError):
            frozen_model_space_from(shuffled)
        renamed = json.loads(path.read_text())
        renamed["columns"][0]["transform"] = "x -> x^3"
        with pytest.raises(ModelSpaceError):
            frozen_model_space_from(renamed)


# ── the S1a' evidence emitter ───────────────────────────────────────────────

def _run_pytest(target: list[str]) -> dict:
    command = [sys.executable, "-m", "pytest", *target]
    done = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
    lines = [line for line in done.stdout.splitlines()
             if " passed" in line or " failed" in line or " error" in line]
    return {"command": " ".join(command), "returncode": done.returncode,
            "summary": lines[-1].strip() if lines else done.stdout[-400:],
            "passed": done.returncode == 0}


def write_report() -> dict:
    target = RUN_ROOT / "s1a_test_report.json"
    if target.exists():
        raise FileExistsError(f"{target} already exists; evidence is append-only")
    own = _run_pytest(["-q", "-p", "no:cacheprovider",
                       "scripts/mujoco_rl/test_model_space_revision_b.py"])
    interface = _run_pytest(["-q", "-p", "no:cacheprovider",
                             f"-k=not {INTERFACE_EXPORT}",
                             "scripts/mujoco_rl/test_decision_snapshot_interface.py"])
    for suite in (own, interface):
        if not suite["passed"]:
            raise RuntimeError(f"a 0-episode suite failed, refusing to write evidence: "
                              f"{suite['summary']}")
    inherited = json.loads(PARENT_S1A_REPORT.read_text())
    payload = {
        "contract": CONTRACT_ID,
        "stage": "S1a-prime",
        "generated_by": "scripts/mujoco_rl/test_model_space_revision_b.py --write-report",
        "git_available": False,
        "research_episodes": 0,
        "simulated_episodes": 0,
        "test_step_total": inherited["test_step_total"],
        "test_step_total_provenance": {
            "source": str(PARENT_S1A_REPORT.relative_to(ROOT)),
            "sha256": sha256(PARENT_S1A_REPORT),
            "why_reusable": (
                "the four contract-4.2 sampling-side files are byte-frozen and every B "
                "assertion here is analytic; the interface suite was re-run for pass/fail "
                "with its parent-artifact exporter deselected, so the recorded environment "
                "step total is the parent's measurement of the same code path, not a new one"),
        },
        "suites": {"model_space_revision_b": own, "decision_snapshot_interface": interface},
        "model_space_tests_defined": len([name for name in globals()
                                         if name.startswith("test_")]),
        "structural_facts": {
            "m4_dim": A.M4_DIM, "m4b_dim": M4B_DIM,
            "n_squared_blocks": len(SQUARE_BLOCKS), "n_squared_columns": len(SQUARED_NAMES),
            "column_order_sha256": sha256_text(json.dumps(list(M4B_COLUMN_NAMES))),
            "square_units": list(SQUARE_UNITS),
            "excluded_blocks": sorted(A.BLOCK_ID[f] for f in SQUARE_EXCLUSIONS),
            "explicit_interaction_columns": 0,
        },
        "inherited_measurements": {
            "note": ("contract 4.2 freezes the environment-side bytes, so these are read from "
                     "the parent batch's evidence and bound by hash rather than re-measured"),
            "sensor_frame_resolution": inherited["sensor_frame_resolution"],
            "face_normal_sign": inherited["face_normal_sign"],
            "tt_contact_variant_bias": inherited["tt_contact_variant_bias"],
            "racket_contact_geoms": inherited["racket_contact_geoms"],
            "ball_geom": inherited["ball_geom"],
            "release_ballistic_residual_m": inherited["release_ballistic_residual_m"],
        },
        "sampling_side_files_verified_unchanged": dict(SAMPLING_SIDE_FROZEN),
        "deviations_from_the_parent_pattern": [
            "the interface suite's parent-artifact exporter is deselected so no file under "
            "EXP-20261119-010/ is rewritten (contract 10 forbids it)",
            "the appendix-A manifest is not re-emitted; it is inherited and hash-verified",
            "environment-side measurements are inherited by hash, not re-measured",
            "two existing interface assertions pinned constants that contract 4.3(1)-(2) "
            "requires to change: the R-gate field list read a two-file contract text (now the "
            "whole EXP-20261119-010 chain, which is strictly more text than before) and the "
            "formal-seed literal named 64301-64303 (now read from this batch's approval "
            "record). Neither check got weaker; both stopped naming whichever batch happened "
            "to be current. Section 4.3's third row says append-only, so this is a letter "
            "deviation forced by the same contract, disclosed rather than hidden",
        ],
        "revision_of_this_report": _prior_draft(target),
    }
    write_strict_json(target, payload)
    return payload


def _prior_draft(target: Path) -> dict | None:
    """Name the renamed earlier copy of this 0-episode report, if a verifier finds one."""
    prior = target.with_name(f"{target.stem}_draft1{target.suffix}")
    if not prior.is_file():
        return None
    return {"path": str(prior.relative_to(ROOT)), "sha256": sha256(prior),
            "why": ("draft 1 was emitted before the interface-suite constant refresh was "
                    "recorded in deviations_from_the_parent_pattern; the suites, the step "
                    "total and every other field are the same run")}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


if __name__ == "__main__":
    if "--write-report" in sys.argv:
        print(json.dumps(write_report(), indent=2, sort_keys=True))
    else:
        sys.exit(subprocess.run([sys.executable, "-m", "pytest", "-q",
                                 "-p", "no:cacheprovider", str(Path(__file__).resolve())],
                                cwd=ROOT).returncode)
