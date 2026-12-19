#!/usr/bin/env python3
"""WRAP3 tests (contract EXP-20261202-PICKUP-003 §5-§7): registered constants,
seed policy, solver hash, the single-pair reduced scan and the frozen R6
artifact (population, low-wrap geometry, metrology reference).

These are engineering tests, not research episodes.  The full registered grid
is scanned by the R6 freeze (``run_a0.py`` / ``freeze_wrap3.py``); the reduced
scan here recomputes the top-ranked pair so a drift between code and the frozen
numbers fails in CI rather than in the screen.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "source" / "agibot_tennis_lab"))

from agibot_tennis_lab.mujoco_envs.tasks import left_hand_pickup_cfg as cfg
from agibot_tennis_lab.mujoco_envs.pickup import wrap3
from agibot_tennis_lab.mujoco_envs.pickup.grasp_candidates import (
    PickupKinematics, support_names_for)

RUN_ROOT = REPO / "artifacts" / "left_hand_pickup"


def _newest_r6_setup_path():
    """Newest frozen_setup.json that actually carries the R6 blocks."""
    for path in reversed(sorted(RUN_ROOT.glob("*/frozen_setup.json"))):
        with open(path, encoding="utf-8") as f:
            setup = json.load(f)
        if "r6_candidate_parameterization" in setup:
            return path
    return None


@pytest.fixture(scope="module")
def setup():
    path = _newest_r6_setup_path()
    if path is None:
        pytest.skip("R6 frozen setup not present yet")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def kin():
    return PickupKinematics()


@pytest.fixture(scope="module")
def reduced_scan(kin):
    return wrap3.scan_wrap3(kin, grid=((-10.0, 15.0),))


def test_registered_constants_and_module_hash():
    assert wrap3.R6_FAMILY == "WRAP3"
    assert wrap3.R6_ARM_SOURCE_SEED == "WRAPSEED-T05-DEEPEST"
    assert abs(wrap3.R6_STATIC_GAP_TARGET_M - 3e-4) < 1e-15
    assert wrap3.R6_ELEVATION_GRID_DEG == ((-10.0, 15.0), (-5.0, 15.0))
    assert wrap3.R6_GATE_FAMILY_KEY == "WRAP"
    assert wrap3.R6_SCREEN_CANDIDATES == 2
    assert wrap3.R6_BUDGET_EPISODES == 6
    rule = wrap3.R6_SELECTION_RULE
    for token in ("frozen static gates", "closure path", "contact window",
                  "worst static support gap ascending",
                  "required_mu_ratio ascending", "distinct elevation pairs"):
        assert token in rule, token
    rec = wrap3.solver_module_record()
    got = hashlib.sha256(Path(rec["path"]).read_bytes()).hexdigest()
    assert got == rec["sha256"], "wrap3.py drifted since it recorded itself"
    assert Path(rec["path"]).name == "wrap3.py"
    # The frozen candidate module must keep raising on unknown families; the
    # WRAP3 rows reuse the frozen WRAP support set via the gate family key.
    with pytest.raises(ValueError, match="unknown grasp family"):
        support_names_for("WRAP3")
    assert wrap3.R6_GATE_FAMILY_KEY in ("WRAP",)
    assert support_names_for(wrap3.R6_GATE_FAMILY_KEY) == (
        "thumb", "index", "middle")


def test_candidate_id_tags():
    assert wrap3.elev_tag(-10) == "neg10"
    assert wrap3.elev_tag(-5) == "neg5"
    assert wrap3.elev_tag(0) == "0"
    assert wrap3.elev_tag(15.0) == "15"
    assert wrap3.wrap3_id(-10.0, 15.0) == "WRAP3-Eneg10x15-C100"
    assert wrap3.wrap3_id(-5.0, 15.0) == "WRAP3-Eneg5x15-C100"
    # Same registered grid must map to the same ids every time.
    for a, b in wrap3.R6_ELEVATION_GRID_DEG:
        assert wrap3.wrap3_id(a, b) == wrap3.wrap3_id(a, b)


def test_seed_pose_policy():
    q_arm, q_open, q_closed = wrap3.seed_pose()
    seed = next(p for p in cfg.WRAP_SEED_POSES
                if p["label"] == wrap3.R6_ARM_SOURCE_SEED)
    q17 = np.asarray(seed["q17"], float)
    assert np.array_equal(q_arm, q17[:7])
    assert np.array_equal(q_open, cfg.HAND_OPEN)
    # The ring/pinky (non-support) joints are re-opened in the closed pose;
    # the six support joints are the seed hand values (solver refines them
    # per candidate).
    sup = list(cfg.SUPPORT_ACTIVE_IDX)
    others = list(cfg.NON_SUPPORT_ACTIVE_IDX)
    assert np.array_equal(q_closed[others], cfg.HAND_OPEN[others])
    assert np.array_equal(q_closed[sup], q17[7:][sup])


def test_reduced_scan_row_is_admissible(reduced_scan):
    assert reduced_scan["family"] == "WRAP3"
    assert reduced_scan["arm_source_seed"] == "WRAPSEED-T05-DEEPEST"
    assert reduced_scan["gap_target_m"] == 3e-4
    assert reduced_scan["elevation_grid_deg"] == [[-10.0, 15.0]]
    assert [r["id"] for r in reduced_scan["rows"]] == \
        ["WRAP3-Eneg10x15-C100"]
    row = reduced_scan["rows"][0]
    cand = row["candidate"]
    assert row["admissible"], row["reason_failures"]
    assert cand["static_feasible"]
    assert cand["contact_capable"]
    assert cand["family"] == "WRAP3" and cand["closure_fraction"] == 1.0
    # Static gaps sit inside the frozen support band (deepened toward 0.3 mm).
    for name, g in cand["support_gaps_at_fraction_m"].items():
        assert cfg.GATE_SUPPORT_MIN_M <= g <= cfg.GATE_SUPPORT_MAX_M, (name, g)
    # The frozen 5 % squeeze stays inside the overshoot band.
    for name, g in cand["support_gaps_at_squeeze_m"].items():
        assert cfg.OVERSHOOT_SUPPORT_MIN_M - 1e-9 <= g, (name, g)
        assert g <= cfg.GATE_SUPPORT_MAX_M, (name, g)
    # The user requirement of the redesign: at least two support contacts at
    # or below the ball equator (thumb and middle here).
    el = cand["elevations_achieved_deg"]
    assert el["thumb"] <= 0.0 and el["middle"] <= 0.0, el
    assert el["index"] > 0.0
    # The §15.5 contact window is non-empty and clears the table floor.
    win = row["contact_window"]
    assert win is not None and win["n_steps"] > 0
    assert win["table_min_m"] >= cfg.GATE_TABLE_MIN_M - 1e-12
    assert win["contact_target"] is True
    band_lo = -cfg.SUCCESS_MAX_PENETRATION_M
    band_hi = cfg.CONTACT_CAPABLE_MAX_GAP_M
    for name, g in win["gap_min_m"].items():
        assert g >= band_lo - 1e-9, (name, g)
    for name, g in win["gap_max_m"].items():
        assert g <= band_hi + 1e-9, (name, g)
    assert row["preflight"]["pass"], row["preflight"]["violations"]
    assert row["preflight"]["violations"] == []
    assert reduced_scan["screen_population_ids"] == \
        reduced_scan["ranked_ids"][:wrap3.R6_SCREEN_CANDIDATES]


def test_reduced_scan_is_deterministic(kin, reduced_scan):
    again = wrap3.scan_wrap3(kin, grid=((-10.0, 15.0),))
    assert again["ranked_ids"] == reduced_scan["ranked_ids"]
    a = reduced_scan["rows"][0]["candidate"]
    b = again["rows"][0]["candidate"]
    assert np.array_equal(np.asarray(a["q_arm"], float),
                          np.asarray(b["q_arm"], float))
    assert np.array_equal(np.asarray(a["q_hand_closed"], float),
                          np.asarray(b["q_hand_closed"], float))
    assert a["support_gaps_at_fraction_m"] == b["support_gaps_at_fraction_m"]
    assert a["support_gaps_at_squeeze_m"] == b["support_gaps_at_squeeze_m"]
    wa = reduced_scan["rows"][0]["contact_window"]
    wb = again["rows"][0]["contact_window"]
    assert wa["n_steps"] == wb["n_steps"]
    assert wa["table_min_m"] == wb["table_min_m"]


def test_frozen_r6_block(setup):
    assert setup["r6_contract_id"] == "EXP-20261202-PICKUP-003"
    meta = setup["r6_candidate_parameterization"]
    assert meta["family"] == "WRAP3"
    assert meta["gate_family_key"] == "WRAP"
    assert meta["arm_source_seed"] == "WRAPSEED-T05-DEEPEST"
    assert abs(meta["static_gap_target_m"] - 3e-4) < 1e-15
    assert [tuple(g) for g in meta["elevation_grid_deg"]] == \
        [tuple(g) for g in wrap3.R6_ELEVATION_GRID_DEG]
    assert meta["screen_candidates"] == 2
    assert meta["screen_budget_episodes"] == 6
    assert meta["ranked_ids"] == ["WRAP3-Eneg10x15-C100",
                                 "WRAP3-Eneg5x15-C100"]
    assert meta["screen_population"]["ids"] == \
        meta["ranked_ids"][:wrap3.R6_SCREEN_CANDIDATES]
    assert meta["verification"]["pass"], \
        [c for c in meta["verification"]["checks"] if not c["pass"]]
    # The solver module recorded at freeze time is the current file.
    solver = meta["solver_module"]
    got = hashlib.sha256(Path(solver["path"]).read_bytes()).hexdigest()
    assert got == solver["sha256"], "wrap3.py drifted since the R6 freeze"
    assert Path(solver["path"]).name == "wrap3.py"
    # Frozen hash table also covers wrap3.py with the same digest.
    assert setup["hashes"]["r6_solver_wrap3"]["sha256"] == solver["sha256"]


def test_frozen_candidate_geometry(setup, kin, reduced_scan):
    meta = setup["r6_candidate_parameterization"]
    pop = meta["screen_population"]["ids"]
    cands = setup["wrap3_candidates"]
    assert [c["id"] for c in cands] == pop
    q_arm, _qo, _qc = wrap3.seed_pose()
    for cand in cands:
        assert cand["family"] == "WRAP3"
        assert cand["static_feasible"], cand["static_failures"]
        assert cand["contact_capable"]
        assert cand["hand_mimic_closed"] is not None
        # Frozen seed policy: arm joints byte-identical to the seed.
        assert np.allclose(np.asarray(cand["q_arm"], float), q_arm,
                           atol=1e-12, rtol=0)
        # Non-support joints held at HAND_OPEN in the closed pose.
        qc = np.asarray(cand["q_hand_closed"], float)
        others = list(cfg.NON_SUPPORT_ACTIVE_IDX)
        assert np.allclose(qc[others], cfg.HAND_OPEN[others],
                           atol=1e-12, rtol=0)
        for name, g in cand["support_gaps_at_fraction_m"].items():
            assert cfg.GATE_SUPPORT_MIN_M <= g <= cfg.GATE_SUPPORT_MAX_M, \
                (cand["id"], name, g)
        for name, g in cand["support_gaps_at_squeeze_m"].items():
            assert cfg.OVERSHOOT_SUPPORT_MIN_M - 1e-9 <= g <= \
                cfg.GATE_SUPPORT_MAX_M, (cand["id"], name, g)
        assert cand["table_clearance_closed_m"] >= cfg.GATE_TABLE_MIN_M - 1e-12
        assert cand["joint_margin_closed_rad"] >= \
            cfg.GATE_JOINT_MARGIN_MIN_RAD - 1e-12
        # At least two supports at/below the equator (the redesign's goal).
        el = cand["elevations_achieved_deg"]
        assert sum(1 for v in el.values() if v <= 0.0) >= 2, (cand["id"], el)
        # Contacts surround the ball: the widest azimuth pair is > 140 deg.
        az = np.asarray(list(cand["contact_azimuth_deg"].values()), float)
        diffs = np.abs(az[:, None] - az[None, :])
        sep = float(np.max(np.minimum(diffs, 360.0 - diffs)))
        assert sep >= 140.0, (cand["id"], az)
    # The reduced scan (current code) reproduces the frozen top row numbers.
    frozen = cands[0]
    fresh = reduced_scan["rows"][0]["candidate"]
    for name in ("thumb", "index", "middle"):
        assert abs(fresh["support_gaps_at_fraction_m"][name]
                   - frozen["support_gaps_at_fraction_m"][name]) < 1e-8
        assert abs(fresh["support_gaps_at_squeeze_m"][name]
                   - frozen["support_gaps_at_squeeze_m"][name]) < 1e-8
        assert abs(fresh["elevations_achieved_deg"][name]
                   - frozen["elevations_achieved_deg"][name]) < 1e-6
        assert abs(fresh["contact_azimuth_deg"][name]
                   - frozen["contact_azimuth_deg"][name]) < 1e-6


def test_frozen_metrology_reference(setup):
    metro = setup["metrology_self_test"]
    assert metro["candidate"]["id"] == "GIM3-E40x30-C100"
    ref = metro["reference_mm"]
    assert abs(ref["thumb"] - 14.414) < 1e-12
    assert abs(ref["index"] - 2.327) < 1e-12
    assert abs(ref["middle"] - 3.914) < 1e-12
    assert abs(metro["tolerance_mm"] - 0.5) < 1e-12
