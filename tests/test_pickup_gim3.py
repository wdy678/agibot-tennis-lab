#!/usr/bin/env python3
"""GIM3 tests (contract §15): registered constants, solver determinism and the
pre-registered admissibility/ranking rule.

These are engineering tests, not research episodes.  They run a *reduced* grid
(single elevation pair) to keep the suite affordable; the full registered grid
is scanned by A0 v4 (``run_a0.py --revision R3``), whose recorded scan is
re-verified here when present.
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
from agibot_tennis_lab.mujoco_envs.pickup import gim3
from agibot_tennis_lab.mujoco_envs.pickup.grasp_candidates import (
    PickupKinematics, support_names_for)

RUN_ROOT = REPO / "artifacts" / "left_hand_pickup"


def _newest_setup_path():
    found = sorted(RUN_ROOT.glob("*/frozen_setup.json"))
    if not found:
        pytest.skip("no A0 run under %s" % RUN_ROOT)
    return found[-1]


def _a0v4_run_dir():
    """Newest A0 run that carries the R3 blocks AND its recorded scan.

    Later freezes (R4-R6) forward-carry ``r3_candidate_parameterization`` but
    do not write an R3 ``static_results.json``; selecting one of those made
    this replay fail with FileNotFoundError (R6 freeze 20261202-1011).
    """
    for path in reversed(sorted(RUN_ROOT.glob("*/frozen_setup.json"))):
        with open(path, encoding="utf-8") as f:
            setup = json.load(f)
        if "r3_candidate_parameterization" not in setup:
            continue
        results = path.parent / "static_results.json"
        if not results.exists():
            continue
        with open(results, encoding="utf-8") as f:
            if "r3_scan" in json.load(f):
                return path.parent
    return None


@pytest.fixture(scope="module")
def setup():
    with open(_newest_setup_path(), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def kin():
    return PickupKinematics()


@pytest.fixture(scope="module")
def base(setup):
    row = next(c for c in setup["candidates"] if c["id"] == "GIM-T30-C100")
    return row


@pytest.fixture(scope="module")
def reduced_scan(kin, base):
    return gim3.scan_gim3(kin, base, grid=((30.0, 30.0),))


def test_registered_constants_and_module_hash():
    assert gim3.R3_FAMILY == "GIM3"
    assert gim3.R3_ARM_SOURCE_CANDIDATE == "GIM-T30-C100"
    assert abs(gim3.R3_STATIC_GAP_TARGET_M - 3e-4) < 1e-15
    assert gim3.R3_ELEVATION_GRID_DEG == (
        (30.0, 30.0), (35.0, 30.0), (40.0, 30.0), (30.0, 35.0), (35.0, 35.0))
    assert gim3.R3_SCREEN_CANDIDATES == 2
    assert gim3.R3_BUDGET_EPISODES == 6
    assert gim3.GATE_FAMILY_KEY == "GIM"
    rule = gim3.R3_SELECTION_RULE
    for token in ("frozen static gates", "closure path", "contact window",
                  "worst static support gap ascending",
                  "required_mu_ratio ascending", "distinct elevation pairs"):
        assert token in rule, token
    rec = gim3.solver_module_record()
    got = hashlib.sha256(Path(rec["path"]).read_bytes()).hexdigest()
    assert got == rec["sha256"], "gim3.py drifted since it recorded itself"
    assert Path(rec["path"]).name == "gim3.py"
    # The frozen candidate module must keep raising on unknown families.
    with pytest.raises(ValueError, match="unknown grasp family"):
        support_names_for("GIM3")


def test_squeeze_pose_semantics():
    q17 = np.linspace(-0.2, 0.2, 17)
    sq = gim3.squeeze_pose(q17)
    sup = list(cfg.SUPPORT_ACTIVE_IDX)
    others = [i for i in range(10) if i not in sup]
    assert np.array_equal(sq[:7], q17[:7])
    assert np.array_equal(sq[7 + np.array(others)], q17[7 + np.array(others)])
    q_sup = cfg.HAND_OPEN[sup] + cfg.OVERSHOOT_FACTOR * (
        q17[7 + np.array(sup)] - cfg.HAND_OPEN[sup])
    assert np.allclose(sq[7 + np.array(sup)], q_sup, atol=1e-15)


def test_reduced_scan_row_is_admissible(reduced_scan):
    assert reduced_scan["family"] == "GIM3"
    assert reduced_scan["arm_source_candidate"] == "GIM-T30-C100"
    assert reduced_scan["elevation_grid_deg"] == [[30.0, 30.0]]
    assert [r["id"] for r in reduced_scan["rows"]] == ["GIM3-E30x30-C100"]
    row = reduced_scan["rows"][0]
    cand = row["candidate"]
    assert row["admissible"], row["reason_failures"]
    assert cand["static_feasible"]
    assert cand["contact_capable"]
    assert cand["family"] == "GIM3" and cand["closure_fraction"] == 1.0
    # Static gaps sit inside the frozen support band (deepened toward 0.3 mm).
    for name, g in cand["support_gaps_at_fraction_m"].items():
        assert cfg.GATE_SUPPORT_MIN_M <= g <= cfg.GATE_SUPPORT_MAX_M, (name, g)
    # The frozen 5 % squeeze lands just inside the overshoot floor.
    for name, g in cand["support_gaps_at_squeeze_m"].items():
        assert cfg.OVERSHOOT_SUPPORT_MIN_M - 1e-9 <= g, (name, g)
        assert g <= cfg.GATE_SUPPORT_MAX_M, (name, g)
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
    # The plan pre-flight passed and the v3 contact-window rule was enforced.
    assert row["preflight"]["pass"], row["preflight"]["violations"]
    assert row["preflight"]["violations"] == []
    assert [r["id"] for r in reduced_scan["rows"]] == \
        reduced_scan["ranked_ids"][:len(reduced_scan["rows"])]
    assert reduced_scan["screen_population_ids"] == \
        reduced_scan["ranked_ids"][:gim3.R3_SCREEN_CANDIDATES]


def test_reduced_scan_is_deterministic(kin, base, reduced_scan):
    again = gim3.scan_gim3(kin, base, grid=((30.0, 30.0),))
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


def test_wrap_additivity_compares_recorded_id_shape():
    """A0 v3 stores wrap_screen_population as {rule, ids: [str]}; the
    additivity comparator must consume exactly that shape (it once indexed
    each str as a candidate dict -- TypeError caught here)."""
    previous = {
        "wrap_tilt_scan": {"rows": [], "selected_tilts_deg": [5.0]},
        "wrap_candidate_table": [],
        "wrap_screen_population": {"rule": "...", "ids": ["WRAP-T05-C100"]},
    }
    wrap_scan = {"rows": [], "selected_tilts_deg": [5.0]}
    wrap_pop = [{"id": "WRAP-T05-C100"}]
    out = gim3.verify_wrap_additivity(wrap_scan, [], wrap_pop, previous)
    assert out["pass"], [c for c in out["checks"] if not c["pass"]]
    bad = gim3.verify_wrap_additivity(wrap_scan, [], [{"id": "WRAP-T10-C100"}],
                                      previous)
    assert not bad["pass"]


def test_a0v4_full_scan_reproduces_here(kin):
    """When A0 v4 exists, replay its recorded full-grid scan and selection."""
    run = _a0v4_run_dir()
    if run is None:
        pytest.skip("A0 v4 (r3 blocks) not frozen yet")
    with open(run / "frozen_setup.json", encoding="utf-8") as f:
        setup = json.load(f)
    with open(run / "static_results.json", encoding="utf-8") as f:
        results = json.load(f)
    scan = results["r3_scan"]
    meta = setup["r3_candidate_parameterization"]
    assert scan["gap_target_m"] == meta["static_gap_target_m"]
    assert [tuple(g) for g in scan["elevation_grid_deg"]] == \
        [tuple(g) for g in gim3.R3_ELEVATION_GRID_DEG]
    verif = gim3.verify_r3_selection(
        kin, scan, setup["r3_candidates"], meta["screen_population"]["ids"])
    bad = [c for c in verif["checks"] if not c["pass"]]
    assert verif["pass"], bad
    # The frozen population is the top-ranked admissible rows, and every row
    # with a module record matches the solver hash frozen with it.
    assert meta["screen_population"]["ids"] == scan["screen_population_ids"]
    assert meta["ranked_ids"] == scan["ranked_ids"]
    for row in scan["rows"]:
        frozen = next(c for c in setup["r3_candidates"]
                      if c["id"] == row["id"])
        assert np.array_equal(np.asarray(frozen["q_hand_closed"], float),
                              np.asarray(row["candidate"]["q_hand_closed"],
                                         float))
