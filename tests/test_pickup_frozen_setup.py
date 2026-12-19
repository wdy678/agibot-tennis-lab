#!/usr/bin/env python3
"""A0 frozen-setup tests (contract §8.1.8).

Validates the artefacts of a completed A0 run against the current code and the
frozen cfg constants.  Point PICKUP_A0_RUN at a specific run directory, or the
newest ``artifacts/left_hand_pickup/*/frozen_setup.json`` is used.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "source" / "agibot_tennis_lab"))

from agibot_tennis_lab.mujoco_envs.tasks import left_hand_pickup_cfg as cfg
from agibot_tennis_lab.mujoco_envs.pickup import a0_freeze as frz

RUN_ROOT = REPO / "artifacts" / "left_hand_pickup"


def _run_dir():
    env = os.environ.get("PICKUP_A0_RUN")
    if env:
        return Path(env)
    found = sorted(RUN_ROOT.glob("*/frozen_setup.json"))
    if not found:
        pytest.skip("no A0 run under %s" % RUN_ROOT)
    return found[-1].parent


@pytest.fixture(scope="module")
def setup():
    path = _run_dir() / "frozen_setup.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_top_level_schema(setup):
    for key in ("contract_id", "run_id", "created_utc", "git_available",
                "hashes", "scene", "robot", "ball", "table", "actuators",
                "mimic_equalties", "candidate_parameterization",
                "closure_ranges", "candidates", "static_gates", "path_gates",
                "phase_timeouts_s", "success", "in_hand_region",
                "contact_pairs", "commands"):
        assert key in setup, key
    assert setup["contract_id"] == "EXP-20261130-PICKUP-001"
    assert setup["git_available"] is False
    assert setup["research_episodes_run"] == 0


def test_hashes_match_current_files(setup):
    bad = []
    for name, row in setup["hashes"].items():
        path = REPO / row["path"]
        if not path.exists():
            bad.append((name, "missing"))
            continue
        if frz.sha256_file(path) != row["sha256"]:
            bad.append((name, "changed"))
    assert not bad, bad


def test_scene_and_ball_facts(setup):
    sizes = setup["scene"]["sizes"]
    assert (sizes["nq"], sizes["nv"], sizes["nu"], sizes["neq"]) == (68, 65, 41, 7)
    assert abs(sizes["timestep_s"] - 0.00025) < 1e-12
    assert setup["scene"]["gravity_mps2"] == [0.0, 0.0, -9.81]
    weld = setup["scene"]["weld"]
    assert weld["body2"] == "pelvis_link"
    assert np.allclose(weld["relpose"][:3], [0.30, 0.0, 1.06839], atol=1e-6)
    assert np.allclose(weld["relpose"][3:], [1.0, 0.0, 0.0, 0.0], atol=1e-9)
    assert np.allclose(setup["robot"]["pelvis_pose"], [0.30, 0.0, 1.06839, 1, 0, 0, 0],
                       atol=1e-6)
    ball = setup["ball"]
    assert ball["body"] == "toss_ball"
    assert np.allclose(ball["qpos"], [0.68, 0.15, 0.78, 1, 0, 0, 0], atol=1e-12)
    assert abs(ball["radius_m"] - 0.02) < 1e-12
    assert abs(ball["mass_kg"] - 0.0027) < 1e-9
    assert np.allclose(ball["friction"], [0.7, 0.01, 0.0001], atol=1e-12)
    assert np.allclose(ball["parked_table_ball_qpos"], [10, 10, 0.5, 1, 0, 0, 0],
                       atol=1e-12)
    mixing = setup["contact_friction"]
    assert abs(mixing["hand_ball"][0] - 1.5) < 1e-12
    assert abs(mixing["ball_table"][0] - 0.7) < 1e-12


def test_actuators_and_mimic(setup):
    rows = setup["actuators"]
    assert len(rows) == 17
    assert [r["joint"] for r in rows if r["role"] == "arm"] == list(cfg.ARM_JOINTS)
    assert [r["joint"] for r in rows if r["role"] == "hand"] == list(cfg.HAND_ACTIVE_JOINTS)
    for row in rows:
        assert row["actuator"] is not None
        lo, hi = row["range_rad"]
        assert lo < hi
    mimic = setup["mimic_equalties"]
    assert [(m["joint"], m["source"]) for m in mimic] == \
        [(j, s) for j, s, _ in cfg.HAND_MIMIC]
    assert np.allclose([m["factor"] for m in mimic],
                       [k for _, _, k in cfg.HAND_MIMIC], atol=1e-12)


def test_tilt_rule_and_candidates(setup):
    par = setup["candidate_parameterization"]
    assert [float(t) for t in par["selected_tilts_deg"]] == \
        [float(t) for t in cfg.TILT_DEGREES]
    cands = setup["candidates"]
    assert len(cands) == 12
    assert len({c["id"] for c in cands}) == 12
    feasible = [c["id"] for c in cands if c["static_feasible"]]
    assert feasible == ["GIM-T30-C50", "GIM-T30-C75", "GIM-T30-C100",
                        "GIM-T40-C50", "GIM-T40-C75", "GIM-T40-C100"]
    capable = [c["id"] for c in cands
               if c["static_feasible"] and c["contact_capable"]]
    assert capable == ["GIM-T30-C100", "GIM-T40-C100"]
    assert par["contact_capable_rule"]["contact_capable_ids"] == capable
    assert abs(par["contact_capable_rule"]["max_abs_gap_m"]
               - cfg.CONTACT_CAPABLE_MAX_GAP_M) < 1e-12
    for c in cands:
        assert len(c["q_arm"]) == 7
        assert len(c["q_hand_open"]) == 10
        assert len(c["q_hand_closed"]) == 10
        assert len(c["hand_mimic_closed"]) == 6
        sq = c["support_gaps_at_squeeze_m"]
        assert set(sq) == set(c["support_gaps_at_fraction_m"])
        assert c["contact_capable"] == all(
            abs(g) <= cfg.CONTACT_CAPABLE_MAX_GAP_M for g in sq.values())
        if c["family"] == "GI":
            assert not c["static_feasible"]
            assert "force_closure" in c["static_failures"]


def test_closure_ranges_and_timing(setup):
    cr = setup["closure_ranges"]
    assert cr["commanded_alpha_grid"] == list(cfg.CLOSURE_FRACTIONS)
    assert cr["env_alpha_clip"] == [0.0, 1.0]
    assert abs(cr["teacher_overshoot_alpha"] - 1.05) < 1e-12
    timeouts = setup["phase_timeouts_s"]
    assert timeouts == {k: float(v) for k, v in cfg.PHASE_TIMEOUTS_S.items()}
    timing = setup["timing"]
    assert abs(timing["control_dt_s"] - 0.02) < 1e-12
    assert timing["max_episode_steps"] == 400


def test_success_and_in_hand_region(setup):
    success = setup["success"]
    assert abs(success["lift_height_m"] - 0.05) < 1e-12
    assert abs(success["hold_s"] - 0.5) < 1e-12
    assert abs(success["ball_palm_disp_m"] - 0.01) < 1e-12
    assert abs(success["ball_palm_vel_mps"] - 0.05) < 1e-12
    assert abs(success["max_penetration_m"] - 0.002) < 1e-12
    region = setup["in_hand_region"]
    assert region["frame"] == "L_palm"
    assert abs(region["radius_m"] - 0.025) < 1e-12
    assert np.allclose(region["center_m"], cfg.IN_HAND_CENTER_M, atol=1e-12)
    assert region["center_reference_candidate"] == "GIM-T30-C100"
