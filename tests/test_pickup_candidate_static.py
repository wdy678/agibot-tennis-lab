#!/usr/bin/env python3
"""A0 static candidate re-verification (contract §8.1.5/8.1.4).

Independently re-applies every frozen candidate pose from frozen_setup.json in
a fresh model and re-derives the support gaps, the force-closure LP, the
closure-path gates and the joint margins.  No IK is re-run; this test checks
that the recorded static numbers are reproducible from the frozen poses.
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
from agibot_tennis_lab.mujoco_envs.pickup.grasp_candidates import PickupKinematics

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
    with open(_run_dir() / "frozen_setup.json", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def kin():
    return PickupKinematics()


def _commanded_hand(c):
    return (np.array(c["q_hand_open"])
            + c["closure_fraction"]
            * (np.array(c["q_hand_closed"]) - np.array(c["q_hand_open"])))


def _squeeze_hand(c):
    q_open = np.array(c["q_hand_open"], dtype=float)
    q_closed = np.array(c["q_hand_closed"], dtype=float)
    frac = float(c["closure_fraction"])
    q = q_open + frac * (q_closed - q_open)
    sup = list(cfg.SUPPORT_ACTIVE_IDX)
    q[sup] = q_open[sup] + cfg.OVERSHOOT_FACTOR * frac * (q_closed[sup] - q_open[sup])
    return q


def test_support_gaps_reproduce(setup, kin):
    for c in setup["candidates"]:
        kin.apply(np.concatenate([c["q_arm"], _commanded_hand(c)]))
        for name, recorded in c["support_gaps_at_fraction_m"].items():
            got = kin.surf(kin.support_geoms[name])[0]
            assert abs(got - recorded) < 1e-7, (c["id"], name, got, recorded)


def test_squeeze_gaps_and_contact_capable_reproduce(setup, kin):
    for c in setup["candidates"]:
        kin.apply(np.concatenate([c["q_arm"], _squeeze_hand(c)]))
        gaps = {name: kin.surf(kin.support_geoms[name])[0]
                for name in c["support_gaps_at_squeeze_m"]}
        for name, recorded in c["support_gaps_at_squeeze_m"].items():
            assert abs(gaps[name] - recorded) < 1e-7, (c["id"], name)
        assert c["contact_capable"] == all(
            abs(g) <= cfg.CONTACT_CAPABLE_MAX_GAP_M for g in gaps.values()), c["id"]
    by_id = {c["id"]: c for c in setup["candidates"]}
    assert by_id["GIM-T30-C100"]["contact_capable"]
    assert by_id["GIM-T40-C100"]["contact_capable"]
    for cid in ("GIM-T30-C50", "GIM-T30-C75", "GIM-T40-C50", "GIM-T40-C75"):
        assert not by_id[cid]["contact_capable"], cid


def test_force_closure_flags_reproduce(setup, kin):
    for c in setup["candidates"]:
        # Force closure is a property of the full-closure pose.
        q17 = np.concatenate([c["q_arm"], c["q_hand_closed"]])
        kin.apply(q17)
        names = ["thumb", "index"] + (["middle"] if c["family"] == "GIM" else [])
        contacts = []
        for n in names:
            _, p, u = kin.surf(kin.support_geoms[n])
            contacts.append((p, u))
        fc = kin.force_closure(contacts)
        assert fc == c["force_closure"]["feasible"], c["id"]
        if fc:
            ratio = kin.required_mu_ratio(contacts)
            recorded = c["force_closure"]["required_mu_ratio"]
            assert ratio is not None
            assert abs(ratio - recorded) < 2e-3, (c["id"], ratio, recorded)
        else:
            assert c["force_closure"]["required_mu_ratio"] is None, c["id"]


def test_closure_path_gates_for_feasible(setup, kin):
    by_id = {c["id"]: c for c in setup["candidates"]}
    for cid in ("GIM-T30-C50", "GIM-T30-C75", "GIM-T30-C100",
                "GIM-T40-C50", "GIM-T40-C75", "GIM-T40-C100"):
        c = by_id[cid]
        q17 = np.concatenate([c["q_arm"], c["q_hand_closed"]])
        path = kin.closure_path(q17, c["family"])
        assert path["pass"], (cid, path["failures"])
        for s in path["samples"]:
            assert s["min_hand_ball_m"] >= cfg.PATH_PENETRATION_MIN_M - 1e-12, cid
            assert s["table_clearance_m"] >= cfg.PATH_TABLE_MIN_M - 1e-12, cid


def test_joint_margins(setup, kin):
    for c in setup["candidates"]:
        q17 = np.concatenate([c["q_arm"], c["q_hand_closed"]])
        margin = kin.joint_margin(q17)[0]
        assert margin >= cfg.GATE_JOINT_MARGIN_MIN_RAD - 1e-12, c["id"]


def test_gi_rows_penetrate_path(setup, kin):
    """GI closure paths pass the non-support middle finger through the ball."""
    by_id = {c["id"]: c for c in setup["candidates"]}
    c = by_id["GI-T30-C100"]
    q17 = np.concatenate([c["q_arm"], c["q_hand_closed"]])
    path = kin.closure_path(q17, "GI")
    assert not path["pass"]
    assert "no_penetration" in path["failures"]


def test_first_feasible_is_lowest_alpha(setup):
    cands = setup["candidates"]
    feasible = [c for c in cands if c["static_feasible"]]
    assert feasible
    assert feasible[0]["id"] == "GIM-T30-C50"
    assert feasible[0]["closure_fraction"] == min(
        c["closure_fraction"] for c in feasible
        if c["family"] == "GIM" and c["tilt_deg"] == 30.0)


if __name__ == "__main__":
    print("run with pytest; requires a completed A0 run")
