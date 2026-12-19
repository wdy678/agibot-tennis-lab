#!/usr/bin/env python3
"""Teacher / replay tests (contract §8.2, §13 and §14.11 revision R2b).

These are engineering tests, not research episodes: they validate plan timing,
the deterministic lift IK, negative-control plans, source-audit coverage and the
real record schema on one candidate rollout.

Revision R2b additionally locks the *approach* fix: teacher v2's commanded
joint-space sweep is rebuilt bit-for-bit (so the recorded R1/R2 runs stay
reproducible) and is shown, statically, to drive the open hand through the
ball; teacher v3's Cartesian descent passes the same pre-flight; a plan that
fails the pre-flight cannot be executed.  Finally it locks the R2 geometry
requirement the user asked for: the wrap candidate contacts the *lower*
hemisphere, not the cap.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "source" / "agibot_tennis_lab"))

from agibot_tennis_lab.mujoco_envs.tasks import left_hand_pickup_cfg as cfg
from agibot_tennis_lab.mujoco_envs.tasks.left_hand_pickup import (
    LeftHandPickupEnv)
from agibot_tennis_lab.mujoco_envs.pickup import audit, criteria, teacher
from agibot_tennis_lab.mujoco_envs.pickup.grasp_candidates import (
    PickupKinematics, first_statically_feasible)

RUN_ROOT = REPO / "artifacts" / "left_hand_pickup"
V2 = teacher.TEACHER_VERSIONS["v2"]
V3 = teacher.TEACHER_VERSIONS["v3"]
V4 = teacher.TEACHER_VERSIONS["v4"]


def _frozen_setup(*require):
    """Newest frozen setup under the run root that holds all ``require`` tables.

    A0 v4 (R3) stores only the GIM table plus ``r3_candidates``; the WRAP rows
    live in the A0 v3 setup, which stays frozen (the v2/v3/v4 additivity
    regression proved the GIM table field-identical across freezes).
    """
    for path in sorted(RUN_ROOT.glob("*/frozen_setup.json"), reverse=True):
        with open(path, encoding="utf-8") as f:
            setup = json.load(f)
        if all(setup.get(key) for key in require):
            return setup
    pytest.skip("no A0 run with %s under %s" % (require, RUN_ROOT))


def _wrap_setup():
    return _frozen_setup("wrap_candidates")


def _row(setup, cid):
    for key in ("candidates", "wrap_candidates", "r3_candidates"):
        for row in setup.get(key, []):
            if row["id"] == cid:
                return row
    raise KeyError(cid)


def _arms(plan):
    return np.asarray([s["arm"] for s in plan["steps"]], dtype=float)


def _alphas(plan):
    return np.asarray([s["alpha"] for s in plan["steps"]], dtype=float)


@pytest.fixture(scope="module")
def candidate():
    row = first_statically_feasible(_frozen_setup()["candidates"])
    assert row is not None
    assert row["id"] == "GIM-T30-C50"
    return row


@pytest.fixture(scope="module")
def kin():
    return PickupKinematics()


@pytest.fixture(scope="module")
def plans(candidate, kin):
    return {mode: teacher.build_plan(candidate, mode=mode, kin=kin)
            for mode in teacher.MODES}


def test_plan_timing_and_phases(plans):
    plan = plans["candidate"]
    a, c, s, l, h = teacher.timing_for(V3)
    assert (a, c, s, l, h) == (100, 30, 15, 40, 50)
    assert plan["timing"] == {"approach": a, "closure": c, "squeeze": s,
                              "lift": l, "hold": h}
    assert plan["n_steps"] == teacher.TEACHER_STEPS == a + c + s + l + h == 235
    assert plan["phase_steps"] == {"approach": a + c, "contact": s,
                                   "lift": l, "hold": h}
    phases = [s_["phase"] for s_ in plan["steps"]]
    assert phases.count("approach") == a + c
    assert phases.count("contact") == s
    assert phases.count("lift") == l
    assert phases.count("hold") == h
    rank = [criteria.PHASES.index(p) for p in phases]
    assert all(b >= a_ for a_, b in zip(rank, rank[1:]))
    total_s = (a + c + s + l + h) * cfg.CONTROL_DT
    assert total_s <= cfg.EPISODE_LENGTH_S
    assert h * cfg.CONTROL_DT >= cfg.SUCCESS_HOLD_TIME_S
    # R2b: the approach may use the whole registered approach timeout, no more.
    assert a * cfg.CONTROL_DT <= cfg.PHASE_TIMEOUTS_S["approach"] + 1e-12
    assert (c + s) * cfg.CONTROL_DT <= (cfg.PHASE_TIMEOUTS_S["closure"]
                                        + cfg.PHASE_TIMEOUTS_S["squeeze"] + 1e-12)
    assert l * cfg.CONTROL_DT <= cfg.PHASE_TIMEOUTS_S["lift"] + 1e-12



def test_plan_alpha_and_closure(candidate, plans):
    c = float(candidate["closure_fraction"])
    plan = plans["candidate"]
    alphas = np.array([s["alpha"] for s in plan["steps"]])
    assert alphas.min() == 0.0
    assert abs(alphas.max() - c) < 1e-12
    assert np.all(np.diff(alphas) >= -1e-12)
    assert abs(plan["effective_closure_final"] - cfg.OVERSHOOT_FACTOR * c) < 1e-12
    assert abs(plan["effective_closure_final_non_support"] - c) < 1e-12

    q_full = np.asarray(candidate["q_hand_closed"], dtype=float)
    q_env = np.asarray(plan["q_env_closed"], dtype=float)
    open_ = cfg.HAND_OPEN
    support = list(teacher.SUPPORT_ACTIVE_IDX)
    nonsup = list(teacher.NON_SUPPORT_ACTIVE_IDX)
    assert np.allclose(
        q_env[support],
        open_[support] + cfg.OVERSHOOT_FACTOR * (q_full[support] - open_[support]),
        atol=1e-12)
    assert np.allclose(q_env[nonsup], q_full[nonsup], atol=1e-12)

    # The *composed* command pose must reach the frozen amplitudes: support
    # 1.05 c after the squeeze, non-support c.  Teacher v1 squared this for
    # c < 1 (support reached 1.05 c^2); this test locks the fix.
    final = open_ + c * (q_env - open_)
    assert np.allclose(
        final[support],
        open_[support] + cfg.OVERSHOOT_FACTOR * c
        * (q_full[support] - open_[support]), atol=1e-12)
    assert np.allclose(
        final[nonsup],
        open_[nonsup] + c * (q_full[nonsup] - open_[nonsup]), atol=1e-12)

    # End of the closure phase reaches exactly c on the support joints.
    idx = teacher.APPROACH_STEPS + teacher.CLOSURE_STEPS - 1
    alpha_ce = plan["steps"][idx]["alpha"]
    ce = open_ + alpha_ce * (q_env - open_)
    assert np.allclose(
        ce[support],
        open_[support] + c * (q_full[support] - open_[support]), atol=1e-12)


def test_all_feasible_plans_build_and_fit_joint_ranges(kin):
    setup = _frozen_setup()
    feasible = [c for c in setup["candidates"] if c["static_feasible"]]
    assert {c["id"] for c in feasible} == {
        "GIM-T30-C50", "GIM-T30-C75", "GIM-T30-C100",
        "GIM-T40-C50", "GIM-T40-C75", "GIM-T40-C100"}
    lo, hi = kin.jrange[7:, 0], kin.jrange[7:, 1]
    for cand in feasible:
        plan = teacher.build_plan(cand, mode="candidate", kin=kin)
        c = float(cand["closure_fraction"])
        q_env = np.asarray(plan["q_env_closed"], dtype=float)
        final = cfg.HAND_OPEN + c * (q_env - cfg.HAND_OPEN)
        assert np.all(final >= lo - 1e-9), (cand["id"], "below range")
        assert np.all(final <= hi + 1e-9), (cand["id"], "above range")
        check = plan["lift_check"]
        assert check["joint_margin_rad"] >= cfg.GATE_JOINT_MARGIN_MIN_RAD


def test_c100_squeeze_pose_is_contact_capable(kin):
    setup = _frozen_setup()
    for cid in ("GIM-T30-C100", "GIM-T40-C100"):
        cand = next(c for c in setup["candidates"] if c["id"] == cid)
        plan = teacher.build_plan(cand, mode="candidate", kin=kin)
        c = float(cand["closure_fraction"])
        final = cfg.HAND_OPEN + c * (
            np.asarray(plan["q_env_closed"], dtype=float) - cfg.HAND_OPEN)
        kin.apply(np.concatenate([np.asarray(cand["q_arm"]), final]))
        gaps = {n: kin.surf(kin.support_geoms[n])[0]
                for n in ("thumb", "index", "middle")}
        for name, gap in gaps.items():
            assert -0.002 <= gap <= 0.002, (cid, name, gap)


def test_control_plans(plans):
    c0 = plans["C0_open_hand"]
    assert all(s["alpha"] == 0.0 for s in c0["steps"])
    assert c0["effective_closure_final"] == 0.0
    c1 = plans["C1_no_lift"]
    assert c1["lift_height_m"] == 0.0
    assert np.allclose(np.asarray(c1["q_lift"]), np.asarray(c1["q_arm"]))
    tail = np.asarray([s["arm"] for s in c1["steps"][teacher.APPROACH_STEPS:]])
    assert np.allclose(tail, np.asarray(c1["q_arm"]), atol=1e-12)


def test_lift_ik_check(plans):
    check = plans["candidate"]["lift_check"]
    assert abs(check["dz_achieved_m"] - teacher.LIFT_HEIGHT_M) < 1e-6
    assert check["xy_drift_m"] < 1e-6
    assert check["rot_error_deg"] < 1e-3
    assert check["joint_margin_rad"] >= cfg.GATE_JOINT_MARGIN_MIN_RAD
    assert check["hand_joint_margin_rad"] >= -1e-9
    assert check["table_clearance_m"] >= cfg.GATE_TABLE_MIN_M


def test_plan_deterministic(candidate, kin, plans):
    again = teacher.build_plan(candidate, mode="candidate", kin=kin)
    assert again["steps"] == plans["candidate"]["steps"]
    assert np.allclose(np.asarray(again["q_lift"]),
                       np.asarray(plans["candidate"]["q_lift"]), atol=0.0)


def test_source_audit_covers_teacher_and_replay():
    result = audit.audit_sources()
    names = {Path(f).name for f in result["files"]}
    assert {"teacher.py", "replay.py"} <= names
    assert result["ok"]
    assert result["writes"], "expected the env reset writes to be scanned"


def test_candidate_rollout_record_schema(candidate, plans):
    env = LeftHandPickupEnv()
    record, diag = teacher.run_plan(env, plans["candidate"])
    n = len(record["time_s"])
    assert n == teacher.TEACHER_STEPS + 1
    for key in teacher.RECORD_KEYS:
        assert len(record[key]) == n, key
    # R3 (§15.4): achieved finger joints are recorded as 10-D / 6-D columns.
    assert np.asarray(record["hand_q_achieved"]).shape == (n, 10)
    assert np.asarray(record["hand_mimic_q_achieved"]).shape == (n, 6)
    assert np.all(np.isfinite(np.asarray(record["hand_q_achieved"], float)))
    assert np.all(np.diff(record["time_s"]) > 0)
    assert np.allclose(diag["ball_center"][0], cfg.BALL_NOMINAL, atol=1e-12)
    assert diag["ball_center"].shape == (n, 3)
    verdict = criteria.evaluate_episode(record)
    # Frozen C=0.50 squeezes to 52.5 % support closure, still 2.1-2.5 cm
    # short of the ball; this rollout must be a negative sample, not a
    # pipeline error.
    assert not verdict["passed"]
    assert "no_contact_event" in verdict["reasons"]


# ── Revision R2b: approach geometry, pre-flight, lower-hemisphere wrap ───────

def _support_elevations(kin, q17):
    """Contact elevation (deg) of the three support fingers, frozen definition."""
    kin.apply(np.asarray(q17, dtype=float))
    return {n: float(np.degrees(np.arcsin(np.clip(kin.surf(g)[2][2], -1.0, 1.0))))
            for n, g in kin.support_geoms.items()}


def _squeeze_pose(plan, candidate):
    c = float(candidate["closure_fraction"])
    q_env = np.asarray(plan["q_env_closed"], dtype=float)
    return cfg.HAND_OPEN + c * (q_env - cfg.HAND_OPEN)


def test_planner_constants_stay_out_of_the_frozen_cfg():
    """The screen hard-gates on the cfg hash; R2b must not touch that file."""
    import hashlib
    path = (REPO / "source" / "agibot_tennis_lab" / "agibot_tennis_lab"
            / "mujoco_envs" / "tasks" / "left_hand_pickup_cfg.py")
    assert "TEACHER_" not in path.read_text(encoding="utf-8")
    row = _frozen_setup()["hashes"]["cfg"]
    got = hashlib.sha256((REPO / row["path"]).read_bytes()).hexdigest()
    assert got == row["sha256"], "left_hand_pickup_cfg.py drifted since A0"


def test_version_registry_and_timing_lookup(kin):
    assert teacher.APPROACH_MODE_BY_VERSION[V2] == "joint"
    assert teacher.APPROACH_MODE_BY_VERSION[V3] == "cartesian_descent"
    assert teacher.timing_for(V2) == (50, 30, 15, 40, 50)
    assert teacher.timing_for(V3) == (100, 30, 15, 40, 50)
    with pytest.raises(ValueError, match="unknown teacher version"):
        teacher.timing_for("pickup-teacher-v9-19700101")
    setup = _wrap_setup()
    with pytest.raises(ValueError, match="unknown teacher version"):
        teacher.build_plan(_row(setup, "WRAP-T05-C100"), kin=kin,
                           teacher_version="pickup-teacher-v9-19700101")


def test_v2_commanded_sequence_is_still_reproducible(kin):
    """v2 must keep rebuilding the executed R2 screen commands exactly."""
    run = RUN_ROOT / "20261201-1144_screen-pickup-r2"
    plan_file = run / "teacher_plan.json"
    if not plan_file.is_file():
        pytest.skip("R2 screen artifacts absent")
    setup = _wrap_setup()
    recorded = json.loads(plan_file.read_text(encoding="utf-8"))
    old = recorded["plans"]["WRAP-T05-C100"]
    assert recorded["teacher_version"] == V2
    assert recorded["timing_steps"] == dict(
        zip(("approach", "closure", "squeeze", "lift", "hold"),
            teacher.timing_for(V2)))
    plan = teacher.build_plan(_row(setup, "WRAP-T05-C100"), mode="candidate",

                              kin=kin, teacher_version=V2,
                              enforce_preflight=False)
    assert np.array_equal(_arms(plan),
                          np.asarray([s["arm"] for s in old["steps"]], float))
    assert np.array_equal(_alphas(plan),
                          np.asarray([s["alpha"] for s in old["steps"]], float))
    assert ([s["phase"] for s in plan["steps"]]
            == [s["phase"] for s in old["steps"]])
    assert np.array_equal(np.asarray(plan["q_env_closed"], float),
                          np.asarray(old["q_env_closed"], float))
    assert np.array_equal(np.asarray(plan["q_arm"], float),
                          np.asarray(old["q_arm"], float))
    # Only reporting metadata was added; nothing executable changed, and nothing
    # was dropped (the R2 digest therefore differs, the commands do not).
    # R3 (§15.5) added one more metadata field, ``contact_target``.
    assert set(old) - set(plan) == set()
    assert set(plan) - set(old) == {"approach", "preflight", "timing",
                                    "contact_target"}


def test_v2_commanded_approach_fails_the_preflight(kin):
    """Locks the R2 root cause: the *commanded* v2 path hits the ball open."""
    setup = _wrap_setup()
    plan = teacher.build_plan(_row(setup, "WRAP-T05-C100"), mode="candidate",
                              kin=kin, teacher_version=V2,
                              enforce_preflight=False)
    pf = plan["preflight"]
    assert pf["pass"] is False
    text = " ".join(pf["violations"])
    assert "enters the resting ball" in text
    assert "table clearance" in text
    pre = pf["states"]["pre"]
    assert pre["ball_gap_m"] <= -0.015, pre
    assert pre["table_clearance_m"] < teacher.PREFLIGHT_TABLE_MIN_M, pre
    assert "pre" in pf["violations"][0] or "pre" in pf["violations"][1]


def test_v2_preflight_raises_and_run_plan_refuses_without_stepping(kin):
    setup = _wrap_setup()
    plan = teacher.build_plan(_row(setup, "WRAP-T05-C100"), mode="candidate",
                              kin=kin, teacher_version=V2,
                              enforce_preflight=False)
    with pytest.raises(RuntimeError, match="pre-flight failed"):
        teacher.verify_plan_path(kin, plan)
    with pytest.raises(RuntimeError, match="pre-flight failed"):
        teacher.build_plan(_row(setup, "WRAP-T05-C100"), mode="candidate",
                           kin=kin, teacher_version=V2)
    env = LeftHandPickupEnv()
    env.reset(ball_offset_xy=(0.0, 0.0))
    t0, ball0 = float(env.data.time), np.array(env.data.qpos[env.ball_qadr])
    with pytest.raises(RuntimeError, match="refusing to run"):
        teacher.run_plan(env, plan, reset_kwargs={"ball_offset_xy": (0.0, 0.0)})
    assert float(env.data.time) == t0, "refusal must happen before stepping"
    assert np.allclose(np.asarray(env.data.qpos[env.ball_qadr]), ball0)


def test_v3_approach_geometry(kin):
    setup = _wrap_setup()
    row = _row(setup, "WRAP-T05-C100")
    plan = teacher.build_plan(row, mode="candidate", kin=kin)
    meta = plan["approach"]
    a = teacher.timing_for(V3)[0]
    assert meta["mode"] == "cartesian_descent"
    assert sum(meta["legs"].values()) == a
    assert tuple(meta["legs"].values()) == tuple(teacher.APPROACH_LEGS)
    assert meta["standoff_m"] == teacher.DESCENT_M
    assert meta["axis"] == [float(x) for x in teacher.DESCENT_AXIS]
    pg = np.asarray(meta["palm_grasp_m"], float)
    pp = np.asarray(meta["palm_standoff_m"], float)
    assert np.allclose(pp - pg, meta["standoff_m"] * np.asarray(meta["axis"],
                                                               float))
    # The approach must land exactly on the frozen grasp arm pose, and the
    # standoff chain must stay inside the IK tolerance the module declares.
    assert np.array_equal(_arms(plan)[a - 1], np.asarray(row["q_arm"], float))
    assert meta["descent_ik_worst_pos_err_m"] <= teacher.IK_POS_TOL_M
    assert meta["descent_ik_worst_rot_err_deg"] <= teacher.IK_ROT_TOL_DEG
    # Rate budget: v3 may not command the arm faster than the plan whose clean
    # steps were already shown to track to <=0.128 rad.
    v2 = teacher.build_plan(row, mode="candidate", kin=kin,
                            teacher_version=V2, enforce_preflight=False)
    assert (meta["command_rate_peak_rad_per_step"]
            <= v2["approach"]["command_rate_peak_rad_per_step"])


def test_v3_preflight_passes_for_every_feasible_row_and_mode(kin):
    setup = _frozen_setup()
    rows = [c for c in setup["candidates"] if c["static_feasible"]]
    assert len(rows) >= 6
    for row in rows:
        for mode in teacher.MODES:
            plan = teacher.build_plan(row, mode=mode, kin=kin)
            assert plan["preflight"]["pass"], (row["id"], mode,
                                               plan["preflight"]["violations"])
            assert plan["preflight"]["violations"] == []


def test_r3_window_rule_records_the_wrap_window(kin):
    """R3 §15.5: the window rule measures command geometry, nothing more.

    The R2b wrap plan *does* command a non-empty contact window and its window
    clears the frozen 5 mm floor (its worst table step, 3.2 mm, lies outside
    the window, at early closure steps).  The R2b closed-loop grazing was
    tracking error, which is exactly what the §15.4 achieved-finger columns
    are for -- the window rule must not pretend to catch it.
    """
    setup = _wrap_setup()
    row = _row(setup, "WRAP-T05-C100")
    assert row["contact_capable"] is True
    plan = teacher.build_plan(row, mode="candidate", kin=kin,
                              enforce_preflight=False)
    pf = plan["preflight"]
    win = pf["contact_window"]
    assert plan["contact_target"] is True
    assert win["contact_target"] is True
    assert win["n_steps"] > 0
    assert cfg.GATE_TABLE_MIN_M <= win["table_min_m"] < 0.010
    assert pf["pass"] is True  # command geometry is clean; dynamics were not
    # Controls stay buildable: C0 commands no closure at all.
    c0 = teacher.build_plan(row, mode="C0_open_hand", kin=kin)
    assert c0["preflight"]["contact_window"]["contact_target"] is False
    assert c0["preflight"]["pass"] is True


def test_r3_window_rule_rejects_a_contact_target_that_never_closes(kin):
    """Mechanical test of the rule: a contact target with an empty window."""
    setup = _frozen_setup()
    row = dict(_row(setup, "GIM-T30-C50"))
    assert row["contact_capable"] is False
    row["contact_capable"] = True          # declared a contact target ...
    row["contact_target_note"] = "test copy; C50 cannot reach the ball"
    plan = teacher.build_plan(row, mode="candidate", kin=kin,
                              enforce_preflight=False)
    win = plan["preflight"]["contact_window"]
    assert win["n_steps"] == 0             # ... but never closes the window
    assert plan["preflight"]["pass"] is False
    assert any("contact window" in v for v in plan["preflight"]["violations"])
    with pytest.raises(RuntimeError, match="pre-flight failed"):
        teacher.build_plan(row, mode="candidate", kin=kin)


def test_r3_window_rule_passes_the_top_cap_target(kin):
    """The frozen C100 top-cap plan has a clean, wide contact window."""
    setup = _frozen_setup()
    row = _row(setup, "GIM-T30-C100")
    plan = teacher.build_plan(row, mode="candidate", kin=kin)
    win = plan["preflight"]["contact_window"]
    assert win["contact_target"] is True
    assert win["n_steps"] > 0
    assert win["table_min_m"] >= cfg.GATE_TABLE_MIN_M
    # Deliberately under-closed C50 is not a contact target: no window demand.
    c50 = _row(setup, "GIM-T30-C50")
    p50 = teacher.build_plan(c50, mode="candidate", kin=kin)
    assert p50["preflight"]["contact_window"]["contact_target"] is False


def _command_pose(candidate, fraction=None):
    """Hand joints at a closure fraction of the candidate's *own* closed pose."""
    c = float(candidate["closure_fraction"]) if fraction is None else fraction
    q_closed = np.asarray(candidate["q_hand_closed"], dtype=float)
    return cfg.HAND_OPEN + c * (q_closed - cfg.HAND_OPEN)


def _worst_support_gap(kin, plan, alpha):
    """Model worst support-finger gap at one commanded alpha (17-DOF kin)."""
    q = np.concatenate(
        [np.asarray(plan["q_arm"], dtype=float),
         cfg.HAND_OPEN + float(alpha) * (np.asarray(plan["q_env_closed"],
                                                      dtype=float)
                                         - cfg.HAND_OPEN)])
    kin.apply(q)
    return min(kin.surf(kin.support_geoms[n])[0]
               for n in ("thumb", "index", "middle"))


def test_v4_registry_and_timing(kin):
    """R4 §16.3: the slow-capture teacher is registered, v2/v3 stay intact."""
    assert teacher.APPROACH_MODE_BY_VERSION[V4] == "cartesian_descent"
    assert teacher.timing_for(V4) == (100, 45, 45, 40, 50)
    assert teacher.timing_for(V3) == (100, 30, 15, 40, 50)   # unchanged
    setup = _frozen_setup("r3_candidates")
    row = _row(setup, "GIM3-E40x30-C100")
    v4 = teacher.build_plan(row, mode="candidate", kin=kin,
                            teacher_version=V4)
    assert v4["n_steps"] == 280
    assert v4["phase_steps"] == {"approach": 145, "contact": 45,
                                 "lift": 40, "hold": 50}
    assert "preclose" in v4
    # v2/v3 plans keep their exact dictionaries (no preclose key added).
    v3 = teacher.build_plan(row, mode="candidate", kin=kin,
                            teacher_version=V3)
    assert "preclose" not in v3
    assert v3["n_steps"] == 235


def test_v4_dwell_and_creep_shape(kin):
    """Quintic to alpha_pre, 15-step dwell at the 9 mm floor, linear creep."""
    setup = _frozen_setup("r3_candidates")
    for cid in ("GIM3-E40x30-C100", "GIM3-E35x30-C100"):
        row = _row(setup, cid)
        plan = teacher.build_plan(row, mode="candidate", kin=kin,
                                  teacher_version=V4)
        pre = plan["preclose"]
        a_pre = pre["alpha"]
        c = float(plan["closure_fraction"])
        assert 0.0 < a_pre < c
        assert pre["gap_floor_m"] == teacher.R4_PRECLOSE_GAP_M
        assert pre["dwell_steps"] == teacher.R4_DWELL_STEPS == 15
        assert pre["creep_steps"] == teacher.R4_CREEP_STEPS == 45

        alphas = _alphas(plan)
        closure = alphas[100:130]          # 30-step quintic 0 -> alpha_pre
        dwell = alphas[130:145]            # 15-step hold at alpha_pre
        creep = alphas[145:190]            # 45-step linear alpha_pre -> c
        assert closure[0] > 0.0 and closure[-1] == a_pre
        assert np.all(np.diff(closure) >= 0.0)
        assert np.all(dwell == a_pre)
        assert abs(creep[-1] - c) < 1e-12
        rates = np.diff(creep)
        assert np.all(rates > 0.0)
        assert np.max(rates) - np.min(rates) < 1e-12   # exactly constant
        assert np.all(np.diff(alphas) >= -1e-12)

        # The dwell sits exactly on the registered model gap floor ...
        g_pre = _worst_support_gap(kin, plan, a_pre)
        assert abs(g_pre - teacher.R4_PRECLOSE_GAP_M) < 2e-5
        # ... reached from above: the closure never comes closer than the floor.
        closure_gaps = [_worst_support_gap(kin, plan, al) for al in closure]
        assert min(closure_gaps) >= teacher.R4_PRECLOSE_GAP_M - 2e-5
        # The creep advances ~0.23 mm/step on average -- an order below the
        # R3 physical contact speed (~2.7 mm/step, R3 report §11.1).  Geometry
        # makes the first creep steps slightly faster (~0.44 mm/step peak).
        creep_gaps = [_worst_support_gap(kin, plan, al) for al in creep]
        steps_mm = -np.diff([g_pre] + creep_gaps) * 1e3
        assert 0.18 <= steps_mm.mean() <= 0.28, steps_mm.mean()
        assert steps_mm.max() <= 0.50, steps_mm.max()


def test_v4_preflight_passes_and_window(kin):
    """Both R4 candidates certify: clean path, non-empty window above 5 mm."""
    setup = _frozen_setup("r3_candidates")
    for cid in ("GIM3-E40x30-C100", "GIM3-E35x30-C100"):
        row = _row(setup, cid)
        plan = teacher.build_plan(row, mode="candidate", kin=kin,
                                  teacher_version=V4)
        pf = plan["preflight"]
        assert pf["pass"] is True, pf["violations"]
        assert plan["contact_target"] is True
        win = pf["contact_window"]
        assert win["n_steps"] > 0
        assert win["first_step"] >= 145      # window falls inside the creep
        assert win["table_min_m"] >= cfg.GATE_TABLE_MIN_M
        # C0 stays buildable and commands no closure at all.
        c0 = teacher.build_plan(row, mode="C0_open_hand", kin=kin,
                                teacher_version=V4)
        assert c0["preflight"]["pass"] is True
        assert _alphas(c0).max() == 0.0


def test_wrap_candidate_envelopes_the_lower_hemisphere(kin):
    """The R2 requirement: the fingers must reach under the ball's equator."""
    setup = _wrap_setup()
    wrap = _row(setup, "WRAP-T05-C100")
    frozen = wrap["envelope"]["support_elevation_deg"]
    plan = teacher.build_plan(wrap, mode="candidate", kin=kin)
    q_arm = np.asarray(wrap["q_arm"], dtype=float)
    # (a) reproduce the frozen envelope diagnostic at the pose A0 measured
    #     (alpha = closure fraction, no teacher overshoot);
    elev = _support_elevations(kin, np.concatenate([q_arm, _command_pose(wrap)]))
    assert set(elev) == set(frozen)
    for name in frozen:
        assert abs(elev[name] - frozen[name]) < 1e-6, (name, elev, frozen)
    # (b) the same at the pose the teacher actually commands after the squeeze;
    squeeze = _support_elevations(
        kin, np.concatenate([q_arm, _squeeze_pose(plan, wrap)]))
    for pose in (elev, squeeze):
        below = [n for n, e in pose.items() if e < 0.0]
        assert len(below) >= 2, pose
        assert min(pose.values()) <= -5.0, pose
    for name in [n for n, e in elev.items() if e < 0.0]:
        assert wrap["envelope"]["lower_wrap_frac_m"][name] > 0.0
    assert wrap["envelope"]["in_frozen_hand_region"]
    # (c) the frozen R1 top-cap family is the opposite case, for contrast.
    gim = _row(setup, "GIM-T30-C100")
    gelev = _support_elevations(
        kin, np.concatenate([np.asarray(gim["q_arm"], float),
                             _command_pose(gim)]))
    assert min(gelev.values()) > 15.0, gelev



# ── Revision R5: teacher v5 command-layer static trim ───────────────────────

V5 = teacher.TEACHER_VERSIONS["v5"]


def test_v5_registry_timing_and_v4_equivalence(kin):
    """R5 (EXP-20261202-PICKUP-002 §5): v5 = v4 plan + the registered trim."""
    assert teacher.APPROACH_MODE_BY_VERSION[V5] == "cartesian_descent"
    assert teacher.timing_for(V5) == (100, 45, 45, 40, 50)
    setup = _frozen_setup("r3_candidates")
    row = _row(setup, "GIM3-E40x30-C100")
    v4 = teacher.build_plan(row, mode="candidate", kin=kin,
                            teacher_version=V4)
    zero = teacher.build_plan(row, mode="candidate", kin=kin,
                              teacher_version=V5, command_trim=np.zeros(7))
    # A zero trim reproduces the v4 plan step for step (bit-identical floats).
    assert _arms(zero).tolist() == _arms(v4).tolist()
    assert _alphas(zero).tolist() == _alphas(v4).tolist()
    assert zero["preclose"] == v4["preclose"]
    assert zero["preflight"] == v4["preflight"]
    assert zero["timing"] == v4["timing"]
    assert zero["n_steps"] == v4["n_steps"] == 280
    # R5 bookkeeping exists on v5 and never on v4.
    assert "command_trim" not in v4 and "arm_intended" not in v4
    assert "trim_window" not in v4
    assert zero["command_trim"] == {"mode": "constant", "trim": [0.0] * 7}
    assert zero["arm_intended"] == v4["q_arm"]
    assert zero["trim_window"] == {
        "first_step": 100, "last_step": 189, "n_steps": 90,
        "arm_executed_at_alpha_pre": v4["q_arm"]}


def test_v5_trim_applies_only_to_closure_dwell_creep(kin):
    """The trim acts on steps 100-189 and nowhere else (contract §5)."""
    setup = _frozen_setup("r3_candidates")
    row = _row(setup, "GIM3-E35x30-C100")
    v4 = teacher.build_plan(row, mode="candidate", kin=kin,
                            teacher_version=V4)
    trim = np.array([0.002, -0.001, 0.0015, -0.002, 0.001, 0.0, -0.0025])
    v5 = teacher.build_plan(row, mode="candidate", kin=kin,
                            teacher_version=V5, command_trim=trim)
    a4, a5 = _arms(v4), _arms(v5)
    assert np.array_equal(a5[:100], a4[:100])       # approach untouched
    assert np.array_equal(a5[190:], a4[190:])       # lift + hold untouched
    assert np.allclose(a5[100:190] - a4[100:190], trim[None, :], atol=1e-15)
    assert np.array_equal(_alphas(v5), _alphas(v4))  # alpha profile untouched
    # The pre-flight still certifies the intended design geometry.
    assert v5["preflight"] == v4["preflight"]
    assert v5["trim_window"]["arm_executed_at_alpha_pre"] == list(
        np.asarray(v4["q_arm"], dtype=float) + trim)


def test_v5_alpha_linear_trim_interpolates(kin):
    """The registered fallback: <= 3 anchors, piecewise-linear in alpha."""
    setup = _frozen_setup("r3_candidates")
    row = _row(setup, "GIM3-E40x30-C100")
    base = teacher.build_plan(row, mode="candidate", kin=kin,
                              teacher_version=V4)
    a_pre = base["preclose"]["alpha"]
    t0 = [0.004, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    t1 = [0.0, 0.004, 0.0, 0.0, 0.0, 0.0, 0.0]
    plan = teacher.build_plan(
        row, mode="candidate", kin=kin, teacher_version=V5,
        command_trim={"mode": "alpha_linear", "anchors": [
            {"alpha": a_pre, "trim": t0}, {"alpha": 1.0, "trim": t1}]})
    assert plan["command_trim"] == {"mode": "alpha_linear", "anchors": [
        {"alpha": a_pre, "trim": t0}, {"alpha": 1.0, "trim": t1}]}
    arms = _arms(plan) - _arms(base)
    alphas = _alphas(plan)
    # closure + dwell sit below/at the first anchor: clamped constant.
    assert np.allclose(arms[100:145], np.asarray(t0)[None, :], atol=1e-15)
    # creep interpolates: step 145+i has alpha = a_pre + (i+1)/45 (c = 1).
    s = 21.0 / teacher.R4_CREEP_STEPS      # step index 165 -> i = 20
    i = 145 + 20
    assert abs(alphas[i] - (a_pre + s * (1.0 - a_pre))) < 1e-15
    expect = np.asarray(t0) + s * (np.asarray(t1) - np.asarray(t0))
    assert np.allclose(arms[i], expect, atol=1e-15)
    assert np.allclose(arms[189], np.asarray(t1), atol=1e-15)


def test_v5_trim_input_validation(kin):
    """v5 requires a certified trim; v2-v4 refuse one; shapes are checked."""
    setup = _frozen_setup("r3_candidates")
    row = _row(setup, "GIM3-E40x30-C100")
    with pytest.raises(ValueError):
        teacher.build_plan(row, mode="candidate", kin=kin,
                           teacher_version=V5)                  # trim required
    with pytest.raises(ValueError):
        teacher.build_plan(row, mode="candidate", kin=kin, teacher_version=V4,
                           command_trim=np.zeros(7))            # v4 refuses
    with pytest.raises(ValueError):
        teacher.build_plan(row, mode="candidate", kin=kin, teacher_version=V5,
                           command_trim=np.zeros(6))            # wrong shape
    with pytest.raises(ValueError):
        teacher.build_plan(row, mode="candidate", kin=kin, teacher_version=V5,
                           command_trim={"mode": "alpha_linear", "anchors": [
                               {"alpha": 0.5, "trim": [0.0] * 7},
                               {"alpha": 0.4, "trim": [0.0] * 7}]})
    with pytest.raises(ValueError):
        teacher.build_plan(row, mode="candidate", kin=kin, teacher_version=V5,
                           command_trim={"mode": "alpha_linear", "anchors": [
                               {"alpha": a, "trim": [0.0] * 7}
                               for a in (0.0, 0.2, 0.4, 0.6)]})


def test_v5_plan_deterministic(kin):
    """Same candidate + same trim -> identical steps (pre-registration)."""
    setup = _frozen_setup("r3_candidates")
    row = _row(setup, "GIM3-E40x30-C100")
    trim = np.array([0.001, -0.002, 0.0, 0.0015, -0.001, 0.0005, -0.0015])
    one = teacher.build_plan(row, mode="candidate", kin=kin,
                             teacher_version=V5, command_trim=trim)
    two = teacher.build_plan(row, mode="candidate", kin=kin,
                             teacher_version=V5, command_trim=trim)
    assert one["steps"] == two["steps"]
    assert one["command_trim"] == two["command_trim"]
    assert one["preflight"] == two["preflight"]


# ── Revision R5: A1 static-calibration tool tests (0 episodes) ─────────────

def _load_calib():
    import importlib.util
    path = REPO / "scripts" / "mujoco_rl" / "pickup" / "calibrate_static_pose.py"
    spec = importlib.util.spec_from_file_location("calibrate_static_pose", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a1_clip_trim_step():
    calib = _load_calib()
    delta = np.array([0.05, -0.01, 0.0, 0.02, -0.03, 0.001, -0.2])
    out = calib.clip_trim_step(delta)
    assert np.allclose(out, [0.02, -0.01, 0.0, 0.02, -0.02, 0.001, -0.02])
    assert calib.TRIM_LIMIT_RAD == 0.02
    assert calib.MAX_ITERS == 10


def test_a1_command_trim_sha_and_normalizer_roundtrip():
    calib = _load_calib()
    trim = {"mode": "constant", "trim": [0.001] * 7}
    assert calib.command_trim_sha(trim) == calib.command_trim_sha(
        {"trim": [0.001] * 7, "mode": "constant"})   # key order independent
    assert calib.command_trim_sha(trim) != calib.command_trim_sha(
        {"mode": "constant", "trim": [0.002] + [0.001] * 6})
    norm = teacher._normalize_command_trim(trim)
    assert norm == trim


def test_a1_first_window_step():
    calib = _load_calib()
    assert calib.WINDOW_BAND_M == (-0.002, 0.002)

    def row(t, i, m):
        return {"gaps_m": {"thumb": t, "index": i, "middle": m}}

    rows = [row(0.009, 0.010, 0.008),      # outside (above)
            row(0.001, 0.010, 0.001),      # outside (index above)
            row(0.001, 0.001, 0.001),      # first all-in-band
            row(-0.003, 0.001, 0.001)]     # outside (thumb below)
    assert calib.first_window_step(rows) == 2
    assert calib.first_window_step(rows[:2]) is None
    assert calib.WINDOW_SHIFT_STEPS == 2
    assert abs(calib.GAP_TOL_M - 1.0e-3) < 1e-15
    assert calib.TABLE_MIN_M == cfg.GATE_TABLE_MIN_M


# ── Revision R7: teacher v7 light-stop closure (contract PICKUP-004) ───────

V7 = teacher.TEACHER_VERSIONS["v7"]


def _wrap3_setup():
    return _frozen_setup("wrap3_candidates", "r6_candidate_parameterization")


def _wrap3_population(setup):
    ids = list(setup["r6_candidate_parameterization"]["screen_population"]
               ["ids"])
    by_id = {c["id"]: c for c in setup["wrap3_candidates"]}
    return [by_id[i] for i in ids]


def test_v7_registry_timing_and_constants():
    """R7 §5: v7 = v5 closure/dwell + 110-step light-stop squeeze."""
    assert V7 == "pickup-teacher-v7-20261202"
    assert teacher.APPROACH_MODE_BY_VERSION[V7] == "cartesian_descent"
    assert teacher.timing_for(V7) == (100, 45, 110, 40, 50)
    assert teacher.STEPS_BY_VERSION[V7] == (100, 45, 110, 40, 50)
    assert (teacher.R7_COARSE_STEPS, teacher.R7_FINE_STEPS,
            teacher.R7_SETTLE_STEPS) == (75, 15, 20)
    assert abs(teacher.R7_FINE_START_GAP_M - 3.0e-4) < 1e-15
    assert abs(teacher.R7_STOP_FLOOR_GAP_M + 5.0e-4) < 1e-15
    assert (teacher.R7_TRIM_FIRST_STEP, teacher.R7_TRIM_N_STEPS) == (100, 155)


def test_v7_alpha_nodes_and_stop_rule(kin):
    """The registered node values from the 0-episode probe (1058 run)."""
    setup = _wrap3_setup()
    expected = {
        "WRAP3-Eneg10x15-C100": {
            "stop": 0.962526, "max_abs_mm": 0.098, "window": (212, 43),
            "gaps_mm": {"thumb": -0.086, "index": -0.098, "middle": 0.098}},
        "WRAP3-Eneg5x15-C100": {
            "stop": 0.961251, "max_abs_mm": 0.123, "window": (213, 42),
            "gaps_mm": {"thumb": -0.123, "index": -0.066, "middle": 0.123}},
    }
    for cand in _wrap3_population(setup):
        exp = expected[cand["id"]]
        plan = teacher.build_plan(cand, mode="candidate", kin=kin,
                                  teacher_version=V7,
                                  command_trim=np.zeros(7))
        pre = plan["preclose"]
        assert plan["n_steps"] == 345
        assert plan["timing"] == {"approach": 100, "closure": 45,
                                  "squeeze": 110, "lift": 40, "hold": 50}
        # alpha path: pre at the dwell end, fine at step 219, stop at 234,
        # and stop held through settle/lift/hold (v5 held c=1.0 here).
        assert pre["alpha"] == pytest.approx(0.612273, rel=1e-5)
        assert pre["alpha_fine_start"] == pytest.approx(0.946997, rel=1e-5)
        assert pre["alpha_stop"] == pytest.approx(exp["stop"], rel=1e-5)
        assert pre["stop_rule"].startswith("argmin_alpha")
        assert pre["max_abs_gap_at_stop_m"] * 1e3 == pytest.approx(
            exp["max_abs_mm"], abs=5e-3)
        for name, g in exp["gaps_mm"].items():
            assert pre["gaps_at_stop_m"][name] * 1e3 == pytest.approx(
                g, abs=5e-3)
        alphas = _alphas(plan)
        assert alphas[144] == pytest.approx(pre["alpha"], abs=1e-12)
        assert alphas[219] == pytest.approx(pre["alpha_fine_start"],
                                            abs=1e-12)
        assert alphas[234] == pytest.approx(pre["alpha_stop"], abs=1e-12)
        assert np.allclose(alphas[235:], pre["alpha_stop"], atol=1e-15)
        # phase layout: approach 145 (incl. closure+dwell), contact 110.
        assert plan["phase_steps"] == {"approach": 145, "contact": 110,
                                       "lift": 40, "hold": 50}
        # v7 closure bookkeeping (contract §5): support final = 1.05*alpha_stop,
        # non-support final = alpha_stop, legacy closure-end target stays c.
        assert plan["alpha_env_final"] == pytest.approx(pre["alpha_stop"],
                                                        abs=1e-12)
        assert plan["effective_closure_final"] == pytest.approx(
            cfg.OVERSHOOT_FACTOR * pre["alpha_stop"], abs=1e-12)
        assert plan["effective_closure_final_non_support"] == pytest.approx(
            pre["alpha_stop"], abs=1e-12)
        assert plan["effective_closure_at_closure_end"] == 1.0
        # Pre-flight certifies the design path and its contact window.
        assert plan["preflight"]["pass"] is True
        win = plan["preflight"]["contact_window"]
        assert win["first_step"] == exp["window"][0]
        assert win["n_steps"] == exp["window"][1]
        assert win["table_min_m"] >= cfg.GATE_TABLE_MIN_M


def test_v7_trim_window_spans_closure_dwell_squeeze(kin):
    """The trim acts on steps 100-254 and nowhere else (contract §5)."""
    setup = _wrap3_setup()
    cand = _wrap3_population(setup)[0]
    base = teacher.build_plan(cand, mode="candidate", kin=kin,
                              teacher_version=V7, command_trim=np.zeros(7))
    trim = np.array([0.002, -0.001, 0.0015, -0.002, 0.001, 0.0, -0.0025])
    plan = teacher.build_plan(cand, mode="candidate", kin=kin,
                              teacher_version=V7, command_trim=trim)
    a0, a1 = _arms(base), _arms(plan)
    assert np.array_equal(a1[:100], a0[:100])      # approach untouched
    assert np.array_equal(a1[255:], a0[255:])      # lift + hold untouched
    assert np.allclose(a1[100:255] - a0[100:255], trim[None, :], atol=1e-15)
    assert np.array_equal(_alphas(plan), _alphas(base))
    assert plan["preflight"] == base["preflight"]  # design geometry unchanged
    assert plan["trim_window"]["first_step"] == 100
    assert plan["trim_window"]["last_step"] == 254
    assert plan["trim_window"]["n_steps"] == 155
    assert plan["trim_window"]["arm_executed_at_alpha_pre"] == list(
        np.asarray(base["q_arm"], dtype=float) + trim)
    assert plan["arm_intended"] == base["q_arm"]


def test_v7_trim_input_validation(kin):
    setup = _wrap3_setup()
    cand = _wrap3_population(setup)[0]
    with pytest.raises(ValueError):
        teacher.build_plan(cand, mode="candidate", kin=kin,
                           teacher_version=V7)                  # trim required
    with pytest.raises(ValueError):
        teacher.build_plan(cand, mode="candidate", kin=kin,
                           teacher_version=V7,
                           command_trim=np.zeros(6))            # wrong shape
    a = teacher.build_plan(cand, mode="candidate", kin=kin,
                           teacher_version=V7,
                           command_trim=np.zeros(7))["preclose"]["alpha"]
    with pytest.raises(ValueError):
        teacher.build_plan(cand, mode="candidate", kin=kin,
                           teacher_version=V7,
                           command_trim={"mode": "alpha_linear", "anchors": [
                               {"alpha": 0.5, "trim": [0.0] * 7},
                               {"alpha": 0.4, "trim": [0.0] * 7}]})
    with pytest.raises(ValueError):
        teacher.build_plan(cand, mode="candidate", kin=kin,
                           teacher_version=V7,
                           command_trim={"mode": "alpha_linear", "anchors": [
                               {"alpha": x, "trim": [0.0] * 7}
                               for x in (a, 0.7, 0.8, 0.9)]})


def test_v7_plan_deterministic(kin):
    setup = _wrap3_setup()
    cand = _wrap3_population(setup)[0]
    trim = np.array([0.001, -0.002, 0.0, 0.0015, -0.001, 0.0005, -0.0015])
    one = teacher.build_plan(cand, mode="candidate", kin=kin,
                             teacher_version=V7, command_trim=trim)
    two = teacher.build_plan(cand, mode="candidate", kin=kin,
                             teacher_version=V7, command_trim=trim)
    assert one["steps"] == two["steps"]
    assert one["command_trim"] == two["command_trim"]
    assert one["preflight"] == two["preflight"]


def test_v5_digest_regression_after_v7_field_change(kin):
    """The v7-era teacher.py must rebuild the R6 plans bit-for-bit.

    Regression for the ``effective_closure_at_closure_end`` semantics split:
    v5 keeps alpha_carry == c there, so the R6 screen plan digests must not
    move.  Skips when the R6 artefacts are absent.
    """
    import hashlib
    freeze = RUN_ROOT / "20261202-1011_A0-pickup-static-r6"
    a1 = RUN_ROOT / "20261202-1020_A1-static-pose-r6b"
    screen = RUN_ROOT / "20261202-1030_screen-pickup-r6"
    need = [freeze / "frozen_setup.json", a1 / "static_cert.json",
            screen / "teacher_plan.json"]
    if not all(p.is_file() for p in need):
        pytest.skip("R6 artefacts absent")
    with open(freeze / "frozen_setup.json", encoding="utf-8") as f:
        setup = json.load(f)
    with open(a1 / "static_cert.json", encoding="utf-8") as f:
        cert = json.load(f)
    with open(screen / "teacher_plan.json", encoding="utf-8") as f:
        frozen = json.load(f)["plan_digest"]
    by_id = {c["id"]: c for c in setup["wrap3_candidates"]}
    for cid in setup["r6_candidate_parameterization"]["screen_population"][
            "ids"]:
        plan = teacher.build_plan(
            by_id[cid], mode="candidate", kin=kin,
            teacher_version=V5,
            command_trim=cert["candidates"][cid]["final"]["command_trim"])
        digest = hashlib.sha256(json.dumps(
            plan, sort_keys=True, default=float).encode("utf-8")).hexdigest()
        assert digest == frozen[cid], cid


# ── Revision R7: A1 v7 tool + runner registration (0 episodes) ─────────────

def _load_calib_r7():
    import importlib.util
    path = (REPO / "scripts" / "mujoco_rl" / "pickup"
            / "calibrate_static_pose_r7.py")
    spec = importlib.util.spec_from_file_location(
        "calibrate_static_pose_r7", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a1_v7_tool_constants():
    calib = _load_calib_r7()
    assert calib.CONTRACT_ID == "EXP-20261202-PICKUP-004"
    assert calib.CERT_SCHEMA == "pickup-static-cert-r7-1"
    assert calib.WARMUP_STEPS == 145
    assert calib.SQUEEZE_STEPS == 110
    assert calib.N_NODES == 45
    assert calib.NODE_STEPS[0] == 145
    assert calib.NODE_STEPS[-1] == 252
    assert all(b > a for a, b in zip(calib.NODE_STEPS,
                                     calib.NODE_STEPS[1:]))
    assert calib.TRIM_WINDOW == (100, 254)
    assert abs(calib.STOP_DEPTH_MIN_M + 1.0e-3) < 1e-15
    assert calib.TABLE_MIN_M == cfg.GATE_TABLE_MIN_M
    assert abs(calib.GAP_TOL_M - 1.0e-3) < 1e-15
    assert calib.WINDOW_SHIFT_STEPS == 2
    assert calib.FAR_BALL_XYZ == (1.6, 2.0, 1.0)
    assert calib.MAX_ITERS == 10
    assert abs(calib.CONVERGE_RAD - 5e-4) < 1e-15


def test_run_screen_r7_registration():
    import importlib.util
    path = REPO / "scripts" / "mujoco_rl" / "pickup" / "run_screen.py"
    spec = importlib.util.spec_from_file_location("run_screen", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.EPISODE_BUDGET["R7"] == 6
    assert mod.DEFAULT_TEACHER["R7"] == "v7"
    assert mod.REVISION_CONTRACT["R7"] == "EXP-20261202-PICKUP-004"
    assert mod.A1_CERT_SCHEMA["R7"] == "pickup-static-cert-r7-1"
    assert "R7" in mod.CONTRACT_STATUS
    assert mod.DEV_SEED == 91001
    assert tuple(map(tuple, mod.DEV_OFFSETS)) == (
        (0.0, 0.0), (0.002, 0.0), (0.0, 0.002))


# ── Revision R8: teacher v8 grasp-verified lift (contract PICKUP-005) ──────

V8 = teacher.TEACHER_VERSIONS["v8"]


def test_v8_registry_timing_and_constants():
    """R8 §5: v7 closure + 20-step gate + 70-step lift, trim carried to end."""
    assert V8 == "pickup-teacher-v8-20261203"
    assert teacher.APPROACH_MODE_BY_VERSION[V8] == "cartesian_descent"
    assert teacher.timing_for(V8) == (100, 45, 110, 70, 50)
    assert teacher.STEPS_BY_VERSION[V8] == (100, 45, 110, 70, 50)
    assert (teacher.R8_GATE_WINDOW_STEPS, teacher.R8_GATE_K,
            teacher.R8_LIFT_STEPS) == (20, 5, 70)
    assert abs(teacher.R8_GATE_REL_VEL_MPS
               - cfg.SUCCESS_BALL_PALM_VEL_MPS) < 1e-15
    assert abs(teacher.R8_GATE_IN_HAND_RADIUS_M
               - cfg.IN_HAND_RADIUS_M) < 1e-15
    # The A1 trim window itself is unchanged; only the plan-end carry is new.
    assert (teacher.R7_TRIM_FIRST_STEP, teacher.R7_TRIM_N_STEPS) == (100, 155)


def test_v8_plan_layout_gate_schema_and_trim_carry(kin):
    setup = _wrap3_setup()
    for cand in _wrap3_population(setup):
        plan = teacher.build_plan(cand, mode="candidate", kin=kin,
                                  teacher_version=V8,
                                  command_trim=np.zeros(7))
        assert plan["n_steps"] == 395          # 145+110+20+70+50
        assert plan["timing"] == {"approach": 100, "closure": 45,
                                  "squeeze": 110, "lift": 70, "hold": 50}
        assert plan["phase_steps"] == {"approach": 145, "contact": 130,
                                       "lift": 70, "hold": 50}
        alphas = _alphas(plan)
        a_stop = plan["preclose"]["alpha_stop"]
        assert np.allclose(alphas[235:], a_stop, atol=1e-15)
        # The 20 gate steps (255-274) hold the settled pose, phase "contact".
        arms = _arms(plan)
        q_arm = np.asarray(plan["q_arm"], dtype=float)
        assert np.allclose(arms[255:275], q_arm[None, :], atol=1e-15)
        assert all(s["phase"] == "contact" for s in plan["steps"][255:275])
        # lift starts at step 275 and is 70 steps; hold runs to step 394.
        phases = [s["phase"] for s in plan["steps"]]
        assert phases[274] == "contact"
        assert phases[275] == "lift"
        assert phases[344] == "lift"
        assert phases[345] == "hold"
        assert phases[394] == "hold"
        assert plan["steps"][394]["phase"] == "hold"
        assert np.allclose(np.asarray(plan["steps"][394]["arm"]),
                           np.asarray(plan["q_lift"]), atol=1e-15)
        # Registered gate schema (contract §5, frozen into the plan).
        gate = plan["lift_gate"]
        assert gate["window_steps"] == teacher.R8_GATE_WINDOW_STEPS == 20
        assert gate["window_first_step"] == 255
        assert gate["k_consecutive"] == teacher.R8_GATE_K == 5
        assert gate["rel_vel_max_mps"] == teacher.R8_GATE_REL_VEL_MPS
        assert gate["in_hand_radius_m"] == teacher.R8_GATE_IN_HAND_RADIUS_M
        assert gate["on_timeout"] == "no_lift"
        assert gate["hold_alpha"] == pytest.approx(a_stop, abs=1e-12)
        assert len(gate["hold_arm"]) == 7
        assert np.allclose(np.asarray(gate["hold_arm"]), q_arm, atol=1e-15)
        # Trim-carry declaration: steps 100-394, no settle->lift jump.
        carry = plan["trim_carry"]
        assert carry["first_step"] == 100
        assert carry["last_step"] == 394
        assert carry["n_steps"] == 295
        assert carry["settle_to_lift_max_delta_rad"] <= 2.0e-3
        # The v8 structural fix: the step-254 -> 255 boundary only contains
        # the quintic first increment of the (70-step) lift, not a trim drop.
        step254 = np.asarray(plan["steps"][254]["arm"], dtype=float)
        step255 = np.asarray(plan["steps"][255]["arm"], dtype=float)
        assert np.max(np.abs(step255 - step254)) < 1e-3
        # Pre-flight certifies the design path with the gate-extended window.
        assert plan["preflight"]["pass"] is True
        win = plan["preflight"]["contact_window"]
        assert win["last_step"] == 274
        assert win["table_min_m"] >= cfg.GATE_TABLE_MIN_M


def test_v8_trim_carried_through_lift_and_hold(kin):
    setup = _wrap3_setup()
    cand = _wrap3_population(setup)[0]
    base = teacher.build_plan(cand, mode="candidate", kin=kin,
                              teacher_version=V8, command_trim=np.zeros(7))
    trim = np.array([0.002, -0.001, 0.0015, -0.002, 0.001, 0.0, -0.0025])
    plan = teacher.build_plan(cand, mode="candidate", kin=kin,
                              teacher_version=V8, command_trim=trim)
    a0, a1 = _arms(base), _arms(plan)
    assert np.array_equal(a1[:100], a0[:100])      # approach untouched
    # v8 (contract §5): every step 100..394 carries the same trim; v7's
    # 255..end boundary no longer drops it.
    assert np.allclose(a1[100:] - a0[100:], trim[None, :], atol=1e-15)
    assert np.array_equal(_alphas(plan), _alphas(base))
    assert plan["preflight"] == base["preflight"]
    tw, tw0 = plan["trim_window"], base["trim_window"]
    assert (tw["first_step"], tw["last_step"], tw["n_steps"]) == (
        tw0["first_step"], tw0["last_step"], tw0["n_steps"])
    assert tw["arm_executed_at_alpha_pre"] == [
        float(x) for x in np.asarray(base["q_arm"], dtype=float) + trim]
    assert plan["trim_carry"] == base["trim_carry"]
    gate = plan["lift_gate"]
    assert gate["hold_arm"] == [float(x) for x in
                                np.asarray(base["q_arm"], dtype=float) + trim]


def test_v8_plan_deterministic(kin):
    setup = _wrap3_setup()
    cand = _wrap3_population(setup)[0]
    trim = np.array([0.001, -0.002, 0.0, 0.0015, -0.001, 0.0005, -0.0015])
    one = teacher.build_plan(cand, mode="candidate", kin=kin,
                             teacher_version=V8, command_trim=trim)
    two = teacher.build_plan(cand, mode="candidate", kin=kin,
                             teacher_version=V8, command_trim=trim)
    assert one["steps"] == two["steps"]
    assert one["lift_gate"] == two["lift_gate"]
    assert one["trim_carry"] == two["trim_carry"]
    assert one["preflight"] == two["preflight"]


def test_v7_digest_regression_after_v8_field_change(kin):
    """The v8-era teacher.py must rebuild the R7 screen plans bit-for-bit."""
    import hashlib
    freeze = RUN_ROOT / "20261202-1011_A0-pickup-static-r6"
    a1 = RUN_ROOT / "20261202-0320_A1-static-pose-r7"
    screen = RUN_ROOT / "20261202-0321_screen-pickup-r7"
    need = [freeze / "frozen_setup.json", a1 / "static_cert.json",
            screen / "teacher_plan.json"]
    if not all(p.is_file() for p in need):
        pytest.skip("R7 artefacts absent")
    with open(freeze / "frozen_setup.json", encoding="utf-8") as f:
        setup = json.load(f)
    with open(a1 / "static_cert.json", encoding="utf-8") as f:
        cert = json.load(f)
    with open(screen / "teacher_plan.json", encoding="utf-8") as f:
        frozen = json.load(f)["plan_digest"]
    by_id = {c["id"]: c for c in setup["wrap3_candidates"]}
    for cid in setup["r6_candidate_parameterization"]["screen_population"][
            "ids"]:
        plan = teacher.build_plan(
            by_id[cid], mode="candidate", kin=kin,
            teacher_version=V7,
            command_trim=cert["candidates"][cid]["final"]["command_trim"])
        digest = hashlib.sha256(json.dumps(
            plan, sort_keys=True, default=float).encode("utf-8")).hexdigest()
        assert digest == frozen[cid], cid


# ── Revision R8: gate executor behaviour on a scripted env (no physics) ────

class _FakeEnv:
    """Minimal ``run_plan`` peer: scripted in-hand state, no MuJoCo physics.

    ``script[n]`` is the harness state *after* the n-th ``step`` (index 0 is
    the post-reset state): ``thumb``/``opp`` support flags, ``rel`` ball-palm
    relative velocity and ``dc`` ball_in_palm offset from IN_HAND_CENTER_M.
    Every applied action is kept in ``actions`` so tests can verify which
    commands the gate executor actually executed.
    """

    def __init__(self, script):
        import types
        self.script = list(script)
        self.n = 0
        self.actions = []
        self.data = types.SimpleNamespace(
            ncon=0, qpos=np.zeros(68, dtype=np.float64))
        self.model = types.SimpleNamespace(
            geom_bodyid=np.zeros(64, dtype=np.int32))
        self.arm_qadr = np.arange(7)
        self.ball_geom = 60
        self.support_body_ids = {"thumb": 10, "opposing": [11, 12]}
        self.grasp = None

    def set_grasp(self, d):
        self.grasp = d

    def reset(self, **kwargs):
        self.n = 0

    def step(self, action):
        self.actions.append(np.asarray(action, dtype=float))
        self.data.qpos[self.arm_qadr] = np.asarray(action[:7])
        self.n += 1

    def get_full_state(self):
        s = self.script[min(self.n, len(self.script) - 1)]
        center = np.asarray(cfg.IN_HAND_CENTER_M, dtype=float)
        return {
            "sim_time_s": 0.02 * self.n,
            "ball_bottom_z": cfg.TABLE_TOP_Z + 0.02,
            "ball_pose": np.array([0.55, 0.0, 0.80, 1.0, 0.0, 0.0, 0.0]),
            "ball_linvel": np.zeros(3),
            "ball_in_palm": center + np.asarray(s.get("dc", (0.0,) * 3),
                                                dtype=float),
            "ball_palm_rel_pos": np.zeros(3),
            "ball_palm_rel_vel": np.asarray(
                s.get("rel", (0.0,) * 3), dtype=float),
            "contacts": {
                "ball_table": False,
                "thumb_support": bool(s.get("thumb", False)),
                "opposing_support": bool(s.get("opp", False)),
                "forbidden_contact": False,
                "forbidden_penetration_m": 0.0,
                "ball_hand_penetration_m": 0.0,
            },
            "joint_limit_violation": False,
            "nan_state": False,
            "hand_q": [0.0] * 10,
            "hand_mimic_q": [0.0] * 10,
        }


def _mini_gate_plan(w=5, k=3, n_pre=3, n_lift=2, n_hold=1):
    """Small plan carrying a registered-style gate; no physics required."""
    q_arm = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
    lift_arm = [x + 0.01 for x in q_arm]
    steps = []
    for _ in range(n_pre):
        steps.append({"arm": list(q_arm), "alpha": 0.5, "phase": "approach"})
    for _ in range(w):
        steps.append({"arm": list(q_arm), "alpha": 0.5, "phase": "contact"})
    for i in range(n_lift):
        s = (i + 1) / n_lift
        steps.append({"arm": [a + s * (b - a)
                              for a, b in zip(q_arm, lift_arm)],
                      "alpha": 0.5, "phase": "lift"})
    for _ in range(n_hold):
        steps.append({"arm": list(lift_arm), "alpha": 0.5, "phase": "hold"})
    return {
        "q_env_closed": [0.0] * 10,
        "steps": steps,
        "n_steps": len(steps),
        "lift_gate": {
            "window_steps": w,
            "window_first_step": n_pre,
            "k_consecutive": k,
            "rel_vel_max_mps": teacher.R8_GATE_REL_VEL_MPS,
            "in_hand_radius_m": teacher.R8_GATE_IN_HAND_RADIUS_M,
            "on_timeout": "no_lift",
            "hold_arm": list(q_arm),
            "hold_alpha": 0.5,
        },
    }


_OK = {"thumb": True, "opp": True}
_FAIL = {"thumb": False, "opp": False}


def test_v8_gate_executor_early_pass_skips_remaining_window():
    """K=3 at window steps 3..5 -> pass(wait=3); steps 6,7 skipped; lift runs."""
    plan = _mini_gate_plan(w=5, k=3)
    script = [dict(_FAIL), dict(_FAIL), dict(_FAIL), dict(_FAIL),
              dict(_OK), dict(_OK), dict(_OK)]
    env = _FakeEnv(script)
    record, diag = teacher.run_plan(env, plan)
    gate = diag["gate"]
    assert gate["result"] == "pass"
    assert gate["pass_step"] == 5
    assert gate["wait_steps"] == 3
    assert gate["streak_max"] == 3
    assert gate["lifted"] is True
    # Steps 6,7 (remaining window) were skipped: 1 reset record + 6 executed
    # window/approach steps + 3 lift/hold steps.
    assert len(record["time_s"]) == 1 + 6 + 3
    phases = [str(p) for p in record["phase"]]
    assert phases.count("lift") == 2
    assert phases.count("hold") == 1
    assert phases.count("contact") == 3
    assert len(env.actions) == 9
    # The executed lift commands are the plan's lift steps, not the hold pose.
    assert np.allclose(env.actions[6][:7], plan["steps"][8]["arm"])
    assert np.allclose(env.actions[8][:7], plan["steps"][10]["arm"])


def test_v8_gate_executor_timeout_replaces_lift_with_hold():
    """No qualifying streak -> timeout at window end; lift/hold never run."""
    plan = _mini_gate_plan(w=5, k=3)
    env = _FakeEnv([dict(_FAIL)])
    record, diag = teacher.run_plan(env, plan)
    gate = diag["gate"]
    assert gate["result"] == "timeout"
    assert gate["pass_step"] is None
    assert gate["wait_steps"] == 5
    assert gate["lifted"] is False
    # All 11 plan steps executed; phases after the window are the registered
    # hold command (phase "contact"), so no "lift"/"hold" ever appears.
    assert len(record["time_s"]) == 1 + 11
    phases = [str(p) for p in record["phase"]]
    assert phases.count("lift") == 0
    assert phases.count("hold") == 0
    assert phases.count("contact") == 5 + 3
    q_arm = np.asarray(plan["lift_gate"]["hold_arm"], dtype=float)
    for i in (8, 9, 10):
        assert np.allclose(env.actions[i][:7], q_arm)
        assert env.actions[i][7] == pytest.approx(0.5)


def test_v8_gate_executor_streak_resets_and_passes_at_window_end():
    """T,T,F,T,T,T (K=3) -> streak resets, passes exactly at the last step."""
    plan = _mini_gate_plan(w=6, k=3)
    script = [dict(_FAIL), dict(_FAIL), dict(_FAIL), dict(_FAIL),
              dict(_OK), dict(_OK), dict(_FAIL),
              dict(_OK), dict(_OK), dict(_OK)]
    env = _FakeEnv(script)
    record, diag = teacher.run_plan(env, plan)
    gate = diag["gate"]
    assert gate["result"] == "pass"
    assert gate["pass_step"] == 8          # window_first + 5 = last window step
    assert gate["wait_steps"] == 6
    assert gate["streak_max"] == 3
    assert gate["lifted"] is True
    assert len(record["time_s"]) == 1 + 12  # everything executed, no skip


def test_v8_gate_executor_velocity_and_radius_gate_the_streak():
    """Support alone is not enough: rel-vel and dc must also qualify."""
    plan = _mini_gate_plan(w=6, k=3)
    bad_vel = {"thumb": True, "opp": True,
               "rel": (0.2, 0.0, 0.0)}          # > 0.05 m/s
    bad_dc = {"thumb": True, "opp": True,
              "dc": (0.05, 0.0, 0.0)}           # > 0.025 m
    script = [dict(_FAIL), dict(_FAIL), dict(_FAIL), dict(_FAIL),
              bad_vel, bad_dc, dict(_OK), dict(_OK), dict(_OK)]
    env = _FakeEnv(script)
    record, diag = teacher.run_plan(env, plan)
    gate = diag["gate"]
    assert gate["result"] == "pass"
    assert gate["pass_step"] == 7
    assert gate["wait_steps"] == 5
    assert gate["streak_max"] == 3


# ── Revision R8: A1 v8 tool + runner registration (0 episodes) ─────────────

def test_a1_v8_tool_parameterization():
    calib = _load_calib_r7()
    # Defaults stay the R7 registration (the R8 run passes --teacher-version
    # v8 --contract-id EXP-20261203-PICKUP-005 explicitly).
    assert calib.CONTRACT_ID == "EXP-20261202-PICKUP-004"
    assert calib.CERT_SCHEMA == "pickup-static-cert-r7-1"
    assert calib.WARMUP_STEPS == 145
    assert calib.SQUEEZE_STEPS == 110
    assert calib.N_NODES == 45
    assert calib.NODE_STEPS[0] == 145
    assert calib.NODE_STEPS[-1] == 252
    assert calib.TRIM_WINDOW == (100, 254)
    # The v8 plan is measurement-identical: every measured node lies before
    # the gate window (255-274) and the 70-step lift.
    assert calib.NODE_STEPS[-1] < 255
    src = (REPO / "scripts" / "mujoco_rl" / "pickup"
           / "calibrate_static_pose_r7.py").read_text(encoding="utf-8")
    assert "--teacher-version" in src
    assert '"v8"' in src and '"v7"' in src
    assert "--contract-id" in src


def test_run_screen_r8_registration():
    import importlib.util
    path = REPO / "scripts" / "mujoco_rl" / "pickup" / "run_screen.py"
    spec = importlib.util.spec_from_file_location("run_screen_r8", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.EPISODE_BUDGET["R8"] == 6
    assert mod.DEFAULT_TEACHER["R8"] == "v8"
    assert mod.REVISION_CONTRACT["R8"] == "EXP-20261203-PICKUP-005"
    assert mod.A1_CERT_SCHEMA["R8"] == "pickup-static-cert-r7-1"
    assert "R8" in mod.CONTRACT_STATUS
    assert abs(mod.R8_TRIM_CARRY_MAX_DELTA_RAD - 2.0e-3) < 1e-15
    assert mod.DEV_SEED == 91001
    assert tuple(map(tuple, mod.DEV_OFFSETS)) == (
        (0.0, 0.0), (0.002, 0.0), (0.0, 0.002))


def test_run_screen_r9_registration():
    import importlib.util
    path = REPO / "scripts" / "mujoco_rl" / "pickup" / "run_screen.py"
    spec = importlib.util.spec_from_file_location("run_screen_r9", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.EPISODE_BUDGET["R9"] == 6
    assert mod.DEFAULT_TEACHER["R9"] == "v9"
    assert mod.REVISION_CONTRACT["R9"] == "EXP-20261203-PICKUP-006"
    assert mod.A1_CERT_SCHEMA["R9"] == "pickup-static-cert-r9-1"
    assert "R9" in mod.CONTRACT_STATUS
    assert mod.DEV_SEED == 91001
    assert tuple(map(tuple, mod.DEV_OFFSETS)) == (
        (0.0, 0.0), (0.002, 0.0), (0.0, 0.002))
    src = path.read_text(encoding="utf-8")
    for gate in ("plan_preload_schema_v9", "plan_closure_semantics_v9",
                 "plan_trim_carry_continuous_v9",
                 "preload_scan_recorded_and_selected",
                 "static_cert_r9_before_episodes",
                 "episode_budget_r9_within_6"):
        assert gate in src


def test_run_screen_r10_registration():
    import importlib.util
    path = REPO / "scripts" / "mujoco_rl" / "pickup" / "run_screen.py"
    spec = importlib.util.spec_from_file_location("run_screen_r10", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.EPISODE_BUDGET["R10"] == 6
    assert mod.DEFAULT_TEACHER["R10"] == "v9"
    assert mod.REVISION_CONTRACT["R10"] == "EXP-20261203-PICKUP-007"
    assert mod.A1_CERT_SCHEMA["R10"] == "pickup-static-cert-r10-1"
    assert "R10" in mod.CONTRACT_STATUS
    assert mod.DEV_SEED == 91001
    assert tuple(map(tuple, mod.DEV_OFFSETS)) == (
        (0.0, 0.0), (0.002, 0.0), (0.0, 0.002))
    src = path.read_text(encoding="utf-8")
    for token in ("r10_candidate_parameterization", "wrap3b_candidates",
                  "plan_candidate", "r10_middle_contact_binding",
                  "r10_population_frozen",
                  "static_cert_r10_before_episodes",
                  "episode_budget_r10_within_6",
                  '"R10"'):
        assert token in src


# ── Revision R9: teacher v9 preload-carry lift (contract PICKUP-006) ───────

V9 = teacher.TEACHER_VERSIONS["v9"]


def test_v9_registry_timing_and_constants():
    """R9 §4/§5: v7 closure + 15-step preload ramp + 5-step hold, no gate."""
    assert V9 == "pickup-teacher-v9-20261203"
    assert teacher.APPROACH_MODE_BY_VERSION[V9] == "cartesian_descent"
    assert teacher.timing_for(V9) == (100, 45, 110, 70, 50)
    assert teacher.STEPS_BY_VERSION[V9] == (100, 45, 110, 70, 50)
    # 145 approach/closure + 110 squeeze + 70 lift + 50 hold = 375 <= 400.
    assert sum(teacher.STEPS_BY_VERSION[V9]) == 375
    assert (teacher.R9_PRELOAD_RAMP_STEPS, teacher.R9_PRELOAD_HOLD_STEPS) == (
        15, 5)
    assert teacher.R9_PRELOAD_GAP_TARGETS_M == (1.5e-4, 2.2e-4, 3.0e-4)
    # The v8 lift length is reused; the v8 gate window is NOT.
    assert teacher.R8_LIFT_STEPS == 70 and teacher.R8_GATE_WINDOW_STEPS == 20
    # The A1 trim window itself is unchanged (trim carry extends to plan end).
    assert (teacher.R7_TRIM_FIRST_STEP, teacher.R7_TRIM_N_STEPS) == (100, 155)


def test_v9_plan_layout_preload_and_no_gate(kin):
    setup = _wrap3_setup()
    for cand in _wrap3_population(setup):
        for g in teacher.R9_PRELOAD_GAP_TARGETS_M:
            plan = teacher.build_plan(cand, mode="candidate", kin=kin,
                                      teacher_version=V9,
                                      command_trim=np.zeros(7),
                                      preload_gap_m=g)
            assert plan["n_steps"] == 375          # 145+110+70+50
            assert "lift_gate" not in plan         # R9 removed the v8 gate
            assert plan["timing"] == {"approach": 100, "closure": 45,
                                      "squeeze": 110, "lift": 70, "hold": 50}
            assert plan["phase_steps"] == {"approach": 145, "contact": 110,
                                           "lift": 70, "hold": 50}
            phases = [s["phase"] for s in plan["steps"]]
            assert phases[234] == "contact" and phases[254] == "contact"
            assert phases[255] == "lift" and phases[324] == "lift"
            assert phases[325] == "hold" and phases[374] == "hold"
            alphas = _alphas(plan)
            pre = plan["preclose"]
            a_stop = pre["alpha_stop"]
            a_pre = pre["alpha_preload"]
            # Registered node order and the preload node itself.
            assert pre["preload_gap_m"] == pytest.approx(g, abs=0.0)
            assert a_stop < a_pre < 1.0
            assert pre["settle_steps"] == 0
            assert (pre["preload_ramp_steps"], pre["preload_hold_steps"]) == (
                15, 5)
            # alpha path: stop at 234, ramp 235-249 strictly increasing,
            # alpha_preload constant from 250 through the plan end.
            assert alphas[234] == pytest.approx(a_stop, abs=1e-12)
            ramp = alphas[235:250]
            assert np.all(np.diff(ramp) > 0.0)
            assert alphas[249] == pytest.approx(a_pre, abs=1e-12)
            assert np.all(alphas[250:375] == a_pre)
            # The bisection lands the support worst gap on -g* (40 iters);
            # "worst" is the minimum per-finger gap (deepest interference).
            gaps = pre["gaps_at_preload_m"]
            assert min(gaps.values()) == pytest.approx(-g, abs=1e-9)
            blk = plan["preload"]
            assert blk["alpha"] == pytest.approx(a_pre, abs=0.0)
            assert blk["alpha_stop"] == pytest.approx(a_stop, abs=0.0)
            assert blk["gap_target_m"] == pytest.approx(g, abs=0.0)
            assert (blk["ramp_first_step"], blk["ramp_last_step"]) == (235, 249)
            assert (blk["hold_first_step"], blk["hold_last_step"]) == (250, 254)
            assert blk["gaps_at_preload_m"] == gaps
            # Trim-carry declaration: 100..374, no boundary jump.
            carry = plan["trim_carry"]
            assert (carry["first_step"], carry["last_step"],
                    carry["n_steps"]) == (100, 374, 275)
            step254 = np.asarray(plan["steps"][254]["arm"], dtype=float)
            step255 = np.asarray(plan["steps"][255]["arm"], dtype=float)
            assert np.max(np.abs(step255 - step254)) <= 2.0e-3
            # Pre-flight certifies the design path; the contact window ends
            # at the preload hold (step 254), no gate extension in v9.
            assert plan["preflight"]["pass"] is True
            win = plan["preflight"]["contact_window"]
            assert win["last_step"] == 254
            assert win["table_min_m"] >= cfg.GATE_TABLE_MIN_M


def test_v9_trim_carried_through_preload_lift_hold(kin):
    setup = _wrap3_setup()
    cand = _wrap3_population(setup)[0]
    g = teacher.R9_PRELOAD_GAP_TARGETS_M[0]
    base = teacher.build_plan(cand, mode="candidate", kin=kin,
                              teacher_version=V9, command_trim=np.zeros(7),
                              preload_gap_m=g)
    trim = np.array([0.002, -0.001, 0.0015, -0.002, 0.001, 0.0, -0.0025])
    plan = teacher.build_plan(cand, mode="candidate", kin=kin,
                              teacher_version=V9, command_trim=trim,
                              preload_gap_m=g)
    a0, a1 = _arms(base), _arms(plan)
    assert np.array_equal(a1[:100], a0[:100])      # approach untouched
    # R9 §5 keeps the v8 fix: the same trim rides every step 100..374
    # (preload ramp/hold, lift and hold included).
    assert np.allclose(a1[100:] - a0[100:], trim[None, :], atol=1e-15)
    assert np.array_equal(_alphas(plan), _alphas(base))
    assert _alphas(plan)[249] == pytest.approx(base["preload"]["alpha"],
                                               abs=1e-12)
    assert plan["preflight"] == base["preflight"]
    assert plan["trim_carry"] == base["trim_carry"]
    # The 254->255 boundary under a nonzero trim contains only the lift
    # quintic first increment: no trim jump at the preload->lift edge.
    assert np.max(np.abs(a1[255] - a1[254])) <= 2.0e-3


def test_v9_preload_input_validation(kin):
    setup = _wrap3_setup()
    cand = _wrap3_population(setup)[0]
    with pytest.raises(ValueError):
        teacher.build_plan(cand, mode="candidate", kin=kin,
                           teacher_version=V9, command_trim=np.zeros(7))
    with pytest.raises(ValueError):
        teacher.build_plan(cand, mode="candidate", kin=kin,
                           teacher_version=V9, command_trim=np.zeros(7),
                           preload_gap_m=2.0e-4)   # unregistered target
    with pytest.raises(ValueError):
        teacher.build_plan(cand, mode="candidate", kin=kin,
                           teacher_version=V7, command_trim=np.zeros(7),
                           preload_gap_m=1.5e-4)   # v9-only input


def test_v9_plan_deterministic(kin):
    setup = _wrap3_setup()
    cand = _wrap3_population(setup)[0]
    g = teacher.R9_PRELOAD_GAP_TARGETS_M[1]
    trim = np.array([0.001, -0.002, 0.0, 0.0015, -0.001, 0.0005, -0.0015])
    one = teacher.build_plan(cand, mode="candidate", kin=kin,
                             teacher_version=V9, command_trim=trim,
                             preload_gap_m=g)
    two = teacher.build_plan(cand, mode="candidate", kin=kin,
                             teacher_version=V9, command_trim=trim,
                             preload_gap_m=g)
    assert one["steps"] == two["steps"]
    assert one["preload"] == two["preload"]
    assert one["trim_carry"] == two["trim_carry"]
    assert one["preflight"] == two["preflight"]


def test_v8_digest_regression_after_v9_field_change(kin):
    """The v9-era teacher.py must rebuild the R8 screen plans bit-for-bit."""
    import hashlib
    freeze = RUN_ROOT / "20261202-1011_A0-pickup-static-r6"
    a1 = RUN_ROOT / "20261203-1441_A1-static-pose-r8"
    screen = RUN_ROOT / "20261203-1445_screen-pickup-r8"
    need = [freeze / "frozen_setup.json", a1 / "static_cert.json",
            screen / "teacher_plan.json"]
    if not all(p.is_file() for p in need):
        pytest.skip("R8 artefacts absent")
    with open(freeze / "frozen_setup.json", encoding="utf-8") as f:
        setup = json.load(f)
    with open(a1 / "static_cert.json", encoding="utf-8") as f:
        cert = json.load(f)
    with open(screen / "teacher_plan.json", encoding="utf-8") as f:
        frozen = json.load(f)["plan_digest"]
    by_id = {c["id"]: c for c in setup["wrap3_candidates"]}
    for cid in setup["r6_candidate_parameterization"]["screen_population"][
            "ids"]:
        plan = teacher.build_plan(
            by_id[cid], mode="candidate", kin=kin,
            teacher_version=V8,
            command_trim=cert["candidates"][cid]["final"]["command_trim"])
        digest = hashlib.sha256(json.dumps(
            plan, sort_keys=True, default=float).encode("utf-8")).hexdigest()
        assert digest == frozen[cid], cid


def test_v9_executor_takes_immediate_lift_path(kin):
    """A v9 plan has no gate: run_plan executes every step as built."""
    setup = _wrap3_setup()
    cand = _wrap3_population(setup)[0]
    plan = teacher.build_plan(cand, mode="candidate", kin=kin,
                              teacher_version=V9, command_trim=np.zeros(7),
                              preload_gap_m=teacher.R9_PRELOAD_GAP_TARGETS_M[0])
    env = _FakeEnv([_OK])
    record, diag = teacher.run_plan(env, plan)
    assert "gate" not in diag
    assert len(env.actions) == plan["n_steps"] == 375
    assert len(record["time_s"]) == 376          # initial state + 375 steps
    for i, cmd in enumerate(plan["steps"]):
        expect = np.concatenate([np.asarray(cmd["arm"], dtype=float),
                                 [cmd["alpha"]]])
        assert np.array_equal(env.actions[i], expect)
    assert record["phase"][-1] == "hold"


# ── Revision R9: A1 v9 tool (preload scan, 0 episodes) ─────────────────────

def _load_calib_r7():
    import importlib.util
    path = REPO / "scripts" / "mujoco_rl" / "pickup" / \
        "calibrate_static_pose_r7.py"
    spec = importlib.util.spec_from_file_location("calib_r7_r9", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a1_v9_tool_parameterization():
    calib = _load_calib_r7()
    # Defaults stay the R7 registration; v9 passes --teacher-version v9
    # --contract-id EXP-20261203-PICKUP-006 explicitly.
    assert calib.CONTRACT_ID == "EXP-20261202-PICKUP-004"
    assert calib.CERT_SCHEMA == "pickup-static-cert-r7-1"
    assert calib.CERT_SCHEMA_BY_VERSION["v7"] == "pickup-static-cert-r7-1"
    assert calib.CERT_SCHEMA_BY_VERSION["v8"] == "pickup-static-cert-r7-1"
    assert calib.CERT_SCHEMA_BY_VERSION["v9"] == "pickup-static-cert-r9-1"
    # v9 preload protocol constants (contract §6.2).
    assert calib.PRELOAD_TARGETS_M == teacher.R9_PRELOAD_GAP_TARGETS_M
    assert calib.PRELOAD_DRIFT_ANCHOR_STEP == 234
    assert calib.PRELOAD_CHECKPOINT_STEP == 254
    assert calib.PRELOAD_SCAN_HOLD_STEPS == 50
    assert calib.PRELOAD_FORCE_AVG_STEPS == 25
    assert calib.PRELOAD_DRIFT_MAX_M == 1.0e-3
    assert calib.PRELOAD_FORCE_MIN_N == 0.01
    assert calib.PRELOAD_PENETRATION_MAX_M == cfg.SUCCESS_MAX_PENETRATION_M
    # The 45-node ladder really skips step 234 (the v9 stop checkpoint row
    # is measured explicitly) and node 235 is the first ramp step.
    assert 234 not in calib.NODE_STEPS and 235 in calib.NODE_STEPS
    assert calib.NODE_STEPS[0] == 145 and calib.NODE_STEPS[-1] == 252
    src = (REPO / "scripts" / "mujoco_rl" / "pickup"
           / "calibrate_static_pose_r7.py").read_text(encoding="utf-8")
    assert '"v9"' in src
    assert "EXP-20261203-PICKUP-006" in src


def test_a1_v9_preload_selection_rule():
    """Deepest passing target wins; none passing -> static branch C."""
    calib = _load_calib_r7()
    targets = calib.PRELOAD_TARGETS_M
    rows = {g: {"pass": True} for g in targets}
    assert calib.select_preload_gap(rows) == targets[-1]      # deepest
    rows[targets[-1]]["pass"] = False
    assert calib.select_preload_gap(rows) == targets[-2]
    rows[targets[0]]["pass"] = rows[targets[1]]["pass"] = False
    assert calib.select_preload_gap(rows) is None


# ── Revision R10: WRAP3B middle-contact family (contract PICKUP-007) ───────

from agibot_tennis_lab.mujoco_envs.pickup import wrap3, wrap3b


@pytest.fixture(scope="module")
def wrap3b_scan(kin):
    return wrap3b.scan_wrap3b(kin)


def test_wrap3b_registration_constants():
    """R10 §5: family, grid, dense pip scan and contact tolerance."""
    assert wrap3b.R10_FAMILY == "WRAP3B"
    assert wrap3b.R10_ARM_SOURCE_SEED == "WRAPSEED-T05-DEEPEST"
    assert abs(wrap3b.R10_STATIC_GAP_TARGET_M - 3e-4) < 1e-18
    assert wrap3b.R10_ELEVATION_GRID_DEG == ((-10.0, 15.0), (-5.0, 15.0))
    assert wrap3b.R10_GATE_FAMILY_KEY == "WRAP"
    assert abs(wrap3b.R10_MIDDLE_PIP_WINDOW_RAD - 0.03) < 1e-18
    assert wrap3b.R10_MIDDLE_PIP_POINTS == 201
    assert abs(wrap3b.R10_MIDDLE_PIP_STEP_RAD - 3e-4) < 1e-18
    assert abs(wrap3b.R10_CONTACT_TOL_M - 2e-5) < 1e-18
    assert wrap3b.R10_PRELOAD_ANCHOR_STEP == 234
    assert wrap3b.R10_BUDGET_EPISODES == 6
    assert wrap3b.MIDDLE_PIP_Q17_IDX == 12
    pips = wrap3b.middle_pip_window(0.5)
    assert len(pips) == 201
    assert abs(pips[0] - 0.47) < 1e-12 and abs(pips[-1] - 0.53) < 1e-12
    # teacher.py must not know the R10 family (contract §10: no edits); the
    # plan view maps WRAP3B rows to the frozen WRAP support set.
    tsrc = Path(teacher.__file__).read_text(encoding="utf-8")
    assert "WRAP3B" not in tsrc
    row = {"id": "x", "family": "WRAP3B"}
    assert wrap3b.plan_candidate(row)["family"] == "WRAP"
    assert row["family"] == "WRAP3B"            # the view is a copy
    other = {"id": "y", "family": "WRAP3"}
    assert wrap3b.plan_candidate(other) is other
    # Frozen cfg carries no R10 constants.
    assert "R10_" not in Path(cfg.__file__).read_text(encoding="utf-8")


def test_wrap3b_scan_admissible_and_middle_engaged(wrap3b_scan):
    """Both registered rows are admissible and the middle pad is contacting."""
    scan = wrap3b_scan
    assert scan["family"] == "WRAP3B"
    assert scan["teacher_version"] == teacher.TEACHER_VERSIONS["v9"]
    ids = [r["id"] for r in scan["rows"]]
    assert ids == ["WRAP3B-Eneg10x15-C100", "WRAP3B-Eneg5x15-C100"]
    for row in scan["rows"]:
        assert row["admissible"] is True, row["reason_failures"]
        eng = row["middle_engagement"]
        gap_i = row["candidate"]["support_gaps_at_fraction_m"]["index"]
        assert eng["selected_pip_rad"] is not None
        assert abs(eng["selected_gap_m"] - gap_i) <= wrap3b.R10_CONTACT_TOL_M
        assert (cfg.GATE_SUPPORT_MIN_M - 1e-4 <= eng["selected_gap_m"]
                <= cfg.GATE_SUPPORT_MAX_M)
        # Engagement closes the +0.30 mm R6 design gap by pulling the pip.
        assert eng["selected_gap_m"] < 3.0e-4
        assert eng["pip0_rad"] < eng["selected_pip_rad"]
        # Thumb + middle (both at/below the equator) carry the grasp.
        elev = row["candidate"]["elevations_achieved_deg"]
        assert elev["thumb"] <= 0.0 and elev["middle"] <= 0.0
        assert row["candidate"]["table_clearance_closed_m"] \
            >= cfg.GATE_TABLE_MIN_M
        win = row["contact_window"]
        assert win["n_steps"] > 0
        assert win["table_min_m"] >= cfg.GATE_TABLE_MIN_M
        assert row["preflight"]["pass"] is True
        assert row["preflight"]["steps_equal_to_step_234"] is True
        for w in row["preflight"]["windows_by_target"].values():
            assert w["n_steps"] > 0
            assert w["table_min_m"] >= cfg.GATE_TABLE_MIN_M
    assert scan["ranked_ids"] == ids
    assert scan["screen_population_ids"] == ids


def test_wrap3b_selection_verification(wrap3b_scan, kin):
    scan = wrap3b_scan
    cands = wrap3b.build_wrap3b_candidate_table(scan)
    verif = wrap3b.verify_wrap3b_selection(
        kin, scan, cands, scan["screen_population_ids"])
    failed = [c["name"] for c in verif["checks"] if not c["pass"]]
    assert verif["pass"] is True, failed
    names = {c["name"] for c in verif["checks"]}
    for name in ("middle_pip_selection_reproduced",
                 "middle_contact_tolerance_met",
                 "population_rule_reproduced",
                 "plan_family_view_registered",
                 "two_supports_at_or_below_equator",
                 "frozen_cfg_untouched_by_r10"):
        assert name in names


def test_wrap3b_scan_deterministic(wrap3b_scan, kin):
    again = wrap3b.scan_wrap3b(kin)
    for old, new in zip(wrap3b_scan["rows"], again["rows"]):
        assert old["q17"] == new["q17"]
        assert (old["middle_engagement"]["selected_pip_rad"]
                == new["middle_engagement"]["selected_pip_rad"])
        assert (old["middle_engagement"]["selected_gap_m"]
                == new["middle_engagement"]["selected_gap_m"])
        assert old["admissible"] == new["admissible"]
    assert wrap3b_scan["ranked_ids"] == again["ranked_ids"]


def test_freeze_wrap3b_tool_registration():
    import importlib.util
    path = REPO / "scripts" / "mujoco_rl" / "pickup" / "freeze_wrap3b.py"
    spec = importlib.util.spec_from_file_location("freeze_wrap3b", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.CONTRACT_ID == "EXP-20261203-PICKUP-007"
    assert mod.PARENT_R6_DEFAULT == "20261202-1011_A0-pickup-static-r6"
    src = path.read_text(encoding="utf-8")
    for token in ("wrap3b_candidates", "r10_candidate_parameterization",
                  "EXP-20261203-PICKUP-007", "static branch C-1",
                  "metrology_self_test", "pickup-r10-freeze-manifest-1"):
        assert token in src


def test_a1_wrap3b_tool_parameterization():
    calib = _load_calib_r7()
    assert calib.CERT_SCHEMA_R10 == "pickup-static-cert-r10-1"
    assert calib.CONTRACT_ID_R10 == "EXP-20261203-PICKUP-007"
    # The R6/R7/R8/R9 defaults stay byte-identical.
    assert calib.CONTRACT_ID == "EXP-20261202-PICKUP-004"
    assert calib.CERT_SCHEMA_BY_VERSION == {
        "v7": "pickup-static-cert-r7-1",
        "v8": "pickup-static-cert-r7-1",
        "v9": "pickup-static-cert-r9-1",
    }
    src = (REPO / "scripts" / "mujoco_rl" / "pickup"
           / "calibrate_static_pose_r7.py").read_text(encoding="utf-8")
    assert 'choices=("wrap3", "wrap3b")' in src
    assert "wrap3b.plan_candidate" in src
    import inspect
    assert list(inspect.signature(calib.load_population).parameters) == [
        "setup", "family"]


def test_a1_load_population_wrap3b_rule():
    calib = _load_calib_r7()
    cand = {"id": "WRAP3B-X", "family": "WRAP3B", "static_feasible": True,
            "contact_capable": True,
            "middle_engagement": {"selected_pip_rad": 0.56}}
    setup = {
        "r10_candidate_parameterization": {
            "screen_population": {"ids": ["WRAP3B-X"]},
            "ranked_ids": ["WRAP3B-X"],
        },
        "wrap3b_candidates": [cand],
    }
    pop = calib.load_population(setup, "wrap3b")
    assert [c["id"] for c in pop] == ["WRAP3B-X"]
    bad = json.loads(json.dumps(setup))
    bad["wrap3b_candidates"][0]["middle_engagement"] = {
        "selected_pip_rad": None}
    with pytest.raises(RuntimeError):
        calib.load_population(bad, "wrap3b")
    with pytest.raises(RuntimeError):
        calib.load_population(setup, "wrap3")    # no R6 block present


def test_r6_frozen_files_untouched():
    """Every hash recorded by the current freeze still matches on disk.

    Before the R10 freeze this is the R6 table (contract §6.1: wrap3.py,
    teacher.py and the R6 frozen rows unchanged by R10); after it, the R10
    table (R6 rows carried forward + wrap3b.py).
    """
    import hashlib
    setup = _wrap3_setup()
    for key, row in setup["hashes"].items():
        got = hashlib.sha256((REPO / row["path"]).read_bytes()).hexdigest()
        assert got == row["sha256"], key


# ── Revision R11: single-candidate lift screen (contract PICKUP-008) ───────

R10_A1_SCAN_SHA = (
    "6e082d251a7c8bc4a57c5f14a534b3a41c6584cca083aac07d03b4011cb3bccf")
R10_TRIM_SHA = (
    "6e614ba49c3e1f3694962de756a1bdd920845d5dae0b39c447957d618ff4263e")
R10_PLAN_DIGEST = (
    "564fd70b53f4f54cd3a2ba0aaa9392c778331fda98965f79ae46bc8f96b80b30")


def test_run_screen_r11_registration():
    import importlib.util
    path = REPO / "scripts" / "mujoco_rl" / "pickup" / "run_screen.py"
    spec = importlib.util.spec_from_file_location("run_screen_r11", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.EPISODE_BUDGET["R11"] == 3
    assert mod.DEFAULT_TEACHER["R11"] == "v9"
    assert mod.REVISION_CONTRACT["R11"] == "EXP-20261210-PICKUP-008"
    assert mod.A1_CERT_SCHEMA["R11"] == "pickup-static-cert-r11-1"
    assert "R11" in mod.CONTRACT_STATUS
    assert mod.R11_EXPECTED_TRIM_SHA256 == R10_TRIM_SHA
    assert mod.R11_EXPECTED_G_STAR_M == 3.0e-4
    assert mod.R11_EXPECTED_PARENT_SCAN_SHA256 == R10_A1_SCAN_SHA
    assert mod.DEV_SEED == 91001
    assert tuple(map(tuple, mod.DEV_OFFSETS)) == (
        (0.0, 0.0), (0.002, 0.0), (0.0, 0.002))
    src = path.read_text(encoding="utf-8")
    for token in ("r11_candidate_parameterization", "r11_middle_contact_binding",
                  "r11_population_frozen", "r11_reproduction",
                  "static_cert_r11_before_episodes",
                  "episode_budget_r11_within_3",
                  "r11_parent_scan_sha", "r11_trim_sha",
                  "r11_plan_digest", "r11_selected_g", '"R11"'):
        assert token in src


def test_freeze_wrap3b_r11_registration():
    import importlib.util
    path = REPO / "scripts" / "mujoco_rl" / "pickup" / "freeze_wrap3b.py"
    spec = importlib.util.spec_from_file_location("freeze_wrap3b_r11", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.CONTRACT_ID == "EXP-20261203-PICKUP-007"
    assert mod.CONTRACT_ID_R11 == "EXP-20261210-PICKUP-008"
    assert mod.PARENT_R10_DEFAULT == "20261203-1724_A0-pickup-static-r10"
    assert mod.PARENT_R10_A1_DEFAULT == "20261203-1725_A1-static-pose-r10"
    assert mod.R10_FROZEN_SETUP_SHA256 == (
        "4fe05bffa8a62b7cb9aebffc2ef68fb6c36e0feb1f6231b82e6d14d7f32a8a52")
    assert mod.R10_A1_PRELOAD_SCAN_SHA256 == R10_A1_SCAN_SHA
    assert mod.R11_SCREEN_BUDGET_EPISODES == 3
    assert mod.R11_SCREEN_CANDIDATES == 1
    assert "passing g*" in mod.R11_POPULATION_RULE
    src = path.read_text(encoding="utf-8")
    for token in ("r11_candidate_parameterization", "EXP-20261210-PICKUP-008",
                  "parent_r10_a1", "selection_basis", "reproduction",
                  "--parent-r10-a1", "--candidates"):
        assert token in src


def test_a1_r11_tool_parameterization():
    calib = _load_calib_r7()
    assert calib.CERT_SCHEMA_R11 == "pickup-static-cert-r11-1"
    assert calib.CONTRACT_ID_R11 == "EXP-20261210-PICKUP-008"
    assert calib.PARENT_R10_A1_DEFAULT == "20261203-1725_A1-static-pose-r10"
    assert calib.R10_A1_SCAN_SHA256 == R10_A1_SCAN_SHA
    assert calib.R11_EXPECTED_TRIM_SHA256 == R10_TRIM_SHA
    assert calib.R11_EXPECTED_PLAN_DIGEST == R10_PLAN_DIGEST
    assert calib.R11_EXPECTED_SELECTED_G == 3.0e-4
    assert calib.R11_EXPECTED_PASS_MAP == {
        "1.500e-04": False, "2.200e-04": True, "3.000e-04": True}
    assert calib.R11_SCREEN_BUDGET == 3
    assert calib.R11_ROW_TOL == 1.0e-9
    import inspect
    assert list(inspect.signature(calib.load_population).parameters) == [
        "setup", "family"]
    src = (REPO / "scripts" / "mujoco_rl" / "pickup"
           / "calibrate_static_pose_r7.py").read_text(encoding="utf-8")
    for token in ("pickup-a1-r11-reproduction-1", "verify_r11_reproduction",
                  "r11_candidate_parameterization", "--parent-r10-a1",
                  "r11_reproduction"):
        assert token in src


def test_a1_load_population_r11_rule():
    calib = _load_calib_r7()
    cand_e = {"id": "WRAP3B-Eneg5x15-C100", "family": "WRAP3B",
              "static_feasible": True, "contact_capable": True,
              "middle_engagement": {"selected_pip_rad": 0.561639}}
    cand_a = {"id": "WRAP3B-Eneg10x15-C100", "family": "WRAP3B",
              "static_feasible": True, "contact_capable": True,
              "middle_engagement": {"selected_pip_rad": 0.55}}
    setup = {
        "r11_candidate_parameterization": {
            "screen_population": {"ids": ["WRAP3B-Eneg5x15-C100"]},
            "ranked_ids": ["WRAP3B-Eneg10x15-C100", "WRAP3B-Eneg5x15-C100"],
            "screen_candidates": 1,
            "selection_basis": {"ok": True},
            "reproduction": {"match": True},
        },
        "wrap3b_candidates": [cand_a, cand_e],
    }
    pop = calib.load_population(setup, "wrap3b")
    assert [c["id"] for c in pop] == ["WRAP3B-Eneg5x15-C100"]
    # Multi-id or empty-id populations are rejected outright; the stricter
    # "population == parent-scan passing rows" recomputation lives in
    # verify_r11_reproduction (A1 cert gate), not in load_population.
    bad = json.loads(json.dumps(setup))
    bad["r11_candidate_parameterization"]["screen_population"]["ids"] = [
        "WRAP3B-Eneg5x15-C100", "WRAP3B-Eneg10x15-C100"]
    with pytest.raises(RuntimeError):
        calib.load_population(bad, "wrap3b")
    bad = json.loads(json.dumps(setup))
    bad["r11_candidate_parameterization"]["screen_population"]["ids"] = [
        "WRAP3B-nope"]
    with pytest.raises(RuntimeError):
        calib.load_population(bad, "wrap3b")
    bad = json.loads(json.dumps(setup))
    bad["r11_candidate_parameterization"]["reproduction"]["match"] = False
    with pytest.raises(RuntimeError):
        calib.load_population(bad, "wrap3b")
    bad = json.loads(json.dumps(setup))
    bad["r11_candidate_parameterization"]["selection_basis"]["ok"] = False
    with pytest.raises(RuntimeError):
        calib.load_population(bad, "wrap3b")
    bad = json.loads(json.dumps(setup))
    bad["wrap3b_candidates"][1]["middle_engagement"]["selected_pip_rad"] = None
    with pytest.raises(RuntimeError):
        calib.load_population(bad, "wrap3b")
    with pytest.raises(RuntimeError):
        calib.load_population(setup, "wrap3")    # no R6 block present
