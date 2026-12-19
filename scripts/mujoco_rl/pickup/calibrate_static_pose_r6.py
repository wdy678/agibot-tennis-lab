#!/usr/bin/env python3
"""A1 static-pose certification for the R6 (WRAP3) command-layer trim.

Contract: ``EXP-20261202-PICKUP-003`` §6.  Zero research episodes.

This is a direct fork of ``calibrate_static_pose.py`` (R5, certified 2026-12-02
on the GIM3 population); the fixed-point algorithm, limits and gates are
byte-for-byte the same logic, only the population loader (WRAP3 rows from the
R6 frozen setup) and the tool-integrity self-test changed:

1. **metrology self-test (tool gate)**: before certifying anything, the tool
   rebuilds the GIM3-E40x30-C100 v5 plan with a zero trim and replays the
   prefix to plan step 144 with the ball parked far; the measured physical
   dwell gaps must reproduce the R5-certified R4 values (14.414/2.327/3.914 mm,
   tolerance 0.5 mm).  A mismatch is a tool/protocol error -- no candidate is
   certified and no episode may run.

For each frozen WRAP3 screen candidate this script then:

2. rebuilds the v4/v5 design plan (zero trim) and records its digest;
3. solves a fixed point at the dwell pose (and, only if the registered
   45-point sweep misses, at <= 3 alpha anchors): a static hold is commanded,
   the measured physical state is reduced to the waist-0 17-DOF model
   configuration whose palm pose matches the measured physical palm pose (the
   "achieved q17"), and the joint error to the frozen design pose is added to
   the arm command (<= 10 iterations, <= 0.02 rad per joint per iteration);
4. holds each of the 45 creep alphas statically (0.3 s transition + 0.2 s
   average) starting from the prefix-settled dwell state (plan steps 0-144
   replayed with the candidate trim), and records the achieved gaps / table
   clearance;
5. applies the registered gates (gap <= 1.0 mm at the three checkpoints,
   non-empty achieved window within +/- 2 control steps of the design window,
   table >= 5 mm) and freezes ``command_trim`` -- constant for a single anchor,
   otherwise piecewise-linear in alpha over <= 3 anchors.

Measurement setup (recorded in the certificate): the ball is parked at
``(1.6, 2.0, 1.0) m`` -- a free body under normal gravity and contact, > 0.3 m
from the hand and the table -- so every hold is measured with no ball in the
hand.  This is the only ball-state write in the whole R6 pipeline and it is
measurement-only (contract §6); no episode is created, counted or judged.

Tooling caveat (contract, pre-registered): ``PickupKinematics.apply()`` only
writes the 17 arm/hand joints and never resets the waist qpos; every apply()
here is preceded by explicitly zeroing the three waist joints, and physical
gaps are computed by *then* setting the measured waist and re-running
mj_kinematics.

Writes ``<out-root>/<run-id>/static_cert.json``, ``run.log`` and
``manifest.json``.  Exit code 0 = A1 passed (every candidate), 3 = A1 failed or
protocol error (no episode may run).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "source" / "agibot_tennis_lab"))

from agibot_tennis_lab.mujoco_envs.tasks import left_hand_pickup_cfg as cfg
from agibot_tennis_lab.mujoco_envs.tasks.left_hand_pickup import (
    LeftHandPickupEnv)
from agibot_tennis_lab.mujoco_envs.pickup import teacher
from agibot_tennis_lab.mujoco_envs.pickup.grasp_candidates import (
    PickupKinematics)

CONTRACT_ID = "EXP-20261202-PICKUP-003"
CERT_SCHEMA = "pickup-static-cert-r6-1"
RUN_ID_RE = __import__("re").compile(r"^\d{8}-\d{4}_[A-Za-z0-9._-]+$")

SUPPORTS = ("thumb", "index", "middle")
WAIST_NAMES = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")

# Registered protocol constants (contract §6).
FAR_BALL_XYZ = (1.6, 2.0, 1.0)
PREFIX_STEPS = 145           # approach 100 + closure 30 + dwell 15 (0..144)
TRANSITION_STEPS = 15        # 0.3 s at 50 Hz
AVERAGE_STEPS = 10           # 0.2 s
TRIM_LIMIT_RAD = 0.02        # per joint per iteration
MAX_ITERS = 10
CONVERGE_RAD = 5e-4          # fixed-point stop (engineering tolerance)
GAP_TOL_M = 1.0e-3           # gate A1.1
WINDOW_BAND_M = (-2.0e-3, 2.0e-3)   # gate A1.2 (frozen band)
WINDOW_SHIFT_STEPS = 2       # gate A1.2
TABLE_MIN_M = float(cfg.GATE_TABLE_MIN_M)   # gate A1.3
METRO_TOL_MM = 0.5           # gate A1.4 (tool self-test, setup-driven)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def command_trim_sha(trim):
    """Canonical SHA256 of one normalized ``command_trim`` dict."""
    return hashlib.sha256(json.dumps(
        trim, sort_keys=True, default=float).encode("utf-8")).hexdigest()


def clip_trim_step(delta, limit=TRIM_LIMIT_RAD):
    """Per-joint clamp of one fixed-point command increment (contract §5)."""
    return np.clip(np.asarray(delta, dtype=float), -float(limit), float(limit))


def first_window_step(rows, band=WINDOW_BAND_M):
    """First index whose three achieved gaps all sit inside the frozen band."""
    for i, row in enumerate(rows):
        g = row["gaps_m"]
        if all(band[0] <= g[n] <= band[1] for n in SUPPORTS):
            return i
    return None


def _rotvec(R):
    ang = np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    if ang < 1e-9:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0],
                     R[1, 0] - R[0, 1]]) / (2.0 * np.sin(ang))
    return axis * ang


def _jid(m, name):
    return int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name))


def waist_qadr(kin):
    return [int(kin.m.jnt_qposadr[_jid(kin.m, n)]) for n in WAIST_NAMES]


def set_state(kin, wadr, q17, waist=None):
    """Apply a 17-DOF state; waist is explicitly zeroed before every apply().

    ``waist=None`` evaluates the frozen 17-DOF model at ``waist_*=0``;
    otherwise the measured waist is written *after* apply() and the kinematics
    re-run, which is the R4 "physical arrival" convention.
    """
    for adr in wadr:
        kin.d.qpos[adr] = 0.0
    kin.apply(np.asarray(q17, dtype=float))
    if waist is not None:
        for adr, w in zip(wadr, waist):
            kin.d.qpos[adr] = float(w)
        mujoco.mj_kinematics(kin.m, kin.d)


def measure_gaps(kin, wadr, q17, waist=None):
    set_state(kin, wadr, q17, waist)
    gaps = {n: float(kin.surf(kin.support_geoms[n])[0]) for n in SUPPORTS}
    table = float(kin.table_clearance())
    return gaps, table


def hand_min_distance(env, kin, wadr, ball_xyz):
    d = env.data
    q17 = np.concatenate([np.asarray(d.qpos[env.arm_qadr], float),
                          np.asarray(d.qpos[env.hand_qadr], float)])
    waist = [float(d.qpos[adr]) for adr in
             [int(env.model.jnt_qposadr[_jid(env.model, n)])
              for n in WAIST_NAMES]]
    set_state(kin, wadr, q17, waist)
    dist = min(float(np.linalg.norm(kin.verts(g) - np.asarray(ball_xyz),
                                    axis=1).min() - kin.ball_radius)
               for g in kin.hand_geoms)
    return dist


def table_distance(ball_xyz):
    x0, x1, y0, y1 = cfg.TABLE_FOOTPRINT
    b = np.asarray(ball_xyz, dtype=float)
    dx = max(x0 - b[0], 0.0, b[0] - x1)
    dy = max(y0 - b[1], 0.0, b[1] - y1)
    dz = b[2] - cfg.TABLE_TOP_Z
    return float(np.sqrt(dx * dx + dy * dy + max(dz, 0.0) ** 2))


def ball_forbidden_contacts(env):
    """Ball contacts with the hand or the table (ball-floor is allowed)."""
    bad = 0
    table_geoms = env.table_geoms
    for ci in range(env.data.ncon):
        con = env.data.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        if env.ball_geom not in (g1, g2):
            continue
        other = g2 if g1 == env.ball_geom else g1
        body = int(env.model.geom_bodyid[other])
        if body in env.left_hand_bodies or other in table_geoms:
            bad += 1
    return bad


def new_env(plan, kin, wadr, log=None):
    """Fresh env with the candidate grasp attached and the ball parked far."""
    env = LeftHandPickupEnv()
    env.set_grasp({"q_hand_closed": np.asarray(plan["q_env_closed"],
                                               dtype=float)})
    env.reset(ball_offset_xy=(0.0, 0.0))
    d = env.data
    d.qpos[env.ball_qadr:env.ball_qadr + 3] = FAR_BALL_XYZ
    d.qpos[env.ball_qadr + 3:env.ball_qadr + 7] = (1.0, 0.0, 0.0, 0.0)
    d.qvel[env.ball_dadr:env.ball_dadr + 6] = 0.0
    mujoco.mj_forward(env.model, env.data)
    ball = np.asarray(d.qpos[env.ball_qadr:env.ball_qadr + 3], float)
    far = {
        "body": cfg.BALL_BODY,
        "xyz": [float(x) for x in ball],
        "hand_min_dist_m": hand_min_distance(env, kin, wadr, ball),
        "table_min_dist_m": table_distance(ball),
        "free_body": True,
        "qvel_zeroed": True,
    }
    if log is not None:
        log("    ball parked at %s: hand_min=%.3f m table_min=%.3f m" % (
            np.round(ball, 3).tolist(), far["hand_min_dist_m"],
            far["table_min_dist_m"]))
    if min(far["hand_min_dist_m"], far["table_min_dist_m"]) <= 0.3:
        raise RuntimeError("far ball placement violates the >0.3 m rule: %s"
                           % far)
    return env, far


def run_prefix(env, plan, trim, upto=PREFIX_STEPS):
    """Execute plan steps 0..upto-1; trim on the registered 100-189 window.

    Returns the raw (q17, waist) snapshot taken after plan step 144 (the R4
    dwell instant) or None if ``upto`` does not reach it.
    """
    q_arm = np.asarray(plan["q_arm"], dtype=float)
    snapshot = None
    for i in range(upto):
        step = plan["steps"][i]
        arm = np.asarray(step["arm"], dtype=float)
        alpha = float(step["alpha"])
        if i >= teacher.R5_TRIM_FIRST_STEP:
            arm = q_arm + teacher._trim_at_alpha(trim, alpha)
        env.step(np.concatenate([arm, [alpha]]))
        if i == PREFIX_STEPS - 1:
            d = env.data
            arr = [int(env.model.jnt_qposadr[_jid(env.model, n)])
                   for n in WAIST_NAMES]
            snapshot = (
                np.concatenate([np.asarray(d.qpos[env.arm_qadr], float),
                                np.asarray(d.qpos[env.hand_qadr], float)]),
                np.asarray([float(d.qpos[a]) for a in arr], float))
    return snapshot


def hold_static(env, arm_cmd, alpha):
    """0.3 s transition + 0.2 s average at a constant static command."""
    samples = {"arm": [], "hand": [], "waist": []}
    wadr = [int(env.model.jnt_qposadr[_jid(env.model, n)]) for n in WAIST_NAMES]
    action = np.concatenate([np.asarray(arm_cmd, dtype=float), [float(alpha)]])
    for i in range(TRANSITION_STEPS + AVERAGE_STEPS):
        env.step(action)
        if i >= TRANSITION_STEPS:
            d = env.data
            samples["arm"].append(np.asarray(d.qpos[env.arm_qadr], float))
            samples["hand"].append(np.asarray(d.qpos[env.hand_qadr], float))
            samples["waist"].append(np.asarray([float(d.qpos[a])
                                                for a in wadr], float))
    q17 = np.concatenate([np.mean(samples["arm"], axis=0),
                          np.mean(samples["hand"], axis=0)])
    waist = np.mean(samples["waist"], axis=0)
    return q17, waist


def fit_arm_to_palm(kin, wadr, hand_q, palm_p, palm_R, q_seed):
    """Best waist-0 arm configuration reproducing a measured physical palm pose.

    This is the "achieved q17 (arm)" of the contract: the measured physical
    palm pose is expressed in the frozen 17-DOF model at ``waist_*=0``.  The
    hand joints are held at their measured values, so the fitted 17-DOF state
    reproduces the measured hand geometry; the joint error against the frozen
    design pose is the fixed-point increment added to the arm command.

    ``apply()`` does not reset the waist qpos, so the three waist joints are
    explicitly zeroed before the fit (contract tooling caveat).
    """
    hand_q = np.asarray(hand_q, dtype=float)
    palm_p = np.asarray(palm_p, dtype=float)
    palm_R = np.asarray(palm_R, dtype=float)
    for adr in wadr:
        kin.d.qpos[adr] = 0.0
    lo, hi = kin.lo[:7], kin.hi[:7]

    def residual(q):
        kin.apply(np.concatenate([q, hand_q]))
        p = kin.d.xpos[kin.palm_body]
        R = kin.d.xmat[kin.palm_body].reshape(3, 3)
        rp = 200.0 * (p - palm_p)
        rr = 40.0 * _rotvec(palm_R.T @ R)
        margin = np.minimum(q - kin.jrange[:7, 0], kin.jrange[:7, 1] - q)
        rj = 5.0 * np.maximum(0.0, 0.02 - margin)
        return np.concatenate([rp, rr, rj])

    sol = least_squares(residual, np.clip(np.asarray(q_seed, float), lo, hi),
                        bounds=(lo, hi), max_nfev=200,
                        xtol=1e-14, ftol=1e-14, gtol=1e-14)
    q = np.asarray(sol.x, dtype=float)
    kin.apply(np.concatenate([q, hand_q]))
    pe = float(np.linalg.norm(kin.d.xpos[kin.palm_body] - palm_p))
    Re = kin.d.xmat[kin.palm_body].reshape(3, 3)
    re = float(np.linalg.norm(_rotvec(palm_R.T @ Re)))
    margin = np.minimum(q - kin.jrange[:7, 0], kin.jrange[:7, 1] - q)
    return q, {
        "pos_err_m": pe, "rot_err_rad": re, "nfev": int(sol.nfev),
        "status": int(sol.status), "min_joint_margin_rad": float(margin.min()),
    }


def intended_state(plan, alpha):
    q_env = np.asarray(plan["q_env_closed"], dtype=float)
    return np.concatenate([
        np.asarray(plan["q_arm"], dtype=float),
        cfg.HAND_OPEN + float(alpha) * (q_env - cfg.HAND_OPEN)])


def run_measurements(env, kin, wadr, plan, trim, alpha_pre, alpha_mid):
    """Prefix to the dwell, then the registered static holds.

    Order: dwell checkpoint, the 45 creep alphas (the window sweep), then the
    mid checkpoint (the only large alpha jump, given its own 0.3 s transition).
    Rows carry plan step indices: 145 + k for creep alpha k.
    """
    q_arm = np.asarray(plan["q_arm"], dtype=float)
    q_env = np.asarray(plan["q_env_closed"], dtype=float)

    def gaps_for(alpha, q17, waist):
        g_phys, tab = measure_gaps(kin, wadr, q17, waist)
        g0, _ = measure_gaps(kin, wadr, q17, None)
        g_int, tab_int = measure_gaps(
            kin, wadr, intended_state(plan, alpha), None)
        err = {n: g_phys[n] - g_int[n] for n in SUPPORTS}
        return {
            "alpha": float(alpha),
            "gaps_m": g_phys,
            "gaps_waist0_m": g0,
            "intended_gaps_m": g_int,
            "gap_err_m": err,
            "table_clearance_m": tab,
            "intended_table_clearance_m": tab_int,
            "waist_rad": {n: float(w) for n, w in zip(WAIST_NAMES, waist)},
            "ball_forbidden_contacts": ball_forbidden_contacts(env),
        }

    rows = {}
    # dwell checkpoint (prefix already ended with 15 dwell steps at alpha_pre)
    q17, waist = hold_static(
        env, q_arm + teacher._trim_at_alpha(trim, alpha_pre), alpha_pre)
    rows["dwell"] = gaps_for(alpha_pre, q17, waist)
    rows["dwell"]["step_index"] = PREFIX_STEPS - 1
    # 45 registered creep alphas: 145 + k is the plan step of alpha k
    sweep = []
    for k in range(teacher.R4_CREEP_STEPS):
        alpha = float(alpha_pre + (k + 1) / teacher.R4_CREEP_STEPS
                      * (float(plan["closure_fraction"]) - alpha_pre))
        q17, waist = hold_static(
            env, q_arm + teacher._trim_at_alpha(trim, alpha), alpha)
        row = gaps_for(alpha, q17, waist)
        row["k"] = int(k)
        row["step_index"] = int(PREFIX_STEPS + k)
        sweep.append(row)
    # mid checkpoint (registered (alpha_pre + 1) / 2); measured last because
    # it is the only large backwards alpha jump, with its own 0.3 s transition
    q17, waist = hold_static(
        env, q_arm + teacher._trim_at_alpha(trim, alpha_mid), alpha_mid)
    rows["mid"] = gaps_for(alpha_mid, q17, waist)
    rows["mid"]["step_index"] = None
    return rows, sweep


def evaluate_sweep(rows, sweep, design_window, alpha_pre):
    """Gates A1.1-A1.3 on one certified trim (contract §7)."""
    checkpoints = {
        "alpha_pre": rows["dwell"],
        "alpha_mid": rows["mid"],
        "alpha_one": sweep[-1],
    }
    cp = {}
    gap_ok = True
    for name, row in checkpoints.items():
        err = {n: abs(row["gap_err_m"][n]) for n in SUPPORTS}
        worst = float(max(err.values()))
        cp[name] = {"alpha": row["alpha"],
                    "worst_abs_gap_err_mm": worst * 1e3,
                    "per_finger_mm": {n: err[n] * 1e3 for n in SUPPORTS}}
        if worst > GAP_TOL_M:
            gap_ok = False
    first = first_window_step(sweep)
    first_step = int(sweep[first]["step_index"]) if first is not None else None
    shift = (int(abs(first_step - design_window["first_step"]))
             if first_step is not None
             and design_window.get("first_step") is not None else None)
    window_ok = (first is not None and shift is not None
                 and shift <= WINDOW_SHIFT_STEPS)
    win_rows = [r for r in sweep
                if all(WINDOW_BAND_M[0] <= r["gaps_m"][n] <= WINDOW_BAND_M[1]
                       for n in SUPPORTS)]
    table_min = (min(r["table_clearance_m"] for r in win_rows)
                 if win_rows else None)
    table_ok = (table_min is not None and table_min >= TABLE_MIN_M
                and rows["dwell"]["table_clearance_m"] >= TABLE_MIN_M)
    return {
        "checkpoints": cp,
        "gap_converged": bool(gap_ok),
        "window": {
            "first_index": first,
            "first_step": first_step,
            "design_first_step": design_window.get("first_step"),
            "shift_steps": shift,
            "n_window_steps": len(win_rows),
            "window_steps": [int(r["step_index"]) for r in win_rows],
            "table_min_m": table_min,
        },
        "window_ok": bool(window_ok),
        "table_ok": bool(table_ok),
        "pass": bool(gap_ok and window_ok and table_ok),
    }


def fixed_point(plan, kin, wadr, alpha_anchor, trim0, q_design, log, tag):
    """Static fixed point at one alpha anchor (contract §6, <= 10 iterations)."""
    trim = np.asarray(trim0, dtype=float).copy()
    q_arm = np.asarray(plan["q_arm"], dtype=float)
    trail = []
    for it in range(1, MAX_ITERS + 1):
        env, far = new_env(plan, kin, wadr, log=log)
        run_prefix(env, plan, {"mode": "constant", "trim": trim.tolist()})
        q17, waist = hold_static(
            env, q_arm + teacher._trim_at_alpha(
                {"mode": "constant", "trim": trim.tolist()}, alpha_anchor),
            alpha_anchor)
        set_state(kin, wadr, q17, waist)
        palm_p = kin.d.xpos[kin.palm_body].copy()
        palm_R = kin.d.xmat[kin.palm_body].reshape(3, 3).copy()
        q_fit, fit_meta = fit_arm_to_palm(kin, wadr, q17[7:], palm_p, palm_R,
                                          q_design)
        err = q_design - q_fit
        max_err = float(np.max(np.abs(err)))
        g_phys, tab = measure_gaps(kin, wadr, q17, waist)
        g_int, _ = measure_gaps(kin, wadr,
                                intended_state(plan, alpha_anchor), None)
        trail.append({
            "iteration": int(it),
            "trim_rad": trim.tolist(),
            "q_fit_rad": q_fit.tolist(),
            "q_err_rad": err.tolist(),
            "max_abs_q_err_rad": max_err,
            "palm_fit": fit_meta,
            "achieved_gaps_mm": {n: g_phys[n] * 1e3 for n in SUPPORTS},
            "intended_gaps_mm": {n: g_int[n] * 1e3 for n in SUPPORTS},
            "gap_err_mm": {n: (g_phys[n] - g_int[n]) * 1e3 for n in SUPPORTS},
            "table_clearance_mm": tab * 1e3,
            "ball_far": far,
            "ball_final_xyz": [float(x) for x in env.data.qpos[
                env.ball_qadr:env.ball_qadr + 3]],
            "ball_forbidden_contacts": ball_forbidden_contacts(env),
            "converged": bool(max_err <= CONVERGE_RAD),
        })
        log("    [%s] it=%d max|q_err|=%.6f rad gaps_err=%s mm" % (
            tag, it, max_err,
            np.round([(g_phys[n] - g_int[n]) * 1e3 for n in SUPPORTS], 3)
            .tolist()))
        if max_err <= CONVERGE_RAD:
            break
        if it < MAX_ITERS:
            trim = trim + clip_trim_step(err)
    return trim, trail


def load_population(setup):
    """Frozen R6 WRAP3 screen population (same rule as run_screen R6)."""
    meta = setup.get("r6_candidate_parameterization", {})
    ids = list(meta.get("screen_population", {}).get("ids", []))
    ranked = list(meta.get("ranked_ids", []))
    by_id = {c["id"]: c for c in setup.get("wrap3_candidates", [])}
    population = [by_id[i] for i in ids if i in by_id]
    ok = (0 < len(population) <= 2 and len(population) == len(ids)
          and ids == ranked[:2]
          and all(c["static_feasible"] and c["contact_capable"]
                  for c in population))
    if not ok:
        raise RuntimeError(
            "frozen WRAP3 screen population mismatch: ids=%s ranked[:2]=%s"
            % (ids, ranked[:2]))
    return population


def metrology_self_test(kin, wadr, setup, log):
    """Tool-integrity gate A1.4 (R6 form): replay the R5-certified GIM3 dwell.

    The R6 tool must first prove it still reproduces the physical R4 metrology
    on the GIM3 reference row (zero trim, prefix to plan step 144, far ball).
    Only the population loader and this self-test differ from the certified R5
    tool; a mismatch here means the measurement pipeline drifted.
    """
    block = setup.get("metrology_self_test") or {}
    row = block.get("candidate")
    ref = block.get("reference_mm") or {}
    if not row or not ref:
        raise RuntimeError(
            "R6 frozen setup lacks the metrology self-test reference")
    v4 = teacher.TEACHER_VERSIONS["v4"]
    v5 = teacher.TEACHER_VERSIONS["v5"]
    plan_v4 = teacher.build_plan(row, mode="candidate", kin=kin,
                                 teacher_version=v4)
    plan0 = teacher.build_plan(row, mode="candidate", kin=kin,
                               teacher_version=v5, command_trim=np.zeros(7))
    steps_equal = plan0["steps"] == plan_v4["steps"]
    env, far = new_env(plan0, kin, wadr, log=log)
    snap = run_prefix(env, plan0, {"mode": "constant", "trim": [0.0] * 7})
    if snap is None:
        raise RuntimeError("metrology prefix did not reach step %d"
                           % (PREFIX_STEPS - 1))
    q17_144, waist_144 = snap
    g144, tab144 = measure_gaps(kin, wadr, q17_144, waist_144)
    delta = {n: g144[n] * 1e3 - float(ref[n]) for n in SUPPORTS}
    out = {
        "candidate_id": row["id"],
        "r4_reference_mm": {n: float(ref[n]) for n in SUPPORTS},
        "measured_mm": {n: g144[n] * 1e3 for n in SUPPORTS},
        "delta_mm": delta,
        "tolerance_mm": METRO_TOL_MM,
        "table_clearance_mm": tab144 * 1e3,
        "snapshot_step": PREFIX_STEPS - 1,
        "zero_trim_v5_steps_equal_v4": bool(steps_equal),
        "ball_far": far,
        "final_ball_xyz": [float(x) for x in env.data.qpos[
            env.ball_qadr:env.ball_qadr + 3]],
        "final_forbidden_contacts": ball_forbidden_contacts(env),
        "pass": bool(steps_equal and all(abs(delta[n]) <= METRO_TOL_MM
                                         for n in SUPPORTS)),
    }
    log("[0b] metrology self-test %s: measured %s mm vs R5-certified %s mm "
        "(delta %s mm) -> %s" % (
            row["id"],
            {n: round(out["measured_mm"][n], 3) for n in SUPPORTS},
            {n: round(out["r4_reference_mm"][n], 3) for n in SUPPORTS},
            {n: round(delta[n], 3) for n in SUPPORTS},
            "PASS" if out["pass"] else "FAIL"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-root",
                    default=str(REPO / "artifacts" / "left_hand_pickup"))
    ap.add_argument("--a0-run", default=None,
                    help="A0 run directory name (default: newest run)")
    args = ap.parse_args()
    if not RUN_ID_RE.match(args.run_id):
        ap.error("run id must match YYYYMMDD-HHMM_<short-name>")
    out_root = Path(args.out_root)
    run_dir = out_root / args.run_id
    if run_dir.exists():
        ap.error("run directory already exists: %s" % run_dir)
    if args.a0_run:
        a0_path = out_root / args.a0_run / "frozen_setup.json"
    else:
        found = sorted(out_root.glob("*/frozen_setup.json"))
        if not found:
            ap.error("no frozen_setup.json under %s" % out_root)
        a0_path = found[-1]
    if not a0_path.is_file():
        ap.error("frozen setup not found: %s" % a0_path)
    setup = json.loads(a0_path.read_text(encoding="utf-8"))
    a0_run = a0_path.parent.name

    run_dir.mkdir(parents=True)
    log_file = open(run_dir / "run.log", "w", encoding="utf-8")

    def log(*parts):
        line = " ".join(str(p) for p in parts)
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    command = "cd %s && %s %s" % (
        REPO, sys.executable,
        " ".join([str(Path(__file__).relative_to(REPO))] + sys.argv[1:]))
    started = time.time()
    log("== A1 static-pose certification (contract %s, 0 episodes) ==" 
        % CONTRACT_ID)
    log("run_id:", args.run_id)
    log("command:", command)
    log("A0 frozen setup:", a0_path)

    env_facts = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
    }
    try:
        import scipy
        env_facts["scipy"] = scipy.__version__
    except Exception:  # pragma: no cover
        env_facts["scipy"] = None
    log("environment:", json.dumps(env_facts, default=str))

    # 0. frozen integrity ----------------------------------------------------
    frozen_rows = []
    for key, row in setup["hashes"].items():
        actual = sha256_file(REPO / row["path"])
        frozen_rows.append({"key": key, "path": row["path"],
                            "expected": row["sha256"], "actual": actual,
                            "ok": actual == row["sha256"]})
    frozen_ok = all(r["ok"] for r in frozen_rows)
    log("[0] frozen files: %d/%d unchanged since A0" % (
        sum(r["ok"] for r in frozen_rows), len(frozen_rows)))
    if not frozen_ok:
        log("[0] PROTOCOL ERROR: frozen files drifted; refusing to certify")

    tool_paths = {
        "calibrate_r6": "scripts/mujoco_rl/pickup/calibrate_static_pose_r6.py",
        "teacher": "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/"
                   "pickup/teacher.py",
        "grasp_candidates": "source/agibot_tennis_lab/agibot_tennis_lab/"
                            "mujoco_envs/pickup/grasp_candidates.py",
        "wrap3": "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/"
                 "pickup/wrap3.py",
        "cfg": "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/"
               "left_hand_pickup_cfg.py",
        "contract_r6": "docs/research_agent/contracts/"
                       "EXP-20261202-PICKUP-003-low-wrap-three-finger.md",
    }
    tool_hashes = {k: {"path": v, "sha256": sha256_file(REPO / v)}
                   for k, v in tool_paths.items()}
    log("[0] tool hashes:", json.dumps(tool_hashes, default=str))

    population = load_population(setup)
    log("[1] population:", [c["id"] for c in population])

    kin = PickupKinematics()   # fresh; waist explicitly zeroed on every apply
    wadr = waist_qadr(kin)
    v4 = teacher.TEACHER_VERSIONS["v4"]
    v5 = teacher.TEACHER_VERSIONS["v5"]

    cert = {
        "schema_version": CERT_SCHEMA,
        "contract_id": CONTRACT_ID,
        "run_id": args.run_id,
        "stage": "A1-static-pose-certification",
        "created_utc": utc_now(),
        "git_available": False,
        "command": command,
        "environment": env_facts,
        "a0_run": a0_run,
        "frozen_setup": str(a0_path.relative_to(REPO)),
        "frozen_setup_sha256": sha256_file(a0_path),
        "frozen_file_hashes": frozen_rows,
        "frozen_ok": bool(frozen_ok),
        "tool_hashes": tool_hashes,
        "protocol": {
            "ball_far_xyz_m": list(FAR_BALL_XYZ),
            "ball_far_rule": "free body, normal gravity and contact, >0.3 m "
                             "from hand and table; measurement only",
            "prefix_steps": PREFIX_STEPS,
            "transition_steps": TRANSITION_STEPS,
            "average_steps": AVERAGE_STEPS,
            "control_dt_s": cfg.CONTROL_DT,
            "trim_limit_rad": TRIM_LIMIT_RAD,
            "max_iterations": MAX_ITERS,
            "converge_rad": CONVERGE_RAD,
            "gap_tol_m": GAP_TOL_M,
            "window_band_m": list(WINDOW_BAND_M),
            "window_shift_steps": WINDOW_SHIFT_STEPS,
            "table_min_m": TABLE_MIN_M,
            "metrology_tol_mm": METRO_TOL_MM,
            "metrology_self_test_note":
                "R6 tool-integrity gate: the GIM3-E40x30-C100 reference row "
                "is replayed with zero trim to plan step 144 (far ball) and "
                "must reproduce the R5-certified R4 dwell gaps within 0.5 mm "
                "before any WRAP3 candidate is certified",
            "achieved_q17_note":
                "measured physical state reduced to the waist-0 17-DOF model "
                "configuration whose palm pose matches the measured physical "
                "palm pose (hand joints held at measured values); gaps are "
                "then evaluated on the measured physical state (achieved q17 "
                "+ measured waist), which is the R4 'physical arrival' "
                "convention used by the R5 certification",
            "trim_update": "command += clip(q_design - q_achieved_fit, "
                           "+-0.02 rad/joint), fresh env per iteration, "
                           "prefix 0-144 with the current trim",
            "sweep_warmup":
                "every certification session (fixed point and both sweeps) "
                "replays plan steps 0-144 -- approach + closure + 15-step "
                "dwell -- with the candidate trim on a fresh env before the "
                "registered static holds, so the holds start from the settled "
                "dwell state (contract §6; the jump-from-keyframe variant "
                "jams the low-wrap fingers on the table and was rejected in "
                "run 20261202-1014)",
        },
        "population": [c["id"] for c in population],
        "candidates": {},
    }

    overall = bool(frozen_ok)
    protocol_error = None
    # 0b. tool-integrity gate (metrology self-test) -------------------------
    try:
        cert["metrology_self_test"] = metrology_self_test(kin, wadr, setup,
                                                          log)
    except RuntimeError as exc:
        cert["metrology_self_test"] = {"pass": False,
                                       "error": str(exc)[:400]}
        overall = False
        protocol_error = "metrology self-test error: %s" % str(exc)[:200]
        log("[0b] PROTOCOL ERROR:", protocol_error)
    if not cert["metrology_self_test"].get("pass"):
        overall = False
        if protocol_error is None:
            protocol_error = ("metrology self-test failed: %s" %
                              cert["metrology_self_test"].get("delta_mm"))
            log("[0b] PROTOCOL ERROR:", protocol_error)
    for candidate in (population if overall else []):
        cid = candidate["id"]
        c = float(candidate["closure_fraction"])
        log("")
        log("== candidate %s (c=%.3f) ==" % (cid, c))
        if abs(c - 1.0) > 1e-12:
            raise RuntimeError(
                "A1 is registered on the frozen C100 population; got c=%.6f"
                % c)
        # Tooling caveat: apply() never resets the waist qpos, and the
        # metrology self-test leaves its *measured* waist in kin.d.  Plan
        # building / pre-flight certifies the intended geometry at the frozen
        # waist-0 model, so zero the waist explicitly first.
        for adr in wadr:
            kin.d.qpos[adr] = 0.0
        plan_v4 = teacher.build_plan(candidate, mode="candidate", kin=kin,
                                     teacher_version=v4)
        plan0 = teacher.build_plan(candidate, mode="candidate", kin=kin,
                                   teacher_version=v5,
                                   command_trim=np.zeros(7))
        if plan0["steps"] != plan_v4["steps"]:
            raise RuntimeError("zero-trim v5 plan differs from v4 for %s" % cid)
        design_digest = hashlib.sha256(json.dumps(
            plan_v4, sort_keys=True, default=float).encode("utf-8")).hexdigest()
        alpha_pre = float(plan0["preclose"]["alpha"])
        alpha_mid = 0.5 * (alpha_pre + 1.0)
        q_design = np.asarray(plan0["q_arm"], dtype=float)
        design_window = plan0["preflight"]["contact_window"]
        log("[2] design: alpha_pre=%.6f alpha_mid=%.6f digest=%s window=%s" % (
            alpha_pre, alpha_mid, design_digest[:16],
            {k: design_window.get(k) for k in
             ("n_steps", "first_step", "table_min_m")}))

        rec = {
            "alpha_pre": alpha_pre,
            "alpha_mid": alpha_mid,
            "closure_fraction": c,
            "design_plan_sha256": design_digest,
            "design_contact_window": design_window,
            "fixed_point": {},
            "ball_far_sessions": [],
        }

        # single anchor at alpha_pre --------------------------------------
        log("[3] fixed point at alpha_pre")
        trim1, trail1 = fixed_point(
            plan0, kin, wadr, alpha_pre, np.zeros(7), q_design, log, "pre")
        rec["fixed_point"]["pre"] = trail1

        def trim_in_range(trim_dict):
            pts = ([np.asarray(trim_dict["trim"], float)]
                   if trim_dict["mode"] == "constant"
                   else [np.asarray(a["trim"], float)
                         for a in trim_dict["anchors"]])
            qs = np.asarray([q_design + p for p in pts])
            return bool(np.all(qs >= kin.jrange[:7, 0])
                        and np.all(qs <= kin.jrange[:7, 1]))

        def certify(trim_dict, label):
            env, far = new_env(plan0, kin, wadr, log=log)
            # Contract §6 / run_measurements docstring: the registered static
            # holds are measured from the *settled* dwell state, i.e. after
            # replaying plan steps 0-144 with the candidate trim (the same
            # warm-up the fixed point uses).  Jumping straight to the pose
            # from the keyframe drives the low-wrap fingers through the table
            # and jams the wrist (R6 A1 run 20261202-1014 evidence), so the
            # prefix is mandatory, not cosmetic.
            snap = run_prefix(env, plan0, trim_dict)
            if snap is None:
                raise RuntimeError(
                    "certified sweep prefix did not reach step %d"
                    % (PREFIX_STEPS - 1))
            rows, sweep = run_measurements(env, kin, wadr, plan0, trim_dict,
                                           alpha_pre, alpha_mid)
            rec["ball_far_sessions"].append(
                {"label": label, "initial": far,
                 "final_ball_xyz": [float(x) for x in env.data.qpos[
                     env.ball_qadr:env.ball_qadr + 3]],
                 "final_forbidden_contacts": ball_forbidden_contacts(env)})
            return rows, sweep, evaluate_sweep(rows, sweep, design_window,
                                               alpha_pre)

        constant_trim = {"mode": "constant", "trim": trim1.tolist()}
        rows, sweep, gates1 = certify(constant_trim, "single-anchor")
        log("[4] single anchor sweep: %s" % json.dumps(
            {k: gates1[k] for k in ("gap_converged", "window_ok", "table_ok")}
            | {"window": gates1["window"]}, default=float))
        rec.setdefault("sweeps", {})["single_anchor"] = {
            "rows": sweep, "checkpoints": rows, "gates": gates1}

        final_trim = constant_trim
        final_gates = gates1
        if not gates1["pass"]:
            log("[5] single anchor misses the registered gates -> "
                "alpha-linear fallback (<= 3 anchors)")
            trims = {"pre": trim1}
            for name, a in (("mid", alpha_mid), ("one", 1.0)):
                log("[5] fixed point at alpha=%.6f (%s)" % (a, name))
                trims[name], trail = fixed_point(
                    plan0, kin, wadr, a, trim1, q_design, log, name)
                rec["fixed_point"][name] = trail
            anchors = [
                {"alpha": alpha_pre, "trim": trims["pre"].tolist()},
                {"alpha": alpha_mid, "trim": trims["mid"].tolist()},
                {"alpha": 1.0, "trim": trims["one"].tolist()},
            ]
            anchor_trim = {"mode": "alpha_linear", "anchors": anchors}
            rows2, sweep2, gates2 = certify(anchor_trim, "three-anchor")
            log("[5] three-anchor sweep: %s" % json.dumps(
                {k: gates2[k] for k in
                 ("gap_converged", "window_ok", "table_ok")}
                | {"window": gates2["window"]}, default=float))
            rec["sweeps"]["three_anchor"] = {
                "rows": sweep2, "checkpoints": rows2, "gates": gates2}
            final_trim = anchor_trim
            final_gates = gates2

        trim_sha = command_trim_sha(final_trim)
        in_range = trim_in_range(final_trim)
        if not in_range:
            log("[6] PROTOCOL ERROR: trimmed arm command outside joint range")
        rec["final"] = {
            "command_trim": final_trim,
            "command_trim_sha256": trim_sha,
            "arm_command_within_joint_range": in_range,
            "gates": final_gates,
            "pass": bool(final_gates["pass"] and in_range),
        }
        rec["pass"] = bool(frozen_ok and final_gates["pass"] and in_range)
        overall = overall and rec["pass"]
        cert["candidates"][cid] = rec
        log("[6] %s: %s (trim %s, sha %s)" % (
            cid, "PASS" if rec["pass"] else "FAIL",
            "constant" if final_trim["mode"] == "constant" else "alpha_linear",
            trim_sha[:16]))

    elapsed = time.time() - started
    cert["gates"] = {
        "frozen_ok": bool(frozen_ok),
        "protocol_error": protocol_error,
        "every_candidate_pass": bool(
            overall and len(cert["candidates"]) == len(population)
            and all(r["pass"] for r in cert["candidates"].values())),
        "elapsed_s": float(elapsed),
    }
    cert["pass"] = bool(cert["gates"]["every_candidate_pass"])
    cert["created_utc"] = utc_now()
    with open(run_dir / "static_cert.json", "w", encoding="utf-8") as f:
        json.dump(cert, f, indent=1, default=float)
    cert_sha = sha256_file(run_dir / "static_cert.json")
    manifest = {
        "schema_version": "pickup-a1-manifest-1",
        "contract_id": CONTRACT_ID,
        "run_id": args.run_id,
        "stage": "A1-static-pose-certification",
        "research_episodes": 0,
        "command": command,
        "environment": env_facts,
        "git_available": False,
        "a0_run": a0_run,
        "frozen_setup": str(a0_path.relative_to(REPO)),
        "frozen_setup_sha256": sha256_file(a0_path),
        "frozen_file_hashes": frozen_rows,
        "tool_hashes": tool_hashes,
        "static_cert_sha256": cert_sha,
        "pass": cert["pass"],
        "created_utc": cert["created_utc"],
        "elapsed_s": float(elapsed),
    }
    with open(run_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, default=float)
    log("[7] static cert written: %s sha256=%s" % (
        run_dir / "static_cert.json", cert_sha))
    log("[7] A1 %s; elapsed %.1f s; 0 episodes" % (
        "PASS" if cert["pass"] else "FAIL", elapsed))
    log_file.close()
    return 0 if cert["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
