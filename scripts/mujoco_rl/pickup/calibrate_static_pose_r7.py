#!/usr/bin/env python3
"""A1 static-pose certification for the R7/R8/R9/R10/R11 command-layer trim.

Contract: ``EXP-20261202-PICKUP-004`` §6 (v7, default),
``EXP-20261203-PICKUP-005`` §6 (v8 via ``--teacher-version v8
--contract-id EXP-20261203-PICKUP-005``), ``EXP-20261203-PICKUP-006`` §6
(v9 via ``--teacher-version v9 --contract-id EXP-20261203-PICKUP-006``),
``EXP-20261203-PICKUP-007`` §6 (R10/WRAP3B via ``--family wrap3b
--teacher-version v9 --contract-id EXP-20261203-PICKUP-007``; the population
is then read from the R10 freeze's ``r10_candidate_parameterization`` and the
cert schema is ``pickup-static-cert-r10-1``) or
``EXP-20261210-PICKUP-008`` §6 (R11/WRAP3B single-candidate via ``--family
wrap3b --teacher-version v9 --contract-id EXP-20261210-PICKUP-008``; the
population is then the pre-registered one-row shrink recorded in the R11
freeze's ``r11_candidate_parameterization`` and the cert schema is
``pickup-static-cert-r11-1``).  The free-space measurement protocol,
gates and the v9 preload scan are identical for every certified family.

The R11 run is *evidence-identical* to the parent R10 A1 run: same candidate
(Eneg5x15-C100), same 45-node sweep, same three checkpoints, same preload
scan rows.  In addition to certifying the trim, it must reproduce -- bit-for-
bit within the registered tolerance -- the parent R10 A1 evidence bound by
SHA256: the three preload scan rows (drift/forces/contacts/failures), the
constant trim SHA ``6e614ba4...``, the plan digest ``564fd70b...`` and the
selected g* = 0.30 mm (pass map 0.15: fail, 0.22/0.30: pass).  Any mismatch
is a protocol error: artifacts are still written, but the cert fails and no
screen may run.

The R8/v8 run is *measurement-identical* to R7: the v8 plan has the same
approach/closure/dwell/squeeze (steps 0-254) and the same trim window
100-254; the v8 gate window (255-274) and the 70-step lift lie after every
measured node, so the same 45-node sweep and the same three checkpoints
certify the same trim.  What differs is only the plan of record
(``teacher_plan.json``): it now carries the v8 ``lift_gate``/``trim_carry``
fields and must be reproduced bit-for-bit by the R8 screen.

The R9/v9 run keeps the same measurement protocol (steps 0-234 are byte-
identical across every v9 preload target) and adds the contract §6.2
preload machinery:

a. the step-234 stop checkpoint is now measured explicitly (the 45-node
   sweep skips step 234 and, unlike v7/v8, step 235 no longer commands
   ``alpha_stop`` -- it is the first ramp increment);
b. a **preload static scan** (measurement, not an episode): per candidate
   and per registered gap target g* in {0.15, 0.22, 0.30} mm the ball is
   placed once at the nominal dev-seed position, plan steps 0-254 are
   replayed, and the hand holds ``(q_arm + trim, alpha_preload)`` for 50
   more steps; gates are ball drift (ramp-start -> hold-end) <= 1.0 mm,
   all three support fingers in contact with last-25-step mean normal
   force >= 0.01 N each, table clearance >= 5 mm and ball-hand
   penetration <= 2 mm; the deepest passing g* is selected (all fail ->
   static branch C, exit 3, no screen);
c. a new free-space **preload-node checkpoint** (plan step 254,
   ``alpha_preload``) with the registered 1.0 mm gap-error gate;
d. the plan of record is rebuilt with the selected g* and carries the v9
   ``preload``/``trim_carry`` fields; the R9 screen must reproduce the
   digests bit-for-bit and select the same g*.

This is a direct fork of ``calibrate_static_pose_r6.py`` (R6, certified
2026-12-02 on the WRAP3 population); the fixed-point algorithm, limits, the
metrology self-test and the three checkpoint gates are the same logic, and the
population is the *byte-identical* R6 frozen setup.  What changes is the teacher
of record (v7 instead of v5) and therefore the measured alpha path:

1. the warm-up is still plan steps 0-144 (approach 100 + closure 30 + dwell 15)
   and the fixed point still anchors at the dwell pose ``alpha_pre``;
2. the registered 45-node sweep now walks the **v7 squeeze**: node k holds the
   plan alpha of step ``145 + (k*110)//45`` (k = 0..44), i.e. the coarse creep
   (75), the fine creep (15) and the settle (20) segments -- all steps where
   v7 commands the arm at the constant design pose ``q_arm`` plus the A1 trim
   (registered trim window 100-254);
3. checkpoints are ``alpha_pre``, ``alpha_mid = (alpha_pre + alpha_stop)/2``
   and ``alpha_stop`` (the v7 minimax stop node, recorded by the plan as
   ``preclose.alpha_stop``); the ``alpha = 1.0`` checkpoint of R5/R6 does not
   exist because v7 never commands it;
4. the achieved window entry is linearly interpolated between adjacent sweep
   nodes and converted to control steps on the registered coarse alpha rate
   (node spacing of ~2.4 steps is coarser than the 2-step gate), then compared
   to the design window first step within the frozen +/- 2-step tolerance;
5. a new **reject-only depth cap** gate: the achieved (physical) minimum
   support gap at ``alpha_stop`` must stay >= -1.0 mm -- the light-stop must not
   physically squeeze deeper than the registered design (+-0.13 mm) allows;
6. on success the tool rebuilds the two v7 plans with the certified trims and
   writes ``teacher_plan.json`` (plans + SHA256 digests) before any episode;
   the R7 screen must reproduce those digests bit-for-bit.

Measurement setup is unchanged from R5/R6: the ball is parked at
``(1.6, 2.0, 1.0) m`` -- a free body under normal gravity and contact, > 0.3 m
from the hand and the table -- so every hold is measured with no ball in the
hand.  This is the only ball-state write in the whole R7 pipeline and it is
measurement-only (contract §6); no episode is created, counted or judged.

Writes ``<out-root>/<run-id>/static_cert.json``, ``teacher_plan.json``,
``run.log`` and ``manifest.json`` (v9 additionally
``preload_scan.json``).  Exit code 0 = A1 passed (every candidate),
3 = A1 failed or protocol error (no episode may run).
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
from agibot_tennis_lab.mujoco_envs.pickup import teacher, wrap3b
from agibot_tennis_lab.mujoco_envs.pickup.grasp_candidates import (
    PickupKinematics)

CONTRACT_ID = "EXP-20261202-PICKUP-004"
CERT_SCHEMA = "pickup-static-cert-r7-1"
CERT_SCHEMA_BY_VERSION = {
    "v7": "pickup-static-cert-r7-1",
    "v8": "pickup-static-cert-r7-1",
    "v9": "pickup-static-cert-r9-1",
}
CERT_SCHEMA_R10 = "pickup-static-cert-r10-1"
CONTRACT_ID_R10 = "EXP-20261203-PICKUP-007"
CERT_SCHEMA_R11 = "pickup-static-cert-r11-1"
CONTRACT_ID_R11 = "EXP-20261210-PICKUP-008"
PARENT_R10_A1_DEFAULT = "20261203-1725_A1-static-pose-r10"
R10_A1_SCAN_SHA256 = (
    "6e082d251a7c8bc4a57c5f14a534b3a41c6584cca083aac07d03b4011cb3bccf")
R11_EXPECTED_TRIM_SHA256 = (
    "6e614ba49c3e1f3694962de756a1bdd920845d5dae0b39c447957d618ff4263e")
R11_EXPECTED_PLAN_DIGEST = (
    "564fd70b53f4f54cd3a2ba0aaa9392c778331fda98965f79ae46bc8f96b80b30")
R11_EXPECTED_SELECTED_G = 3.0e-4
R11_EXPECTED_PASS_MAP = {"1.500e-04": False, "2.200e-04": True,
                         "3.000e-04": True}
R11_SCREEN_BUDGET = 3
R11_ROW_TOL = 1.0e-9
RUN_ID_RE = __import__("re").compile(r"^\d{8}-\d{4}_[A-Za-z0-9._-]+$")
DEFAULT_R6_FREEZE = "20261202-1011_A0-pickup-static-r6"

SUPPORTS = ("thumb", "index", "middle")
WAIST_NAMES = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")

# Registered protocol constants (contract §6).
FAR_BALL_XYZ = (1.6, 2.0, 1.0)
WARMUP_STEPS = 145           # approach 100 + closure 30 + dwell 15 (0..144)
SQUEEZE_STEPS = (teacher.R7_COARSE_STEPS + teacher.R7_FINE_STEPS
                 + teacher.R7_SETTLE_STEPS)                     # 110
N_NODES = 45
NODE_STEPS = [WARMUP_STEPS + (k * SQUEEZE_STEPS) // N_NODES
              for k in range(N_NODES)]                 # 145..252
TRIM_WINDOW = (teacher.R7_TRIM_FIRST_STEP,
               teacher.R7_TRIM_FIRST_STEP + teacher.R7_TRIM_N_STEPS - 1)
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
STOP_DEPTH_MIN_M = -1.0e-3   # gate A1.5 (R7 reject-only depth cap)

# v9 preload protocol (contract EXP-20261203-PICKUP-006 §6.2).
PRELOAD_TARGETS_M = tuple(teacher.R9_PRELOAD_GAP_TARGETS_M)   # 0.15/0.22/0.30
PRELOAD_DRIFT_ANCHOR_STEP = 234   # ball state just before the 235-249 ramp
PRELOAD_CHECKPOINT_STEP = 254     # registered preload node (plan step)
PRELOAD_SCAN_HOLD_STEPS = 50      # static hold after the 0-254 replay
PRELOAD_FORCE_AVG_STEPS = 25      # mean normal force window at the hold end
PRELOAD_DRIFT_MAX_M = 1.0e-3      # scan gate: ball drift over ramp+hold
PRELOAD_FORCE_MIN_N = 0.01        # scan gate: per-finger mean normal force
PRELOAD_PENETRATION_MAX_M = float(cfg.SUCCESS_MAX_PENETRATION_M)
PRELOAD_SCAN_SCHEMA = "pickup-preload-scan-r9-1"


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


def plan_sha(plan):
    return hashlib.sha256(json.dumps(
        plan, sort_keys=True, default=float).encode("utf-8")).hexdigest()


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


def run_prefix(env, plan, trim, upto=WARMUP_STEPS, snapshot_step=None):
    """Execute plan steps 0..upto-1; trim on the registered 100-254 window.

    Returns the raw (q17, waist) snapshot taken after plan step
    ``snapshot_step`` (default: none).
    """
    q_arm = np.asarray(plan["q_arm"], dtype=float)
    snapshot = None
    for i in range(upto):
        step = plan["steps"][i]
        arm = np.asarray(step["arm"], dtype=float)
        alpha = float(step["alpha"])
        if i >= teacher.R7_TRIM_FIRST_STEP:
            arm = q_arm + teacher._trim_at_alpha(trim, alpha)
        env.step(np.concatenate([arm, [alpha]]))
        if snapshot_step is not None and i == snapshot_step:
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


def run_measurements(env, kin, wadr, plan, trim, alpha_pre, alpha_mid,
                     extra_stop=False):
    """Warm-up to the dwell, then the registered static holds.

    Order: dwell checkpoint, the 45 v7 squeeze nodes (the window sweep), the
    mid checkpoint (the only large backward alpha jump, given its own
    0.3 s transition), and -- v9 only -- an explicit ``alpha_stop`` hold:
    the 45-node ladder skips plan step 234 and, unlike v7/v8, v9 step 235
    already commands the first ramp increment, so the stop checkpoint cannot
    be recovered from the sweep rows.  Rows carry the registered plan step
    index of the node.
    """
    q_arm = np.asarray(plan["q_arm"], dtype=float)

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
    # dwell checkpoint (warm-up already ended with 15 dwell steps at alpha_pre)
    q17, waist = hold_static(
        env, q_arm + teacher._trim_at_alpha(trim, alpha_pre), alpha_pre)
    rows["dwell"] = gaps_for(alpha_pre, q17, waist)
    rows["dwell"]["step_index"] = WARMUP_STEPS - 1
    # 45 registered v7 squeeze nodes: the alpha commanded by the plan at the
    # node step (coarse -> fine -> settle, non-decreasing)
    sweep = []
    for k, step_i in enumerate(NODE_STEPS):
        alpha = float(plan["steps"][step_i]["alpha"])
        q17, waist = hold_static(
            env, q_arm + teacher._trim_at_alpha(trim, alpha), alpha)
        row = gaps_for(alpha, q17, waist)
        row["k"] = int(k)
        row["step_index"] = int(step_i)
        sweep.append(row)
    # mid checkpoint (registered (alpha_pre + alpha_stop) / 2); measured last
    # because it is the only large backward alpha jump, with its own 0.3 s
    # transition
    q17, waist = hold_static(
        env, q_arm + teacher._trim_at_alpha(trim, alpha_mid), alpha_mid)
    rows["mid"] = gaps_for(alpha_mid, q17, waist)
    rows["mid"]["step_index"] = None
    if extra_stop:
        alpha_stop = float(plan["preclose"]["alpha_stop"])
        q17, waist = hold_static(
            env, q_arm + teacher._trim_at_alpha(trim, alpha_stop), alpha_stop)
        rows["stop"] = gaps_for(alpha_stop, q17, waist)
        rows["stop"]["step_index"] = 234     # last fine-creep step commands it
    return rows, sweep


def _window_entry(design_window, plan, sweep):
    """Interpolated achieved window entry, in registered control steps.

    The sweep node spacing on the 110-step squeeze is up to 3 steps, coarser
    than the frozen +/- 2-step gate, so the entry alpha is linearly
    interpolated between the two adjacent nodes whose max achieved gap crosses
    the band ceiling, then converted to a (continuous) control step on the
    registered coarse alpha rate.
    """
    band_max = WINDOW_BAND_M[1]
    alpha_pre = float(plan["preclose"]["alpha"])
    a_fine = float(plan["preclose"]["alpha_fine_start"])
    da = (a_fine - alpha_pre) / teacher.R7_COARSE_STEPS
    maxg = [max(r["gaps_m"][n] for n in SUPPORTS) for r in sweep]
    if maxg[0] <= band_max:
        alpha_entry = float(sweep[0]["alpha"])
    else:
        j = next((j for j in range(len(sweep) - 1)
                  if maxg[j] > band_max >= maxg[j + 1]), None)
        if j is None:
            return {"alpha_entry": None, "step_entry": None,
                    "design_first_step": design_window.get("first_step"),
                    "shift_steps": None}
        g0, g1 = maxg[j], maxg[j + 1]
        w = (g0 - band_max) / (g0 - g1) if g0 > g1 else 0.0
        alpha_entry = float(sweep[j]["alpha"]
                            + w * (sweep[j + 1]["alpha"]
                                   - sweep[j]["alpha"]))
    design_first = design_window.get("first_step")
    if design_first is None:
        return {"alpha_entry": alpha_entry, "step_entry": None,
                "design_first_step": None, "shift_steps": None}
    alpha_design = alpha_pre + (design_first - WARMUP_STEPS + 1) * da
    step_entry = WARMUP_STEPS - 1 + (alpha_entry - alpha_pre) / da
    return {
        "alpha_entry": alpha_entry,
        "step_entry": float(step_entry),
        "alpha_design_first": float(alpha_design),
        "design_first_step": int(design_first),
        "shift_steps": float(abs(step_entry - design_first)),
    }


def evaluate_sweep(rows, sweep, design_window, plan, stop_row=None):
    """Gates A1.1-A1.5 on one certified trim (contract §8).

    ``stop_row`` overrides the sweep-node lookup at ``alpha_stop`` (v9
    measures the stop checkpoint explicitly because its 45-node ladder
    contains no node at ``alpha_stop``).
    """
    alpha_stop = float(plan["preclose"]["alpha_stop"])
    if stop_row is None:
        stop_row = next((r for r in sweep
                         if abs(r["alpha"] - alpha_stop) < 1e-12), None)
    if stop_row is None:
        raise RuntimeError(
            "sweep contains no node at the registered alpha_stop=%.9f"
            % alpha_stop)
    checkpoints = {
        "alpha_pre": rows["dwell"],
        "alpha_mid": rows["mid"],
        "alpha_stop": stop_row,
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
    entry = _window_entry(design_window, plan, sweep)
    shift = entry["shift_steps"]
    window_ok = (shift is not None
                 and shift <= float(WINDOW_SHIFT_STEPS))
    win_rows = [r for r in sweep
                if all(WINDOW_BAND_M[0] <= r["gaps_m"][n] <= WINDOW_BAND_M[1]
                       for n in SUPPORTS)]
    table_min = (min(r["table_clearance_m"] for r in win_rows)
                 if win_rows else None)
    table_ok = (table_min is not None and table_min >= TABLE_MIN_M
                and rows["dwell"]["table_clearance_m"] >= TABLE_MIN_M)
    depth = {
        "min_gap_m": float(min(stop_row["gaps_m"][n] for n in SUPPORTS)),
        "floor_m": float(STOP_DEPTH_MIN_M),
        "achieved_gaps_mm": {n: stop_row["gaps_m"][n] * 1e3
                             for n in SUPPORTS},
    }
    depth_ok = bool(depth["min_gap_m"] >= STOP_DEPTH_MIN_M)
    return {
        "checkpoints": cp,
        "gap_converged": bool(gap_ok),
        "window": {
            "first_index": first_window_step(sweep),
            "entry": entry,
            "n_window_steps": len(win_rows),
            "window_steps": [int(r["step_index"]) for r in win_rows],
            "table_min_m": table_min,
        },
        "window_ok": bool(window_ok),
        "table_ok": bool(table_ok),
        "stop_depth": depth,
        "stop_depth_ok": bool(depth_ok),
        "pass": bool(gap_ok and window_ok and table_ok and depth_ok),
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


# ── v9 preload machinery (contract EXP-20261203-PICKUP-006 §6.2) ───────────

def support_contact_snapshot(env):
    """Per-support-finger contact flag + peak normal force (N), this instant.

    Same ball-support contact pairs as ``teacher._support_forces``; the flag
    records pair presence (any normal force), so "all three fingers touch" is
    judged geometrically, and the force is the contact-frame normal (f[0]).
    """
    d = env.data
    out = {n: {"contact": False, "force_n": 0.0} for n in SUPPORTS}
    opp = env.support_body_ids["opposing"]
    role_by_body = {env.support_body_ids["thumb"]: "thumb",
                    opp[0]: "index", opp[1]: "middle"}
    f6 = np.zeros(6, dtype=np.float64)
    for ci in range(d.ncon):
        con = d.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        if env.ball_geom not in (g1, g2):
            continue
        other_body = int(env.model.geom_bodyid[
            g2 if g1 == env.ball_geom else g1])
        role = role_by_body.get(other_body)
        if role is None:
            continue
        out[role]["contact"] = True
        mujoco.mj_contactForce(env.model, d, ci, f6)
        out[role]["force_n"] = max(out[role]["force_n"], float(abs(f6[0])))
    return out


def select_preload_gap(scan_rows, targets=PRELOAD_TARGETS_M):
    """Deepest registered g* whose scan row passed; ``None`` = branch C."""
    passing = [g for g in targets if scan_rows[g]["pass"]]
    return max(passing) if passing else None


def preload_scan(candidate, plan, kin, wadr, trim, g, log):
    """One static preload scan (measurement, not an episode).

    Fresh env, ball at the nominal dev-seed position (offset (0, 0), placed
    once); plan steps 0-254 are replayed with the certified trim (the ramp
    anchor is the post-step-234 state), then the step-254 command
    (``q_arm + trim``, ``alpha_preload``) is held for 50 more steps.  Gates
    (contract §6.2b): ball drift from the ramp-start anchor <= 1.0 mm; all
    three support fingers in contact at the hold end with last-25-step mean
    normal force >= 0.01 N each; table clearance >= 5 mm; ball-hand
    penetration <= 2 mm.
    """
    if abs(float(plan["preload"]["gap_target_m"]) - float(g)) > 1e-12:
        raise RuntimeError("preload scan plan is not built at g*=%.3e" % g)
    env = LeftHandPickupEnv()
    env.set_grasp({"q_hand_closed": np.asarray(plan["q_env_closed"],
                                               dtype=float)})
    env.reset(ball_offset_xy=(0.0, 0.0))
    ball_start = np.asarray(env.data.qpos[env.ball_qadr:env.ball_qadr + 3],
                            dtype=float).copy()
    pen_max = 0.0
    ball_anchor = None
    for i in range(PRELOAD_CHECKPOINT_STEP + 1):
        step = plan["steps"][i]
        env.step(np.concatenate([np.asarray(step["arm"], dtype=float),
                                 [float(step["alpha"])]]))
        st = env.get_full_state()
        pen_max = max(pen_max,
                      float(st["contacts"]["ball_hand_penetration_m"]))
        if i == PRELOAD_DRIFT_ANCHOR_STEP:
            ball_anchor = np.asarray(
                env.data.qpos[env.ball_qadr:env.ball_qadr + 3],
                dtype=float).copy()
    if ball_anchor is None:
        raise RuntimeError("preload scan never reached the ramp anchor")
    last = plan["steps"][PRELOAD_CHECKPOINT_STEP]
    action = np.concatenate([np.asarray(last["arm"], dtype=float),
                             [float(last["alpha"])]])
    forces = {n: [] for n in SUPPORTS}
    for _ in range(PRELOAD_SCAN_HOLD_STEPS):
        env.step(action)
        st = env.get_full_state()
        pen_max = max(pen_max,
                      float(st["contacts"]["ball_hand_penetration_m"]))
        snap = support_contact_snapshot(env)
        for n in SUPPORTS:
            forces[n].append(snap[n]["force_n"])
    ball_end = np.asarray(env.data.qpos[env.ball_qadr:env.ball_qadr + 3],
                          dtype=float).copy()
    hold_end = support_contact_snapshot(env)
    d = env.data
    q17 = np.concatenate([np.asarray(d.qpos[env.arm_qadr], dtype=float),
                          np.asarray(d.qpos[env.hand_qadr], dtype=float)])
    wadr_env = [int(env.model.jnt_qposadr[_jid(env.model, n)])
                for n in WAIST_NAMES]
    waist = np.asarray([float(d.qpos[a]) for a in wadr_env], dtype=float)
    alpha_pre = float(plan["preload"]["alpha"])
    gaps_phys, tab = measure_gaps(kin, wadr, q17, waist)
    gaps_int, tab_int = measure_gaps(kin, wadr,
                                     intended_state(plan, alpha_pre), None)
    force_mean = {n: float(np.mean(forces[n][-PRELOAD_FORCE_AVG_STEPS:]))
                  for n in SUPPORTS}
    drift = float(np.linalg.norm(ball_end - ball_anchor))
    row = {
        "gap_target_m": float(g),
        "alpha_preload": alpha_pre,
        "drift_anchor_step": PRELOAD_DRIFT_ANCHOR_STEP,
        "scan_hold_steps": PRELOAD_SCAN_HOLD_STEPS,
        "ball_start_xyz": [float(x) for x in ball_start],
        "ball_anchor_xyz": [float(x) for x in ball_anchor],
        "ball_end_xyz": [float(x) for x in ball_end],
        "drift_m": drift,
        "hold_end": hold_end,
        "force_mean_last25_n": force_mean,
        "force_max_n": {n: float(np.max(forces[n])) for n in SUPPORTS},
        "table_clearance_m": tab,
        "intended_table_clearance_m": tab_int,
        "penetration_max_m": pen_max,
        "gaps_at_hold_end_m": gaps_phys,
        "intended_gaps_m": gaps_int,
        "gap_err_m": {n: gaps_phys[n] - gaps_int[n] for n in SUPPORTS},
        "ball_forbidden_contacts": int(ball_forbidden_contacts(env)),
    }
    violations = []
    if drift > PRELOAD_DRIFT_MAX_M:
        violations.append("drift %.3f mm > %.1f mm"
                          % (drift * 1e3, PRELOAD_DRIFT_MAX_M * 1e3))
    for n in SUPPORTS:
        if not hold_end[n]["contact"]:
            violations.append("hold end: no %s contact" % n)
        if force_mean[n] < PRELOAD_FORCE_MIN_N:
            violations.append("mean %s force %.4f N < %.2f N"
                              % (n, force_mean[n], PRELOAD_FORCE_MIN_N))
    if tab < TABLE_MIN_M:
        violations.append("table clearance %.2f mm < %.1f mm"
                          % (tab * 1e3, TABLE_MIN_M * 1e3))
    if pen_max > PRELOAD_PENETRATION_MAX_M:
        violations.append("penetration %.3f mm > %.1f mm"
                          % (pen_max * 1e3, PRELOAD_PENETRATION_MAX_M * 1e3))
    row["violations"] = violations
    row["pass"] = not violations
    log("    [scan] %s g*=%.2f mm alpha=%.6f drift=%.3f mm forces=%s N "
        "table=%.2f mm pen=%.3f mm -> %s" % (
            candidate["id"], g * 1e3, alpha_pre, drift * 1e3,
            {n: round(force_mean[n], 4) for n in SUPPORTS}, tab * 1e3,
            pen_max * 1e3,
            "PASS" if row["pass"] else "FAIL %s" % violations))
    return row


def preload_checkpoint(plan, kin, wadr, trim, log):
    """Free-space preload-node checkpoint (contract §6.2a, gate 1.0 mm).

    Same convention as the dwell/mid/stop checkpoints: the ball is parked
    far, the warm-up steps 0-144 are replayed with the certified trim, then
    the hand holds ``(q_arm + trim, alpha_preload)``; the achieved physical
    support gaps must match the waist-0 17-DOF intended gaps within
    ``GAP_TOL_M``, and the table clearance must stay >= 5 mm.
    """
    alpha_pre = float(plan["preload"]["alpha"])
    q_arm = np.asarray(plan["q_arm"], dtype=float)
    env, far = new_env(plan, kin, wadr, log=log)
    run_prefix(env, plan, trim)
    q17, waist = hold_static(
        env, q_arm + teacher._trim_at_alpha(trim, alpha_pre), alpha_pre)
    g_phys, tab = measure_gaps(kin, wadr, q17, waist)
    g_int, tab_int = measure_gaps(kin, wadr,
                                  intended_state(plan, alpha_pre), None)
    err = {n: g_phys[n] - g_int[n] for n in SUPPORTS}
    worst_mm = float(max(abs(v) for v in err.values())) * 1e3
    row = {
        "alpha": alpha_pre,
        "step_index": PRELOAD_CHECKPOINT_STEP,
        "gaps_m": g_phys,
        "intended_gaps_m": g_int,
        "gap_err_m": err,
        "worst_abs_gap_err_mm": worst_mm,
        "table_clearance_m": tab,
        "intended_table_clearance_m": tab_int,
        "ball_far": far,
        "final_ball_xyz": [float(x) for x in env.data.qpos[
            env.ball_qadr:env.ball_qadr + 3]],
        "final_forbidden_contacts": int(ball_forbidden_contacts(env)),
        "pass": bool(worst_mm <= GAP_TOL_M * 1e3 and tab >= TABLE_MIN_M),
    }
    log("    [checkpoint] preload node step %d alpha=%.6f gap_err=%s mm "
        "table=%.2f mm -> %s" % (
            PRELOAD_CHECKPOINT_STEP, alpha_pre,
            {n: round(err[n] * 1e3, 3) for n in SUPPORTS}, tab * 1e3,
            "PASS" if row["pass"] else "FAIL"))
    return row


def _compare_values(a, b, tol=R11_ROW_TOL, path="root", diffs=None):
    """Recursive numeric-tolerant JSON comparison (R11 reproduction only)."""
    if diffs is None:
        diffs = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                diffs.append("%s.%s: key presence %s vs %s" % (
                    path, k, k in a, k in b))
            else:
                _compare_values(a[k], b[k], tol, "%s.%s" % (path, k), diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append("%s: list length %d vs %d" % (path, len(a), len(b)))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                _compare_values(x, y, tol, "%s[%d]" % (path, i), diffs)
    elif (isinstance(a, bool) or isinstance(b, bool) or a is None
          or b is None or isinstance(a, str) or isinstance(b, str)):
        if a != b:
            diffs.append("%s: %r vs %r" % (path, a, b))
    else:
        a_f, b_f = float(a), float(b)
        if not (a_f == b_f
                or abs(a_f - b_f) <= tol * max(1.0, abs(a_f), abs(b_f))):
            diffs.append("%s: %.17g vs %.17g" % (path, a_f, b_f))
    return diffs


def verify_r11_reproduction(cert, plan_digests, parent_scan,
                            parent_scan_path, parent_scan_sha, parent_run,
                            log):
    """Contract EXP-20261210-PICKUP-008 §6: reproduce the parent R10 A1.

    Checks (protocol error on any failure, artifacts still written):
      a. the parent R10 A1 ``preload_scan.json`` SHA256 equals the registered
         ``6e082d25...`` (the reproduction is bound to that file);
      b. the §5 population rule recomputed independently from that scan
         selects exactly the frozen single R11 candidate and every other R10
         candidate has 0 passing g* rows;
      c. for the population candidate, the three scan rows are reproduced
         whole-row within ``R11_ROW_TOL`` (drift, forces, contacts, failure
         list, pass), the constant trim SHA equals ``6e614ba4...``, the plan
         digest equals ``564fd70b...``, the selected g* is 0.30 mm and the
         per-target pass map is {0.15: fail, 0.22: pass, 0.30: pass}.
    """
    pop_ids = list(cert.get("population") or [])
    parent_cands = (parent_scan or {}).get("candidates") or {}
    passing = sorted(
        cid for cid, rec in parent_cands.items()
        if any(bool(row.get("pass"))
               for row in (rec.get("rows") or {}).values()))
    others = [cid for cid in parent_cands if cid not in pop_ids]
    others_zero = all(
        not any(bool(row.get("pass"))
                for row in (parent_cands[cid].get("rows") or {}).values())
        for cid in others)
    rule_ok = bool(parent_scan_sha == R10_A1_SCAN_SHA256
                   and len(pop_ids) == 1
                   and pop_ids[0] in parent_cands
                   and passing == sorted(pop_ids)
                   and others_zero)
    out = {
        "schema": "pickup-a1-r11-reproduction-1",
        "parent_run": parent_run,
        "parent_scan": str(parent_scan_path.relative_to(REPO))
        if parent_scan_path is not None else None,
        "parent_scan_sha256": parent_scan_sha,
        "expected_scan_sha256": R10_A1_SCAN_SHA256,
        "scan_sha_ok": bool(parent_scan_sha == R10_A1_SCAN_SHA256),
        "population": pop_ids,
        "rule": {
            "passing_ids": passing,
            "other_candidates_zero_pass": bool(others_zero),
            "ok": rule_ok,
        },
        "per_candidate": {},
        "all_match": False,
    }
    log("[6r] R11 reproduction vs parent %s (scan sha256=%s %s)" % (
        parent_run, (parent_scan_sha or "")[:16],
        "OK" if out["scan_sha_ok"] else "MISMATCH"))
    log("[6r] population rule from parent scan: passing %s; frozen %s -> %s"
        % (passing, pop_ids, "OK" if rule_ok else "PROTOCOL ERROR"))
    matches = []
    for cid in pop_ids:
        rec = cert.get("candidates", {}).get(cid) or {}
        scan = rec.get("preload_scan") or {}
        rows_ours = scan.get("rows") or {}
        rows_parent = (parent_cands.get(cid) or {}).get("rows") or {}
        diffs = []
        if sorted(rows_ours) != sorted(rows_parent):
            diffs.append("target keys %s vs %s" % (
                sorted(rows_ours), sorted(rows_parent)))
        else:
            for g_key in sorted(rows_parent):
                diffs += _compare_values(rows_ours[g_key], rows_parent[g_key],
                                         R11_ROW_TOL, "rows.%s" % g_key)
        trim_sha = (rec.get("final") or {}).get("command_trim_sha256")
        plan_digest = plan_digests.get(cid)
        selected = scan.get("selected_gap_m")
        pass_map = {k: bool(v.get("pass"))
                    for k, v in sorted(rows_ours.items())}
        row = {
            "scan_rows_match": not diffs,
            "diffs": diffs[:20],
            "trim_sha256": trim_sha,
            "trim_match": trim_sha == R11_EXPECTED_TRIM_SHA256,
            "plan_digest": plan_digest,
            "plan_digest_match": plan_digest == R11_EXPECTED_PLAN_DIGEST,
            "selected_gap_m": selected,
            "selected_gap_match": bool(
                selected is not None
                and abs(float(selected) - R11_EXPECTED_SELECTED_G) <= 1e-12),
            "pass_map": pass_map,
            "pass_map_match": pass_map == R11_EXPECTED_PASS_MAP,
        }
        row["match"] = all(row[k] for k in (
            "scan_rows_match", "trim_match", "plan_digest_match",
            "selected_gap_match", "pass_map_match"))
        matches.append(row["match"])
        out["per_candidate"][cid] = row
        log("[6r] %s: rows=%s trim=%s plan=%s g*=%s pass-map=%s -> %s" % (
            cid,
            "MATCH" if row["scan_rows_match"] else "MISMATCH(%d)" % len(
                diffs),
            "MATCH" if row["trim_match"] else "MISMATCH",
            "MATCH" if row["plan_digest_match"] else "MISMATCH",
            "%.3f mm" % (selected * 1e3) if selected is not None else None,
            "MATCH" if row["pass_map_match"] else "MISMATCH",
            "MATCH" if row["match"] else "PROTOCOL ERROR"))
        for d in diffs[:20]:
            log("       DIFF", d)
    out["all_match"] = bool(
        out["scan_sha_ok"] and rule_ok and matches
        and len(matches) == len(pop_ids) and all(matches))
    log("[6r] R11 reproduction: %s" % (
        "MATCH" if out["all_match"] else "PROTOCOL ERROR"))
    return out


def load_population(setup, family="wrap3"):
    """Frozen screen population (same rule as run_screen R6/R10/R11).

    ``family="wrap3b"`` reads the R10/R11 freeze blocks
    (``wrap3b_candidates`` plus ``r10_candidate_parameterization`` or
    ``r11_candidate_parameterization``) and additionally requires the
    recorded middle-pip engagement; R11 adds the pre-registered single-
    candidate population rule (contract EXP-20261210-PICKUP-008 §5);
    ``wrap3`` keeps the R6 rule untouched.
    """
    if family == "wrap3b":
        if "r11_candidate_parameterization" in setup:
            meta = setup["r11_candidate_parameterization"]
            ids = list(meta.get("screen_population", {}).get("ids", []))
            ranked = list(meta.get("ranked_ids", []))
            by_id = {c["id"]: c for c in setup.get("wrap3b_candidates", [])}
            population = [by_id[i] for i in ids if i in by_id]
            basis = meta.get("selection_basis") or {}
            repro = meta.get("reproduction") or {}
            ok = (len(population) == 1 and len(population) == len(ids)
                  and ids[0] in ranked
                  and int(meta.get("screen_candidates", 0)) == 1
                  and basis.get("ok") is True
                  and repro.get("match") is True
                  and all(c.get("family") == "WRAP3B"
                          and c["static_feasible"] and c["contact_capable"]
                          and (c.get("middle_engagement") or {}).get(
                              "selected_pip_rad") is not None
                          for c in population))
            if not ok:
                raise RuntimeError(
                    "frozen R11 WRAP3B screen population mismatch: ids=%s "
                    "ranked=%s rule_ok=%s repro=%s" % (
                        ids, ranked, basis.get("ok"), repro.get("match")))
            return population
        meta = setup.get("r10_candidate_parameterization", {})
        ids = list(meta.get("screen_population", {}).get("ids", []))
        ranked = list(meta.get("ranked_ids", []))
        by_id = {c["id"]: c for c in setup.get("wrap3b_candidates", [])}
        population = [by_id[i] for i in ids if i in by_id]
        ok = (0 < len(population) <= 2 and len(population) == len(ids)
              and ids == ranked[:len(ids)]
              and all(c.get("family") == "WRAP3B"
                      and c["static_feasible"] and c["contact_capable"]
                      and (c.get("middle_engagement") or {}).get(
                          "selected_pip_rad") is not None
                      for c in population))
        if not ok:
            raise RuntimeError(
                "frozen WRAP3B screen population mismatch: ids=%s ranked=%s"
                % (ids, ranked))
        return population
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
    """Tool-integrity gate A1.4 (R7 form): replay the R5-certified GIM3 dwell.

    Same reference row, same v5 plan and same 0.5 mm tolerance as the R6 tool:
    the measurement pipeline must reproduce the R5-certified R4 dwell gaps
    (14.414/2.327/3.914 mm) before any WRAP3 candidate is certified.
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
    snap = run_prefix(env, plan0, {"mode": "constant", "trim": [0.0] * 7},
                      upto=WARMUP_STEPS, snapshot_step=WARMUP_STEPS - 1)
    if snap is None:
        raise RuntimeError("metrology prefix did not reach step %d"
                           % (WARMUP_STEPS - 1))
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
        "snapshot_step": WARMUP_STEPS - 1,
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
    ap.add_argument("--r6-freeze", default=DEFAULT_R6_FREEZE,
                    help="R6/R10/R11 freeze run directory name (population + "
                         "hashes)")
    ap.add_argument("--parent-r10-a1", default=PARENT_R10_A1_DEFAULT,
                    help="parent R10 A1 run directory name; required for the "
                         "R11 reproduction binding (EXP-20261210-PICKUP-008), "
                         "ignored by other contracts")
    ap.add_argument("--teacher-version", choices=("v7", "v8", "v9"),
                    default="v7",
                    help="teacher of record to certify (v7 = R7 contract, "
                         "v8 = R8 contract, v9 = R9/R10/R11 preload "
                         "contracts; the free-space measurement protocol is "
                         "identical)")
    ap.add_argument("--family", choices=("wrap3", "wrap3b"), default="wrap3",
                    help="frozen candidate family of record (wrap3 = "
                         "R6-R9 WRAP3 population, default; wrap3b = "
                         "R10/R11 middle-contact family, requires "
                         "--teacher-version v9 and --contract-id "
                         "EXP-20261203-PICKUP-007 or EXP-20261210-PICKUP-008)")
    ap.add_argument("--contract-id", default=CONTRACT_ID,
                    help="contract id written into the cert (default: %s; "
                         "use EXP-20261203-PICKUP-005 for v8, "
                         "EXP-20261203-PICKUP-006 for v9, "
                         "EXP-20261203-PICKUP-007 for --family wrap3b and "
                         "EXP-20261210-PICKUP-008 for the R11 single-"
                         "candidate wrap3b rerun)"
                         % CONTRACT_ID)
    args = ap.parse_args()
    if not RUN_ID_RE.match(args.run_id):
        ap.error("run id must match YYYYMMDD-HHMM_<short-name>")
    if args.teacher_version == "v9" and args.contract_id == CONTRACT_ID:
        ap.error("v9 is registered under EXP-20261203-PICKUP-006; pass "
                 "--contract-id EXP-20261203-PICKUP-006 explicitly")
    if args.family == "wrap3b":
        if args.teacher_version != "v9":
            ap.error("--family wrap3b is registered on --teacher-version v9 "
                     "only (the preload carry plan)")
        if args.contract_id not in (CONTRACT_ID_R10, CONTRACT_ID_R11):
            ap.error("--family wrap3b is registered under %s or %s"
                     % (CONTRACT_ID_R10, CONTRACT_ID_R11))
    elif args.contract_id in (CONTRACT_ID_R10, CONTRACT_ID_R11):
        ap.error("%s is the R10/R11 WRAP3B contract; pass --family wrap3b"
                 % args.contract_id)
    out_root = Path(args.out_root)
    run_dir = out_root / args.run_id
    if run_dir.exists():
        ap.error("run directory already exists: %s" % run_dir)
    a0_path = out_root / args.r6_freeze / "frozen_setup.json"
    if not a0_path.is_file():
        ap.error("R6 frozen setup not found: %s" % a0_path)
    r11 = args.contract_id == CONTRACT_ID_R11
    parent_scan_path = out_root / args.parent_r10_a1 / "preload_scan.json"
    if r11 and not parent_scan_path.is_file():
        ap.error("parent R10 A1 preload scan not found: %s" % parent_scan_path)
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
    log("== A1 %s%s static-pose certification (contract %s, 0 episodes) =="
        % (args.teacher_version,
           " (WRAP3B)" if args.family == "wrap3b" else "",
           args.contract_id))
    log("run_id:", args.run_id)
    log("command:", command)
    log("R6 frozen setup:", a0_path)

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
    log("[0] frozen files: %d/%d unchanged since A0 (via R6 freeze)" % (
        sum(r["ok"] for r in frozen_rows), len(frozen_rows)))
    if not frozen_ok:
        log("[0] PROTOCOL ERROR: frozen files drifted; refusing to certify")

    # 0c. R11 parent-A1 binding (contract EXP-20261210-PICKUP-008 §6) --------
    parent_scan = None
    parent_scan_sha = None
    parent_scan_ok = True
    if r11:
        parent_scan_sha = sha256_file(parent_scan_path)
        parent_scan_ok = parent_scan_sha == R10_A1_SCAN_SHA256
        parent_scan = json.loads(parent_scan_path.read_text(encoding="utf-8"))
        log("[0c] parent R10 A1 preload scan: %s sha256=%s %s" % (
            parent_scan_path, parent_scan_sha,
            "OK" if parent_scan_ok else
            "MISMATCH (expected %s)" % R10_A1_SCAN_SHA256))
        if not parent_scan_ok:
            log("[0c] PROTOCOL ERROR: parent R10 A1 scan drifted; the R11 "
                "reproduction cannot be bound")

    tool_paths = {
        "calibrate_r7": "scripts/mujoco_rl/pickup/calibrate_static_pose_r7.py",
        "teacher": "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/"
                   "pickup/teacher.py",
        "grasp_candidates": "source/agibot_tennis_lab/agibot_tennis_lab/"
                            "mujoco_envs/pickup/grasp_candidates.py",
        "wrap3": "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/"
                 "pickup/wrap3.py",
        "cfg": "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/"
               "left_hand_pickup_cfg.py",
    }
    if args.family == "wrap3b":
        tool_paths["wrap3b"] = ("source/agibot_tennis_lab/agibot_tennis_lab/"
                                "mujoco_envs/pickup/wrap3b.py")
        if r11:
            tool_paths["contract_r11"] = (
                "docs/research_agent/contracts/"
                "EXP-20261210-PICKUP-008-single-candidate-lift.md")
            tool_paths["parent_r10_a1_preload_scan"] = str(
                parent_scan_path.relative_to(REPO))
        else:
            tool_paths["contract_r10"] = ("docs/research_agent/contracts/"
                                          "EXP-20261203-PICKUP-007-middle-"
                                          "contact-wedge.md")
    if args.teacher_version == "v8":
        tool_paths["contract_r8"] = ("docs/research_agent/contracts/"
                                     "EXP-20261203-PICKUP-005-grasp-verified-"
                                     "lift.md")
    elif args.teacher_version == "v9":
        if args.family != "wrap3b":   # R10 contract recorded above
            tool_paths["contract_r9"] = ("docs/research_agent/contracts/"
                                         "EXP-20261203-PICKUP-006-preload-carry-"
                                         "lift.md")
    else:
        tool_paths["contract_r7"] = ("docs/research_agent/contracts/"
                                     "EXP-20261202-PICKUP-004-force-managed-"
                                     "light-stop.md")
        tool_paths["probe_r7"] = ("scripts/mujoco_rl/pickup/"
                                  "probe_r7_geometry.py")
        probe_json = out_root / "20261202-1058_A0-pickup-probe-r7b" \
            / "geometry_probe.json"
        if probe_json.is_file():
            tool_paths["probe_r7_json"] = str(probe_json.relative_to(REPO))
    tool_hashes = {k: {"path": v, "sha256": sha256_file(REPO / v)}
                   for k, v in tool_paths.items()}
    log("[0] tool hashes:", json.dumps(tool_hashes, default=str))

    population = load_population(setup, args.family)
    log("[1] population (byte-identical to %s freeze):" % (
        "R11" if r11 else "R10" if args.family == "wrap3b" else "R6"),
        [c["id"] for c in population])

    kin = PickupKinematics()   # fresh; waist explicitly zeroed on every apply
    wadr = waist_qadr(kin)
    tver = teacher.TEACHER_VERSIONS[args.teacher_version]
    stage = "A1-static-pose-certification-%s" % args.teacher_version
    cert_schema = (
        CERT_SCHEMA_R11 if r11 else
        CERT_SCHEMA_R10 if args.family == "wrap3b"
        else CERT_SCHEMA_BY_VERSION[args.teacher_version])

    def plan_view(cand):
        """Teacher-plan family view: WRAP3B rows are built from a plain-data
        WRAP view (teacher.py must not change, contract §10); every other
        family passes through untouched (v7/v8/v9 regression)."""
        return (wrap3b.plan_candidate(cand) if args.family == "wrap3b"
                else cand)

    cert = {
        "schema_version": cert_schema,
        "contract_id": args.contract_id,
        "run_id": args.run_id,
        "stage": stage,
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
        "teacher_version": tver,
        "protocol": {
            "ball_far_xyz_m": list(FAR_BALL_XYZ),
            "ball_far_rule": "free body, normal gravity and contact, >0.3 m "
                             "from hand and table; measurement only",
            "warmup_steps": WARMUP_STEPS,
            "squeeze_steps": SQUEEZE_STEPS,
            "node_steps": NODE_STEPS,
            "node_rule": "145 + (k*110)//45, k=0..44",
            "trim_window_steps": list(TRIM_WINDOW),
            "transition_steps": TRANSITION_STEPS,
            "average_steps": AVERAGE_STEPS,
            "control_dt_s": cfg.CONTROL_DT,
            "trim_limit_rad": TRIM_LIMIT_RAD,
            "max_iterations": MAX_ITERS,
            "converge_rad": CONVERGE_RAD,
            "gap_tol_m": GAP_TOL_M,
            "window_band_m": list(WINDOW_BAND_M),
            "window_shift_steps": WINDOW_SHIFT_STEPS,
            "window_entry_rule":
                "linear interpolation of the max-achieved-gap band crossing "
                "between adjacent sweep nodes, converted to control steps on "
                "the registered coarse alpha rate",
            "table_min_m": TABLE_MIN_M,
            "stop_depth_min_m": STOP_DEPTH_MIN_M,
            "metrology_tol_mm": METRO_TOL_MM,
            "metrology_self_test_note":
                "R7 tool-integrity gate: the GIM3-E40x30-C100 reference row "
                "is replayed with zero trim (v5 plan) to plan step 144 (far "
                "ball) and must reproduce the R5-certified R4 dwell gaps "
                "within 0.5 mm before any WRAP3 candidate is certified",
            "achieved_q17_note":
                "measured physical state reduced to the waist-0 17-DOF model "
                "configuration whose palm pose matches the measured physical "
                "palm pose (hand joints held at measured values); gaps are "
                "then evaluated on the measured physical state (achieved q17 "
                "+ measured waist), which is the R4 'physical arrival' "
                "convention used by the R5/R6 certification",
            "trim_update": "command += clip(q_design - q_achieved_fit, "
                           "+-0.02 rad/joint), fresh env per iteration, "
                           "prefix 0-144 with the current trim",
            "sweep_warmup":
                "every certification session replays plan steps 0-144 -- "
                "approach + closure + 15-step dwell -- with the candidate "
                "trim on a fresh env before the registered static holds",
            "fallback":
                "if the single alpha_pre anchor misses the gates, fixed "
                "points at alpha_mid and alpha_stop are solved and the trim "
                "is frozen as piecewise-linear over <=3 anchors (same "
                "mechanism as R5/R6; not a research variable)",
        },
        "population": [c["id"] for c in population],
        "candidates": {},
    }
    if args.family == "wrap3b":
        cert["candidate_family"] = "WRAP3B"
    if r11:
        cert["parent_r10_a1"] = {
            "run": args.parent_r10_a1,
            "preload_scan": str(parent_scan_path.relative_to(REPO)),
            "preload_scan_sha256": parent_scan_sha,
            "expected_scan_sha256": R10_A1_SCAN_SHA256,
        }
    if args.teacher_version == "v9":
        cert["protocol"].update({
            "preload_gap_targets_m": list(PRELOAD_TARGETS_M),
            "preload_ramp_steps": teacher.R9_PRELOAD_RAMP_STEPS,
            "preload_hold_steps": teacher.R9_PRELOAD_HOLD_STEPS,
            "preload_checkpoint_step": PRELOAD_CHECKPOINT_STEP,
            "preload_checkpoint_rule":
                "explicit alpha_stop row (the 45-node ladder skips step 234) "
                "plus a free-space hold at alpha_preload whose achieved "
                "physical support gaps must match the waist-0 17-DOF intended "
                "gaps within the 1.0 mm checkpoint gate (ball parked far)",
            "preload_scan_rule":
                "per candidate and per registered g*: fresh env, ball at the "
                "nominal dev-seed position (offset (0,0), placed once), plan "
                "steps 0-254 replayed with the certified trim, then the "
                "step-254 command held for 50 more steps; measurement only",
            "preload_scan_drift_max_m": PRELOAD_DRIFT_MAX_M,
            "preload_scan_force_min_n": PRELOAD_FORCE_MIN_N,
            "preload_scan_force_avg_steps": PRELOAD_FORCE_AVG_STEPS,
            "preload_scan_penetration_max_m": PRELOAD_PENETRATION_MAX_M,
            "preload_selection":
                "deepest registered g* whose scan passes every gate; no "
                "passing target = static branch C (exit 3, no screen)",
        })

    overall = bool(frozen_ok and parent_scan_ok)
    protocol_error = None
    if not parent_scan_ok:
        protocol_error = "parent R10 A1 preload scan missing or drifted"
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
    plans_final = {}
    plan_digests = {}
    for candidate in (population if overall else []):
        cid = candidate["id"]
        c = float(candidate["closure_fraction"])
        log("")
        log("== candidate %s (c=%.3f) ==" % (cid, c))
        if abs(c - 1.0) > 1e-12:
            raise RuntimeError(
                "A1 %s is registered on the frozen C100 population; got "
                "c=%.6f" % (args.teacher_version, c))
        # Tooling caveat: apply() never resets the waist qpos, and the
        # metrology self-test leaves its *measured* waist in kin.d.  Plan
        # building / pre-flight certifies the intended geometry at the frozen
        # waist-0 model, so zero the waist explicitly first.
        for adr in wadr:
            kin.d.qpos[adr] = 0.0
        plan_kwargs = {}
        if args.teacher_version == "v9":
            plan_kwargs["preload_gap_m"] = PRELOAD_TARGETS_M[0]
        plan0 = teacher.build_plan(plan_view(candidate), mode="candidate",
                                   kin=kin,
                                   teacher_version=tver,
                                   command_trim=np.zeros(7), **plan_kwargs)
        if args.teacher_version == "v8":
            # R8 contract §6: the plan of record must carry the gate and the
            # trim-carry declaration before any measurement.
            if not (plan0.get("lift_gate") and plan0.get("trim_carry")):
                raise RuntimeError("v8 plan lacks lift_gate/trim_carry")
        if args.teacher_version == "v9":
            # R9 contract §6.2a: the plan of record must carry the preload
            # node and the trim-carry declaration before any measurement, and
            # every measured node (0-234) must be independent of g*.
            if not (plan0.get("preload") and plan0.get("trim_carry")):
                raise RuntimeError("v9 plan lacks preload/trim_carry")
            if "lift_gate" in plan0:
                raise RuntimeError("v9 plan must not carry a lift_gate")
            for g_alt in PRELOAD_TARGETS_M[1:]:
                alt = teacher.build_plan(
                    plan_view(candidate), mode="candidate", kin=kin,
                    teacher_version=tver, command_trim=np.zeros(7),
                    preload_gap_m=g_alt)
                if alt["steps"][:PRELOAD_DRIFT_ANCHOR_STEP + 1] != \
                        plan0["steps"][:PRELOAD_DRIFT_ANCHOR_STEP + 1]:
                    raise RuntimeError(
                        "v9 steps 0-%d differ across preload targets"
                        % PRELOAD_DRIFT_ANCHOR_STEP)
            log("[2] v9 build additivity: steps 0-%d identical across "
                "g*=%s mm" % (PRELOAD_DRIFT_ANCHOR_STEP,
                              [g * 1e3 for g in PRELOAD_TARGETS_M]))
        design_digest = plan_sha(plan0)
        alpha_pre = float(plan0["preclose"]["alpha"])
        alpha_fine = float(plan0["preclose"]["alpha_fine_start"])
        alpha_stop = float(plan0["preclose"]["alpha_stop"])
        alpha_mid = 0.5 * (alpha_pre + alpha_stop)
        q_design = np.asarray(plan0["q_arm"], dtype=float)
        design_window = plan0["preflight"]["contact_window"]
        if not (alpha_pre < alpha_mid < alpha_stop):
            raise RuntimeError("%s checkpoint order broken: %f %f %f"
                               % (args.teacher_version, alpha_pre, alpha_mid,
                                  alpha_stop))
        log("[2] design: alpha_pre=%.6f fine=%.6f mid=%.6f stop=%.6f "
            "digest=%s window=%s" % (
                alpha_pre, alpha_fine, alpha_mid, alpha_stop,
                design_digest[:16],
                {k: design_window.get(k) for k in
                 ("n_steps", "first_step", "table_min_m")}))
        log("[2] design gaps at stop: %s mm (max|gap|=%.3f mm)" % (
            {n: round(v * 1e3, 3)
             for n, v in plan0["preclose"]["gaps_at_stop_m"].items()},
            plan0["preclose"]["max_abs_gap_at_stop_m"] * 1e3))

        rec = {
            "alpha_pre": alpha_pre,
            "alpha_fine_start": alpha_fine,
            "alpha_mid": alpha_mid,
            "alpha_stop": alpha_stop,
            "closure_fraction": c,
            "design_plan_sha256": design_digest,
            "design_contact_window": design_window,
            "design_gaps_at_stop_mm": {
                n: v * 1e3
                for n, v in plan0["preclose"]["gaps_at_stop_m"].items()},
            "fixed_point": {},
            "ball_far_sessions": [],
        }
        if args.teacher_version == "v9":
            rec["preload_scan"] = {}
            rec["preload_checkpoint"] = None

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
            # Contract §6: the registered static holds are measured from the
            # *settled* dwell state, i.e. after replaying plan steps 0-144
            # with the candidate trim (the same warm-up the fixed point uses).
            run_prefix(env, plan0, trim_dict)
            rows, sweep = run_measurements(
                env, kin, wadr, plan0, trim_dict, alpha_pre, alpha_mid,
                extra_stop=(args.teacher_version == "v9"))
            rec["ball_far_sessions"].append(
                {"label": label, "initial": far,
                 "final_ball_xyz": [float(x) for x in env.data.qpos[
                     env.ball_qadr:env.ball_qadr + 3]],
                 "final_forbidden_contacts": ball_forbidden_contacts(env)})
            return rows, sweep, evaluate_sweep(rows, sweep, design_window,
                                               plan0,
                                               stop_row=rows.get("stop"))

        constant_trim = {"mode": "constant", "trim": trim1.tolist()}
        rows, sweep, gates1 = certify(constant_trim, "single-anchor")
        log("[4] single anchor sweep: %s" % json.dumps(
            {k: gates1[k] for k in ("gap_converged", "window_ok", "table_ok",
                                    "stop_depth_ok")}
            | {"window_entry": gates1["window"]["entry"],
               "stop_depth": gates1["stop_depth"]}, default=float))
        rec.setdefault("sweeps", {})["single_anchor"] = {
            "rows": sweep, "checkpoints": rows, "gates": gates1}

        final_trim = constant_trim
        final_gates = gates1
        if not gates1["pass"]:
            log("[5] single anchor misses the registered gates -> "
                "alpha-linear fallback (<= 3 anchors)")
            trims = {"pre": trim1}
            for name, a in (("mid", alpha_mid), ("stop", alpha_stop)):
                log("[5] fixed point at alpha=%.6f (%s)" % (a, name))
                trims[name], trail = fixed_point(
                    plan0, kin, wadr, a, trim1, q_design, log, name)
                rec["fixed_point"][name] = trail
            anchors = [
                {"alpha": alpha_pre, "trim": trims["pre"].tolist()},
                {"alpha": alpha_mid, "trim": trims["mid"].tolist()},
                {"alpha": alpha_stop, "trim": trims["stop"].tolist()},
            ]
            anchor_trim = {"mode": "alpha_linear", "anchors": anchors}
            rows2, sweep2, gates2 = certify(anchor_trim, "three-anchor")
            log("[5] three-anchor sweep: %s" % json.dumps(
                {k: gates2[k] for k in
                 ("gap_converged", "window_ok", "table_ok", "stop_depth_ok")}
                | {"window_entry": gates2["window"]["entry"],
                   "stop_depth": gates2["stop_depth"]}, default=float))
            rec["sweeps"]["three_anchor"] = {
                "rows": sweep2, "checkpoints": rows2, "gates": gates2}
            final_trim = anchor_trim
            final_gates = gates2

        trim_sha = command_trim_sha(final_trim)
        in_range = trim_in_range(final_trim)
        if not in_range:
            log("[6] PROTOCOL ERROR: trimmed arm command outside joint range")
        preload_ok = True
        selected = None
        if args.teacher_version == "v9":
            # R9 contract §6.2b: preload static scan over the registered
            # targets, then the deepest passing g* is selected.
            log("[6b] preload static scan (0 episodes): g* targets %s mm"
                % [g * 1e3 for g in PRELOAD_TARGETS_M])
            scan_rows = {}
            for g in PRELOAD_TARGETS_M:
                for adr in wadr:
                    kin.d.qpos[adr] = 0.0
                plan_g = teacher.build_plan(
                    plan_view(candidate), mode="candidate", kin=kin,
                    teacher_version=tver, command_trim=final_trim,
                    preload_gap_m=g)
                scan_rows[g] = preload_scan(candidate, plan_g, kin, wadr,
                                            final_trim, g, log)
            selected = select_preload_gap(scan_rows)
            rec["preload_scan"] = {
                "targets_m": list(PRELOAD_TARGETS_M),
                "rows": {"%.3e" % g: scan_rows[g] for g in scan_rows},
                "selected_gap_m": selected,
            }
            if selected is None:
                preload_ok = False
                log("[6b] STATIC BRANCH C: no preload target passes the "
                    "scan; no screen may run")
            else:
                log("[6b] selected g*=%.2f mm (deepest passing target)"
                    % (selected * 1e3))
                for adr in wadr:
                    kin.d.qpos[adr] = 0.0
                plan_sel = teacher.build_plan(
                    plan_view(candidate), mode="candidate", kin=kin,
                    teacher_version=tver, command_trim=final_trim,
                    preload_gap_m=selected)
                rec["preload_checkpoint"] = preload_checkpoint(
                    plan_sel, kin, wadr, final_trim, log)
                preload_ok = bool(rec["preload_checkpoint"]["pass"])
                if not preload_ok:
                    log("[6b] PROTOCOL ERROR: preload node checkpoint failed")
        rec["final"] = {
            "command_trim": final_trim,
            "command_trim_sha256": trim_sha,
            "arm_command_within_joint_range": in_range,
            "gates": final_gates,
            "pass": bool(final_gates["pass"] and in_range and preload_ok),
        }
        if args.teacher_version == "v9":
            rec["final"]["preload_gap_m"] = selected
        rec["pass"] = bool(frozen_ok and final_gates["pass"] and in_range
                           and preload_ok)
        overall = overall and rec["pass"]
        cert["candidates"][cid] = rec
        log("[6] %s: %s (trim %s, sha %s)" % (
            cid, "PASS" if rec["pass"] else "FAIL",
            "constant" if final_trim["mode"] == "constant" else "alpha_linear",
            trim_sha[:16]))

        if rec["pass"]:
            # Formal plan of record: built once here, hashed, and required
            # to be reproduced bit-for-bit by the screen before any episode.
            for adr in wadr:
                kin.d.qpos[adr] = 0.0
            final_kwargs = {}
            if args.teacher_version == "v9":
                final_kwargs["preload_gap_m"] = selected
            plans_final[cid] = teacher.build_plan(
                plan_view(candidate), mode="candidate", kin=kin,
                teacher_version=tver, command_trim=final_trim,
                **final_kwargs)
            plan_digests[cid] = plan_sha(plans_final[cid])
            if plans_final[cid]["preflight"]["pass"] is not True:
                raise RuntimeError("formal %s plan preflight failed for %s"
                                   % (args.teacher_version, cid))

    # 6r. R11 reproduction of the parent R10 A1 evidence (contract §6) ------
    repro_ok = True
    if r11:
        cert["r11_reproduction"] = verify_r11_reproduction(
            cert, plan_digests, parent_scan, parent_scan_path,
            parent_scan_sha, args.parent_r10_a1, log)
        repro_ok = bool(cert["r11_reproduction"]["all_match"])
        if not repro_ok and protocol_error is None:
            protocol_error = "R11 reproduction mismatch vs parent R10 A1"
            log("[6r] PROTOCOL ERROR:", protocol_error)

    elapsed = time.time() - started
    cert["gates"] = {
        "frozen_ok": bool(frozen_ok),
        "protocol_error": protocol_error,
        "every_candidate_pass": bool(
            overall and len(cert["candidates"]) == len(population)
            and all(r["pass"] for r in cert["candidates"].values())),
        "r11_reproduction": bool(repro_ok),
        "elapsed_s": float(elapsed),
    }
    cert["pass"] = bool(cert["gates"]["every_candidate_pass"] and repro_ok)
    cert["created_utc"] = utc_now()

    # 6c. preload scan of record (v9, written before any episode) -----------
    scan_sha = None
    if args.teacher_version == "v9":
        scan_doc = {
            "schema_version": PRELOAD_SCAN_SCHEMA,
            "contract_id": args.contract_id,
            "run_id": args.run_id,
            "stage": "A1-%s-preload-static-scan" % args.teacher_version,
            "created_utc": utc_now(),
            "teacher_version": tver,
            "research_episodes": 0,
            "protocol": {k: v for k, v in cert["protocol"].items()
                         if k.startswith("preload")},
            "candidates": {
                cid: r.get("preload_scan")
                for cid, r in cert["candidates"].items()},
        }
        with open(run_dir / "preload_scan.json", "w",
                  encoding="utf-8") as f:
            json.dump(scan_doc, f, indent=1, default=float)
        scan_sha = sha256_file(run_dir / "preload_scan.json")
        cert["preload_scan"] = {
            "path": str((run_dir / "preload_scan.json").relative_to(REPO)),
            "sha256": scan_sha,
            "selected_gap_m": {
                cid: (r.get("preload_scan") or {}).get("selected_gap_m")
                for cid, r in cert["candidates"].items()},
        }
        log("[6c] preload scan written before any episode: sha256=%s"
            % scan_sha[:16])

    # 7. formal teacher plan of record (written before any episode) ---------
    teacher_plan = {
        "contract_id": args.contract_id,
        "stage": "A1-%s-frozen-teacher-plan" % args.teacher_version,
        "teacher_version": tver,
        "teacher_module_default": teacher.TEACHER_VERSION,
        "population": [c["id"] for c in population],
        "dev_seed": 91001,
        "dev_offsets_xy": [[0.0, 0.0], [2.0e-3, 0.0], [0.0, 2.0e-3]],
        "episode_budget": {"A1": 0,
                           "screen": R11_SCREEN_BUDGET if r11 else 6},
        "plan_digest": plan_digests,
        "plans": plans_final,
    }
    if args.teacher_version == "v9":
        teacher_plan["preload"] = {
            "gap_targets_m": list(PRELOAD_TARGETS_M),
            "selected_gap_m": {
                cid: (cert["candidates"].get(cid, {}).get("preload_scan")
                      or {}).get("selected_gap_m")
                for cid in plan_digests},
            "scan": {"path": cert["preload_scan"]["path"],
                     "sha256": scan_sha},
        }
    if plan_digests:
        with open(run_dir / "teacher_plan.json", "w", encoding="utf-8") as f:
            json.dump(teacher_plan, f, indent=1, default=float)
        teacher_plan_sha = sha256_file(run_dir / "teacher_plan.json")
        cert["teacher_plan"] = {
            "path": str((run_dir / "teacher_plan.json").relative_to(REPO)),
            "sha256": teacher_plan_sha,
            "plan_digest": plan_digests,
        }
        log("[7] teacher plan of record written before any episode: sha256=%s"
            % teacher_plan_sha[:16])

    with open(run_dir / "static_cert.json", "w", encoding="utf-8") as f:
        json.dump(cert, f, indent=1, default=float)
    cert_sha = sha256_file(run_dir / "static_cert.json")
    manifest = {
        "schema_version": "pickup-a1-manifest-1",
        "contract_id": args.contract_id,
        "run_id": args.run_id,
        "stage": stage,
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
    if scan_sha is not None:
        manifest["preload_scan_sha256"] = scan_sha
    if r11:
        manifest["parent_r10_a1"] = {
            "run": args.parent_r10_a1,
            "preload_scan_sha256": parent_scan_sha,
            "expected_scan_sha256": R10_A1_SCAN_SHA256,
            "reproduction_match": bool(repro_ok),
        }
    with open(run_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, default=float)
    log("[8] static cert written: %s sha256=%s" % (
        run_dir / "static_cert.json", cert_sha))
    log("[8] A1 %s %s; elapsed %.1f s; 0 episodes" % (
        args.teacher_version, "PASS" if cert["pass"] else "FAIL", elapsed))
    log_file.close()
    return 0 if cert["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
