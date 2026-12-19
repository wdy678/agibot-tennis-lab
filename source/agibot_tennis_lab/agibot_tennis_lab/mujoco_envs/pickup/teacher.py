"""Scripted pickup teacher for the smoke stage (contract §8.2).

Pre-registered before the first smoke episode (teacher version
``pickup-teacher-v1-20261130``):

* approach: quintic joint-space move from the reset keyframe arm pose to the
  frozen candidate wrist pose, fingers held at ``HAND_OPEN`` (1.0 s);
* closure: quintic finger closure to the candidate's frozen closure amplitude
  ``c`` (0.6 s);
* squeeze: 5 % closure overshoot beyond ``c`` (0.3 s), i.e. the frozen
  ``OVERSHOOT_FACTOR``; for ``c = 1.0`` this is exactly the statically
  certified overshoot pose;
* lift: 8 cm vertical wrist lift with fixed hand orientation, solved by a
  deterministic 7-DOF IK (0.8 s);
* hold: 1.0 s at the lifted pose.

The environment action is ``[q_arm(7), alpha_env]`` with ``alpha_env`` clipped
to ``[0, 1]`` (frozen A0 semantics).  The attached closed pose ``q_env_closed``
applies the frozen 5 % squeeze only to the six support-finger joints (thumb,
index, middle); ring and pinky stay at the A0-gated closed pose.  With
``alpha_env = c`` this gives support closure ``1.05 * c`` and non-support
closure ``c``.  Teacher v1 scaled both ``q_env_closed`` and the final alpha by
``c``, which squared the support closure for ``c < 1``; v2 fixes that (the
smoke run artefact stays v1 and is preserved as history).  No environment or
frozen A0 file is modified.

Teacher v3 (contract §14.11, registered after the R2 screen) changes the
*approach* only.  v2 moved the arm along a bare joint-space quintic
``arm_start -> q_arm``; re-applying that commanded sequence statically shows the
open hand passing 19.1 mm *through* the ball (steps 32-45, table clearance
+2.8 mm), which is what made all three R2 episodes ``no_contact_event``.  v3
spends the registered 2.0 s approach budget (100 control steps) on a joint-space
leg to a 50 mm vertical standoff, a fixed-orientation Cartesian descent realized
by the same deterministic 7-DOF arm IK, and an open-hand dwell that ends exactly
on the frozen ``q_arm``; it refuses to run any episode whose commanded plan
fails the plan-level pre-flight (``verify_plan_path``).  Step counts, phase
labels, the alpha profile, the lift IK, every static/path gate and every success
threshold are untouched.

Phase labels written into the record use the criteria vocabulary:
``approach`` (approach + closure), ``contact`` (squeeze), ``lift``, ``hold``.

This module never writes ``data.qpos``/``data.qvel`` and never touches applied
forces or mocap; it only sends actions through ``LeftHandPickupEnv.step``.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.optimize import least_squares

from .grasp_candidates import PickupKinematics
from ..tasks import left_hand_pickup_cfg as cfg

TEACHER_VERSIONS = {
    "v2": "pickup-teacher-v2-20261130",
    "v3": "pickup-teacher-v3-20261201",
    # v4 (contract §16, revision R4): slow-capture closure.  Same approach and
    # same frozen candidates/gates as v3; only the closure/squeeze timing
    # changes -- fast quintic to a pre-contact clearance, a settle dwell, then
    # a constant-rate creep into the frozen squeeze pose.  Motivation: the R3
    # screen (§15.13) showed the physical contact opening ~6.7 mm / 6 steps
    # before the rigid model predicts (plant torso compliance), landing on the
    # fast quintic segment at ~135 mm/s and batting the free 2.7 g ball out.
    "v4": "pickup-teacher-v4-20261201",
    # v5 (contract EXP-20261202-PICKUP-002, revision R5): command-layer static
    # pose compensation.  The v4 plan is built exactly as registered, then a
    # per-candidate 7-DOF arm command trim -- certified by the A1 static
    # calibration and frozen before the first episode -- is added to steps
    # 100-189 (closure + dwell + creep, the segment whose v4 arm command is
    # the constant design pose ``q_arm``).  Approach/lift/hold commands, the
    # alpha profile, candidates and every frozen gate are untouched; the plan
    # pre-flight keeps certifying the *intended* (untrimmed) geometry exactly
    # as R4 did, while the trimmed command is certified in achieved space by
    # ``calibrate_static_pose.py`` (static_cert.json).
    "v5": "pickup-teacher-v5-20261202",
    # v7 (contract EXP-20261202-PICKUP-004, revision R7): force-managed
    # light-stop closure.  Candidates/geometry/pre-flight/trim machinery are
    # v5's, byte for byte; only the closure timing changes: the v5 creep that
    # squeezes through contact all the way to alpha = 1.0 (worst support gap
    # -1.58 mm) is replaced by a 75-step coarse creep to ``alpha_fine_start``
    # (worst model gap +0.30 mm), a 15-step fine creep to ``alpha_stop`` (the
    # alpha minimising max_n |support_gap_n|), a 20-step settle at alpha_stop,
    # and lift/hold held at alpha_stop.  V7 skips "v6" deliberately: the R7
    # contract was revised under that number after its first design probe.
    "v7": "pickup-teacher-v7-20261202",
    # v8 (contract EXP-20261203-PICKUP-005, revision R8): grasp-verified lift.
    # Candidates, geometry, closure profile and the plan pre-flight are v7's
    # byte for byte; only the lift onset changes: (i) the A1 command trim is
    # carried through lift and hold instead of being dropped in one step at
    # the settle->lift boundary (the measured R7 lift-onset transient), (ii) a
    # 20-step gate window holds the settle pose until the in-hand state is
    # actually stable for K=5 consecutive steps (gate fails -> no lift), and
    # (iii) the lift quintic is stretched 40 -> 70 steps.  Gate thresholds are
    # aliases of the frozen criteria constants, never new numbers.
    "v8": "pickup-teacher-v8-20261203",
    # v9 (contract EXP-20261203-PICKUP-006, revision R9): preload-carry lift.
    # Candidates, geometry, light-stop nodes (alpha_pre/alpha_fine_start/
    # alpha_stop) and the plan pre-flight are v7/v8's byte for byte; the lift
    # onset changes again, undoing the R8 gate: the 20-step settle is replaced
    # by a 15-step linear preload ramp (alpha_stop -> alpha_preload) plus a
    # 5-step preload hold, the gate window is removed (immediate lift) and the
    # v8 trim carry + 70-step lift are kept.  alpha_preload closes the support
    # fingers to a registered worst design gap -g* (g* selected per candidate
    # by the A1 static scan over {0.15, 0.22, 0.30} mm) and is held through
    # ramp/hold/lift/hold so the grasp carries the ball by preload instead of
    # by a transient.  No new thresholds: the gap targets are plan-shape
    # inputs certified by A1 before any episode.
    "v9": "pickup-teacher-v9-20261203",
}
# v3 is current.  v2 stays reproducible: it is the teacher of record for the
# smoke run, the R1 screen and the R2 screen, and
# ``build_plan(..., teacher_version=TEACHER_VERSIONS["v2"],
#              enforce_preflight=False)`` rebuilds it bit-for-bit while
# recording why it collided (see ``tests/test_pickup_teacher.py``).
TEACHER_VERSION = TEACHER_VERSIONS["v3"]
APPROACH_MODE_BY_VERSION = {
    TEACHER_VERSIONS["v2"]: "joint",
    TEACHER_VERSIONS["v3"]: "cartesian_descent",
    TEACHER_VERSIONS["v4"]: "cartesian_descent",
    TEACHER_VERSIONS["v5"]: "cartesian_descent",
    TEACHER_VERSIONS["v7"]: "cartesian_descent",
    TEACHER_VERSIONS["v8"]: "cartesian_descent",
    TEACHER_VERSIONS["v9"]: "cartesian_descent",
}
APPROACH_MODES = ("joint", "cartesian_descent")

# ── Planner constants (contract §14.11, revision R2b) ───────────────────────
#
# These live in the *planner* module, not in ``left_hand_pickup_cfg``, on
# purpose: the A0 frozen setup records the SHA256 of the cfg file as part of the
# evaluation definition, and ``run_screen`` hard-gates on that hash staying
# unchanged.  The numbers below are plan-generation inputs only -- they are not
# success criteria, they cannot relax one, and none of them appears in a frozen
# gate.  Keeping them here lets the screen report ``frozen_hash_unchanged=PASS``
# while teacher.py itself is hashed as a new file in the run manifest.
#
# Why v3 exists: re-applying the commanded v2 approach statically shows the
# *open* hand passing 19.1 mm through the resting ball (steps 32-45) with the
# table clearance down to +2.8 mm, which is what made all three R2 episodes
# ``no_contact_event``.  v3 keeps every frozen number (closure profile,
# OVERSHOOT_FACTOR, lift IK, gates, thresholds) and changes only how the
# approach reaches ``q_arm``: a joint-space leg to a vertical standoff pose, then
# a fixed-orientation Cartesian descent built by the same deterministic 7-DOF
# arm IK and ending exactly on the frozen ``q_arm``.
#
# v3 uses the full registered approach timeout (cfg.PHASE_TIMEOUTS_S["approach"]
# = 2.0 s = 100 control steps) because the executed v2 record shows the arm
# cannot follow a 1.0 s sweep: the commanded rate peaks at 0.07 rad/step and the
# achieved left_wrist_pitch lagged 0.54-1.14 rad while the hand scraped the ball.
STEPS_BY_VERSION = {
    TEACHER_VERSIONS["v2"]: (50, 30, 15, 40, 50),   # historical, frozen runs
    TEACHER_VERSIONS["v3"]: (100, 30, 15, 40, 50),  # approach <= 2.0 s
    # v4 (contract §16): closure = 30-step quintic to the pre-close clearance +
    # 15-step settle dwell; squeeze = 45-step constant-rate creep.  Total 280
    # steps = 5.6 s, inside the frozen 8.0 s episode and every phase timeout.
    TEACHER_VERSIONS["v4"]: (100, 45, 45, 40, 50),
    # v5 (contract EXP-20261202-PICKUP-002): v4 timing exactly; the command
    # trim never changes an alpha profile or a phase length.
    TEACHER_VERSIONS["v5"]: (100, 45, 45, 40, 50),
    # v7 (contract EXP-20261202-PICKUP-004): squeeze grows to 110 steps =
    # 75 coarse creep + 15 fine creep + 20 settle; approach/closure/lift/hold
    # timing is v4/v5's.  Total 345 steps = 6.9 s < 8.0 s episode.
    TEACHER_VERSIONS["v7"]: (100, 45, 110, 40, 50),
    # v8 (contract EXP-20261203-PICKUP-005): v7 closure/dwell/squeeze exactly;
    # lift 40 -> 70 steps (quasi-static) and a 20-step gate window inserted
    # between settle and lift (phase "contact", plan steps 255-274).
    # 145 + 110 + 20 + 70 + 50 = 395 steps = 7.9 s < 8.0 s episode.
    TEACHER_VERSIONS["v8"]: (100, 45, 110, 70, 50),
    # v9 (contract EXP-20261203-PICKUP-006): v8 timing minus the gate; the
    # 20-step settle becomes a 15-step preload ramp + 5-step preload hold, so
    # the squeeze stays 110 steps and the total is 145 + 110 + 70 + 50 =
    # 375 steps = 7.5 s < 8.0 s episode (the 70-step lift is kept).
    TEACHER_VERSIONS["v9"]: (100, 45, 110, 70, 50),
}
# R7 force-managed light-stop profile (contract EXP-20261202-PICKUP-004 §5,
# registered from the 0-episode probe run 20261202-1058).  Plan-shape
# constants only: they cannot relax a frozen gate, they are not criteria.
R7_COARSE_STEPS = 75      # linear alpha: alpha_pre -> alpha_fine_start
R7_FINE_STEPS = 15        # linear alpha: alpha_fine_start -> alpha_stop
R7_SETTLE_STEPS = 20      # hold alpha_stop before lift
R7_FINE_START_GAP_M = 3.0e-4   # worst model support gap at the coarse end
R7_STOP_FLOOR_GAP_M = -5.0e-4  # bracketing floor for the minimax stop node
# R7 trim window: steps 100-254 are exactly closure (30) + dwell (15) +
# squeeze (110), the v5-style constant-design-pose segment.
R7_TRIM_FIRST_STEP = 100
R7_TRIM_N_STEPS = 155
# R8 grasp-verified lift profile (contract EXP-20261203-PICKUP-005 §5).
# Plan-shape constants only; the gate thresholds are aliases of the frozen
# criteria constants (cfg.SUCCESS_BALL_PALM_VEL_MPS / cfg.IN_HAND_RADIUS_M),
# so the gate can never drift from the verdict it protects.
R8_GATE_WINDOW_STEPS = 20   # pre-lift gate window at the settle pose
R8_GATE_K = 5               # consecutive qualifying steps to pass the gate
R8_LIFT_STEPS = 70          # quintic lift stretched 40 -> 70 steps
R8_GATE_REL_VEL_MPS = float(cfg.SUCCESS_BALL_PALM_VEL_MPS)   # 0.05
R8_GATE_IN_HAND_RADIUS_M = float(cfg.IN_HAND_RADIUS_M)       # 0.025
# R9 preload-carry lift profile (contract EXP-20261203-PICKUP-006 §5).
# Plan-shape constants only.  ``alpha_preload`` closes the support fingers to a
# registered worst design gap of ``-g*`` (g* = one of the targets below,
# selected per candidate by the A1 static scan before any episode) and the
# same alpha is carried through preload hold, lift and hold.  The targets are
# not criteria: they shape the plan and are certified by A1 in achieved space.
R9_PRELOAD_RAMP_STEPS = 15    # linear alpha: alpha_stop -> alpha_preload
R9_PRELOAD_HOLD_STEPS = 5     # hold alpha_preload before the lift
R9_PRELOAD_GAP_TARGETS_M = (1.5e-4, 2.2e-4, 3.0e-4)   # -g*: 0.15/0.22/0.30 mm
# R4 slow-capture profile (contract §16.3, registered before any scan ran).
# These are plan-shape constants only: they cannot relax a frozen gate, they are
# not criteria, and the pre-close clearance is checked against the *frozen* A0
# support gaps by the same pre-flight every plan goes through.
R4_CLOSURE_STEPS = 30     # quintic alpha: 0 -> alpha_pre
R4_DWELL_STEPS = 15       # settle at alpha_pre (arm/torso reach steady state)
R4_PRECLOSE_GAP_M = 9e-3  # model worst support gap floor at the dwell
R4_CREEP_STEPS = 45       # linear alpha: alpha_pre -> closure_fraction c
# R5 command-layer trim window (contract EXP-20261202-PICKUP-002 §5).  Steps
# 100-189 are exactly closure (30) + dwell (15) + creep (45), the segment whose
# v4/v5 arm command is the constant design pose q_arm.  The trim never touches
# the approach (0-99), lift (190-229) or hold (230-279) segments.
R5_TRIM_FIRST_STEP = 100
R5_TRIM_N_STEPS = 90
DESCENT_M = 0.05          # standoff above the grasp palm pose, along +z
DESCENT_AXIS = (0.0, 0.0, 1.0)
# joint leg / Cartesian descent leg / open-hand dwell, control steps; must sum
# to the version's approach count.  The dwell lets the arm settle on the
# certified q_arm before the fingers start to curl.
# (68, 22, 10) is the minimum-command-rate split of the registered R2b sweep
# (0 episodes): 30 standoff x split combinations all pass the plan pre-flight,
# and this one peaks at 0.0532 rad/step versus teacher v2's 0.0643 -- i.e. v3 is
# *slower* than the plan whose clean-path steps already tracked to <=0.128 rad.
# A 50 mm standoff already leaves 11.0 mm of table and 19.3 mm of ball clearance
# at the worst open-hand step, so a longer one buys nothing but rate cost.
APPROACH_LEGS = (68, 22, 10)
DESCENT_IK_SAMPLES = 60   # chain resolution before resampling
IK_POS_TOL_M = 1e-3       # approach waypoint IK acceptance
IK_ROT_TOL_DEG = 0.5
# Pre-flight bounds, expressed through the frozen constants so a later A0 change
# cannot silently widen them.  A plan that fails them raises; it never runs.
PREFLIGHT_TABLE_MIN_M = cfg.GATE_TABLE_MIN_M          # 5 mm, open hand
PREFLIGHT_OPEN_GAP_MIN_M = 0.0                        # never inside the ball
PREFLIGHT_CLOSED_GAP_MIN_M = -cfg.SUCCESS_MAX_PENETRATION_M
PREFLIGHT_ARM_MARGIN_MIN_RAD = 0.0                    # within joint limits

# Timing in control steps (50 Hz) of the *current* teacher (v3).  Every phase
# stays inside the frozen cfg.PHASE_TIMEOUTS_S: approach 2.0 <= 2.0,
# closure+squeeze 0.9 <= 1.0 + 0.3, lift 0.8 <= 1.5, hold 1.0 >= 0.5 and the
# 4.7 s plan fits the 8.0 s episode.  v2's 50-step approach is reproduced from
# STEPS_BY_VERSION, never from these names.
APPROACH_STEPS, CLOSURE_STEPS, SQUEEZE_STEPS, LIFT_STEPS, HOLD_STEPS = \
    STEPS_BY_VERSION[TEACHER_VERSION]
LIFT_HEIGHT_M = 0.08
TEACHER_STEPS = APPROACH_STEPS + CLOSURE_STEPS + SQUEEZE_STEPS + (
    LIFT_STEPS + HOLD_STEPS)


def timing_for(teacher_version):
    """(approach, closure, squeeze, lift, hold) control steps of one teacher."""
    try:
        return STEPS_BY_VERSION[teacher_version]
    except KeyError:
        raise ValueError("unknown teacher version: %s (known: %s)" % (
            teacher_version, ", ".join(sorted(STEPS_BY_VERSION)))) from None



MODES = ("candidate", "C0_open_hand", "C1_no_lift")

# Only the six support-finger joints receive the frozen 5 % squeeze; ring and
# pinky keep the A0-gated closed pose so their joint ranges are never exceeded
# (T40-C100 would otherwise push L_ring_pip 0.04 rad out of range).  The index
# tuples live in cfg so teacher, candidate table and A0 share one definition.
SUPPORT_ACTIVE_IDX = cfg.SUPPORT_ACTIVE_IDX
NON_SUPPORT_ACTIVE_IDX = cfg.NON_SUPPORT_ACTIVE_IDX

RECORD_KEYS = (
    "time_s", "phase", "ball_bottom_z", "ball_table_contact", "ball_in_palm",
    "ball_palm_rel_pos", "ball_palm_rel_vel", "thumb_support",
    "opposing_support", "forbidden_contact", "penetration_max",
    "joint_limit_violation", "nan_state",
    # Revision R3 (contract §15.4): achieved finger joints, pure recording.
    # criteria.REQUIRED_KEYS is unchanged and ignores these extra columns.
    "hand_q_achieved", "hand_mimic_q_achieved",
)

# Support fingers per family for the §15.5 contact-window rule.  Kept beside
# the rule rather than in the frozen solver (support_names_for() must keep
# raising on unknown families).  GI has no window requirement by definition
# (two-finger family, never part of an R3 screen).
WINDOW_SUPPORTS_BY_FAMILY = {
    "GI": ("thumb", "index"),
    "GIM": ("thumb", "index", "middle"),
    "GIM3": ("thumb", "index", "middle"),
    "WRAP": ("thumb", "index", "middle"),
    # R6 (contract EXP-20261202-PICKUP-003): low-wrap three-finger family shares
    # the WRAP support set; this entry only lets the §15.5 window rule look up
    # names -- no threshold, timing or gate changes.
    "WRAP3": ("thumb", "index", "middle"),
}


def _quintic(s):
    s = float(s)
    return 10.0 * s ** 3 - 15.0 * s ** 4 + 6.0 * s ** 5


def _preclose_alpha(kin, q_arm, q_env_closed, alpha_end):
    """Largest alpha <= alpha_end whose model worst support gap clears the floor.

    Deterministic 40-iteration bisection on the same 17-DOF kinematics the
    pre-flight certifies with.  ``q_env_closed`` is the environment closed-hand
    vector (OVERSHOOT applied to support fingers); alpha interpolates HAND_OPEN
    -> q_env_closed exactly like ``plan_hand_pose``.
    """
    q_arm = np.asarray(q_arm, dtype=float)
    q_env_closed = np.asarray(q_env_closed, dtype=float)

    def worst_gap(a):
        q = np.concatenate(
            [q_arm, cfg.HAND_OPEN + float(a) * (q_env_closed - cfg.HAND_OPEN)])
        kin.apply(q)
        return float(min(kin.surf(kin.support_geoms[n])[0]
                         for n in ("thumb", "index", "middle")))

    if worst_gap(alpha_end) >= R4_PRECLOSE_GAP_M:
        return float(alpha_end)
    if worst_gap(0.0) < R4_PRECLOSE_GAP_M:
        return 0.0
    lo, hi = 0.0, float(alpha_end)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if worst_gap(mid) >= R4_PRECLOSE_GAP_M:
            lo = mid
        else:
            hi = mid
    return lo


def _v7_support_gaps(kin, q_arm, q_env_closed, alpha):
    """Per-finger model support gaps at one commanded alpha (v7 helpers)."""
    q = np.concatenate(
        [np.asarray(q_arm, dtype=float),
         cfg.HAND_OPEN + float(alpha) * (np.asarray(q_env_closed, float)
                                         - cfg.HAND_OPEN)])
    kin.apply(q)
    return {n: float(kin.surf(kin.support_geoms[n])[0])
            for n in ("thumb", "index", "middle")}


def _v7_worst_gap(kin, q_arm, q_env_closed, alpha):
    return min(_v7_support_gaps(kin, q_arm, q_env_closed, alpha).values())


def _v7_max_abs_gap(kin, q_arm, q_env_closed, alpha):
    return max(abs(g) for g in
               _v7_support_gaps(kin, q_arm, q_env_closed, alpha).values())


def _bisect_gap_alpha(kin, q_arm, q_env_closed, target_gap, lo, hi):
    """alpha in [lo, hi] whose worst support gap equals ``target_gap``.

    Same deterministic 40-iteration bisection as ``_preclose_alpha``; raises
    when the target is not bracketed (gap must be non-increasing in alpha).
    """
    g_lo = _v7_worst_gap(kin, q_arm, q_env_closed, lo)
    g_hi = _v7_worst_gap(kin, q_arm, q_env_closed, hi)
    if not (g_lo >= target_gap >= g_hi):
        raise RuntimeError(
            "v7 node not bracketed: worst gap %.6f -> %.6f m around target "
            "%.6f m on [%.6f, %.6f]" % (g_lo, g_hi, target_gap, lo, hi))
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _v7_worst_gap(kin, q_arm, q_env_closed, mid) >= target_gap:
            lo = mid
        else:
            hi = mid
    return float(lo)


def _v7_stop_alpha(kin, q_arm, q_env_closed, a_fine, a_floor):
    """alpha in [a_fine, a_floor] minimising max_n |support gap_n|.

    Deterministic (contract §5): 241-node scan, then 60 golden-section
    iterations confined to the bracketing scan interval.
    """
    alphas = np.linspace(a_fine, a_floor, 241)
    vals = [_v7_max_abs_gap(kin, q_arm, q_env_closed, float(a))
            for a in alphas]
    i = int(np.argmin(vals))
    lo = float(alphas[max(0, i - 1)])
    hi = float(alphas[min(len(alphas) - 1, i + 1)])
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    x1 = hi - gr * (hi - lo)
    x2 = lo + gr * (hi - lo)
    f1 = _v7_max_abs_gap(kin, q_arm, q_env_closed, x1)
    f2 = _v7_max_abs_gap(kin, q_arm, q_env_closed, x2)
    for _ in range(60):
        if f1 <= f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - gr * (hi - lo)
            f1 = _v7_max_abs_gap(kin, q_arm, q_env_closed, x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + gr * (hi - lo)
            f2 = _v7_max_abs_gap(kin, q_arm, q_env_closed, x2)
    a_best = 0.5 * (lo + hi)
    return float(a_best), float(_v7_max_abs_gap(kin, q_arm, q_env_closed,
                                                a_best))


def _rotvec(R):
    ang = np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    if ang < 1e-9:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0],
                     R[1, 0] - R[0, 1]]) / (2.0 * np.sin(ang))
    return axis * ang


def solve_lift_arm(kin, q_arm, hand_pose, dz=LIFT_HEIGHT_M):
    """Deterministic 7-DOF IK for a vertical wrist lift at fixed orientation."""
    q_arm = np.asarray(q_arm, dtype=float)
    hand_pose = np.asarray(hand_pose, dtype=float)
    kin.apply(np.concatenate([q_arm, hand_pose]))
    p0 = kin.d.xpos[kin.palm_body].copy()
    R0 = kin.d.xmat[kin.palm_body].reshape(3, 3).copy()
    target = p0 + np.array([0.0, 0.0, float(dz)])
    lo, hi = kin.lo[:7], kin.hi[:7]

    def residual(q):
        kin.apply(np.concatenate([q, hand_pose]))
        p = kin.d.xpos[kin.palm_body]
        R = kin.d.xmat[kin.palm_body].reshape(3, 3)
        rp = 200.0 * (p - target)
        rr = 40.0 * _rotvec(R0.T @ R)
        margin = np.minimum(q - kin.jrange[:7, 0], kin.jrange[:7, 1] - q)
        rj = 5.0 * np.maximum(0.0, 0.02 - margin)
        return np.concatenate([rp, rr, rj])

    sol = least_squares(
        residual, q_arm.copy(), bounds=(lo, hi), max_nfev=4000,
        xtol=1e-12, ftol=1e-12,
    )
    q_lift = np.array(sol.x)
    q_all = np.concatenate([q_lift, hand_pose])
    arm_margin = np.minimum(q_lift - kin.jrange[:7, 0],
                            kin.jrange[:7, 1] - q_lift)
    hand_margin = np.minimum(hand_pose - kin.jrange[7:, 0],
                             kin.jrange[7:, 1] - hand_pose)
    arm_i = int(np.argmin(arm_margin))
    hand_i = int(np.argmin(hand_margin))
    kin.apply(q_all)
    p1 = kin.d.xpos[kin.palm_body].copy()
    R1 = kin.d.xmat[kin.palm_body].reshape(3, 3).copy()
    table = kin.table_clearance()
    check = {
        "dz_target_m": float(dz),
        "dz_achieved_m": float(p1[2] - p0[2]),
        "xy_drift_m": float(np.linalg.norm(p1[:2] - p0[:2])),
        "rot_error_deg": float(np.degrees(np.linalg.norm(_rotvec(R0.T @ R1)))),
        # Arm joints are the IK variables and keep the frozen A0 margin gate.
        "joint_margin_rad": float(arm_margin[arm_i]),
        "joint_margin_joint": cfg.ARM_JOINTS[arm_i],
        # The hand pose is a frozen input; the 5 % squeeze can sit closer to a
        # joint limit than the A0 full-closure margin.  Require only that it
        # stays inside the range (actual limit violations are a criteria fail).
        "hand_joint_margin_rad": float(hand_margin[hand_i]),
        "hand_joint_margin_joint": cfg.HAND_ACTIVE_JOINTS[hand_i],
        "table_clearance_m": float(table),
    }
    if (abs(check["dz_achieved_m"] - dz) > 1e-3
            or check["xy_drift_m"] > 1e-3
            or check["rot_error_deg"] > 0.5
            or check["joint_margin_rad"] < cfg.GATE_JOINT_MARGIN_MIN_RAD
            or check["hand_joint_margin_rad"] < -1e-9
            or check["table_clearance_m"] < cfg.GATE_TABLE_MIN_M):
        raise RuntimeError("lift IK verification failed: %s" % check)
    return q_lift, check


PREFLIGHT_METRICS = ("table_clearance_m", "ball_gap_m", "arm_margin_rad",
                     "ball_bottom_table_m")


def _num(row):
    out = {}
    for k, v in row.items():
        if k in ("worst_step", "n_steps"):
            continue
        v = float(v)
        out[k] = None if not np.isfinite(v) else v
    out["n_steps"] = int(row["n_steps"])
    return out


def _palm_pose(kin, q_arm, q_hand):
    kin.apply(np.concatenate([q_arm, q_hand]))
    return (kin.d.xpos[kin.palm_body].copy(),
            kin.d.xmat[kin.palm_body].reshape(3, 3).copy())


def solve_arm_pose(kin, q_hand, R, p, q0):
    """Deterministic 7-DOF arm IK for an explicit palm pose ``(p, R)``."""
    q0 = np.asarray(q0, dtype=float)
    p = np.asarray(p, dtype=float)
    lo, hi = kin.lo[:7], kin.hi[:7]
    j = kin.jrange[:7]

    def residual(q):
        kin.apply(np.concatenate([q, q_hand]))
        Rp = kin.d.xmat[kin.palm_body].reshape(3, 3)
        pp = kin.d.xpos[kin.palm_body]
        margin = np.minimum(q - j[:, 0], j[:, 1] - q)
        return np.concatenate([200.0 * (pp - p),
                               60.0 * _rotvec(R.T @ Rp),
                               20.0 * np.maximum(0.0, 0.02 - margin)])

    sol = least_squares(residual, np.clip(q0, lo, hi), bounds=(lo, hi),
                        max_nfev=2000, xtol=1e-12, ftol=1e-12)
    q = np.array(sol.x)
    kin.apply(np.concatenate([q, q_hand]))
    pp = kin.d.xpos[kin.palm_body]
    Rp = kin.d.xmat[kin.palm_body].reshape(3, 3)
    return q, {"pos_err_m": float(np.linalg.norm(pp - p)),
               "rot_err_deg": float(np.degrees(np.linalg.norm(_rotvec(R.T @ Rp))))}


def _rate_meta(arms, legs):
    """Commanded joint-rate summary of an approach sequence.

    ``command_rate_peak_rad_per_step`` is the tracking-error proxy used in the
    R2b review: the executed v2 record shows the achieved arm sits about two
    control steps behind the command on a clean path (<=0.128 rad at a peak of
    0.0643 rad/step), so the peak is the number to compare between teachers.
    """
    A = np.asarray(arms, dtype=float)
    d = np.abs(np.diff(A, axis=0)) if len(A) > 1 else np.zeros((1, A.shape[1]))
    per_leg = {}
    lo = 0
    for name, n in legs.items():
        hi = min(lo + max(n - 1, 1), len(d))
        per_leg[name] = float(d[lo:hi].max()) if hi > lo else 0.0
        lo += n
    return {"command_rate_peak_rad_per_step": float(d.max()),
            "command_rate_peak_rad_per_s": float(d.max() * 50.0),
            "command_rate_peak_joint": int(d.max(axis=0).argmax()),
            "command_rate_per_leg_rad_per_step": per_leg}


def approach_arm_sequence(kin, q_arm, arm_start, mode="cartesian_descent",
                          n_approach=None):
    """The commanded arm poses of the approach phase (open hand).

    ``joint`` reproduces teacher v2 exactly.  ``cartesian_descent`` (v3) walks a
    fixed-orientation straight line into ``q_arm``: a joint-space leg from the
    reset keyframe to a standoff pose ``q_pre`` above the grasp palm pose, a
    Cartesian descent along that line realized by the same deterministic 7-DOF
    arm IK, then a short dwell on ``q_arm`` with the hand still open so the arm
    settles before the fingers curl.  The final step is ``q_arm`` itself, so the
    closure phase starts on the certified grasp arm pose.
    """
    if mode not in APPROACH_MODES:
        raise ValueError("unknown approach mode: %s" % mode)
    n_approach = int(APPROACH_STEPS if n_approach is None else n_approach)
    legs = tuple(int(x) for x in APPROACH_LEGS)
    n_joint, n_cart, n_dwell = legs
    if mode == "joint":
        arms = [arm_start + _quintic((i + 1) / n_approach)
                * (q_arm - arm_start) for i in range(n_approach)]
        meta = {"mode": mode, "legs": {"joint": n_approach},
                "note": "v2 bare joint-space sweep, no standoff"}
        meta.update(_rate_meta(arms, {"joint": n_approach}))
        return arms, meta

    if sum(legs) != n_approach:
        raise RuntimeError(
            "APPROACH_LEGS %s must sum to the approach count %d"
            % (legs, n_approach))

    p_g, R_g = _palm_pose(kin, q_arm, cfg.HAND_OPEN)
    axis = np.asarray(DESCENT_AXIS, dtype=float)
    axis = axis / np.linalg.norm(axis)
    descent = float(DESCENT_M)
    p_pre = p_g + descent * axis

    # The chain is built by null-space continuation *upward* from the certified
    # grasp arm pose, then read backwards.  An independent IK at ``p_g`` can land
    # on the other elbow branch (same palm pose, ~0.3 rad different arm) and
    # would inject a step change at the descent/dwell boundary; continuing from
    # ``q_arm`` keeps the whole chain in the branch A0 certified and makes the
    # last commanded pose exactly ``q_arm``.
    n_ik = int(DESCENT_IK_SAMPLES)
    up = [np.array(q_arm, dtype=float)]
    infos = [{"pos_err_m": 0.0, "rot_err_deg": 0.0}]
    for k in range(1, n_ik + 1):
        p = p_g + (k / n_ik) * descent * axis
        q, info = solve_arm_pose(kin, cfg.HAND_OPEN, R_g, p, up[-1])
        if (info["pos_err_m"] > IK_POS_TOL_M
                or info["rot_err_deg"] > IK_ROT_TOL_DEG):
            raise RuntimeError(
                "standoff IK verification failed at k=%d/%d: %s"
                % (k, n_ik, info))
        up.append(q)
        infos.append(info)
    chain = list(reversed(up))            # standoff -> grasp, ends on q_arm
    q_pre, info_pre = chain[0], infos[n_ik]
    meta = {
        "mode": mode,
        "standoff_m": descent,
        "axis": [float(x) for x in axis],
        "palm_grasp_m": [float(x) for x in p_g],
        "palm_standoff_m": [float(x) for x in p_pre],
        "standoff_ik": info_pre,
        "descent_ik_worst_pos_err_m": float(
            max(r["pos_err_m"] for r in infos)),
        "descent_ik_worst_rot_err_deg": float(
            max(r["rot_err_deg"] for r in infos)),
        "chain_positions": [[float(x) for x in q] for q in chain],
        "legs": {"joint": int(n_joint), "cartesian": int(n_cart),
                 "dwell": int(n_dwell)},
    }
    arms = [arm_start + _quintic((i + 1) / n_joint) * (q_pre - arm_start)
            for i in range(n_joint)]
    for i in range(n_cart):
        s = _quintic((i + 1) / n_cart)
        idx = min(int(round(s * (len(chain) - 1))), len(chain) - 1)
        arms.append(np.array(chain[idx], dtype=float))
    arms.extend([np.array(q_arm, dtype=float)] * n_dwell)
    if len(arms) != n_approach:
        raise RuntimeError("approach sequence length %d != %d"
                           % (len(arms), n_approach))
    meta.update(_rate_meta(
        arms, {"joint": n_joint, "cartesian": n_cart, "dwell": n_dwell}))
    return arms, meta


def plan_hand_pose(plan, step):
    """Composed hand joints for one commanded step (frozen A0 alpha mapping)."""
    q_env = np.asarray(plan["q_env_closed"], dtype=float)
    return cfg.HAND_OPEN + float(step["alpha"]) * (q_env - cfg.HAND_OPEN)


def _ball_gap(kin):
    return float(min(
        np.linalg.norm(kin.verts(g) - cfg.BALL_NOMINAL, axis=1).min()
        - kin.ball_radius for g in kin.hand_geoms))


def _metric_buckets():
    return {"n_steps": 0, "table_clearance_m": np.inf,
            "ball_gap_m": np.inf, "arm_margin_rad": np.inf,
            "ball_bottom_table_m": np.inf, "worst_step": {}}


def _collect(bucket, i, row):
    bucket["n_steps"] += 1
    for k in PREFLIGHT_METRICS:
        v = row[k]
        if v is not None and v < bucket[k]:
            bucket[k] = v
            bucket["worst_step"][k] = i


def verify_plan_path(kin, plan, raise_on_fail=True):
    """Static pre-flight of the *commanded* plan: 0 episodes, 0 state writes.

    Re-applies every ``(arm, alpha)`` step and records, per teacher phase and per
    grasp state, the worst hand-table clearance, the worst hand-ball gap
    (negative = the commanded geometry is inside the resting ball), the worst arm
    joint margin and, once the ball is held, the lowest carried ball bottom above
    the table.  Ball gaps are only meaningful while the ball is still free, so
    the rules are split by grasp state (every bound below is a frozen constant):

    * ``pre`` (hand fully open, ``alpha == 0``): the hand never enters the ball
      envelope and never comes closer to the table than the frozen 5 mm gate;
    * ``closing`` (fingers curling at the certified arm pose, ball still on the
      table): the frozen 2 mm path clearance and the 2 mm penetration ceiling;
    * ``carried`` (``lift``/``hold``): the ball travels with the palm, so the
      check is that the held ball is never dragged through the table.

    This is a planner-side validity check, not a success criterion: it can only
    *reject a plan*, never relax a frozen gate, and it never looks at dynamics.

    Revision R3 (§15.5) adds the contact-window rule for plans whose candidate
    declares itself a contact target (``contact_capable`` and a commanded
    closure): the *commanded* steps must contain a non-empty window in which all
    support-finger gaps sit inside [``-SUCCESS_MAX_PENETRATION_M``,
    +``CONTACT_CAPABLE_MAX_GAP_M``], and every window step must keep
    ``table_clearance >= GATE_TABLE_MIN_M``.  Deliberately under-closed
    candidates (C50/C75) and open-hand controls are not contact targets and are
    unaffected.  The rule can only reject.
    """
    try:
        support_names = WINDOW_SUPPORTS_BY_FAMILY[plan.get("family")]
    except KeyError:
        raise ValueError("unknown grasp family for the contact-window rule: %r "
                         "(known: %s)" % (plan.get("family"),
                                          sorted(WINDOW_SUPPORTS_BY_FAMILY))
                         ) from None
    phases, states = {}, {}
    rows = []
    for i, step in enumerate(plan["steps"]):
        q = np.concatenate([np.asarray(step["arm"], dtype=float),
                            plan_hand_pose(plan, step)])
        kin.apply(q)
        p = kin.d.xpos[kin.palm_body].copy()
        rows.append({
            "i": i, "phase": step["phase"], "alpha": float(step["alpha"]),
            "palm": p,
            "table_clearance_m": float(kin.table_clearance()),
            "ball_gap_m": _ball_gap(kin),
            "arm_margin_rad": float(np.minimum(
                q[:7] - kin.jrange[:7, 0], kin.jrange[:7, 1] - q[:7]).min()),
            "support_gaps_m": {n: float(kin.surf(kin.support_geoms[n])[0])
                               for n in support_names},
        })
    squeeze = [r for r in rows if r["phase"] == "contact"]
    carries = bool(squeeze) and plan["alpha_env_final"] > 0.0
    ref = squeeze[-1]["palm"] if carries else None
    for r in rows:
        if r["alpha"] <= 0.0:
            # fully open hand moving toward (or away from) the resting ball
            state = "pre"
        elif r["phase"] in ("approach", "contact"):
            # fingers curling on the certified arm pose, ball still on the table
            state = "closing"
        else:
            state = "carried" if carries else "closing"
        r["state"] = state
        if state == "carried":
            # the held ball follows the palm; its bottom vs the table top
            r["ball_bottom_table_m"] = float(
                cfg.BALL_NOMINAL[2] + (r["palm"][2] - ref[2]) - kin.ball_radius
                - cfg.TABLE_TOP_Z)
        else:
            r["ball_bottom_table_m"] = None
        _collect(phases.setdefault(r["phase"], _metric_buckets()), r["i"], r)
        _collect(states.setdefault(state, _metric_buckets()), r["i"], r)

    # Revision R3 (§15.5): commanded contact window.  A window step is a
    # closing (ball still free) step whose support gaps all sit inside the
    # frozen contact band; the window must be non-empty and stay clear of the
    # frozen 5 mm table gate for contact-target plans.
    win = [r for r in rows if r["state"] == "closing" and all(
        -cfg.SUCCESS_MAX_PENETRATION_M <= g <= cfg.CONTACT_CAPABLE_MAX_GAP_M
        for g in r["support_gaps_m"].values())]
    window = {
        "n_steps": len(win),
        "first_step": int(win[0]["i"]) if win else None,
        "last_step": int(win[-1]["i"]) if win else None,
        "table_min_m": (min(r["table_clearance_m"] for r in win)
                        if win else None),
        "table_worst_step": (int(min(win, key=lambda r: r[
            "table_clearance_m"])["i"]) if win else None),
        "gap_min_m": ({n: min(r["support_gaps_m"][n] for r in win)
                       for n in support_names} if win else {}),
        "gap_max_m": ({n: max(r["support_gaps_m"][n] for r in win)
                       for n in support_names} if win else {}),
        "band_m": [-float(cfg.SUCCESS_MAX_PENETRATION_M),
                   float(cfg.CONTACT_CAPABLE_MAX_GAP_M)],
        "table_floor_m": float(cfg.GATE_TABLE_MIN_M),
        "contact_target": bool(plan.get("contact_target", False))
                          and plan["alpha_env_final"] > 0.0,
    }

    def fmt(bucket):
        out = _num(bucket)
        out["worst_step"] = {k: int(v) for k, v in bucket["worst_step"].items()}
        return out

    lim = {
        "pre": (PREFLIGHT_TABLE_MIN_M,
                PREFLIGHT_OPEN_GAP_MIN_M),
        "closing": (cfg.PATH_TABLE_MIN_M,
                    PREFLIGHT_CLOSED_GAP_MIN_M),
    }
    violations = []
    for name in ("pre", "closing"):
        b = states.get(name)
        if b is None:
            continue
        tab_min, gap_min = lim[name]
        if b["table_clearance_m"] < tab_min:
            violations.append(
                "%s hand: table clearance %.4f m < %.4f m (step %d)" % (
                    name, b["table_clearance_m"], tab_min,
                    b["worst_step"]["table_clearance_m"]))
        if b["ball_gap_m"] < gap_min:
            violations.append(
                "%s hand: %s the resting ball by %.4f m (limit %.4f, step %d)"
                % (name, "enters" if name == "pre" else "penetrates",
                   -b["ball_gap_m"], gap_min, b["worst_step"]["ball_gap_m"]))
    carried = states.get("carried")
    if carried is not None:
        if carried["table_clearance_m"] < cfg.PATH_TABLE_MIN_M:
            violations.append(
                "carried hand: table clearance %.4f m < %.4f m (step %d)" % (
                    carried["table_clearance_m"], cfg.PATH_TABLE_MIN_M,
                    carried["worst_step"]["table_clearance_m"]))
        if (carried["ball_bottom_table_m"] < 0.0
                and np.isfinite(carried["ball_bottom_table_m"])):
            violations.append(
                "held ball dragged to %.4f m below the table (step %d)" % (
                    carried["ball_bottom_table_m"],
                    carried["worst_step"]["ball_bottom_table_m"]))
    worst = {"table_clearance_m": min(b["table_clearance_m"] for b in states.values()),
             "ball_gap_m": min(b["ball_gap_m"] for b in states.values()),
             "arm_margin_rad": min(b["arm_margin_rad"] for b in states.values())}
    if window["contact_target"]:
        if window["n_steps"] <= 0:
            violations.append(
                "contact window: no commanded closing step brings all %s "
                "support gaps inside [%.4f, %.4f] m"
                % ("/".join(support_names), window["band_m"][0],
                   window["band_m"][1]))
        elif window["table_min_m"] < cfg.GATE_TABLE_MIN_M:
            violations.append(
                "contact window: table clearance %.4f m < %.4f m (step %d)"
                % (window["table_min_m"], cfg.GATE_TABLE_MIN_M,
                   window["table_worst_step"]))
    out = {"phases": {k: fmt(v) for k, v in phases.items()},
           "states": {k: fmt(v) for k, v in states.items()},
           "worst": {k: float(v) for k, v in worst.items()},
           "carried_ball": carries,
           "contact_window": window,
           "bounds": {
               "pre_table_min_m": float(lim["pre"][0]),
               "pre_ball_gap_min_m": float(lim["pre"][1]),
               "closing_table_min_m": float(lim["closing"][0]),
               "closing_ball_gap_min_m": float(lim["closing"][1]),
               "carried_table_min_m": float(cfg.PATH_TABLE_MIN_M),
               "window_table_min_m": float(cfg.GATE_TABLE_MIN_M),
               "window_gap_band_m": [float(-cfg.SUCCESS_MAX_PENETRATION_M),
                                     float(cfg.CONTACT_CAPABLE_MAX_GAP_M)],
               "arm_margin_min_rad": float(
                   PREFLIGHT_ARM_MARGIN_MIN_RAD)},
           "approach": (plan.get("approach") or {}).get("legs"),
           "violations": violations}
    if worst["arm_margin_rad"] < PREFLIGHT_ARM_MARGIN_MIN_RAD:
        out["violations"].append(
            "commanded arm pose outside joint limits by %.4f rad"
            % worst["arm_margin_rad"])
    out["pass"] = not out["violations"]
    if out["violations"] and raise_on_fail:
        raise RuntimeError("teacher plan pre-flight failed: %s"
                           % "; ".join(out["violations"]))
    return out


def _normalize_command_trim(command_trim):
    """Validate/normalize a v5 command trim into a JSON-stable dict.

    Accepted inputs (contract EXP-20261202-PICKUP-002 §5):

    * a 7-vector -> ``{"mode": "constant", "trim": [...]}``;
    * ``{"mode": "constant", "trim": [...]}`` unchanged (field-validated);
    * ``{"mode": "alpha_linear", "anchors": [{"alpha": a, "trim": [...]},
      ...]}`` with 1-3 anchors, strictly increasing alpha inside [0, 1].

    One anchor is the single-point calibration; the alpha-linear form is the
    registered fallback when the single point misses the 45-point sweep.
    """
    if command_trim is None:
        return None
    if isinstance(command_trim, dict):
        trim = dict(command_trim)
        mode = trim.get("mode")
        if mode == "constant":
            vec = np.asarray(trim.get("trim"), dtype=float)
            if vec.shape != (7,) or not np.all(np.isfinite(vec)):
                raise ValueError(
                    "command_trim.constant needs 7 finite arm joints (got %r)"
                    % (vec.shape,))
            return {"mode": "constant", "trim": [float(x) for x in vec]}
        if mode == "alpha_linear":
            anchors = []
            for row in trim.get("anchors") or []:
                a = float(row["alpha"])
                vec = np.asarray(row["trim"], dtype=float)
                if not (0.0 <= a <= 1.0) or not np.all(np.isfinite(vec)):
                    raise ValueError(
                        "command_trim anchor outside [0, 1] or non-finite: "
                        "%r" % (row,))
                if vec.shape != (7,):
                    raise ValueError(
                        "command_trim anchor trim must be 7 joints (got %r)"
                        % (vec.shape,))
                anchors.append({"alpha": a, "trim": [float(x) for x in vec]})
            if not 1 <= len(anchors) <= 3:
                raise ValueError(
                    "command_trim needs 1-3 alpha anchors (got %d)"
                    % len(anchors))
            alphas = [row["alpha"] for row in anchors]
            if any(b <= a for a, b in zip(alphas, alphas[1:])):
                raise ValueError(
                    "command_trim anchor alphas must be strictly increasing "
                    "(got %s)" % alphas)
            return {"mode": "alpha_linear", "anchors": anchors}
        raise ValueError("unknown command_trim mode: %r" % (mode,))
    vec = np.asarray(command_trim, dtype=float)
    if vec.shape != (7,) or not np.all(np.isfinite(vec)):
        raise ValueError(
            "command_trim must be a 7-vector or a trim dict (got %r)"
            % (vec.shape,))
    return {"mode": "constant", "trim": [float(x) for x in vec]}


def _trim_at_alpha(trim, alpha):
    """7-DOF arm trim at one commanded alpha (piecewise-linear, clamped)."""
    if trim["mode"] == "constant":
        return np.asarray(trim["trim"], dtype=float)
    anchors = trim["anchors"]
    alphas = np.asarray([row["alpha"] for row in anchors], dtype=float)
    vecs = np.asarray([row["trim"] for row in anchors], dtype=float)
    a = float(alpha)
    if a <= alphas[0]:
        return vecs[0].copy()
    if a >= alphas[-1]:
        return vecs[-1].copy()
    return np.array([np.interp(a, alphas, vecs[:, j]) for j in range(7)])


def build_plan(candidate, mode="candidate", kin=None, teacher_version=None,
               enforce_preflight=True, command_trim=None, preload_gap_m=None):
    """Build the fixed control-step plan for one candidate and control mode.

    ``enforce_preflight=False`` still runs and records the pre-flight but keeps a
    failing plan (``plan["preflight"]["pass"] is False``) instead of raising.  It
    exists so the historical v2 joint-space approach can be rebuilt and *shown*
    to collide; no runner that spends episode budget may use it.

    ``command_trim`` (teacher v5/v7/v8/v9, contracts EXP-20261202-PICKUP-002 §5,
    -004 §5, EXP-20261203-PICKUP-005 §5, -006 §5) is the per-candidate arm
    command correction certified by the A1 static calibration before any
    episode.  It is either a 7-vector (constant trim) or a dict
    ``{"mode": "alpha_linear", "anchors": [{"alpha", "trim"}, ...]}`` with 1-3
    anchors sorted by alpha (piecewise-linear in alpha, clamped at the ends).
    The trim is added to the design pose ``q_arm`` for steps 100-189 (v5:
    closure + dwell + creep) or 100-254 (v7/v8/v9: closure + dwell + squeeze)
    only.  v5/v7/v8/v9 refuse to build without it; v2-v4 refuse to build with
    it, so their plan dictionaries (and digests) stay bit-identical.  The
    pre-flight still certifies the *intended* (untrimmed) geometry exactly as
    R4 did; the trimmed execution command is certified separately in achieved
    space by ``calibrate_static_pose.py``.

    ``preload_gap_m`` (teacher v9 only) is the A1-static-scan-selected preload
    depth ``g*``: one of ``R9_PRELOAD_GAP_TARGETS_M``.  It fixes
    ``alpha_preload`` by the same deterministic 40-iteration bisection used
    for the v7 nodes (worst support gap = ``-g*`` on ``[alpha_stop, c]``).
    v9 refuses to build without it; every other version refuses it.
    """
    if mode not in MODES:
        raise ValueError("unknown teacher mode: %s" % mode)
    teacher_version = teacher_version or TEACHER_VERSION
    n_approach, n_closure, n_squeeze, n_lift, n_hold = timing_for(
        teacher_version)                                  # ValueError on unknown
    approach_mode = APPROACH_MODE_BY_VERSION.get(teacher_version)
    if approach_mode not in APPROACH_MODES:
        raise ValueError("teacher %s has no registered approach mode (got %s)"
                         % (teacher_version, approach_mode))
    is_v5 = teacher_version == TEACHER_VERSIONS["v5"]
    is_v7 = teacher_version == TEACHER_VERSIONS["v7"]
    is_v8 = teacher_version == TEACHER_VERSIONS["v8"]
    is_v9 = teacher_version == TEACHER_VERSIONS["v9"]
    uses_trim = is_v5 or is_v7 or is_v8 or is_v9
    trim = _normalize_command_trim(command_trim) if uses_trim else None
    if uses_trim and trim is None:
        raise ValueError(
            "teacher %s requires the A1 command_trim (constant 7-vector or "
            "alpha-linear anchors); certify first with "
            "calibrate_static_pose.py" % teacher_version)
    if not uses_trim and command_trim is not None:
        raise ValueError("command_trim is a v5/v7/v8/v9-only input (teacher %s)"
                         % teacher_version)
    if is_v9:
        if preload_gap_m is None:
            raise ValueError(
                "teacher v9 requires the A1-selected preload_gap_m (one of "
                "%s m); run the preload static scan first"
                % (R9_PRELOAD_GAP_TARGETS_M,))
        g_pre = float(preload_gap_m)
        if not any(abs(g_pre - t) <= 1e-12 for t in R9_PRELOAD_GAP_TARGETS_M):
            raise ValueError(
                "preload_gap_m %.9e is not one of the registered R9 targets %s"
                % (g_pre, (R9_PRELOAD_GAP_TARGETS_M,)))
    else:
        if preload_gap_m is not None:
            raise ValueError("preload_gap_m is a v9-only input (teacher %s)"
                             % teacher_version)
        g_pre = None
    kin = kin or PickupKinematics()

    q_full = np.asarray(candidate["q_hand_closed"], dtype=float)
    q_arm = np.asarray(candidate["q_arm"], dtype=float)
    c = float(candidate["closure_fraction"])
    support = list(SUPPORT_ACTIVE_IDX)
    q_env_closed = np.array(q_full, dtype=float, copy=True)
    q_env_closed[support] = (
        cfg.HAND_OPEN[support]
        + cfg.OVERSHOOT_FACTOR * (q_full[support] - cfg.HAND_OPEN[support]))
    if mode == "C1_no_lift":
        q_lift = q_arm.copy()
        lift_check = None
    else:
        q_lift, lift_check = solve_lift_arm(kin, q_arm, q_env_closed)
    arm_start = np.array([kin.m.key_qpos[0][a] for a in kin.arm_qadr])

    approach_arms, approach_meta = approach_arm_sequence(
        kin, q_arm, arm_start, approach_mode, n_approach)
    if len(approach_arms) != n_approach:
        raise RuntimeError("approach sequence must stay at %d steps"
                           % n_approach)

    steps = []

    def add(arm, alpha, phase):
        steps.append({"arm": [float(x) for x in arm],
                      "alpha": float(alpha), "phase": phase})

    for arm in approach_arms:
        add(arm, 0.0, "approach")

    # Support-finger closure amplitude a = OVERSHOOT * alpha_env: at
    # alpha = c / OVERSHOOT it reaches c, and the squeeze ends at 1.05 c.
    alpha_closure_end = c / cfg.OVERSHOOT_FACTOR
    do_closure = mode != "C0_open_hand"
    preclose = None
    n_gate = 0
    if teacher_version in (TEACHER_VERSIONS["v4"], TEACHER_VERSIONS["v5"]):
        # R4 (§16.3): move physical contact into a low-speed segment.  The
        # plant reaches contact ~6.7 mm (model) early because the torso
        # compliance is outside the frozen 17-DOF model (R3 §15.13), so the
        # fast closure stops at a model worst support gap >= the registered
        # floor, dwells 15 steps for the servo to settle, then creeps linearly
        # (constant ~0.23 mm/step) through contact into the frozen squeeze.
        if n_closure != R4_CLOSURE_STEPS + R4_DWELL_STEPS:
            raise RuntimeError("v4 closure timing must be %d+%d steps (got %d)"
                               % (R4_CLOSURE_STEPS, R4_DWELL_STEPS, n_closure))
        if n_squeeze != R4_CREEP_STEPS:
            raise RuntimeError("v4 creep timing must be %d steps (got %d)"
                               % (R4_CREEP_STEPS, n_squeeze))
        alpha_pre = (_preclose_alpha(kin, q_arm, q_env_closed, alpha_closure_end)
                     if do_closure else 0.0)
        for i in range(R4_CLOSURE_STEPS):
            s = _quintic((i + 1) / R4_CLOSURE_STEPS)
            add(q_arm, s * alpha_pre if do_closure else 0.0, "approach")
        for _ in range(R4_DWELL_STEPS):
            add(q_arm, alpha_pre, "approach")
        for i in range(n_squeeze):
            s = (i + 1) / n_squeeze
            add(q_arm, (alpha_pre + s * (c - alpha_pre)) if do_closure else 0.0,
                "contact" if do_closure else "approach")
        preclose = {
            "alpha": float(alpha_pre),
            "gap_floor_m": float(R4_PRECLOSE_GAP_M),
            "closure_steps": int(R4_CLOSURE_STEPS),
            "dwell_steps": int(R4_DWELL_STEPS),
            "creep_steps": int(R4_CREEP_STEPS),
        }
    elif is_v7 or is_v8 or is_v9:
        # R7 (contract EXP-20261202-PICKUP-004 §5) / R8 (PICKUP-005 §5):
        # force-managed light-stop closure.  Same closure/dwell as v4/v5, then
        # a three-part squeeze: coarse creep to the +0.30 mm node, fine creep
        # to the minimax stop node, settle there.  The lift/hold command holds
        # alpha_stop.  v8 inserts a gate window at the settle pose between the
        # squeeze and the lift (phase "contact": the criteria phase set is
        # untouched).  v9 (PICKUP-006 §5) replaces the settle with a preload
        # ramp + hold to alpha_preload (worst support gap -g*), has no gate
        # and carries alpha_preload through lift/hold.
        if n_closure != R4_CLOSURE_STEPS + R4_DWELL_STEPS:
            raise RuntimeError("v7/v8/v9 closure timing must be %d+%d steps "
                               "(got %d)" % (R4_CLOSURE_STEPS,
                                             R4_DWELL_STEPS, n_closure))
        if is_v9:
            if n_squeeze != (R7_COARSE_STEPS + R7_FINE_STEPS
                             + R9_PRELOAD_RAMP_STEPS + R9_PRELOAD_HOLD_STEPS):
                raise RuntimeError(
                    "v9 squeeze timing must be %d+%d+%d+%d steps (got %d)"
                    % (R7_COARSE_STEPS, R7_FINE_STEPS, R9_PRELOAD_RAMP_STEPS,
                       R9_PRELOAD_HOLD_STEPS, n_squeeze))
            if n_lift != R8_LIFT_STEPS:
                raise RuntimeError("v9 lift timing must be %d steps (got %d)"
                                   % (R8_LIFT_STEPS, n_lift))
        elif n_squeeze != R7_COARSE_STEPS + R7_FINE_STEPS + R7_SETTLE_STEPS:
            raise RuntimeError(
                "v7/v8 squeeze timing must be %d+%d+%d steps (got %d)"
                % (R7_COARSE_STEPS, R7_FINE_STEPS, R7_SETTLE_STEPS, n_squeeze))
        if is_v8:
            if mode == "candidate":
                n_gate = R8_GATE_WINDOW_STEPS
            if n_lift != R8_LIFT_STEPS:
                raise RuntimeError("v8 lift timing must be %d steps (got %d)"
                                   % (R8_LIFT_STEPS, n_lift))
        if do_closure:
            alpha_pre = _preclose_alpha(kin, q_arm, q_env_closed,
                                        alpha_closure_end)
            a_fine = _bisect_gap_alpha(kin, q_arm, q_env_closed,
                                       R7_FINE_START_GAP_M,
                                       alpha_pre, c)
            a_floor = _bisect_gap_alpha(kin, q_arm, q_env_closed,
                                        R7_STOP_FLOOR_GAP_M, alpha_pre, c)
            a_stop, max_abs_stop = _v7_stop_alpha(kin, q_arm, q_env_closed,
                                                  a_fine, a_floor)
            if not (alpha_pre < a_fine < a_stop <= a_floor <= c):
                raise RuntimeError(
                    "v7 nodes out of order: pre=%.6f fine=%.6f stop=%.6f "
                    "floor=%.6f c=%.6f" % (alpha_pre, a_fine, a_stop,
                                           a_floor, c))
            if max_abs_stop > R7_FINE_START_GAP_M:
                raise RuntimeError(
                    "v7 minimax stop is worse than the coarse node: "
                    "max|gap|=%.6f m > %.6f m" % (max_abs_stop,
                                                  R7_FINE_START_GAP_M))
            if is_v9:
                # Preload node (PICKUP-006 §5): worst design gap = -g*, same
                # deterministic bisection, bracket [alpha_stop, c].
                a_preload = _bisect_gap_alpha(kin, q_arm, q_env_closed,
                                              -g_pre, a_stop, c)
                if not (a_stop < a_preload <= c):
                    raise RuntimeError(
                        "v9 preload node out of order: stop=%.6f "
                        "preload=%.6f c=%.6f" % (a_stop, a_preload, c))
            else:
                a_preload = None
        else:
            alpha_pre = a_fine = a_stop = 0.0
            a_preload = 0.0 if is_v9 else None
            max_abs_stop = None
        for i in range(R4_CLOSURE_STEPS):
            s = _quintic((i + 1) / R4_CLOSURE_STEPS)
            add(q_arm, s * alpha_pre if do_closure else 0.0, "approach")
        for _ in range(R4_DWELL_STEPS):
            add(q_arm, alpha_pre, "approach")
        for i in range(R7_COARSE_STEPS):
            s = (i + 1) / R7_COARSE_STEPS
            add(q_arm, (alpha_pre + s * (a_fine - alpha_pre))
                if do_closure else 0.0,
                "contact" if do_closure else "approach")
        for i in range(R7_FINE_STEPS):
            s = (i + 1) / R7_FINE_STEPS
            add(q_arm, (a_fine + s * (a_stop - a_fine))
                if do_closure else 0.0,
                "contact" if do_closure else "approach")
        if is_v9:
            # Preload ramp (15 linear steps alpha_stop -> alpha_preload) then
            # a constant preload hold (5 steps); replaces the v7/v8 settle.
            for i in range(R9_PRELOAD_RAMP_STEPS):
                s = (i + 1) / R9_PRELOAD_RAMP_STEPS
                add(q_arm, (a_stop + s * (a_preload - a_stop))
                    if do_closure else 0.0,
                    "contact" if do_closure else "approach")
            for _ in range(R9_PRELOAD_HOLD_STEPS):
                add(q_arm, a_preload if do_closure else 0.0,
                    "contact" if do_closure else "approach")
        else:
            for _ in range(R7_SETTLE_STEPS):
                add(q_arm, a_stop if do_closure else 0.0,
                    "contact" if do_closure else "approach")
        # v8 gate window: hold the settle pose; run_plan either lifts early
        # (K consecutive qualifying steps) or never lifts (timeout).
        for _ in range(n_gate):
            add(q_arm, a_stop if do_closure else 0.0,
                "contact" if do_closure else "approach")
        gaps_at_stop = (_v7_support_gaps(kin, q_arm, q_env_closed, a_stop)
                        if do_closure else {})
        preclose = {
            "alpha": float(alpha_pre),
            "gap_floor_m": float(R4_PRECLOSE_GAP_M),
            "closure_steps": int(R4_CLOSURE_STEPS),
            "dwell_steps": int(R4_DWELL_STEPS),
            "creep_steps": int(n_squeeze),
            "alpha_fine_start": float(a_fine),
            "alpha_stop": float(a_stop),
            "coarse_steps": int(R7_COARSE_STEPS),
            "fine_steps": int(R7_FINE_STEPS),
            "settle_steps": (0 if is_v9 else int(R7_SETTLE_STEPS)),
            "fine_start_gap_m": float(R7_FINE_START_GAP_M),
            "stop_floor_gap_m": float(R7_STOP_FLOOR_GAP_M),
            "stop_rule": "argmin_alpha max_n |support_gap_n(alpha)|",
            "max_abs_gap_at_stop_m": (float(max_abs_stop)
                                      if max_abs_stop is not None else None),
            "gaps_at_stop_m": {n: float(g) for n, g in gaps_at_stop.items()},
        }
        if is_v9:
            gaps_at_preload = (_v7_support_gaps(kin, q_arm, q_env_closed,
                                                a_preload)
                               if do_closure else {})
            preclose.update({
                "alpha_preload": float(a_preload),
                "preload_gap_m": float(g_pre),
                "preload_ramp_steps": int(R9_PRELOAD_RAMP_STEPS),
                "preload_hold_steps": int(R9_PRELOAD_HOLD_STEPS),
                "preload_rule": "bisect support worst design gap = -g* over "
                                "[alpha_stop, c] (40 iterations)",
                "gaps_at_preload_m": {n: float(g)
                                      for n, g in gaps_at_preload.items()},
            })
    else:
        for i in range(n_closure):
            s = _quintic((i + 1) / n_closure)
            alpha = s * alpha_closure_end if do_closure else 0.0
            add(q_arm, alpha, "approach")
        for i in range(n_squeeze):
            s = _quintic((i + 1) / n_squeeze)
            alpha = (alpha_closure_end + s * (c - alpha_closure_end)
                     if do_closure else 0.0)
            add(q_arm, alpha, "contact" if do_closure else "approach")

    # Carry alpha: v2-v5 keep squeezing to c through lift/hold; v7/v8 freeze
    # the support joints at the light-stop node (contract §5); v9 carries the
    # preload node alpha_preload (contract EXP-20261203-PICKUP-006 §5).
    alpha_carry = (preclose["alpha_preload"] if is_v9 else
                   preclose["alpha_stop"] if (is_v7 or is_v8) else c) \
        if do_closure else 0.0
    lift_arm = q_arm if mode == "C1_no_lift" else q_lift
    for i in range(n_lift):
        if mode == "C1_no_lift":
            add(q_arm, alpha_carry, "hold")
        else:
            s = _quintic((i + 1) / n_lift)
            add(q_arm + s * (lift_arm - q_arm), alpha_carry, "lift")
    for _ in range(n_hold):
        add(lift_arm, alpha_carry, "hold")

    plan = {
        "teacher_version": teacher_version,
        "mode": mode,
        "candidate_id": candidate["id"],
        "family": candidate["family"],
        "tilt_deg": float(candidate["tilt_deg"]),
        "closure_fraction": c,
        # R3 (§15.5): only candidates that declare themselves contact targets
        # (contact_capable) are held to the non-empty contact-window rule.
        "contact_target": bool(candidate.get("contact_capable", False)),
        "overshoot_factor": float(cfg.OVERSHOOT_FACTOR),
        "alpha_env_final": alpha_carry,
        "effective_closure_final": (cfg.OVERSHOOT_FACTOR * alpha_carry
                                    if do_closure else 0.0),
        "effective_closure_final_non_support": alpha_carry,
        # Legacy v2/v3 field: the closure fraction the closing profile was
        # designed to reach.  v5 ends there in command space (alpha_carry==c);
        # v7 light-stops below it, but the closure target stays c so the field
        # remains comparable across revisions R1-R7.
        "effective_closure_at_closure_end": (c if do_closure else 0.0),
        "support_active_idx": list(SUPPORT_ACTIVE_IDX),
        "non_support_active_idx": list(NON_SUPPORT_ACTIVE_IDX),
        "lift_height_m": LIFT_HEIGHT_M if mode != "C1_no_lift" else 0.0,
        "arm_start": [float(x) for x in arm_start],
        "q_arm": [float(x) for x in q_arm],
        "q_lift": [float(x) for x in q_lift],
        "q_env_closed": [float(x) for x in q_env_closed],
        "lift_check": lift_check,
        "approach": approach_meta,
        "phase_steps": {
            "approach": n_approach + n_closure,
            "contact": (n_squeeze + n_gate) if do_closure else 0,
            "lift": n_lift if mode != "C1_no_lift" else 0,
            "hold": n_hold + (n_lift if mode == "C1_no_lift" else 0),
        },
        "timing": {"approach": int(n_approach), "closure": int(n_closure),
                   "squeeze": int(n_squeeze), "lift": int(n_lift),
                   "hold": int(n_hold)},
        "n_steps": len(steps),
        "steps": steps,
    }
    if preclose is not None:
        # v4/v5/v7/v8 only: keeps v2/v3 plan dictionaries (and their digests)
        # intact.
        plan["preclose"] = preclose
    if (is_v7 or is_v8 or is_v9) and preclose is not None:
        # Contract §5 convenience fields (also inside "preclose").
        plan["alpha_fine_start"] = preclose["alpha_fine_start"]
        plan["alpha_stop"] = preclose["alpha_stop"]
        plan["gaps_at_stop_mm"] = {
            n: g * 1e3 for n, g in preclose["gaps_at_stop_m"].items()}
    if is_v9 and preclose is not None:
        # Contract PICKUP-006 §5: the preload block frozen into the plan.
        # ``run_plan`` needs no gate for v9 (none is written): it executes the
        # preload ramp/hold and lifts immediately afterwards.
        squeeze_first = n_approach + n_closure
        ramp_first = squeeze_first + R7_COARSE_STEPS + R7_FINE_STEPS
        hold_first = ramp_first + R9_PRELOAD_RAMP_STEPS
        plan["alpha_preload"] = preclose["alpha_preload"]
        plan["gaps_at_preload_mm"] = {
            n: g * 1e3 for n, g in preclose["gaps_at_preload_m"].items()}
        plan["preload"] = {
            "alpha": preclose["alpha_preload"],
            "alpha_stop": preclose["alpha_stop"],
            "gap_target_m": preclose["preload_gap_m"],
            "gaps_at_preload_m": preclose["gaps_at_preload_m"],
            "worst_gap_at_preload_m": float(min(
                preclose["gaps_at_preload_m"].values())),
            "ramp_steps": int(R9_PRELOAD_RAMP_STEPS),
            "hold_steps": int(R9_PRELOAD_HOLD_STEPS),
            "ramp_first_step": int(ramp_first),
            "ramp_last_step": int(hold_first - 1),
            "hold_first_step": int(hold_first),
            "hold_last_step": int(hold_first + R9_PRELOAD_HOLD_STEPS - 1),
            "rule": preclose["preload_rule"],
            "carry": "alpha_preload held through lift and hold",
        }
    if is_v8 and n_gate > 0:
        # Contract PICKUP-005 §5: the pre-lift gate, frozen into the plan.
        # ``run_plan`` executes the window steps and lifts early on K
        # consecutive qualifying steps; on timeout it never lifts (it holds
        # the settle pose, ``hold_arm``/``hold_alpha``, to the plan end).
        plan["lift_gate"] = {
            "window_steps": int(n_gate),
            "window_first_step": int(n_approach + n_closure + n_squeeze),
            "k_consecutive": int(R8_GATE_K),
            "rel_vel_max_mps": float(R8_GATE_REL_VEL_MPS),
            "in_hand_radius_m": float(R8_GATE_IN_HAND_RADIUS_M),
            "on_timeout": "no_lift",
            "hold_alpha": float(alpha_carry),
            # hold_arm is filled after the A1 trim is applied below.
        }
    # No plan is usable until its intended path is certified collision-free.
    # This raises instead of returning a plan that would knock the ball away.
    plan["preflight"] = verify_plan_path(
        kin, plan, raise_on_fail=bool(enforce_preflight))
    if trim is not None:
        # v5/v7: the pre-flight above certified the *intended* (untrimmed)
        # design geometry, R4-identically -- the frozen §15.5 window rule keeps
        # acting on the design pose.  Only now the A1 command trim is added to
        # the closure/dwell/squeeze steps; the trimmed execution geometry is
        # certified in achieved space by static_cert.json (A1), not here.
        if is_v7 or is_v8 or is_v9:
            first = R7_TRIM_FIRST_STEP
            n_trim = R7_TRIM_N_STEPS
        else:
            first = R5_TRIM_FIRST_STEP
            n_trim = R5_TRIM_N_STEPS
        last = first + n_trim
        if first != n_approach or last != n_approach + n_closure + n_squeeze:
            raise RuntimeError(
                "v5/v7/v8/v9 trim window %d-%d does not match the closure+dwell+"
                "squeeze segments of this timing" % (first, last - 1))
        window = np.asarray([s["arm"] for s in steps[first:last]],
                            dtype=float)
        if not np.allclose(window, q_arm[None, :], atol=1e-12, rtol=0.0):
            raise RuntimeError(
                "v5/v7/v8/v9 trim window arm commands are not the constant "
                "design pose")
        # v8/v9 (contracts PICKUP-005 §5 / PICKUP-006 §5): carry the same trim
        # through lift and hold commands, so no step can drop it in one
        # control step (the measured v7 lift-onset transient).  v5/v7 keep
        # their registered windows unchanged.
        apply_end = len(steps) if (is_v8 or is_v9) else last
        for step in steps[first:apply_end]:
            step["arm"] = [float(x) for x in (
                np.asarray(step["arm"], dtype=float)
                + _trim_at_alpha(trim, step["alpha"]))]
        alpha_ref = float(preclose["alpha"]) if preclose else 0.0
        plan["arm_intended"] = [float(x) for x in q_arm]
        plan["command_trim"] = trim
        plan["trim_window"] = {
            "first_step": int(first),
            "last_step": int(last - 1),
            "n_steps": int(last - first),
            "arm_executed_at_alpha_pre": [
                float(x) for x in (q_arm + _trim_at_alpha(trim, alpha_ref))],
        }
        if is_v8:
            gate = plan["lift_gate"]
            last_gate = int(gate["window_first_step"]
                            + gate["window_steps"] - 1)
            gate["hold_arm"] = [float(x) for x in steps[last_gate]["arm"]]
            a = np.asarray(steps[last_gate]["arm"], dtype=float)
            b = np.asarray(steps[last_gate + 1]["arm"], dtype=float)
            plan["trim_carry"] = {
                "first_step": int(first),
                "last_step": int(len(steps) - 1),
                "n_steps": int(len(steps) - first),
                "note": "v8 applies the A1 command trim to every step from "
                        "100 to the plan end (gate/lift/hold included); no "
                        "trim jump at the settle->lift boundary",
                "settle_to_lift_max_delta_rad": float(np.max(np.abs(b - a))),
            }
        if is_v9:
            # Contract PICKUP-006 §5: trim carried 100..plan end (preload
            # ramp/hold, lift, hold included); the settle->lift boundary is
            # the last squeeze step (254) -> first lift step (255), where the
            # command must differ only by the lift quintic first increment.
            last_squeeze = n_approach + n_closure + n_squeeze - 1
            a = np.asarray(steps[last_squeeze]["arm"], dtype=float)
            b = np.asarray(steps[last_squeeze + 1]["arm"], dtype=float)
            plan["trim_carry"] = {
                "first_step": int(first),
                "last_step": int(len(steps) - 1),
                "n_steps": int(len(steps) - first),
                "note": "v9 applies the A1 command trim to every step from "
                        "100 to the plan end (preload/lift/hold included); no "
                        "trim jump at the preload->lift boundary and alpha is "
                        "held at alpha_preload across it",
                "settle_to_lift_max_delta_rad": float(np.max(np.abs(b - a))),
            }
    return plan


# ── rollout + recording ─────────────────────────────────────────────────────

def _blank_record():
    return {key: [] for key in RECORD_KEYS}


def _append(record, state, phase):
    contacts = state["contacts"]
    record["time_s"].append(float(state["sim_time_s"]))
    record["phase"].append(phase)
    record["ball_bottom_z"].append(float(state["ball_bottom_z"]))
    record["ball_table_contact"].append(bool(contacts["ball_table"]))
    record["ball_in_palm"].append([float(x) for x in state["ball_in_palm"]])
    record["ball_palm_rel_pos"].append(
        [float(x) for x in state["ball_palm_rel_pos"]])
    record["ball_palm_rel_vel"].append(
        [float(x) for x in state["ball_palm_rel_vel"]])
    record["thumb_support"].append(bool(contacts["thumb_support"]))
    record["opposing_support"].append(bool(contacts["opposing_support"]))
    record["forbidden_contact"].append(bool(contacts["forbidden_contact"]))
    record["penetration_max"].append(
        float(contacts["forbidden_penetration_m"]))
    record["joint_limit_violation"].append(
        bool(state["joint_limit_violation"]))
    record["nan_state"].append(bool(state["nan_state"]))
    # R3 (§15.4): achieved (implemented) finger joints, pure recording.
    record["hand_q_achieved"].append([float(x) for x in state["hand_q"]])
    record["hand_mimic_q_achieved"].append(
        [float(x) for x in state["hand_mimic_q"]])


def _support_forces(env):
    """Peak normal contact force (N) at each support finger, this instant."""
    d = env.data
    forces = {"thumb": 0.0, "index": 0.0, "middle": 0.0}
    opp = env.support_body_ids["opposing"]
    role_by_body = {env.support_body_ids["thumb"]: "thumb",
                    opp[0]: "index", opp[1]: "middle"}
    f6 = np.zeros(6, dtype=np.float64)
    for ci in range(d.ncon):
        con = d.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        if env.ball_geom not in (g1, g2):
            continue
        other = int(env.model.geom_bodyid[g2 if g1 == env.ball_geom else g1])
        role = role_by_body.get(other)
        if role is None:
            continue
        mujoco.mj_contactForce(env.model, d, ci, f6)
        forces[role] = max(forces[role], float(abs(f6[0])))
    return forces


def run_plan(env, plan, reset_kwargs=None, on_step=None):
    """Execute one episode; return the criteria record and diagnostics.

    ``reset_kwargs`` is forwarded to ``env.reset`` (screen ball offsets).
    ``on_step(env, step_index, cmd)`` is called after each control step; it is
    used by the screen runner for offscreen rendering and never writes state.

    Teacher v8 plans carry a ``lift_gate`` (contract EXP-20261203-PICKUP-005
    §5).  The gate window steps are ordinary plan steps (phase "contact", the
    settle pose); after each one the in-hand state is evaluated:

    * K consecutive qualifying steps (both-support, ``|ball_palm_rel_vel| <=
      rel_vel_max_mps``, ``|ball_in_palm - IN_HAND_CENTER_M| <=
      in_hand_radius_m``) -> the remaining window steps are skipped and the
      lift starts on the next step;
    * no qualifying run by the end of the window -> the plan never lifts: the
      lift/hold steps are replaced by the registered ``hold_arm``/``hold_alpha``
      command (phase "contact") to the plan end.

    The record therefore holds only executed control steps; the gate outcome
    is reported once, in ``diag["gate"]``.  v2-v7 and v9 plans have no gate and
    are executed exactly step by step as built.
    """
    env.set_grasp({"q_hand_closed": np.asarray(plan["q_env_closed"],
                                               dtype=float)})
    pre = plan.get("preflight")
    if pre is not None and not pre["pass"]:
        raise RuntimeError(
            "refusing to run a plan that failed its own pre-flight: %s"
            % "; ".join(pre["violations"]))
    env.reset(**(reset_kwargs or {}))

    gate = plan.get("lift_gate")
    gate_state = None
    if isinstance(gate, dict):
        gate_state = {
            "result": None,          # "pass" | "timeout"
            "streak": 0,
            "streak_max": 0,
            "wait_steps": None,
            "pass_step": None,
            "window_first_step": int(gate["window_first_step"]),
            "window_steps": int(gate["window_steps"]),
            "k_consecutive": int(gate["k_consecutive"]),
            "rel_vel_max_mps": float(gate["rel_vel_max_mps"]),
            "in_hand_radius_m": float(gate["in_hand_radius_m"]),
            "hold_arm": np.asarray(gate["hold_arm"], dtype=float),
            "hold_alpha": float(gate["hold_alpha"]),
        }
        gate_state["window_last_step"] = (gate_state["window_first_step"]
                                          + gate_state["window_steps"] - 1)
        gate_state["hold_cmd"] = {
            "arm": [float(x) for x in gate_state["hold_arm"]],
            "alpha": gate_state["hold_alpha"],
            "phase": "contact",
        }

    def gate_in_window(i):
        return (gate_state is not None
                and gate_state["window_first_step"] <= i
                <= gate_state["window_last_step"])

    record = _blank_record()
    state = env.get_full_state()
    _append(record, state, plan["steps"][0]["phase"])
    forces0 = _support_forces(env)

    diag = {"ball_center": [list(state["ball_pose"][:3])],
            "ball_linvel": [list(state["ball_linvel"])],
            "ball_hand_penetration_m": [float(
                state["contacts"]["ball_hand_penetration_m"])],
            "thumb_force_n": [forces0["thumb"]],
            "index_force_n": [forces0["index"]],
            "middle_force_n": [forces0["middle"]],
            "alpha_cmd": [0.0], "arm_cmd": [list(env.data.qpos[env.arm_qadr])]}
    center = np.asarray(cfg.IN_HAND_CENTER_M, dtype=float)
    for i, cmd in enumerate(plan["steps"]):
        if gate_in_window(i) and gate_state["result"] == "pass":
            continue                       # gate passed: skip remaining window
        exec_cmd = cmd
        if (gate_state is not None and i > gate_state["window_last_step"]):
            if gate_state["result"] is None:
                gate_state["result"] = "timeout"
                gate_state["wait_steps"] = int(gate_state["window_steps"])
            if gate_state["result"] == "timeout":
                exec_cmd = gate_state["hold_cmd"]   # no lift: hold the grasp
        action = np.concatenate([np.asarray(exec_cmd["arm"], dtype=float),
                                 [exec_cmd["alpha"]]])
        env.step(action)
        state = env.get_full_state()
        _append(record, state, exec_cmd["phase"])
        forces = _support_forces(env)
        diag["ball_center"].append([float(x) for x in state["ball_pose"][:3]])
        diag["ball_linvel"].append([float(x) for x in state["ball_linvel"]])
        diag["ball_hand_penetration_m"].append(float(
            state["contacts"]["ball_hand_penetration_m"]))
        diag["thumb_force_n"].append(forces["thumb"])
        diag["index_force_n"].append(forces["index"])
        diag["middle_force_n"].append(forces["middle"])
        diag["alpha_cmd"].append(float(exec_cmd["alpha"]))
        diag["arm_cmd"].append([float(x) for x in env.data.qpos[env.arm_qadr]])
        if (gate_in_window(i) and gate_state["result"] is None):
            contacts = state["contacts"]
            ok = (bool(contacts["thumb_support"])
                  and bool(contacts["opposing_support"])
                  and float(np.linalg.norm(np.asarray(
                      state["ball_palm_rel_vel"], dtype=float)))
                  <= gate_state["rel_vel_max_mps"]
                  and float(np.linalg.norm(np.asarray(
                      state["ball_in_palm"], dtype=float) - center))
                  <= gate_state["in_hand_radius_m"])
            gate_state["streak"] = gate_state["streak"] + 1 if ok else 0
            gate_state["streak_max"] = max(gate_state["streak_max"],
                                           gate_state["streak"])
            if gate_state["streak"] >= gate_state["k_consecutive"]:
                gate_state["result"] = "pass"
                gate_state["pass_step"] = int(i)
                gate_state["wait_steps"] = int(
                    i - gate_state["window_first_step"] + 1)
        if on_step is not None:
            on_step(env, i, exec_cmd)

    gate_summary = None
    if gate_state is not None:
        gate_summary = {
            "result": gate_state["result"],
            "pass_step": gate_state["pass_step"],
            "wait_steps": gate_state["wait_steps"],
            "streak_max": int(gate_state["streak_max"]),
            "k_consecutive": int(gate_state["k_consecutive"]),
            "window_first_step": int(gate_state["window_first_step"]),
            "window_steps": int(gate_state["window_steps"]),
            "rel_vel_max_mps": float(gate_state["rel_vel_max_mps"]),
            "in_hand_radius_m": float(gate_state["in_hand_radius_m"]),
            "lifted": bool(gate_state["result"] == "pass"),
        }
    record = {k: np.asarray(v) for k, v in record.items()}
    diag = {k: np.asarray(v) for k, v in diag.items()}
    if gate_summary is not None:
        diag["gate"] = gate_summary
    return record, diag
