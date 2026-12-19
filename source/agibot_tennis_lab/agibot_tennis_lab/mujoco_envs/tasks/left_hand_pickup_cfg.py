"""Frozen configuration for the A3 left-hand tabletop pickup task.

Contract: EXP-20261130-PICKUP-001 (see
docs/research_agent/contracts/EXP-20261130-PICKUP-001-contact-feasibility.md).

Scope of this module: timing, candidate parameterization, static-gate
thresholds, success criteria, phase timeouts, contact monitoring groups and
the in-hand region reference.  Every number here is part of the pre-registered
A0 frozen setup and MUST NOT be changed in response to screen/confirm
rollouts.

The pickup scene is a separate asset; the frozen drop-serve scene, assets,
references and JSONs are not touched.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# ── Paths ────────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parents[5]
SCENE_PATH = (
    REPO_ROOT
    / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_pickup_scene.xml"
)
BODY_XML = (
    REPO_ROOT
    / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_body.xml"
)
BALL_XML = (
    REPO_ROOT
    / "deploy/src/models/bin/cfg/model_omnihand/pingpong_ball_toss.xml"
)
TABLE_XML = REPO_ROOT / "deploy/src/models/bin/cfg/model/pingpong_table.xml"
DROP_SERVE_SCENE = (
    REPO_ROOT
    / "deploy/src/models/bin/cfg/model_omnihand/"
    "a3_omnihand_drop_serve_physical_grasp_scene.xml"
)

# ── Time base ────────────────────────────────────────────────────────────────

SIM_DT = 2.5e-4                 # MuJoCo physics step (s), matches old scenes
DECIMATION = 80                 # physics steps per control step
CONTROL_DT = SIM_DT * DECIMATION        # 0.02 s -> 50 Hz
EPISODE_LENGTH_S = 8.0
MAX_EPISODE_STEPS = int(round(EPISODE_LENGTH_S / CONTROL_DT))  # 400

# Phase timeouts (contract §4: frozen before sampling).
PHASE_TIMEOUTS_S = {
    "approach": 2.0,
    "closure": 1.0,
    "squeeze": 0.3,
    "lift": 1.5,
    "hold": 0.5,
    "episode": EPISODE_LENGTH_S,
}

# ── Stationary setup ─────────────────────────────────────────────────────────

PELVIS_X = 0.30
PELVIS_POSE = np.array([PELVIS_X, 0.0, 1.06839, 1.0, 0.0, 0.0, 0.0])
BASE_WELD_RELPOSE = PELVIS_POSE.copy()

BALL_BODY = "toss_ball"
BALL_NOMINAL = np.array([0.68, 0.15, 0.78])
BALL_RADIUS_M = 0.02
PARKED_TABLE_BALL_BODY = "pingpong_ball"
PARKED_TABLE_BALL_QPOS = np.array([10.0, 10.0, 0.5, 1.0, 0.0, 0.0, 0.0])
PARKED_BALL_MIN_DISTANCE_M = 1.0   # audit: parked ball must stay far away

TABLE_TOP_Z = 0.76
TABLE_NEAR_EDGE_X = 0.60
TABLE_FAR_EDGE_X = 3.34
TABLE_HALF_WIDTH_Y = 0.7625
NET_X = 1.97
TABLE_FOOTPRINT = (TABLE_NEAR_EDGE_X, TABLE_FAR_EDGE_X,
                   -TABLE_HALF_WIDTH_Y, TABLE_HALF_WIDTH_Y)

# ── Joint / actuator mapping (resolved by name at runtime) ──────────────────

ARM_JOINTS = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
)

HAND_ACTIVE_JOINTS = (
    "L_thumb_roll_joint",
    "L_thumb_abad_joint",
    "L_thumb_mcp_joint",
    "L_index_abad_joint",
    "L_index_pip_joint",
    "L_middle_pip_joint",
    "L_ring_abad_joint",
    "L_ring_pip_joint",
    "L_pinky_abad_joint",
    "L_pinky_pip_joint",
)

# (mimic joint, source joint, polycoef[1]); mirror of the MJCF equalities.
HAND_MIMIC = (
    ("L_thumb_pip_joint", "L_thumb_mcp_joint", 1.33),
    ("L_thumb_dip_joint", "L_thumb_mcp_joint", 1.30),
    ("L_index_dip_joint", "L_index_pip_joint", 1.097),
    ("L_middle_dip_joint", "L_middle_pip_joint", 1.097),
    ("L_ring_dip_joint", "L_ring_pip_joint", 1.097),
    ("L_pinky_dip_joint", "L_pinky_pip_joint", 1.097),
)

# Fixed fully-open left-hand pose (10 active joints) used for pre-grasp and as
# the alpha=0 end of every closure path.
HAND_OPEN = np.array(
    [-0.6, 0.9, -0.05, 0.02, 0.05, 0.05, -0.02, 0.05, -0.02, 0.05]
)

SUPPORT_GEOMS = {
    "thumb": "L_thumb_dip_link_collision_0",
    "index": "L_index_dip_link_collision_0",
    "middle": "L_middle_dip_link_collision_0",
}
PALM_BODY = "L_palm"
HAND_BASE_BODY = "left_omnihand_base_link"

# ── Candidate parameterization (contract §5) ────────────────────────────────

FAMILIES = ("GI", "GIM")            # thumb-index / thumb-index-middle
CLOSURE_FRACTIONS = (0.5, 0.75, 1.0)

# Approach tilt = elevation of the support contacts above the ball equator.
# Selection rule (static only, frozen at A0): scan A0_TILT_SCAN_DEG, keep every
# (family, tilt) whose deterministic IK solution passes all static gates, then
# freeze the two tilts with the largest minimum table clearance.  The grid and
# rule are evaluated by pickup.grasp_candidates.scan_tilts(); results are
# recorded in frozen_setup.json and static_results.json.
A0_TILT_SCAN_DEG = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0)
TILT_DEGREES = (30.0, 40.0)         # outcome of the rule; re-verified at A0

# ── Revision R2: enveloping ("wrap") family, lower-hemisphere contact ───────
#
# Registered in contract §14.  R1 smoke/screen showed the frozen top-cap pinch
# closes only halfway; this revision adds a *family* whose IK asks the support
# contacts to sit at or below the ball equator (negative tilt = lower
# hemisphere) so the fingers envelope the ball instead of capping it.
#
# Additive only: cfg.FAMILIES, A0_TILT_SCAN_DEG, TILT_DEGREES, every static
# gate, every path gate and every success threshold keep the A0 v2 values.  The
# IK residual, the gate set and the closure-path gates are literally the same
# functions; the only changes are (a) the tilt targets used to build h_target,
# (b) the deterministic warm-start chain and (c) explicit registered seed poses
# (they change *how a pose is found*, never how it is judged).  Nothing here
# re-anchors IN_HAND_CENTER_M: the R2 freeze *records* the distance of each wrap
# candidate to the frozen in-hand centre as a diagnostic and the official
# verdict keeps using the frozen centre and radius.

WRAP_FAMILY = "WRAP"
WRAP_SUPPORT_JOINTS = ("thumb", "index", "middle")

# Descending continuation grid, started from the frozen v2 GI-T30 IK solution.
# 5.0 was added before any A0 v3 run or research episode: the read-only static
# survey (contract 14.8/14.10) located the admissible envelope basin at the 5
# degree curl, which the original (20,10,0,-10) grid skipped.
WRAP_TILT_SCAN_DEG = (20.0, 10.0, 5.0, 0.0, -10.0)
WRAP_TILT_SELECTION_RULE = (
    "scan WRAP_TILT_SCAN_DEG with the frozen residual/gates; a wrap tilt is "
    "admissible when its pose passes every static and closure-path gate "
    "(frozen IK chain first, else a registered explicit seed); freeze the two "
    "LOWEST admissible tilts (tie: larger table clearance)")
WRAP_TILT_DEGREES = (5.0,)          # outcome of the rule; re-verified at A0 v3

# Envelope metric: share of a support-dip mesh whose vertices lie within
# (ball radius + WRAP_BAND_M) of the ball centre in the commanded pose.
# Recorded per candidate; never used as a gate.  The same share restricted to
# vertices below the ball equator quantifies lower-hemisphere wrapping.
WRAP_BAND_M = 0.003

# Explicit wrap seeds (contract 14.10).  A seed replaces only *how the pose was
# found*; every frozen gate is still applied to the pose itself, unchanged.
# Provenance: read-only static survey of 2026-12-01 (228 arm-realized poses, 0
# research episodes).  The listed pose passes all static and closure-path gates
# with thumb/middle contacts below the ball equator.
WRAP_SEED_SELECTION_RULE = (
    "read-only static survey (9 curl tilts x 1600 palm-ball axes x 4 spins, "
    "realized through the 7-DOF arm IK and scored by the unmodified frozen "
    "gates); keep poses that pass every static and closure-path gate, lie "
    "inside the frozen in-hand region, and have their lowest support contact "
    "below the ball equator; take the smallest lowest-contact elevation, ties "
    "on larger table clearance, then smaller distance to the frozen centre")

WRAP_SEED_POSES = (
    {
        "label": "WRAPSEED-T05-DEEPEST",
        "tilt_deg": 5.0,
        "q17": (
            -0.369375208, 0.087275420, -1.205173848, 1.066274690,
            0.051561755, 0.375050542, 0.674569964,
            -0.906837095, 0.595072168, -0.413227628, 0.038614387,
            0.333990445, 0.540975047, -0.030000009, 1.453530000,
            -0.030000001, 0.176219988,
        ),
        "provenance": {
            "source": "static orientation survey (no episodes, no gate change)",
            "curl_tilt_deg": 5.0,
            "spin_about_palm_ball_axis_rad": 0.0,
            "selection_rule": WRAP_SEED_SELECTION_RULE,
        },
    },
)

# ── Deterministic IK solver (17 DOF: 7 arm + 10 hand active) ────────────────

# Two fixed multistart seeds (arm 7 + hand 10).  Order matters for determinism.
IK_SEEDS = (
    np.array([
        -0.4893, 0.2650, -1.2855, 0.9187, 0.1867, 0.2845, 0.0903,
        -0.75, 0.75, -0.30, 0.03, 0.20, 0.15, -0.02, 0.15, -0.02, 0.15,
    ]),
    np.array([
        -0.378, 0.15, -1.199, 1.0462, 0.2482, 0.2888, 0.475,
        -0.725, 0.5374, -0.6292, 0.0279, 0.2233, 0.2, -0.02, 0.2, -0.02, 0.2,
    ]),
)
IK_BOUNDS_EPS = 1e-3
IK_MAX_NFEV = 1500
IK_XTOL = 1e-12
IK_FTOL = 1e-12
IK_SUPPORT_TARGET_M = 0.0010
IK_SUPPORT_HARD_M = 0.0005          # residual turns on below this penetration
IK_SUPPORT_PENALTY = 400.0
IK_SUPPORT_WEIGHT = 200.0
IK_HEIGHT_WEIGHT = 100.0
IK_OPPOSITION_WEIGHT = 80.0
IK_NONSUPPORT_TARGET_M = 0.005
IK_NONSUPPORT_WEIGHT = 30.0
IK_TABLE_TARGET_M = 0.005
IK_TABLE_WEIGHT = 300.0
IK_JOINT_MARGIN_TARGET_RAD = 0.03
IK_JOINT_MARGIN_WEIGHT = 30.0
MIDDLE_STAGE_MAX_NFEV = 500
MIDDLE_SELF_GAP_MIN_M = 0.003

# ── Static gates (A0; frozen before any rollout) ────────────────────────────

GATE_SUPPORT_MIN_M = 0.0            # no penetration of support dips
GATE_SUPPORT_MAX_M = 0.002          # support dips must be within 2 mm
GATE_OTHER_BALL_MIN_M = 0.003       # non-support hand meshes vs ball
GATE_TABLE_MIN_M = 0.005            # all hand vertices vs table top
GATE_JOINT_MARGIN_MIN_RAD = 0.02
GATE_OPPOSITION_MIN_DEG = 150.0     # thumb vs >=1 opposing support (angle between
                                    # horizontal outward normal projections)
GATE_FRICTION_MU = 1.5              # MuJoCo hand-ball mixing result (measured)
GATE_CONE_FACETS = 16               # inscribed polyhedral friction cone
GATE_REQUIRED_MU_RATIO_MAX = 1.0    # required mu / 1.5

# Closure-path gates (21 samples from alpha=0 to alpha=1).
PATH_SAMPLES = 21
PATH_TABLE_MIN_M = 0.002
PATH_PENETRATION_MIN_M = -1e-4
PREGRASP_BALL_MIN_M = 0.005
PREGRASP_TABLE_MIN_M = 0.010
# One extra sample beyond c_max for the contact-seeking squeeze of the teacher.
OVERSHOOT_FACTOR = 1.05
OVERSHOOT_SUPPORT_MIN_M = -0.002    # normal soft-contact allowance (contract §7.5)
OVERSHOOT_OTHER_MIN_M = 0.0
OVERSHOOT_TABLE_MIN_M = 0.002

# Active hand joints that receive the teacher squeeze (indices into
# HAND_ACTIVE_JOINTS).  Ring/pinky keep the A0-gated closure pose so their
# joint ranges are never exceeded.  Single source of truth for teacher,
# candidate table and A0 verification.
SUPPORT_HAND_JOINTS = (
    "L_thumb_roll_joint", "L_thumb_abad_joint", "L_thumb_mcp_joint",
    "L_index_abad_joint", "L_index_pip_joint", "L_middle_pip_joint",
)
SUPPORT_ACTIVE_IDX = tuple(HAND_ACTIVE_JOINTS.index(j) for j in SUPPORT_HAND_JOINTS)
NON_SUPPORT_ACTIVE_IDX = tuple(
    i for i in range(len(HAND_ACTIVE_JOINTS)) if i not in SUPPORT_ACTIVE_IDX)

# Revision R1 screen eligibility (contract §13): a candidate is
# "contact_capable" when its own teacher squeeze pose, support =
# OPEN + OVERSHOOT*frac*(q_full-OPEN) and non-support = OPEN + frac*(q_full-OPEN),
# places every support dip within +-CONTACT_CAPABLE_MAX_GAP_M of the ball.
CONTACT_CAPABLE_MAX_GAP_M = 0.002

# ── Success criteria (contract §7) ──────────────────────────────────────────

SUCCESS_LIFT_HEIGHT_M = 0.05        # ball bottom >= table + 0.05
SUCCESS_HOLD_TIME_S = 0.5
SUCCESS_BALL_PALM_DISP_M = 0.01
SUCCESS_BALL_PALM_VEL_MPS = 0.05
SUCCESS_MAX_PENETRATION_M = 0.002
SUCCESS_REQUIRE_SUPPORT_EVERY_SAMPLE = True
SUCCESS_PHASE_ORDER = ("approach", "contact", "separation", "lift", "hold")

# In-hand region: sphere in the L_palm frame; center is written by A0 from the
# first statically feasible candidate (GIM-T30-C100), never from rollouts.
# The value below is that candidate's static ball position in the L_palm frame;
# run_a0.py re-derives it and fails if the two differ by more than 1e-4 m.
IN_HAND_FRAME_BODY = PALM_BODY
IN_HAND_RADIUS_M = 0.025
IN_HAND_CENTER_REFERENCE_CANDIDATE = "GIM-T30-C100"
IN_HAND_CENTER_CENTER_TOLERANCE_M = 1e-4
IN_HAND_CENTER_M = np.array(
    [0.06935492653859451, -0.024797154152741484, 0.14799087036397307]
)

# ── Contact monitoring (contract §4, §7.5) ─────────────────────────────────

# Forbidden contacts are evaluated by pickup.criteria / pickup.audit against
# body-name groups resolved from the model.  Normal soft ball-hand contact is
# expected and is *not* a violation.
MONITOR_REQUIRED_SUPPORT = {
    "thumb": ("L_thumb_dip_link",),
    "opposing": ("L_index_dip_link", "L_middle_dip_link"),
}
MONITOR_FORBIDDEN = {
    "hand_arm_vs_table": "any left-arm/hand body vs pingpong_table geoms",
    "ball_vs_robot_except_left_hand": "toss_ball vs non-left-hand robot bodies",
    "self_collision_hand": "non-adjacent left-hand bodies vs each other",
    "ball_vs_table_after_separation": "toss_ball vs table once lifted",
}

# ── Controls (not executed in A0) ──────────────────────────────────────────

CONTROL_DEFINITIONS = {
    "C0_open_hand": "same wrist path, fingers held at HAND_OPEN",
    "C1_no_lift": "same approach+closure, wrist target not raised",
}

# ── Commands recorded in the frozen setup ──────────────────────────────────

A0_COMMAND = (
    "python scripts/mujoco_rl/pickup/run_a0.py "
    "--run-id <YYYYMMDD-HHMM_A0-pickup-static>"
)
