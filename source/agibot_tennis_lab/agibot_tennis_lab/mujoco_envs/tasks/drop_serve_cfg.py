"""Configuration for drop-serve target training environment.

Defines timing, action/observation dimensions, and target sampling for the
target-conditioned drop-serve task.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys

import numpy as np

# Import table geometry without triggering Isaac Lab dependencies.  Support
# both installed-package imports and the repository's standalone script style.
try:
    from ...serve_metrics import (
        TABLE_LENGTH,
        TABLE_WIDTH,
        TABLE_HEIGHT,
        TABLE_NEAR_EDGE_X,
        TABLE_FAR_EDGE_X,
        NET_CENTER_X as NET_X,
        NET_TOP_Z,
        NET_WIDTH,
    )
except ImportError:
    _serve_metrics_path = Path(__file__).resolve().parents[3] / "serve_metrics.py"
    if str(_serve_metrics_path.parent) not in sys.path:
        sys.path.insert(0, str(_serve_metrics_path.parent))
    from serve_metrics import (
        TABLE_LENGTH,
        TABLE_WIDTH,
        TABLE_HEIGHT,
        TABLE_NEAR_EDGE_X,
        TABLE_FAR_EDGE_X,
        NET_CENTER_X as NET_X,
        NET_TOP_Z,
        NET_WIDTH,
    )

# Default scene uses a free ball and real left-hand contacts.  The old
# a3_omnihand_drop_serve_scene.xml remains available as a frozen weld baseline.
_SCENE_PATH = (
    Path(__file__).resolve().parents[5]
    / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_physical_grasp_scene.xml"
)

_VERTICAL_DROP_REFERENCE_DIR = (
    Path(__file__).resolve().parents[5]
    / "data/serve_reference/vertical_drop/extracted"
)

# ── Episode timing ───────────────────────────────────────────────────────────

HOLD_TIME_S = 0.10          # Physical hold before the fingers start opening
TOSS_RELEASE_S = 0.65       # Deprecated nominal release, kept for old artifacts
STRIKE_WINDOW_S = 0.50      # Time window for racket to contact ball
POST_STRIKE_S = 2.00        # Let ball fly after contact
EPISODE_LENGTH_S = HOLD_TIME_S + TOSS_RELEASE_S + STRIKE_WINDOW_S + POST_STRIKE_S

# ── Action / observation dimensions ──────────────────────────────────────────

# First version: right arm only (7D)
RIGHT_ARM_ACTION_DIM = 7

# Observation layout (right arm task):
# [0:3]   base angular velocity (rad/s)
# [3:6]   projected gravity (body frame)
# [6:13]  right arm joint positions relative to default (rad)
# [13:20] right arm joint velocities (rad/s, scaled)
# [20:23] ball position relative to racket (m, racket frame)
# [23:26] ball velocity relative to racket (m/s, racket frame)
# [26:29] racket normal direction (world frame)
# [29:31] target landing position relative to table center (m)
# [31:32] strike phase (0-1, time until expected contact)
# [32:39] last action (7D)
# [39:47] foot contacts (2 force + 4 CoP + 2 flags)
# [47:50] release-aware residual-policy channel (PPO stage 1):
#   [47] ball held by the left hand (1 while finger-ball contact is live)
#   [48] measured release speed |v| in m/s (0 until the release is confirmed)
#   [49] residual authority gate (1 while the residual action reaches the arm)
RIGHT_ARM_OBS_DIM = 50
OBS_BALL_IN_LEFT_HAND = 47
OBS_RELEASE_SPEED = 48
OBS_RELEASE_GATE = 49

# ── Ball grasp pose ──────────────────────────────────────────────────────────

# Palm-local ball center recovered from the attached physical-grasp replay and
# shifted 1 mm toward the palm, 6 mm toward the finger fan, and 1 mm downward
# to start with palm/index/middle/ring contact in this scene's collision model.
BALL_IN_PALM_POS = np.array([0.03259624, -0.01297243, 0.10804422], dtype=np.float32)

# ── Left arm hold pose (matched to the physical-grasp replay) ────────────────

# IK solution that preserves the already-validated ball release location while
# rotating the palm into a visible cupped-hand pose.  The replay-matched finger
# geometry still starts with palm/index/middle/ring contact.
LEFT_ARM_HOLD_POSE = np.array(
    [-1.3033, -0.0872665, -1.5662, -0.3061, 2.0985, 0.2180, 0.0613],
    dtype=np.float32,
)

# ── Ball properties ──────────────────────────────────────────────────────────

BALL_RADIUS_M = 0.02        # Regulation ball radius
GRAVITY_MPS2 = 9.81

# ── Target sampling ──────────────────────────────────────────────────────────

# First version: single fixed target at center of opponent table
DEFAULT_TARGET_X = NET_X + 0.5  # 0.5m past net
DEFAULT_TARGET_Y = 0.0          # Center

# Future: discrete targets (left, center, right)
DISCRETE_TARGETS = np.array([
    [NET_X + 0.5, -0.4],  # Left
    [NET_X + 0.5,  0.0],  # Center
    [NET_X + 0.5,  0.4],  # Right
], dtype=np.float32)


@dataclass
class DropServeEnvCfg:
    """Configuration for drop-serve environment."""

    # Simulation
    sim_dt: float = 0.00025  # 0.25ms (match scene)
    decimation: int = 80     # 80 * 0.25ms = 20ms → 50 Hz control
    episode_length_s: float = EPISODE_LENGTH_S
    num_envs: int = 1
    model_path: str = str(_SCENE_PATH)
    clip_actions: float = 12.0

    # Physical grasp/release.  ``finger_open_start_s`` schedules only the first
    # opening command; actual release is detected from sustained contact loss.
    physical_grasp: bool = True
    finger_reference_data_dir: str = str(_VERTICAL_DROP_REFERENCE_DIR)
    finger_reference_open_s: float = 3.0
    finger_open_start_s: float = HOLD_TIME_S
    release_contact_free_s: float = 0.020
    # Finger-opening time-scale.  1.0 replays the authored opening trajectory at
    # its native speed (production default, unchanged behavior).  <1.0 stretches
    # the opening in real time so the fingers unclamp more gently, which is the
    # first lever against release-speed variance (the ball should leave by
    # gravity, not be flicked out).
    finger_open_rate: float = 1.0
    # Finger-command low-pass (EMA) coefficient, applied per physics substep.
    # 1.0 = OFF (raw trajectory, production default).  Smaller = the fingers
    # track the opening command more slowly and smoothly, damping the jerk that
    # can flick the ball at separation.
    finger_cmd_ema_alpha: float = 1.0

    # Release-speed feedforward (disturbance rejection at the strike).  Default
    # gain 0.0 = OFF (production unchanged; the ball is never re-velocity-forced).
    # When non-zero, the instant the real physical release is confirmed we shift
    # the RIGHT-arm strike phase by  gain * (|v_release| - nominal)  seconds via
    # the phase-locked reference, so a faster/slower emergent toss is met with a
    # compensating racket timing instead of faking the ball speed.
    release_speed_ff_gain: float = 0.0
    release_speed_ff_nominal: float = 0.29

    # Swing-speed feedforward (decouples depth from net clearance).  Default gain
    # 0.0 = OFF (production unchanged; the ball is never re-forced).  When non-zero,
    # at the confirmed real release the RIGHT-arm pre-contact window is stretched
    # to span = t_hit * tau while still ENDING at t_hit, where
    #  tau = 1 + gain*(|v_release| - nominal).
    # Empirically corr(landing_X, release_speed) = -0.88 (a fast toss lands SHORT),
    # so the correct two-sided compensation is a NEGATIVE gain: fast toss -> tau<1
    # (faster swing, longer landing); slow toss -> tau>1 (slower swing, shorter
    # landing).  tau is clamped to [0.3, 3.0]; contact TIME and POSE are unchanged.
    swing_speed_ff_gain: float = 0.0

    # Diagnostic-only release-velocity override.  Default OFF, so the production
    # physical release is untouched.  It is applied only AFTER the real
    # grasp -> finger-open -> sustained-contact-loss release is confirmed, so
    # the whole separation process still runs; we merely rescale the free ball's
    # velocity at that instant.  Purpose: attribute landing-X variance to release
    # speed magnitude vs direction.
    #   "none"              -> A: natural physical release (no override)
    #   "normalize_speed"    -> B: keep per-episode direction, set |v| = override_speed
    #   "set_mean_velocity"  -> C: set v = override_mean_velocity (all three axes)
    release_velocity_override_mode: str = "none"
    release_velocity_override_speed: float = 0.0
    release_velocity_override_mean_velocity: tuple = (0.0, 0.0, 0.0)

    # Noise scales
    root_pos_range: float = 0.0        # No base position noise initially
    root_rot_range: float = 0.0        # No base rotation noise initially
    root_vel_range: float = 0.01       # Small base velocity noise
    joint_pos_range: float = 0.005     # Small joint position noise
    joint_vel_range: float = 0.01      # Small joint velocity noise

    # PD gains
    pd_gain_scale: float = 1.0

    # Action scales for right arm joints (rad per unit action)
    right_arm_action_scales: dict[str, float] = field(default_factory=lambda: {
        "right_shoulder_pitch_joint": 0.20,
        # Needs >=0.182 rad/action to express the tested strike pose near
        # -1.96 rad with clip_actions=10 (default is -0.15 rad).
        "right_shoulder_roll_joint": 0.20,
        "right_shoulder_yaw_joint": 0.20,
        "right_elbow_joint": 0.20,
        "right_wrist_roll_joint": 0.15,
        "right_wrist_pitch_joint": 0.15,
        "right_wrist_yaw_joint": 0.15,
    })

    # Residual control (P4+)
    use_residual_control: bool = True
    reference_trajectory_path: str = str(
        Path(__file__).resolve().parents[5]
        / "artifacts/drop_serve/physical_grasp/center_reference_natural_arm.json"
    )
    use_target_reference_bank: bool = False
    target_reference_bank_path: str = str(
        Path(__file__).resolve().parents[5]
        / "artifacts/drop_serve/scripted/p1_multi_target/target_reference_bank.json"
    )
    # P8a: reference selection mode
    # - "discrete": use target_idx to select from bank (P7 compatible)
    # - "interpolate_y": interpolate between left/center/right based on target_y (P8a)
    # - "bilinear_xy": 2D interpolation (P8b, future)
    reference_selection_mode: str = "discrete"
    # P8a: continuous Y target range for interpolation
    continuous_target_x: float = float(NET_X + 0.5)
    # Defaults stay inside the available reference anchors.  Wider ranges need
    # additional anchors because interpolate_y deliberately forbids extrapolation.
    continuous_target_y_min: float = -0.40
    continuous_target_y_max: float = 0.40
    # P8a: interpolation anchor Y coordinates (must match bank entries)
    anchor_y_left: float = -0.40
    anchor_y_center: float = 0.00
    anchor_y_right: float = 0.40
    residual_scale: float = 0.08  # rad per unit residual action
    clip_residual: float = 3.0  # clip residual action to [-3, 3]
    # Residual authority gating.  False keeps the P4-P8 behaviour: the residual is
    # live for the whole episode.  True restricts it to the window in which the
    # release-aware policy may act - from the confirmed physical release until the
    # first ball-racket contact - and re-closes it for the follow-through.  A zero
    # action reproduces the reference trajectory exactly in both modes.
    residual_gating: bool = False
    # EXP-20261118-008: optional further restriction of the gated window to a
    # phase interval [lo, hi), where phase = (t - effective_release_time) / t_post
    # is the same open-loop quantity the policy sees in obs[31].  Evaluated at the
    # start of a policy step, so it uses the phase of the observation that produced
    # the action and never looks ahead.  None leaves the event-only gating above
    # byte-identical to EXP-20261116-004/005.
    residual_phase_window: tuple[float, float] | None = None
    # Read-only per-policy-step record of the residual actually commanded while the
    # gate is open, plus the largest commanded residual seen outside it.  Physics,
    # RNG and control are untouched; it only copies numbers into the episode extras.
    residual_step_log: bool = False
    # EXP-20261119-010 D1: one-shot decision-time state snapshot.  Recorded at the
    # single policy step whose gate was open and whose phase fell inside
    # ``decision_phase_band``; it copies state that the observation of that same
    # step already exposed, so it is a record, not a new input.  Default False
    # leaves both the numbers and the extras schema byte-identical to layer C.
    decision_snapshot_log: bool = False
    # Half-open phase interval [lo, hi) selecting *when to record*.  This is
    # deliberately a separate knob from ``residual_phase_window``, which selects
    # *what to command*: reusing the window would let a documentation change move
    # residual authority.  Width must stay below one control period / t_post so
    # the band contains at most one policy step.
    decision_phase_band: tuple[float, float] = (0.45, 0.55)
    # EXP-20261118-008 late-gate start phase, reused here only to report how many
    # control periods separate the decision step from the follow-through gate.
    # It authorises nothing in this environment.
    late_gate_phase_start: float = 0.60
    
    # Curriculum stage (P4: stage=1, P5: stage=2, etc.)
    curriculum_stage: int = 1  # 1=contact only, 2=net crossing, 3=target hitting
    terminate_on_contact: bool = True  # P4a: end episode on first contact
    terminate_on_first_far_bounce: bool = False  # P6: end episode after first far side bounce
    
    # Perturbations (P4b+)
    perturb_joint_init: float = 0.0  # rad, right arm initial pose noise
    perturb_ball_pos: float = 0.0  # m, ball position noise (XYZ)
    perturb_release_time: float = 0.0  # s, release timing noise

    # Target sampling
    target_mode: str = "fixed"  # "fixed", "discrete", "continuous"
    fixed_target: tuple[float, float] = (DEFAULT_TARGET_X, DEFAULT_TARGET_Y)
    # Optional reference-bank index for fixed-target evaluation.  A fixed
    # coordinate is otherwise not assumed to be one of the discrete targets.
    fixed_target_idx: int | None = None

    # Termination
    terminate_on_ball_floor: bool = True
    terminate_on_robot_fall: bool = True
    terminate_on_ball_out_of_bounds: bool = True

    # Rewards (weights)
    reward_contact: float = 50.0  # Increased for P4: make contact very valuable
    reward_net_cross: float = 5.0
    reward_vx_scale: float = 2.0
    reward_net_clearance_scale: float = 1.5
    reward_far_bounce: float = 10.0  # Base reward for valid far side bounce (P7+)
    reward_target_accuracy: float = 20.0  # Max accuracy bonus (P7+)
    target_sigma: float = 0.30  # Initial accuracy radius in meters (P7+), tighten to 0.20 later
    reward_target_hit: float = 20.0  # Deprecated: use reward_far_bounce + reward_target_accuracy
    penalty_miss: float = -1.0
    penalty_joint_limit: float = -0.1
    penalty_action_rate: float = -0.01
    penalty_net_contact: float = -5.0

    # Weight of the dense ball-approach term (d_prev - d_now).  5.0 is the value
    # the P4 contact curriculum was tuned with; the center-target residual policy
    # sets it to 0.0 because the scripted reference already guarantees contact and
    # the term would otherwise dominate the landing-accuracy gradient.
    reward_approach_scale: float = 5.0
    # Per-step penalty on how much the residual moved from the previous step,
    # ||a_t - a_{t-1}||.  0.0 keeps the historical behaviour (only the magnitude
    # term above is active).
    penalty_action_change: float = 0.0
