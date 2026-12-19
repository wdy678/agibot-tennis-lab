"""Drop-serve target training environment for MuJoCo VecEnv.

Implements left-hand ball release and right-arm racket strike with target
landing position conditioning. First version controls only right arm (7D).
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import torch
from tensordict import TensorDict

from ..adapters import (
    BALANCE_JOINT_NAMES,
    FINGER_JOINT_NAMES,
    LEFT_ARM_JOINT_NAMES,
    RIGHT_ARM_JOINT_NAMES,
    resolve_actuator_indices,
    resolve_dof_indices,
    resolve_indices,
)
from ..base_env import MuJoCoEnvCfg, MuJoCoVecEnv
from .drop_serve_cfg import (
    BALL_IN_PALM_POS,
    LEFT_ARM_HOLD_POSE,
    BALL_RADIUS_M,
    DISCRETE_TARGETS,
    GRAVITY_MPS2,
    NET_TOP_Z,
    NET_WIDTH,
    NET_X,
    OBS_BALL_IN_LEFT_HAND,
    OBS_RELEASE_GATE,
    OBS_RELEASE_SPEED,
    RIGHT_ARM_ACTION_DIM,
    RIGHT_ARM_OBS_DIM,
    TABLE_FAR_EDGE_X,
    TABLE_WIDTH,
    DropServeEnvCfg,
    TOSS_RELEASE_S,
)

try:
    from ...serve_metrics import ServeEventDetector, ServeEvents, is_legal_targeting_v0
except ImportError:
    import sys
    from pathlib import Path

    _serve_metrics_path = Path(__file__).resolve().parents[3] / "serve_metrics.py"
    if str(_serve_metrics_path.parent) not in sys.path:
        sys.path.insert(0, str(_serve_metrics_path.parent))
    try:
        from serve_metrics import ServeEventDetector, ServeEvents, is_legal_targeting_v0
    except ImportError:
        ServeEventDetector = None
        ServeEvents = None
        is_legal_targeting_v0 = None


# EXP-20261119-010 D1: the racket site ``framelinvel`` / ``frameangvel`` sensors are
# both expressed in the world frame (MuJoCo 3.1.6), while the site Jacobian from
# mj_jacSite is the independent truth for that claim.  The convention below is
# asserted against it by scripts/mujoco_rl/test_decision_snapshot_interface.py
# (WP1 test T2) before any sampling, so a MuJoCo or asset change that moves the
# convention fails the test instead of silently redefining the recorded features.
# The snapshot stores the angular channel in the SITE frame, so a world-frame
# sensor reading is rotated by ``site_xmat.T``.
FRAME_LINVEL_SENSOR_IS_WORLD = True
FRAME_ANGVEL_SENSOR_IS_SITE = False


def segment_clears_net(previous_ball_pos: np.ndarray, ball_pos: np.ndarray) -> bool:
    """Whether a forward trajectory segment clears the net top between posts."""
    crossing = net_crossing_point(previous_ball_pos, ball_pos)
    if crossing is None:
        return False
    crossing_z = float(crossing[2])
    crossing_y = float(crossing[1])
    net_clearance = NET_TOP_Z + BALL_RADIUS_M
    net_half_width = NET_WIDTH / 2.0 - BALL_RADIUS_M
    return crossing_z >= net_clearance and abs(crossing_y) <= net_half_width


def net_crossing_point(
    previous_ball_pos: np.ndarray, ball_pos: np.ndarray
) -> np.ndarray | None:
    """Interpolate the ball center where a forward segment crosses the net plane."""
    previous_ball_pos = np.asarray(previous_ball_pos, dtype=np.float64)
    ball_pos = np.asarray(ball_pos, dtype=np.float64)
    dx = float(ball_pos[0] - previous_ball_pos[0])
    if dx <= 0.0 or not (previous_ball_pos[0] < NET_X <= ball_pos[0]):
        return None

    fraction = (NET_X - previous_ball_pos[0]) / dx
    crossing_y = previous_ball_pos[1] + fraction * (ball_pos[1] - previous_ball_pos[1])
    crossing_z = previous_ball_pos[2] + fraction * (ball_pos[2] - previous_ball_pos[2])
    return np.array([NET_X, crossing_y, crossing_z], dtype=np.float64)


def is_opponent_table_landing(ball_pos: np.ndarray) -> bool:
    """Return true only for a ball center inside the far playing surface."""
    ball_pos = np.asarray(ball_pos, dtype=np.float64)
    return bool(
        NET_X <= ball_pos[0] <= TABLE_FAR_EDGE_X
        and abs(ball_pos[1]) <= TABLE_WIDTH / 2.0 - BALL_RADIUS_M
    )


class DropServeEnv(MuJoCoVecEnv):
    """Drop-serve environment with right-arm control only."""

    def __init__(self, cfg: DropServeEnvCfg | None = None, device: str = "cpu"):
        # Convert to base config for super().__init__
        if cfg is None:
            cfg = DropServeEnvCfg()
        
        base_cfg = MuJoCoEnvCfg(
            sim_dt=cfg.sim_dt,
            decimation=cfg.decimation,
            episode_length_s=cfg.episode_length_s,
            num_envs=cfg.num_envs,
            model_path=cfg.model_path,
            clip_actions=cfg.clip_actions,
            root_pos_range=cfg.root_pos_range,
            root_rot_range=cfg.root_rot_range,
            root_vel_range=cfg.root_vel_range,
            joint_pos_range=cfg.joint_pos_range,
            joint_vel_range=cfg.joint_vel_range,
            pd_gain_scale=cfg.pd_gain_scale,
        )

        # Initialize attributes needed by _reset_single BEFORE super().__init__
        self.drop_serve_cfg = cfg
        self._weld_eq_id = -1
        self._ball_body_id = -1
        self._racket_site_id = -1
        self._racket_body_id = -1
        self._ball_geom_id = -1
        self._racket_face_geom_ids: set[int] = set()
        self._racket_handle_geom_ids: set[int] = set()
        self._left_hand_geom_ids: set[int] = set()
        self._palm_body_id = -1
        self._table_geom_id = -1
        self._net_geom_id = -1
        
        # Episode state tracking
        self._ball_released = torch.zeros(cfg.num_envs, dtype=torch.bool, device=torch.device(device))
        self._had_hand_contact = torch.zeros(cfg.num_envs, dtype=torch.bool, device=torch.device(device))
        self._hand_contact_count = torch.zeros(cfg.num_envs, dtype=torch.int32, device=torch.device(device))
        self._hand_contact_free_since = np.full(cfg.num_envs, np.nan, dtype=np.float64)
        self._finger_open_start_times = np.full(cfg.num_envs, cfg.finger_open_start_s, dtype=np.float64)
        self._release_times = np.full(cfg.num_envs, np.inf, dtype=np.float64)
        # Release-speed feedforward: per-env strike-phase offset (seconds) applied
        # on top of _release_times when cfg.release_speed_ff_gain != 0.  Default 0.
        self._release_speed_ff_offsets = np.zeros(cfg.num_envs, dtype=np.float64)
        # Swing-speed feedforward: per-env pre-contact swing time-scale (1.0 = OFF).
        # <1 compresses the swing so the racket head is faster at an unchanged
        # contact instant/pose, changing outgoing depth without moving net height.
        self._swing_time_scale = np.ones(cfg.num_envs, dtype=np.float64)
        self._release_positions = np.full((cfg.num_envs, 3), np.nan, dtype=np.float64)
        self._release_velocities = np.full((cfg.num_envs, 3), np.nan, dtype=np.float64)
        self._release_candidate_positions = np.full(
            (cfg.num_envs, 3), np.nan, dtype=np.float64
        )
        self._release_candidate_velocities = np.full(
            (cfg.num_envs, 3), np.nan, dtype=np.float64
        )
        # P6 revalidation: ball state at the instant of first racket contact,
        # used to decompose landing-error variance across the release→strike→
        # landing chain (release_velocity = upstream, prestrike_* = strike input).
        self._prestrike_ball_pos = np.full((cfg.num_envs, 3), np.nan, dtype=np.float64)
        self._prestrike_ball_vel = np.full((cfg.num_envs, 3), np.nan, dtype=np.float64)
        # Post-release ball-hand re-contacts: nonzero means the left hand touched
        # the ball again after the confirmed release, i.e. it intruded on the
        # flight path and injected an uncontrolled impulse.
        self._post_release_hand_contacts = np.zeros(cfg.num_envs, dtype=np.int32)
        self._racket_contact = torch.zeros(cfg.num_envs, dtype=torch.bool, device=torch.device(device))
        self._ball_crossed_net = torch.zeros(cfg.num_envs, dtype=torch.bool, device=torch.device(device))
        self._net_plane_crossed = torch.zeros(cfg.num_envs, dtype=torch.bool, device=torch.device(device))
        self._net_plane_crossing_pos = torch.full(
            (cfg.num_envs, 3), float("nan"), dtype=torch.float32, device=torch.device(device)
        )
        # Legal bounce tracking (P6+): near_side_bounce → net_cross → far_side_bounce
        self._near_side_bounce = torch.zeros(cfg.num_envs, dtype=torch.bool, device=torch.device(device))
        self._far_side_bounce = torch.zeros(cfg.num_envs, dtype=torch.bool, device=torch.device(device))
        self._ball_landed = torch.zeros(cfg.num_envs, dtype=torch.bool, device=torch.device(device))  # alias for far_side_bounce
        self._contact_reward_given = torch.zeros(cfg.num_envs, dtype=torch.bool, device=torch.device(device))
        self._net_reward_given = torch.zeros(cfg.num_envs, dtype=torch.bool, device=torch.device(device))
        self._target_reward_given = torch.zeros(cfg.num_envs, dtype=torch.bool, device=torch.device(device))
        self._net_contact = torch.zeros(cfg.num_envs, dtype=torch.bool, device=torch.device(device))
        self._in_table_contact = torch.zeros(cfg.num_envs, dtype=torch.bool, device=torch.device(device))
        self._table_contact_count = torch.zeros(cfg.num_envs, dtype=torch.int32, device=torch.device(device))
        self._failure_reason = [""] * cfg.num_envs
        self._landing_xy = torch.zeros(cfg.num_envs, 2, dtype=torch.float32, device=torch.device(device))
        self._landing_error = torch.full((cfg.num_envs,), float("nan"), dtype=torch.float32, device=torch.device(device))
        
        # State machine for legal serve (P6+): 0=WAIT_CONTACT, 1=WAIT_NEAR_BOUNCE, 2=WAIT_NET_CROSS, 3=WAIT_FAR_BOUNCE, 4=DONE
        self._serve_state = torch.zeros(cfg.num_envs, dtype=torch.int32, device=torch.device(device))
        self._legal_serve_success = torch.zeros(cfg.num_envs, dtype=torch.bool, device=torch.device(device))
        
        # Target positions
        self._target_xy = torch.zeros(cfg.num_envs, 2, dtype=torch.float32, device=torch.device(device))
        self._target_idx = torch.full((cfg.num_envs,), -1, dtype=torch.int32, device=torch.device(device))  # -1 for fixed/continuous
        self._target_reference_bank = {}
        
        # P8a: anchor list for piecewise interpolation (sorted by Y)
        # Each entry: {"y": float, "ref": {"q_pre", "q_hit", "q_post", "t_hit", "t_post"}}
        self._anchor_list: list[dict] = []
        
        # P8a: cache for interpolated reference trajectories (per episode)
        # Keys: env_id -> dict with q_pre, q_hit, q_post, t_hit, t_post
        self._cached_ref_params: dict[int, dict] = {}
        
        # Ball state tracking
        self._ball_pos = torch.zeros(cfg.num_envs, 3, dtype=torch.float32, device=torch.device(device))
        self._ball_vel = torch.zeros(cfg.num_envs, 3, dtype=torch.float32, device=torch.device(device))
        self._racket_pos = torch.zeros(cfg.num_envs, 3, dtype=torch.float32, device=torch.device(device))
        self._racket_normal = torch.zeros(cfg.num_envs, 3, dtype=torch.float32, device=torch.device(device))
        
        # Event tracking
        self._episode_success = torch.zeros(cfg.num_envs, dtype=torch.bool, device=torch.device(device))
        
        # Joint indices (will be set after model load)
        self._right_arm_qpos_adr = np.array([], dtype=np.int64)
        self._right_arm_dof_adr = np.array([], dtype=np.int64)
        self._left_arm_qpos_adr = np.array([], dtype=np.int64)
        self._finger_qpos_adr = np.array([], dtype=np.int64)
        self._finger_act_ids = np.array([], dtype=np.int64)
        self._right_arm_act_ids = np.array([], dtype=np.int64)
        
        # Default positions
        self._default_right_arm_pos = torch.tensor([], dtype=torch.float32, device=torch.device(device))
        self._default_left_arm_pos = torch.tensor([], dtype=torch.float32, device=torch.device(device))
        self._default_finger_pos = torch.tensor([], dtype=torch.float32, device=torch.device(device))
        
        # Action scales
        self._right_arm_action_scales = torch.tensor([], dtype=torch.float32, device=torch.device(device))
        
        # Phase timing
        self._phase_buf = torch.zeros(cfg.num_envs, dtype=torch.float32, device=torch.device(device))
        window = cfg.residual_phase_window
        if window is not None:
            lo, hi = float(window[0]), float(window[1])
            if not 0.0 <= lo < hi <= 1.0:
                raise ValueError(
                    f"residual_phase_window must satisfy 0 <= lo < hi <= 1; got {window!r}"
                )
            if not cfg.residual_gating:
                raise ValueError(
                    "residual_phase_window requires residual_gating=True; without the "
                    "release/contact event gate a phase interval would authorise the "
                    "residual during the hold phase"
                )
        # EXP-008 read-only residual step records, one entry per environment.
        self._residual_step_rows: list[list[dict]] = [[] for _ in range(cfg.num_envs)]
        self._residual_cmd_outside_max = [0.0] * cfg.num_envs
        self._residual_ctrl_minus_reference_outside_max = [0.0] * cfg.num_envs
        # EXP-20261119-010 D1/D6 read-only decision records, one entry per
        # environment.  Plain Python containers so nothing here can reach the
        # physics or the RNG; every slot is cleared on reset and written at most
        # once per episode.
        self._decision_snapshot: list[dict | None] = [None] * cfg.num_envs
        self._gate_rising_edge_step: list[int | None] = [None] * cfg.num_envs
        self._late_gate_start_step: list[int | None] = [None] * cfg.num_envs
        self._authorized_step_count: list[int] = [0] * cfg.num_envs
        self._decision_band_hit_count: list[int] = [0] * cfg.num_envs
        self._prev_gate_open: list[bool] = [False] * cfg.num_envs
        # Resolved after the model is compiled; see _init_decision_snapshot_io.
        self._racket_linvel_adr = -1
        self._racket_angvel_adr = -1
        self._ctrl_period_s = float("nan")
        
        # Previous distance for approaching reward delta
        self._prev_distance = torch.full((cfg.num_envs,), 10.0, dtype=torch.float32, device=torch.device(device))
        
        # Initialize base environment
        super().__init__(cfg=base_cfg, device=device)

        # Now initialize model-dependent attributes
        self._weld_eq_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_weld"
        )
        if cfg.physical_grasp and self._weld_eq_id >= 0:
            raise ValueError(
                "physical_grasp=True requires a scene without grasp_weld; "
                "use a3_omnihand_drop_serve_physical_grasp_scene.xml"
            )
        if not cfg.physical_grasp and self._weld_eq_id < 0:
            raise ValueError("physical_grasp=False requires the legacy grasp_weld scene")
        self._ball_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "toss_ball"
        )
        ball_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "toss_ball_free"
        )
        self._ball_qpos_adr = int(self.model.jnt_qposadr[ball_joint_id])
        self._ball_dof_adr = int(self.model.jnt_dofadr[ball_joint_id])
        self._racket_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "right_racket"
        )
        self._racket_body_id = self.model.site_bodyid[self._racket_site_id]
        self._ball_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "toss_ball"
        )
        self._racket_face_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_racket_collision")
        }
        self._racket_handle_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_racket_handle_collision")
        }
        self._racket_face_geom_ids.discard(-1)
        self._racket_handle_geom_ids.discard(-1)
        self._palm_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "L_palm"
        )
        left_hand_body_ids = {
            body_id
            for body_id in range(self.model.nbody)
            if (mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, body_id
            ) or "").startswith("L_")
        }
        self._left_hand_geom_ids = {
            geom_id
            for geom_id in range(self.model.ngeom)
            if int(self.model.geom_bodyid[geom_id]) in left_hand_body_ids
            and self.model.geom_contype[geom_id] != 0
        }
        if cfg.physical_grasp and not self._left_hand_geom_ids:
            raise ValueError("Physical grasp scene has no active left-hand collision geoms")
        self._table_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "pp_top"
        )
        self._net_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "pp_net"
        )

        # Override action/observation dimensions
        self.num_actions = RIGHT_ARM_ACTION_DIM
        self._obs_buf = torch.zeros(
            self.num_envs, RIGHT_ARM_OBS_DIM, dtype=torch.float32, device=self.device,
        )
        self._last_action = torch.zeros(
            self.num_envs, RIGHT_ARM_ACTION_DIM, dtype=torch.float32, device=self.device,
        )
        # Residual applied by the previous policy step, for the action-change
        # penalty.  Gating zeroes it outside the authority window, so the penalty
        # only ever sees residuals that actually reached the arm.
        self._prev_residual_action = torch.zeros_like(self._last_action)
        # Gate value this step's action was actually multiplied by.  Release and
        # contact can flip inside a 20 ms window, so the logged residual has to be
        # attributed to the authority at the start of the step, not the state the
        # events reached by the end of it.
        self._residual_gate_applied = torch.ones(
            self.num_envs, dtype=torch.bool, device=self.device,
        )

        # Resolve joint indices
        self._right_arm_qpos_adr = resolve_indices(self.model, RIGHT_ARM_JOINT_NAMES)
        right_joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in RIGHT_ARM_JOINT_NAMES
        ]
        self._right_arm_target_limits = torch.tensor(
            self.model.jnt_range[right_joint_ids], dtype=torch.float32, device=self.device,
        )
        self._right_arm_dof_adr = resolve_dof_indices(self.model, RIGHT_ARM_JOINT_NAMES)
        self._right_arm_act_ids = resolve_actuator_indices(self.model, RIGHT_ARM_JOINT_NAMES)
        
        self._left_arm_qpos_adr = resolve_indices(self.model, LEFT_ARM_JOINT_NAMES)
        self._finger_qpos_adr = resolve_indices(self.model, FINGER_JOINT_NAMES)
        self._finger_act_ids = resolve_actuator_indices(self.model, FINGER_JOINT_NAMES)

        try:
            # Installed package import.
            from ...serve_data.vertical_drop import (
                JOINT_NAMES,
                load_vertical_drop_reference,
            )
        except ImportError:
            # Standalone MuJoCo scripts put the package contents on sys.path.
            from serve_data.vertical_drop import (
                JOINT_NAMES,
                load_vertical_drop_reference,
            )

        if list(JOINT_NAMES) != list(FINGER_JOINT_NAMES):
            raise ValueError("Vertical-drop reference joint order does not match OmniHand")
        self._finger_reference, _ = load_vertical_drop_reference(
            Path(cfg.finger_reference_data_dir)
        )
        self._finger_grasp_pos = self._finger_reference.get_command_at(0.0)
        # Per-env low-pass state for the finger opening command (used only when
        # cfg.finger_cmd_ema_alpha < 1.0; default OFF keeps the raw trajectory).
        self._finger_cmd_ema = np.zeros(
            (cfg.num_envs, len(self._finger_grasp_pos)), dtype=np.float64
        )

        # Default positions
        self._default_right_arm_pos = torch.tensor(
            [self._default_qpos[a] for a in self._right_arm_qpos_adr],
            dtype=torch.float32, device=self.device,
        )
        self._default_left_arm_pos = torch.tensor(
            [self._default_qpos[a] for a in self._left_arm_qpos_adr],
            dtype=torch.float32, device=self.device,
        )
        self._default_finger_pos = torch.tensor(
            [self._default_qpos[a] for a in self._finger_qpos_adr],
            dtype=torch.float32, device=self.device,
        )

        # Action scales for right arm
        self._right_arm_action_scales = torch.tensor(
            [cfg.right_arm_action_scales.get(n, 0.15) for n in RIGHT_ARM_JOINT_NAMES],
            dtype=torch.float32, device=self.device,
        )

        # Load reference trajectory for residual control (P4+)
        if cfg.use_residual_control:
            import json
            ref_path = Path(cfg.reference_trajectory_path)
            if ref_path.exists():
                with open(ref_path) as f:
                    ref_cfg = json.load(f)
                self._q_pre = torch.tensor(ref_cfg["q_pre"], dtype=torch.float32, device=self.device)
                self._q_hit = torch.tensor(ref_cfg["q_hit"], dtype=torch.float32, device=self.device)
                self._q_post = torch.tensor(ref_cfg["q_post"], dtype=torch.float32, device=self.device)
                self._t_hit = ref_cfg["parameters"]["t_hit"]
                self._t_post = ref_cfg["parameters"]["t_post"]
                self._release_time = ref_cfg.get("release_time", TOSS_RELEASE_S)
            else:
                # Fallback: use default pose as reference
                self._q_pre = self._default_right_arm_pos.clone()
                self._q_hit = self._default_right_arm_pos.clone()
                self._q_post = self._default_right_arm_pos.clone()
                self._t_hit = 0.14
                self._t_post = 0.20
                self._release_time = TOSS_RELEASE_S
        else:
            self._q_pre = None
            self._q_hit = None
            self._q_post = None
            # Phase remains part of the observation in absolute-control mode.
            self._t_hit = 0.14
            self._t_post = 0.20
            self._release_time = TOSS_RELEASE_S

        if cfg.use_target_reference_bank:
            import json
            bank_path = Path(cfg.target_reference_bank_path)
            if not bank_path.exists():
                raise FileNotFoundError(f"Target reference bank not found: {bank_path}")
            with open(bank_path) as f:
                bank_cfg = json.load(f)
            
            # Support both old format (target_idx keys) and new format (target_y keys)
            bank_version = bank_cfg.get("version", 1)
            
            if bank_version >= 2:
                # New format: anchors keyed by target_y
                for target_cfg in bank_cfg["anchors"]:
                    target_y = float(target_cfg["target_y"])
                    ref = {
                        "q_pre": torch.tensor(target_cfg["q_pre"], dtype=torch.float32, device=self.device),
                        "q_hit": torch.tensor(target_cfg["q_hit"], dtype=torch.float32, device=self.device),
                        "q_post": torch.tensor(target_cfg["q_post"], dtype=torch.float32, device=self.device),
                        "t_hit": float(target_cfg["t_hit"]),
                        "t_post": float(target_cfg["t_post"]),
                    }
                    self._anchor_list.append({"y": target_y, "ref": ref})
                    # Also store in old-style dict for backward compatibility
                    target_idx = len(self._anchor_list) - 1
                    self._target_reference_bank[target_idx] = ref
                
                # Sort anchors by Y coordinate
                self._anchor_list.sort(key=lambda x: x["y"])
                
                if len(self._anchor_list) < 2:
                    raise ValueError(f"Target reference bank must contain at least 2 anchors; got {len(self._anchor_list)}")
            else:
                # Old format: target_idx keys (0, 1, 2)
                for target_cfg in bank_cfg["targets"].values():
                    target_idx = int(target_cfg["target_idx"])
                    self._target_reference_bank[target_idx] = {
                        "q_pre": torch.tensor(target_cfg["q_pre"], dtype=torch.float32, device=self.device),
                        "q_hit": torch.tensor(target_cfg["q_hit"], dtype=torch.float32, device=self.device),
                        "q_post": torch.tensor(target_cfg["q_post"], dtype=torch.float32, device=self.device),
                        "t_hit": float(target_cfg["t_hit"]),
                        "t_post": float(target_cfg["t_post"]),
                    }
                if set(self._target_reference_bank) != {0, 1, 2}:
                    raise ValueError("Target reference bank must contain target_idx 0, 1, and 2")
                
                # Build anchor_list from old format for interpolation
                y_values = [cfg.anchor_y_left, cfg.anchor_y_center, cfg.anchor_y_right]
                for idx in [0, 1, 2]:
                    self._anchor_list.append({
                        "y": y_values[idx],
                        "ref": self._target_reference_bank[idx],
                    })
                self._anchor_list.sort(key=lambda x: x["y"])

        # Re-initialize with actual model data
        self._init_all()
        self._compute_observations()
        self._init_decision_snapshot_io()

        self.observation_space = type('Box', (), {'shape': (RIGHT_ARM_OBS_DIM,)})()
        self.action_space = type('Box', (), {'shape': (RIGHT_ARM_ACTION_DIM,)})()

    def _reference_for_env(self, env_id: int | None):
        # P8a: use cached interpolated reference if available
        if env_id is not None and env_id in self._cached_ref_params:
            cached = self._cached_ref_params[env_id]
            return cached["q_pre"], cached["q_hit"], cached["q_post"], cached["t_hit"], cached["t_post"]
        
        if env_id is not None and self._target_reference_bank:
            target_idx = int(self._target_idx[env_id].item())
            if target_idx in self._target_reference_bank:
                ref = self._target_reference_bank[target_idx]
                return ref["q_pre"], ref["q_hit"], ref["q_post"], ref["t_hit"], ref["t_post"]
        return self._q_pre, self._q_hit, self._q_post, self._t_hit, self._t_post
    
    def _interpolate_reference_for_y(self, target_y: float) -> dict:
        """P8a: piecewise interpolate reference trajectory parameters based on target Y.
        
        Uses sorted anchor_list to find the two adjacent anchors for interpolation.
        Raises ValueError if target_y is outside the anchor range (no silent clamping).
        
        Returns dict with q_pre, q_hit, q_post, t_hit, t_post.
        """
        cfg = self.drop_serve_cfg
        
        if cfg.reference_selection_mode == "bilinear_xy":
            raise NotImplementedError("bilinear_xy mode is not yet implemented")
        
        if not self._anchor_list:
            raise ValueError("Cannot interpolate: anchor_list is empty")
        
        # Check bounds
        y_min = self._anchor_list[0]["y"]
        y_max = self._anchor_list[-1]["y"]
        
        if target_y < y_min - 1e-6 or target_y > y_max + 1e-6:
            raise ValueError(
                f"target_y={target_y:.3f} is outside anchor range [{y_min:.3f}, {y_max:.3f}]. "
                f"Interpolation mode does not support extrapolation."
            )
        
        # Clamp to bounds (with small tolerance)
        target_y = max(y_min, min(y_max, target_y))
        
        # Find the two adjacent anchors
        # anchor_list is sorted by y, so we can use binary search or linear scan
        idx_right = 0
        for i, anchor in enumerate(self._anchor_list):
            if anchor["y"] >= target_y - 1e-6:
                idx_right = i
                break
        else:
            # target_y is beyond the last anchor (shouldn't happen after clamping)
            idx_right = len(self._anchor_list) - 1
        
        idx_left = max(0, idx_right - 1)
        
        anchor_left = self._anchor_list[idx_left]
        anchor_right = self._anchor_list[idx_right]
        
        y_left = anchor_left["y"]
        y_right = anchor_right["y"]
        ref_left = anchor_left["ref"]
        ref_right = anchor_right["ref"]
        
        # Compute interpolation alpha
        if abs(y_right - y_left) < 1e-6:
            alpha = 0.0
        else:
            alpha = (target_y - y_left) / (y_right - y_left)
            alpha = max(0.0, min(1.0, alpha))
        
        # Interpolate each parameter
        def lerp_tensor(a, b, alpha):
            return (1.0 - alpha) * a + alpha * b
        
        def lerp_scalar(a, b, alpha):
            return (1.0 - alpha) * a + alpha * b
        
        return {
            "q_pre": lerp_tensor(ref_left["q_pre"], ref_right["q_pre"], alpha),
            "q_hit": lerp_tensor(ref_left["q_hit"], ref_right["q_hit"], alpha),
            "q_post": lerp_tensor(ref_left["q_post"], ref_right["q_post"], alpha),
            "t_hit": lerp_scalar(ref_left["t_hit"], ref_right["t_hit"], alpha),
            "t_post": lerp_scalar(ref_left["t_post"], ref_right["t_post"], alpha),
        }

    def _compute_q_ref(self, t: float, release_time: float = None, env_id: int | None = None) -> torch.Tensor:
        """Compute reference joint positions at time t.
        
        Timing (from P1 reference config):
        - t < release_time: q_pre (hold phase)
        - release_time <= t < release_time + t_hit: q_pre → q_hit (swing to contact)
        - release_time + t_hit <= t < release_time + t_post: q_hit → q_post (follow-through)
        - t >= release_time + t_post: q_post (hold)
        
        Note: t_hit and t_post are both relative to release_time.
        t_hit=0.14s is the moment of contact, t_post=0.20s is when follow-through ends.
        """
        q_pre, q_hit, q_post, t_hit, t_post = self._reference_for_env(env_id)
        if not self.drop_serve_cfg.use_residual_control or q_pre is None:
            return self._default_right_arm_pos
        
        if release_time is None:
            release_time = self._release_time
        t_rel = t - release_time
        
        if t_rel < 0:
            # Pre-release.  Under swing-speed FF with tau>1 the pre->hit segment
            # is stretched BACKWARD across the release instant so the swing is
            # SLOWER at (unchanged) contact time; otherwise hold at q_pre.
            swing_tau = self._swing_time_scale_for(env_id)
            if swing_tau > 1.0:
                eff_start = t_hit * (1.0 - swing_tau)  # negative
                span = t_hit - eff_start
                if t_rel >= eff_start:
                    alpha = (t_rel - eff_start) / span
                    return (1 - alpha) * q_pre + alpha * q_hit
            return q_pre.clone()
        elif t_rel < t_hit:
            # Interpolate q_pre -> q_hit.  Swing-speed FF stretches the window
            # to span = t_hit * tau while KEEPING the end at t_hit, so the
            # racket-head speed at the unchanged contact instant/pose scales as
            # 1/tau.  tau<1 -> faster swing (compensates a slow toss);
            # tau>1 -> slower swing (compensates a fast toss);
            # tau=1  -> byte-identical to the no-FF reference.
            swing_tau = self._swing_time_scale_for(env_id)
            if swing_tau == 1.0:
                alpha = t_rel / t_hit
            else:
                eff_start = t_hit * (1.0 - swing_tau)
                span = t_hit - eff_start
                if t_rel < eff_start or span <= 0.0:
                    return q_pre.clone()
                alpha = (t_rel - eff_start) / span
            return (1 - alpha) * q_pre + alpha * q_hit
        elif t_rel < t_post:
            # Interpolate q_hit → q_post
            # t_post is absolute time from release, not duration
            alpha = (t_rel - t_hit) / (t_post - t_hit)
            return (1 - alpha) * q_hit + alpha * q_post
        else:
            return q_post.clone()

    def _set_finger_command(self, d: mujoco.MjData, command: np.ndarray) -> None:
        """Apply one 10-joint OmniHand command to the position actuators."""
        for act_id, value in zip(self._finger_act_ids, command):
            d.ctrl[act_id] = float(value)

    def _sync_mimic_joint_positions(self, d: mujoco.MjData) -> None:
        """Initialize passive finger joints from their active mimic joints.

        MuJoCo's equality constraints act during a dynamics step, not during
        ``mj_forward``.  Without this reset-time projection, the rendered hand
        starts with dependent DIP joints at stale keyframe values.
        """
        for equality_id in range(self.model.neq):
            if self.model.eq_type[equality_id] != mujoco.mjtEq.mjEQ_JOINT:
                continue
            dependent_joint = int(self.model.eq_obj1id[equality_id])
            driver_joint = int(self.model.eq_obj2id[equality_id])
            dependent_adr = int(self.model.jnt_qposadr[dependent_joint])
            driver_adr = int(self.model.jnt_qposadr[driver_joint])
            coefficients = self.model.eq_data[equality_id, :5]
            d.qpos[dependent_adr] = np.polynomial.polynomial.polyval(
                d.qpos[driver_adr], coefficients
            )

    def _ball_hand_contact_components(self, d: mujoco.MjData) -> set[str]:
        """Return distinct palm/finger components touching the free ball."""
        components: set[str] = set()
        for contact_id in range(d.ncon):
            contact = d.contact[contact_id]
            pair = {int(contact.geom1), int(contact.geom2)}
            if (
                contact.dist > 0.0
                or self._ball_geom_id not in pair
                or not pair.intersection(self._left_hand_geom_ids)
            ):
                continue
            hand_geom_id = next(iter(pair - {self._ball_geom_id}))
            body_id = int(self.model.geom_bodyid[hand_geom_id])
            body_name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, body_id
            ) or ""
            if body_name == "L_palm":
                components.add("palm")
            else:
                for finger in ("thumb", "index", "middle", "ring", "pinky"):
                    if body_name.startswith(f"L_{finger}_"):
                        components.add(finger)
                        break
        return components

    def _update_finger_targets(self, env_id: int) -> None:
        """Hold the grasp, then replay the 50 Hz physical opening trajectory."""
        d = self.data[env_id]
        opening_elapsed = d.time - self._finger_open_start_times[env_id]
        if opening_elapsed < 0.0:
            reference_time = 0.0
        else:
            reference_time = (
                self.drop_serve_cfg.finger_reference_open_s
                + opening_elapsed * self.drop_serve_cfg.finger_open_rate
            )
        command = self._finger_reference.get_command_at(reference_time)
        alpha = self.drop_serve_cfg.finger_cmd_ema_alpha
        if alpha < 1.0:
            command = self._finger_cmd_ema[env_id] + alpha * (
                np.asarray(command, dtype=np.float64) - self._finger_cmd_ema[env_id]
            )
            self._finger_cmd_ema[env_id] = command
        self._set_finger_command(d, command)

    def _count_ball_hand_contacts(self, d: mujoco.MjData) -> int:
        """Count penetrating/touching ball contacts on active left-hand geoms."""
        count = 0
        for contact_id in range(d.ncon):
            contact = d.contact[contact_id]
            pair = {int(contact.geom1), int(contact.geom2)}
            if (
                contact.dist <= 0.0
                and self._ball_geom_id in pair
                and bool(pair.intersection(self._left_hand_geom_ids))
            ):
                count += 1
        return count

    def _update_physical_release_state(self, env_id: int) -> None:
        """Declare release only after sustained loss of real hand contact.

        A short contact-free interval occurs naturally while the ball rolls
        between fingers.  Requiring a continuous gap avoids starting the racket
        clock on those transient gaps.  The recorded event time is the start of
        the confirmed gap, not the later confirmation timestep.
        """
        d = self.data[env_id]
        contact_count = self._count_ball_hand_contacts(d)
        self._hand_contact_count[env_id] = contact_count

        if contact_count > 0:
            self._had_hand_contact[env_id] = True
            self._hand_contact_free_since[env_id] = np.nan
            self._release_candidate_positions[env_id] = np.nan
            self._release_candidate_velocities[env_id] = np.nan
            if self._ball_released[env_id]:
                self._post_release_hand_contacts[env_id] += 1
            return

        opening_started = d.time >= self._finger_open_start_times[env_id]
        if (
            self._ball_released[env_id]
            or not opening_started
            or not bool(self._had_hand_contact[env_id].item())
        ):
            return

        if np.isnan(self._hand_contact_free_since[env_id]):
            self._hand_contact_free_since[env_id] = d.time
            self._release_candidate_positions[env_id] = d.qpos[
                self._ball_qpos_adr:self._ball_qpos_adr + 3
            ]
            self._release_candidate_velocities[env_id] = d.qvel[
                self._ball_dof_adr:self._ball_dof_adr + 3
            ]
            return

        contact_free_s = d.time - self._hand_contact_free_since[env_id]
        if contact_free_s < self.drop_serve_cfg.release_contact_free_s:
            return

        actual_release_time = self._hand_contact_free_since[env_id]
        self._release_times[env_id] = actual_release_time
        self._release_positions[env_id] = self._release_candidate_positions[env_id]
        self._release_velocities[env_id] = self._release_candidate_velocities[env_id]
        self._ball_released[env_id] = True
        self._apply_release_velocity_override(env_id)
        self._apply_release_speed_feedforward(env_id)
        self._apply_swing_speed_feedforward(env_id)

    def _apply_swing_speed_feedforward(self, env_id: int) -> None:
        """Stretch/compress the pre-contact swing in proportion to how far the
        emergent release speed is from nominal, so the racket-head speed at the
        SAME contact instant/pose compensates for the toss variation.  Because
        corr(landing_X, |v_rel|) is NEGATIVE (a fast toss lands SHORT), the
        correct direction is a NEGATIVE gain: fast toss -> tau<1 (faster swing,
        longer landing); slow toss -> tau>1 (slower swing, shorter landing).
        Default 0.0 is a no-op; the ball is never re-forced."""
        cfg = self.drop_serve_cfg
        gain = float(cfg.swing_speed_ff_gain)
        if gain == 0.0:
            return
        d = self.data[env_id]
        speed = float(np.linalg.norm(
            d.qvel[self._ball_dof_adr:self._ball_dof_adr + 3]))
        tau = 1.0 + gain * (speed - float(cfg.release_speed_ff_nominal))
        self._swing_time_scale[env_id] = min(max(tau, 0.3), 3.0)

    def _swing_time_scale_for(self, env_id: int | None) -> float:
        if env_id is None:
            return 1.0
        return float(self._swing_time_scale[env_id])

    def _apply_release_speed_feedforward(self, env_id: int) -> None:
        """Disturbance rejection: shift the strike phase proportional to how far
        the emergent release speed is from nominal.  Default gain 0.0 is a no-op,
        so production behavior is unchanged and the ball is never re-forced."""
        cfg = self.drop_serve_cfg
        gain = float(cfg.release_speed_ff_gain)
        if gain == 0.0:
            return
        d = self.data[env_id]
        speed = float(np.linalg.norm(
            d.qvel[self._ball_dof_adr:self._ball_dof_adr + 3]))
        self._release_speed_ff_offsets[env_id] = gain * (
            speed - float(cfg.release_speed_ff_nominal))

    def _effective_release_time(self, env_id: int) -> float:
        """Measured release time plus the (default-zero) feedforward phase shift."""
        return self._release_times[env_id] + self._release_speed_ff_offsets[env_id]

    def _apply_release_velocity_override(self, env_id: int) -> None:
        """Diagnostic A/B/C: rescale the freed ball's velocity the instant the
        real physical release is confirmed.

        Mode ``"none"`` (default) is a no-op, so the production physical release
        is untouched.  The full grasp -> finger-open -> sustained-contact-loss
        separation still runs; only the post-separation velocity is edited, to
        isolate how much landing variance comes from release speed magnitude
        versus direction.
        """
        cfg = self.drop_serve_cfg
        mode = cfg.release_velocity_override_mode
        if mode == "none":
            return
        v_adr = slice(self._ball_dof_adr, self._ball_dof_adr + 3)
        d = self.data[env_id]
        v = np.asarray(d.qvel[v_adr], dtype=np.float64)
        if mode == "normalize_speed":
            speed = float(cfg.release_velocity_override_speed)
            if speed <= 0.0:
                raise ValueError(
                    "normalize_speed override requires release_velocity_override_speed > 0"
                )
            norm = float(np.linalg.norm(v))
            if norm <= 1e-9:
                raise ValueError("normalize_speed override hit a zero release velocity")
            d.qvel[v_adr] = v * (speed / norm)
        elif mode == "set_mean_velocity":
            mean_v = np.asarray(
                cfg.release_velocity_override_mean_velocity, dtype=np.float64
            )
            if mean_v.shape != (3,) or not np.all(np.isfinite(mean_v)):
                raise ValueError(
                    "set_mean_velocity override requires a finite 3-axis mean velocity"
                )
            d.qvel[v_adr] = mean_v
        else:
            raise ValueError(f"unknown release_velocity_override_mode: {mode!r}")
        # Reflect the edited flight velocity in the recorded release event so the
        # diagnostic reports the velocity the ball actually strikes with.
        self._release_velocities[env_id] = np.asarray(d.qvel[v_adr], dtype=np.float64).copy()

    def _reset_single(self, env_id: int, add_noise: bool = True):
        """Reset single environment with ball in left palm."""
        # Skip if indices not yet initialized (during base __init__)
        if len(self._left_arm_qpos_adr) == 0:
            super()._reset_single(env_id, add_noise)
            return
        
        # Call base reset (sets balance joints to default)
        super()._reset_single(env_id, add_noise=False)  # No noise yet

        d = self.data[env_id]

        # The discrete target selects the matching scripted reference before
        # the arm is placed at its pre-strike pose.
        self._sample_target(env_id)

        # Set left arm to hold pose
        for i, adr in enumerate(self._left_arm_qpos_adr):
            d.qpos[adr] = LEFT_ARM_HOLD_POSE[i]
        for i, act_id in enumerate(resolve_actuator_indices(self.model, LEFT_ARM_JOINT_NAMES)):
            d.ctrl[act_id] = LEFT_ARM_HOLD_POSE[i]

        # Start from the validated 10-joint physical grasp command.
        grasp_pos = self._finger_grasp_pos
        for i, adr in enumerate(self._finger_qpos_adr):
            d.qpos[adr] = grasp_pos[i]
        self._sync_mimic_joint_positions(d)
        self._set_finger_command(d, grasp_pos)
        self._finger_cmd_ema[env_id] = np.asarray(grasp_pos, dtype=np.float64)

        # Only the explicitly requested legacy mode is allowed to use a weld.
        if self._weld_eq_id >= 0:
            d.eq_active[self._weld_eq_id] = 1

        # Compute ball position from palm + grasp offset
        mujoco.mj_forward(self.model, d)

        # Populate kinematic state before the first observation.  Without this,
        # the initial observation reports a zero racket position even though
        # MuJoCo has already placed the right arm in its default pose.
        self._racket_pos[env_id] = torch.from_numpy(
            d.site_xpos[self._racket_site_id].copy()
        )
        self._racket_normal[env_id] = torch.from_numpy(
            d.site_xmat[self._racket_site_id].reshape(3, 3)[:, 1].copy()
        )
        palm_pos = d.xpos[self._palm_body_id]
        palm_mat = d.xmat[self._palm_body_id].reshape(3, 3)
        palm_quat = d.xquat[self._palm_body_id].copy()
        ball_pos = palm_pos + palm_mat @ BALL_IN_PALM_POS

        # Set ball position (free joint is first 7 qpos after robot)
        # In scene XML, ball free joint is at qpos[54:61]
        ball_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "toss_ball_free")
        bq = self.model.jnt_qposadr[ball_jid]
        d.qpos[bq:bq+3] = ball_pos
        # Match palm orientation so the initial free-body pose is well formed.
        # A sphere's visual orientation is irrelevant, but a normalized
        # quaternion is still required by MuJoCo.
        d.qpos[bq+3:bq+7] = palm_quat

        # Set right arm to q_pre for residual control
        q_pre, _, _, _, _ = self._reference_for_env(env_id)
        if self.drop_serve_cfg.use_residual_control and q_pre is not None:
            for j, adr in enumerate(self._right_arm_qpos_adr):
                d.qpos[adr] = float(q_pre[j].item())
            for j, act_id in enumerate(self._right_arm_act_ids):
                d.ctrl[act_id] = float(q_pre[j].item())

        # Add small noise if requested
        if add_noise:
            c = self.drop_serve_cfg
            d.qpos[0] += np.random.uniform(-c.root_pos_range, c.root_pos_range)
            d.qpos[1] += np.random.uniform(-c.root_pos_range, c.root_pos_range)
            for adr in self._right_arm_qpos_adr:
                d.qpos[adr] += np.random.uniform(-c.joint_pos_range, c.joint_pos_range)

        # Apply P4b perturbations
        c = self.drop_serve_cfg
        if c.perturb_joint_init > 0:
            for adr in self._right_arm_qpos_adr:
                d.qpos[adr] += np.random.uniform(-c.perturb_joint_init, c.perturb_joint_init)
            for j, act_id in enumerate(self._right_arm_act_ids):
                d.ctrl[act_id] = d.qpos[self._right_arm_qpos_adr[j]]
        
        if c.perturb_ball_pos > 0:
            d.qpos[bq:bq+3] += np.random.uniform(-c.perturb_ball_pos, c.perturb_ball_pos, size=3)
        
        # Release-time perturbation now shifts the start of the finger-opening
        # command.  The actual release time remains a measured contact event.
        timing_noise = 0.0
        if c.perturb_release_time > 0:
            timing_noise = np.random.uniform(
                -c.perturb_release_time, c.perturb_release_time
            )
        self._finger_open_start_times[env_id] = max(
            0.0, c.finger_open_start_s + timing_noise
        )
        self._release_times[env_id] = (
            np.inf if c.physical_grasp else TOSS_RELEASE_S + timing_noise
        )
        self._release_speed_ff_offsets[env_id] = 0.0
        self._swing_time_scale[env_id] = 1.0
        self._release_positions[env_id] = np.nan
        self._release_velocities[env_id] = np.nan
        self._release_candidate_positions[env_id] = np.nan
        self._release_candidate_velocities[env_id] = np.nan
        self._hand_contact_free_since[env_id] = np.nan
        self._prestrike_ball_pos[env_id] = np.nan
        self._prestrike_ball_vel[env_id] = np.nan
        self._post_release_hand_contacts[env_id] = 0

        mujoco.mj_forward(self.model, d)

        # Reset episode state
        self._ball_released[env_id] = False
        self._had_hand_contact[env_id] = False
        self._hand_contact_count[env_id] = 0
        self._racket_contact[env_id] = False
        self._ball_crossed_net[env_id] = False
        self._net_plane_crossed[env_id] = False
        self._net_plane_crossing_pos[env_id] = float("nan")
        self._near_side_bounce[env_id] = False
        self._far_side_bounce[env_id] = False
        self._ball_landed[env_id] = False
        self._episode_success[env_id] = False
        self._contact_reward_given[env_id] = False
        self._net_reward_given[env_id] = False
        self._target_reward_given[env_id] = False
        self._net_contact[env_id] = False
        self._in_table_contact[env_id] = False
        self._table_contact_count[env_id] = 0
        self._serve_state[env_id] = 0  # WAIT_CONTACT
        self._legal_serve_success[env_id] = False
        self._failure_reason[env_id] = ""
        self._landing_xy[env_id] = float("nan")
        self._landing_error[env_id] = float("nan")
        self._phase_buf[env_id] = 0.0
        self._prev_residual_action[env_id] = 0.0
        if self.drop_serve_cfg.residual_step_log:
            self._residual_step_rows[env_id] = []
            self._residual_cmd_outside_max[env_id] = 0.0
            self._residual_ctrl_minus_reference_outside_max[env_id] = 0.0
        if self.drop_serve_cfg.decision_snapshot_log:
            # WP1 test T7: no counter or snapshot may survive into the next episode.
            self._decision_snapshot[env_id] = None
            self._gate_rising_edge_step[env_id] = None
            self._late_gate_start_step[env_id] = None
            self._authorized_step_count[env_id] = 0
            self._decision_band_hit_count[env_id] = 0
            self._prev_gate_open[env_id] = False

        initial_hand_contacts = self._count_ball_hand_contacts(d)
        self._hand_contact_count[env_id] = initial_hand_contacts
        self._had_hand_contact[env_id] = initial_hand_contacts > 0

        # Record the post-constraint state, not the pre-solver estimate.  The
        # weld/contact solver can move the free body by a small amount during
        # mj_forward, and observations must match the actual qpos/site state.
        self._racket_pos[env_id] = torch.from_numpy(
            d.site_xpos[self._racket_site_id].copy()
        )
        self._racket_normal[env_id] = torch.from_numpy(
            d.site_xmat[self._racket_site_id].reshape(3, 3)[:, 1].copy()
        )
        self._ball_pos[env_id] = torch.from_numpy(d.qpos[bq:bq+3].copy())
        self._ball_vel[env_id] = torch.from_numpy(
            d.qvel[self.model.jnt_dofadr[ball_jid]:self.model.jnt_dofadr[ball_jid]+3].copy()
        )

        # Initialize prev_distance to actual ball-racket distance (avoid phantom reward)
        self._prev_distance[env_id] = torch.norm(
            self._ball_pos[env_id] - self._racket_pos[env_id]
        ).item()

    def _sample_target(self, env_id: int):
        """Sample target landing position."""
        cfg = self.drop_serve_cfg
        if cfg.target_mode == "fixed":
            target_x, target_y = cfg.fixed_target
            target_idx = cfg.fixed_target_idx
            if target_idx is None:
                target_idx = -1  # Arbitrary fixed/continuous target.
            elif not 0 <= target_idx < len(DISCRETE_TARGETS):
                raise ValueError(
                    f"fixed_target_idx must be 0, 1, or 2; got {target_idx}"
                )
        elif cfg.target_mode == "discrete":
            # Random sampling (approximately balanced over many episodes)
            target_idx = int(np.random.randint(len(DISCRETE_TARGETS)))
            target_x, target_y = DISCRETE_TARGETS[target_idx]
            target_x, target_y = float(target_x), float(target_y)
        else:  # continuous
            # P8a: use config values for continuous target range
            target_x = cfg.continuous_target_x
            target_y = float(np.random.uniform(cfg.continuous_target_y_min, cfg.continuous_target_y_max))
            target_idx = -1  # No index for continuous mode
        
        self._target_xy[env_id, 0] = target_x
        self._target_xy[env_id, 1] = target_y
        self._target_idx[env_id] = target_idx
        
        # P8a: cache interpolated reference for this episode
        if cfg.reference_selection_mode == "interpolate_y":
            self._cached_ref_params[env_id] = self._interpolate_reference_for_y(target_y)
        elif env_id in self._cached_ref_params:
            # Clear cache if not using interpolation mode
            del self._cached_ref_params[env_id]

    def _residual_gate(self, env_id: int) -> bool:
        """Residual authority for one environment (PPO stage 1 gating).

        Live only between the confirmed physical release and the first ball-racket
        contact: before the release the arm must hold the scripted pre-strike pose,
        and after contact the outcome is already decided, so the follow-through
        stays on the reference.  Returns True when the gating is disabled, which is
        the historical always-on residual behaviour of the P4-P8 curriculum.

        ``residual_phase_window`` narrows that window further in time.  It reads
        ``_phase_buf`` at the start of the policy step, which is the same phase the
        observation handed to the policy carried, so the decision uses no future
        information.  ``None`` leaves this method's result identical to the
        event-only gating the EXP-20261116-004/005 baselines were measured under.
        """
        if not self.drop_serve_cfg.residual_gating:
            return True
        if not bool(self._ball_released[env_id]) or bool(self._racket_contact[env_id]):
            return False
        window = self.drop_serve_cfg.residual_phase_window
        if window is None:
            return True
        phase = float(self._phase_buf[env_id])
        return bool(window[0] <= phase < window[1])

    def _record_residual_step(
        self, env_id: int, gated_action: torch.Tensor, q_ref: torch.Tensor,
        step_index: int, phase_used: float,
    ) -> None:
        """Log the residual this policy step commanded; reads state, writes no state
        the physics or the RNG can see (EXP-20261118-008 evidence requirement).

        ``authorized`` is the same gate that multiplied ``gated_action``, so every
        step outside the configured phase window has to contribute a zero commanded
        residual -- that per-step commanded value is the only leak criterion.

        ``delivered_delta`` is deliberately *not* a leak metric.  It compares the arm
        targets actually written to ``d.ctrl`` against the *current-step* clamped
        reference ``clamp(q_ref(t_now))``, so it stays non-zero when the residual is
        zero: commutation, joint-limit clamping and the reference re-targeting on the
        step whose decimation confirms the release all move it (EXP-008 measured
        0.101704 / 0.111258 rad on the two zero-residual conditions, window
        independently).  It is kept as a control-path tracking diagnostic only.
        Measured here rather than by an external observer because the per-episode
        reset at the end of step() overwrites ``d.ctrl`` with the next episode's
        initial pose.
        """
        cfg = self.drop_serve_cfg
        cmd_rad = gated_action * cfg.residual_scale
        cmd_max = float(cmd_rad.abs().max().item())
        limits = self._right_arm_target_limits
        reference = torch.maximum(
            torch.minimum(q_ref, limits[:, 1]), limits[:, 0]
        ).cpu().numpy()
        delivered = np.array(
            [self.data[env_id].ctrl[a] for a in self._right_arm_act_ids],
            dtype=np.float64,
        )
        delivered_delta = float(np.max(np.abs(delivered - reference)))
        if bool(self._residual_gate_applied[env_id].item()):
            self._residual_step_rows[env_id].append({
                "step": step_index,
                "phase": float(phase_used),
                "residual_cmd_rad": [float(v) for v in cmd_rad.tolist()],
                "residual_cmd_max_abs_rad": cmd_max,
                "ctrl_minus_current_clamped_reference_max_abs_rad": delivered_delta,
            })
            return
        self._residual_cmd_outside_max[env_id] = max(
            self._residual_cmd_outside_max[env_id], cmd_max
        )
        # Diagnostic, not a leak: on the step whose decimation confirms the release the
        # reference clock starts mid-window and drop_serve re-targets the arm to the
        # reference at the confirmation instant, which this delta also measures.
        self._residual_ctrl_minus_reference_outside_max[env_id] = max(
            self._residual_ctrl_minus_reference_outside_max[env_id], delivered_delta
        )

    def _optional_sensor_adr(self, name: str) -> int:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        return -1 if sid < 0 else int(self.model.sensor_adr[sid])

    def _init_decision_snapshot_io(self) -> None:
        """Resolve the read-only inputs of EXP-010 D1/D6 from the compiled model.

        Runs once at construction.  With ``decision_snapshot_log=False`` it only
        pins the control period, so every existing baseline keeps the behaviour it
        had before this method existed.  With the flag on, every assumption the
        snapshot schema makes about the asset is checked instead of silently
        absorbed.
        """
        cfg = self.drop_serve_cfg
        compiled_dt = float(self.model.opt.timestep)
        if compiled_dt != cfg.sim_dt:
            raise ValueError(
                f"compiled opt.timestep {compiled_dt} != cfg.sim_dt {cfg.sim_dt}; the "
                "phase-to-seconds conversion of the decision snapshot would not match physics"
            )
        self._ctrl_period_s = compiled_dt * float(cfg.decimation)
        self._racket_linvel_adr = self._optional_sensor_adr("right_racket_framelinvel")
        self._racket_angvel_adr = self._optional_sensor_adr("right_racket_frameangvel")
        if not cfg.decision_snapshot_log:
            return
        if not cfg.use_residual_control:
            raise ValueError(
                "decision_snapshot_log requires use_residual_control=True: q_ref_right_arm "
                "is part of the frozen snapshot schema"
            )
        if not cfg.residual_gating:
            raise ValueError(
                "decision_snapshot_log requires residual_gating=True; without the release/"
                "contact event gate a phase band would authorise recording while the ball "
                "is still held"
            )
        lo, hi = cfg.decision_phase_band
        if not 0.0 <= lo < hi <= 1.0:
            raise ValueError(f"decision_phase_band must satisfy 0 <= lo < hi <= 1; got {cfg.decision_phase_band!r}")
        if not 0.0 < cfg.late_gate_phase_start <= 1.0:
            raise ValueError(f"late_gate_phase_start must be in (0, 1]; got {cfg.late_gate_phase_start}")
        if cfg.late_gate_phase_start <= lo:
            raise ValueError(
                f"late_gate_phase_start {cfg.late_gate_phase_start} must come after the "
                f"decision band start {lo}, otherwise the snapshot is not pre-late-gate"
            )
        if self._racket_linvel_adr < 0 or self._racket_angvel_adr < 0:
            raise ValueError(
                "decision_snapshot_log requires the right_racket_framelinvel and "
                "right_racket_frameangvel site sensors"
            )
        if self._ball_geom_id < 0:
            raise ValueError("decision_snapshot_log requires a named toss_ball collision geom")
        radius = float(self.model.geom_size[self._ball_geom_id][0])
        if abs(radius - BALL_RADIUS_M) > 1e-12:
            raise ValueError(
                f"compiled ball radius {radius} != BALL_RADIUS_M {BALL_RADIUS_M}; the "
                "face-gap and ballistic-contact features would use the wrong radius"
            )

    def _update_decision_timing(self, gate_open: torch.Tensor,
                                phase_at_step: torch.Tensor) -> None:
        """EXP-010 D6: record which policy steps held residual authority.

        Reads the gate and phase this step already computed and writes plain
        Python counters.  ``late_gate_start_step`` is the first authorised step at
        or after ``late_gate_phase_start``; the EXP-008 late window's upper bound
        is not re-implemented because the frozen operating point uses the full
        event gate, so the start edge is the only boundary that exists here.
        """
        cfg = self.drop_serve_cfg
        lo, hi = cfg.decision_phase_band
        for i in range(self.num_envs):
            step_index = int(self.episode_length_buf[i].item()) + 1
            open_now = bool(gate_open[i])
            if open_now:
                if not self._prev_gate_open[i]:
                    self._prev_gate_open[i] = True
                    if self._gate_rising_edge_step[i] is None:
                        self._gate_rising_edge_step[i] = step_index
                self._authorized_step_count[i] += 1
                phase = float(phase_at_step[i])
                if lo <= phase < hi:
                    self._decision_band_hit_count[i] += 1
                if self._late_gate_start_step[i] is None and phase >= cfg.late_gate_phase_start:
                    self._late_gate_start_step[i] = step_index
            else:
                self._prev_gate_open[i] = False

    @staticmethod
    def _ballistic_face_contact_time(n_hat: np.ndarray, rel_pos: np.ndarray,
                                     rel_vel: np.ndarray) -> tuple[float | None, str]:
        """Smallest positive root of ``n_hat . (rel_pos + rel_vel*tau + 0.5*g*tau^2) = BALL_RADIUS_M``.

        Frozen-face first-order approximation using the current state and a
        constant only, hence a legitimate decision-time feature (EXP-010 appendix B).
        Any failure to produce a positive root - negative discriminant, degenerate
        quadratic, or roots all in the past - collapses to the single status
        ``no_positive_root`` so the record schema stays a closed set.
        """
        gravity = np.array([0.0, 0.0, -GRAVITY_MPS2], dtype=np.float64)
        a = 0.5 * float(gravity @ n_hat)
        b = float(rel_vel @ n_hat)
        c = float(n_hat @ rel_pos) - BALL_RADIUS_M
        if abs(a) < 1e-12:
            if abs(b) < 1e-12:
                return None, "no_positive_root"
            tau = -c / b
            return (float(tau), "ok") if tau > 0.0 else (None, "no_positive_root")
        disc = b * b - 4.0 * a * c
        if disc < 0.0:
            return None, "no_positive_root"
        sqrt_disc = float(np.sqrt(disc))
        candidates = [(-b + sqrt_disc) / (2.0 * a), (-b - sqrt_disc) / (2.0 * a)]
        positive = [tau for tau in candidates if tau > 0.0]
        if not positive:
            return None, "no_positive_root"
        return float(min(positive)), "ok"

    def _record_decision_snapshot(self, env_id: int, gate_open: torch.Tensor,
                                  phase_used: float, q_ref: torch.Tensor,
                                  gated_action: torch.Tensor) -> None:
        """EXP-010 D1: copy the decision-step state once per episode.

        Called after this step's arm targets are written to ``d.ctrl`` and before
        any ``mj_step`` of the window, so the values are the same ones the
        observation of this step exposed: no physics has run since the policy
        decided.  Everything is float64 from the MuJoCo arrays; the contact flag
        and the uniqueness counters make a late or duplicated write raise rather
        than record a subtly different decision instant.  The band predicate is
        evaluated first so the ordinary non-decision steps return silently and a
        duplicate can only mean a second authorised step inside the band.

        ``site_xpos``/``site_xmat``/``sensordata`` still carry the one-substep lag
        that ``mj_step`` leaves on derived quantities, which is exactly the state
        the layer-C observation was built from: the record describes the decision
        the policy actually saw, not a re-forwarded estimate of it.
        """
        cfg = self.drop_serve_cfg
        lo, hi = cfg.decision_phase_band
        if not (lo <= phase_used < hi and bool(gate_open[env_id])):
            return
        existing = self._decision_snapshot[env_id]
        if existing is not None:
            raise RuntimeError(
                f"decision snapshot for env {env_id} already written at step "
                f"{existing['step_index']}; refusing a second write"
            )
        if bool(self._racket_contact[env_id]):
            raise RuntimeError(
                f"decision snapshot for env {env_id} would be written after ball-racket "
                "contact; the band must sit before the strike"
            )
        if not bool(self._ball_released[env_id]):
            raise RuntimeError(
                f"decision snapshot for env {env_id} would be written before the release "
                "was confirmed"
            )
        if self._decision_band_hit_count[env_id] != 1:
            raise RuntimeError(
                f"env {env_id}: expected exactly one authorised step inside "
                f"decision_phase_band {cfg.decision_phase_band}, got "
                f"{self._decision_band_hit_count[env_id]}"
            )
        d = self.data[env_id]
        ball_qpos = self._ball_qpos_adr
        ball_pos = np.array(d.qpos[ball_qpos:ball_qpos + 3], dtype=np.float64)
        ball_vel = np.array(
            d.qvel[self._ball_dof_adr:self._ball_dof_adr + 3], dtype=np.float64
        )
        site_pos = np.array(d.site_xpos[self._racket_site_id], dtype=np.float64)
        site_xmat = np.array(d.site_xmat[self._racket_site_id], dtype=np.float64).reshape(3, 3)
        linvel_raw = np.array(
            d.sensordata[self._racket_linvel_adr:self._racket_linvel_adr + 3], dtype=np.float64
        )
        angvel_raw = np.array(
            d.sensordata[self._racket_angvel_adr:self._racket_angvel_adr + 3], dtype=np.float64
        )
        site_linvel_world = (
            linvel_raw.copy() if FRAME_LINVEL_SENSOR_IS_WORLD else site_xmat @ linvel_raw
        )
        site_angvel_site = (
            angvel_raw.copy() if FRAME_ANGVEL_SENSOR_IS_SITE else site_xmat.T @ angvel_raw
        )
        # F14: the face normal is the site +Y axis, in world coordinates.
        face_normal_world = site_xmat[:, 1].copy()
        rel_pos = ball_pos - site_pos
        rel_vel = ball_vel - site_linvel_world
        tt_contact_est, tt_status = self._ballistic_face_contact_time(
            face_normal_world, rel_pos, ball_vel
        )
        t_post = float(self._reference_for_env(env_id)[4])
        period_in_phase = self._ctrl_period_s / t_post
        steps_to_late_gate = int(max(
            0, math.ceil((cfg.late_gate_phase_start - phase_used) / period_in_phase)
        ))
        t_abs = float(d.time)
        t_rel = t_abs - self._effective_release_time(env_id)
        self._decision_snapshot[env_id] = {
            "decision_status": "recorded",
            "step_index": int(self.episode_length_buf[env_id].item()) + 1,
            "t_abs_s": t_abs,
            "t_rel_s": float(t_rel),
            "phase": float(phase_used),
            "ball_pos_world": [float(v) for v in ball_pos],
            "ball_vel_world": [float(v) for v in ball_vel],
            "racket_site_pos_world": [float(v) for v in site_pos],
            "racket_site_linvel_world": [float(v) for v in site_linvel_world],
            "racket_site_linvel_sensor_raw": [float(v) for v in linvel_raw],
            "racket_site_angvel_site": [float(v) for v in site_angvel_site],
            "racket_site_angvel_sensor_raw": [float(v) for v in angvel_raw],
            "racket_site_xmat_flat": [float(v) for v in site_xmat.reshape(-1)],
            "ball_pos_rel_racket": [float(v) for v in (site_xmat.T @ rel_pos)],
            "ball_vel_rel_racket": [float(v) for v in (site_xmat.T @ rel_vel)],
            "face_normal_world": [float(v) for v in face_normal_world],
            "n_dot": float(face_normal_world @ rel_pos) - BALL_RADIUS_M,
            "tt_contact_est": tt_contact_est,
            "tt_contact_status": tt_status,
            "steps_to_late_gate_start": steps_to_late_gate,
            "residual_gate": True,
            "commanded_action": [float(v) for v in gated_action.tolist()],
            "q_ref_right_arm": [float(v) for v in q_ref.tolist()],
            "release_pos": [float(v) for v in self._release_positions[env_id]],
            "release_vel": [float(v) for v in self._release_velocities[env_id]],
            "t_rel_at_decision": float(t_rel),
        }

    def _decision_missing_reason(self, env_id: int, terminal_phase: float) -> str:
        """Classify an unwritten snapshot into the closed reason set of EXP-010 6.4."""
        band_lo = float(self.drop_serve_cfg.decision_phase_band[0])
        if not bool(self._ball_released[env_id]):
            return "release_not_confirmed"
        if self._decision_band_hit_count[env_id] > 0:
            # The predicate was true and nothing was stored: implementation defect.
            return "snapshot_write_defect"
        if terminal_phase < band_lo:
            return "terminated_before_decision"
        return "gate_window_absent"

    def _decision_records(self, env_id: int) -> dict:
        """Episode-level EXP-010 D1/D6 records; all of it is read-only bookkeeping."""
        snapshot = self._decision_snapshot[env_id]
        if snapshot is None:
            reason = self._decision_missing_reason(env_id, float(self._phase_buf[env_id]))
            status = f"missing:{reason}"
        else:
            reason = None
            status = "recorded"
        return {
            "decision_status": status,
            "decision_missing_reason": reason,
            "decision_snapshot": snapshot,
            "decision_timing": {
                "gate_rising_edge_step": self._gate_rising_edge_step[env_id],
                "late_gate_start_step": self._late_gate_start_step[env_id],
                "authorized_step_count": int(self._authorized_step_count[env_id]),
                "decision_band_hit_count": int(self._decision_band_hit_count[env_id]),
                "terminal_phase": float(self._phase_buf[env_id]),
            },
        }

    def _racket_site_frame_probe(self, env_id: int) -> dict:
        """Sensor readings and ``mj_jacSite`` truth taken from ONE consistent state.

        Test-only support for WP1 T2.  ``mj_step`` leaves ``site_xpos``,
        ``site_xmat`` and ``sensordata`` one physics substep behind the integrated
        ``qpos``/``qvel``, so probing the live ``data`` would mix two epochs and
        report a frame-convention error of order ``|a| * dt``.  The probe copies the
        state into scratch ``mjData``, refreshes it with ``mj_forward`` and compares
        like with like; the live data object is never touched, so calling this from
        a test cannot perturb a run.
        """
        d = self.data[env_id]
        scratch = mujoco.MjData(self.model)
        scratch.time = d.time
        scratch.qpos[:] = d.qpos
        scratch.qvel[:] = d.qvel
        scratch.qacc[:] = d.qacc
        scratch.ctrl[:] = d.ctrl
        mujoco.mj_forward(self.model, scratch)
        nv = int(self.model.nv)
        jacp = np.zeros((3, nv), dtype=np.float64)
        jr = np.zeros((3, nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, scratch, jacp, jr, self._racket_site_id)
        qvel = np.array(scratch.qvel, dtype=np.float64)
        site_xmat = np.array(scratch.site_xmat[self._racket_site_id], dtype=np.float64).reshape(3, 3)
        return {
            "linvel_truth_world": jacp @ qvel,
            "angvel_truth_world": jr @ qvel,
            "site_xmat": site_xmat,
            "site_pos_world": np.array(
                scratch.site_xpos[self._racket_site_id], dtype=np.float64
            ),
            "linvel_sensor_raw": np.array(
                scratch.sensordata[self._racket_linvel_adr:self._racket_linvel_adr + 3],
                dtype=np.float64,
            ),
            "angvel_sensor_raw": np.array(
                scratch.sensordata[self._racket_angvel_adr:self._racket_angvel_adr + 3],
                dtype=np.float64,
            ),
        }

    def step(self, actions: torch.Tensor):
        """Step environment with 7D right arm actions."""
        cfg = self.drop_serve_cfg
        
        if cfg.use_residual_control:
            # Residual control: clip residual actions
            actions = actions.clamp(-cfg.clip_residual, cfg.clip_residual)
        else:
            # Absolute control: clip by clip_actions
            actions = actions.clamp(-self.cfg.clip_actions, self.cfg.clip_actions)

        if cfg.use_residual_control and cfg.residual_gating:
            gate_open = torch.tensor(
                [self._residual_gate(i) for i in range(self.num_envs)],
                dtype=torch.bool, device=actions.device,
            )
            actions = actions * gate_open.to(actions.dtype).unsqueeze(1)
        else:
            gate_open = torch.ones(
                self.num_envs, dtype=torch.bool, device=actions.device,
            )
        self._residual_gate_applied = gate_open
        # Snapshot the phase the gate just consumed.  The physics loop below advances
        # _phase_buf, and the record has to describe the decision that was made.
        log_phase = cfg.residual_step_log or cfg.decision_snapshot_log
        phase_at_action = self._phase_buf.clone() if log_phase else None
        if cfg.decision_snapshot_log:
            self._update_decision_timing(gate_open, phase_at_action)

        self._prev_residual_action = self._last_action.clone()
        self._last_action = actions.clone()

        # Step each environment
        for i in range(self.num_envs):
            d = self.data[i]
            
            # Compute right arm targets
            if cfg.use_residual_control:
                # Residual control: q_ref(t) + residual * scale
                q_ref = self._compute_q_ref(
                    d.time, self._effective_release_time(i), env_id=i
                )
                residual = actions[i]
                targets_i = q_ref + residual * cfg.residual_scale
            else:
                # Absolute control: q_default + action * scale
                targets_i = self._default_right_arm_pos + actions[i] * self._right_arm_action_scales
            
            # Clip to joint limits
            targets_i = torch.maximum(
                torch.minimum(targets_i, self._right_arm_target_limits[:, 1]),
                self._right_arm_target_limits[:, 0],
            )
            
            # Update right arm controls
            for j, act_id in enumerate(self._right_arm_act_ids):
                d.ctrl[act_id] = float(targets_i[j].item())

            # EXP-010 D1: the decision snapshot is taken here, after this step's
            # targets are in d.ctrl and before the first mj_step of the window, so
            # it describes the same state the policy's observation was built from.
            if cfg.decision_snapshot_log:
                self._record_decision_snapshot(
                    i, gate_open, float(phase_at_action[i]), q_ref, actions[i],
                )

            ball_qpos = self._ball_qpos_adr
            # Physics steps
            for _ in range(self.cfg.decimation):
                previous_ball_pos = d.qpos[ball_qpos:ball_qpos + 3].copy()
                if cfg.physical_grasp:
                    self._update_finger_targets(i)
                else:
                    # Legacy compatibility path: the weld scene still uses a
                    # scheduled equality toggle.  It is never used by the
                    # physical-grasp default.
                    if not self._ball_released[i] and d.time >= self._release_times[i]:
                        if self._weld_eq_id >= 0:
                            d.eq_active[self._weld_eq_id] = 0
                        self._ball_released[i] = True
                mujoco.mj_step(self.model, d)

                was_released = bool(self._ball_released[i].item())
                if cfg.physical_grasp:
                    self._update_physical_release_state(i)
                    # Start the racket reference on the measured release event
                    # as soon as it is confirmed, even if it occurs inside the
                    # current 20 ms policy decimation window.
                    if not was_released and self._ball_released[i]:
                        q_ref_now = self._compute_q_ref(
                            d.time, self._effective_release_time(i), env_id=i
                        )
                        targets_now = q_ref_now + actions[i] * cfg.residual_scale
                        targets_now = torch.maximum(
                            torch.minimum(
                                targets_now, self._right_arm_target_limits[:, 1]
                            ),
                            self._right_arm_target_limits[:, 0],
                        )
                        for j, act_id in enumerate(self._right_arm_act_ids):
                            d.ctrl[act_id] = float(targets_now[j].item())
                # Contact manifolds are refreshed at the physics timestep.
                # Inspect every substep so a short real impact cannot vanish
                # before the next 50 Hz policy observation.
                if self._ball_released[i] and not self._racket_contact[i]:
                    for c in range(d.ncon):
                        contact = d.contact[c]
                        geom_pair = {int(contact.geom1), int(contact.geom2)}
                        if (
                            contact.dist <= 0.0
                            and self._ball_geom_id in geom_pair
                            and geom_pair.intersection(self._racket_face_geom_ids)
                        ):
                            self._racket_contact[i] = True
                            self._prestrike_ball_pos[i] = d.qpos[ball_qpos:ball_qpos + 3].copy()
                            self._prestrike_ball_vel[i] = d.qvel[
                                self._ball_dof_adr:self._ball_dof_adr + 3
                            ].copy()
                            if cfg.use_residual_control and cfg.residual_gating:
                                # Authority ends at the impact.  Drop the residual
                                # for the rest of this control window, holding the
                                # window-start reference rather than a later sample
                                # of it so a zero action stays bit-identical to the
                                # ungated reference replay.
                                post_contact_targets = torch.maximum(
                                    torch.minimum(
                                        q_ref, self._right_arm_target_limits[:, 1]
                                    ),
                                    self._right_arm_target_limits[:, 0],
                                )
                                for j, act_id in enumerate(self._right_arm_act_ids):
                                    d.ctrl[act_id] = float(
                                        post_contact_targets[j].item()
                                    )
                            break
                # State machine for legal serve (P6+): strict event ordering
                # States: 0=WAIT_CONTACT, 1=WAIT_NEAR_BOUNCE, 2=WAIT_NET_CROSS, 3=WAIT_FAR_BOUNCE, 4=DONE
                current_state = self._serve_state[i].item()
                
                if current_state < 4:  # Not done yet
                    # Detect racket contact (state 0 → 1)
                    if current_state == 0 and self._racket_contact[i]:
                        self._serve_state[i] = 1
                        current_state = 1
                    
                    # Detect table contact
                    table_contact_now = False
                    for c in range(d.ncon):
                        contact = d.contact[c]
                        geom_pair = {int(contact.geom1), int(contact.geom2)}
                        if (
                            contact.dist <= 0.0
                            and self._ball_geom_id in geom_pair
                            and self._table_geom_id in geom_pair
                        ):
                            table_contact_now = True
                            break
                    
                    # Detect near side bounce (state 1 → 2)
                    if current_state == 1 and table_contact_now and not self._in_table_contact[i]:
                        ball_pos_now = d.qpos[ball_qpos:ball_qpos + 3]
                        if ball_pos_now[0] < NET_X:
                            self._near_side_bounce[i] = True
                            self._serve_state[i] = 2
                            current_state = 2
                        else:
                            # First bounce on wrong side
                            self._failure_reason[i] = "first_bounce_on_far_side"
                            self._serve_state[i] = 4  # Done, failed
                    
                    # Detect net crossing (state 2 → 3)
                    crossing_pos = net_crossing_point(
                        previous_ball_pos, d.qpos[ball_qpos:ball_qpos + 3]
                    )
                    if crossing_pos is not None and not self._net_plane_crossed[i]:
                        self._net_plane_crossed[i] = True
                        self._net_plane_crossing_pos[i] = torch.as_tensor(
                            crossing_pos, dtype=torch.float32, device=self.device
                        )
                    if current_state == 2 and self._racket_contact[i] and not self._ball_crossed_net[i]:
                        if segment_clears_net(previous_ball_pos, d.qpos[ball_qpos:ball_qpos + 3]):
                            self._ball_crossed_net[i] = True
                            self._serve_state[i] = 3
                            current_state = 3
                    
                    # Detect far side bounce (state 3 → 4)
                    if current_state == 3 and table_contact_now and not self._in_table_contact[i]:
                        ball_pos_now = d.qpos[ball_qpos:ball_qpos + 3]
                        if ball_pos_now[0] >= NET_X:
                            self._far_side_bounce[i] = True
                            self._ball_landed[i] = True
                            self._landing_xy[i] = torch.from_numpy(ball_pos_now[:2].copy())
                            error = torch.norm(self._landing_xy[i] - self._target_xy[i])
                            self._landing_error[i] = error
                            self._legal_serve_success[i] = True  # Event chain complete
                            # Episode success based on target accuracy
                            if error < 0.30:
                                self._episode_success[i] = True
                            else:
                                self._failure_reason[i] = "target_miss"
                            self._serve_state[i] = 4  # Done
                        else:
                            # Bounce on wrong side after net crossing
                            self._failure_reason[i] = "second_bounce_on_near_side"
                            self._serve_state[i] = 4  # Done, failed
                    
                    # Update table contact flag AFTER all state checks (rising edge detection)
                    self._in_table_contact[i] = table_contact_now
                    
                    # Net contact detection (any state)
                    if not self._net_contact[i]:
                        for c in range(d.ncon):
                            contact = d.contact[c]
                            geom_pair = {int(contact.geom1), int(contact.geom2)}
                            if (
                                contact.dist <= 0.0
                                and self._ball_geom_id in geom_pair
                                and self._net_geom_id in geom_pair
                            ):
                                self._net_contact[i] = True
                                break

            # Update ball state
            bq = self._ball_qpos_adr
            self._ball_pos[i] = torch.from_numpy(d.qpos[bq:bq+3].copy())
            self._ball_vel[i] = torch.from_numpy(d.qvel[self._ball_dof_adr:self._ball_dof_adr+3].copy())
            
            # Update racket state
            self._racket_pos[i] = torch.from_numpy(d.site_xpos[self._racket_site_id].copy())
            # Racket normal is Y-axis of site frame
            self._racket_normal[i] = torch.from_numpy(d.site_xmat[self._racket_site_id].reshape(3, 3)[:, 1].copy())

            # Update phase buffer (0 at release, 1 at t_post after release)
            t_rel = d.time - self._effective_release_time(i)
            _, _, _, _, t_post = self._reference_for_env(i)
            if t_rel < 0:
                self._phase_buf[i] = 0.0
            elif t_rel < t_post:
                self._phase_buf[i] = t_rel / t_post
            else:
                self._phase_buf[i] = 1.0

            if cfg.residual_step_log and cfg.use_residual_control:
                self._record_residual_step(
                    i, actions[i], q_ref, int(self.episode_length_buf[i].item()) + 1,
                    float(phase_at_action[i]),
                )

        self.episode_length_buf += 1

        # Compute rewards and terminations
        rewards = self._compute_rewards(actions)
        terminated, time_outs = self._compute_terminations()
        dones = terminated | time_outs

        # Save episode statistics BEFORE reset (for done episodes)
        done_ids = dones.nonzero(as_tuple=False).flatten().cpu().numpy()
        episode_stats = {
            "contact_rate": self._racket_contact.float().mean().item(),
            "near_side_bounce_rate": self._near_side_bounce.float().mean().item(),
            "net_cross_rate": self._ball_crossed_net.float().mean().item(),
            "far_side_bounce_rate": self._far_side_bounce.float().mean().item(),
            "legal_serve_rate": self._legal_serve_success.float().mean().item(),
            "success_rate": self._episode_success.float().mean().item(),
            "net_contact_rate": self._net_contact.float().mean().item(),
            "landed_rate": self._ball_landed.float().mean().item(),
            "hand_contact_rate": (self._hand_contact_count > 0).float().mean().item(),
            "physical_release_rate": self._ball_released.float().mean().item(),
        }
        
        # Residual actually delivered to the arm this step (gating already zeroed
        # it outside the authority window), in radians.
        if cfg.use_residual_control:
            residual_rad = self._last_action.norm(dim=-1) * cfg.residual_scale
        else:
            residual_rad = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        episode_stats["residual_rad_mean"] = residual_rad.mean().item()
        episode_stats["residual_rad_max"] = residual_rad.max().item()
        # The gate is open for only a few steps per episode, so the plain mean
        # above understates how much of the residual budget the policy uses while
        # it has authority.  Report the gate duty cycle and the mean over the
        # envs that are open right now; the evaluator weights by the duty cycle.
        open_mask = self._residual_gate_applied
        duty = open_mask.float().mean().item()
        episode_stats["residual_gate_open_rate"] = duty
        episode_stats["residual_rad_open_mean"] = (
            residual_rad[open_mask].mean().item() if bool(open_mask.any()) else 0.0
        )
        # Per-episode detailed extras for done envs
        if len(done_ids) > 0:
            episode_extras = []
            for eid in done_ids:
                ep = {
                    "contact": bool(self._racket_contact[eid]),
                    "near_side_bounce": bool(self._near_side_bounce[eid]),
                    "net_cross": bool(self._ball_crossed_net[eid]),
                    "far_side_bounce": bool(self._far_side_bounce[eid]),
                    "net_contact": bool(self._net_contact[eid]),
                    "landed": bool(self._ball_landed[eid]),
                    "legal_serve": bool(self._legal_serve_success[eid]),
                    "success": bool(self._episode_success[eid]),
                    "failure_reason": self._failure_reason[eid],
                    "landing_xy": self._landing_xy[eid].cpu().tolist(),
                    "landing_error": self._landing_error[eid].item() if not torch.isnan(self._landing_error[eid]) else None,
                    "target_xy": self._target_xy[eid].cpu().tolist(),
                    "target_idx": int(self._target_idx[eid].item()),
                    "serve_state": int(self._serve_state[eid].item()),
                    "physical_grasp": bool(cfg.physical_grasp),
                    "hand_contact_count": int(self._hand_contact_count[eid].item()),
                    "release_time": (
                        float(self._release_times[eid])
                        if np.isfinite(self._release_times[eid]) else None
                    ),
                    "release_position": self._release_positions[eid].tolist(),
                    "release_velocity": self._release_velocities[eid].tolist(),
                    "prestrike_ball_pos": self._prestrike_ball_pos[eid].tolist(),
                    "prestrike_ball_vel": self._prestrike_ball_vel[eid].tolist(),
                    "post_release_hand_contacts": int(self._post_release_hand_contacts[eid]),
                }
                if cfg.residual_step_log:
                    ep["residual_authorized_steps"] = list(
                        self._residual_step_rows[eid]
                    )
                    ep["residual_cmd_outside_authorized_max_rad"] = float(
                        self._residual_cmd_outside_max[eid]
                    )
                    # Control-path diagnostic; the leak gate is the commanded value above.
                    ep["residual_ctrl_minus_reference_outside_authorized_max_rad"] = float(
                        self._residual_ctrl_minus_reference_outside_max[eid]
                    )
                if cfg.decision_snapshot_log:
                    # Everything added by EXP-010 hangs off this one flag, so a
                    # flag-off run produces the layer-C extras schema unchanged.
                    ep.update(self._decision_records(eid))
                    ep["episode_length_steps"] = int(self.episode_length_buf[eid].item())
                    ep["episode_termination_reason"] = (
                        "time_out" if bool(time_outs[eid]) else
                        ("terminated" if bool(terminated[eid]) else "in_progress")
                    )
                episode_extras.append(ep)
            extras_episode = episode_extras
        else:
            extras_episode = None
        
        if len(done_ids) > 0:
            self.reset_idx(done_ids.tolist())

        self._compute_observations()

        obs = TensorDict({"policy": self._obs_buf.clone()}, batch_size=[self.num_envs])
        extras = {
            "time_outs": time_outs.clone(),
            "log": episode_stats,
        }
        if extras_episode is not None:
            extras["episodes"] = extras_episode
        return obs, rewards, dones.long(), extras

    def _compute_observations(self):
        """Compute observations for all environments."""
        for i in range(self.num_envs):
            self._compute_obs_single(i)

    def _compute_obs_single(self, i: int):
        """Compute observation for single environment."""
        # Skip if indices not yet initialized (during base __init__)
        if len(self._right_arm_qpos_adr) == 0:
            return
        
        d = self.data[i]
        o = np.zeros(RIGHT_ARM_OBS_DIM, dtype=np.float32)

        # Base angular velocity and projected gravity
        quat = d.qpos[3:7]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, quat)
        R = R.reshape(3, 3)

        idx = 0
        o[idx:idx+3] = d.sensordata[self._gyro_start:self._gyro_start + 3]
        idx += 3
        o[idx:idx+3] = R.T @ np.array([0.0, 0.0, -9.81])
        idx += 3

        # Right arm joint positions and velocities
        arm_pos = np.array([d.qpos[a] for a in self._right_arm_qpos_adr], dtype=np.float32)
        o[idx:idx+7] = arm_pos - self._default_right_arm_pos.cpu().numpy()
        idx += 7

        arm_vel = np.array([d.qvel[a] for a in self._right_arm_dof_adr], dtype=np.float32)
        o[idx:idx+7] = arm_vel * 0.1
        idx += 7

        # Ball relative to racket (in racket frame)
        ball_rel_pos = self._ball_pos[i].cpu().numpy() - self._racket_pos[i].cpu().numpy()
        racket_mat = d.site_xmat[self._racket_site_id].reshape(3, 3)
        o[idx:idx+3] = racket_mat.T @ ball_rel_pos
        idx += 3

        ball_rel_vel = self._ball_vel[i].cpu().numpy()
        o[idx:idx+3] = racket_mat.T @ ball_rel_vel
        idx += 3

        # Racket normal (world frame)
        o[idx:idx+3] = self._racket_normal[i].cpu().numpy()
        idx += 3

        # Target position relative to table center (NET_X is table center X, 0.0 is center Y)
        o[idx:idx+2] = self._target_xy[i].cpu().numpy() - np.array([NET_X, 0.0])
        idx += 2

        # Strike phase (0 = start, 1 = expected contact time)
        o[idx] = self._phase_buf[i].item()
        idx += 1

        # Last action
        o[idx:idx+7] = self._last_action[i].cpu().numpy()
        idx += 7

        # Foot contacts (reuse from base)
        from ..adapters import compute_foot_contacts
        foot = compute_foot_contacts(self.model, d)
        o[idx] = foot['left_force'] / 1000.0
        o[idx+1] = foot['right_force'] / 1000.0
        o[idx+2:idx+4] = foot['left_cop']
        o[idx+4:idx+6] = foot['right_cop']
        o[idx+6] = float(foot['left_contact'])
        o[idx+7] = float(foot['right_contact'])

        # Release-aware residual channel (PPO stage 1).  These are the three
        # quantities the policy cannot infer from the arm state alone: whether
        # the ball is still in the hand, how fast it actually left, and whether
        # its own output currently reaches the arm at all.
        release_velocity = self._release_velocities[i]
        o[OBS_BALL_IN_LEFT_HAND] = float(self._hand_contact_count[i] > 0)
        o[OBS_RELEASE_SPEED] = (
            0.0 if not bool(self._ball_released[i]) or not np.all(np.isfinite(release_velocity))
            else float(np.linalg.norm(release_velocity))
        )
        o[OBS_RELEASE_GATE] = float(self._residual_gate(i))

        self._obs_buf[i] = torch.from_numpy(o)

    def _compute_rewards(self, actions: torch.Tensor) -> torch.Tensor:
        """Compute rewards for all environments.
        
        Curriculum stage 1 (P4): Learn to contact
        - Dense reward for distance improvement (d_prev - d_now)
        - Large one-time reward for valid racket face contact
        - Penalty for joint limits and action rate (smoothness)
        - Higher curriculum rewards disabled
        
        Curriculum stage 2+ (P5+): Learn to direct ball
        - Adds vx reward, net crossing reward, target hit reward
        """
        cfg = self.drop_serve_cfg
        rewards = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        for i in range(self.num_envs):
            d = self.data[i]
            
            # === Curriculum 1: Contact rewards (always active) ===
            
            # 1. Dense approaching reward: distance improvement (before contact)
            if self._ball_released[i] and not self._racket_contact[i]:
                ball_pos = self._ball_pos[i]
                racket_pos = self._racket_pos[i]
                distance = torch.norm(ball_pos - racket_pos)
                
                # Reward for distance improvement (d_prev - d_now)
                # Positive when getting closer, negative when moving away
                distance_improvement = self._prev_distance[i] - distance
                rewards[i] += cfg.reward_approach_scale * distance_improvement
                
                # Update previous distance for next step
                self._prev_distance[i] = distance
            
            # 2. Contact reward (one-time large bonus)
            if self._racket_contact[i] and not self._contact_reward_given[i]:
                rewards[i] += cfg.reward_contact
                self._contact_reward_given[i] = True
            
            # === Curriculum 2+: Higher-level rewards (disabled in stage 1) ===
            
            if cfg.curriculum_stage >= 2:
                # Curriculum 2: Ball velocity toward +x (after contact)
                if self._racket_contact[i]:
                    ball_vel = self._ball_vel[i]
                    # Reward for positive x velocity (toward opponent's side)
                    vx_reward = torch.clamp(ball_vel[0], min=0.0, max=5.0)
                    rewards[i] += cfg.reward_vx_scale * vx_reward
                    
                    # Dense reward for predicted net clearance using ballistic
                    # height and the finite net/table width.
                    ball_pos = self._ball_pos[i]
                    if ball_vel[0] > 0.1:  # Only if moving toward net
                        # Time to reach net x-position
                        t_to_net = (NET_X - ball_pos[0]) / (ball_vel[0] + 1e-6)
                        z_at_net = (
                            ball_pos[2] + ball_vel[2] * t_to_net
                            - 0.5 * GRAVITY_MPS2 * t_to_net**2
                        )
                        y_at_net = ball_pos[1] + ball_vel[1] * t_to_net
                        clearance = z_at_net - NET_TOP_Z - BALL_RADIUS_M
                        if abs(y_at_net) > min(NET_WIDTH / 2.0 - BALL_RADIUS_M,
                                               TABLE_WIDTH / 2.0 + BALL_RADIUS_M):
                            clearance = torch.minimum(
                                clearance, torch.tensor(-BALL_RADIUS_M, device=self.device)
                            )
                        # Soft reward: positive if clearing, negative if hitting net
                        net_clear_reward = torch.tanh(clearance * 2.0)
                        rewards[i] += cfg.reward_net_clearance_scale * net_clear_reward
                
                # Net crossing reward (curriculum 2+)
                if self._ball_crossed_net[i] and not self._net_reward_given[i]:
                    rewards[i] += cfg.reward_net_cross
                    self._net_reward_given[i] = True
                
                # Target accuracy reward (curriculum 3+): continuous accuracy-based reward on first far side bounce
                if cfg.curriculum_stage >= 3 and self._far_side_bounce[i] and not self._target_reward_given[i]:
                    # Base reward for valid far side bounce
                    rewards[i] += cfg.reward_far_bounce
                    # Accuracy bonus: exp(-(error/sigma)^2)
                    if not torch.isnan(self._landing_error[i]):
                        accuracy = torch.exp(-(self._landing_error[i] / cfg.target_sigma) ** 2)
                        rewards[i] += cfg.reward_target_accuracy * accuracy
                    self._target_reward_given[i] = True
            
            # === Penalties ===
            
            # Penalty for missing ball (ball falls too far without contact)
            if self._ball_released[i] and not self._racket_contact[i]:
                t = d.time
                if t > 1.5:  # Ball should have been hit by now
                    rewards[i] += cfg.penalty_miss
            
            # Joint limit penalty
            for j, adr in enumerate(self._right_arm_qpos_adr):
                joint_pos = float(d.qpos[adr])
                # jnt_range is indexed by joint id; the cached per-arm limits already
                # are that lookup.  Indexing jnt_range by a qpos address silently
                # charges the arm against a different joint's range.
                lo, hi = self._right_arm_target_limits[j].tolist()
                violation = max(0.0, lo - joint_pos) + max(0.0, joint_pos - hi)
                rewards[i] += cfg.penalty_joint_limit * violation
            
            # Action rate penalty (smoothness)
            rewards[i] += cfg.penalty_action_rate * torch.norm(actions[i])
            if cfg.penalty_action_change != 0.0:
                rewards[i] += cfg.penalty_action_change * torch.norm(
                    actions[i] - self._prev_residual_action[i]
                )
            
            # Net contact penalty
            if self._net_contact[i]:
                rewards[i] += cfg.penalty_net_contact

        return rewards

    def _compute_terminations(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute termination conditions."""
        cfg = self.drop_serve_cfg
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        time_outs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        for i in range(self.num_envs):
            # P6+: Terminate when state machine reaches DONE (state 4)
            if self._serve_state[i] == 4:
                terminated[i] = True
                continue
            
            # P4a: Terminate on first contact (curriculum stage 1)
            if cfg.terminate_on_contact and self._racket_contact[i]:
                terminated[i] = True
                if not self._failure_reason[i]:
                    self._failure_reason[i] = "contact_achieved"
                continue
            
            # Ball hit floor
            if cfg.terminate_on_ball_floor and self._ball_pos[i, 2] < 0.01:
                terminated[i] = True
                if not self._failure_reason[i]:
                    if not self._racket_contact[i]:
                        self._failure_reason[i] = "missed_ball"
                    elif not self._ball_landed[i]:
                        self._failure_reason[i] = "landed_out_of_table"

            # Ball out of bounds
            if cfg.terminate_on_ball_out_of_bounds:
                if self._ball_pos[i, 0] > 4.0 or self._ball_pos[i, 0] < -1.0:
                    terminated[i] = True
                    if not self._failure_reason[i]:
                        self._failure_reason[i] = "landed_out_of_table"
                if abs(self._ball_pos[i, 1]) > 2.0:
                    terminated[i] = True
                    if not self._failure_reason[i]:
                        self._failure_reason[i] = "landed_out_of_table"

            # Robot fall (simplified: base height too low)
            if cfg.terminate_on_robot_fall:
                if self.data[i].qpos[2] < 0.5:
                    terminated[i] = True
                    if not self._failure_reason[i]:
                        self._failure_reason[i] = "robot_fall"

            # Timeout
            if self.episode_length_buf[i] >= self.max_episode_length:
                time_outs[i] = True
                if not self._failure_reason[i]:
                    if not self._racket_contact[i]:
                        self._failure_reason[i] = "missed_ball"
                    elif self._net_contact[i]:
                        self._failure_reason[i] = "hit_net"
                    elif not self._ball_landed[i]:
                        self._failure_reason[i] = "timeout"
                    elif not self._episode_success[i]:
                        self._failure_reason[i] = "target_miss"

        return terminated, time_outs

    def get_observations(self) -> TensorDict:
        """Return current observations."""
        return TensorDict({"policy": self._obs_buf.clone()}, batch_size=[self.num_envs])
