from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from agibot_tennis_lab.assets.robots.agibot import (
    A3_ANCHOR_BODY,
    A3_FEET_BODIES,
    A3_RIGHT_WRIST_BODIES,
    A3_TRACKED_BODIES_UPPER,
    A3_TRACKED_BODIES_UPPER_WITHOUT_RIGHT_WRIST,
    AGIBOT_A3_ACTION_SCALE,
    AGIBOT_A3_CFG,
    A3_MOUNT_OFFSET,
    A3_WRIST_BODY,
)
from agibot_tennis_lab.assets.table_tennis import make_table_tennis_table_cfg

import agibot_tennis_lab.tasks.table_tennis_fixed2move.mdp as mdp

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

RESET_VELOCITY_RANGE = {
    "x": (-0.05, 0.05),
    "y": (-0.05, 0.05),
    "z": (0.0, 0.0),
    "roll": (-0.05, 0.05),
    "pitch": (-0.05, 0.05),
    "yaw": (-0.08, 0.08),
}

PUSH_VELOCITY_RANGE = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}



# --------------------------------------------------------------------------- #
# Scene
# --------------------------------------------------------------------------- #


@configclass
class SceneCfg(InteractiveSceneCfg):
    """Scene with ground plane, table-tennis table, ball, and Agibot A3."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
        ),
    )
    robot: ArticulationCfg = AGIBOT_A3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    table = make_table_tennis_table_cfg()
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0),
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
        force_threshold=10.0,
        debug_vis=False,
    )


# --------------------------------------------------------------------------- #
# Actions
# --------------------------------------------------------------------------- #


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(  # type: ignore
        asset_name="robot",
        joint_names=[r"^(?!head_).*$"],
        scale={k: v for k, v in AGIBOT_A3_ACTION_SCALE.items() if not k.startswith("head_")},
        use_default_offset=True,
    )


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


@configclass
class CommandsCfg:
    """Motion-imitation command + racket-target command."""

    motion = mdp.MotionCommandCfg(
        asset_name="robot",
        anchor_body_name="pelvis_link",
        body_names=A3_TRACKED_BODIES_UPPER,
        motion_file=MISSING,  # type: ignore
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=True,
        pose_range={
            "x": (-0.02, 0.02), 
            "y": (-0.02, 0.02), 
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1), 
            "pitch": (-0.1, 0.1), 
            "yaw": (-0.2, 0.2),
        },
        velocity_range=RESET_VELOCITY_RANGE,
        joint_position_range=(-0.1, 0.1),
        strike_phase_per_clip=(0.38, 0.38),
        post_strike_hold_time_range=(0.0, 0.0),
        post_strike_cutoff_time_range=(-1.4, -0.9),
        post_strike_cutoff_hold_probability=0.0,
        initial_time_to_strike_range=(0.56, 0.86),
        default_pose_reset_probability=0.8,
        racket_target_command_name="racket_target",
    )
    racket_target = mdp.RacketTargetCommandCfg(
        asset_name="robot",
        motion_command_name="motion",
        debug_vis=True,
        resampling_time_range=(1.0e9, 1.0e9),
        wrist_body_name=A3_WRIST_BODY,
        mount_offset=A3_MOUNT_OFFSET,
        mount_quat=(1.0, 0.0, 0.0, 0.0),
        mount_normal_axis=1, # 取乒乓球拍的 y 轴作为法向量
        mount_normal_sign=1.0, # 用红色面（正手）击球
        strike_window_s=0.10, # 时间窗口
        strike_success_pos_thresh=0.05, # 击球位置成功阈值
        strike_success_vel_thresh=0.5, # 击球速度成功阈值
        strike_success_normal_thresh_deg=30.0, # 击球法向量成功阈值
        exact_success_decay=0.99,
        exact_success_min_count=50.0,
        # X/Y targets are relative to each environment origin; Z is absolute.
        # The curriculum samples a fixed/move mixture: in-range Y targets use
        # fixed behavior, while out-of-range targets activate movement/recovery.
        racket_pos_y_range=(-0.70, 0.70),
        fixed_racket_pos_y_range=(-0.60, 0.20),
        fixed_target_sample_ratio=0.5,
        # Per-clip X/Z target boxes. Y is split per clip by the curriculum stage range.
        racket_pos_x_ranges_per_clip=((0.30, 0.40), (0.30, 0.40)),
        racket_pos_z_ranges_per_clip=((0.90, 1.40), (0.90, 1.40)),
        # Half uniform and half symmetric edge-biased within each clip's Y range.
        racket_y_edge_sampling_ratio=0.5,
        racket_y_edge_power=1.0,
        forehand_target_y_boundary=-0.25,
        # Shared world-frame Cartesian target velocity box for both clips.
        racket_vel_x_range=(0.5, 2.2),
        racket_vel_y_range=(-0.8, 0.8),
        racket_vel_z_range=(-0.2, 1.0),
        # Per-step predictor noise. The resulting predicted target selects the active clip.
        predicted_target_pos_y_noise_max=0.04,
        predicted_target_pos_z_noise_max=0.04,
        predicted_target_vel_noise_max=0.10,
        predicted_time_to_strike_noise_max=0.10,
        predicted_target_noise_decay_power=2.0,
        # Dynamic station offsets from the sampled local target Y.
        backhand_base_y_offset=-0.2,
        forehand_base_y_offset=0.6,
        # Per-clip swing semantics.
        # clip 0 = forehand, clip 1 = backhand; the policy receives this signed identity in paired mode.
        swing_sign_per_clip=(1.0, -1.0),
        mount_normal_sign_per_clip=(1.0, -1.0),
        foot_body_names=tuple(A3_FEET_BODIES),
        contact_sensor_name="contact_forces",
        foot_contact_force_threshold=40.0,
    )


# --------------------------------------------------------------------------- #
# Observations
# --------------------------------------------------------------------------- #


@configclass
class ObservationsCfg:
    """Policy (actor) and critic observation groups."""

    @configclass
    class PolicyCfg(ObsGroup):
        # --- proprioception ---
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))  # type: ignore
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))  # type: ignore
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01), params={"asset_cfg": SceneEntityCfg("robot", joint_names=[r"^(?!head_).*$"])})  # type: ignore
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5), params={"asset_cfg": SceneEntityCfg("robot", joint_names=[r"^(?!head_).*$"])})  # type: ignore
        actions = ObsTerm(func=mdp.last_action)  # type: ignore

        # --- racket-target goals (world frame) ---
        base_forward_vector = ObsTerm(func=mdp.base_forward_vector, params={"command_name": "racket_target"}, noise=Unoise(n_min=-0.02, n_max=0.02))
        fixed_station_error_xy = ObsTerm(func=mdp.fixed_station_error_xy, params={"command_name": "racket_target"}, noise=Unoise(n_min=-0.02, n_max=0.02))
        # racket_target_pos = ObsTerm(func=mdp.racket_target_pos, params={"command_name": "racket_target"})
        # racket_target_vel_w = ObsTerm(func=mdp.racket_target_vel_w, params={"command_name": "racket_target"})
        # time_to_strike = ObsTerm(func=mdp.time_to_strike, params={"command_name": "racket_target"})

        # Cached per-step predicted target: it drives clip switching and policy observations.
        racket_target_pos = ObsTerm(func=mdp.racket_target_pos_predicted, params={"command_name": "racket_target"})
        racket_target_vel_w = ObsTerm(func=mdp.racket_target_vel_w_predicted, params={"command_name": "racket_target"})
        time_to_strike = ObsTerm(func=mdp.time_to_strike_predicted, params={"command_name": "racket_target"})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        # --- clean actor prefix ---
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)  # type: ignore
        projected_gravity = ObsTerm(func=mdp.projected_gravity)  # type: ignore
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[r"^(?!head_).*$"])})  # type: ignore
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[r"^(?!head_).*$"])})  # type: ignore
        actions = ObsTerm(func=mdp.last_action)  # type: ignore
        base_forward_vector = ObsTerm(func=mdp.base_forward_vector, params={"command_name": "racket_target"})
        fixed_station_error_xy = ObsTerm(func=mdp.fixed_station_error_xy, params={"command_name": "racket_target"})
        racket_target_pos = ObsTerm(func=mdp.racket_target_pos, params={"command_name": "racket_target"})
        racket_target_vel_w = ObsTerm(func=mdp.racket_target_vel_w, params={"command_name": "racket_target"})
        time_to_strike = ObsTerm(func=mdp.time_to_strike, params={"command_name": "racket_target"})

        # --- privileged suffix ---
        motion_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})  # type: ignore
        robot_body_pos_b = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion"})
        robot_body_quat_b = ObsTerm(func=mdp.robot_body_quat_b, params={"command_name": "motion"})
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)  # type: ignore
        racket_pos_b = ObsTerm(func=mdp.racket_pos_b, params={"command_name": "racket_target"})
        racket_lin_vel_w = ObsTerm(func=mdp.racket_lin_vel_w, params={"command_name": "racket_target"})
        episode_time_left = ObsTerm(func=mdp.episode_time_left)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


# --------------------------------------------------------------------------- #
# Rewards
# --------------------------------------------------------------------------- #


@configclass
class RewardsCfg:
    """Imitation (ri) + goal (rg) + regularization (rr)."""

    # ---- ri: motion imitation (dense, full-episode) ----
    motion_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={
            "command_name": "motion",
            "std": 0.3,
            "body_names": A3_TRACKED_BODIES_UPPER_WITHOUT_RIGHT_WRIST,
        },
    )
    motion_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={
            "command_name": "motion",
            "std": 0.4,
            "body_names": A3_TRACKED_BODIES_UPPER_WITHOUT_RIGHT_WRIST,
        },
    )
    right_wrist_pos = RewTerm(
        func=mdp.phase_scaled_motion_relative_body_position_error_exp,
        weight=1.0,
        params={
            "command_name": "motion",
            "timing_command_name": "racket_target",
            "std": 0.3,
            "body_names": A3_RIGHT_WRIST_BODIES,
            "strike_window_s": 0.1,
            "inside_scale": 0.1,
            "outside_scale": 1.0,
        },
    )
    right_wrist_ori = RewTerm(
        func=mdp.phase_scaled_motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={
            "command_name": "motion",
            "timing_command_name": "racket_target",
            "std": 0.4,
            "body_names": A3_RIGHT_WRIST_BODIES,
            "strike_window_s": 0.1,
            "inside_scale": 0.1,
            "outside_scale": 1.0,
        },
    )

    # ---- rg: racket / base goal tracking (gated by strike window) ----
    racket_position = RewTerm(
        func=mdp.racket_position_tracking_exp_by_mode,
        weight=5.0,
        params={"command_name": "racket_target", "fixed_std": 0.08, "move_std": 0.10, "time_window": 0.05},
    )
    racket_velocity = RewTerm(
        func=mdp.racket_velocity_tracking_exp,  # type: ignore
        weight=2.0,
        params={"command_name": "racket_target", "std": 0.5, "time_window": 0.10},
    )
    racket_normal = RewTerm(
        func=mdp.racket_normal_tracking_exp,  # type: ignore
        weight=1.0,
        params={"command_name": "racket_target", "std": 0.5, "time_window": 0.10},
    )
    racket_strike_success_bonus = RewTerm(
        func=mdp.racket_strike_success_bonus,
        weight=10.0,
        params={"command_name": "racket_target"},
    )

    # ---- rr: regularization ----
    base_yaw_alignment = RewTerm(
        func=mdp.base_yaw_alignment,
        weight=0.5,
        params={"command_name": "racket_target", "std": 0.5, "time_window": 0.1},
    )
    fixed_follow_through_recovery = RewTerm(
        func=mdp.fixed_follow_through_recovery,
        weight=1.0,
        params={
            "command_name": "racket_target",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=A3_FEET_BODIES, preserve_order=True),
            "std": 0.3,
            "station_std": 0.1,
            "contact_force_threshold": 100.0,
        },
    )
    move_station_recentering = RewTerm(
        func=mdp.move_station_recentering_exp,
        weight=2.0,
        params={"command_name": "racket_target", "std": 0.1},
    )
    upright = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)  # type: ignore
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1e-1)  # type: ignore
    # joint_torques = RewTerm(func=mdp.joint_torques_l2, weight=-1e-5)  # type: ignore
    # joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)  # type: ignore
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,  # type: ignore
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )

    # --- feet upright: keep each source task's contact threshold by mode ---
    fixed_feet_upright_when_in_contact = RewTerm(
        func=mdp.fixed_feet_upright_when_in_contact_exp,
        weight=0.5,
        params={
            "command_name": "racket_target",
            "asset_cfg": SceneEntityCfg("robot", body_names=A3_FEET_BODIES, preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=A3_FEET_BODIES, preserve_order=True),
            "std": 0.4,
            "contact_force_threshold": 100.0,
        },
    )
    move_feet_upright_when_in_contact = RewTerm(
        func=mdp.move_feet_upright_when_in_contact_exp,
        weight=0.5,
        params={
            "command_name": "racket_target",
            "asset_cfg": SceneEntityCfg("robot", body_names=A3_FEET_BODIES, preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=A3_FEET_BODIES, preserve_order=True),
            "std": 0.4,
            "contact_force_threshold": 180.0,
        },
    )

    # ---- joint deviation: prevent internal foot rotation ----
    joint_deviation_hip_yaw = RewTerm(
        func=mdp.joint_deviation_l1,  # type: ignore
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint"])},
    )

    # ---- knee band: keep knees in desired flexion range ----
    knee_band = RewTerm(
        func=mdp.knee_joint_position_band_penalty,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_knee_joint"]),
            "min_position": 0.4,
            "max_position": 0.5,
        },
    )

    # ---- feet stance width: retain each source task's penalty scale by mode ----
    fixed_feet_stance_width = RewTerm(
        func=mdp.fixed_feet_lateral_stance_width_penalty,
        weight=-3.0,
        params={
            "command_name": "racket_target",
            "asset_cfg": SceneEntityCfg("robot", body_names=A3_FEET_BODIES),
            "min_width": 0.45,
            "max_width": 0.50,
        },
    )
    move_feet_stance_width = RewTerm(
        func=mdp.move_feet_lateral_stance_width_penalty,
        weight=-2.0,
        params={
            "command_name": "racket_target",
            "asset_cfg": SceneEntityCfg("robot", body_names=A3_FEET_BODIES),
            "min_width": 0.45,
            "max_width": 0.50,
        },
    )

# --------------------------------------------------------------------------- #
# Curriculum
# --------------------------------------------------------------------------- #


@configclass
class CurriculumCfg:
    target_y = CurrTerm(
        func=mdp.FixedToMoveTargetYCurriculum,
        params={
            "command_name": "racket_target",
            "target_y_stages": (
                (-0.625, 0.450),
                (-0.650, 0.500),
                (-0.675, 0.600),
                (-0.700, 0.700),
            ),
            "fixed_target_sample_ratio": 0.5,
            "promotion_success_rates": (0.62, 0.60, 0.58),
            "evaluation_interval_steps": 25_000,
            "min_move_exact_strike_count": 2_000.0,
            "required_consecutive_passing_evaluations": 2,
        },
    )


# --------------------------------------------------------------------------- #
# Terminations
# --------------------------------------------------------------------------- #


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)  # type: ignore
    base_tilted = DoneTerm(func=mdp.base_tilted, params={"threshold": 0.8})
    base_too_low = DoneTerm(func=mdp.base_too_low, params={"min_height": 0.5})


# --------------------------------------------------------------------------- #
# Domain randomization
# --------------------------------------------------------------------------- #


@configclass
class EventCfg:
    # --- startup: per-environment randomisation ---
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,  # type: ignore
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
        },
    )
    add_joint_default_pos = EventTerm(
        func=mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[r"^(?!head_).*$"]),
            "pos_distribution_params": (-0.01, 0.01),
            "operation": "add",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=A3_ANCHOR_BODY),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )
    # link mass randomization
    randomize_link_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,  # type: ignore
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.90, 1.10),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )
    
    # --- reset: applied each episode ---
    # randomize_pd_gains = EventTerm(
    #     func=mdp.randomize_actuator_gains,  # type: ignore
    #     mode="reset",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
    #         "stiffness_distribution_params": (0.8, 1.2),
    #         "damping_distribution_params": (0.8, 1.2),
    #         "operation": "scale",
    #         "distribution": "log_uniform",
    #     },
    # )
    
    # --- interval: periodic pushes during training ---
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,  # type: ignore
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={"velocity_range": RESET_VELOCITY_RANGE},
    )


# --------------------------------------------------------------------------- #
# Environment configuration
# --------------------------------------------------------------------------- #


@configclass
class AgibotA3EnvCfg(ManagerBasedRLEnvCfg):
    """Complete table-tennis environment for the Agibot A3 robot.

    Composes a flat ground scene, the A3-31dof articulation with racket, and a
    set of MDP terms that combine motion imitation with racket-target tracking.
    Use with ``Agibot-A3-31dof-TableTennis-Racket-Fixed2Move`` Gym ID.
    """

    # --- subsystems ---
    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=4.0)
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Set simulation parameters, viewer, and robot initial pose."""
        # --- simulation ---
        self.decimation = 4
        self.episode_length_s = 10.0 # 10.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        # --- viewer ---
        self.viewer.eye = (3.2, 2.5, 2.0)
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
