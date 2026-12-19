from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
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

from agibot_tennis_lab.assets.robots.agibot import AGIBOT_A3_OMNIHAND_CFG, OMNIHAND_ACTIVE_JOINT_NAMES
import agibot_tennis_lab.tasks.ball_release.mdp as mdp


_CUPPED_HAND = {
    "L_thumb_roll_joint": -0.45,
    "L_thumb_abad_joint": 0.75,
    "L_thumb_mcp_joint": -0.35,
    "L_index_abad_joint": 0.05,
    "L_index_pip_joint": 0.25,
    "L_middle_pip_joint": 0.25,
    "L_ring_abad_joint": -0.05,
    "L_ring_pip_joint": 0.25,
    "L_pinky_abad_joint": -0.05,
    "L_pinky_pip_joint": 0.25,
    "L_thumb_pip_joint": -0.4655,
    "L_thumb_dip_joint": -0.4550,
    "L_index_dip_joint": 0.27425,
    "L_middle_dip_joint": 0.27425,
    "L_ring_dip_joint": 0.27425,
    "L_pinky_dip_joint": 0.27425,
}

_TOSS_READY_POSE = {
    # Symmetric upright lower body.  The left palm starts beside the waist at
    # approximately world (0.22, 0.26, 1.16) m.  URDF local +X is the palm-face
    # normal, and the IK solution below points it nearly straight upward.
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "head_yaw_joint": 0.0,
    "head_pitch_joint": 0.0,
    "left_shoulder_pitch_joint": 0.235516,
    "left_shoulder_roll_joint": -0.044014,
    "left_shoulder_yaw_joint": 0.244366,
    "left_elbow_joint": -0.585528,
    "left_wrist_roll_joint": -1.664772,
    "left_wrist_pitch_joint": 0.210081,
    "left_wrist_yaw_joint": 0.355242,
}

_BALANCE_JOINT_NAMES = [
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]
_LEFT_ARM_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]
_TOSS_JOINT_NAMES = _BALANCE_JOINT_NAMES + _LEFT_ARM_JOINT_NAMES + OMNIHAND_ACTIVE_JOINT_NAMES

_ROBOT_CFG = AGIBOT_A3_OMNIHAND_CFG.copy()
_ROBOT_CFG.spawn.fix_base = False
_ROBOT_CFG.init_state.joint_pos.update(_CUPPED_HAND)
_ROBOT_CFG.init_state.joint_pos.update(_TOSS_READY_POSE)
# The generic robot gains allow the outstretched arm to sag during the first
# few physics frames.  A toss starts from a stationary palm, so use the same
# joint limits with firmer, better-damped arm servos for this task only.
_ROBOT_CFG.actuators["arms"].stiffness = {
    ".*_shoulder_pitch_joint": 80.0,
    ".*_shoulder_roll_joint": 80.0,
    ".*_shoulder_yaw_joint": 60.0,
    ".*_elbow_joint": 60.0,
    ".*_wrist_roll_joint": 40.0,
    ".*_wrist_pitch_joint": 35.0,
    ".*_wrist_yaw_joint": 35.0,
}
_ROBOT_CFG.actuators["arms"].damping = {
    ".*_shoulder_pitch_joint": 6.0,
    ".*_shoulder_roll_joint": 6.0,
    ".*_shoulder_yaw_joint": 4.0,
    ".*_elbow_joint": 4.0,
    ".*_wrist_roll_joint": 3.0,
    ".*_wrist_pitch_joint": 3.0,
    ".*_wrist_yaw_joint": 3.0,
}


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.9, dynamic_friction=0.8),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.48, 0.50)),
    )
    robot: ArticulationCfg = _ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=0.020,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=2,
                max_depenetration_velocity=2.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.0027),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.7,
                dynamic_friction=0.6,
                # The ball should rest in the palm without solver-induced
                # bouncing; launch energy must come from the arm motion.
                restitution=0.05,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.48, 0.08)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.3)),
    )
    ball_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Ball", update_period=0.0, history_length=4)
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.85, 0.85, 0.85), intensity=2200.0),
    )


@configclass
class ActionsCfg:
    toss = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=_TOSS_JOINT_NAMES,
        scale={
            "waist_.*": 0.10,
            ".*_hip_.*": 0.10,
            ".*_knee_joint": 0.15,
            ".*_ankle_.*": 0.10,
            "left_shoulder_.*": 0.70,
            "left_elbow_joint": 0.70,
            "left_wrist_.*": 0.70,
            "L_.*": 0.50,
        },
        use_default_offset=True,
        preserve_order=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, scale=0.5)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        base_height = ObsTerm(func=mdp.base_pos_z)
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=_TOSS_JOINT_NAMES, preserve_order=True)},
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            scale=0.1,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=_TOSS_JOINT_NAMES, preserve_order=True)},
        )
        ball_pos_in_palm = ObsTerm(
            func=mdp.ball_relative_pos,
            params={"robot_cfg": SceneEntityCfg("robot", body_names="L_palm"), "ball_cfg": SceneEntityCfg("ball")},
        )
        ball_vel_in_palm = ObsTerm(
            func=mdp.ball_relative_lin_vel,
            scale=0.2,
            params={"robot_cfg": SceneEntityCfg("robot", body_names="L_palm"), "ball_cfg": SceneEntityCfg("ball")},
        )
        release_phase = ObsTerm(func=mdp.release_phase)
        ball_contact = ObsTerm(func=mdp.ball_contact_force, scale=10.0, clip=(0.0, 10.0))
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    stable_hold = RewTerm(
        func=mdp.hold_position_reward,
        weight=3.0,
        params={"robot_cfg": SceneEntityCfg("robot", body_names="L_palm"), "ball_cfg": SceneEntityCfg("ball"), "pos_std": 0.035},
    )
    hold_velocity = RewTerm(
        func=mdp.hold_velocity_penalty,
        weight=-0.10,
        params={"robot_cfg": SceneEntityCfg("robot", body_names="L_palm"), "ball_cfg": SceneEntityCfg("ball"), "vel_std": 0.15},
    )
    open_hand = RewTerm(
        func=mdp.open_hand_reward,
        weight=1.0,
        params={"robot_cfg": SceneEntityCfg("robot", joint_names=OMNIHAND_ACTIVE_JOINT_NAMES, preserve_order=True)},
    )
    upward_velocity = RewTerm(func=mdp.upward_velocity_reward, weight=8.0)
    lift_progress = RewTerm(func=mdp.lift_progress_reward, weight=8.0)
    palm_up = RewTerm(func=mdp.palm_up_reward, weight=3.0)
    toss_height = RewTerm(func=mdp.toss_height_reward, weight=12.0)
    toss_straight = RewTerm(func=mdp.toss_straight_reward, weight=15.0)
    toss_quality = RewTerm(func=mdp.release_vertical_reward, weight=20.0)
    toss_success = RewTerm(func=mdp.release_success, weight=500.0)
    failed_trial = RewTerm(func=mdp.failed_trial, weight=-300.0)
    upright = RewTerm(func=mdp.upright_reward, weight=3.0)
    root_height = RewTerm(func=mdp.root_height_reward, weight=2.0)
    fall = RewTerm(func=mdp.fall_penalty, weight=-500.0, params={"min_height": 0.85, "max_tilt": 0.45})
    base_motion = RewTerm(func=mdp.base_motion_penalty, weight=-0.25)
    lower_body_posture = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.3,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_BALANCE_JOINT_NAMES)},
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    # Settle phase: the episode continues after the trial is decided, and the
    # toss-phase terms all switch off there.  Without these the policy has no
    # reason to recover, and it tips over ~1.1 s after the launch.
    settle_posture = RewTerm(
        func=mdp.settle_posture_reward,
        weight=6.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_BALANCE_JOINT_NAMES)},
    )
    settle_arm_return = RewTerm(
        func=mdp.settle_arm_return_reward,
        weight=2.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEFT_ARM_JOINT_NAMES)},
    )
    settle_base_velocity = RewTerm(func=mdp.settle_base_velocity_penalty, weight=-0.5)
    # Active for the whole episode, not just the settle phase: the waist is
    # driven onto its stop at t~0.3 s, while the ball is still being launched.
    # Keeping the toss off the stop is what makes recovery possible at all.
    waist_limit_margin = RewTerm(
        func=mdp.joint_limit_margin_penalty,
        weight=-10.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=["waist_pitch_joint", "waist_roll_joint"]
            ),
            "margin": 0.12,
        },
    )
    controlled_joint_velocity = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.0002,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_TOSS_JOINT_NAMES)},
    )


@configclass
class TerminationsCfg:
    trial_complete = DoneTerm(func=mdp.update_release_trial)
    fallen = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.45})
    too_low = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.85})
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class EventCfg:
    reset_root = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"roll": (-0.01, 0.01), "pitch": (-0.01, 0.01)},
            "velocity_range": {
                "x": (-0.02, 0.02),
                "y": (-0.02, 0.02),
                "z": (-0.02, 0.02),
                "roll": (-0.02, 0.02),
                "pitch": (-0.02, 0.02),
                "yaw": (-0.02, 0.02),
            },
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    reset_robot = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.0075, 0.0075),
            "velocity_range": (-0.015, 0.015),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    reset_ball = EventTerm(
        func=mdp.reset_ball_in_hand,
        mode="reset",
        params={
            "robot_cfg": SceneEntityCfg("robot", body_names="L_palm"),
            "ball_cfg": SceneEntityCfg("ball"),
            "position_jitter": 0.001,
        },
    )


@configclass
class AgibotBallReleaseEnvCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=1024, env_spacing=2.0)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    commands = None
    curriculum = None

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = mdp.HOLD_TIME_S + mdp.TOSS_WINDOW_S + mdp.POST_TOSS_SETTLE_S
        self.sim.dt = 0.0025
        self.sim.render_interval = self.decimation
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.viewer.eye = (1.8, 1.8, 1.35)
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
