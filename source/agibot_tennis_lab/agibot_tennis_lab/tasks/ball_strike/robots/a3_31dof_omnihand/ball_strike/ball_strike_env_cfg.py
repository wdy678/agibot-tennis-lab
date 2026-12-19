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
from agibot_tennis_lab.assets.table_tennis import make_table_tennis_table_cfg
import agibot_tennis_lab.tasks.ball_strike.mdp as mdp


RIGHT_ARM_JOINT_NAMES = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
BALANCE_JOINT_NAMES = [
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]

_ROBOT_CFG = AGIBOT_A3_OMNIHAND_CFG.copy()
_ROBOT_CFG.spawn.fix_base = False
# Use a verified forehand preparation pose from the existing motion clip.
_ROBOT_CFG.init_state.joint_pos.update(
    # The motion clip was recorded against an older shoulder-roll limit.  The
    # current OmniHand URDF caps this joint at 0.087 rad, so retain margin for
    # reset jitter and policy exploration.
    dict(zip(RIGHT_ARM_JOINT_NAMES, (0.1990, 0.0750, -0.3592, -0.3074, 0.0, 0.2316, -0.2587)))
)
_ROBOT_CFG.init_state.joint_pos.update(
    {
        "left_shoulder_pitch_joint": 0.235516,
        "left_shoulder_roll_joint": -0.044014,
        "left_shoulder_yaw_joint": 0.244366,
        "left_elbow_joint": -0.585528,
        "left_wrist_roll_joint": -1.664772,
        "left_wrist_pitch_joint": 0.210081,
        "left_wrist_yaw_joint": 0.355242,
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
    }
)
# Right-arm tracking must be stiff enough to create paddle speed while the
# remaining implicit actuators hold the standing pose.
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
    table = make_table_tennis_table_cfg()
    ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=0.020,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
                max_depenetration_velocity=5.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.0027),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.25, dynamic_friction=0.20, restitution=0.88
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.48, 0.08)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.40, 0.08, 1.42)),
    )
    ball_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Ball", update_period=0.0, history_length=4)
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.85, 0.85, 0.85), intensity=2200.0),
    )


@configclass
class ActionsCfg:
    right_arm = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=RIGHT_ARM_JOINT_NAMES,
        scale={
            "right_shoulder_(pitch|yaw)_joint": 0.75,
            "right_shoulder_roll_joint": 1.20,
            "right_elbow_joint": 0.75,
            "right_wrist_.*": 0.65,
        },
        use_default_offset=True,
        preserve_order=True,
    )
    balance = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=BALANCE_JOINT_NAMES,
        scale={
            "waist_yaw_joint": 0.10,
            "waist_(roll|pitch)_joint": 0.16,
            ".*_hip_pitch_joint": 0.28,
            ".*_hip_roll_joint": 0.22,
            ".*_hip_yaw_joint": 0.12,
            ".*_knee_joint": 0.22,
            ".*_ankle_pitch_joint": 0.28,
            ".*_ankle_roll_joint": 0.22,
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
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=RIGHT_ARM_JOINT_NAMES, preserve_order=True)},
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, scale=0.1,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=RIGHT_ARM_JOINT_NAMES, preserve_order=True)},
        )
        balance_joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=BALANCE_JOINT_NAMES, preserve_order=True)},
        )
        balance_joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, scale=0.1,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=BALANCE_JOINT_NAMES, preserve_order=True)},
        )
        ball_pos_relative_racket = ObsTerm(func=mdp.ball_pos_relative_racket)
        ball_vel_relative_racket = ObsTerm(func=mdp.ball_lin_vel_relative_racket, scale=0.2)
        racket_normal = ObsTerm(func=mdp.racket_normal_w)
        phase = ObsTerm(func=mdp.strike_phase)
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    racket_to_ball = RewTerm(func=mdp.racket_to_ball_reward, weight=8.0, params={"std": 0.16})
    racket_normal = RewTerm(func=mdp.racket_normal_forward_reward, weight=4.0, params={"std": 0.35})
    closing_velocity = RewTerm(
        func=mdp.closing_velocity_reward, weight=6.0, params={"target": 2.2, "std": 1.0}
    )
    valid_contact = RewTerm(func=mdp.valid_contact_reward, weight=100.0)
    outgoing_direction = RewTerm(func=mdp.outgoing_direction_reward, weight=30.0)
    outgoing_speed = RewTerm(
        func=mdp.outgoing_speed_reward, weight=15.0, params={"target": 3.2, "std": 0.9}
    )
    target_success = RewTerm(func=mdp.target_success_reward, weight=200.0)
    failed = RewTerm(func=mdp.failed_strike, weight=-80.0)
    standing_upright = RewTerm(func=mdp.standing_upright_reward, weight=4.0, params={"std": 0.18})
    standing_height = RewTerm(func=mdp.standing_height_reward, weight=3.0, params={"std": 0.06})
    base_motion = RewTerm(func=mdp.base_motion_penalty, weight=-0.50)
    # bad_orientation terminates at 0.50 rad (~28.6 deg). Start penalizing at
    # sin(tilt)=0.35 (~20.5 deg), otherwise the failure reward arrives too late.
    stability_failure = RewTerm(
        func=mdp.stability_failure, weight=-25.0, params={"min_height": 0.85, "max_tilt": 0.35}
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.04)
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits, weight=-8.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=RIGHT_ARM_JOINT_NAMES + BALANCE_JOINT_NAMES
            )
        },
    )
    joint_velocity = RewTerm(
        func=mdp.joint_vel_l2, weight=-0.0002,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=RIGHT_ARM_JOINT_NAMES + BALANCE_JOINT_NAMES
            )
        },
    )


@configclass
class TerminationsCfg:
    trial_complete = DoneTerm(func=mdp.update_strike_trial)
    fallen = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.50})
    too_low = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.85})
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class EventCfg:
    reset_root = EventTerm(
        func=mdp.reset_root_state_uniform, mode="reset",
        params={
            "pose_range": {"roll": (-0.005, 0.005), "pitch": (-0.005, 0.005)},
            "velocity_range": {key: (-0.01, 0.01) for key in ("x", "y", "z", "roll", "pitch", "yaw")},
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    reset_robot = EventTerm(
        func=mdp.reset_joints_by_offset, mode="reset",
        params={
            "position_range": (-0.005, 0.005),
            "velocity_range": (-0.01, 0.01),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    reset_ball = EventTerm(
        func=mdp.reset_ball_for_scripted_toss, mode="reset",
        params={"ball_cfg": SceneEntityCfg("ball")},
    )


@configclass
class AgibotBallStrikeEnvCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=1024, env_spacing=4.0)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    commands = None
    curriculum = None

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 5.0
        self.sim.dt = 0.0025
        self.sim.render_interval = self.decimation
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.viewer.eye = (3.5, 2.8, 2.2)
        self.viewer.lookat = (1.5, 0.0, 0.8)
        self.viewer.origin_type = "world"


@configclass
class StandBalanceRewardsCfg:
    standing_upright = RewTerm(func=mdp.standing_upright_reward, weight=8.0, params={"std": 0.14})
    standing_height = RewTerm(func=mdp.standing_height_reward, weight=4.0, params={"std": 0.05})
    base_motion = RewTerm(func=mdp.base_motion_penalty, weight=-1.0)
    stability_failure = RewTerm(
        func=mdp.stability_failure, weight=-25.0, params={"min_height": 0.85, "max_tilt": 0.35}
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-8.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=RIGHT_ARM_JOINT_NAMES + BALANCE_JOINT_NAMES)},
    )
    joint_velocity = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.0002,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=RIGHT_ARM_JOINT_NAMES + BALANCE_JOINT_NAMES)},
    )


@configclass
class StandBalanceTerminationsCfg:
    fallen = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.50})
    too_low = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.85})
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class StandBalanceActionsCfg:
    balance = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=BALANCE_JOINT_NAMES,
        scale={
            "waist_yaw_joint": 0.10,
            "waist_(roll|pitch)_joint": 0.16,
            ".*_hip_pitch_joint": 0.28,
            ".*_hip_roll_joint": 0.22,
            ".*_hip_yaw_joint": 0.12,
            ".*_knee_joint": 0.22,
            ".*_ankle_pitch_joint": 0.28,
            ".*_ankle_roll_joint": 0.22,
        },
        use_default_offset=True,
        preserve_order=True,
    )


@configclass
class AgibotStandBalanceEnvCfg(AgibotBallStrikeEnvCfg):
    """Five-second balance stage with both arms fixed in the actual ready pose."""

    # Only the 15 balance joints are policy-controlled. Both arm targets are
    # written as scripted position targets, avoiding seven dead PPO outputs.
    actions: StandBalanceActionsCfg = StandBalanceActionsCfg()
    rewards: StandBalanceRewardsCfg = StandBalanceRewardsCfg()
    terminations: StandBalanceTerminationsCfg = StandBalanceTerminationsCfg()
    stand_balance_only: bool = True


_STAND_NEUTRAL_ROBOT_CFG = _ROBOT_CFG.copy()
_STAND_NEUTRAL_ROBOT_CFG.init_state.joint_pos.update(
    {
        "left_shoulder_pitch_joint": 0.30,
        "left_shoulder_roll_joint": 0.15,
        "left_shoulder_yaw_joint": 0.0,
        "left_elbow_joint": 0.48,
        "left_wrist_roll_joint": 0.21,
        "left_wrist_pitch_joint": -0.65,
        "left_wrist_yaw_joint": 0.13,
        "right_shoulder_pitch_joint": 0.30,
        "right_shoulder_roll_joint": 0.075,
        "right_shoulder_yaw_joint": 0.0,
        "right_elbow_joint": 0.48,
        "right_wrist_roll_joint": 0.21,
        "right_wrist_pitch_joint": -0.65,
        "right_wrist_yaw_joint": -0.13,
    }
)


@configclass
class StandNeutralSceneCfg(SceneCfg):
    robot: ArticulationCfg = _STAND_NEUTRAL_ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class AgibotStandNeutralEnvCfg(AgibotStandBalanceEnvCfg):
    """Deterministic no-ball diagnostic with both arms near the torso."""

    scene: StandNeutralSceneCfg = StandNeutralSceneCfg(num_envs=1024, env_spacing=4.0)
    stand_balance_use_default_arms: bool = True
    stand_balance_hold_ball: bool = False

    def __post_init__(self):
        super().__post_init__()
        # Baseline measurements must not be blurred by reset randomization.
        self.events.reset_root.params["pose_range"] = {}
        self.events.reset_root.params["velocity_range"] = {}
        self.events.reset_robot.params["position_range"] = (0.0, 0.0)
        self.events.reset_robot.params["velocity_range"] = (0.0, 0.0)
