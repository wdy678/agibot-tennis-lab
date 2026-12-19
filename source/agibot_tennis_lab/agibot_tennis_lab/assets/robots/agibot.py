"""Agibot (Zhiyuan) Expedition A3 — ping-pong configuration.

This file is written against the tracked Agibot A3 ping-pong asset under
``../a3_31dof_rev_1_0_bundle/`` (sibling of the repo root).
Names, link inertials (urdf mass.txt), effort/velocity limits (joints.txt), and the
standing pose follow the provided model materials. The PD control gains
(Kp/Kd = stiffness/damping) and armature values are starter reference values
for the public A3 Isaac smoke path. The 2-DOF neck is modeled and included in
the 31-DOF A3 starter policy view.

Nothing here touches the filesystem at import time: ``ArticulationCfg`` only stores the asset
path string, so the A3 task registers and imports fine *without* the asset present. The path is
only resolved when an environment is actually instantiated for training.

A3 active DOF (31, excluding hands): waist yaw/roll/pitch (3), neck yaw/pitch (2),
each arm 7 (shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw), each leg 6
(hip pitch/roll/yaw, knee, ankle pitch/roll). The right arm holds the paddle.
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg


AGIBOT_A3_URDF_PATH = "/data/wdy/Projects/A3P-P1-32dof-0807-OP3-pingpang/urdf/model.urdf"
AGIBOT_A3_OMNIHAND_URDF_PATH = (
    "/data/wdy/Projects/robot_assets/a3_31dof_omnihand_left_training/"
    "a3_31dof_omnihand_left_training.urdf"
)


A3_ROOT_BODY = "pelvis_link"
A3_ANCHOR_BODY = "torso_Link"

A3_TRACKED_BODIES = [
    "pelvis_link",
    "left_hip_roll_Link",
    "left_knee_Link",
    "left_ankle_roll_Link",
    "right_hip_roll_Link",
    "right_knee_Link",
    "right_ankle_roll_Link",
    "torso_Link",
    "left_shoulder_roll_Link",
    "left_elbow_Link",
    "left_wrist_yaw_Link",
    "right_shoulder_roll_Link",
    "right_elbow_Link",
    "right_wrist_yaw_Link",
]

A3_TRACKED_BODIES_UPPER = [
    "pelvis_link",
    "waist_yaw_Link",
    "waist_roll_Link",
    "torso_Link",
    "left_shoulder_pitch_Link",
    "left_shoulder_roll_Link",
    "left_shoulder_yaw_Link",
    "left_elbow_Link",
    "left_wrist_roll_Link",
    "left_wrist_pitch_Link",
    "left_wrist_yaw_Link",
    "right_shoulder_pitch_Link",
    "right_shoulder_roll_Link",
    "right_shoulder_yaw_Link",
    "right_elbow_Link",
    "right_wrist_roll_Link",
    "right_wrist_pitch_Link",
    "right_wrist_yaw_Link",
]

A3_RIGHT_WRIST_BODIES = [
    "right_wrist_roll_Link",
    "right_wrist_pitch_Link",
    "right_wrist_yaw_Link",
]
A3_TRACKED_BODIES_UPPER_WITHOUT_RIGHT_WRIST = [
    body_name for body_name in A3_TRACKED_BODIES_UPPER if body_name not in A3_RIGHT_WRIST_BODIES
]

A3_FEET_BODIES = ["left_ankle_roll_Link", "right_ankle_roll_Link"]
A3_HAND_BODIES = ["left_wrist_yaw_Link", "right_wrist_yaw_Link"]


AGIBOT_A3_JOINT_NAMES = [
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "head_yaw_joint",
    "head_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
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

AGIBOT_A3_POLICY_JOINT_NAMES = [name for name in AGIBOT_A3_JOINT_NAMES if not name.startswith("head_")]

OMNIHAND_ACTIVE_JOINT_NAMES = [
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
]

OMNIHAND_MIMIC_JOINT_NAMES = [
    "L_thumb_pip_joint",
    "L_thumb_dip_joint",
    "L_index_dip_joint",
    "L_middle_dip_joint",
    "L_ring_dip_joint",
    "L_pinky_dip_joint",
]


A3_WRIST_BODY = "right_wrist_yaw_Link"          # last actuated link of the paddle arm
A3_RACKET_BODY = "pingpang_red_Link"            # racket-center body (coincident with pingbang_ball_Link)
A3_MOUNT_OFFSET = (0.210211399202899, 0.0320784994676765, 0.0320358706296689)


##
# Effort/velocity limits come from joints.txt. PD gains (stiffness=Kp),
# damping=Kd, and armature values follow the A3 training reference values.
# Joint defaults and residual action scale follow the shared action adapter.
##
AGIBOT_A3_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        replace_cylinders_with_capsules=True,
        asset_path=AGIBOT_A3_URDF_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            # Self-collision is OFF
            enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.06839),
        joint_pos={
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,
            "head_yaw_joint": 0.0,
            "head_pitch_joint": 0.0,
            "left_shoulder_pitch_joint": 0.30, # 0.20,
            "left_shoulder_roll_joint": 0.25, # 0.15,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 0.48, # 0.30,
            "left_wrist_roll_joint": 0.21, # 0.0,
            "left_wrist_pitch_joint": -0.65, # 0.0,
            "left_wrist_yaw_joint": 0.13, # 0.0,
            "right_shoulder_pitch_joint": 0.30, # 0.20,
            "right_shoulder_roll_joint": -0.25, # -0.15,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": 0.48, # 0.30,
            "right_wrist_roll_joint": 0.21, # 0.0,
            "right_wrist_pitch_joint": -0.65, # 0.0,
            "right_wrist_yaw_joint": -0.13, # 0.0,
            "left_hip_pitch_joint": -0.131, # -0.15,
            "left_hip_roll_joint": 0.0056, # 0.0,
            "left_hip_yaw_joint": -0.0348, # 0.0,
            "left_knee_joint": 0.247, # 0.30,
            "left_ankle_pitch_joint": -0.12, # -0.15,
            "left_ankle_roll_joint": -0.0078, # 0.0,
            "right_hip_pitch_joint": -0.131, # -0.15,
            "right_hip_roll_joint": -0.0056, # 0.0,
            "right_hip_yaw_joint": 0.0348, # 0.0,
            "right_knee_joint": 0.247, # 0.30,
            "right_ankle_pitch_joint": -0.12, # -0.15,
            "right_ankle_roll_joint": 0.0078, # 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_yaw_joint", ".*_hip_roll_joint", ".*_hip_pitch_joint", ".*_knee_joint"],
            effort_limit_sim={
                ".*_hip_yaw_joint": 220.0,
                ".*_hip_roll_joint": 220.0,
                ".*_hip_pitch_joint": 220.0,
                ".*_knee_joint": 320.0,
            },
            velocity_limit_sim={
                ".*_hip_yaw_joint": 12.0,
                ".*_hip_roll_joint": 12.0,
                ".*_hip_pitch_joint": 12.0,
                ".*_knee_joint": 14.6,
            },
            stiffness={  # a3.py / deploy a3_kps
                ".*_hip_yaw_joint": 80.0,
                ".*_hip_roll_joint": 120.0,
                ".*_hip_pitch_joint": 80.0,
                ".*_knee_joint": 250.0,
            },
            damping={  # a3.py / deploy a3_kds
                ".*_hip_yaw_joint": 3.0,
                ".*_hip_roll_joint": 4.0,
                ".*_hip_pitch_joint": 3.0,
                ".*_knee_joint": 8.0,
            },
            armature={  # A3 starter armature reference values
                ".*_hip_yaw_joint": 0.06646569891,
                ".*_hip_roll_joint": 0.06646569891,
                ".*_hip_pitch_joint": 0.06646569891,
                ".*_knee_joint": 0.1203404,
            },
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            effort_limit_sim={".*_ankle_pitch_joint": 118.2, ".*_ankle_roll_joint": 54.75},
            velocity_limit_sim={".*_ankle_pitch_joint": 10.8, ".*_ankle_roll_joint": 19.4},
            stiffness=50.0,  # a3.py / deploy a3_kps (ankle)
            damping=2.0,     # a3.py / deploy a3_kds (ankle)
            armature={".*_ankle_pitch_joint": 0.06444060531, ".*_ankle_roll_joint": 0.02012630058},
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
            effort_limit_sim={"waist_yaw_joint": 220.0, "waist_roll_joint": 46.0, "waist_pitch_joint": 115.0},
            velocity_limit_sim={"waist_yaw_joint": 12.0, "waist_roll_joint": 22.7, "waist_pitch_joint": 9.25},
            stiffness={"waist_yaw_joint": 85.0, "waist_roll_joint": 50.0, "waist_pitch_joint": 50.0},  # a3_kps
            damping={"waist_yaw_joint": 3.0, "waist_roll_joint": 2.0, "waist_pitch_joint": 2.0},        # a3_kds
            armature={"waist_yaw_joint": 0.06646569891, "waist_roll_joint": 0.01462087613, "waist_pitch_joint": 0.08820859156},
        ),
        "head": ImplicitActuatorCfg(
            joint_names_expr=["head_yaw_joint", "head_pitch_joint"],
            effort_limit_sim=6.0,
            velocity_limit_sim=15.7,
            # neck/head kp=40, kd=2 from the deploy default (ExpandToBackend, A3 deploy example.md)
            stiffness=40.0,
            damping=2.0,
            armature={"head_yaw_joint": 0.0008100893338, "head_pitch_joint": 0.0008100893338},
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_roll_joint",
                ".*_wrist_pitch_joint",
                ".*_wrist_yaw_joint",
            ],
            effort_limit_sim={
                ".*_shoulder_pitch_joint": 60.0,
                ".*_shoulder_roll_joint": 60.0,
                ".*_shoulder_yaw_joint": 36.0,
                ".*_elbow_joint": 36.0,
                ".*_wrist_roll_joint": 36.0,
                ".*_wrist_pitch_joint": 6.0,
                ".*_wrist_yaw_joint": 6.0,
            },
            velocity_limit_sim={
                ".*_shoulder_pitch_joint": 13.6,
                ".*_shoulder_roll_joint": 13.6,
                ".*_shoulder_yaw_joint": 14.7,
                ".*_elbow_joint": 14.7,
                ".*_wrist_roll_joint": 14.7,
                ".*_wrist_pitch_joint": 15.7,
                ".*_wrist_yaw_joint": 15.7,
            },
            stiffness={  # a3.py / deploy a3_kps
                ".*_shoulder_pitch_joint": 40.0,
                ".*_shoulder_roll_joint": 40.0,
                ".*_shoulder_yaw_joint": 30.0,
                ".*_elbow_joint": 30.0,
                ".*_wrist_roll_joint": 30.0,
                ".*_wrist_pitch_joint": 20.0,
                ".*_wrist_yaw_joint": 20.0,
            },
            damping={  # a3.py / deploy a3_kds
                ".*_shoulder_pitch_joint": 3.0,
                ".*_shoulder_roll_joint": 3.0,
                ".*_shoulder_yaw_joint": 2.0,
                ".*_elbow_joint": 2.0,
                ".*_wrist_roll_joint": 2.0,
                ".*_wrist_pitch_joint": 2.0,
                ".*_wrist_yaw_joint": 2.0,
            },
            armature={  # A3 starter armature reference values
                ".*_shoulder_pitch_joint": 0.01208336871,
                ".*_shoulder_roll_joint": 0.01208336871,
                ".*_shoulder_yaw_joint": 0.004967351303,
                ".*_elbow_joint": 0.004967351303,
                ".*_wrist_roll_joint": 0.004967351303,
                ".*_wrist_pitch_joint": 0.0008100893338,
                ".*_wrist_yaw_joint": 0.0008100893338,
            },
        ),
    },
)


AGIBOT_A3_ACTION_SCALE = {joint_name: 0.25 for joint_name in AGIBOT_A3_JOINT_NAMES}


# The strike policy remains a 29-action A3 policy.  The left OmniHand is a
# separately controlled end-effector, held in a slightly open neutral pose
# during strike-policy training and opened by the serve controller at release.
AGIBOT_A3_OMNIHAND_CFG = AGIBOT_A3_CFG.copy()
AGIBOT_A3_OMNIHAND_CFG.spawn.asset_path = AGIBOT_A3_OMNIHAND_URDF_PATH
# On Isaac Sim 5.1 this flag asks the importer to parse and enforce URDF mimic
# relationships (the historical field name is misleading).
AGIBOT_A3_OMNIHAND_CFG.spawn.convert_mimic_joints_to_normal_joints = True
AGIBOT_A3_OMNIHAND_CFG.init_state.joint_pos.update(
    {
        "L_thumb_roll_joint": -0.10,
        "L_thumb_abad_joint": 0.30,
        "L_thumb_mcp_joint": -0.05,
        "L_thumb_pip_joint": -0.0665,
        "L_thumb_dip_joint": -0.065,
        "L_index_abad_joint": 0.03,
        "L_index_pip_joint": 0.05,
        "L_index_dip_joint": 0.05485,
        "L_middle_pip_joint": 0.05,
        "L_middle_dip_joint": 0.05485,
        "L_ring_abad_joint": -0.03,
        "L_ring_pip_joint": 0.05,
        "L_ring_dip_joint": 0.05485,
        "L_pinky_abad_joint": -0.03,
        "L_pinky_pip_joint": 0.05,
        "L_pinky_dip_joint": 0.05485,
    }
)
AGIBOT_A3_OMNIHAND_CFG.actuators.update(
    {
        "omnihand_active": ImplicitActuatorCfg(
            joint_names_expr=OMNIHAND_ACTIVE_JOINT_NAMES,
            effort_limit_sim=4.0,
            velocity_limit_sim=12.0,
            stiffness=8.0,
            damping=0.25,
            armature=0.0001,
        ),
        "omnihand_mimic": ImplicitActuatorCfg(
            joint_names_expr=OMNIHAND_MIMIC_JOINT_NAMES,
            effort_limit_sim=4.0,
            velocity_limit_sim=12.0,
            stiffness=0.0,
            damping=0.0,
            armature=0.0001,
        ),
    }
)
