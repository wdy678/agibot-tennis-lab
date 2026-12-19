"""Data adapters: MuJoCo model layout → task-level semantic quantities.

Maps between MuJoCo's actuator/joint ordering and the task's joint ordering
(matching Isaac Lab's BALANCE_JOINT_NAMES / RIGHT_ARM_JOINT_NAMES).
"""

from __future__ import annotations

import mujoco
import numpy as np

# ── Joint names (match Isaac Lab's ball_strike_env_cfg.py) ──

BALANCE_JOINT_NAMES: list[str] = [
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]

RIGHT_ARM_JOINT_NAMES: list[str] = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

LEFT_ARM_JOINT_NAMES: list[str] = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
]

FINGER_JOINT_NAMES: list[str] = [
    "L_thumb_roll_joint", "L_thumb_abad_joint", "L_thumb_mcp_joint",
    "L_index_abad_joint", "L_index_pip_joint", "L_middle_pip_joint",
    "L_ring_abad_joint", "L_ring_pip_joint",
    "L_pinky_abad_joint", "L_pinky_pip_joint",
]

HEAD_JOINT_NAMES: list[str] = ["head_yaw_joint", "head_pitch_joint"]

# ── Actuator indices in MuJoCo model order ──
# From a3_omnihand.xml:
#   [0-2] waist, [3-4] head, [5-11] left arm, [12-18] right arm,
#   [19-24] left leg, [25-30] right leg, [31-40] fingers

BALANCE_ACTUATOR_INDICES: list[int] = [
    0, 1, 2,        # waist_yaw, waist_roll, waist_pitch
    19, 20, 21,     # left_hip_pitch, left_hip_roll, left_hip_yaw
    22, 23, 24,     # left_knee, left_ankle_pitch, left_ankle_roll
    25, 26, 27,     # right_hip_pitch, right_hip_roll, right_hip_yaw
    28, 29, 30,     # right_knee, right_ankle_pitch, right_ankle_roll
]

RIGHT_ARM_ACTUATOR_INDICES: list[int] = [12, 13, 14, 15, 16, 17, 18]
LEFT_ARM_ACTUATOR_INDICES: list[int] = [5, 6, 7, 8, 9, 10, 11]
FINGER_ACTUATOR_INDICES: list[int] = list(range(31, 41))
HEAD_ACTUATOR_INDICES: list[int] = [3, 4]

# ── qpos addresses ──

FREE_JOINT_QPOS_DIM = 7

# ── Action scales (match Isaac Lab's StandBalanceActionsCfg) ──

BALANCE_ACTION_SCALES: dict[str, float] = {
    "waist_yaw_joint": 0.10,
    "waist_roll_joint": 0.16, "waist_pitch_joint": 0.16,
    "left_hip_pitch_joint": 0.28, "left_hip_roll_joint": 0.22,
    "left_hip_yaw_joint": 0.12,
    "left_knee_joint": 0.22,
    "left_ankle_pitch_joint": 0.28, "left_ankle_roll_joint": 0.22,
    "right_hip_pitch_joint": 0.28, "right_hip_roll_joint": 0.22,
    "right_hip_yaw_joint": 0.12,
    "right_knee_joint": 0.22,
    "right_ankle_pitch_joint": 0.28, "right_ankle_roll_joint": 0.22,
}

# ── Observation / action dimensions ──

OBS_DIM = 77   # 3+3+3+1+15+15+7+7+15+8 (foot contact: 2 force + 4 CoP + 2 contact flags)
ACTION_DIM = 15  # balance joints only

# ── Foot contact ──

LEFT_FOOT_BODY = "left_ankle_roll_Link"
RIGHT_FOOT_BODY = "right_ankle_roll_Link"
FLOOR_GEOM = "floor"

# Foot contact observation layout (8 dims):
# [0:2] left/right foot normal force (N, scaled by 1/1000)
# [2:4] left foot CoP in foot frame xy (m)
# [4:6] right foot CoP in foot frame xy (m)
# [6:8] left/right foot contact flag (0 or 1)


def resolve_indices(model: mujoco.MjModel, names: list[str]) -> np.ndarray:
    """Map joint names → qpos addresses (hinge joints only)."""
    return np.array([
        model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
        for n in names
    ], dtype=np.int64)


def resolve_joint_ids(model: mujoco.MjModel, names: list[str]) -> np.ndarray:
    """Map joint names → joint indices."""
    return np.array([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        for n in names
    ], dtype=np.int64)


def resolve_dof_indices(model: mujoco.MjModel, names: list[str]) -> np.ndarray:
    """Map joint names → qvel (dof) addresses (hinge joints only)."""
    return np.array([
        model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
        for n in names
    ], dtype=np.int64)


def resolve_actuator_indices(model: mujoco.MjModel, names: list[str]) -> np.ndarray:
    """Map joint names → actuator indices."""
    return np.array([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{n}_pos")
        for n in names
    ], dtype=np.int64)


def compute_foot_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> dict[str, np.ndarray]:
    """Compute foot contact forces and CoP for both feet.

    Returns:
        dict with keys:
        - 'left_force': normal force on left foot (N)
        - 'right_force': normal force on right foot (N)
        - 'left_cop': CoP in left foot frame (2D xy, m), or [0, 0] if no contact
        - 'right_cop': CoP in right foot frame (2D xy, m), or [0, 0] if no contact
        - 'left_contact': bool, True if left foot has contact
        - 'right_contact': bool, True if right foot has contact
    """
    left_foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, LEFT_FOOT_BODY)
    right_foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, RIGHT_FOOT_BODY)
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, FLOOR_GEOM)

    result = {
        'left_force': 0.0,
        'right_force': 0.0,
        'left_cop': np.zeros(2, dtype=np.float32),
        'right_cop': np.zeros(2, dtype=np.float32),
        'left_contact': False,
        'right_contact': False,
    }

    # Accumulate weighted positions for CoP computation
    left_weighted_pos = np.zeros(2, dtype=np.float64)
    right_weighted_pos = np.zeros(2, dtype=np.float64)
    left_total_force = 0.0
    right_total_force = 0.0

    # Get foot body positions for CoP computation in foot frame
    left_foot_pos = data.xpos[left_foot_id].copy()
    right_foot_pos = data.xpos[right_foot_id].copy()

    # Iterate over all contacts
    for i in range(data.ncon):
        c = data.contact[i]
        body1 = model.geom_bodyid[c.geom1]
        body2 = model.geom_bodyid[c.geom2]

        # Check if this is a foot-floor contact
        is_left = (body1 == left_foot_id or body2 == left_foot_id)
        is_right = (body1 == right_foot_id or body2 == right_foot_id)
        is_floor = (c.geom1 == floor_id or c.geom2 == floor_id)

        if not is_floor or not (is_left or is_right):
            continue

        # Get contact force in world frame
        force = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(model, data, i, force)

        # Normal force is force[0] (along contact frame z-axis)
        # Contact frame is stored in c.frame (3x3 matrix, row-major)
        frame = c.frame.reshape(3, 3)
        normal_force = force[0]

        # Contact position in world frame
        contact_pos = c.pos.copy()

        if is_left:
            result['left_force'] += normal_force
            result['left_contact'] = True
            left_weighted_pos += normal_force * contact_pos[:2]
            left_total_force += normal_force

        if is_right:
            result['right_force'] += normal_force
            result['right_contact'] = True
            right_weighted_pos += normal_force * contact_pos[:2]
            right_total_force += normal_force

    # Compute CoP in foot frame (relative to foot body position)
    if left_total_force > 0:
        cop_world = left_weighted_pos / left_total_force
        result['left_cop'] = (cop_world - left_foot_pos[:2]).astype(np.float32)

    if right_total_force > 0:
        cop_world = right_weighted_pos / right_total_force
        result['right_cop'] = (cop_world - right_foot_pos[:2]).astype(np.float32)

    return result

