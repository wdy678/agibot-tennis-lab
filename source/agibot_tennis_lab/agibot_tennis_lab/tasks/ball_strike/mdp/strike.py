"""MDP terms for the fixed descending-ball strike curriculum."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat, quat_apply

from agibot_tennis_lab.assets.robots.agibot import A3_MOUNT_OFFSET, OMNIHAND_ACTIVE_JOINT_NAMES

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


BALL_LOCAL_GRASP_POS = (0.042, -0.005, 0.055)
BALL_START_LOCAL = (0.34, -0.10, 1.36)
BALL_START_VEL = (0.0, 0.0, 0.0)
# The right hand is the receiving workspace in this first stage.  The release
# velocity is intentionally conservative: it gives the ball a visible arc
# across the body instead of trying to solve the paddle strike yet.
BALL_RELEASE_VEL = (-0.10, -6.30, -2.00)
TARGET_PLANE_LOCAL_X = 1.60
TARGET_YZ_LOCAL = (0.0, 1.00)
RIGHT_WRIST = "right_wrist_yaw_Link"
LEFT_ARM_JOINT_NAMES = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
]
TOSS_READY_ARM = (0.235516, -0.044014, 0.244366, -0.585528, -1.664772, 0.210081, 0.355242)
TOSS_WAYPOINTS = (
    (-0.236, 0.074, 0.002, -0.353, -0.101, -0.106, 0.599),
    (-0.830, -0.062, 0.300, -0.535, -0.248, 0.144, 1.374),
    (-1.325, 0.743, -0.469, -0.535, -0.030, -0.936, 1.811),
    (-2.663, 1.614, -1.977, -0.461, -0.375, -2.291, 1.811),
    (-3.019, 1.532, -1.766, -0.143, -0.832, -2.000, 1.811),
)
CUPPED_HAND = (-0.45, 0.75, -0.35, 0.05, 0.25, 0.25, -0.05, 0.25, -0.05, 0.25)
OPEN_HAND = (-0.10, 0.30, -0.05, 0.03, 0.05, 0.05, -0.03, 0.05, -0.03, 0.05)
TOSS_HOLD_S = 0.15
TOSS_RELEASE_S = 0.65

# One deterministic forehand is used for calibration.  These are sampled from
# the existing forehand clip, with the shoulder-roll values clipped to the
# current OmniHand URDF limit.  The policy is not allowed to move the right arm
# outside this sequence until the geometry is verified.
RIGHT_PREP_ARM = (0.1990, 0.0750, -0.3592, -0.3074, 0.0, 0.2316, -0.2587)
RIGHT_SWING_WAYPOINTS = (
    RIGHT_PREP_ARM,
    (0.1592, 0.0643, -0.3470, -0.3014, 0.0, 0.2238, -0.2402),
    (0.0819, -0.3412, -0.3328, -0.2876, 0.0, 0.2348, -0.2215),
    (0.0433, -0.8797, -0.2820, -0.2809, 0.0, 0.2639, -0.2978),
    (0.2728, 0.0870, -0.3526, -0.3079, 0.0, 0.2302, -0.2992),
)
RIGHT_SWING_START_S = 0.84
RIGHT_SWING_SEGMENT_S = 0.08


def _racket_state(env: ManagerBasedRLEnv):
    robot: Articulation = env.scene["robot"]
    wrist_id = robot.find_bodies(RIGHT_WRIST)[0][0]
    quat = robot.data.body_quat_w[:, wrist_id]
    offset = torch.tensor(A3_MOUNT_OFFSET, device=env.device).expand(env.num_envs, -1)
    pos = robot.data.body_pos_w[:, wrist_id] + quat_apply(quat, offset)
    lin = robot.data.body_lin_vel_w[:, wrist_id]
    ang = robot.data.body_ang_vel_w[:, wrist_id]
    vel = lin + torch.cross(ang, quat_apply(quat, offset), dim=-1)
    normal = matrix_from_quat(quat)[:, :, 1]
    return pos, vel, normal


def racket_pos_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _racket_state(env)[0]


def racket_lin_vel_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _racket_state(env)[1]


def racket_normal_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _racket_state(env)[2]


def ball_pos_relative_racket(env: ManagerBasedRLEnv) -> torch.Tensor:
    ball: RigidObject = env.scene["ball"]
    return ball.data.root_pos_w - racket_pos_w(env)


def ball_lin_vel_relative_racket(env: ManagerBasedRLEnv) -> torch.Tensor:
    ball: RigidObject = env.scene["ball"]
    return ball.data.root_lin_vel_w - racket_lin_vel_w(env)


def strike_phase(env: ManagerBasedRLEnv) -> torch.Tensor:
    return (env.episode_length_buf.float() * env.step_dt / env.max_episode_length_s).unsqueeze(-1)


def scripted_toss_targets(env: ManagerBasedRLEnv) -> None:
    """Drive only the left arm/hand through the previously validated toss.

    The PPO action space remains right-arm-only.  This isolates the geometry
    question: does the release trajectory enter the racket workspace?
    """
    robot: Articulation = env.scene["robot"]
    time = env.episode_length_buf.float() * env.step_dt
    arm_ids = robot.find_joints(LEFT_ARM_JOINT_NAMES, preserve_order=True)[0]
    hand_ids = robot.find_joints(OMNIHAND_ACTIVE_JOINT_NAMES, preserve_order=True)[0]
    arm_target = torch.tensor(TOSS_READY_ARM, device=env.device).expand(env.num_envs, -1).clone()
    elapsed = (time - TOSS_HOLD_S).clamp(min=0.0)
    waypoint = torch.clamp((elapsed / 0.08).long(), max=len(TOSS_WAYPOINTS) - 1)
    waypoint_values = torch.tensor(TOSS_WAYPOINTS, device=env.device)
    moving = time >= TOSS_HOLD_S
    arm_target[moving] = waypoint_values[waypoint[moving]]
    hand_values = torch.tensor(CUPPED_HAND, device=env.device).expand(env.num_envs, -1).clone()
    hand_values[time >= TOSS_RELEASE_S] = torch.tensor(OPEN_HAND, device=env.device)
    robot.set_joint_position_target(arm_target, joint_ids=arm_ids)
    robot.set_joint_position_target(hand_values, joint_ids=hand_ids)


def standing_pose_targets(env: ManagerBasedRLEnv) -> None:
    """Hold both arms in the current toss-and-forehand ready pose."""
    robot: Articulation = env.scene["robot"]
    arm_ids = robot.find_joints(LEFT_ARM_JOINT_NAMES, preserve_order=True)[0]
    right_arm_ids = robot.find_joints(
        [
            "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
            "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
        ],
        preserve_order=True,
    )[0]
    hand_ids = robot.find_joints(OMNIHAND_ACTIVE_JOINT_NAMES, preserve_order=True)[0]
    if getattr(env.cfg, "stand_balance_use_default_arms", False):
        arm_target = robot.data.default_joint_pos[:, arm_ids]
        right_arm_target = robot.data.default_joint_pos[:, right_arm_ids]
    else:
        arm_target = torch.tensor(TOSS_READY_ARM, device=env.device).expand(env.num_envs, -1)
        right_arm_target = torch.tensor(RIGHT_PREP_ARM, device=env.device).expand(env.num_envs, -1)
    hand_target = torch.tensor(CUPPED_HAND, device=env.device).expand(env.num_envs, -1)
    robot.set_joint_position_target(arm_target, joint_ids=arm_ids)
    robot.set_joint_position_target(right_arm_target, joint_ids=right_arm_ids)
    robot.set_joint_position_target(hand_target, joint_ids=hand_ids)


def fixed_right_arm_action(env: ManagerBasedRLEnv, action: torch.Tensor) -> torch.Tensor:
    """Keep the racket arm at its forehand preparation pose during balance learning."""
    term = env.action_manager.get_term("right_arm")
    target = torch.tensor(RIGHT_PREP_ARM, device=env.device).expand(env.num_envs, -1)
    raw = (target - term._offset) / term._scale
    scripted = action.clone()
    scripted[:, : raw.shape[1]] = torch.clamp(raw, -1.0, 1.0)
    return scripted


def hold_ball_for_balance(env: ManagerBasedRLEnv, ball_cfg: SceneEntityCfg) -> None:
    """Keep the ball seated in the stationary left palm; do not release it."""
    robot: Articulation = env.scene["robot"]
    ball: RigidObject = env.scene[ball_cfg.name]
    palm_id = robot.find_bodies("L_palm")[0][0]
    palm_pos = robot.data.body_pos_w[:, palm_id]
    palm_quat = robot.data.body_quat_w[:, palm_id]
    offset = torch.tensor(BALL_LOCAL_GRASP_POS, device=env.device).expand(env.num_envs, -1)
    ball_pos = palm_pos + quat_apply(palm_quat, offset)
    pose = torch.cat((ball_pos, palm_quat), dim=-1)
    ball.write_root_pose_to_sim(pose)
    ball.write_root_velocity_to_sim(torch.zeros((env.num_envs, 6), device=env.device))


def park_ball_for_standing_audit(env: ManagerBasedRLEnv, ball_cfg: SceneEntityCfg) -> None:
    """Keep the ball away from the robot during the pure standing baseline.

    This removes hand/ball contact and the repeated palm teleport from the
    diagnosis.  The ball remains in the scene so observation dimensions stay
    compatible with the existing 15-DoF standing checkpoint.
    """
    ball: RigidObject = env.scene[ball_cfg.name]
    pos = env.scene.env_origins + torch.tensor((0.0, 1.50, 1.50), device=env.device)
    quat = torch.zeros((env.num_envs, 4), device=env.device)
    quat[:, 0] = 1.0
    ball.write_root_pose_to_sim(torch.cat((pos, quat), dim=-1))
    ball.write_root_velocity_to_sim(torch.zeros((env.num_envs, 6), device=env.device))


def scripted_right_arm_action(env: ManagerBasedRLEnv, action: torch.Tensor) -> torch.Tensor:
    """Replace the learned right-arm command with one preparation-to-swing pass."""
    term = env.action_manager.get_term("right_arm")
    time = env.episode_length_buf.float() * env.step_dt
    elapsed = (time - RIGHT_SWING_START_S).clamp(min=0.0)
    waypoint = torch.clamp(
        (elapsed / RIGHT_SWING_SEGMENT_S).long(), max=len(RIGHT_SWING_WAYPOINTS) - 1
    )
    values = torch.tensor(RIGHT_SWING_WAYPOINTS, device=env.device)
    target = values[waypoint]
    # JointAction applies processed = raw * scale + offset.  Invert that map
    # so the policy output cannot make either arm wander during calibration.
    scale = term._scale
    offset = term._offset
    raw = (target - offset) / scale
    raw = torch.clamp(raw, -1.0, 1.0)
    scripted = action.clone()
    scripted[:, : raw.shape[1]] = raw
    return scripted


def hold_or_release_scripted_ball(env: ManagerBasedRLEnv, ball_cfg: SceneEntityCfg) -> None:
    """Keep the ball in the left palm, then release it once with a target arc."""
    robot: Articulation = env.scene["robot"]
    ball: RigidObject = env.scene[ball_cfg.name]
    palm_id = robot.find_bodies("L_palm")[0][0]
    palm_pos = robot.data.body_pos_w[:, palm_id]
    palm_quat = robot.data.body_quat_w[:, palm_id]
    offset = torch.tensor(BALL_LOCAL_GRASP_POS, device=env.device).expand(env.num_envs, -1)
    grasp_pos = palm_pos + quat_apply(palm_quat, offset)
    time = env.episode_length_buf.float() * env.step_dt
    holding = time < TOSS_RELEASE_S
    if holding.any():
        pose = torch.cat((grasp_pos[holding], palm_quat[holding]), dim=-1)
        ids = holding.nonzero(as_tuple=False).squeeze(-1)
        ball.write_root_pose_to_sim(pose, env_ids=ids)
        ball.write_root_velocity_to_sim(torch.zeros((len(ids), 6), device=env.device), env_ids=ids)

    # Apply the release impulse only during the first control step after the
    # release time; subsequent motion is handled by PhysX and gravity.
    release = (time >= TOSS_RELEASE_S) & (time < TOSS_RELEASE_S + env.step_dt * 1.5)
    if release.any():
        ids = release.nonzero(as_tuple=False).squeeze(-1)
        pose = torch.cat((grasp_pos[release], palm_quat[release]), dim=-1)
        ball.write_root_pose_to_sim(pose, env_ids=ids)
        vel = torch.zeros((len(ids), 6), device=env.device)
        vel[:, :3] = torch.tensor(BALL_RELEASE_VEL, device=env.device)
        ball.write_root_velocity_to_sim(vel, env_ids=ids)


def reset_descending_ball(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    ball_cfg: SceneEntityCfg,
    position_jitter: tuple[float, float, float] = (0.015, 0.015, 0.02),
    velocity_jitter: tuple[float, float, float] = (0.03, 0.03, 0.08),
) -> None:
    ball: RigidObject = env.scene[ball_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    pos = torch.tensor(BALL_START_LOCAL, device=env.device).expand(n, -1).clone()
    pos += env.scene.env_origins[env_ids]
    pos_jitter = torch.tensor(position_jitter, device=env.device)
    pos += (2.0 * torch.rand((n, 3), device=env.device) - 1.0) * pos_jitter
    pose = torch.zeros((n, 7), device=env.device)
    pose[:, :3] = pos
    pose[:, 3] = 1.0
    vel = torch.zeros((n, 6), device=env.device)
    vel[:, :3] = torch.tensor(BALL_START_VEL, device=env.device)
    vel_jitter = torch.tensor(velocity_jitter, device=env.device)
    vel[:, :3] += (2.0 * torch.rand((n, 3), device=env.device) - 1.0) * vel_jitter
    ball.write_root_pose_to_sim(pose, env_ids=env_ids)
    ball.write_root_velocity_to_sim(vel, env_ids=env_ids)
    env.strike_metrics.reset(env_ids)


def reset_ball_for_scripted_toss(env: ManagerBasedRLEnv, env_ids: torch.Tensor, ball_cfg: SceneEntityCfg) -> None:
    """Place the ball on the left palm so the episode visibly starts with a toss."""
    robot: Articulation = env.scene["robot"]
    ball: RigidObject = env.scene[ball_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    robot.set_joint_position_target(robot.data.default_joint_pos[env_ids], env_ids=env_ids)
    robot.write_data_to_sim()
    env.sim.forward()
    robot.update(0.0)
    palm_id = robot.find_bodies("L_palm")[0][0]
    palm_pos = robot.data.body_pos_w[env_ids, palm_id]
    palm_quat = robot.data.body_quat_w[env_ids, palm_id]
    offset = torch.tensor(BALL_LOCAL_GRASP_POS, device=env.device).expand(len(env_ids), -1).clone()
    offset[:, :2] += 0.001 * (2.0 * torch.rand((len(env_ids), 2), device=env.device) - 1.0)
    ball_pos = palm_pos + quat_apply(palm_quat, offset)
    pose = torch.cat((ball_pos, palm_quat), dim=-1)
    ball.write_root_pose_to_sim(pose, env_ids=env_ids)
    ball.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=env.device), env_ids=env_ids)
    env.strike_metrics.reset(env_ids)


def _active_before_contact(env: ManagerBasedRLEnv) -> torch.Tensor:
    return (~env.strike_metrics.valid_contact & ~env.strike_metrics.failed).float()


def racket_to_ball_reward(env: ManagerBasedRLEnv, std: float = 0.16) -> torch.Tensor:
    error = torch.linalg.vector_norm(ball_pos_relative_racket(env), dim=-1)
    return torch.exp(-torch.square(error / std)) * _active_before_contact(env)


def racket_normal_forward_reward(env: ManagerBasedRLEnv, std: float = 0.35) -> torch.Tensor:
    normal = racket_normal_w(env)
    # Either physical face can strike in this first stage; face orientation is
    # correct when its normal is parallel to the forward world X axis.
    alignment = normal[:, 0].abs().clamp(0.0, 1.0)
    angle = torch.acos(alignment)
    return torch.exp(-torch.square(angle / std)) * _active_before_contact(env)


def closing_velocity_reward(env: ManagerBasedRLEnv, target: float = 2.2, std: float = 1.0) -> torch.Tensor:
    ball: RigidObject = env.scene["ball"]
    relative_forward = racket_lin_vel_w(env)[:, 0] - ball.data.root_lin_vel_w[:, 0]
    return torch.exp(-torch.square((relative_forward - target) / std)) * _active_before_contact(env)


def valid_contact_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.strike_metrics.valid_contact.float()


def outgoing_direction_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    ball: RigidObject = env.scene["ball"]
    vel = ball.data.root_lin_vel_w
    cos_dir = vel[:, 0] / (torch.linalg.vector_norm(vel, dim=-1) + 1.0e-6)
    return torch.exp(-torch.square((1.0 - cos_dir) / 0.12)) * env.strike_metrics.valid_contact


def outgoing_speed_reward(env: ManagerBasedRLEnv, target: float = 3.2, std: float = 0.9) -> torch.Tensor:
    ball: RigidObject = env.scene["ball"]
    return torch.exp(-torch.square((ball.data.root_lin_vel_w[:, 0] - target) / std)) * env.strike_metrics.valid_contact


def target_success_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.strike_metrics.success.float()


def failed_strike(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.strike_metrics.failed.float()


def standing_upright_reward(env: ManagerBasedRLEnv, std: float = 0.18) -> torch.Tensor:
    """Reward an upright torso throughout the toss and the single swing."""
    robot: Articulation = env.scene["robot"]
    tilt = torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=-1)
    return torch.exp(-torch.square(tilt / std))


def standing_height_reward(env: ManagerBasedRLEnv, std: float = 0.06) -> torch.Tensor:
    """Keep the pelvis near its reset height instead of crouching or falling."""
    robot: Articulation = env.scene["robot"]
    target = robot.data.default_root_state[:, 2]
    error = robot.data.root_pos_w[:, 2] - target
    return torch.exp(-torch.square(error / std))


def base_motion_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize whole-body translation/rotation used to cheat the strike."""
    robot: Articulation = env.scene["robot"]
    planar = torch.linalg.vector_norm(robot.data.root_lin_vel_b[:, :2], dim=-1)
    vertical = robot.data.root_lin_vel_b[:, 2].abs()
    angular = torch.linalg.vector_norm(robot.data.root_ang_vel_b, dim=-1)
    return planar.square() + vertical.square() + 0.25 * angular.square()


def stability_failure(env: ManagerBasedRLEnv, min_height: float = 0.85, max_tilt: float = 0.50) -> torch.Tensor:
    """Large penalty when the robot leaves the supported standing envelope."""
    robot: Articulation = env.scene["robot"]
    tilt = torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=-1)
    return ((robot.data.root_pos_w[:, 2] < min_height) | (tilt > max_tilt)).float()


def update_strike_trial(env: ManagerBasedRLEnv) -> torch.Tensor:
    ball: RigidObject = env.scene["ball"]
    racket_pos, _, _ = _racket_state(env)
    forces = env.scene.sensors["ball_contact"].data.net_forces_w_history
    force = torch.linalg.vector_norm(forces, dim=-1).amax(dim=(1, 2))
    origins = env.scene.env_origins
    plane_x = origins[:, 0] + TARGET_PLANE_LOCAL_X
    target_yz = origins[:, 1:3] + torch.tensor(TARGET_YZ_LOCAL, device=env.device)
    env.strike_metrics.update(ball.data.root_pos_w, ball.data.root_lin_vel_w, racket_pos, force, plane_x, target_yz)

    time = env.episode_length_buf.float() * env.step_dt
    # Keep the full five-second window so the scripted toss and the learned
    # right-arm strike can be observed in one episode.  A miss is scored at the
    # end of the window instead of terminating as soon as the ball falls.
    missed = time >= env.max_episode_length_s - env.step_dt
    env.strike_metrics.failed |= missed & ~env.strike_metrics.success
    # Keep the complete scripted-toss window visible.  In the toss-first
    # curriculum, contact or a miss is recorded as a metric but does not reset
    # the environment before the five-second timeout.
    return torch.zeros_like(env.strike_metrics.success)
