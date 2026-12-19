from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


from agibot_tennis_lab.tasks.ball_release.metrics import (
    HOLD_TIME_S,
    POST_TOSS_SETTLE_S,
    TARGET_RISE_M,
    TOSS_WINDOW_S,
)

# In the L_palm frame, +X is the palm-face normal, +Y spans the palm, and +Z
# points toward the fingers.  This places the 20-mm-radius ball on the middle
# of the palm surface instead of below the fingertips.  The ball remains a
# dynamic rigid body and is never welded or kinematically attached.
BALL_LOCAL_GRASP_POS = (0.042, -0.005, 0.055)


def _phase(env: ManagerBasedRLEnv) -> torch.Tensor:
    return (env.episode_length_buf.float() * env.step_dt - HOLD_TIME_S).clamp(min=0.0)


def ball_relative_pos(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Articulation = env.scene[robot_cfg.name]
    ball: RigidObject = env.scene[ball_cfg.name]
    palm_ids = robot_cfg.body_ids
    palm_pos = robot.data.body_pos_w[:, palm_ids[0]]
    palm_quat = robot.data.body_quat_w[:, palm_ids[0]]
    return quat_apply_inverse(palm_quat, ball.data.root_pos_w - palm_pos)


def ball_relative_lin_vel(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Articulation = env.scene[robot_cfg.name]
    ball: RigidObject = env.scene[ball_cfg.name]
    palm_ids = robot_cfg.body_ids
    palm_quat = robot.data.body_quat_w[:, palm_ids[0]]
    palm_vel = robot.data.body_lin_vel_w[:, palm_ids[0]]
    return quat_apply_inverse(palm_quat, ball.data.root_lin_vel_w - palm_vel)


def release_phase(env: ManagerBasedRLEnv) -> torch.Tensor:
    # Clamped to the scoring window so the longer settle phase does not feed the
    # policy phase values it never saw during the original toss training.
    phase = env.episode_length_buf.float() * env.step_dt - HOLD_TIME_S
    return phase.clamp(max=TOSS_WINDOW_S).unsqueeze(-1)


def ball_contact_force(env: ManagerBasedRLEnv) -> torch.Tensor:
    # Check all four physics substeps, not just the last sample of a control step.
    forces = env.scene.sensors["ball_contact"].data.net_forces_w_history
    return torch.linalg.vector_norm(forces, dim=-1).amax(dim=(1, 2)).unsqueeze(-1)


def reset_ball_in_hand(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    robot_cfg: SceneEntityCfg,
    ball_cfg: SceneEntityCfg,
    position_jitter: float = 0.002,
) -> None:
    robot: Articulation = env.scene[robot_cfg.name]
    ball: RigidObject = env.scene[ball_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=env.device)
    # Refresh FK after the preceding joint-reset event; don't use stale palm
    # transforms from the previous episode to place the ball.
    robot.set_joint_position_target(robot.data.default_joint_pos[env_ids], env_ids=env_ids)
    robot.write_data_to_sim()
    env.sim.forward()
    robot.update(0.0)
    palm_ids = robot_cfg.body_ids
    palm_pos = robot.data.body_pos_w[env_ids, palm_ids[0]]
    palm_quat = robot.data.body_quat_w[env_ids, palm_ids[0]]
    offset = torch.tensor(BALL_LOCAL_GRASP_POS, device=env.device).expand(len(env_ids), -1).clone()
    offset[:, :2] += torch.empty((len(env_ids), 2), device=env.device).uniform_(-position_jitter, position_jitter)
    ball_pos = palm_pos + quat_apply(palm_quat, offset)
    ball_pose = torch.cat((ball_pos, palm_quat), dim=-1)
    ball.write_root_pose_to_sim(ball_pose, env_ids=env_ids)
    ball.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=env.device), env_ids=env_ids)
    env.release_metrics.reset(env_ids, ball_pos)


def hold_position_reward(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    ball_cfg: SceneEntityCfg,
    pos_std: float = 0.025,
) -> torch.Tensor:
    rel = ball_relative_pos(env, robot_cfg, ball_cfg)
    target = torch.tensor(BALL_LOCAL_GRASP_POS, device=env.device)
    err = torch.linalg.vector_norm(rel - target, dim=-1)
    metrics = env.release_metrics
    stable = (err < pos_std) & (torch.linalg.vector_norm(ball_relative_lin_vel(env, robot_cfg, ball_cfg), dim=-1) < 0.12)
    return torch.exp(-torch.square(err / pos_std)) * (_phase(env) <= 0.0) * metrics.hold_ok * stable


def hold_velocity_penalty(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    ball_cfg: SceneEntityCfg,
    vel_std: float = 0.15,
) -> torch.Tensor:
    vel = ball_relative_lin_vel(env, robot_cfg, ball_cfg)
    speed = torch.linalg.vector_norm(vel, dim=-1)
    return torch.square(speed / vel_std) * (_phase(env) <= 0.0) * env.release_metrics.hold_ok


def release_vertical_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.release_metrics.toss_reward


def toss_height_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.release_metrics.height_reward


def toss_straight_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.release_metrics.straight_reward


def upward_velocity_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Dense guide from zero speed up to the desired vertical launch speed."""
    ball: RigidObject = env.scene["ball"]
    metrics = env.release_metrics
    target_speed = (2.0 * 9.81 * TARGET_RISE_M) ** 0.5
    vz = ball.data.root_lin_vel_w[:, 2]
    vxy = torch.linalg.vector_norm(ball.data.root_lin_vel_w[:, :2], dim=-1)
    active = (_phase(env) > 0.0) & ~metrics.released & ~metrics.failed
    upward_progress = torch.clamp(vz / target_speed, min=0.0, max=1.2)
    return upward_progress * torch.exp(-torch.square(vxy / 0.22)) * active


def lift_progress_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward raising the ball above its start without carrying it sideways."""
    ball: RigidObject = env.scene["ball"]
    metrics = env.release_metrics
    rise = torch.clamp((ball.data.root_pos_w[:, 2] - metrics.initial_pos[:, 2]) / TARGET_RISE_M, 0.0, 1.0)
    drift = torch.linalg.vector_norm(ball.data.root_pos_w[:, :2] - metrics.initial_pos[:, :2], dim=-1)
    active = (_phase(env) > 0.0) & ~metrics.failed & ~metrics.success
    return rise * torch.exp(-torch.square(drift / 0.10)) * active


def palm_up_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Keep the true palm-face normal (+X in L_palm) pointing upward."""
    robot: Articulation = env.scene["robot"]
    palm_id = robot.find_bodies("L_palm")[0][0]
    axis = torch.zeros((env.num_envs, 3), device=env.device)
    axis[:, 0] = 1.0
    palm_normal_w = quat_apply(robot.data.body_quat_w[:, palm_id], axis)
    # Only meaningful while the ball is being held or launched.  After the trial
    # is decided the episode keeps running, and holding the palm up for those
    # extra seconds is not part of the task.
    return torch.clamp(palm_normal_w[:, 2], min=0.0).square() * ~env.release_metrics.decided


def release_success(env: ManagerBasedRLEnv) -> torch.Tensor:
    # One-shot: the episode outlives the deciding step, so paying
    # `success` every remaining step would dwarf every other term.
    return env.release_metrics.just_success.float()


def failed_trial(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.release_metrics.just_failed.float()


def _rms(err: torch.Tensor) -> torch.Tensor:
    """Per-joint RMS error, so reward scales do not depend on the joint count."""
    return err.square().mean(dim=-1).sqrt()


def joint_limit_margin_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    margin: float = 0.12,
) -> torch.Tensor:
    """Penalise driving a joint into the last `margin` radians before its stop.

    The toss reaction pushes `waist_pitch_joint` onto its 0.4189 rad URDF stop
    within 0.3 s and it stays jammed there for the rest of the episode.  Once
    the torso cannot pitch relative to the pelvis, the leftover angular momentum
    rotates the pelvis instead and the robot slowly topples -- the policy is
    already commanding the waist back (target -0.07 rad) and physically cannot
    move it.  No settle reward or amount of training can fix that, so the toss
    motion itself has to stay off the stop.

    Mean over joints (not sum) keeps the scale independent of the joint count.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    q = robot.data.joint_pos[:, joint_ids]
    limits = robot.data.joint_pos_limits[:, joint_ids]
    distance = torch.minimum(q - limits[..., 0], limits[..., 1] - q)
    encroachment = (1.0 - distance / margin).clamp(min=0.0, max=1.0)
    return encroachment.square().mean(dim=-1)


def settle_posture_reward(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """After the trial is decided, reward returning to the stable default stance.

    A zero-action robot holds this stance for the whole episode (tilt stays below
    0.12 rad), so the policy already has a reachable solution; nothing in the
    toss-phase rewards ever asked it to go back there.  This term is dense over
    the settle phase, which makes it comparable in magnitude to the one-shot
    toss bonus instead of being drowned out by it.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    q_err = robot.data.joint_pos[:, joint_ids] - robot.data.default_joint_pos[:, joint_ids]
    # Per-joint RMS, not the raw norm: the norm grows with the joint count, so a
    # norm-based scale silently saturates `exp` to zero and kills the gradient.
    # Measured settle-phase values are ~0.20 rad RMS and ~0.19 rad tilt.
    posture = torch.exp(-torch.square(_rms(q_err) / 0.22))
    tilt = torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=-1)
    stillness = torch.exp(-torch.square(tilt / 0.20))
    return posture * stillness * env.release_metrics.decided


def settle_base_velocity_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Damp residual body motion once the ball has left the hand."""
    robot: Articulation = env.scene["robot"]
    linear = torch.linalg.vector_norm(robot.data.root_lin_vel_b, dim=-1)
    angular = torch.linalg.vector_norm(robot.data.root_ang_vel_b, dim=-1)
    return (linear.square() + 0.25 * angular.square()) * env.release_metrics.decided


def settle_arm_return_reward(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Bring the throwing arm back in, so the CoM stops being pulled sideways."""
    robot: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    q_err = robot.data.joint_pos[:, joint_ids] - robot.data.default_joint_pos[:, joint_ids]
    return torch.exp(-torch.square(_rms(q_err) / 0.30)) * env.release_metrics.decided


def upright_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    robot: Articulation = env.scene["robot"]
    tilt = torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=-1)
    return torch.exp(-torch.square(tilt / 0.12))


def root_height_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    robot: Articulation = env.scene["robot"]
    target = robot.data.default_root_state[:, 2]
    return torch.exp(-torch.square((robot.data.root_pos_w[:, 2] - target) / 0.08))


def base_motion_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    robot: Articulation = env.scene["robot"]
    linear = torch.linalg.vector_norm(robot.data.root_lin_vel_b, dim=-1)
    angular = torch.linalg.vector_norm(robot.data.root_ang_vel_b, dim=-1)
    return linear.square() + 0.25 * angular.square()


def fall_penalty(env: ManagerBasedRLEnv, min_height: float = 0.85, max_tilt: float = 0.45) -> torch.Tensor:
    robot: Articulation = env.scene["robot"]
    tilt_angle = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)).abs()
    return ((robot.data.root_pos_w[:, 2] < min_height) | (tilt_angle > max_tilt)).float()


def update_release_trial(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Update trial state before the termination and reward managers run."""
    ball: RigidObject = env.scene["ball"]
    robot: Articulation = env.scene["robot"]
    force = ball_contact_force(env).squeeze(-1)
    time = env.episode_length_buf.float() * env.step_dt
    palm_id = robot.find_bodies("L_palm")[0][0]
    palm_pos = robot.data.body_pos_w[:, palm_id]
    palm_quat = robot.data.body_quat_w[:, palm_id]
    local_pos = quat_apply_inverse(palm_quat, ball.data.root_pos_w - palm_pos)
    local_vel = quat_apply_inverse(
        palm_quat,
        ball.data.root_lin_vel_w - robot.data.body_lin_vel_w[:, palm_id],
    )
    target = torch.tensor(BALL_LOCAL_GRASP_POS, device=env.device)
    hold_displacement = torch.linalg.vector_norm(local_pos - target, dim=-1)
    hold_speed = torch.linalg.vector_norm(local_vel, dim=-1)
    env.release_metrics.update(
        time,
        ball.data.root_pos_w,
        ball.data.root_lin_vel_w,
        force,
        hold_displacement=hold_displacement,
        hold_speed=hold_speed,
    )
    # A successful trial is deliberately *not* terminated here: the episode runs
    # on for POST_TOSS_SETTLE_S so the full flight is visible and the body has to
    # keep its balance after the toss.  That tail ends via the time-out term,
    # which bootstraps the value function instead of treating it as a terminal.
    # Failures still reset immediately -- there is nothing left to learn from a
    # dropped ball, and the scoring deadline already marks a stalled trial failed.
    return env.release_metrics.failed


def open_hand_reward(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Articulation = env.scene[robot_cfg.name]
    joint_ids = robot_cfg.joint_ids
    open_targets = torch.tensor(
        [-0.10, 0.30, -0.05, 0.03, 0.05, 0.05, -0.03, 0.05, -0.03, 0.05],
        device=env.device,
    )
    q = robot.data.joint_pos[:, joint_ids]
    err = torch.linalg.vector_norm(q - open_targets, dim=-1)
    return torch.exp(-torch.square(err / 0.4)) * (_phase(env) > 0.0) * ~env.release_metrics.decided
