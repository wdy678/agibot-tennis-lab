"""Motion-tracking and racket-target rewards for table tennis."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_error_magnitude, quat_from_euler_xyz, yaw_quat

from .commands import MotionCommand, RacketTargetCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _get_body_indexes(command: MotionCommand, body_names: list[str] | None) -> list[int]:
    return [i for i, name in enumerate(command.cfg.body_names) if (body_names is None) or (name in body_names)]


def motion_global_anchor_position_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    # 全局锚点位置误差奖励
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = torch.sum(torch.square(command.anchor_pos_w - command.robot_anchor_pos_w), dim=-1)
    return torch.exp(-error / std**2)


def motion_global_anchor_orientation_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    # 全局锚点朝向误差奖励
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w) ** 2
    return torch.exp(-error / std**2)


def motion_relative_body_position_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None) -> torch.Tensor:
    # 身体在基座坐标系下的位置误差奖励
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_pos_relative_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes]), dim=-1
    )
    return torch.exp(-error.mean(-1) / std**2)


def motion_relative_body_orientation_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None) -> torch.Tensor:
    # 身体在基座坐标系下的朝向误差奖励
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = (
        quat_error_magnitude(command.body_quat_relative_w[:, body_indexes], command.robot_body_quat_w[:, body_indexes])
        ** 2
    )
    return torch.exp(-error.mean(-1) / std**2)


def _strike_window_scale(
    env: ManagerBasedRLEnv,
    timing_command_name: str,
    strike_window_s: float,
    inside_scale: float,
    outside_scale: float,
) -> torch.Tensor:
    timing_command = env.command_manager.get_term(timing_command_name)
    in_window = timing_command.time_to_strike.abs() <= strike_window_s
    return torch.where(
        in_window,
        torch.full((env.num_envs,), inside_scale, device=env.device),
        torch.full((env.num_envs,), outside_scale, device=env.device),
    )


def phase_scaled_motion_relative_body_position_error_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    timing_command_name: str,
    std: float,
    body_names: list[str],
    strike_window_s: float,
    inside_scale: float,
    outside_scale: float,
) -> torch.Tensor:
    # 击球窗口内以降低的模仿权重跟踪所选身体
    reward = motion_relative_body_position_error_exp(env, command_name, std, body_names)
    return reward * _strike_window_scale(
        env, timing_command_name, strike_window_s, inside_scale, outside_scale
    )


def phase_scaled_motion_relative_body_orientation_error_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    timing_command_name: str,
    std: float,
    body_names: list[str],
    strike_window_s: float,
    inside_scale: float,
    outside_scale: float,
) -> torch.Tensor:
    # 击球窗口内以降低的权重跟踪所选身体朝向
    reward = motion_relative_body_orientation_error_exp(env, command_name, std, body_names)
    return reward * _strike_window_scale(
        env, timing_command_name, strike_window_s, inside_scale, outside_scale
    )


def feet_contact_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    # 脚部接触时间奖励
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_air = contact_sensor.compute_first_air(env.step_dt, env.physics_dt)[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_contact_time < threshold) * first_air, dim=-1)
    return reward


def _cmd(env: ManagerBasedRLEnv, command_name: str) -> RacketTargetCommand:
    command: RacketTargetCommand = env.command_manager.get_term(command_name)
    command.refresh_racket_state()
    return command


def racket_position_tracking_exp(env: ManagerBasedRLEnv, command_name: str, std: float, time_window: float = 0.05) -> torch.Tensor:
    # 目标球拍位置跟踪奖励
    cmd = _cmd(env, command_name)
    target_pos_now = cmd.racket_target_pos_w - cmd.racket_target_vel_w * cmd.time_to_strike.unsqueeze(-1)
    error = torch.sum(torch.square(cmd.racket_pos_w - target_pos_now), dim=-1)
    mask = (cmd.time_to_strike.abs() < time_window).float()
    return torch.exp(-error / std**2) * mask


def racket_velocity_tracking_exp(env: ManagerBasedRLEnv, command_name: str, std: float, time_window: float = 0.10) -> torch.Tensor:
    # 目标球拍速度跟踪奖励
    cmd = _cmd(env, command_name)
    error = torch.sum(torch.square(cmd.racket_lin_vel_w - cmd.racket_target_vel_w), dim=-1)
    mask = (cmd.time_to_strike.abs() < time_window).float()
    return torch.exp(-error / std**2) * mask


def racket_normal_tracking_exp(env: ManagerBasedRLEnv, command_name: str, std: float, time_window: float = 0.10) -> torch.Tensor:
    # 目标球拍法线跟踪奖励
    cmd = _cmd(env, command_name)
    vel_dir = cmd.racket_target_vel_w / (torch.norm(cmd.racket_target_vel_w, dim=-1, keepdim=True) + 1e-6)
    cos_ang = torch.sum(cmd.racket_normal_w * vel_dir, dim=-1).abs().clamp(0.0, 1.0)
    angle = torch.acos(cos_ang)
    mask = (cmd.time_to_strike.abs() < time_window).float()
    return torch.exp(-(angle**2) / std**2) * mask


def racket_joint_tracking_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    pos_std: float,
    vel_std: float,
    normal_std: float,
    time_window: float = 0.30,
) -> torch.Tensor:
    """Jointly shape strike position, velocity and normal without allowing one objective to dominate."""
    cmd = _cmd(env, command_name)
    target_pos_now = cmd.racket_target_pos_w - cmd.racket_target_vel_w * cmd.time_to_strike.unsqueeze(-1)
    pos_error_sq = torch.sum(torch.square(cmd.racket_pos_w - target_pos_now), dim=-1)
    vel_error_sq = torch.sum(torch.square(cmd.racket_lin_vel_w - cmd.racket_target_vel_w), dim=-1)
    vel_dir = cmd.racket_target_vel_w / (torch.norm(cmd.racket_target_vel_w, dim=-1, keepdim=True) + 1e-6)
    cos_ang = torch.sum(cmd.racket_normal_w * vel_dir, dim=-1).abs().clamp(0.0, 1.0)
    normal_error = torch.acos(cos_ang)
    normalized_error = (
        pos_error_sq / pos_std**2
        + vel_error_sq / vel_std**2
        + normal_error.square() / normal_std**2
    ) / 3.0
    mask = (cmd.time_to_strike.abs() < time_window).float()
    return torch.exp(-normalized_error) * mask


def racket_strike_success_bonus(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    # 目标击球成功奖励
    cmd = _cmd(env, command_name)
    pos_error = torch.norm(cmd.racket_pos_w - cmd.racket_target_pos_w, dim=-1)
    vel_error = torch.norm(cmd.racket_lin_vel_w - cmd.racket_target_vel_w, dim=-1)
    vel_dir = cmd.racket_target_vel_w / (torch.norm(cmd.racket_target_vel_w, dim=-1, keepdim=True) + 1e-6)
    normal_cos = torch.sum(cmd.racket_normal_w * vel_dir, dim=-1).abs().clamp(0.0, 1.0)
    normal_error_deg = torch.acos(normal_cos) * (180.0 / torch.pi)
    exact_strike = cmd.time_to_strike.abs() <= (0.5 * env.step_dt + 1e-6)
    success = (
        exact_strike
        & (pos_error < cmd.cfg.strike_success_pos_thresh)
        & (vel_error < cmd.cfg.strike_success_vel_thresh)
        & (normal_error_deg < cmd.cfg.strike_success_normal_thresh_deg)
    )
    return success.float()


def fixed_station_recentering_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    # 固定站位点在世界坐标系下的误差奖励
    cmd = _cmd(env, command_name)
    error = torch.sum(torch.square(cmd.base_pos_w[:, :2] - cmd.fixed_station_w), dim=-1)
    return torch.exp(-error / std**2) * cmd.pre_strike.float()


def standing_upright_exp(env: ManagerBasedRLEnv, std: float = 0.15) -> torch.Tensor:
    """Reward an upright pelvis without referring to a swing command."""
    robot = env.scene["robot"]
    tilt_sin = torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=-1)
    return torch.exp(-torch.square(tilt_sin / std))


def standing_height_exp(env: ManagerBasedRLEnv, std: float = 0.06) -> torch.Tensor:
    """Reward the nominal standing pelvis height."""
    robot = env.scene["robot"]
    error = robot.data.root_pos_w[:, 2] - robot.data.default_root_state[:, 2]
    return torch.exp(-torch.square(error / std))


def standing_station_exp(env: ManagerBasedRLEnv, std: float = 0.12) -> torch.Tensor:
    """Reward staying at the environment origin in the horizontal plane."""
    robot = env.scene["robot"]
    error = robot.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    return torch.exp(-torch.sum(error.square(), dim=-1) / std**2)


def base_motion_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize translational and rotational motion during the standing stage."""
    robot = env.scene["robot"]
    linear = torch.sum(robot.data.root_lin_vel_w.square(), dim=-1)
    angular = torch.sum(robot.data.root_ang_vel_w.square(), dim=-1)
    return linear + 0.25 * angular


def follow_through_recovery(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    std: float = 0.3,
    station_std: float = 0.1,
    contact_force_threshold: float = 100.0,
) -> torch.Tensor:
    # 击球后恢复奖励
    cmd = _cmd(env, command_name)
    base_speed_xy = cmd.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
    calm = torch.exp(-torch.square(base_speed_xy / std))
    
    station_error = (cmd.base_pos_w[:, :2] - cmd.fixed_station_w).norm(dim=-1)
    at_station = torch.exp(-torch.square(station_error / station_std))

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_force_history = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    feet_contact_fraction = (
        (contact_force_history.norm(dim=-1).amax(dim=1) > contact_force_threshold).float().mean(dim=-1)
    )
    post_strike = (~cmd.pre_strike) & (~cmd.strike_window)
    return calm * at_station * feet_contact_fraction * post_strike.float()


def feet_upright_when_in_contact_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    std: float,
    contact_force_threshold: float,
) -> torch.Tensor:
    # 奖励受载脚部的局部 +Z 轴与世界 +Z 轴对齐
    if std <= 0.0:
        raise ValueError(f"std must be positive, got {std}.")

    asset = env.scene[asset_cfg.name]
    foot_quat_w = asset.data.body_quat_w[:, asset_cfg.body_ids]
    if foot_quat_w.shape[1] != 2:
        raise ValueError(
            "feet_upright_when_in_contact_exp requires exactly two selected foot bodies, "
            f"got {foot_quat_w.shape[1]}."
        )

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_force_history = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    if contact_force_history.shape[2] != 2:
        raise ValueError(
            "feet_upright_when_in_contact_exp requires exactly two selected contact bodies, "
            f"got {contact_force_history.shape[2]}."
        )

    foot_up_b = torch.zeros_like(foot_quat_w[..., :3])
    foot_up_b[..., 2] = 1.0
    foot_up_w = quat_apply(foot_quat_w, foot_up_b)
    tilt_angle = torch.acos(foot_up_w[..., 2].clamp(-1.0, 1.0))
    upright = torch.exp(-tilt_angle.square() / std**2)

    loaded = contact_force_history.norm(dim=-1).amax(dim=1) > contact_force_threshold
    return (upright * loaded.float()).mean(dim=-1)


def feet_lateral_stance_width_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    min_width: float,
    max_width: float,
) -> torch.Tensor:
    # 惩罚机器人偏航坐标系下超出安全区间的左右脚间距
    if min_width < 0.0 or max_width < min_width:
        raise ValueError(f"Expected 0 <= min_width <= max_width, got [{min_width}, {max_width}].")

    asset = env.scene[asset_cfg.name]
    foot_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids]
    if foot_pos_w.shape[1] != 2:
        raise ValueError(
            "feet_lateral_stance_width_penalty requires exactly two selected foot bodies, "
            f"got {foot_pos_w.shape[1]}."
        )

    foot_delta_w = foot_pos_w[:, 1] - foot_pos_w[:, 0]
    foot_delta_yaw = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), foot_delta_w)
    lateral_width = foot_delta_yaw[:, 1].abs()

    too_narrow = (min_width - lateral_width).clamp(min=0.0)
    too_wide = (lateral_width - max_width).clamp(min=0.0)
    return too_narrow.square() + too_wide.square()


def knee_joint_position_band_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    min_position: float,
    max_position: float,
) -> torch.Tensor:
    # 惩罚实际膝盖位置超出期望屈曲区间
    if min_position < 0.0 or max_position < min_position:
        raise ValueError(f"Expected 0 <= min_position <= max_position, got [{min_position}, {max_position}].")

    asset = env.scene[asset_cfg.name]
    knee_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    if knee_pos.shape[1] != 2:
        raise ValueError(
            "knee_joint_position_band_penalty requires exactly two selected knee joints, "
            f"got {knee_pos.shape[1]}."
        )

    too_extended = (min_position - knee_pos).clamp(min=0.0)
    too_flexed = (knee_pos - max_position).clamp(min=0.0)
    return torch.sum(too_extended.square() + too_flexed.square(), dim=-1)


def base_yaw_alignment(env: ManagerBasedRLEnv, command_name: str, std: float, time_window: float = 0.1) -> torch.Tensor:
    # 基座朝向对齐奖励
    cmd = _cmd(env, command_name)
    current_yaw_quat = yaw_quat(cmd.base_quat_w)
    target_yaw = torch.full((env.num_envs,), 0.0, device=env.device)
    target_yaw_quat = yaw_quat(quat_from_euler_xyz(
        torch.zeros_like(target_yaw),
        torch.zeros_like(target_yaw),
        target_yaw,
    ))
    yaw_error = quat_error_magnitude(current_yaw_quat, target_yaw_quat)
    mask = (cmd.time_to_strike.abs() >= time_window).float()
    return torch.exp(-yaw_error**2 / std**2) * mask


def joint_asymmetry_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    pair_signs: tuple[float, ...],
    command_name: str,
) -> torch.Tensor:
    # 惩罚有序左右关节对偏离带符号的对称性
    asset = env.scene[asset_cfg.name]
    pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    if pos.shape[1] % 2 != 0:
        raise ValueError(
            f"joint_asymmetry_l1 requires an even number of joints (left/right pairs), "
            f"got {pos.shape[1]}."
        )

    num_pairs = pos.shape[1] // 2
    if len(pair_signs) != num_pairs:
        raise ValueError(
            f"joint_asymmetry_l1 requires one sign per joint pair, got {len(pair_signs)} signs for {num_pairs} pairs."
        )
    if any(sign not in (-1.0, 1.0) for sign in pair_signs):
        raise ValueError(f"joint_asymmetry_l1 pair_signs must contain only -1 or +1, got {pair_signs}.")

    left = pos[:, 0::2]
    right = pos[:, 1::2]
    signs = torch.tensor(pair_signs, device=pos.device, dtype=pos.dtype)
    asymmetry = torch.sum(torch.abs(left - signs * right), dim=1)

    cmd = _cmd(env, command_name)
    post_strike = (~cmd.pre_strike) & (~cmd.strike_window)
    return asymmetry * post_strike.float()


def post_strike_feet_slide(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    contact_threshold: float = 1.0,
) -> torch.Tensor:
    # 惩罚击球后脚部受载时的水平与垂直脚部运动
    command: MotionCommand = env.command_manager.get_term(command_name)
    robot = env.scene[command.cfg.asset_name]

    foot_vel = robot.data.body_lin_vel_w[:, sensor_cfg.body_ids]
    foot_speed_sq = torch.sum(foot_vel.square(), dim=-1)

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_force_history = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    contact_force = contact_force_history.norm(dim=-1).amax(dim=1)
    is_contact = (contact_force > contact_threshold).float()

    slide = torch.sum(foot_speed_sq * is_contact, dim=-1)
    return -slide * command.post_strike_hold_active.float()


def post_strike_projected_gravity(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
) -> torch.Tensor:
    # 用投影重力向量惩罚击球后的躯干倾斜
    if std <= 0.0:
        raise ValueError(f"std must be positive, got {std}.")

    command: MotionCommand = env.command_manager.get_term(command_name)
    robot = env.scene[command.cfg.asset_name]
    gravity_z = robot.data.projected_gravity_b[:, 2].abs().clamp(max=0.9999)
    tilt_angle = torch.acos(gravity_z)
    error = tilt_angle.square() / std**2
    return -error * command.post_strike_hold_active.float()


def post_strike_base_height(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
) -> torch.Tensor:
    # 奖励在终止帧开始后保持所记录的根部高度
    if std <= 0.0:
        raise ValueError(f"std must be positive, got {std}.")

    command: MotionCommand = env.command_manager.get_term(command_name)
    robot = env.scene[command.cfg.asset_name]
    error = torch.square(robot.data.root_pos_w[:, 2] - command.post_strike_hold_base_height)
    return torch.exp(-error / std**2) * command.post_strike_hold_active.float()


def post_strike_base_ang_vel(
    env: ManagerBasedRLEnv,
    command_name: str,
) -> torch.Tensor:
    # 惩罚击球后的基座角速度
    command: MotionCommand = env.command_manager.get_term(command_name)
    robot = env.scene[command.cfg.asset_name]
    angular_velocity_l2 = torch.sum(robot.data.root_ang_vel_b.square(), dim=-1)
    return -angular_velocity_l2 * command.post_strike_hold_active.float()


def post_strike_base_lin_vel_z(
    env: ManagerBasedRLEnv,
    command_name: str,
) -> torch.Tensor:
    # 惩罚击球后的基座垂直速度
    command: MotionCommand = env.command_manager.get_term(command_name)
    robot = env.scene[command.cfg.asset_name]
    linear_velocity_z_l2 = robot.data.root_lin_vel_w[:, 2].square()
    return -linear_velocity_z_l2 * command.post_strike_hold_active.float()


def post_strike_joint_vel(
    env: ManagerBasedRLEnv,
    command_name: str,
) -> torch.Tensor:
    # 惩罚击球后的全身关节速度
    command: MotionCommand = env.command_manager.get_term(command_name)
    robot = env.scene[command.cfg.asset_name]
    joint_velocity_l2 = torch.sum(robot.data.joint_vel.square(), dim=-1)
    return -joint_velocity_l2 * command.post_strike_hold_active.float()
