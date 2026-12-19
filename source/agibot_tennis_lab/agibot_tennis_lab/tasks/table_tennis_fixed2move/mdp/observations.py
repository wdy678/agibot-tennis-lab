"""Motion-tracking and racket-target observations for table tennis."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.utils.math import (
    matrix_from_quat,
    quat_apply_inverse,
    quat_unique,
    subtract_frame_transforms,
    yaw_quat,
)

from .commands import MotionCommand, RacketTargetCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


def robot_anchor_ori_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    # 基座的世界坐标系下的朝向
    command: MotionCommand = env.command_manager.get_term(command_name)
    mat = matrix_from_quat(command.robot_anchor_quat_w)
    return mat[..., :2].reshape(mat.shape[0], -1)


def robot_body_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    # 身体在基座坐标系下的位置
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    pos_b, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )

    return pos_b.view(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    # 身体在基座坐标系下的朝向
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    _, ori_b = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(mat.shape[0], -1)


def motion_anchor_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    # 参考锚点在基座坐标系下的位置
    command: MotionCommand = env.command_manager.get_term(command_name)

    pos, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )

    return pos.view(env.num_envs, -1)


def motion_anchor_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    # 参考锚点在基座坐标系下的朝向
    command: MotionCommand = env.command_manager.get_term(command_name)

    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(mat.shape[0], -1)


def _cmd(env: ManagerBasedRLEnv, command_name: str) -> RacketTargetCommand:
    command: RacketTargetCommand = env.command_manager.get_term(command_name)
    command.refresh_racket_state()
    return command


def robot_body_quat_b(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    # 身体在基座坐标系下的朝向
    command: MotionCommand = env.command_manager.get_term(command_name)
    num_bodies = len(command.cfg.body_names)
    _, body_quat_b = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )
    return quat_unique(body_quat_b).reshape(env.num_envs, -1)


def racket_target_vel_w(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    # 目标球拍在世界坐标系下的速度
    return _cmd(env, command_name).racket_target_vel_w


def _time_to_strike_noise_scale(command: RacketTargetCommand, decay_power: float) -> torch.Tensor:
    # 返回从挥拍开始到击球时刻逐渐衰减的噪声尺度
    time_to_strike = command.time_to_strike.clamp(min=0.0)
    strike_duration_s = command.strike_duration_s.clamp(min=1.0e-6)
    phase = (time_to_strike / strike_duration_s).clamp(min=0.0, max=1.0)
    return phase.pow(decay_power)


def racket_target_vel_w_dynamic_noise(
    env: ManagerBasedRLEnv,
    command_name: str,
    noise_max: float = 0.05,
    decay_power: float = 2.0,
) -> torch.Tensor:
    # 叠加截断高斯目标速度噪声，击球时刻归零
    cmd = _cmd(env, command_name)
    clean_vel = cmd.racket_target_vel_w
    bound = noise_max * _time_to_strike_noise_scale(cmd, decay_power).unsqueeze(-1)
    noise = (torch.randn_like(clean_vel) * bound).clamp(min=-bound, max=bound)
    return clean_vel + noise


def time_to_strike(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    # 目标击球时间
    return _cmd(env, command_name).time_to_strike.unsqueeze(-1)


def time_to_strike_dynamic_noise(
    env: ManagerBasedRLEnv,
    command_name: str,
    noise_max: float = 0.02,
    decay_power: float = 2.0,
) -> torch.Tensor:
    # 叠加截断高斯时序噪声，击球时刻归零
    cmd = _cmd(env, command_name)
    clean_time = cmd.time_to_strike.unsqueeze(-1)
    bound = noise_max * _time_to_strike_noise_scale(cmd, decay_power).unsqueeze(-1)
    noise = (torch.randn_like(clean_time) * bound).clamp(min=-bound, max=bound)
    return clean_time + noise


def racket_pos_b(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    # 球拍在基座坐标系下的位置
    cmd = _cmd(env, command_name)
    return quat_apply_inverse(yaw_quat(cmd.base_quat_w), cmd.racket_pos_w - cmd.base_pos_w)


def racket_lin_vel_w(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    # 球拍在世界坐标系下的线速度
    return _cmd(env, command_name).racket_lin_vel_w


def episode_time_left(env: ManagerBasedRLEnv) -> torch.Tensor:
    # 回合剩余时间
    left = (env.max_episode_length - env.episode_length_buf).float() * env.step_dt
    return left.unsqueeze(-1)


def base_forward_vector(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    # 基座前向向量
    cmd = _cmd(env, command_name)
    mat = matrix_from_quat(cmd.base_quat_w)
    forward_xy = mat[:, :2, 0]  # 旋转矩阵 X 列, 取 XY
    return forward_xy / (torch.norm(forward_xy, dim=-1, keepdim=True) + 1e-8)


def racket_target_pos(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    # 目标球拍在世界坐标系下的位置
    cmd = _cmd(env, command_name)
    return cmd.racket_target_pos_w - cmd.base_pos_w


def racket_target_pos_dynamic_noise(
    env: ManagerBasedRLEnv,
    command_name: str,
    y_noise_max: float = 0.02,
    z_noise_max: float = 0.02,
    decay_power: float = 2.0,
) -> torch.Tensor:
    # 叠加截断高斯目标位置 Y/Z 噪声，击球时刻归零
    cmd = _cmd(env, command_name)
    target_pos = cmd.racket_target_pos_w - cmd.base_pos_w
    scale = _time_to_strike_noise_scale(cmd, decay_power)
    noise = torch.zeros_like(target_pos)
    y_bound = y_noise_max * scale
    z_bound = z_noise_max * scale
    noise[:, 1] = (torch.randn_like(y_bound) * y_bound).clamp(min=-y_bound, max=y_bound)
    noise[:, 2] = (torch.randn_like(z_bound) * z_bound).clamp(min=-z_bound, max=z_bound)
    return target_pos + noise


def racket_target_pos_predicted(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    # 返回缓存的每步预测目标位置（相对基座）
    cmd = _cmd(env, command_name)
    return cmd.predicted_racket_target_pos_w - cmd.base_pos_w


def racket_target_vel_w_predicted(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    # 返回缓存的每步预测目标速度
    return _cmd(env, command_name).predicted_racket_target_vel_w


def time_to_strike_predicted(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    # 返回缓存的每步预测击球时间
    return _cmd(env, command_name).predicted_time_to_strike.unsqueeze(-1)


def fixed_station_error_xy(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    # 当前阶段回位目标在世界坐标系下的误差
    cmd = _cmd(env, command_name)
    return cmd.predicted_base_recenter_target_w - cmd.base_pos_w[:, :2]
