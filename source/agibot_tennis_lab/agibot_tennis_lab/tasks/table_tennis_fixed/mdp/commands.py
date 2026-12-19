from __future__ import annotations

import math
import numpy as np
import os
import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
import isaaclab.sim as sim_utils
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.sim.spawners.from_files import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import (
    matrix_from_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_mul,
    sample_uniform,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class MotionLoader:
    """Loads two compatible motion clips into a segmented time axis."""

    _REQUIRED_KEYS = (
        "fps",
        "joint_pos",
        "joint_vel",
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
    )

    def __init__(self, motion_file: str | Sequence[str], body_indexes, device: str = "cpu"):
        motion_files = [motion_file] if isinstance(motion_file, str) else list(motion_file)
        if not motion_files:
            raise ValueError("MotionLoader requires at least one motion file.")

        clips: list[dict[str, np.ndarray]] = []
        fps: float | None = None
        joint_width: int | None = None
        body_width: int | None = None
        for file_path in motion_files:
            if not os.path.isfile(file_path):
                raise FileNotFoundError(f"Invalid motion file path: {file_path}")
            with np.load(file_path) as data:
                missing = [key for key in self._REQUIRED_KEYS if key not in data]
                if missing:
                    raise ValueError(f"Motion NPZ '{file_path}' is missing required keys: {missing}.")
                clip = {key: np.asarray(data[key]) for key in self._REQUIRED_KEYS}

            fps_value = float(np.asarray(clip["fps"]).reshape(-1)[0])
            if not np.isfinite(fps_value) or fps_value <= 0.0:
                raise ValueError(f"Motion NPZ '{file_path}' has invalid fps: {clip['fps']}.")
            if fps is None:
                fps = fps_value
            elif not np.isclose(fps, fps_value):
                raise ValueError(f"Motion clips must share fps, got {fps} and {fps_value} in '{file_path}'.")

            time_steps = clip["joint_pos"].shape[0] if clip["joint_pos"].ndim == 2 else 0
            if time_steps < 2:
                raise ValueError(f"Motion NPZ '{file_path}' must contain at least two frames.")
            if clip["joint_vel"].shape != clip["joint_pos"].shape:
                raise ValueError(f"Motion NPZ '{file_path}' joint_pos and joint_vel shapes differ.")
            expected_shapes = {
                "body_pos_w": (time_steps, 3),
                "body_quat_w": (time_steps, 4),
                "body_lin_vel_w": (time_steps, 3),
                "body_ang_vel_w": (time_steps, 3),
            }
            for key, (expected_t, expected_last) in expected_shapes.items():
                value = clip[key]
                if value.ndim != 3 or value.shape[0] != expected_t or value.shape[2] != expected_last:
                    raise ValueError(
                        f"Motion NPZ '{file_path}' has invalid {key} shape {value.shape}; "
                        f"expected [T, bodies, {expected_last}] with T={expected_t}."
                    )
            if not all(np.isfinite(value).all() for value in clip.values() if value.dtype.kind in "fiu"):
                raise ValueError(f"Motion NPZ '{file_path}' contains non-finite values.")

            this_joint_width = clip["joint_pos"].shape[1]
            this_body_width = clip["body_pos_w"].shape[1]
            if any(clip[key].shape[1] != this_body_width for key in expected_shapes):
                raise ValueError(f"Motion NPZ '{file_path}' body-state arrays have incompatible body widths.")
            if joint_width is None:
                joint_width, body_width = this_joint_width, this_body_width
            elif joint_width != this_joint_width or body_width != this_body_width:
                raise ValueError(
                    f"Motion clips must share joint/body widths; expected ({joint_width}, {body_width}), "
                    f"got ({this_joint_width}, {this_body_width}) in '{file_path}'."
                )
            clips.append(clip)

        max_body_index = int(torch.as_tensor(body_indexes).max().item()) if len(body_indexes) else -1
        if body_width is None or max_body_index >= body_width:
            raise ValueError(
                f"Motion body arrays contain {body_width} bodies but requested articulation index is {max_body_index}."
            )

        if fps is None:
            raise RuntimeError("MotionLoader did not load a clip fps.")
        self.fps = fps
        self._body_indexes = body_indexes
        self.clip_files = tuple(motion_files)
        self.num_segments = len(clips)
        segment_lengths = [clip["joint_pos"].shape[0] for clip in clips]
        self.seg_len = torch.tensor(segment_lengths, dtype=torch.long, device=device)
        self.seg_start = torch.cat(
            [torch.zeros(1, dtype=torch.long, device=device), self.seg_len.cumsum(dim=0)[:-1]]
        )
        self.joint_pos = torch.tensor(
            np.concatenate([clip["joint_pos"] for clip in clips], axis=0), dtype=torch.float32, device=device
        )
        self.joint_vel = torch.tensor(
            np.concatenate([clip["joint_vel"] for clip in clips], axis=0), dtype=torch.float32, device=device
        )
        self._body_pos_w = torch.tensor(
            np.concatenate([clip["body_pos_w"] for clip in clips], axis=0), dtype=torch.float32, device=device
        )
        self._body_quat_w = torch.tensor(
            np.concatenate([clip["body_quat_w"] for clip in clips], axis=0), dtype=torch.float32, device=device
        )
        self._body_lin_vel_w = torch.tensor(
            np.concatenate([clip["body_lin_vel_w"] for clip in clips], axis=0), dtype=torch.float32, device=device
        )
        self._body_ang_vel_w = torch.tensor(
            np.concatenate([clip["body_ang_vel_w"] for clip in clips], axis=0), dtype=torch.float32, device=device
        )
        self.time_step_total = self.joint_pos.shape[0]

    def segment_end(self, clip_ids: torch.Tensor) -> torch.Tensor:
        return self.seg_start[clip_ids] + self.seg_len[clip_ids]

    def strike_step(self, clip_ids: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
        local_step = torch.round(phases * (self.seg_len[clip_ids] - 1).float()).long()
        return self.seg_start[clip_ids] + local_step

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, self._body_indexes]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, self._body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, self._body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, self._body_indexes]


class MotionCommand(CommandTerm):
    cfg: MotionCommandCfg

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body_name)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0], dtype=torch.long, device=self.device
        )

        self.motion = MotionLoader(self.cfg.motion_file, self.body_indexes, device=self.device)
        motion_joint_names = self.cfg.joint_names if self.cfg.joint_names is not None else self.robot.joint_names
        motion_joint_ids = self.robot.find_joints(motion_joint_names, preserve_order=True)[0]
        self.motion_joint_ids = torch.tensor(motion_joint_ids, dtype=torch.long, device=self.device)
        if self.motion_joint_ids.numel() != self.motion.joint_pos.shape[1]:
            raise ValueError(
                "Motion joint width does not match configured joint_names: "
                f"{self.motion.joint_pos.shape[1]} != {self.motion_joint_ids.numel()}."
            )
        hold_min, hold_max = self.cfg.post_strike_hold_time_range
        if not (math.isfinite(hold_min) and math.isfinite(hold_max)):
            raise ValueError("post_strike_hold_time_range values must be finite.")
        if hold_min < 0.0 or hold_max < hold_min:
            raise ValueError(
                "post_strike_hold_time_range must satisfy 0.0 <= minimum <= maximum, "
                f"got {self.cfg.post_strike_hold_time_range}."
            )
        if len(self.cfg.strike_phase_per_clip) != self.motion.num_segments:
            raise ValueError(
                "strike_phase_per_clip must contain one phase per motion clip; "
                f"got {len(self.cfg.strike_phase_per_clip)} for {self.motion.num_segments} clips."
            )
        self._strike_phase_per_clip = torch.tensor(
            self.cfg.strike_phase_per_clip, dtype=torch.float32, device=self.device
        )
        if torch.any((self._strike_phase_per_clip < 0.0) | (self._strike_phase_per_clip > 1.0)):
            raise ValueError("strike_phase_per_clip values must lie in [0, 1].")
        if self.motion.num_segments == 2 and (
            not torch.equal(self.motion.seg_len, self.motion.seg_len[:1].expand_as(self.motion.seg_len))
            or not torch.equal(self._strike_phase_per_clip, self._strike_phase_per_clip[:1].expand_as(self._strike_phase_per_clip))
        ):
            raise ValueError(
                "Phase-preserving forehand/backhand switching requires equal clip lengths and strike phases."
            )
        if not math.isfinite(self.cfg.default_pose_reset_probability) or not 0.0 <= self.cfg.default_pose_reset_probability <= 1.0:
            raise ValueError(
                "default_pose_reset_probability must be finite and lie in [0, 1], "
                f"got {self.cfg.default_pose_reset_probability}."
            )
        if self.cfg.post_strike_cutoff_time_range is not None:
            cutoff_min, cutoff_max = self.cfg.post_strike_cutoff_time_range
            if not (math.isfinite(cutoff_min) and math.isfinite(cutoff_max)):
                raise ValueError("post_strike_cutoff_time_range values must be finite.")
            if cutoff_min > cutoff_max or cutoff_max > 0.0:
                raise ValueError(
                    "post_strike_cutoff_time_range must satisfy minimum <= maximum <= 0.0, "
                    f"got {self.cfg.post_strike_cutoff_time_range}."
                )
        if not math.isfinite(self.cfg.post_strike_cutoff_hold_probability) or not (
            0.0 <= self.cfg.post_strike_cutoff_hold_probability <= 1.0
        ):
            raise ValueError(
                "post_strike_cutoff_hold_probability must be finite and lie in [0, 1], "
                f"got {self.cfg.post_strike_cutoff_hold_probability}."
            )
        if self.cfg.initial_time_to_strike_range is not None:
            initial_min, initial_max = self.cfg.initial_time_to_strike_range
            if not (math.isfinite(initial_min) and math.isfinite(initial_max)):
                raise ValueError("initial_time_to_strike_range values must be finite.")
            if initial_min < 0.0 or initial_max < initial_min:
                raise ValueError(
                    "initial_time_to_strike_range must satisfy 0.0 <= minimum <= maximum, "
                    f"got {self.cfg.initial_time_to_strike_range}."
                )
            min_lead_steps = math.ceil(initial_min / self._env.step_dt - 1e-6)
            max_lead_steps = math.floor(initial_max / self._env.step_dt + 1e-6)
            if min_lead_steps > max_lead_steps:
                raise ValueError(
                    "initial_time_to_strike_range does not contain a realizable control step for "
                    f"step_dt={self._env.step_dt}: {self.cfg.initial_time_to_strike_range}."
                )
            clip_ids = torch.arange(self.motion.num_segments, device=self.device)
            strike_steps = self.motion.strike_step(clip_ids, self._strike_phase_per_clip)
            available_lead_steps = strike_steps - self.motion.seg_start
            if torch.any(max_lead_steps > available_lead_steps):
                raise ValueError(
                    "initial_time_to_strike_range exceeds the available pre-strike duration of at least one motion clip."
                )

        self.clip_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.time_steps = self.motion.seg_start[self.clip_id].clone()
        self.post_strike_hold_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.post_strike_hold_total_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.post_strike_cutoff_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.post_strike_hold_base_height = torch.zeros(self.num_envs, device=self.device)
        self.post_strike_hold_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._sample_post_strike_hold_steps(torch.arange(self.num_envs, device=self.device))
        # One-control-step event consumed by dependent commands after a non-teleport clip transition.
        self.just_resampled = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0

    @property
    def command(self) -> torch.Tensor:  # TODO Consider again if this is the best observation
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion.joint_pos[self.time_steps]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion.joint_vel[self.time_steps]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self.motion.body_pos_w[self.time_steps] + self._env.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.time_steps]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.time_steps]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.time_steps]

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self.motion.body_pos_w[self.time_steps, self.motion_anchor_body_index] + self._env.scene.env_origins

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.robot_anchor_body_index]

    def _sample_clip_ids(self, env_ids: torch.Tensor) -> None:
        if self.motion.num_segments == 1:
            self.clip_id[env_ids] = 0
        else:
            self.clip_id[env_ids] = torch.randint(
                self.motion.num_segments, (env_ids.numel(),), dtype=torch.long, device=self.device
            )

    def set_active_clip_preserving_phase(self, env_ids: torch.Tensor, clip_ids: torch.Tensor) -> torch.Tensor:
        # 在当前局部帧切换参考片段，不开启新的挥拍
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).flatten()
        clip_ids = torch.as_tensor(clip_ids, dtype=torch.long, device=self.device).flatten()
        if env_ids.numel() != clip_ids.numel():
            raise ValueError("env_ids and clip_ids must have the same length.")
        if torch.any((clip_ids < 0) | (clip_ids >= self.motion.num_segments)):
            raise ValueError("Requested motion clip ID is out of range.")

        old_clip_ids = self.clip_id[env_ids]
        changed = old_clip_ids != clip_ids
        changed_env_ids = env_ids[changed]
        if changed_env_ids.numel() == 0:
            return changed

        old_clip_ids = old_clip_ids[changed]
        new_clip_ids = clip_ids[changed]
        local_steps = self.time_steps[changed_env_ids] - self.motion.seg_start[old_clip_ids]
        cutoff_local_steps = self.post_strike_cutoff_steps[changed_env_ids] - self.motion.seg_start[old_clip_ids]
        self.clip_id[changed_env_ids] = new_clip_ids
        self.time_steps[changed_env_ids] = self.motion.seg_start[new_clip_ids] + local_steps
        self.post_strike_cutoff_steps[changed_env_ids] = self.motion.seg_start[new_clip_ids] + cutoff_local_steps
        return changed

    def refresh_reference_state(self) -> None:
        # 推进片段或切换片段后刷新参考身体目标
        anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        self.body_quat_relative_w = self.body_quat_w
        self.body_pos_relative_w = robot_anchor_pos_w_repeat + (self.body_pos_w - anchor_pos_w_repeat)

    def _sample_post_strike_hold_steps(self, env_ids: torch.Tensor) -> None:
        # 采样每次挥拍的终止帧保持时长（控制步数）
        if env_ids.numel() == 0:
            return
        hold_min, hold_max = self.cfg.post_strike_hold_time_range
        hold_seconds = hold_min + torch.rand(env_ids.numel(), device=self.device) * (hold_max - hold_min)
        self.post_strike_hold_total_steps[env_ids] = torch.ceil(hold_seconds / self._env.step_dt - 1e-6).long()
        self.post_strike_hold_steps[env_ids] = 0

    def _sample_post_strike_cutoff_steps(self, env_ids: torch.Tensor) -> None:
        # 采样每次挥拍击球后的参考帧，用于开始下一个目标
        if env_ids.numel() == 0:
            return
        if self.cfg.post_strike_cutoff_time_range is None:
            self.post_strike_cutoff_steps[env_ids] = self.motion.segment_end(self.clip_id[env_ids]) - 1
            return

        cutoff_min, cutoff_max = self.cfg.post_strike_cutoff_time_range
        min_delay_steps = math.ceil((-cutoff_max) / self._env.step_dt - 1e-6)
        max_delay_steps = math.floor((-cutoff_min) / self._env.step_dt + 1e-6)
        if min_delay_steps > max_delay_steps:
            raise ValueError(
                "post_strike_cutoff_time_range does not contain a realizable control step for "
                f"step_dt={self._env.step_dt}: {self.cfg.post_strike_cutoff_time_range}."
            )

        delay_steps = torch.randint(min_delay_steps, max_delay_steps + 1, (env_ids.numel(),), device=self.device)
        hold_probability = self.cfg.post_strike_cutoff_hold_probability
        if hold_probability > 0.0:
            hold_env_ids = torch.rand(env_ids.numel(), device=self.device) < hold_probability
            delay_steps[hold_env_ids] = max_delay_steps
        clip_ids = self.clip_id[env_ids]
        strike_steps = self.motion.strike_step(clip_ids, self._strike_phase_per_clip[clip_ids])
        cutoff_steps = strike_steps + delay_steps
        final_steps = self.motion.segment_end(clip_ids) - 1
        if torch.any(cutoff_steps > final_steps):
            raise ValueError(
                "post_strike_cutoff_time_range schedules a frame beyond the end of at least one motion clip."
            )
        self.post_strike_cutoff_steps[env_ids] = cutoff_steps

    def _start_new_swing(self, env_ids: torch.Tensor) -> None:
        # 选择参考片段并初始化其仅由指令维护的单次挥拍状态
        if env_ids.numel() == 0:
            return
        self._sample_clip_ids(env_ids)
        clip_ids = self.clip_id[env_ids]
        if self.cfg.initial_time_to_strike_range is None:
            self.time_steps[env_ids] = self.motion.seg_start[clip_ids]
        else:
            initial_min, initial_max = self.cfg.initial_time_to_strike_range
            min_lead_steps = math.ceil(initial_min / self._env.step_dt - 1e-6)
            max_lead_steps = math.floor(initial_max / self._env.step_dt + 1e-6)
            lead_steps = torch.randint(min_lead_steps, max_lead_steps + 1, (env_ids.numel(),), device=self.device)
            strike_steps = self.motion.strike_step(clip_ids, self._strike_phase_per_clip[clip_ids])
            self.time_steps[env_ids] = strike_steps - lead_steps
        self._sample_post_strike_hold_steps(env_ids)
        self._sample_post_strike_cutoff_steps(env_ids)
        self.post_strike_hold_base_height[env_ids] = 0.0
        self.post_strike_hold_active[env_ids] = False

    def _resample_command(self, env_ids):
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).flatten()
        if env_ids.numel() == 0:
            return
        self._start_new_swing(env_ids)
        self.just_resampled[env_ids] = False

        use_default_pose = torch.rand(env_ids.numel(), device=self.device) < self.cfg.default_pose_reset_probability
        default_pose_ids = env_ids[use_default_pose]

        root_pos = self.body_pos_w[:, 0].clone()
        root_ori = self.body_quat_w[:, 0].clone()
        root_lin_vel = self.body_lin_vel_w[:, 0].clone()
        root_ang_vel = self.body_ang_vel_w[:, 0].clone()
        # Motion files contain the original 31 A3 joints.  Build a full state so
        # extra end-effector joints stay at their configured neutral pose.
        joint_pos = self.robot.data.default_joint_pos.clone()
        joint_vel = self.robot.data.default_joint_vel.clone()
        joint_pos[:, self.motion_joint_ids] = self.joint_pos
        joint_vel[:, self.motion_joint_ids] = self.joint_vel

        if default_pose_ids.numel() > 0:
            default_root = self.robot.data.default_root_state[default_pose_ids]
            root_pos[default_pose_ids] = default_root[:, :3] + self._env.scene.env_origins[default_pose_ids]
            root_ori[default_pose_ids] = default_root[:, 3:7]
            root_lin_vel[default_pose_ids] = 0.0
            root_ang_vel[default_pose_ids] = 0.0
            joint_pos[default_pose_ids] = self.robot.data.default_joint_pos[default_pose_ids]
            joint_vel[default_pose_ids] = 0.0

        range_list = [self.cfg.pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_pos[env_ids] += rand_samples[:, 0:3]
        orientations_delta = quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
        root_ori[env_ids] = quat_mul(orientations_delta, root_ori[env_ids])
        range_list = [self.cfg.velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_lin_vel[env_ids] += rand_samples[:, :3]
        root_ang_vel[env_ids] += rand_samples[:, 3:]

        joint_pos[:, self.motion_joint_ids] += sample_uniform(
            *self.cfg.joint_position_range,
            (joint_pos.shape[0], self.motion_joint_ids.numel()),
            joint_pos.device,
        )
        soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos[env_ids] = torch.clip(
            joint_pos[env_ids], soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1]
        )
        self.robot.write_joint_state_to_sim(joint_pos[env_ids], joint_vel[env_ids], env_ids=env_ids)
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos[env_ids], root_ori[env_ids], root_lin_vel[env_ids], root_ang_vel[env_ids]], dim=-1),
            env_ids=env_ids,
        )

    def _update_command(self):
        self.just_resampled.zero_()

        segment_end = self.motion.segment_end(self.clip_id)
        final_step = segment_end - 1
        swing_boundary_step = torch.minimum(final_step, self.post_strike_cutoff_steps)
        at_swing_boundary = self.time_steps >= swing_boundary_step

        # Advance until the sampled post-strike cutoff, then keep that reference
        # frame active for one interval before transitioning to the next target.
        advancing = ~at_swing_boundary
        self.time_steps[advancing] += 1
        reached_swing_boundary = self.time_steps >= swing_boundary_step
        self.time_steps[reached_swing_boundary] = swing_boundary_step[reached_swing_boundary]

        # Capture the actual root height after the first control interval under
        # the terminal reference. It becomes this environment's hold baseline.
        first_hold_step = at_swing_boundary & (self.post_strike_hold_steps == 0)
        capture_height = first_hold_step & (self.post_strike_hold_total_steps > 0)
        self.post_strike_hold_base_height[capture_height] = self.robot.data.root_pos_w[capture_height, 2]
        self.post_strike_hold_active[capture_height] = True

        # Count only full command intervals spent with the terminal frame already
        # held. A zero-step range preserves the previous immediate wrap behavior.
        holding = at_swing_boundary
        self.post_strike_hold_steps[holding] += 1
        transition = holding & (self.post_strike_hold_steps > self.post_strike_hold_total_steps)
        transition_ids = transition.nonzero(as_tuple=False).flatten()
        if transition_ids.numel() > 0:
            self._start_new_swing(transition_ids)
            self.just_resampled[transition_ids] = True

        self.refresh_reference_state()

    def _update_metrics(self):
        pass

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/current/anchor")
                )

                self.goal_body_visualizers = []
                for name in self.cfg.body_names:
                    self.goal_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/" + name)
                        )
                    )

            self.current_anchor_visualizer.set_visibility(True)
            for i in range(len(self.cfg.body_names)):
                self.goal_body_visualizers[i].set_visibility(True)

        else:
            if hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer.set_visibility(False)
                for i in range(len(self.cfg.body_names)):
                    self.goal_body_visualizers[i].set_visibility(False)

    def _debug_vis_callback(self, event):
        del event
        if not self.robot.is_initialized:
            return

        self.current_anchor_visualizer.visualize(self.robot_anchor_pos_w, self.robot_anchor_quat_w)

        for i in range(len(self.cfg.body_names)):
            self.goal_body_visualizers[i].visualize(self.body_pos_relative_w[:, i], self.body_quat_relative_w[:, i])


@configclass
class MotionCommandCfg(CommandTermCfg):
    """Configuration for the motion command."""

    class_type: type = MotionCommand

    asset_name: str = MISSING # type: ignore

    motion_file: str | list[str] = MISSING # type: ignore
    anchor_body_name: str = MISSING # type: ignore
    body_names: list[str] = MISSING # type: ignore
    joint_names: list[str] | None = None

    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}

    joint_position_range: tuple[float, float] = (-0.52, 0.52)
    strike_phase_per_clip: tuple[float, ...] = ()
    post_strike_hold_time_range: tuple[float, float] = (0.0, 0.0)
    post_strike_cutoff_time_range: tuple[float, float] | None = None
    # Probability of holding the post-strike cutoff at the range's minimum
    # (most-negative / latest) value, e.g. -1.4 s. Otherwise the cutoff is
    # sampled uniformly within post_strike_cutoff_time_range. 0.0 = old uniform
    # behaviour, 1.0 = always hold at the extreme value.
    post_strike_cutoff_hold_probability: float = 0.0
    initial_time_to_strike_range: tuple[float, float] | None = None
    default_pose_reset_probability: float = 0.0

    anchor_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    anchor_visualizer_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)

    body_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    body_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)


@configclass
class RacketTargetCommandCfg(CommandTermCfg):
    class_type: type = MISSING  # type: ignore
    asset_name: str = "robot"
    motion_command_name: str = "motion"
    debug_vis: bool = False
    wrist_body_name: str = MISSING # type: ignore
    mount_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mount_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    mount_normal_axis: int = 1 # 取乒乓球拍的 y 轴作为法向量
    mount_normal_sign: float = 1.0 # 用红色面（正手）击球
    strike_window_s: float = 0.15 # 时间窗口
    strike_success_pos_thresh: float = 0.05 # 击球位置成功阈值
    strike_success_vel_thresh: float = 0.5 # 击球速度成功阈值
    strike_success_normal_thresh_deg: float = 30.0 # 击球法向量成功阈值
    exact_success_decay: float = 0.99
    exact_success_min_count: float = 50.0

    # Uniform target position boxes at strike. X/Y are relative to the fixed
    # station in paired mode (environment origin in legacy single mode); Z is
    # absolute world height. Entries follow clip 0 = forehand, clip 1 = backhand.
    racket_pos_x_ranges_per_clip: tuple[tuple[float, float], ...] = ()
    racket_pos_y_ranges_per_clip: tuple[tuple[float, float], ...] = ()
    racket_pos_z_ranges_per_clip: tuple[tuple[float, float], ...] = ()
    # Fraction of target Y samples drawn from the symmetric edge-biased component.
    racket_y_edge_sampling_ratio: float = 0.0
    # Edge-component concentration; 0 keeps it uniform and larger values favor both bounds.
    racket_y_edge_power: float = 0.0
    # Shared world-frame Cartesian velocity box for every clip.
    racket_vel_x_range: tuple[float, float] = (0.5, 2.0)
    racket_vel_y_range: tuple[float, float] = (-0.5, 0.5)
    racket_vel_z_range: tuple[float, float] = (0.0, 1.0)
    # Per-control-step predicted-target noise presented to the policy.
    predicted_target_pos_y_noise_max: float = 0.02
    predicted_target_pos_z_noise_max: float = 0.02
    predicted_target_vel_noise_max: float = 0.05
    predicted_time_to_strike_noise_max: float = 0.02
    predicted_target_noise_decay_power: float = 2.0

    # Fixed-station and per-clip motion semantics.
    station_offset_xy: tuple[float, float] = (0.0, 0.0)
    swing_sign_per_clip: tuple[float, ...] = ()
    mount_normal_sign_per_clip: tuple[float, ...] = ()

    # Loaded-foot normal debug visualization.
    foot_body_names: tuple[str, ...] = ()
    contact_sensor_name: str = "contact_forces"
    foot_contact_force_threshold: float = 40.0

    # Visualizer configs for debug visualization
    base_target_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/base_target",
        markers={
            "sphere": sim_utils.SphereCfg(
                radius=0.06,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            ),
        },
    )
    racket_velocity_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/racket_velocity",
        markers={
            "arrow": UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/arrow_x.usd",
                scale=(0.2, 0.2, 0.2),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 1.0)),
            ),
        },
    )
    racket_x_axis_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/racket_x_axis",
        markers={
            "arrow": UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/arrow_x.usd",
                scale=(0.2, 0.2, 0.2),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            ),
        },
    )
    foot_normal_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/feet/local_z",
        markers={
            "arrow": UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/arrow_x.usd",
                scale=(0.2, 0.2, 0.3),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
            ),
        },
    )

    def __post_init__(self):
        self.class_type = RacketTargetCommand



class RacketTargetCommand(CommandTerm):
    """Samples desired racket/base targets and computes the actual racket state by FK."""

    cfg: RacketTargetCommandCfg

    def __init__(self, cfg: RacketTargetCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]

        assert cfg.wrist_body_name in self.robot.body_names, (
            f"RacketTargetCommand: wrist body '{cfg.wrist_body_name}' not found on asset '{cfg.asset_name}'."
        )
        self._wrist_body_index = self.robot.find_bodies(cfg.wrist_body_name, preserve_order=True)[0][0]
        if cfg.foot_contact_force_threshold < 0.0:
            raise ValueError(
                f"foot_contact_force_threshold must be non-negative, got {cfg.foot_contact_force_threshold}."
            )
        if not math.isfinite(cfg.racket_y_edge_sampling_ratio) or not 0.0 <= cfg.racket_y_edge_sampling_ratio <= 1.0:
            raise ValueError(
                "racket_y_edge_sampling_ratio must be finite and lie in [0, 1], "
                f"got {cfg.racket_y_edge_sampling_ratio}."
            )
        if not math.isfinite(cfg.racket_y_edge_power) or cfg.racket_y_edge_power < 0.0:
            raise ValueError(
                "racket_y_edge_power must be finite and non-negative, "
                f"got {cfg.racket_y_edge_power}."
            )
        for name, value in (
            ("predicted_target_pos_y_noise_max", cfg.predicted_target_pos_y_noise_max),
            ("predicted_target_pos_z_noise_max", cfg.predicted_target_pos_z_noise_max),
            ("predicted_target_vel_noise_max", cfg.predicted_target_vel_noise_max),
            ("predicted_time_to_strike_noise_max", cfg.predicted_time_to_strike_noise_max),
            ("predicted_target_noise_decay_power", cfg.predicted_target_noise_decay_power),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}.")
        self._foot_body_ids = self.robot.find_bodies(cfg.foot_body_names, preserve_order=True)[0]
        if len(self._foot_body_ids) != 2:
            raise ValueError(
                "RacketTargetCommand requires exactly two configured foot bodies for normal visualization, "
                f"got {len(self._foot_body_ids)}."
            )
        contact_sensor = env.scene.sensors[cfg.contact_sensor_name]
        self._foot_sensor_body_ids = contact_sensor.find_bodies(cfg.foot_body_names, preserve_order=True)[0]
        if len(self._foot_sensor_body_ids) != 2:
            raise ValueError(
                "RacketTargetCommand requires exactly two configured contact bodies for foot normal visualization, "
                f"got {len(self._foot_sensor_body_ids)}."
            )
        self._mount_offset = torch.tensor(cfg.mount_offset, dtype=torch.float32, device=self.device).repeat(
            self.num_envs, 1
        )
        self._mount_quat = torch.tensor(cfg.mount_quat, dtype=torch.float32, device=self.device).repeat(
            self.num_envs, 1
        )

        self._motion_term: MotionCommand | None = None

        # Clean targets are fixed for each swing and remain the reward/metric targets.
        self.racket_target_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.racket_target_vel_w = torch.zeros(self.num_envs, 3, device=self.device)
        # Predicted targets are refreshed once per control step for the policy.
        self.predicted_racket_target_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.predicted_racket_target_vel_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.predicted_time_to_strike = torch.zeros(self.num_envs, device=self.device)
        self._predicted_target_step = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self.base_target_pos_w = torch.zeros(self.num_envs, 2, device=self.device)
        self.fixed_station_w = torch.zeros(self.num_envs, 2, device=self.device)
        self.swing_sign = torch.ones(self.num_envs, device=self.device)
        self._mount_normal_sign = torch.full((self.num_envs,), cfg.mount_normal_sign, device=self.device)

        # Actual racket state, world frame (from FK)
        self.racket_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.racket_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
        self.racket_quat_w[:, 0] = 1.0
        self.racket_lin_vel_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.racket_normal_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._racket_state_step = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)

        # Decayed accumulators for the conditional exact-strike pass rates
        self._exact_n_acc = 0.0
        self._exact_pass_comp_acc = 0.0
        self._exact_pass_pos_acc = 0.0
        self._exact_pass_vel_acc = 0.0
        self._exact_pass_normal_acc = 0.0
        self._exact_composite_rate = 0.0

        # Strike timing / gating
        self.time_to_strike = torch.zeros(self.num_envs, device=self.device)
        self.strike_duration_s = torch.zeros(self.num_envs, device=self.device)
        self.pre_strike = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.strike_window = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Exact-strike sparse-bonus diagnostics.
        for name in (
            "exact_strike_hit_rate",
            "racket_pos_error_exact_strike",
            "racket_vel_error_exact_strike",
            "strike_composite_success_exact",
            "strike_pos_pass_exact",
            "strike_vel_pass_exact",
            "strike_normal_pass_exact",
        ):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    # ------------------------------------------------------------------ #
    # CommandTerm API
    # ------------------------------------------------------------------ #
    @property
    def command(self) -> torch.Tensor:
        # 原始期望目标向量（世界坐标系）：[位置(3), 速度(3), 剩余时间(1), 基座xy(2), 挥拍(1)]
        return torch.cat(
            [
                self.racket_target_pos_w,
                self.racket_target_vel_w,
                self.time_to_strike.unsqueeze(-1),
                self.base_target_pos_w,
                self.swing_sign.unsqueeze(-1),
            ],
            dim=-1,
        )

    @property
    def base_pos_w(self) -> torch.Tensor:
        # 基座在世界坐标系下的位置
        return self.robot.data.root_pos_w

    @property
    def base_quat_w(self) -> torch.Tensor:
        # 基座在世界坐标系下的朝向
        return self.robot.data.root_quat_w

    @property
    def swing_type(self) -> torch.Tensor:
        # 参考片段编号，0 为正手，1 为反手
        return self._motion().clip_id

    def _motion(self) -> MotionCommand:
        # 返回该环境的 MotionCommand 项（父类）
        if self._motion_term is None:
            self._motion_term = self._env.command_manager.get_term(self.cfg.motion_command_name)
        return self._motion_term

    def _clip_tensor(self, values: tuple[float, ...], name: str) -> torch.Tensor:
        # 校验每个所需正手/反手参考片段各有一个标量值
        motion = self._motion().motion
        if motion.num_segments != 2:
            raise ValueError(
                f"Table-tennis racket task requires exactly two motion clips (forehand, backhand), got {motion.num_segments}."
            )
        if len(values) != motion.num_segments:
            raise ValueError(f"{name} must contain one value per motion clip; got {len(values)} for {motion.num_segments} clips.")
        tensor = torch.tensor(values, dtype=torch.float32, device=self.device)
        if name == "strike_phase_per_clip" and torch.any((tensor < 0.0) | (tensor > 1.0)):
            raise ValueError("strike_phase_per_clip values must lie in [0, 1].")
        return tensor

    def _y_clip_boundary(self) -> float:
        # 返回片段之间的共享边界，归属于后一个片段
        ranges = self.cfg.racket_pos_y_ranges_per_clip
        motion = self._motion().motion
        if motion.num_segments != 2 or len(ranges) != 2:
            raise ValueError("Predicted-target clip selection requires exactly two Y ranges.")
        (first_lower, first_upper), (second_lower, second_upper) = ranges
        if not all(math.isfinite(value) for value in (first_lower, first_upper, second_lower, second_upper)):
            raise ValueError("racket_pos_y_ranges_per_clip values must be finite.")
        if first_lower > first_upper or second_lower > second_upper:
            raise ValueError("racket_pos_y_ranges_per_clip must satisfy lower <= upper.")
        if first_upper > second_lower:
            raise ValueError("racket_pos_y_ranges_per_clip must not overlap.")
        # A curriculum may leave a gap between the narrow forehand/backhand
        # target boxes.  Targets in that gap select the nearest clip.
        return 0.5 * (first_upper + second_lower)

    def _update_predicted_target(self, env_ids: torch.Tensor | None = None) -> None:
        # 每个环境、每个控制步刷新一次策略可见的目标
        step = self._env.common_step_counter
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).flatten()
        stale_env_ids = env_ids[self._predicted_target_step[env_ids] != step]
        if stale_env_ids.numel() == 0:
            return

        time_to_strike = self.time_to_strike[stale_env_ids].clamp(min=0.0)
        strike_duration_s = self.strike_duration_s[stale_env_ids].clamp(min=1.0e-6)
        scale = (time_to_strike / strike_duration_s).clamp(min=0.0, max=1.0).pow(
            self.cfg.predicted_target_noise_decay_power
        )
        clean_pos = self.racket_target_pos_w[stale_env_ids]
        clean_vel = self.racket_target_vel_w[stale_env_ids]
        clean_time = self.time_to_strike[stale_env_ids]

        pos_noise = torch.zeros_like(clean_pos)
        y_bound = self.cfg.predicted_target_pos_y_noise_max * scale
        z_bound = self.cfg.predicted_target_pos_z_noise_max * scale
        pos_noise[:, 1] = (torch.randn_like(y_bound) * y_bound).clamp(min=-y_bound, max=y_bound)
        pos_noise[:, 2] = (torch.randn_like(z_bound) * z_bound).clamp(min=-z_bound, max=z_bound)
        vel_bound = self.cfg.predicted_target_vel_noise_max * scale.unsqueeze(-1)
        vel_noise = (torch.randn_like(clean_vel) * vel_bound).clamp(min=-vel_bound, max=vel_bound)
        time_bound = self.cfg.predicted_time_to_strike_noise_max * scale
        time_noise = (torch.randn_like(time_bound) * time_bound).clamp(min=-time_bound, max=time_bound)

        self.predicted_racket_target_pos_w[stale_env_ids] = clean_pos + pos_noise
        self.predicted_racket_target_vel_w[stale_env_ids] = clean_vel + vel_noise
        self.predicted_time_to_strike[stale_env_ids] = clean_time + time_noise
        self._predicted_target_step[stale_env_ids] = step

    def _select_predicted_target_clips(self) -> torch.Tensor:
        # 选择包含预测目标站位相对 Y 的参考片段
        boundary = self._y_clip_boundary()
        predicted_y_local = self.predicted_racket_target_pos_w[:, 1] - self.fixed_station_w[:, 1]
        return (predicted_y_local >= boundary).long()

    def _update_clip_semantics(self) -> None:
        clip_ids = self._motion().clip_id
        self.swing_sign[:] = self._clip_tensor(self.cfg.swing_sign_per_clip, "swing_sign_per_clip")[clip_ids]
        self._mount_normal_sign[:] = self._clip_tensor(
            self.cfg.mount_normal_sign_per_clip, "mount_normal_sign_per_clip"
        )[clip_ids]

    def _position_boxes_per_clip(self) -> torch.Tensor:
        # 返回校验后的 [片段, xyz, 下界或上界] 均匀采样位置区间
        motion = self._motion().motion
        axes = (
            self.cfg.racket_pos_x_ranges_per_clip,
            self.cfg.racket_pos_y_ranges_per_clip,
            self.cfg.racket_pos_z_ranges_per_clip,
        )
        if motion.num_segments != 2:
            raise ValueError(
                f"Table-tennis racket task requires exactly two motion clips (forehand, backhand), got {motion.num_segments}."
            )
        names = ("racket_pos_x_ranges_per_clip", "racket_pos_y_ranges_per_clip", "racket_pos_z_ranges_per_clip")
        for name, ranges in zip(names, axes):
            if len(ranges) != motion.num_segments:
                raise ValueError(f"{name} must contain one range per motion clip; got {len(ranges)} for {motion.num_segments} clips.")
        boxes = torch.tensor(axes, dtype=torch.float32, device=self.device).permute(1, 0, 2)
        if not torch.isfinite(boxes).all():
            raise ValueError("Uniform racket target position ranges must be finite.")
        if torch.any(boxes[..., 0] > boxes[..., 1]):
            raise ValueError("Uniform racket target position ranges must satisfy lower <= upper.")
        return boxes

    def _sample_targets_uniform(self, env_ids: Sequence[int] | torch.Tensor, n: int) -> None:
        # 按片段采样目标，可选择对 Y 施加对称的边界偏置
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).flatten()
        clip_ids = self._motion().clip_id[env_ids]
        boxes = self._position_boxes_per_clip()[clip_ids]
        lower, upper = boxes[..., 0], boxes[..., 1]
        sampled_pos = lower + torch.rand(n, 3, device=self.device) * (upper - lower)

        ratio = self.cfg.racket_y_edge_sampling_ratio
        if ratio > 0.0:
            edge_distance = 0.5 * torch.rand(n, device=self.device).pow(self.cfg.racket_y_edge_power + 1.0)
            sample_lower_edge = torch.rand(n, device=self.device) < 0.5
            edge_y_normalized = torch.where(sample_lower_edge, edge_distance, 1.0 - edge_distance)
            use_edge_sample = torch.rand(n, device=self.device) < ratio
            y_normalized = torch.where(use_edge_sample, edge_y_normalized, torch.rand(n, device=self.device))
            sampled_pos[:, 1] = lower[:, 1] + y_normalized * (upper[:, 1] - lower[:, 1])

        self.racket_target_pos_w[env_ids, :2] = self.fixed_station_w[env_ids] + sampled_pos[:, :2]
        self.racket_target_pos_w[env_ids, 2] = sampled_pos[:, 2]

        vel = torch.empty(n, 3, device=self.device)
        vel[:, 0] = sample_uniform(*self.cfg.racket_vel_x_range, (n,), self.device)
        vel[:, 1] = sample_uniform(*self.cfg.racket_vel_y_range, (n,), self.device)
        vel[:, 2] = sample_uniform(*self.cfg.racket_vel_z_range, (n,), self.device)
        self.racket_target_vel_w[env_ids] = vel

    def _resample_command(self, env_ids):
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).flatten()
        if env_ids.numel() == 0:
            return
        n = env_ids.numel()
        origins = self._env.scene.env_origins[env_ids]
        station_offset = torch.tensor(self.cfg.station_offset_xy, dtype=torch.float32, device=self.device)
        self.fixed_station_w[env_ids] = origins[:, :2] + station_offset

        # X/Z and velocity are uniform; Y may mix uniform and edge-biased samples.
        self._sample_targets_uniform(env_ids, n)

        clip_ids = self._motion().clip_id[env_ids]
        self.base_target_pos_w[env_ids] = self.fixed_station_w[env_ids]
        self.swing_sign[env_ids] = self._clip_tensor(self.cfg.swing_sign_per_clip, "swing_sign_per_clip")[clip_ids]
        self._mount_normal_sign[env_ids] = self._clip_tensor(
            self.cfg.mount_normal_sign_per_clip, "mount_normal_sign_per_clip"
        )[clip_ids]
        self._predicted_target_step[env_ids] = -1
        self._racket_state_step[env_ids] = -1

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        extras = super().reset(env_ids)
        if env_ids is None:
            reset_env_ids = torch.arange(self.num_envs, device=self.device)
            self._racket_state_step.fill_(-1)
            self._predicted_target_step.fill_(-1)
        else:
            reset_env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).flatten()
            self._racket_state_step[reset_env_ids] = -1
            self._predicted_target_step[reset_env_ids] = -1

        # Isaac Lab returns reset observations before the next command update.
        # Populate the cached prediction now so policy inputs cannot expose stale zeros.
        motion = self._motion()
        self._compute_strike_timing()
        self._update_predicted_target(reset_env_ids)
        desired_clip_ids = self._select_predicted_target_clips()[reset_env_ids]
        motion.set_active_clip_preserving_phase(reset_env_ids, desired_clip_ids)
        motion.refresh_reference_state()
        self._update_clip_semantics()
        self._compute_strike_timing()
        return extras

    def refresh_racket_state(self) -> None:
        # 每个环境、每个物理步刷新一次由正运动学得到的球拍状态
        step = self._env.common_step_counter
        stale_env_ids = (self._racket_state_step != step).nonzero(as_tuple=False).flatten()
        if stale_env_ids.numel() > 0:
            self._compute_racket_state(stale_env_ids)
            self._racket_state_step[stale_env_ids] = step

    def _compute_racket_state(self, env_ids: torch.Tensor | None = None):
        # 由当前手腕正运动学计算实际球拍状态（位置/姿态/速度/法线）
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        if env_ids.numel() == 0:
            return

        data = self.robot.data
        widx = self._wrist_body_index
        wpos = data.body_pos_w[env_ids, widx]
        wquat = data.body_quat_w[env_ids, widx]
        wlin = data.body_lin_vel_w[env_ids, widx]
        wang = data.body_ang_vel_w[env_ids, widx]
        offset_w = quat_apply(wquat, self._mount_offset[env_ids])
        racket_quat_w = quat_mul(wquat, self._mount_quat[env_ids])

        self.racket_pos_w[env_ids] = wpos + offset_w
        self.racket_lin_vel_w[env_ids] = wlin + torch.cross(wang, offset_w, dim=-1)
        self.racket_quat_w[env_ids] = racket_quat_w
        # Face normal = chosen local axis of the racket frame, mapped to world.
        self.racket_normal_w[env_ids] = (
            matrix_from_quat(racket_quat_w)[:, :, self.cfg.mount_normal_axis]
            * self._mount_normal_sign[env_ids].unsqueeze(-1)
        )

    def _compute_strike_timing(self):
        # 依据所选片段中相对分段的击球帧刷新时序
        motion = self._motion()
        strike_steps = motion.motion.strike_step(motion.clip_id, motion._strike_phase_per_clip[motion.clip_id]) # type: ignore
        segment_starts = motion.motion.seg_start[motion.clip_id]
        self.time_to_strike = (strike_steps - motion.time_steps).float() * self._env.step_dt
        self.strike_duration_s = (strike_steps - segment_starts).float() * self._env.step_dt
        self.pre_strike = self.time_to_strike > 0.0
        self.strike_window = self.time_to_strike.abs() <= self.cfg.strike_window_s

    def _update_command(self):
        # 更新干净目标，再按本步的预测对齐参考片段
        motion = self._motion()
        if motion.just_resampled.any():
            self._resample_command(motion.just_resampled.nonzero(as_tuple=False).flatten())
        self._compute_strike_timing()
        self._update_predicted_target()
        desired_clip_ids = self._select_predicted_target_clips()
        motion.set_active_clip_preserving_phase(torch.arange(self.num_envs, device=self.device), desired_clip_ids)
        motion.refresh_reference_state()
        self._update_clip_semantics()
        self._compute_strike_timing()

    def _update_metrics(self):
        # 更新即时跟踪误差与精确击球成功诊断量
        self.refresh_racket_state()
        self._compute_strike_timing()

        pos_err = torch.norm(self.racket_pos_w - self.racket_target_pos_w, dim=-1)
        vel_err = torch.norm(self.racket_lin_vel_w - self.racket_target_vel_w, dim=-1)
        vel_dir = self.racket_target_vel_w / (torch.norm(self.racket_target_vel_w, dim=-1, keepdim=True) + 1e-6)
        normal_cos = torch.sum(self.racket_normal_w * vel_dir, dim=-1).abs().clamp(0.0, 1.0)
        normal_err_deg = torch.acos(normal_cos) * (180.0 / math.pi)

        exact_strike = torch.abs(self.time_to_strike) <= (0.5 * self._env.step_dt + 1e-6)
        self.metrics["exact_strike_hit_rate"] = exact_strike.float()
        self.metrics["racket_pos_error_exact_strike"] = torch.where(
            exact_strike, pos_err, self.metrics["racket_pos_error_exact_strike"]
        )
        self.metrics["racket_vel_error_exact_strike"] = torch.where(
            exact_strike, vel_err, self.metrics["racket_vel_error_exact_strike"]
        )

        pass_pos = (pos_err < self.cfg.strike_success_pos_thresh) & exact_strike
        pass_vel = (vel_err < self.cfg.strike_success_vel_thresh) & exact_strike
        pass_normal = (normal_err_deg < self.cfg.strike_success_normal_thresh_deg) & exact_strike
        pass_comp = pass_pos & pass_vel & pass_normal
        decay = float(self.cfg.exact_success_decay)
        self._exact_n_acc = decay * self._exact_n_acc + float(exact_strike.sum())
        self._exact_pass_comp_acc = decay * self._exact_pass_comp_acc + float(pass_comp.sum())
        self._exact_pass_pos_acc = decay * self._exact_pass_pos_acc + float(pass_pos.sum())
        self._exact_pass_vel_acc = decay * self._exact_pass_vel_acc + float(pass_vel.sum())
        self._exact_pass_normal_acc = decay * self._exact_pass_normal_acc + float(pass_normal.sum())
        enough = self._exact_n_acc >= float(self.cfg.exact_success_min_count)
        denom = max(self._exact_n_acc, 1e-6)
        self._exact_composite_rate = (self._exact_pass_comp_acc / denom) if enough else 0.0

        self.metrics["strike_composite_success_exact"][:] = self._exact_composite_rate
        self.metrics["strike_pos_pass_exact"][:] = (self._exact_pass_pos_acc / denom) if enough else 0.0
        self.metrics["strike_vel_pass_exact"][:] = (self._exact_pass_vel_acc / denom) if enough else 0.0
        self.metrics["strike_normal_pass_exact"][:] = (self._exact_pass_normal_acc / denom) if enough else 0.0

    # ------------------------------------------------------------------ #
    # Debug visualization
    # ------------------------------------------------------------------ #
    def _get_arrow_quat(self, vecs: torch.Tensor) -> torch.Tensor:
        # 返回将局部 +X 箭头旋转到各向量方向的四元数
        norms = torch.norm(vecs, dim=-1, keepdim=True)
        u = vecs / (norms + 1e-6)
        x = torch.tensor([1.0, 0.0, 0.0], device=self.device).expand_as(u)
        axis = torch.cross(x, u, dim=-1)
        axis_norm = torch.norm(axis, dim=-1, keepdim=True)
        dot = torch.sum(x * u, dim=-1, keepdim=True).clamp(-1.0, 1.0)
        angle = torch.acos(dot)
        sin_half = torch.sin(angle / 2.0)
        cos_half = torch.cos(angle / 2.0)
        axis = axis / (axis_norm + 1e-6)
        q_xyz = axis * sin_half
        q_w = cos_half

        antiparallel = (dot.squeeze(-1) < -1.0 + 1e-6) & (axis_norm.squeeze(-1) < 1e-6)
        q_xyz[antiparallel] = torch.tensor([0.0, 1.0, 0.0], device=self.device)
        q_w[antiparallel] = 0.0
        return torch.cat([q_w, q_xyz], dim=-1)

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "base_target_visualizer"):
                self.base_target_visualizer = VisualizationMarkers(
                    self.cfg.base_target_visualizer_cfg.replace(prim_path="/Visuals/Command/base_target")
                )
                self.racket_velocity_visualizer = VisualizationMarkers(
                    self.cfg.racket_velocity_visualizer_cfg.replace(prim_path="/Visuals/Command/racket_velocity")
                )
                self.racket_x_axis_visualizer = VisualizationMarkers(
                    self.cfg.racket_x_axis_visualizer_cfg.replace(prim_path="/Visuals/Command/racket_x_axis")
                )
                self.foot_normal_visualizer = VisualizationMarkers(
                    self.cfg.foot_normal_visualizer_cfg.replace(prim_path="/Visuals/Command/feet/local_z")
                )
            self.base_target_visualizer.set_visibility(True)
            self.racket_velocity_visualizer.set_visibility(True)
            self.racket_x_axis_visualizer.set_visibility(True)
            self.foot_normal_visualizer.set_visibility(True)
        else:
            if hasattr(self, "base_target_visualizer"):
                self.base_target_visualizer.set_visibility(False)
                self.racket_velocity_visualizer.set_visibility(False)
                self.racket_x_axis_visualizer.set_visibility(False)
                self.foot_normal_visualizer.set_visibility(False)

    def _debug_vis_callback(self, _event):
        del _event
        if not self.robot.is_initialized:
            return

        # Base target position is already world XY; append a ground-height z coordinate.
        base_target_pos = torch.cat([
            self.base_target_pos_w,
            torch.zeros(self.num_envs, 1, device=self.device),
        ], dim=-1)
        base_target_quat = torch.zeros(self.num_envs, 4, device=self.device)
        base_target_quat[:, 0] = 1.0
        self.base_target_visualizer.visualize(base_target_pos, base_target_quat)

        # Racket velocity arrow
        velocity_quat = self._get_arrow_quat(self.racket_target_vel_w)
        self.racket_velocity_visualizer.visualize(self.racket_target_pos_w, velocity_quat)

        # Racket face-normal arrow (wrist + mount FK), using the configured local normal axis/sign.
        widx = self._wrist_body_index
        wrist_pos_w = self.robot.data.body_pos_w[:, widx]
        wrist_quat_w = self.robot.data.body_quat_w[:, widx]
        offset_w = quat_apply(wrist_quat_w, self._mount_offset)
        racket_pos_w = wrist_pos_w + offset_w
        racket_quat_w = quat_mul(wrist_quat_w, self._mount_quat)
        racket_normal_local = torch.zeros(self.num_envs, 3, device=self.device)
        racket_normal_local[:, self.cfg.mount_normal_axis] = self._mount_normal_sign
        racket_normal_w = quat_apply(racket_quat_w, racket_normal_local)
        racket_normal_quat = self._get_arrow_quat(racket_normal_w)
        self.racket_x_axis_visualizer.visualize(racket_pos_w, racket_normal_quat)

        foot_pos_w = self.robot.data.body_pos_w[:, self._foot_body_ids]
        foot_quat_w = self.robot.data.body_quat_w[:, self._foot_body_ids]
        foot_up_b = torch.zeros_like(foot_pos_w)
        foot_up_b[..., 2] = 1.0
        foot_up_w = quat_apply(foot_quat_w, foot_up_b)

        contact_sensor = self._env.scene.sensors[self.cfg.contact_sensor_name]
        contact_force_history = contact_sensor.data.net_forces_w_history[:, :, self._foot_sensor_body_ids, :]
        loaded = contact_force_history.norm(dim=-1).amax(dim=1) > self.cfg.foot_contact_force_threshold
        if loaded.any():
            self.foot_normal_visualizer.set_visibility(True)
            self.foot_normal_visualizer.visualize(
                foot_pos_w[loaded],
                self._get_arrow_quat(foot_up_w[loaded]),
            )
        else:
            self.foot_normal_visualizer.set_visibility(False)
