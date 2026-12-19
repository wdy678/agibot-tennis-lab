"""Standing balance task for MuJoCo VecEnv.

Matches Isaac Lab's AgibotStandBalanceEnvCfg:
- 14D action (balance joints), 65D observation, 5 s episode
- Rewards: upright, height, base_motion, stability, action_rate, joint_limit, joint_vel
- Terminations: bad_orientation (0.50 rad), root_height < 0.85 m, time_out
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from ..adapters import BALANCE_JOINT_NAMES, RIGHT_ARM_JOINT_NAMES, resolve_dof_indices, resolve_indices, resolve_joint_ids
from ..base_env import MuJoCoEnvCfg, MuJoCoVecEnv


class StandBalanceEnv(MuJoCoVecEnv):

    def __init__(self, cfg: MuJoCoEnvCfg | None = None, device: str = "cpu"):
        super().__init__(cfg=cfg, device=device)

        all_names = RIGHT_ARM_JOINT_NAMES + BALANCE_JOINT_NAMES
        self._reward_qpos_adr = resolve_indices(self.model, all_names)
        self._reward_dof_adr = resolve_dof_indices(self.model, all_names)
        self._reward_jnt_ids = resolve_joint_ids(self.model, all_names)

    # ── rewards ──

    def _compute_rewards(self, actions: torch.Tensor) -> torch.Tensor:
        rewards = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        for i in range(self.num_envs):
            d = self.data[i]
            r = 0.0

            R, height = self._get_pelvis_state(i)
            proj_grav = R.T @ np.array([0.0, 0.0, -9.81])
            tilt = float(np.linalg.norm(proj_grav[:2]))

            lin_vel_b = R.T @ d.qvel[0:3]
            ang_vel = d.sensordata[self._gyro_start:self._gyro_start + 3]

            r += 8.0 * float(np.exp(-(tilt / 0.14) ** 2))

            default_height = float(self._default_qpos[2])
            r += 4.0 * float(np.exp(-((height - default_height) / 0.05) ** 2))

            base_motion = -(
                float(np.sum(lin_vel_b[:2] ** 2))
                + float(lin_vel_b[2] ** 2)
                + 0.25 * float(np.sum(ang_vel ** 2))
            )
            r += -1.0 * base_motion

            if height < 0.85 or tilt > 0.35:
                r += -25.0

            # joint_pos_limits
            qpos = np.array([d.qpos[a] for a in self._reward_qpos_adr])
            ranges = self.model.jnt_range[self._reward_jnt_ids]
            margin = 0.1 * (ranges[:, 1] - ranges[:, 0])
            soft_low = ranges[:, 0] + margin
            soft_high = ranges[:, 1] - margin
            violation = np.maximum(0, soft_low - qpos) + np.maximum(0, qpos - soft_high)
            r += -8.0 * float(np.sum(violation ** 2))

            # joint_vel_l2
            qvel = np.array([d.qvel[a] for a in self._reward_dof_adr])
            r += -0.0002 * float(np.sum(qvel ** 2))

            rewards[i] = r

        return rewards

    # ── terminations ──

    def _compute_terminations(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        time_outs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        for i in range(self.num_envs):
            R, height = self._get_pelvis_state(i)
            proj_grav = R.T @ np.array([0.0, 0.0, -9.81])
            cos_tilt = np.clip(-proj_grav[2] / 9.81, -1.0, 1.0)
            tilt = float(np.arccos(cos_tilt))

            if tilt > 0.50:
                terminated[i] = True
            if height < 0.85:
                terminated[i] = True
            if self.episode_length_buf[i] >= self.max_episode_length:
                time_outs[i] = True

        return terminated, time_outs
