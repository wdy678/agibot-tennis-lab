"""Simplified stand balance for debugging training convergence.

Only two reward terms: height + upright. Removes competing penalties
to test if the basic framework can learn to stand.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from ..adapters import BALANCE_JOINT_NAMES, RIGHT_ARM_JOINT_NAMES, resolve_dof_indices, resolve_indices, resolve_joint_ids
from ..base_env import MuJoCoEnvCfg, MuJoCoVecEnv


class StandBalanceSimpleEnv(MuJoCoVecEnv):

    def __init__(self, cfg: MuJoCoEnvCfg | None = None, device: str = "cpu"):
        super().__init__(cfg=cfg, device=device)

        all_names = RIGHT_ARM_JOINT_NAMES + BALANCE_JOINT_NAMES
        self._reward_qpos_adr = resolve_indices(self.model, all_names)
        self._reward_dof_adr = resolve_dof_indices(self.model, all_names)
        self._reward_jnt_ids = resolve_joint_ids(self.model, all_names)

    def _compute_rewards(self, actions: torch.Tensor) -> torch.Tensor:
        rewards = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        for i in range(self.num_envs):
            d = self.data[i]
            r = 0.0

            R, height = self._get_pelvis_state(i)
            proj_grav = R.T @ np.array([0.0, 0.0, -9.81])
            tilt = float(np.linalg.norm(proj_grav[:2]))

            default_height = float(self._default_qpos[2])

            r += 10.0 * float(np.exp(-(tilt / 0.2) ** 2))
            r += 10.0 * float(np.exp(-((height - default_height) / 0.1) ** 2))

            rewards[i] = r

        return rewards

    def _compute_terminations(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        time_outs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        for i in range(self.num_envs):
            R, height = self._get_pelvis_state(i)
            proj_grav = R.T @ np.array([0.0, 0.0, -9.81])
            cos_tilt = np.clip(-proj_grav[2] / 9.81, -1.0, 1.0)
            tilt = float(np.arccos(cos_tilt))

            if tilt > 0.60:
                terminated[i] = True
            if height < 0.80:
                terminated[i] = True
            if self.episode_length_buf[i] >= self.max_episode_length:
                time_outs[i] = True

        return terminated, time_outs
