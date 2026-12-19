from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.events import _randomize_prop_by_op
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _resolve_action_columns(joint_ids: torch.Tensor, action_joint_ids: torch.Tensor) -> torch.Tensor:
    # 返回各关节对应的动作列索引，未受控时为 -1
    action_columns = torch.full_like(joint_ids, -1)
    for action_column, action_joint_id in enumerate(action_joint_ids.tolist()):
        action_columns[joint_ids == action_joint_id] = action_column
    return action_columns


def randomize_joint_default_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    pos_distribution_params: tuple[float, float] | None = None,
    operation: Literal["add", "scale", "abs"] = "abs",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    # 随机化关节默认位置
    asset: Articulation = env.scene[asset_cfg.name]
    asset.data.default_joint_pos_nominal = torch.clone(asset.data.default_joint_pos[0])
    ids = torch.arange(env.scene.num_envs, device=asset.device) if env_ids is None else env_ids

    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=asset.device)

    if pos_distribution_params is not None:
        pos = asset.data.default_joint_pos.to(asset.device).clone()
        pos = _randomize_prop_by_op(
            pos, pos_distribution_params, ids, joint_ids, operation=operation, distribution=distribution
        )[ids][:, joint_ids]

        if isinstance(joint_ids, torch.Tensor):
            asset.data.default_joint_pos[ids[:, None], joint_ids] = pos
            action_term = env.action_manager.get_term("joint_pos")
            action_joint_ids = action_term._joint_ids
            if isinstance(action_joint_ids, slice):
                action_joint_ids = torch.arange(asset.num_joints, device=asset.device)
            else:
                action_joint_ids = torch.as_tensor(action_joint_ids, device=asset.device)

            action_columns = _resolve_action_columns(joint_ids, action_joint_ids)
            active = action_columns >= 0
            if active.any():
                action_term._offset[ids[:, None], action_columns[active]] = pos[:, active]
        else:
            asset.data.default_joint_pos[ids, joint_ids] = pos
            env.action_manager.get_term("joint_pos")._offset[ids, joint_ids] = pos


def randomize_rigid_body_com(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    com_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg,
):
    # 在给定范围内采样随机值并叠加到刚体质心上，以随机化质心位置
    asset: Articulation = env.scene[asset_cfg.name]
    ids = torch.arange(env.scene.num_envs, device="cpu") if env_ids is None else env_ids.cpu()

    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")

    range_list = [com_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    ranges = torch.tensor(range_list, device="cpu")
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (ids.shape[0], 3), device="cpu").unsqueeze(1)

    coms = asset.root_physx_view.get_coms().clone()
    coms[:, body_ids, :3] += rand_samples

    asset.root_physx_view.set_coms(coms, ids)
