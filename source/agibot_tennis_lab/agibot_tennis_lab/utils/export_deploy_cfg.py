"""Export deployment configuration YAML alongside a trained policy."""

import os

import numpy as np
import yaml

from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils import class_to_dict


def format_value(value):
    """Recursively normalize NumPy values and floating-point precision for YAML."""
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.3g}")
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (list, tuple)):
        return [format_value(item) for item in value]
    if isinstance(value, dict):
        return {key: format_value(item) for key, item in value.items()}
    return value


def export_deploy_cfg(env: ManagerBasedRLEnv, log_dir: str) -> None:
    """Export robot, action, and policy-observation deployment metadata."""
    robot: Articulation = env.scene["robot"]

    cfg: dict = {
        "joint_names": list(robot.data.joint_names),
        "step_dt": env.cfg.sim.dt * env.cfg.decimation,
        "stiffness": robot.data.default_joint_stiffness[0].detach().cpu().numpy().tolist(),
        "damping": robot.data.default_joint_damping[0].detach().cpu().numpy().tolist(),
        "default_joint_pos": robot.data.default_joint_pos[0].detach().cpu().numpy().tolist(),
        "actions": {},
        "observations": {},
    }

    for action_name, action_term in zip(env.action_manager.active_terms, env.action_manager._terms.values()):
        term_cfg = action_term.cfg.copy()
        if isinstance(term_cfg.scale, float):
            term_cfg.scale = [term_cfg.scale] * action_term.action_dim
        else:
            term_cfg.scale = action_term._scale[0].detach().cpu().numpy().tolist()

        if term_cfg.clip is not None:
            term_cfg.clip = action_term._clip[0].detach().cpu().numpy().tolist()

        if hasattr(term_cfg, "use_default_offset"):
            term_cfg.offset = (
                action_term._offset[0].detach().cpu().numpy().tolist()
                if term_cfg.use_default_offset
                else [0.0] * action_term.action_dim
            )

        action_cfg = term_cfg.to_dict()
        for key in ("class_type", "asset_name", "debug_vis", "preserve_order", "use_default_offset"):
            action_cfg.pop(key, None)
        action_cfg["joint_ids"] = None if action_term._joint_ids == slice(None) else action_term._joint_ids
        cfg["actions"][action_name] = action_cfg

    obs_names = env.observation_manager.active_terms["policy"]
    obs_cfgs = env.observation_manager._group_obs_term_cfgs["policy"]
    for obs_name, obs_cfg in zip(obs_names, obs_cfgs):
        obs_dim = obs_cfg.func(env, **obs_cfg.params).shape[1]
        term_cfg = obs_cfg.copy()
        if term_cfg.scale is None:
            term_cfg.scale = [1.0] * obs_dim
        else:
            scale = term_cfg.scale.detach().cpu().numpy().tolist()
            term_cfg.scale = [scale] * obs_dim if isinstance(scale, float) else scale
        if term_cfg.clip is not None:
            term_cfg.clip = list(term_cfg.clip)
        if term_cfg.history_length == 0:
            term_cfg.history_length = 1

        observation_cfg = term_cfg.to_dict()
        for key in ("func", "modifiers", "noise", "flatten_history_dim"):
            observation_cfg.pop(key, None)
        cfg["observations"][obs_name] = observation_cfg

    filename = os.path.join(log_dir, "params", "deploy.yaml")
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    if not isinstance(cfg, dict):
        cfg = class_to_dict(cfg)
    with open(filename, "w") as file:
        yaml.dump(format_value(cfg), file, default_flow_style=None, sort_keys=False)
