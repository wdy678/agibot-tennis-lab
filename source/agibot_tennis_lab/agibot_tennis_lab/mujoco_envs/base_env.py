"""MuJoCo VecEnv base class implementing rsl_rl's VecEnv interface.

Loads a3_omnihand.xml, holds N independent MjData instances (one per env),
and provides step/reset/get_observations.  Task subclasses override
_compute_rewards() and _compute_terminations().
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
from tensordict import TensorDict

from .adapters import (
    ACTION_DIM,
    BALANCE_JOINT_NAMES,
    FINGER_ACTUATOR_INDICES,
    HEAD_ACTUATOR_INDICES,
    LEFT_ARM_ACTUATOR_INDICES,
    OBS_DIM,
    RIGHT_ARM_ACTUATOR_INDICES,
    RIGHT_ARM_JOINT_NAMES,
    resolve_actuator_indices,
    resolve_dof_indices,
    resolve_indices,
)

_DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[4]
    / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand.xml"
)


@dataclass
class MuJoCoEnvCfg:
    sim_dt: float = 0.001
    decimation: int = 10
    episode_length_s: float = 5.0
    num_envs: int = 1
    model_path: str = str(_DEFAULT_MODEL_PATH)
    clip_actions: float = 10.0
    root_pos_range: float = 0.0
    root_rot_range: float = 0.005
    root_vel_range: float = 0.01
    joint_pos_range: float = 0.005
    joint_vel_range: float = 0.01
    pd_gain_scale: float = 1.0


class MuJoCoVecEnv:
    """Base VecEnv for MuJoCo, compatible with rsl_rl OnPolicyRunner."""

    def __init__(self, cfg: MuJoCoEnvCfg | None = None, device: str = "cpu"):
        self.cfg = cfg or MuJoCoEnvCfg()
        self.device = torch.device(device)

        self.model = mujoco.MjModel.from_xml_path(self.cfg.model_path)

        if self.cfg.pd_gain_scale != 1.0:
            for i in range(self.model.nu):
                if self.model.actuator_dyntype[i] == mujoco.mjtDyn.mjDYN_NONE:
                    self.model.actuator_gainprm[i, 0] *= self.cfg.pd_gain_scale
                    self.model.actuator_biasprm[i, 1] *= self.cfg.pd_gain_scale
                    self.model.actuator_biasprm[i, 2] *= self.cfg.pd_gain_scale

        self.data = [mujoco.MjData(self.model) for _ in range(self.cfg.num_envs)]

        self.num_envs: int = self.cfg.num_envs
        self.num_actions: int = ACTION_DIM
        self.max_episode_length: int = int(
            self.cfg.episode_length_s / (self.cfg.sim_dt * self.cfg.decimation)
        )
        self.episode_length_buf = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )

        self._dt = self.cfg.sim_dt * self.cfg.decimation
        self._default_qpos = self.model.key_qpos[0].copy()

        self._balance_act_ids = resolve_actuator_indices(self.model, BALANCE_JOINT_NAMES)
        self._balance_qpos_adr = resolve_indices(self.model, BALANCE_JOINT_NAMES)
        self._balance_dof_adr = resolve_dof_indices(self.model, BALANCE_JOINT_NAMES)

        self._arm_qpos_adr = resolve_indices(self.model, RIGHT_ARM_JOINT_NAMES)
        self._arm_dof_adr = resolve_dof_indices(self.model, RIGHT_ARM_JOINT_NAMES)

        self._action_scales = torch.tensor(
            [self._get_scale(n) for n in BALANCE_JOINT_NAMES],
            dtype=torch.float32, device=self.device,
        )
        self._default_balance_pos = torch.tensor(
            [self._default_qpos[a] for a in self._balance_qpos_adr],
            dtype=torch.float32, device=self.device,
        )
        self._default_arm_pos = torch.tensor(
            [self._default_qpos[a] for a in self._arm_qpos_adr],
            dtype=torch.float32, device=self.device,
        )

        self._scripted_ctrl = self._build_scripted_ctrl()
        self._last_action = torch.zeros(
            self.num_envs, ACTION_DIM, dtype=torch.float32, device=self.device,
        )
        self._obs_buf = torch.zeros(
            self.num_envs, OBS_DIM, dtype=torch.float32, device=self.device,
        )
        self._jnt_ranges = torch.tensor(
            self.model.jnt_range, dtype=torch.float32, device=self.device,
        )

        self._gyro_start = self._sensor_adr("pelvis_gyro")

        self._init_all()
        self._compute_observations()

        self.observation_space = _Box(OBS_DIM)
        self.action_space = _Box(ACTION_DIM)

    def _sensor_adr(self, name: str) -> int:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        return int(self.model.sensor_adr[sid])

    def _get_scale(self, joint_name: str) -> float:
        from .adapters import BALANCE_ACTION_SCALES
        return BALANCE_ACTION_SCALES.get(joint_name, 0.1)

    def _build_scripted_ctrl(self) -> np.ndarray:
        ctrl = np.zeros(self.model.nu, dtype=np.float64)
        for act_ids in [RIGHT_ARM_ACTUATOR_INDICES, LEFT_ARM_ACTUATOR_INDICES,
                        FINGER_ACTUATOR_INDICES, HEAD_ACTUATOR_INDICES]:
            for aid in act_ids:
                jnt = self.model.actuator_trnid[aid, 0]
                ctrl[aid] = self._default_qpos[self.model.jnt_qposadr[jnt]]
        return ctrl

    def _init_all(self):
        for i in range(self.num_envs):
            self._reset_single(i, add_noise=True)

    # ── reset ──

    def _reset_single(self, env_id: int, add_noise: bool = True):
        d = self.data[env_id]
        mujoco.mj_resetDataKeyframe(self.model, d, 0)
        d.ctrl[:] = self._scripted_ctrl

        if add_noise:
            c = self.cfg
            d.qpos[0] += np.random.uniform(-c.root_pos_range, c.root_pos_range)
            d.qpos[1] += np.random.uniform(-c.root_pos_range, c.root_pos_range)

            quat = d.qpos[3:7].copy()
            angle = np.random.uniform(-c.root_rot_range, c.root_rot_range)
            axis = np.random.randn(3)
            axis /= np.linalg.norm(axis) + 1e-8
            half = angle / 2
            dq = np.array([np.cos(half), *(axis * np.sin(half))])
            quat = _quat_mul(quat, dq)
            d.qpos[3:7] = quat / (np.linalg.norm(quat) + 1e-8)

            for adr in self._balance_qpos_adr:
                d.qpos[adr] += np.random.uniform(-c.joint_pos_range, c.joint_pos_range)

            d.qvel[:] = np.random.uniform(
                -c.joint_vel_range, c.joint_vel_range, self.model.nv,
            )

        d.ctrl[:] = self._scripted_ctrl
        mujoco.mj_forward(self.model, d)

    def reset_idx(self, env_ids: np.ndarray | list[int]):
        for eid in env_ids:
            self._reset_single(int(eid), add_noise=True)
            self.episode_length_buf[eid] = 0
            self._last_action[eid] = 0.0
        self._compute_observations()

    # ── step ──

    def step(self, actions: torch.Tensor):
        actions = actions.clamp(-self.cfg.clip_actions, self.cfg.clip_actions)
        self._last_action = actions.clone()

        targets = self._default_balance_pos + actions * self._action_scales

        for i in range(self.num_envs):
            d = self.data[i]
            for j, act_id in enumerate(self._balance_act_ids):
                d.ctrl[act_id] = float(targets[i, j].item())
            for _ in range(self.cfg.decimation):
                mujoco.mj_step(self.model, d)

        self.episode_length_buf += 1

        rewards = self._compute_rewards(actions)
        terminated, time_outs = self._compute_terminations()
        dones = terminated | time_outs

        done_ids = dones.nonzero(as_tuple=False).flatten().cpu().numpy()
        if len(done_ids) > 0:
            self.reset_idx(done_ids.tolist())

        self._compute_observations()

        obs = TensorDict({"policy": self._obs_buf.clone()}, batch_size=[self.num_envs])
        extras = {
            "time_outs": time_outs.clone(),
            "log": {},
        }
        return obs, rewards, dones.long(), extras

    # ── observations ──

    def _compute_observations(self):
        for i in range(self.num_envs):
            self._compute_obs_single(i)

    def _compute_obs_single(self, i: int):
        d = self.data[i]
        o = np.zeros(OBS_DIM, dtype=np.float32)

        quat = d.qpos[3:7]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, quat)
        R = R.reshape(3, 3)

        o[0:3] = (R.T @ d.qvel[0:3]).astype(np.float32)
        o[3:6] = d.sensordata[self._gyro_start:self._gyro_start + 3]
        o[6:9] = (R.T @ np.array([0.0, 0.0, -9.81])).astype(np.float32)
        o[9] = np.float32(d.qpos[2])

        bal_pos = np.array([d.qpos[a] for a in self._balance_qpos_adr], dtype=np.float32)
        o[10:25] = bal_pos - self._default_balance_pos.cpu().numpy()

        bal_vel = np.array([d.qvel[a] for a in self._balance_dof_adr], dtype=np.float32)
        o[25:40] = bal_vel * 0.1

        arm_pos = np.array([d.qpos[a] for a in self._arm_qpos_adr], dtype=np.float32)
        o[40:47] = arm_pos - self._default_arm_pos.cpu().numpy()

        arm_vel = np.array([d.qvel[a] for a in self._arm_dof_adr], dtype=np.float32)
        o[47:54] = arm_vel * 0.1

        o[54:69] = self._last_action[i].cpu().numpy()

        # Foot contact observations (8 dims)
        from .adapters import compute_foot_contacts
        foot = compute_foot_contacts(self.model, d)
        o[69] = foot['left_force'] / 1000.0  # Scale to ~0-1 range
        o[70] = foot['right_force'] / 1000.0
        o[71:73] = foot['left_cop']
        o[73:75] = foot['right_cop']
        o[75] = float(foot['left_contact'])
        o[76] = float(foot['right_contact'])

        self._obs_buf[i] = torch.from_numpy(o)

    def get_observations(self) -> TensorDict:
        return TensorDict({"policy": self._obs_buf.clone()}, batch_size=[self.num_envs])

    # ── rewards / terminations (override in task subclass) ──

    def _compute_rewards(self, actions: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _compute_terminations(self) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    # ── helpers ──

    def _get_pelvis_state(self, i: int) -> tuple[np.ndarray, float]:
        d = self.data[i]
        quat = d.qpos[3:7]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, quat)
        return R.reshape(3, 3), float(d.qpos[2])

    def close(self):
        pass

    def seed(self, seed: int):
        np.random.seed(seed)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


@dataclass
class _Box:
    shape: tuple[int, ...]

    def __init__(self, dim: int):
        self.shape = (dim,)


# ── Threaded VecEnv ──────────────────────────────────────────────────────────

import threading


class ThreadedVecEnv:
    """Threaded VecEnv. Each thread owns one single-env StandBalanceEnv.

    MuJoCo releases the GIL during mj_step, so threads achieve real parallelism.
    Simpler than multiprocessing (no pipe/shared-memory overhead).
    """

    def __init__(
        self,
        cfg: MuJoCoEnvCfg | None = None,
        env_cls=None,
        device: str = "cpu",
    ):
        self.cfg = cfg or MuJoCoEnvCfg()
        self.device = torch.device(device)
        n = self.cfg.num_envs

        self.num_envs: int = n
        self.max_episode_length: int = int(
            self.cfg.episode_length_s / (self.cfg.sim_dt * self.cfg.decimation)
        )
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=self.device)

        if env_cls is None:
            from mujoco_envs.tasks.stand_balance import StandBalanceEnv
            env_cls = StandBalanceEnv

        import copy
        single_cfg = copy.deepcopy(self.cfg)
        single_cfg.num_envs = 1

        self._envs = [env_cls(cfg=single_cfg, device="cpu") for _ in range(n)]
        self._lock = threading.Lock()

        # Get dimensions from first env (supports different obs/action dims per task)
        first_env = self._envs[0]
        self.num_actions = first_env.num_actions
        self.observation_space = first_env.observation_space
        self.action_space = first_env.action_space

    def get_observations(self) -> TensorDict:
        obs = torch.cat([e._obs_buf for e in self._envs], dim=0)
        return TensorDict({"policy": obs.clone()}, batch_size=[self.num_envs])

    def step(self, actions: torch.Tensor):
        actions = actions.clamp(-self.cfg.clip_actions, self.cfg.clip_actions)
        results = [None] * self.num_envs

        def _step_one(i):
            a = actions[i:i+1]
            results[i] = self._envs[i].step(a)

        threads = [threading.Thread(target=_step_one, args=(i,)) for i in range(self.num_envs)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.episode_length_buf += 1

        obs_list, rew_list, done_list, tout_list = [], [], [], []
        log_values = {}
        episodes_list = []  # Collect episode data from terminated envs
        for i, (obs, rew, done, extras) in enumerate(results):
            obs_list.append(obs["policy"][0])
            rew_list.append(rew[0].item())
            done_list.append(done[0].item())
            tout_list.append(extras["time_outs"][0].item())
            for key, value in extras.get("log", {}).items():
                log_values.setdefault(key, []).append(float(value))
            # Collect episode-level data
            if "episodes" in extras:
                episodes_list.extend(extras["episodes"])

        obs = torch.stack(obs_list)
        rewards = torch.tensor(rew_list, dtype=torch.float32)
        dones = torch.tensor(done_list, dtype=torch.long)
        time_outs = torch.tensor(tout_list, dtype=torch.bool)

        done_ids = dones.nonzero(as_tuple=False).flatten().cpu().numpy()
        if len(done_ids) > 0:
            self.episode_length_buf[done_ids] = 0

        aggregated_log = {
            key: sum(values) / len(values)
            for key, values in log_values.items()
            if values
        }
        # Most task logs are population means, but these residual diagnostics
        # have different reduction semantics.  Each threaded child owns one
        # environment, so averaging ``residual_rad_open_mean`` over *all*
        # children would multiply the true open-window mean by the gate duty
        # cycle.  That made the PPO rollback metric artificially small whenever
        # only a few environments were between release and contact.  Likewise a
        # field named ``*_max`` must retain the maximum across children.
        if log_values.get("residual_rad_max"):
            aggregated_log["residual_rad_max"] = max(
                log_values["residual_rad_max"]
            )
        open_values = log_values.get("residual_rad_open_mean")
        open_weights = log_values.get("residual_gate_open_rate")
        if open_values and open_weights and len(open_values) == len(open_weights):
            open_weight = sum(open_weights)
            aggregated_log["residual_rad_open_mean"] = (
                sum(value * weight for value, weight in zip(open_values, open_weights))
                / open_weight
                if open_weight > 0.0 else 0.0
            )

        extras = {
            "time_outs": time_outs,
            "log": aggregated_log,
        }
        # Add aggregated episode data
        if episodes_list:
            extras["episodes"] = episodes_list
        return TensorDict({"policy": obs}, batch_size=[self.num_envs]), rewards, dones, extras

    def close(self):
        for e in self._envs:
            e.close()

    def seed(self, seed: int):
        np.random.seed(seed)
