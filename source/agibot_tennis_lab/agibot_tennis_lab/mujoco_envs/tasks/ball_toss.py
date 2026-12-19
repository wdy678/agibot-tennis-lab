"""Ball toss task for MuJoCo VecEnv.

Implements left-hand vertical toss with 32D action (15 balance + 7 left arm + 10 fingers)
and 114D observation. Uses weld constraint for ball grasp, release by deactivating weld.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from ..adapters import (
    BALANCE_JOINT_NAMES,
    LEFT_ARM_JOINT_NAMES,
    FINGER_JOINT_NAMES,
    resolve_dof_indices,
    resolve_indices,
    resolve_joint_ids,
    resolve_actuator_indices,
)
from ..base_env import MuJoCoEnvCfg, MuJoCoVecEnv


# Action/observation dimensions
TOSS_ACTION_DIM = 32  # 15 balance + 7 left arm + 10 fingers
TOSS_OBS_DIM = 114

# Episode timing (match Isaac Lab)
HOLD_TIME_S = 0.15
TOSS_WINDOW_S = 1.10
POST_TOSS_SETTLE_S = 1.90
EPISODE_LENGTH_S = HOLD_TIME_S + TOSS_WINDOW_S + POST_TOSS_SETTLE_S  # 3.15s

# Ball grasp pose in palm frame (from weld constraint in a3_omnihand_scene.xml)
BALL_IN_PALM_POS = np.array([0.042, -0.005, 0.055], dtype=np.float32)

# Joint names for toss task
TOSS_JOINT_NAMES = BALANCE_JOINT_NAMES + LEFT_ARM_JOINT_NAMES + FINGER_JOINT_NAMES


class BallTossEnv(MuJoCoVecEnv):
    """Ball toss environment with weld-based grasp."""

    def __init__(self, cfg: MuJoCoEnvCfg | None = None, device: str = "cpu"):
        # Override episode length
        if cfg is None:
            cfg = MuJoCoEnvCfg()
        cfg.episode_length_s = EPISODE_LENGTH_S

        # Initialize all attributes needed by _reset_single and _compute_obs_single
        # BEFORE super().__init__() because it calls _init_all() and _compute_observations()
        self._weld_eq_id = -1
        self._ball_body_id = -1
        self._phase_buf = torch.zeros(cfg.num_envs, dtype=torch.float32, device=torch.device(device))
        self._ball_released = torch.zeros(cfg.num_envs, dtype=torch.bool, device=torch.device(device))
        self._initial_ball_pos = torch.zeros(cfg.num_envs, 3, dtype=torch.float32, device=torch.device(device))
        self._release_ball_pos = torch.zeros(cfg.num_envs, 3, dtype=torch.float32, device=torch.device(device))
        self._release_ball_vel = torch.zeros(cfg.num_envs, 3, dtype=torch.float32, device=torch.device(device))
        self._max_ball_height = torch.zeros(cfg.num_envs, dtype=torch.float32, device=torch.device(device))
        
        # These will be set after model is loaded, but need dummy values for now
        self._toss_qpos_adr = np.array([], dtype=np.int64)
        self._toss_dof_adr = np.array([], dtype=np.int64)
        self._toss_jnt_ids = np.array([], dtype=np.int64)
        self._toss_act_ids = np.array([], dtype=np.int64)
        self._default_left_arm_pos = torch.tensor([], dtype=torch.float32, device=torch.device(device))
        self._default_finger_pos = torch.tensor([], dtype=torch.float32, device=torch.device(device))
        self._left_arm_action_scales = torch.tensor([], dtype=torch.float32, device=torch.device(device))
        self._finger_action_scales = torch.tensor([], dtype=torch.float32, device=torch.device(device))

        super().__init__(cfg=cfg, device=device)

        # Now initialize model-dependent attributes
        self._weld_eq_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_weld"
        )
        self._ball_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "toss_ball"
        )

        # Override action/obs dimensions
        self.num_actions = TOSS_ACTION_DIM

        # Resolve joint indices for toss task
        all_names = TOSS_JOINT_NAMES
        self._toss_qpos_adr = resolve_indices(self.model, all_names)
        self._toss_dof_adr = resolve_dof_indices(self.model, all_names)
        self._toss_jnt_ids = resolve_joint_ids(self.model, all_names)
        self._toss_act_ids = resolve_actuator_indices(self.model, all_names)

        # Action scales for left arm and fingers
        self._left_arm_action_scales = torch.tensor(
            [0.15] * 7, dtype=torch.float32, device=self.device
        )
        self._finger_action_scales = torch.tensor(
            [0.1] * 10, dtype=torch.float32, device=self.device
        )

        # Default positions for left arm and fingers
        self._default_left_arm_pos = torch.tensor(
            [self._default_qpos[a] for a in resolve_indices(self.model, LEFT_ARM_JOINT_NAMES)],
            dtype=torch.float32, device=self.device,
        )
        self._default_finger_pos = torch.tensor(
            [self._default_qpos[a] for a in resolve_indices(self.model, FINGER_JOINT_NAMES)],
            dtype=torch.float32, device=self.device,
        )

        # Resize observation buffer and last action buffer
        self._obs_buf = torch.zeros(
            self.num_envs, TOSS_OBS_DIM, dtype=torch.float32, device=self.device,
        )
        self._last_action = torch.zeros(
            self.num_envs, TOSS_ACTION_DIM, dtype=torch.float32, device=self.device,
        )

        # Re-initialize with actual model data
        self._init_all()
        self._compute_observations()

        self.observation_space = type('Box', (), {'shape': (TOSS_OBS_DIM,)})()
        self.action_space = type('Box', (), {'shape': (TOSS_ACTION_DIM,)})()

    def _reset_single(self, env_id: int, add_noise: bool = True):
        """Reset single environment with ball in palm."""
        super()._reset_single(env_id, add_noise)

        # Re-activate weld to hold ball
        if self._weld_eq_id >= 0:
            self.data[env_id].eq_active[self._weld_eq_id] = 1

        # Reset phase tracking
        self._phase_buf[env_id] = 0.0
        self._ball_released[env_id] = False

        # Record initial ball position
        d = self.data[env_id]
        ball_pos = d.xpos[self._ball_body_id].copy()
        self._initial_ball_pos[env_id] = torch.from_numpy(ball_pos)
        self._release_ball_pos[env_id] = torch.from_numpy(ball_pos)
        self._release_ball_vel[env_id] = 0.0
        self._max_ball_height[env_id] = ball_pos[2]

    def step(self, actions: torch.Tensor):
        """Step environment with 32D actions."""
        actions = actions.clamp(-self.cfg.clip_actions, self.cfg.clip_actions)
        self._last_action = actions.clone()

        # Split actions: [0:15] balance, [15:22] left arm, [22:32] fingers
        balance_actions = actions[:, :15]
        left_arm_actions = actions[:, 15:22]
        finger_actions = actions[:, 22:32]

        # Compute targets
        balance_targets = self._default_balance_pos + balance_actions * self._action_scales
        left_arm_targets = self._default_left_arm_pos + left_arm_actions * self._left_arm_action_scales
        finger_targets = self._default_finger_pos + finger_actions * self._finger_action_scales

        # Apply controls
        for i in range(self.num_envs):
            d = self.data[i]

            # Balance joints (waist + legs)
            for j, act_id in enumerate(self._balance_act_ids):
                d.ctrl[act_id] = float(balance_targets[i, j].item())

            # Left arm joints
            left_arm_act_ids = resolve_actuator_indices(self.model, LEFT_ARM_JOINT_NAMES)
            for j, act_id in enumerate(left_arm_act_ids):
                d.ctrl[act_id] = float(left_arm_targets[i, j].item())

            # Finger joints
            finger_act_ids = resolve_actuator_indices(self.model, FINGER_JOINT_NAMES)
            for j, act_id in enumerate(finger_act_ids):
                d.ctrl[act_id] = float(finger_targets[i, j].item())

            # Release ball after hold phase (0.15s = 15 steps at 100Hz)
            phase = self._phase_buf[i].item()
            if phase >= HOLD_TIME_S and not self._ball_released[i]:
                if self._weld_eq_id >= 0:
                    d.eq_active[self._weld_eq_id] = 0
                self._ball_released[i] = True

                # Record release state
                ball_pos = d.xpos[self._ball_body_id].copy()
                ball_vel = d.qvel[self._ball_body_id * 6 : self._ball_body_id * 6 + 3].copy()
                self._release_ball_pos[i] = torch.from_numpy(ball_pos)
                self._release_ball_vel[i] = torch.from_numpy(ball_vel)

            # Step physics
            for _ in range(self.cfg.decimation):
                mujoco.mj_step(self.model, d)

        self.episode_length_buf += 1
        self._phase_buf += self.cfg.sim_dt * self.cfg.decimation

        # Update max ball height
        for i in range(self.num_envs):
            ball_height = self.data[i].xpos[self._ball_body_id, 2]
            self._max_ball_height[i] = max(self._max_ball_height[i].item(), ball_height)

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

    def _compute_obs_single(self, i: int):
        """Compute 114D observation for single environment."""
        # Skip if not fully initialized yet (called during super().__init__())
        if len(self._toss_qpos_adr) == 0:
            return
            
        d = self.data[i]
        o = np.zeros(TOSS_OBS_DIM, dtype=np.float32)

        # Base pose and velocity
        quat = d.qpos[3:7]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, quat)
        R = R.reshape(3, 3)

        o[0:3] = (R.T @ d.qvel[0:3]).astype(np.float32)  # base_lin_vel (scale 0.5)
        o[3:6] = d.sensordata[self._gyro_start:self._gyro_start + 3]  # base_ang_vel (scale 0.25)
        o[6:9] = (R.T @ np.array([0.0, 0.0, -9.81])).astype(np.float32)  # projected_gravity
        o[9] = np.float32(d.qpos[2])  # base_height

        # Joint positions (relative to default)
        joint_pos = np.array([d.qpos[a] for a in self._toss_qpos_adr], dtype=np.float32)
        default_pos = np.array([self._default_qpos[a] for a in self._toss_qpos_adr], dtype=np.float32)
        o[10:42] = joint_pos - default_pos  # 32D joint_pos_rel

        # Joint velocities
        joint_vel = np.array([d.qvel[a] for a in self._toss_dof_adr], dtype=np.float32)
        o[42:74] = joint_vel * 0.1  # 32D joint_vel (scale 0.1)

        # Ball state in palm frame
        ball_pos_world = d.xpos[self._ball_body_id]
        palm_pos = d.xpos[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "L_palm")]
        ball_in_palm = R.T @ (ball_pos_world - palm_pos)
        o[74:77] = ball_in_palm.astype(np.float32)  # ball_pos_in_palm

        # Ball velocity in palm frame
        ball_vel_world = d.qvel[self._ball_body_id * 6 : self._ball_body_id * 6 + 3]
        ball_vel_in_palm = R.T @ ball_vel_world
        o[77:80] = ball_vel_in_palm.astype(np.float32) * 0.2  # ball_vel_in_palm (scale 0.2)

        # Release phase (clamped to TOSS_WINDOW_S)
        phase = min(self._phase_buf[i].item() - HOLD_TIME_S, TOSS_WINDOW_S)
        o[80] = max(0.0, phase)  # release_phase

        # Ball contact (placeholder, would need contact sensor)
        o[81] = 0.0  # ball_contact (scale 10.0)

        # Last action
        o[82:114] = self._last_action[i].cpu().numpy()  # 32D last_action

        self._obs_buf[i] = torch.from_numpy(o)

    def _compute_rewards(self, actions: torch.Tensor) -> torch.Tensor:
        """Compute rewards for ball toss."""
        rewards = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        for i in range(self.num_envs):
            r = 0.0

            # Standing upright reward
            d = self.data[i]
            quat = d.qpos[3:7]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, quat)
            R = R.reshape(3, 3)
            proj_grav = R.T @ np.array([0.0, 0.0, -9.81])
            tilt = float(np.linalg.norm(proj_grav[:2]))
            r += 5.0 * float(np.exp(-(tilt / 0.2) ** 2))

            # Height reward
            height = float(d.qpos[2])
            default_height = float(self._default_qpos[2])
            r += 5.0 * float(np.exp(-((height - default_height) / 0.1) ** 2))

            # Ball toss reward (after release)
            if self._ball_released[i]:
                ball_height = float(d.xpos[self._ball_body_id, 2])
                release_height = self._release_ball_pos[i, 2].item()
                rise = ball_height - release_height

                # Height reward (target 0.4-0.55m)
                if 0.3 <= rise <= 0.7:
                    r += 10.0 * float(np.exp(-((rise - 0.5) / 0.1) ** 2))

                # Vertical velocity reward (encourage upward toss)
                ball_vel_z = self._release_ball_vel[i, 2].item()
                if ball_vel_z > 0:
                    r += 2.0 * min(ball_vel_z, 3.0)

            rewards[i] = r

        return rewards

    def _compute_terminations(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute termination conditions."""
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        time_outs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        for i in range(self.num_envs):
            d = self.data[i]
            quat = d.qpos[3:7]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, quat)
            R = R.reshape(3, 3)
            proj_grav = R.T @ np.array([0.0, 0.0, -9.81])
            cos_tilt = np.clip(-proj_grav[2] / 9.81, -1.0, 1.0)
            tilt = float(np.arccos(cos_tilt))
            height = float(d.qpos[2])

            # Terminate if fallen
            if tilt > 0.60 or height < 0.80:
                terminated[i] = True

            # Time out at episode end
            if self.episode_length_buf[i] >= self.max_episode_length:
                time_outs[i] = True

        return terminated, time_outs


# Import TensorDict at module level
from tensordict import TensorDict
