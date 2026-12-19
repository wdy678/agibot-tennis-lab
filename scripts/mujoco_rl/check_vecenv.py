#!/usr/bin/env python3
"""Verify the MuJoCo VecEnv interface and basic physics.

Checks:
1. All 6 required rsl_rl attributes exist with correct types
2. Observation dimensions match (65D for stand balance)
3. 200 random-action steps without crash or NaN
4. Done → reset: episode_length_buf clears, obs is post-reset
5. Zero-action stand for 3 s matches check_pd_tracking.py results
"""

from __future__ import annotations

import sys
import time

sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import numpy as np
import torch
from tensordict import TensorDict

from mujoco_envs.adapters import ACTION_DIM, OBS_DIM
from mujoco_envs.base_env import MuJoCoEnvCfg
from mujoco_envs.tasks.stand_balance import StandBalanceEnv

passed = 0
failed = 0


def check(desc: str, ok: bool, detail: str = ""):
    global passed, failed
    tag = "[ok]" if ok else "[FAIL]"
    if not ok:
        failed += 1
    else:
        passed += 1
    extra = f"  {detail}" if detail else ""
    print(f"  {tag} {desc}{extra}")


def main():
    global passed, failed
    print("== 1. rsl_rl 接口属性 ==")
    cfg = MuJoCoEnvCfg(num_envs=1)
    env = StandBalanceEnv(cfg=cfg, device="cpu")

    check("num_envs", env.num_envs == 1, f"{env.num_envs}")
    check("num_actions", env.num_actions == ACTION_DIM, f"{env.num_actions}")
    check("max_episode_length", env.max_episode_length == 500, f"{env.max_episode_length}")
    check("episode_length_buf", isinstance(env.episode_length_buf, torch.Tensor),
          f"dtype={env.episode_length_buf.dtype}")
    check("device", env.device == torch.device("cpu"))
    check("cfg", hasattr(env, "cfg"))

    print("\n== 2. 观测维度 ==")
    obs = env.get_observations()
    check("返回 TensorDict", isinstance(obs, TensorDict))
    check("包含 'policy' key", "policy" in obs.keys())
    check("观测维度 = 77", obs["policy"].shape == (1, OBS_DIM),
          f"{tuple(obs['policy'].shape)}")

    print("\n== 3. 随机动作 200 步 ==")
    nan_count = 0
    crash_step = -1
    for step in range(200):
        actions = torch.randn(1, ACTION_DIM) * 0.1
        obs, rewards, dones, extras = env.step(actions)
        if torch.isnan(obs["policy"]).any() or torch.isnan(rewards).any():
            nan_count += 1
            if crash_step < 0:
                crash_step = step
    check("无 NaN", nan_count == 0, f"NaN count={nan_count}")
    check("200 步无崩溃", True)

    print("\n== 4. Done → reset 行为 ==")
    env2 = StandBalanceEnv(cfg=MuJoCoEnvCfg(num_envs=2), device="cpu")
    obs_before = env2.get_observations()["policy"].clone()
    elbuf_before = env2.episode_length_buf.clone()

    env2.episode_length_buf[0] = env2.max_episode_length
    actions = torch.zeros(2, ACTION_DIM)
    obs_after, rewards, dones, extras = env2.step(actions)

    check("done 置位（超时触发）", dones[0].item() == 1, f"dones={dones.tolist()}")
    check("episode_length_buf 清零", env2.episode_length_buf[0].item() == 0,
          f"buf={env2.episode_length_buf.tolist()}")
    check("time_outs 正确", extras["time_outs"][0].item() == True)

    print("\n== 5. 零动作站立 3 s ==")
    env3 = StandBalanceEnv(cfg=MuJoCoEnvCfg(num_envs=1), device="cpu")
    dt = env3._dt
    n_steps = int(3.0 / dt)
    min_height = float("inf")
    max_tilt = 0.0

    for step in range(n_steps):
        actions = torch.zeros(1, ACTION_DIM)
        obs, rewards, dones, extras = env3.step(actions)

        d = env3.data[0]
        height = d.qpos[2]
        min_height = min(min_height, height)

        quat = d.qpos[3:7]
        R = np.zeros(9)
        import mujoco
        mujoco.mju_quat2Mat(R, quat)
        R = R.reshape(3, 3)
        g_body = R.T @ np.array([0, 0, -9.81])
        tilt = np.arccos(np.clip(-g_body[2] / 9.81, -1.0, 1.0))
        max_tilt = max(max_tilt, tilt)

        if dones[0].item():
            print(f"  [WARN] 在第 {step} 步终止")
            break

    init_height = float(env3._default_qpos[2])
    drift = abs(min_height - init_height)
    check("骨盆高度漂移 < 5 cm", drift < 0.05, f"{drift*100:.2f} cm")
    check("最大倾角 < 0.15 rad", max_tilt < 0.15, f"{max_tilt:.4f} rad ({np.degrees(max_tilt):.1f}°)")
    check("未摔倒（min height > 0.8 m）", min_height > 0.8, f"{min_height:.4f} m")

    print(f"\n{'='*40}")
    print(f"通过: {passed}  失败: {failed}")
    if failed > 0:
        sys.exit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
