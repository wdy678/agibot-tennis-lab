#!/usr/bin/env python3
"""Benchmark MuJoCo VecEnv throughput at different env counts."""

import sys
import time

sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch

from mujoco_envs.base_env import MuJoCoEnvCfg, ThreadedVecEnv


def bench(n_envs: int, n_steps: int = 100, warmup: int = 10):
    cfg = MuJoCoEnvCfg(num_envs=n_envs)
    env = ThreadedVecEnv(cfg=cfg, device="cpu")

    for _ in range(warmup):
        actions = torch.randn(env.num_envs, env.num_actions) * 0.1
        env.step(actions)

    t0 = time.time()
    for _ in range(n_steps):
        actions = torch.randn(env.num_envs, env.num_actions) * 0.1
        env.step(actions)
    dt = time.time() - t0
    sps = n_envs * n_steps / dt

    env.close()
    return sps, dt


def main():
    print(f"{'envs':>5s}  {'steps/s':>8s}  {'time(s)':>8s}")
    print("-" * 30)
    for n in [1, 2, 4, 8, 16]:
        sps, dt = bench(n)
        print(f"{n:5d}  {sps:8.0f}  {dt:8.2f}")


if __name__ == "__main__":
    main()
