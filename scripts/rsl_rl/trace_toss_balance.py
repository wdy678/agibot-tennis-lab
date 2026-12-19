"""Trace body tilt around the toss to see when a policy loses its balance.

Answers: does the robot tip over while launching, or only afterwards?
"""

import argparse
import json
import pathlib
import sys

import gymnasium as gym

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Agibot-A3-OmniHand-Ball-Toss-v0")
parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--episodes", type=int, default=3)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True)
args = parser.parse_args()
app = AppLauncher(args).app

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from list_envs import import_packages  # noqa: E402

sys.path.pop(0)
import_packages()

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from agibot_tennis_lab.utils.parser_cfg import parse_env_cfg  # noqa: E402


def main() -> None:
    checkpoint = args.checkpoint.expanduser().resolve()
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.seed = 7
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args.device

    env = gym.make(args.task, cfg=env_cfg)
    wrapped = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(str(checkpoint), load_optimizer=False)
    policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

    inner = wrapped.unwrapped
    robot = inner.scene["robot"]
    metrics = inner.release_metrics
    steps = int(round(env_cfg.episode_length_s / (env_cfg.sim.dt * env_cfg.decimation)))

    obs = wrapped.get_observations().to(args.device)
    rows = []
    release_step = torch.full((inner.num_envs,), -1, dtype=torch.long, device=inner.device)
    try:
        for step in range(1, steps * args.episodes + 1):
            with torch.inference_mode():
                obs, _, dones, _ = wrapped.step(policy(obs))
            ep_step = inner.episode_length_buf.clone()
            just_released = (release_step < 0) & metrics.released
            release_step[just_released] = ep_step[just_released]
            tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)).abs()
            rows.append(
                {
                    "step": step,
                    "ep_step_mean": round(float(ep_step.float().mean()), 1),
                    "tilt_mean": round(float(tilt.mean()), 4),
                    "tilt_max": round(float(tilt.max()), 4),
                    "root_h_min": round(float(robot.data.root_pos_w[:, 2].min()), 4),
                    "released": int(metrics.released.sum()),
                    "success": int(metrics.success.sum()),
                    "dones": int(dones.sum()),
                }
            )
            release_step[dones.bool()] = -1
    finally:
        wrapped.close()

    # Report the per-episode-step profile: how tilt grows after the launch.
    by_ep_step = {}
    for row in rows:
        key = int(row["ep_step_mean"] // 10 * 10)
        by_ep_step.setdefault(key, []).append(row["tilt_mean"])
    profile = {k: round(sum(v) / len(v), 4) for k, v in sorted(by_ep_step.items())}
    print("TILT_PROFILE=" + json.dumps(profile, sort_keys=True), flush=True)
    print("TRACE_TAIL=" + json.dumps(rows[:60], sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
