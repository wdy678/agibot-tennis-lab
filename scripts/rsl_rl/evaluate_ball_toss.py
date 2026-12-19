"""Deterministically evaluate an A3 OmniHand vertical-toss checkpoint."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Agibot-A3-OmniHand-Ball-Toss-v0")
parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--num_episodes", type=int, default=2048)
parser.add_argument("--root_tilt_jitter", type=float, default=0.0, help="Initial roll/pitch range in radians.")
parser.add_argument("--root_velocity_jitter", type=float, default=0.0, help="Initial base velocity range.")
parser.add_argument("--joint_position_jitter", type=float, default=0.0, help="Initial joint offset range in radians.")
parser.add_argument("--joint_velocity_jitter", type=float, default=0.0, help="Initial joint velocity range in rad/s.")
parser.add_argument("--ball_position_jitter", type=float, default=0.0002, help="Palm-local ball XY range in metres.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from list_envs import import_packages  # noqa: E402

sys.path.pop(0)
import_packages()

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from agibot_tennis_lab.utils.parser_cfg import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402


def main() -> None:
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.seed = 123
    env_cfg.events.reset_root.params["pose_range"] = {
        "roll": (-args.root_tilt_jitter, args.root_tilt_jitter),
        "pitch": (-args.root_tilt_jitter, args.root_tilt_jitter),
    }
    v = args.root_velocity_jitter
    env_cfg.events.reset_root.params["velocity_range"] = {
        key: (-v, v) for key in ("x", "y", "z", "roll", "pitch", "yaw")
    }
    env_cfg.events.reset_robot.params["position_range"] = (
        -args.joint_position_jitter,
        args.joint_position_jitter,
    )
    env_cfg.events.reset_robot.params["velocity_range"] = (
        -args.joint_velocity_jitter,
        args.joint_velocity_jitter,
    )
    env_cfg.events.reset_ball.params["position_jitter"] = args.ball_position_jitter
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args.device
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(str(checkpoint), load_optimizer=False)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    obs = env.get_observations().to(args.device)
    totals: dict[str, float] = {}
    trials = 0.0
    weighted_mean_keys = {
        "Release/hold_success_rate",
        "Release/release_rate",
        "Release/vertical_toss_success_rate",
        "Release/mean_max_rise_m",
        "Release/mean_max_xy_drift_m",
        "Release/failure_hold_rate",
        "Release/failure_release_rate",
        "Release/failure_height_rate",
        "Release/failure_height_low_rate",
        "Release/failure_height_high_rate",
        "Release/failure_straight_rate",
        "Release/failure_other_rate",
    }
    try:
        while trials < args.num_episodes:
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, _, extras = env.step(actions)
            log = extras.get("log", {})
            batch_trials = float(log.get("Release/trial_count", 0.0))
            if batch_trials <= 0.0:
                continue
            trials += batch_trials
            totals["Release/trial_count"] = trials
            totals["Release/vertical_toss_success_count"] = totals.get(
                "Release/vertical_toss_success_count", 0.0
            ) + float(log.get("Release/vertical_toss_success_count", 0.0))
            for key in weighted_mean_keys:
                if key in log:
                    totals[key] = totals.get(key, 0.0) + float(log[key]) * batch_trials
    finally:
        env.close()

    report = {
        "checkpoint": str(checkpoint),
        "episodes": int(trials),
        "successes": int(round(totals.get("Release/vertical_toss_success_count", 0.0))),
    }
    report["success_rate"] = report["successes"] / trials
    for key in sorted(weighted_mean_keys):
        if key in totals:
            report[key.removeprefix("Release/")] = totals[key] / trials
    print("BALL_TOSS_EVAL=" + json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
