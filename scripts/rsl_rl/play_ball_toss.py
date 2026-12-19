"""Play an A3 OmniHand vertical-toss policy and optionally record an MP4."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import gymnasium as gym
from gymnasium.wrappers.rendering import RecordVideo

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Agibot-A3-OmniHand-Ball-Toss-v0")
parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--video", action="store_true", help="Record an MP4 next to the checkpoint.")
parser.add_argument(
    "--video_length",
    type=int,
    default=800,
    help="Number of policy steps to play/record (100 steps = 1 s; one episode is ~315 steps).",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.video:
    args.enable_cameras = True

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
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.seed = 123
    # A waist-up three-quarter view makes the palm, ball trajectory and body
    # balance visible in the same frame.
    env_cfg.viewer.eye = (2.2, 2.2, 1.45)
    env_cfg.viewer.lookat = (0.0, 0.0, 1.05)
    env_cfg.viewer.origin_type = "world"
    env_cfg.viewer.asset_name = None
    env_cfg.viewer.env_index = 0

    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args.device
    video_dir = checkpoint.parent / "videos" / "play"
    env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
    if args.video:
        env = RecordVideo(
            env,
            video_folder=str(video_dir),
            step_trigger=lambda step: step == 0,
            video_length=args.video_length,
            name_prefix=f"{checkpoint.stem}_vertical_toss",
            disable_logger=True,
        )
    env = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(str(checkpoint), load_optimizer=False)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    obs = env.get_observations().to(args.device)
    reports: list[dict[str, float]] = []
    try:
        for _ in range(args.video_length):
            with torch.inference_mode():
                obs, _, dones, extras = env.step(policy(obs))
            log = extras.get("log", {})
            if dones.any() and float(log.get("Release/trial_count", 0.0)) > 0.0:
                reports.append(
                    {key.removeprefix("Release/"): float(value) for key, value in log.items() if key.startswith("Release/")}
                )
    finally:
        env.close()

    print("BALL_TOSS_PLAY=" + json.dumps(reports, sort_keys=True), flush=True)
    if args.video:
        videos = list(video_dir.glob(f"{checkpoint.stem}_vertical_toss*.mp4"))
        if videos:
            newest = max(videos, key=lambda path: path.stat().st_mtime_ns)
            print(f"BALL_TOSS_VIDEO={newest.resolve()}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
