"""Replay and record the staged descending-ball strike policy."""

from __future__ import annotations

import argparse
import pathlib
import sys

import gymnasium as gym
from gymnasium.wrappers.rendering import RecordVideo

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Agibot-A3-OmniHand-Ball-Strike-v0")
parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
parser.add_argument("--video_length", type=int, default=500)
parser.add_argument("--video_name", default="ball_strike")
parser.add_argument("--trace", action="store_true", help="Print ball/racket geometry during replay.")
parser.add_argument("--zero_action", action="store_true", help="Use zero balance action; useful for checking the default standing pose.")
parser.add_argument("--root_height", type=float, help="Override the robot reset root height for a standing audit.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from list_envs import import_packages  # noqa: E402

sys.path.pop(0)
import_packages()

from agibot_tennis_lab.utils.parser_cfg import parse_env_cfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from agibot_tennis_lab.tasks.ball_strike.mdp.strike import racket_pos_w  # noqa: E402


def main() -> pathlib.Path:
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    env_cfg.seed = 123
    if args.root_height is not None:
        root_pos = list(env_cfg.scene.robot.init_state.pos)
        root_pos[2] = args.root_height
        env_cfg.scene.robot.init_state.pos = tuple(root_pos)
    env_cfg.viewer.eye = (2.2, 2.0, 1.5)
    env_cfg.viewer.lookat = (0.45, 0.0, 1.1)
    env_cfg.viewer.origin_type = "world"
    env_cfg.viewer.asset_name = None
    env_cfg.viewer.env_index = 0

    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args.device
    video_dir = checkpoint.parent / "videos" / "play"
    env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=str(video_dir),
        step_trigger=lambda step: step == 0,
        video_length=args.video_length,
        name_prefix=f"{checkpoint.stem}_{args.video_name}",
        disable_logger=True,
    )
    env = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(str(checkpoint), load_optimizer=False)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    obs = env.get_observations().to(args.device)
    try:
        for step in range(min(args.video_length, round(env.unwrapped.max_episode_length_s / env.unwrapped.step_dt))):
            with torch.inference_mode():
                action = torch.zeros_like(policy(obs)) if args.zero_action else policy(obs)
                obs, _, dones, _ = env.step(action)
            if args.trace and step % 20 == 0:
                ball = env.unwrapped.scene["ball"]
                robot = env.unwrapped.scene["robot"]
                ball_pos = ball.data.root_pos_w[0]
                ball_vel = ball.data.root_lin_vel_w[0]
                racket = racket_pos_w(env.unwrapped)[0]
                distance = torch.linalg.vector_norm(ball_pos - racket)
                tilt = torch.linalg.vector_norm(robot.data.projected_gravity_b[0, :2])
                root_height = robot.data.root_pos_w[0, 2]
                root_xy = robot.data.root_pos_w[0, :2]
                root_vel = robot.data.root_lin_vel_w[0]
                left_foot_id = robot.find_bodies("left_ankle_roll_Link")[0][0]
                right_foot_id = robot.find_bodies("right_ankle_roll_Link")[0][0]
                foot_z = robot.data.body_pos_w[0, [left_foot_id, right_foot_id], 2]
                print(
                    f"STRIKE_TRACE step={step:03d} time={float((step + 1) * env.unwrapped.step_dt):.2f} "
                    f"ball_pos={ball_pos.tolist()} ball_vel={ball_vel.tolist()} "
                    f"racket_pos={racket.tolist()} distance={float(distance):.3f} "
                    f"contact={bool(env.unwrapped.strike_metrics.contact[0])} "
                    f"valid={bool(env.unwrapped.strike_metrics.valid_contact[0])} "
                    f"root_xy={root_xy.tolist()} root_z={float(root_height):.3f} "
                    f"root_vel={root_vel.tolist()} foot_link_z={foot_z.tolist()} "
                    f"tilt_sin={float(tilt):.3f}",
                    flush=True,
                )
            if bool(dones[0]):
                break
    finally:
        env.close()

    videos = sorted(video_dir.glob(f"{checkpoint.stem}_{args.video_name}*.mp4"), key=lambda p: p.stat().st_mtime_ns)
    if not videos:
        raise FileNotFoundError(f"No recorded video found in {video_dir}")
    return videos[-1].resolve()


if __name__ == "__main__":
    try:
        print(f"BALL_STRIKE_VIDEO={main()}", flush=True)
    finally:
        app.close()
