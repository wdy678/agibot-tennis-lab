"""Does the toss robot stay upright for a full episode with no policy at all?

This isolates "the toss destabilises the body" from "the default stance is not
stable for 3 s".  No optimizer, no checkpoint, no training.
"""

import argparse
import json

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument(
    "--mode",
    choices=("zero_action", "hold_default"),
    default="zero_action",
    help="zero_action keeps the policy output at zero; hold_default re-commands the default pose every step.",
)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True)
args = parser.parse_args()
app = AppLauncher(args).app

import torch

from agibot_tennis_lab.tasks.ball_release.env import BallReleaseEnv
from agibot_tennis_lab.tasks.ball_release.robots.a3_31dof_omnihand.ball_release.ball_release_env_cfg import (
    AgibotBallReleaseEnvCfg,
)


def main():
    cfg = AgibotBallReleaseEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    env = BallReleaseEnv(cfg)
    robot = env.scene["robot"]
    steps = int(round(cfg.episode_length_s / (cfg.sim.dt * cfg.decimation)))
    samples = []
    try:
        env.reset()
        action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        first_done = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        for step in range(1, steps + 1):
            _, _, terminated, truncated, _ = env.step(action)
            done = terminated | truncated
            newly = done & alive
            first_done[newly] = step
            alive &= ~done
            tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)).abs()
            if step % 20 == 0 or step == steps:
                samples.append(
                    {
                        "step": step,
                        "t_s": round(step * cfg.sim.dt * cfg.decimation, 3),
                        "alive": int(alive.sum()),
                        "root_h_mean": round(float(robot.data.root_pos_w[:, 2].mean()), 4),
                        "tilt_max_rad": round(float(tilt.max()), 4),
                    }
                )
        print(
            "STAND_CHECK="
            + json.dumps(
                {
                    "mode": args.mode,
                    "episode_steps": steps,
                    "num_envs": env.num_envs,
                    "survived_full_episode": int(alive.sum()),
                    "first_done_steps": sorted(int(x) for x in first_done.tolist()),
                    "trace": samples,
                },
                sort_keys=True,
            ),
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
