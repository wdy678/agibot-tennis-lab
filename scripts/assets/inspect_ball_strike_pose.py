"""Inspect the OmniHand robot's toss and racket geometry in its default pose."""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch

from isaaclab.utils.math import matrix_from_quat, quat_apply

from agibot_tennis_lab.assets.robots.agibot import A3_MOUNT_OFFSET
from agibot_tennis_lab.tasks.ball_release.env import BallReleaseEnv
from agibot_tennis_lab.tasks.ball_release.robots.a3_31dof_omnihand.ball_release.ball_release_env_cfg import (
    AgibotBallReleaseEnvCfg,
)


def main() -> None:
    cfg = AgibotBallReleaseEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = args.device
    env = BallReleaseEnv(cfg)
    try:
        env.reset()
        robot = env.scene["robot"]
        wrist_id = robot.find_bodies("right_wrist_yaw_Link")[0][0]
        palm_id = robot.find_bodies("L_palm")[0][0]
        wrist_pos = robot.data.body_pos_w[0, wrist_id]
        wrist_quat = robot.data.body_quat_w[0, wrist_id]
        offset = torch.tensor(A3_MOUNT_OFFSET, device=env.device).unsqueeze(0)
        racket_pos = wrist_pos + quat_apply(wrist_quat.unsqueeze(0), offset)[0]
        racket_normal = matrix_from_quat(wrist_quat.unsqueeze(0))[0, :, 1]
        print(f"RIGHT_WRIST_POS={wrist_pos.tolist()}", flush=True)
        print(f"RACKET_CENTER={racket_pos.tolist()}", flush=True)
        print(f"RACKET_NORMAL_Y={racket_normal.tolist()}", flush=True)
        print(f"LEFT_PALM_POS={robot.data.body_pos_w[0, palm_id].tolist()}", flush=True)
        print(f"BASE_POS={robot.data.root_pos_w[0].tolist()}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
