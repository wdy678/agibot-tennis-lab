"""Bounded, deterministic physics check. No optimizer, checkpoint or RL training."""

import argparse
import json

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--hold-initial",
    action="store_true",
    help="Keep one environment at the initial closed-hand pose for visual inspection until the window closes.",
)
parser.add_argument(
    "--trace-initial",
    action="store_true",
    help="Print zero-action palm-relative ball state for the first 0.35 seconds.",
)
parser.add_argument(
    "--scripted-toss",
    action="store_true",
    help="Apply a deterministic upward arm target after preparation to validate that the task can launch the ball.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch

from isaaclab.utils.math import quat_apply

from agibot_tennis_lab.tasks.ball_release.env import BallReleaseEnv
from agibot_tennis_lab.tasks.ball_release.robots.a3_31dof_omnihand.ball_release.ball_release_env_cfg import AgibotBallReleaseEnvCfg


def main():
    cfg = AgibotBallReleaseEnvCfg()
    cfg.scene.num_envs = 1 if args.hold_initial else 4
    cfg.sim.device = args.device
    env = BallReleaseEnv(cfg)
    try:
        if args.trace_initial:
            print("TRACE resetting environment", flush=True)
        env.reset()
        if args.trace_initial:
            print("TRACE reset complete", flush=True)
        if args.hold_initial:
            print("Holding the initial ball-release pose; close the simulator window or press Ctrl+C to exit.", flush=True)
            env.sim.pause()
            while app.is_running():
                app.update()
            return
        zero_action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        reports = []
        for step_idx in range(150):
            if args.trace_initial and step_idx == 0:
                print("TRACE starting physics steps", flush=True)
            action = zero_action
            if args.scripted_toss:
                action = zero_action.clone()
                # Action order: waist/legs (15), left arm (7), active hand (10).
                # Follow IK waypoints that move the palm upward while retaining
                # its upward face normal, then open near the expected release.
                if step_idx >= 15:
                    waypoint_actions = [
                        [-0.236, 0.074, 0.002, -0.353, -0.101, -0.106, 0.599],
                        [-0.830, -0.062, 0.300, -0.535, -0.248, 0.144, 1.374],
                        [-1.325, 0.743, -0.469, -0.535, -0.030, -0.936, 1.811],
                        [-2.663, 1.614, -1.977, -0.461, -0.375, -2.291, 1.811],
                        [-3.019, 1.532, -1.766, -0.143, -0.832, -2.000, 1.811],
                    ]
                    waypoint = min((step_idx - 15) // 4, len(waypoint_actions) - 1)
                    action[:, 15:22] = torch.tensor(waypoint_actions[waypoint], device=env.device)
                if step_idx >= 35:
                    action[:, 22:32] = torch.tensor(
                        [0.70, -0.90, 0.60, -0.04, -0.40, -0.40, 0.04, -0.40, 0.04, -0.40], device=env.device
                    )
            _, _, terminated, truncated, info = env.step(action)
            if args.trace_initial and step_idx < 40:
                rel_pos = env.observation_manager.compute_group("policy")[0, 74:77]
                ball = env.scene["ball"]
                robot = env.scene["robot"]
                palm_id = robot.find_bodies("L_palm")[0][0]
                palm_quat = robot.data.body_quat_w[0, palm_id]
                palm_x_w = quat_apply(palm_quat.unsqueeze(0), torch.tensor([[1.0, 0.0, 0.0]], device=env.device))[0]
                palm_vel = robot.data.body_lin_vel_w[0, palm_id]
                projected_gravity = robot.data.projected_gravity_b[0]
                force = env.scene.sensors["ball_contact"].data.net_forces_w_history[0].norm(dim=-1).amax()
                print(
                    f"TRACE step={int(env.episode_length_buf[0])} rel={rel_pos.tolist()} "
                    f"ball_vel={ball.data.root_lin_vel_w[0].tolist()} palm_vel={palm_vel.tolist()} "
                    f"palm_x_w={palm_x_w.tolist()} base_z={float(robot.data.root_pos_w[0, 2]):.4f} "
                    f"gravity_b={projected_gravity.tolist()} "
                    f"force={float(force):.6f} "
                    f"hold={bool(env.release_metrics.hold_ok[0])}",
                    flush=True,
                )
            if (terminated | truncated).any():
                reports.append({key: float(value) for key, value in info.get("log", {}).items() if key.startswith("Release/")})
        print("BALL_RELEASE_CHECK=" + json.dumps(reports), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
