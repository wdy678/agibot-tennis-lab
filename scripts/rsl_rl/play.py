"""Play and export an Agibot RSL-RL checkpoint."""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

import gymnasium as gym
from gymnasium.wrappers.rendering import RecordVideo

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=2, help="Number of parallel environments.")
parser.add_argument("--motion_file_1", type=str, required=True, help="Primary/forehand reference-motion NPZ path.")
parser.add_argument("--motion_file_2", type=str, required=True, help="Backhand reference-motion NPZ path.")
parser.add_argument("--video", action="store_true", default=False, help="Capture an MP4 playback video.")
parser.add_argument("--video_length", type=int, default=200, help="Maximum captured video frames.")
parser.add_argument("--max_steps", type=int, default=None, help="Stop after this many policy steps.")
parser.add_argument(
    "--hold_arms",
    action="store_true",
    help="Set both arm residuals to zero while retaining the trained waist/leg controller.",
)
parser.add_argument(
    "--arm_action_scale",
    type=float,
    default=1.0,
    help="Scale both arm residual actions while leaving waist/leg actions unchanged.",
)
parser.add_argument("--stability_trace", action="store_true", help="Print root height, tilt, and planar drift.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import sys, pathlib
sys.path.insert(0, f"{pathlib.Path(__file__).parent.parent}")
from list_envs import import_packages
sys.path.pop(0)

import_packages()

# Collect Agibot tasks after Isaac Sim is initialized and packages are registered.
tasks = sorted([task_spec.id for task_spec in gym.registry.values() if "Agibot" in task_spec.id])
if args_cli.task is not None and args_cli.task not in tasks:
    raise ValueError(f"Task '{args_cli.task}' not found. Available: {tasks}")


def _resolve_motion_file(path_text: str, argument: str) -> str:
    path = pathlib.Path(path_text).expanduser()
    if not path.is_absolute():
        path = pathlib.Path.cwd() / path
    if not path.is_file():
        raise FileNotFoundError(f"{argument} does not exist: {path}")
    return str(path.resolve())


def _configure_motion(env_cfg) -> None:
    forehand = _resolve_motion_file(args_cli.motion_file_1, "motion_file_1")
    backhand = _resolve_motion_file(args_cli.motion_file_2, "motion_file_2")
    env_cfg.commands.motion.motion_file = [forehand, backhand]
    print(f"[INFO] Using paired motions: forehand={forehand} backhand={backhand}")


def main() -> None:
    import gymnasium as gym
    import torch

    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx
    from isaaclab_tasks.utils import get_checkpoint_path

    from agibot_tennis_lab.utils.export_deploy_cfg import export_deploy_cfg
    from agibot_tennis_lab.utils.parser_cfg import parse_env_cfg

    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        entry_point_key="play_env_cfg_entry_point",
    )
    # Align play behavior with Unitree's RobotPlayEnvCfg without changing Agibot's training config.
    env_cfg.scene.num_envs = 1
    env_cfg.episode_length_s = 1e9
    env_cfg.viewer.eye = (7.5, 7.5, 7.5)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.0)
    env_cfg.viewer.origin_type = "world"
    env_cfg.viewer.asset_name = None
    env_cfg.viewer.body_name = None
    env_cfg.viewer.env_index = 0
    agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    env_cfg.sim.device = args_cli.device
    agent_cfg.device = args_cli.device
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))

    resume_path = args_cli.checkpoint or get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    _configure_motion(env_cfg)

    print(f"[INFO] Loading model checkpoint from: {resume_path}")
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if args_cli.video:
        env = RecordVideo(
            env,
            video_folder=os.path.join(os.path.dirname(resume_path), "videos", "play"),
            step_trigger=lambda step: step == 0,
            video_length=args_cli.video_length,
            disable_logger=True,
        )
    env = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    export_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_deploy_cfg(env.unwrapped, os.path.dirname(resume_path))
    normalizer = getattr(runner.alg.policy, "actor_obs_normalizer", None)
    export_policy_as_jit(
        runner.alg.policy,
        normalizer=normalizer,
        path=export_dir,
        filename="policy.pt",
    )
    export_policy_as_onnx(
        runner.alg.policy,
        normalizer=normalizer,
        path=export_dir,
        filename="policy.onnx",
    )

    import time
    import torch
    from isaaclab.utils.math import quat_apply

    obs = env.get_observations().to(agent_cfg.device)
    dt = env.unwrapped.step_dt
    timestep = 0

    pos_thresh = 0.05
    vel_thresh = 0.5
    ori_thresh_deg = 30.0
    base_pos_thresh = 0.1
    cmd = env.unwrapped.command_manager.get_term("racket_target")
    motion_cmd = env.unwrapped.command_manager.get_term("motion")
    robot = env.unwrapped.scene["robot"]
    max_tilt = 0.0
    min_root_height = float("inf")
    max_planar_drift = 0.0

    while simulation_app.is_running():
        start_time = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            if args_cli.hold_arms:
                # Policy action order follows AGIBOT_A3_POLICY_JOINT_NAMES:
                # waist(3), left arm(7), right arm(7), legs(12).
                actions[:, 3:17] = 0.0
            elif args_cli.arm_action_scale != 1.0:
                actions[:, 3:17] *= args_cli.arm_action_scale
            obs, _, _, _ = env.step(actions.to(env.unwrapped.device))

            current_tilt = float(torch.linalg.vector_norm(robot.data.projected_gravity_b[0, :2]))
            current_height = float(robot.data.root_pos_w[0, 2])
            current_drift = float(
                torch.linalg.vector_norm(
                    robot.data.root_pos_w[0, :2] - env.unwrapped.scene.env_origins[0, :2]
                )
            )
            max_tilt = max(max_tilt, current_tilt)
            min_root_height = min(min_root_height, current_height)
            max_planar_drift = max(max_planar_drift, current_drift)

            if args_cli.stability_trace and timestep % 20 == 0:
                tilt = torch.linalg.vector_norm(robot.data.projected_gravity_b[0, :2])
                root_xy = robot.data.root_pos_w[0, :2]
                root_z = robot.data.root_pos_w[0, 2]
                print(
                    f"STABILITY_TRACE step={timestep:03d} time={timestep * dt:.2f} "
                    f"root_xy={root_xy.tolist()} root_z={float(root_z):.3f} "
                    f"tilt_sin={float(tilt):.3f}",
                    flush=True,
                )

            time_to_strike = cmd.time_to_strike[0].item()
            exact_strike = abs(time_to_strike) <= (0.5 * dt + 1e-6)
            if exact_strike:
                clip_id = motion_cmd.clip_id[0].item()
                swing_type = "forehand" if clip_id == 0 else "backhand"
                bpos = robot.data.root_pos_w[0]
                btarget = cmd.base_target_pos_w[0]
                base_err = torch.norm(bpos[:2] - btarget).item()

                widx = cmd._wrist_body_index
                wpos = robot.data.body_pos_w[0, widx]
                wquat = robot.data.body_quat_w[0, widx]
                wlin = robot.data.body_lin_vel_w[0, widx]
                wang = robot.data.body_ang_vel_w[0, widx]
                offset_w = quat_apply(wquat.unsqueeze(0), cmd._mount_offset[0:1]).squeeze(0)
                rpos = wpos + offset_w
                rvel = wlin + torch.cross(wang, offset_w, dim=-1)

                tpos = cmd.racket_target_pos_w[0]
                tvel = cmd.racket_target_vel_w[0]
                pos_err = torch.norm(rpos - tpos).item()
                vel_err = torch.norm(rvel - tvel).item()
                target_vel_dir = tvel / (torch.norm(tvel) + 1e-6)
                normal_cos = torch.sum(cmd.racket_normal_w[0] * target_vel_dir).abs().clamp(0.0, 1.0)
                ori_err_deg = (torch.acos(normal_cos) * (180.0 / torch.pi)).item()

                is_base = base_err < base_pos_thresh
                is_pos = pos_err < pos_thresh
                is_vel = vel_err < vel_thresh
                is_ori = ori_err_deg < ori_thresh_deg
                is_strike_success = is_pos and is_vel and is_ori
                ok = "\u2713"
                no = "\u2717"

                print(f"\n{'=' * 70}")
                print(f"Step {timestep} ({swing_type})")
                print(f"{'=' * 70}")
                print(f"Base Position (XY):    [{bpos[0]:7.3f}, {bpos[1]:7.3f}]")
                print(f"Base Target (XY):      [{btarget[0]:7.3f}, {btarget[1]:7.3f}]")
                print(f"Base Error:            {base_err:.4f}m  {ok if is_base else no}")
                print(f"{'-' * 70}")
                print(f"Racket Position:       [{rpos[0]:7.3f}, {rpos[1]:7.3f}, {rpos[2]:7.3f}]")
                print(f"Racket Target:         [{tpos[0]:7.3f}, {tpos[1]:7.3f}, {tpos[2]:7.3f}]")
                print(f"Racket Pos Error:      {pos_err:.4f}m  {ok if is_pos else no}")
                print(f"{'-' * 70}")
                print(f"Racket Velocity:       [{rvel[0]:7.3f}, {rvel[1]:7.3f}, {rvel[2]:7.3f}]")
                print(f"Racket Target Vel:     [{tvel[0]:7.3f}, {tvel[1]:7.3f}, {tvel[2]:7.3f}]")
                print(f"Racket Vel Error:      {vel_err:.4f}m/s {ok if is_vel else no}")
                print(f"{'-' * 70}")
                print(f"Racket Ori Error:      {ori_err_deg:.2f}deg {ok if is_ori else no}")
                print(f"Strike Success:        {ok if is_strike_success else no} (pos<0.05m, vel<0.5m/s, ori<30deg)")
                print(f"{'=' * 70}\n")

        timestep += 1
        if args_cli.max_steps is not None and timestep >= args_cli.max_steps:
            break
        if args_cli.video and timestep == args_cli.video_length:
            break

        sleep_time = dt - (time.time() - start_time)
        if sleep_time > 0:
            time.sleep(sleep_time)

    if args_cli.max_steps is not None:
        passed = min_root_height >= 0.95 and max_tilt <= 0.20 and max_planar_drift <= 0.15
        print(
            f"STABILITY_SUMMARY steps={timestep} duration={timestep * dt:.2f}s "
            f"min_root_z={min_root_height:.3f} max_tilt_sin={max_tilt:.3f} "
            f"max_planar_drift={max_planar_drift:.3f} pass={passed}",
            flush=True,
        )
    env.close()


if __name__ == "__main__":
    failed = False
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        failed = True
    finally:
        simulation_app.close()
    if failed:
        sys.exit(1)
