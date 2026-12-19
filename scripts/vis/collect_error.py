"""Script to run batched inference and export strike-time sampling data."""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import pathlib
import sys

from isaaclab.app import AppLauncher

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RSL_RL_SCRIPT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "rsl_rl"))
if RSL_RL_SCRIPT_DIR not in sys.path:
    sys.path.insert(0, RSL_RL_SCRIPT_DIR)
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Collect strike-time error samples for A3.")
parser.add_argument("--num_envs", type=int, default=4096, help="Number of environments.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--motion_file_1", type=str, required=True, help="Forehand reference-motion NPZ path.")
parser.add_argument("--motion_file_2", type=str, required=True, help="Backhand reference-motion NPZ path.")
parser.add_argument(
    "--target_samples",
    type=int,
    default=50000,
    help="Stop after collecting this many strike-time samples.",
)
parser.add_argument(
    "--save_path",
    type=str,
    default=None,
    help="Output CSV path. Default: <log_dir>/error/strike_samples.csv",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import time
import numpy as np
import torch
import gymnasium as gym

from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path

from agibot_tennis_lab.utils.parser_cfg import parse_env_cfg
import agibot_tennis_lab.tasks  # noqa: F401


def _resolve_motion_file(path_text: str, argument: str) -> str:
    path = pathlib.Path(path_text).expanduser()
    if not path.is_absolute():
        path = pathlib.Path.cwd() / path
    if not path.is_file():
        raise FileNotFoundError(f"{argument} does not exist: {path}")
    return str(path.resolve())


def _get_obs(env):
    obs_data = env.get_observations()
    if isinstance(obs_data, tuple):
        return obs_data[0]
    return obs_data


def main():
    if args_cli.target_samples <= 0:
        raise ValueError("--target_samples must be > 0.")

    # Use task registry to parse env cfg (Agibot tasks)
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        entry_point_key="play_env_cfg_entry_point",
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    env_cfg.commands.motion.motion_file = [
        _resolve_motion_file(args_cli.motion_file_1, "motion_file_1"),
        _resolve_motion_file(args_cli.motion_file_2, "motion_file_2"),
    ]

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    print(f"[INFO] Loading experiment from: {log_root_path}")

    if args_cli.checkpoint:
        resume_path = args_cli.checkpoint
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)
    save_path = args_cli.save_path or os.path.join(log_dir, "error", "strike_samples.csv")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO] Loading checkpoint: {resume_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    cmd = env.unwrapped.command_manager.get_term("racket_target")

    obs = _get_obs(env)
    timestep = 0
    total_samples = 0
    sample_batches: list[np.ndarray] = []

    while simulation_app.is_running():
        start_time = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)

            racket_pos_err = torch.norm(cmd.racket_pos_w - cmd.racket_target_pos_w, dim=-1)
            racket_vel_err = torch.norm(cmd.racket_lin_vel_w - cmd.racket_target_vel_w, dim=-1)
            target_vel_dir = cmd.racket_target_vel_w / (
                torch.norm(cmd.racket_target_vel_w, dim=-1, keepdim=True) + 1e-6
            )
            normal_cos = torch.sum(cmd.racket_normal_w * target_vel_dir, dim=-1).abs().clamp(0.0, 1.0)
            racket_ori_err_deg = torch.acos(normal_cos) * (180.0 / torch.pi)
            racket_target_y_local = cmd.racket_target_pos_w[:, 1] - cmd.fixed_station_w[:, 1]
            racket_target_z = cmd.racket_target_pos_w[:, 2]

            # Collect at exact strike step.
            exact_strike = torch.abs(cmd.time_to_strike) <= (0.5 * env.unwrapped.step_dt + 1e-6)
            if exact_strike.any():
                rows = torch.stack(
                    [
                        racket_target_y_local[exact_strike],
                        racket_target_z[exact_strike],
                        racket_pos_err[exact_strike],
                        racket_vel_err[exact_strike],
                        racket_ori_err_deg[exact_strike],
                        cmd.swing_type[exact_strike].to(dtype=racket_pos_err.dtype),
                    ],
                    dim=-1,
                )
                sample_batches.append(rows.detach().cpu().numpy())
                total_samples += rows.shape[0]

        timestep += 1
        if timestep % 100 == 0:
            print(f"[INFO] step={timestep}, collected_samples={total_samples}")

        if total_samples >= args_cli.target_samples:
            print(f"[INFO] Reached {args_cli.target_samples} samples. Stopping.")
            break

        sleep_time = env.unwrapped.step_dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    if sample_batches:
        sample_array = np.concatenate(sample_batches, axis=0)
    else:
        sample_array = np.empty((0, 6), dtype=np.float32)

    if sample_array.shape[0] > 0:
        pos_err = sample_array[:, 2]
        vel_err = sample_array[:, 3]
        ori_err_deg = sample_array[:, 4]
        pos_p = np.percentile(pos_err, [50, 90, 95, 99])
        vel_p = np.percentile(vel_err, [50, 90, 95, 99])
        ori_p = np.percentile(ori_err_deg, [50, 90, 95, 99])
        print(f"[INFO] target_y_local range: [{sample_array[:, 0].min():.4f}, {sample_array[:, 0].max():.4f}]")
        print(f"[INFO] target_z range: [{sample_array[:, 1].min():.4f}, {sample_array[:, 1].max():.4f}]")
        print(f"[INFO] pos_err: mean={pos_err.mean():.4f} std={pos_err.std():.4f} p50={pos_p[0]:.4f} p90={pos_p[1]:.4f} p95={pos_p[2]:.4f} p99={pos_p[3]:.4f}")
        print(f"[INFO] vel_err: mean={vel_err.mean():.4f} std={vel_err.std():.4f} p50={vel_p[0]:.4f} p90={vel_p[1]:.4f} p95={vel_p[2]:.4f} p99={vel_p[3]:.4f}")
        print(f"[INFO] ori_err_deg: mean={ori_err_deg.mean():.2f} std={ori_err_deg.std():.2f} p50={ori_p[0]:.2f} p90={ori_p[1]:.2f} p95={ori_p[2]:.2f} p99={ori_p[3]:.2f}")

    np.savetxt(
        save_path,
        sample_array,
        delimiter=",",
        header="target_y_local,target_z,racket_pos_error_m,racket_vel_error_mps,racket_orientation_error_deg,swing_type",
        comments="",
    )
    print(f"[INFO] Saved {sample_array.shape[0]} samples to: {save_path}")

    # Write error statistics TXT
    stats_path = os.path.join(os.path.dirname(save_path), "strike_stats.txt")
    with open(stats_path, "w") as f:
        f.write("============================================================\n")
        f.write(f"Strike-Time Error Statistics\n")
        f.write(f"Total samples: {sample_array.shape[0]}\n")
        f.write("============================================================\n\n")

        if sample_array.shape[0] > 0:
            pos_p = np.percentile(pos_err, [10, 25, 50, 75, 90])
            vel_p = np.percentile(vel_err, [10, 25, 50, 75, 90])
            ori_p = np.percentile(ori_err_deg, [10, 25, 50, 75, 90])
            f.write("--- Position Error (m) ---\n")
            f.write(f"   mean: {pos_err.mean():.4f}\n")
            f.write(f"    std: {pos_err.std():.4f}\n")
            f.write(f"    min: {pos_err.min():.4f}\n")
            f.write(f"    max: {pos_err.max():.4f}\n")
            f.write(f" median: {pos_p[2]:.4f}\n")
            f.write(f"   p10: {pos_p[0]:.4f}\n")
            f.write(f"   p25: {pos_p[1]:.4f}\n")
            f.write(f"   p75: {pos_p[3]:.4f}\n")
            f.write(f"   p90: {pos_p[4]:.4f}\n\n")

            f.write("--- Velocity Error (m/s) ---\n")
            f.write(f"   mean: {vel_err.mean():.4f}\n")
            f.write(f"    std: {vel_err.std():.4f}\n")
            f.write(f"    min: {vel_err.min():.4f}\n")
            f.write(f"    max: {vel_err.max():.4f}\n")
            f.write(f" median: {vel_p[2]:.4f}\n")
            f.write(f"   p10: {vel_p[0]:.4f}\n")
            f.write(f"   p25: {vel_p[1]:.4f}\n")
            f.write(f"   p75: {vel_p[3]:.4f}\n")
            f.write(f"   p90: {vel_p[4]:.4f}\n\n")

            f.write("--- Orientation Error (deg) ---\n")
            f.write(f"   mean: {ori_err_deg.mean():.2f}\n")
            f.write(f"    std: {ori_err_deg.std():.2f}\n")
            f.write(f"    min: {ori_err_deg.min():.2f}\n")
            f.write(f"    max: {ori_err_deg.max():.2f}\n")
            f.write(f" median: {ori_p[2]:.2f}\n")
            f.write(f"   p10: {ori_p[0]:.2f}\n")
            f.write(f"   p25: {ori_p[1]:.2f}\n")
            f.write(f"   p75: {ori_p[3]:.2f}\n")
            f.write(f"   p90: {ori_p[4]:.2f}\n\n")

            f.write("--- Composite Success Rate ---\n")
            rate1 = ((pos_err < 0.04) & (vel_err < 0.3) & (ori_err_deg < 20.0)).mean() * 100 # type: ignore
            rate2 = ((pos_err < 0.05) & (vel_err < 0.5) & (ori_err_deg < 30.0)).mean() * 100 # type: ignore
            rate3 = ((pos_err < 0.10) & (vel_err < 1.0) & (ori_err_deg < 40.0)).mean() * 100 # type: ignore
            f.write(f"  pos<0.04m & vel<0.3m/s & ori<20deg: {rate1:.2f}%\n")
            f.write(f"  pos<0.05m & vel<0.5m/s & ori<30deg: {rate2:.2f}%\n")
            f.write(f"  pos<0.10m & vel<1.0m/s & ori<40deg: {rate3:.2f}%\n")
        else:
            f.write("No strike-time samples collected; statistics unavailable.\n")
    print(f"[INFO] Saved stats to: {stats_path}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
