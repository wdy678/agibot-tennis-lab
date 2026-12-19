"""Train an RL agent with RSL-RL."""

from __future__ import annotations

import argparse
import inspect
import os
import pathlib
import shutil
import sys
from datetime import datetime

import gymnasium as gym
from gymnasium.wrappers.rendering import RecordVideo
from torch.backends import cudnn
from torch.backends.cuda import matmul

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of parallel environments.")
parser.add_argument("--seed", type=int, default=None, help="Environment and policy seed.")
parser.add_argument("--max_iterations", type=int, default=None, help="PPO learning iterations.")
parser.add_argument(
    "--entropy_coef",
    type=float,
    default=None,
    help="Override PPO entropy coefficient (useful for low-noise policy fine-tuning).",
)
parser.add_argument(
    "--learning_rate",
    type=float,
    default=None,
    help="Override the PPO learning rate for conservative transfer learning.",
)
parser.add_argument(
    "--reset_policy_std",
    type=float,
    default=None,
    help="Reset the loaded policy action-noise standard deviation to this positive value.",
)
parser.add_argument(
    "--resume_without_optimizer",
    action="store_true",
    help="Load model weights and iteration only, without restoring optimizer momentum/state.",
)
parser.add_argument("--motion_file_1", type=str, default=None, help="Primary/forehand reference-motion NPZ path.")
parser.add_argument("--motion_file_2", type=str, default=None, help="Backhand reference-motion NPZ path.")
parser.add_argument("--video", action="store_true", default=False, help="Record training video.")
parser.add_argument("--video_length", type=int, default=200, help="Recorded video length in steps.")
parser.add_argument("--video_interval", type=int, default=2000, help="Training-step interval between video captures.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True)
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
    if not hasattr(env_cfg, "commands") or env_cfg.commands is None or not hasattr(env_cfg.commands, "motion"):
        if args_cli.motion_file_1 or args_cli.motion_file_2:
            raise ValueError("Motion files were supplied for a task that has no motion command.")
        return
    if not args_cli.motion_file_1 or not args_cli.motion_file_2:
        raise ValueError("This motion-imitation task requires both --motion_file_1 and --motion_file_2.")
    forehand = _resolve_motion_file(args_cli.motion_file_1, "motion_file_1")
    backhand = _resolve_motion_file(args_cli.motion_file_2, "motion_file_2")
    env_cfg.commands.motion.motion_file = [forehand, backhand]
    print(f"[INFO] Using paired motions: forehand={forehand} backhand={backhand}")


def main() -> None:
    import gymnasium as gym

    from isaaclab.utils.io import dump_yaml
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import get_checkpoint_path

    from agibot_tennis_lab.utils.export_deploy_cfg import export_deploy_cfg
    from agibot_tennis_lab.utils.parser_cfg import parse_env_cfg

    matmul.allow_tf32 = True
    cudnn.allow_tf32 = True

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.entropy_coef is not None:
        if args_cli.entropy_coef < 0.0:
            raise ValueError("--entropy_coef must be non-negative.")
        agent_cfg.algorithm.entropy_coef = args_cli.entropy_coef
    if args_cli.learning_rate is not None:
        if args_cli.learning_rate <= 0.0:
            raise ValueError("--learning_rate must be positive.")
        agent_cfg.algorithm.learning_rate = args_cli.learning_rate
    if args_cli.reset_policy_std is not None and args_cli.reset_policy_std <= 0.0:
        raise ValueError("--reset_policy_std must be positive.")
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device
    agent_cfg.device = args_cli.device

    _configure_motion(env_cfg)
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)
    print(f"[INFO] Task: {args_cli.task} | experiment: {agent_cfg.experiment_name} | log: {log_dir}")

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if args_cli.video:
        env = RecordVideo(
            env,
            video_folder=os.path.join(log_dir, "videos", "train"),
            step_trigger=lambda step: step % args_cli.video_interval == 0,
            video_length=args_cli.video_length,
            disable_logger=True,
        )
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    runner.add_git_repo_to_log(__file__)

    if agent_cfg.resume:
        # An explicit absolute checkpoint may belong to a different experiment.
        # This is required for transfer learning into a newly named curriculum;
        # get_checkpoint_path otherwise scans only the new (initially absent)
        # experiment directory.
        explicit_checkpoint = pathlib.Path(agent_cfg.load_checkpoint).expanduser()
        if explicit_checkpoint.is_absolute() and explicit_checkpoint.is_file():
            resume_path = str(explicit_checkpoint.resolve())
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO] Loading checkpoint: {resume_path}")
        runner.load(resume_path, load_optimizer=not args_cli.resume_without_optimizer)
        if args_cli.reset_policy_std is not None:
            import math
            import torch

            with torch.no_grad():
                if hasattr(runner.alg.policy, "std"):
                    runner.alg.policy.std.fill_(args_cli.reset_policy_std)
                elif hasattr(runner.alg.policy, "log_std"):
                    runner.alg.policy.log_std.fill_(math.log(args_cli.reset_policy_std))
                else:
                    raise AttributeError("Loaded policy has no trainable action-noise standard deviation.")
            print(f"[INFO] Reset loaded policy action-noise std to {args_cli.reset_policy_std:.4f}")

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    export_deploy_cfg(env.unwrapped, log_dir)
    shutil.copy(
        inspect.getfile(env_cfg.__class__),
        os.path.join(log_dir, "params", os.path.basename(inspect.getfile(env_cfg.__class__))),
    )
    # Timed grasp/release trials must start with their actual holding phase.
    runner.learn(
        num_learning_iterations=agent_cfg.max_iterations,
        init_at_random_ep_len=not getattr(env.unwrapped, "requires_full_episode", False),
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
