"""Measure the actual balance-joint deviation during the settle phase.

The settle reward scale has to match the real error magnitude, otherwise the
exponential saturates at zero and the policy gets no gradient.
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
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True)
args = parser.parse_args()
app = AppLauncher(args).app

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from list_envs import import_packages  # noqa: E402

sys.path.pop(0)
import_packages()

from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from agibot_tennis_lab.utils.parser_cfg import parse_env_cfg  # noqa: E402

_BALANCE = [
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]
_LEFT_ARM = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
]


def main() -> None:
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.seed = 11
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args.device

    env = gym.make(args.task, cfg=env_cfg)
    wrapped = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(str(args.checkpoint.expanduser().resolve()), load_optimizer=False)
    policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

    inner = wrapped.unwrapped
    robot = inner.scene["robot"]
    bal = SceneEntityCfg("robot", joint_names=_BALANCE)
    arm = SceneEntityCfg("robot", joint_names=_LEFT_ARM)
    bal.resolve(inner.scene)
    arm.resolve(inner.scene)
    metrics = inner.release_metrics
    steps = int(round(env_cfg.episode_length_s / (env_cfg.sim.dt * env_cfg.decimation)))

    obs = wrapped.get_observations().to(args.device)
    buckets = {}
    try:
        for _ in range(steps * 3):
            with torch.inference_mode():
                obs, _, _, _ = wrapped.step(policy(obs))
            decided = metrics.decided
            if not bool(decided.any()):
                continue
            bq = robot.data.joint_pos[:, bal.joint_ids] - robot.data.default_joint_pos[:, bal.joint_ids]
            aq = robot.data.joint_pos[:, arm.joint_ids] - robot.data.default_joint_pos[:, arm.joint_ids]
            bal_norm = torch.linalg.vector_norm(bq, dim=-1)[decided]
            arm_norm = torch.linalg.vector_norm(aq, dim=-1)[decided]
            bal_absmax = bq.abs().amax(dim=-1)[decided]
            tilt = torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=-1)[decided]
            for name, value in (
                ("balance_norm", bal_norm), ("balance_max_abs", bal_absmax),
                ("arm_norm", arm_norm), ("tilt_xy", tilt),
            ):
                buckets.setdefault(name, []).append(value)
    finally:
        wrapped.close()

    out = {}
    for name, chunks in buckets.items():
        data = torch.cat(chunks)
        out[name] = {
            "mean": round(float(data.mean()), 4),
            "p50": round(float(data.median()), 4),
            "p90": round(float(data.quantile(0.9)), 4),
            "max": round(float(data.max()), 4),
        }
    print("SETTLE_ERROR=" + json.dumps(out, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
