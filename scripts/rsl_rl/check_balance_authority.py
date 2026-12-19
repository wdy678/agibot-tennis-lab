"""Is the lower body torque-limited or exploration-limited during the fall?

Prints, over the settle phase: applied vs. limit torque per balance joint group,
the commanded joint offset (what the policy actually asks for) and the realised
joint error (what gravity imposes).  If applied torque sits at the limit the
robot is under-actuated for recovery; if commanded offsets stay tiny while the
error grows, the policy is simply not trying.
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

_GROUPS = {
    "ankle": [".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
    "knee": [".*_knee_joint"],
    "hip": [".*_hip_pitch_joint", ".*_hip_roll_joint", ".*_hip_yaw_joint"],
    "waist": ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
}


def main() -> None:
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.seed = 13
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args.device

    env = gym.make(args.task, cfg=env_cfg)
    wrapped = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(str(args.checkpoint.expanduser().resolve()), load_optimizer=False)
    policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

    inner = wrapped.unwrapped
    robot = inner.scene["robot"]
    metrics = inner.release_metrics
    steps = int(round(env_cfg.episode_length_s / (env_cfg.sim.dt * env_cfg.decimation)))

    groups = {}
    for name, patterns in _GROUPS.items():
        cfg = SceneEntityCfg("robot", joint_names=patterns)
        cfg.resolve(inner.scene)
        groups[name] = cfg.joint_ids

    limits = robot.root_physx_view.get_dof_max_forces().to(inner.device)
    obs = wrapped.get_observations().to(args.device)
    acc = {}
    try:
        for _ in range(steps * 3):
            with torch.inference_mode():
                action = policy(obs)
                obs, _, _, _ = wrapped.step(action)
            decided = metrics.decided
            if not bool(decided.any()):
                continue
            applied = robot.data.applied_torque
            for name, ids in groups.items():
                tau = applied[:, ids].abs()
                lim = limits[:, ids].clamp(min=1e-6)
                frac = (tau / lim).amax(dim=-1)[decided]
                err = (robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]).abs().amax(dim=-1)[decided]
                tgt = (
                    robot.data.joint_pos_target[:, ids] - robot.data.default_joint_pos[:, ids]
                ).abs().amax(dim=-1)[decided]
                acc.setdefault(f"{name}_torque_frac_of_limit", []).append(frac)
                acc.setdefault(f"{name}_realised_err_rad", []).append(err)
                acc.setdefault(f"{name}_commanded_offset_rad", []).append(tgt)
    finally:
        wrapped.close()

    out = {}
    for name, chunks in acc.items():
        data = torch.cat(chunks)
        out[name] = {
            "mean": round(float(data.mean()), 4),
            "p90": round(float(data.quantile(0.9)), 4),
            "max": round(float(data.max()), 4),
        }
    print("BALANCE_AUTHORITY=" + json.dumps(out, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
