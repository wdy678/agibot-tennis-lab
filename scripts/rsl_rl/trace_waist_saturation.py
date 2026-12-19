"""Trace waist pitch against its mechanical stop over a whole episode.

Hypothesis: the toss drives waist_pitch to its URDF upper limit (0.4189 rad).
With the torso unable to pitch further relative to the pelvis, the remaining
angular momentum goes into the pelvis, which then passes the 0.45 rad
bad-orientation termination.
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
parser.add_argument("--num_envs", type=int, default=64)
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


def main() -> None:
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.seed = 17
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

    wp = SceneEntityCfg("robot", joint_names=["waist_pitch_joint"])
    wp.resolve(inner.scene)
    wp_id = wp.joint_ids[0]
    lower = float(robot.data.joint_pos_limits[0, wp_id, 0])
    upper = float(robot.data.joint_pos_limits[0, wp_id, 1])

    # Bucket by episode step so the profile is not smeared across resets.
    sums = {}
    counts = {}
    obs = wrapped.get_observations().to(args.device)
    try:
        for _ in range(steps * 4):
            with torch.inference_mode():
                obs, _, _, _ = wrapped.step(policy(obs))
            ep = inner.episode_length_buf
            tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)).abs()
            q = robot.data.joint_pos[:, wp_id]
            tgt = robot.data.joint_pos_target[:, wp_id]
            at_stop = (q >= upper - 0.005).float()
            for env_i in range(inner.num_envs):
                key = int(ep[env_i]) // 10 * 10
                row = sums.setdefault(key, [0.0, 0.0, 0.0, 0.0, 0.0])
                row[0] += float(q[env_i])
                row[1] += float(tgt[env_i])
                row[2] += float(tilt[env_i])
                row[3] += float(at_stop[env_i])
                row[4] += float(metrics.decided[env_i])
                counts[key] = counts.get(key, 0) + 1
    finally:
        wrapped.close()

    profile = []
    for key in sorted(sums):
        n = counts[key]
        if n < 20:
            continue
        q, tgt, tilt, stop, dec = (v / n for v in sums[key])
        profile.append(
            {
                "ep_step": key,
                "t_s": round(key * 0.01, 2),
                "waist_pitch_rad": round(q, 4),
                "waist_pitch_target_rad": round(tgt, 4),
                "frac_at_stop": round(stop, 3),
                "pelvis_tilt_rad": round(tilt, 4),
                "frac_decided": round(dec, 3),
            }
        )
    print(
        "WAIST_TRACE="
        + json.dumps({"limit_lower": round(lower, 4), "limit_upper": round(upper, 4), "profile": profile}),
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
