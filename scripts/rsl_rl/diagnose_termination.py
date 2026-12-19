"""Which termination actually fires, and what the state looks like when it does.

Averaged traces suffer from survivor bias: the environments that are about to
fall leave the average exactly when they matter most.  This records the state at
the moment each environment terminates.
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
parser.add_argument("--episodes", type=int, default=5)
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
    env_cfg.seed = 23
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args.device

    env = gym.make(args.task, cfg=env_cfg)
    wrapped = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(str(args.checkpoint.expanduser().resolve()), load_optimizer=False)
    policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

    inner = wrapped.unwrapped
    robot = inner.scene["robot"]
    steps = int(round(env_cfg.episode_length_s / (env_cfg.sim.dt * env_cfg.decimation)))

    wp = SceneEntityCfg("robot", joint_names=["waist_pitch_joint"])
    wp.resolve(inner.scene)
    wp_id = wp.joint_ids[0]

    events = []
    obs = wrapped.get_observations().to(args.device)
    # env.step() resets terminated environments internally, so reading robot
    # state after it returns gives the post-reset pose.  Keep the previous
    # step's state and attribute that to the termination.
    prev = None
    try:
        for _ in range(steps * args.episodes):
            with torch.inference_mode():
                obs, _, dones, _ = wrapped.step(policy(obs))
            term = inner.termination_manager
            tilt_now = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)).abs()
            state_now = (
                inner.episode_length_buf.clone(),
                tilt_now.clone(),
                robot.data.root_pos_w[:, 2].clone(),
                robot.data.joint_pos[:, wp_id].clone(),
            )
            if not bool(dones.any()) or prev is None:
                prev = state_now
                continue
            ep_prev, tilt, root_h, waist = prev
            prev = state_now
            idx = dones.nonzero(as_tuple=False).flatten()
            for i in idx.tolist():
                reasons = [
                    name for name in term.active_terms if bool(term.get_term(name)[i])
                ]
                events.append(
                    {
                        "ep_step": int(ep_prev[i]),
                        "reasons": reasons,
                        "tilt": round(float(tilt[i]), 3),
                        "root_h": round(float(root_h[i]), 3),
                        "waist_pitch": round(float(waist[i]), 3),
                    }
                )
    finally:
        wrapped.close()

    tally = {}
    for ev in events:
        key = "+".join(sorted(ev["reasons"])) or "none"
        bucket = tally.setdefault(key, {"n": 0, "ep_step": [], "tilt": [], "root_h": [], "waist": []})
        bucket["n"] += 1
        bucket["ep_step"].append(ev["ep_step"])
        bucket["tilt"].append(ev["tilt"])
        bucket["root_h"].append(ev["root_h"])
        bucket["waist"].append(ev["waist_pitch"])

    summary = {}
    for key, b in tally.items():
        n = b["n"]
        summary[key] = {
            "count": n,
            "share": round(n / max(1, len(events)), 3),
            "ep_step_mean": round(sum(b["ep_step"]) / n, 1),
            "tilt_mean": round(sum(b["tilt"]) / n, 3),
            "root_h_mean": round(sum(b["root_h"]) / n, 3),
            "waist_pitch_mean": round(sum(b["waist"]) / n, 3),
        }
    print("TERMINATION=" + json.dumps({"total": len(events), "by_reason": summary}, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
