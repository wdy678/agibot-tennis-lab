#!/usr/bin/env python3
"""Evaluate P4a trained policy with deterministic inference.

Counts contacts from terminal extras["episodes"], not from env flags
(which are reset before we can read them).
"""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch
from pathlib import Path
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg
from rsl_rl.modules import ActorCritic


def load_policy(checkpoint_path):
    """Load trained policy from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    obs = {"policy": torch.zeros(1, 47)}
    obs_groups = {"policy": ["policy"], "critic": ["policy"]}

    actor_critic = ActorCritic(
        obs=obs,
        obs_groups=obs_groups,
        num_actions=7,
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
        init_noise_std=0.0,
    )

    actor_critic.load_state_dict(checkpoint["model_state_dict"])
    actor_critic.eval()
    return actor_critic


def evaluate(checkpoint_path, num_envs=16, max_steps=200):
    """Run deterministic evaluation episodes."""
    cfg = DropServeEnvCfg(num_envs=num_envs)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 1
    cfg.terminate_on_contact = True

    vec_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    policy = load_policy(checkpoint_path)

    total_episodes = 0
    contact_episodes = 0
    failure_reasons = {}

    obs = vec_env.get_observations()

    for step in range(max_steps):
        with torch.no_grad():
            actions = policy.act_inference(obs)

        obs, rewards, dones, extras = vec_env.step(actions)

        for episode in extras.get("episodes", []):
            total_episodes += 1
            if episode["contact"]:
                contact_episodes += 1
            reason = episode.get("failure_reason", "unknown")
            failure_reasons[reason] = failure_reasons.get(reason, 0) + 1

    vec_env.close()
    return total_episodes, contact_episodes, failure_reasons


def main():
    print("=" * 60)
    print("P4a Deterministic Policy Evaluation")
    print("=" * 60)

    checkpoints = {
        "model_0 (initial)": "logs/drop_serve/p4a_residual/model_0.pt",
        "model_99 (trained)": "logs/drop_serve/p4a_residual/model_99.pt",
    }

    for label, path in checkpoints.items():
        if not Path(path).exists():
            print(f"\n{label}: checkpoint not found ({path})")
            continue

        total, contacts, reasons = evaluate(path)
        rate = contacts / total if total > 0 else 0.0
        print(f"\n{label}:")
        print(f"  Episodes: {total}")
        print(f"  Contacts: {contacts}")
        print(f"  Contact rate: {rate:.1%}")
        print(f"  Termination reasons: {reasons}")


if __name__ == "__main__":
    main()
