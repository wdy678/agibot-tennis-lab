#!/usr/bin/env python3
"""Replay the scripted strike references through the actual DropServeEnv API.

This checks that the environment's action scaling, clipping, actuators, release,
contact detection, and net-cross event tracking can reproduce the standalone
MuJoCo diagnostic without directly setting robot joint positions.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))

from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg, TOSS_RELEASE_S


METRICS_PATH = ROOT / "artifacts/drop_serve/scripted/scripted_strike_metrics_actuated.json"
OUTPUT_PATH = ROOT / "artifacts/drop_serve/scripted/scripted_env_replay_metrics.json"
RIGHT_ARM = (
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
HIT_DELAY_S = 0.14
POST_DELAY_S = 0.24


def main() -> int:
    reference = json.loads(METRICS_PATH.read_text())
    q_pre = np.asarray(reference["q_pre"], dtype=np.float32)
    q_hit = np.asarray(reference["q_hit"], dtype=np.float32)
    q_post = np.asarray(reference["q_post"], dtype=np.float32)
    cfg = DropServeEnvCfg(
        num_envs=1,
        root_pos_range=0.0,
        root_rot_range=0.0,
        root_vel_range=0.0,
        joint_pos_range=0.0,
        joint_vel_range=0.0,
        episode_length_s=3.0,
    )
    env = DropServeEnv(cfg=cfg, device="cpu")
    env.reset_idx([0])
    default = env._default_right_arm_pos.detach().cpu().numpy().astype(np.float32)
    scales = env._right_arm_action_scales.detach().cpu().numpy().astype(np.float32)
    names = list(RIGHT_ARM)

    def reference_at(t: float) -> np.ndarray:
        if t <= TOSS_RELEASE_S:
            return q_pre
        if t <= TOSS_RELEASE_S + HIT_DELAY_S:
            fraction = (t - TOSS_RELEASE_S) / HIT_DELAY_S
            return q_pre + fraction * (q_hit - q_pre)
        if t <= TOSS_RELEASE_S + POST_DELAY_S:
            fraction = (t - (TOSS_RELEASE_S + HIT_DELAY_S)) / (POST_DELAY_S - HIT_DELAY_S)
            return q_hit + fraction * (q_post - q_hit)
        return q_post

    contact_time = None
    crossing_time = None
    crossing_ball_pos = None
    net_plane_pos = None
    landing_pos = None
    episode_success = False
    terminal_stats = None
    rows = []
    max_steps = int(cfg.episode_length_s / (cfg.sim_dt * cfg.decimation))
    step_count = 0
    for _ in range(max_steps):
        now = float(env.data[0].time)
        q_cmd = reference_at(now)
        action = np.clip((q_cmd - default) / scales, -cfg.clip_actions, cfg.clip_actions)
        obs, rewards, dones, extras = env.step(torch.from_numpy(action[None, :]))
        step_count += 1

        if contact_time is None and bool(env._racket_contact[0]):
            contact_time = float(env.data[0].time)
            ball_joint = env._ball_body_id
            ball_joint_id = env.model.body_jntadr[ball_joint]
            ball_qadr = env.model.jnt_qposadr[ball_joint_id]
            ball_dadr = env.model.jnt_dofadr[ball_joint_id]
            rows.append({
                "event": "racket_face_contact",
                "time_s": contact_time,
                "ball_pos_m": env.data[0].qpos[ball_qadr:ball_qadr + 3].copy().tolist(),
                "ball_vel_mps": env.data[0].qvel[ball_dadr:ball_dadr + 3].copy().tolist(),
                "racket_normal_world": env._racket_normal[0].detach().cpu().numpy().tolist(),
            })
        if net_plane_pos is None and bool(env._net_plane_crossed[0]):
            net_plane_pos = env._net_plane_crossing_pos[0].detach().cpu().numpy().tolist()
        if crossing_time is None and bool(env._ball_crossed_net[0]):
            crossing_time = float(env.data[0].time)
            crossing_ball_pos = env._ball_pos[0].detach().cpu().numpy().tolist()
            rows.append({
                "event": "net_crossing",
                "time_s": crossing_time,
                "ball_pos_m": crossing_ball_pos,
            })
        if landing_pos is None and bool(env._ball_landed[0]):
            landing_pos = env._ball_pos[0].detach().cpu().numpy().tolist()
            rows.append({"event": "table_landing", "ball_pos_m": landing_pos})
        if bool(env._episode_success[0]):
            episode_success = True
        if bool(dones[0]):
            terminal_stats = extras["log"]
            episode_success = episode_success or terminal_stats["success_rate"] > 0.5
            break

    actual_q = env.data[0].qpos[env._right_arm_qpos_adr].copy()
    result = {
        "diagnostic": "scripted references replayed through DropServeEnv.step",
        "policy_control_rate_hz": 1.0 / (cfg.sim_dt * cfg.decimation),
        "episode_steps": step_count,
        "contact_detected": contact_time is not None,
        "contact_time_s": contact_time,
        "crossed_net": crossing_time is not None,
        "net_crossing_time_s": crossing_time,
        "ball_pos_at_net_crossing_m": crossing_ball_pos,
        "net_plane_crossing_pos_m": net_plane_pos,
        "landed_on_opponent_side": landing_pos is not None,
        "landing_pos_m": landing_pos,
        "episode_success": episode_success,
        "target_xy_m": env._target_xy[0].detach().cpu().numpy().tolist(),
        "terminal_episode_stats": terminal_stats,
        "event_log": rows,
        "q_pre_action_clipped": bool(np.any(np.abs((q_pre - default) / scales) > cfg.clip_actions)),
        "q_pre_action_by_joint": {
            name: float(value) for name, value in zip(names, (q_pre - default) / scales)
        },
        "right_arm_q_at_end_rad": actual_q.tolist(),
        "reference_standalone_contact": reference.get("contact_detected"),
        "reference_standalone_crossed_net": reference.get("crossed_net"),
        "reference_standalone_net_clearance_m": reference.get("net_clearance_m"),
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    env.close()
    return 0 if contact_time is not None and crossing_time is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
