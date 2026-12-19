#!/usr/bin/env python3
"""Generate configuration snapshot for stage E postfix."""

import sys
import json
from pathlib import Path

sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import mujoco
import numpy as np
from mujoco_envs.tasks.drop_serve_cfg import (
    DropServeEnvCfg,
    HOLD_TIME_S,
    TOSS_RELEASE_S,
    STRIKE_WINDOW_S,
    POST_STRIKE_S,
    EPISODE_LENGTH_S,
    RIGHT_ARM_ACTION_DIM,
    RIGHT_ARM_OBS_DIM,
    LEFT_ARM_HOLD_POSE,
    TABLE_CENTER_X,
    TABLE_CENTER_Y,
    TABLE_LENGTH,
    TABLE_WIDTH,
    NET_X,
    NET_TOP_Z,
    DEFAULT_TARGET_X,
    DEFAULT_TARGET_Y,
    BALL_IN_PALM_POS,
)
from mujoco_envs.tasks.drop_serve import DropServeEnv


def main():
    cfg = DropServeEnvCfg(num_envs=1)
    env = DropServeEnv(cfg=cfg, device="cpu")
    
    snapshot = {
        "stage": "E_postfix",
        "date": "2026-11-04",
        "scene_path": str(cfg.model_path),
        
        "simulation": {
            "sim_dt": cfg.sim_dt,
            "control_dt": cfg.sim_dt * cfg.decimation,
            "control_frequency_hz": 1.0 / (cfg.sim_dt * cfg.decimation),
            "decimation": cfg.decimation,
        },
        
        "episode": {
            "hold_time_s": HOLD_TIME_S,
            "release_time_s": TOSS_RELEASE_S,
            "strike_window_s": STRIKE_WINDOW_S,
            "post_strike_time_s": POST_STRIKE_S,
            "total_length_s": EPISODE_LENGTH_S,
            "max_steps": env.max_episode_length,
        },
        
        "action_space": {
            "dimension": RIGHT_ARM_ACTION_DIM,
            "joints": [
                "right_shoulder_pitch_joint",
                "right_shoulder_roll_joint",
                "right_shoulder_yaw_joint",
                "right_elbow_joint",
                "right_wrist_roll_joint",
                "right_wrist_pitch_joint",
                "right_wrist_yaw_joint",
            ],
            "clip_actions": cfg.clip_actions,
        },
        
        "observation_space": {
            "dimension": RIGHT_ARM_OBS_DIM,
            "layout": {
                "base_angular_velocity": [0, 3],
                "projected_gravity": [3, 6],
                "right_arm_joint_positions": [6, 13],
                "right_arm_joint_velocities": [13, 20],
                "ball_position_relative": [20, 23],
                "ball_velocity_relative": [23, 26],
                "racket_normal": [26, 29],
                "target_position": [29, 31],
                "strike_phase": [31, 32],
                "last_action": [32, 39],
                "foot_contacts": [39, 47],
            },
        },
        
        "left_arm_hold_pose": {
            "joints": LEFT_ARM_HOLD_POSE.tolist(),
            "ball_position_from_palm": BALL_IN_PALM_POS.tolist(),
        },
        
        "table_geometry": {
            "center_x": TABLE_CENTER_X,
            "center_y": TABLE_CENTER_Y,
            "length": TABLE_LENGTH,
            "width": TABLE_WIDTH,
            "net_x": NET_X,
            "net_top_z": NET_TOP_Z,
        },
        
        "default_target": {
            "x": DEFAULT_TARGET_X,
            "y": DEFAULT_TARGET_Y,
        },
        
        "ball": {
            "radius": 0.02,
            "mass": 0.0027,
            "restitution": 0.93,
        },
        
        "collision_config": {
            "ball_racket_collision": True,
            "ball_left_hand_excluded": True,
            "scene_file": "a3_omnihand_drop_serve_scene.xml",
        },
        
        "event_detection": {
            "contact": "MuJoCo real penetration contact",
            "net_crossing": "ball above net top AND between net posts",
            "landing": "ball contacts opponent table surface",
            "statistics_saved_before_reset": True,
        },
    }
    
    output_path = Path("artifacts/drop_serve/config_snapshots/stage_E_postfix.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(snapshot, f, indent=2)
    
    print(f"Configuration snapshot saved to: {output_path}")
    print(f"\nKey parameters:")
    print(f"  Scene: {snapshot['scene_path']}")
    print(f"  Control frequency: {snapshot['simulation']['control_frequency_hz']:.1f} Hz")
    print(f"  Episode length: {snapshot['episode']['total_length_s']:.2f} s ({snapshot['episode']['max_steps']} steps)")
    print(f"  Action dim: {snapshot['action_space']['dimension']}")
    print(f"  Observation dim: {snapshot['observation_space']['dimension']}")
    print(f"  Ball-racket collision: {snapshot['collision_config']['ball_racket_collision']}")
    
    env.close()


if __name__ == "__main__":
    sys.exit(main())
