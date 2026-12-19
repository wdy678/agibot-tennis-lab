#!/usr/bin/env python3
"""Render the default drop-serve's real hold/open/detach sequence.

This is an acceptance visualization, not a success-rate evaluation.  The ball
is free for the entire clip; release is the measured loss of hand contacts.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch

sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg


OUTPUT_DIR = Path("artifacts/drop_serve/physical_grasp")
VIDEO_PATH = OUTPUT_DIR / "physical_grasp_open_release_corrected_hands.mp4"
SUMMARY_PATH = OUTPUT_DIR / "physical_grasp_open_release_corrected_hands.json"
FPS = 50


def overlay(frame: np.ndarray, env: DropServeEnv) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    released = bool(env._ball_released[0])
    time_s = env.data[0].time
    if released:
        phase = "RELEASED (measured contact loss)"
        color = (120, 255, 150)
    elif time_s >= env._finger_open_start_times[0]:
        phase = "OPENING FINGERS (ball still physical)"
        color = (255, 220, 100)
    else:
        phase = "PHYSICAL HOLD"
        color = (130, 210, 255)

    draw.rectangle((0, 0, image.width, 70), fill=(0, 0, 0))
    draw.text((16, 10), "A3 OmniHand: real grasp -> finger opening -> release", fill="white")
    draw.text(
        (16, 36),
        f"t={time_s:0.3f}s  |  {phase}  |  hand contacts={int(env._hand_contact_count[0])}",
        fill=color,
    )
    components = ",".join(sorted(env._ball_hand_contact_components(env.data[0]))) or "none"
    draw.text((16, 54), f"components: {components}", fill=(220, 230, 240))
    draw.rectangle((0, image.height - 38, image.width, image.height), fill=(0, 0, 0))
    release_time = env._release_times[0]
    release_text = f"{release_time:.4f}s" if np.isfinite(release_time) else "pending"
    draw.text(
        (16, image.height - 26),
        f"grasp_weld: absent  |  actual release event: {release_text}",
        fill=(210, 220, 230),
    )
    return np.asarray(image)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = DropServeEnvCfg(
        num_envs=1,
        terminate_on_contact=False,
        terminate_on_ball_floor=False,
        terminate_on_ball_out_of_bounds=False,
        terminate_on_robot_fall=False,
        root_vel_range=0.0,
        joint_pos_range=0.0,
        joint_vel_range=0.0,
    )
    env = DropServeEnv(cfg=cfg, device="cpu")
    renderer = mujoco.Renderer(env.model, height=720, width=960)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0.14, -0.20, 1.33]
    camera.distance = 0.68
    camera.azimuth = 132
    camera.elevation = -8

    scene_option = mujoco.MjvOption()
    # Keep the physical collision meshes active in simulation, but do not draw
    # them in presentation footage.  Group 3 is the collision-only layer that
    # previously appeared as gray rings/sleeves around the fingers.
    scene_option.geomgroup[3] = 0
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False
    actions = torch.zeros(1, env.num_actions)
    frames: list[np.ndarray] = []
    initial_ball = env._ball_pos[0].cpu().numpy().copy()
    initial_contact_components = sorted(
        env._ball_hand_contact_components(env.data[0])
    )

    while env.data[0].time < 1.20:
        renderer.update_scene(env.data[0], camera=camera, scene_option=scene_option)
        frames.append(overlay(renderer.render(), env))
        env.step(actions)

    summary = {
        "physical_grasp": True,
        "grasp_weld_id": int(env._weld_eq_id),
        "finger_open_start_s": float(env._finger_open_start_times[0]),
        "release_time_s": (
            float(env._release_times[0])
            if np.isfinite(env._release_times[0]) else None
        ),
        "release_position_m": env._release_positions[0].tolist(),
        "release_velocity_m_s": env._release_velocities[0].tolist(),
        "initial_ball_position_m": initial_ball.tolist(),
        "initial_contact_components": initial_contact_components,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    imageio.mimwrite(
        VIDEO_PATH,
        frames,
        fps=FPS,
        codec="libx264",
        quality=8,
        macro_block_size=1,
    )
    renderer.close()
    env.close()
    print(json.dumps({"video": str(VIDEO_PATH), **summary}, indent=2))


if __name__ == "__main__":
    main()
