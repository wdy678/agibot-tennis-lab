#!/usr/bin/env python3
"""Render a clean P7 left/center/right showcase from verified successful episodes.

The script searches deterministic seeds under the same perturbations used by the
formal P7 evaluator.  A clip is accepted only when the full legal event chain
completes, the ball never contacts the net, and landing error is below 20 cm.
This is a selected visual demonstration, not an estimate of aggregate rates.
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
from mujoco_envs.tasks.drop_serve_cfg import DISCRETE_TARGETS, DropServeEnvCfg


OUTPUT_DIR = Path("artifacts/drop_serve/showcase")
VIDEO_PATH = OUTPUT_DIR / "p7_clean_three_target_showcase.mp4"
SUMMARY_PATH = OUTPUT_DIR / "p7_clean_three_target_showcase.json"
TARGETS = [(0, "LEFT"), (1, "CENTER"), (2, "RIGHT")]
MAX_SEED = 300
MAX_ERROR_M = 0.20
FPS = 30


def make_cfg(target_idx: int) -> DropServeEnvCfg:
    target_xy = DISCRETE_TARGETS[target_idx]
    cfg = DropServeEnvCfg(num_envs=1)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 4
    cfg.target_mode = "fixed"
    cfg.fixed_target = (float(target_xy[0]), float(target_xy[1]))
    cfg.fixed_target_idx = target_idx
    cfg.terminate_on_contact = False
    cfg.terminate_on_first_far_bounce = True
    cfg.use_target_reference_bank = True
    cfg.reference_selection_mode = "discrete"

    # Match the P7 formal evaluation perturbations.
    cfg.perturb_joint_init = 0.01
    cfg.perturb_ball_pos = 0.005
    cfg.perturb_release_time = 0.010
    return cfg


def run_episode(target_idx: int, seed: int) -> tuple[dict, int]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = DropServeEnv(cfg=make_cfg(target_idx), device="cpu")
    actions = torch.zeros(1, env.num_actions)
    episode = None
    used_steps = 0
    for step in range(220):
        _, _, dones, extras = env.step(actions)
        used_steps = step + 1
        if int(dones[0].item()) != 0:
            episode = extras["episodes"][0]
            break
    env.close()
    if episode is None:
        raise RuntimeError(f"episode did not finish: target={target_idx}, seed={seed}")
    return episode, used_steps


def is_clean_hit(episode: dict) -> bool:
    error = episode.get("landing_error")
    return bool(
        episode.get("contact")
        and episode.get("near_side_bounce")
        and episode.get("net_cross")
        and episode.get("far_side_bounce")
        and episode.get("legal_serve")
        and not episode.get("net_contact")
        and error is not None
        and error < MAX_ERROR_M
    )


def find_showcase_seed(target_idx: int) -> tuple[int, dict]:
    best = None
    for seed in range(MAX_SEED):
        episode, _ = run_episode(target_idx, seed)
        if is_clean_hit(episode):
            error = float(episode["landing_error"])
            if best is None or error < best[0]:
                best = (error, seed, episode)
            # A sub-10 cm shot is already visually convincing; stop early.
            if error < 0.10:
                break
    if best is None:
        raise RuntimeError(f"no clean hit found for target_idx={target_idx}")
    return best[1], best[2]


def add_cylinder(
    renderer: mujoco.Renderer,
    pos: np.ndarray,
    radius: float,
    height: float,
    rgba: tuple[float, float, float, float],
) -> None:
    scene = renderer.scene
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=np.array([radius, height, 0.0]),
        pos=np.asarray(pos, dtype=np.float64),
        mat=np.eye(3).reshape(-1),
        rgba=np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def add_sphere(
    renderer: mujoco.Renderer,
    pos: np.ndarray,
    radius: float,
    rgba: tuple[float, float, float, float],
) -> None:
    scene = renderer.scene
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=np.array([radius, 0.0, 0.0]),
        pos=np.asarray(pos, dtype=np.float64),
        mat=np.eye(3).reshape(-1),
        rgba=np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def decorate_scene(
    renderer: mujoco.Renderer,
    env: DropServeEnv,
    target_xy: np.ndarray,
    trail: list[np.ndarray],
    landing_xy: list[float] | None = None,
) -> None:
    table_id = env._table_geom_id
    table_z = (
        env.data[0].geom_xpos[table_id, 2]
        + env.model.geom_size[table_id, 2]
        + 0.005
    )
    add_cylinder(
        renderer,
        np.array([target_xy[0], target_xy[1], table_z]),
        MAX_ERROR_M,
        0.003,
        (0.1, 0.95, 0.2, 0.32),
    )

    # Sparse fading trail makes the small orange ball easy to follow.
    sparse = trail[-36::3]
    for index, pos in enumerate(sparse):
        alpha = 0.12 + 0.55 * (index + 1) / max(len(sparse), 1)
        add_sphere(renderer, pos, 0.012, (1.0, 0.65, 0.05, alpha))

    if landing_xy is not None:
        add_cylinder(
            renderer,
            np.array([landing_xy[0], landing_xy[1], table_z + 0.004]),
            0.025,
            0.006,
            (1.0, 0.15, 0.1, 1.0),
        )


def overlay(
    frame: np.ndarray,
    target_name: str,
    target_xy: np.ndarray,
    episode: dict,
    final: bool,
) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 58), fill=(0, 0, 0))
    draw.text(
        (16, 9),
        f"P7 CLEAN SHOWCASE - {target_name} target "
        f"({target_xy[0]:.2f}, {target_xy[1]:+.2f}) m",
        fill="white",
    )
    draw.text(
        (16, 32),
        "selected verified episode | green = 20 cm target zone | orange = ball trail",
        fill=(190, 220, 255),
    )
    if final:
        landing = episode["landing_xy"]
        error = float(episode["landing_error"])
        text = (
            f"LEGAL SERVE  |  NO NET CONTACT  |  landing="
            f"({landing[0]:.3f}, {landing[1]:+.3f}) m  |  error={error:.3f} m"
        )
        draw.rectangle((0, image.height - 45, image.width, image.height), fill=(0, 0, 0))
        draw.text((16, image.height - 30), text, fill=(130, 255, 150))
    return np.asarray(image)


def render_episode(
    target_idx: int,
    target_name: str,
    seed: int,
    expected_episode: dict,
) -> list[np.ndarray]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = DropServeEnv(cfg=make_cfg(target_idx), device="cpu")
    renderer = mujoco.Renderer(env.model, height=720, width=1280)

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [2.0, 0.0, 0.72]
    camera.distance = 4.0
    camera.azimuth = 125
    camera.elevation = -34

    target_xy = DISCRETE_TARGETS[target_idx]
    landing_xy = expected_episode["landing_xy"]
    actions = torch.zeros(1, env.num_actions)
    frames: list[np.ndarray] = []
    trail: list[np.ndarray] = []
    replay_episode = None

    for _ in range(220):
        ball_pos = env._ball_pos[0].cpu().numpy().copy()
        if bool(env._ball_released[0]):
            trail.append(ball_pos)
        renderer.update_scene(env.data[0], camera=camera)
        decorate_scene(renderer, env, target_xy, trail)
        frames.append(overlay(renderer.render(), target_name, target_xy, expected_episode, False))

        _, _, dones, extras = env.step(actions)
        if int(dones[0].item()) != 0:
            replay_episode = extras["episodes"][0]
            break

    if replay_episode is None or not is_clean_hit(replay_episode):
        raise RuntimeError(f"selected episode did not replay cleanly: {target_name}, seed={seed}")
    if abs(float(replay_episode["landing_error"]) - float(expected_episode["landing_error"])) > 1e-6:
        raise RuntimeError("replay is not deterministic")

    # Hold an annotated end card over the last physical frame.
    renderer.update_scene(env.data[0], camera=camera)
    decorate_scene(renderer, env, target_xy, trail, landing_xy=landing_xy)
    final_frame = overlay(renderer.render(), target_name, target_xy, replay_episode, True)
    frames.extend([final_frame] * 42)

    renderer.close()
    env.close()
    return frames


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selections = []
    writer = imageio.get_writer(
        VIDEO_PATH,
        fps=FPS,
        codec="libx264",
        quality=9,
        macro_block_size=None,
    )
    try:
        for target_idx, target_name in TARGETS:
            seed, episode = find_showcase_seed(target_idx)
            print(
                f"{target_name}: seed={seed}, error={episode['landing_error']:.4f} m, "
                f"net_contact={episode['net_contact']}"
            )
            selections.append(
                {
                    "target_idx": target_idx,
                    "target_name": target_name.lower(),
                    "target_xy": DISCRETE_TARGETS[target_idx].tolist(),
                    "seed": seed,
                    "episode": episode,
                }
            )
            for frame in render_episode(target_idx, target_name, seed, episode):
                writer.append_data(frame)
    finally:
        writer.close()

    summary = {
        "kind": "selected_visual_showcase_not_aggregate_evaluation",
        "selection": {
            "legal_serve": True,
            "net_contact": False,
            "max_landing_error_m": MAX_ERROR_M,
            "formal_p7_perturbations": {
                "joint_init_rad": 0.01,
                "ball_position_m": 0.005,
                "release_time_s": 0.010,
            },
        },
        "clips": selections,
    }
    with SUMMARY_PATH.open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"video: {VIDEO_PATH}")
    print(f"summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
