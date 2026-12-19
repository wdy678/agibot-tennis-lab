#!/usr/bin/env python3
"""Render one paired EXP-006 formal episode as zero-vs-selector video.

This is a selected, deterministic illustration of an already archived formal
pair, not a new success-rate estimate.  The two panels use the same reset seed
and episode index.  The script fails if the replayed landing errors differ from
the archived raw episode records.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from center_residual_baseline import TARGET_XY, build_center_cfg  # noqa: E402
from frozen_center_residual_selector import (  # noqa: E402
    load_frozen_selector_from_spec,
)
from mujoco_envs.base_env import ThreadedVecEnv  # noqa: E402
from mujoco_envs.tasks.drop_serve import DropServeEnv  # noqa: E402


SEED = 61008
EPISODE_INDEX = 5
MODEL_SHA256 = "bddb902e74bfbf9899ac30290308793cf0d7cfb187adde9ea69adca6840b6351"
SPEC_SHA256 = "766669d1301f877aa4636d7db04f5aa70509243c832958b24edb657caa303ac1"
MODEL_PATH = ROOT / (
    "artifacts/drop_serve/ppo_center/frozen_selector/"
    "20261116-1648_EXP-20261116-006_observable_development_r3/selector_model.json"
)
SPEC_PATH = MODEL_PATH.with_name("selector_spec.json")
FORMAL_ROOT = ROOT / (
    "artifacts/drop_serve/ppo_center/frozen_selector_validation/"
    "20261116-174517_EXP-20261116-006_independent_validation_r4/formal/61008"
)
OUTPUT_DIR = ROOT / "artifacts/drop_serve/showcase"
VIDEO_PATH = OUTPUT_DIR / "current_center_exp006_zero_vs_selector.mp4"
SUMMARY_PATH = OUTPUT_DIR / "current_center_exp006_zero_vs_selector.json"

PANEL_WIDTH = 640
PANEL_HEIGHT = 540
FPS = 50
TARGET_RADIUS_M = 0.15


def strict_load(path: Path):
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
    )


def add_cylinder(
    renderer: mujoco.Renderer,
    pos: np.ndarray,
    radius: float,
    height: float,
    rgba: tuple[float, float, float, float],
) -> None:
    if renderer.scene.ngeom >= renderer.scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        renderer.scene.geoms[renderer.scene.ngeom],
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=np.asarray([radius, height, 0.0], dtype=np.float64),
        pos=np.asarray(pos, dtype=np.float64),
        mat=np.eye(3).reshape(-1),
        rgba=np.asarray(rgba, dtype=np.float32),
    )
    renderer.scene.ngeom += 1


def add_sphere(
    renderer: mujoco.Renderer,
    pos: np.ndarray,
    radius: float,
    rgba: tuple[float, float, float, float],
) -> None:
    if renderer.scene.ngeom >= renderer.scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        renderer.scene.geoms[renderer.scene.ngeom],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=np.asarray([radius, 0.0, 0.0], dtype=np.float64),
        pos=np.asarray(pos, dtype=np.float64),
        mat=np.eye(3).reshape(-1),
        rgba=np.asarray(rgba, dtype=np.float32),
    )
    renderer.scene.ngeom += 1


def decorate(
    renderer: mujoco.Renderer,
    env: DropServeEnv,
    trail: list[np.ndarray],
) -> None:
    table_id = env._table_geom_id
    table_z = (
        env.data[0].geom_xpos[table_id, 2]
        + env.model.geom_size[table_id, 2]
        + 0.006
    )
    add_cylinder(
        renderer,
        np.asarray([TARGET_XY[0], TARGET_XY[1], table_z]),
        TARGET_RADIUS_M,
        0.003,
        (0.10, 0.95, 0.20, 0.32),
    )
    sparse = trail[-36::3]
    for index, point in enumerate(sparse):
        alpha = 0.14 + 0.55 * (index + 1) / max(1, len(sparse))
        add_sphere(renderer, point, 0.012, (1.0, 0.65, 0.03, alpha))


def panel_overlay(
    frame: np.ndarray,
    title: str,
    expected: dict,
    final: bool = False,
) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 55), fill=(0, 0, 0))
    draw.text((14, 8), title, fill="white")
    draw.text(
        (14, 31),
        "green = 15 cm target | orange = ball trail",
        fill=(190, 220, 255),
    )
    if final:
        error = float(expected["landing_error"])
        landing = expected["landing_xy"]
        color = (125, 255, 145) if error < TARGET_RADIUS_M else (255, 185, 100)
        draw.rectangle((0, image.height - 58, image.width, image.height), fill=(0, 0, 0))
        draw.text(
            (14, image.height - 45),
            f"LEGAL | NO NET CONTACT | error={error:.3f} m",
            fill=color,
        )
        draw.text(
            (14, image.height - 24),
            f"landing=({landing[0]:.3f}, {landing[1]:+.3f}) m",
            fill=color,
        )
    return np.asarray(image)


def replay(group: str, expected: dict) -> tuple[list[np.ndarray], dict, str]:
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    cfg = build_center_cfg(num_envs=1)
    vec = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    env = vec._envs[0]
    selector = None
    if group == "selector":
        selector = load_frozen_selector_from_spec(
            SPEC_PATH, expected_spec_sha256=SPEC_SHA256, num_envs=1
        )

    renderer = mujoco.Renderer(env.model, height=PANEL_HEIGHT, width=PANEL_WIDTH)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [2.0, 0.0, 0.72]
    camera.distance = 4.0
    camera.azimuth = 125
    camera.elevation = -34
    scene_option = mujoco.MjvOption()
    scene_option.geomgroup[3] = 0

    obs = vec.get_observations()
    completed = 0
    frames: list[np.ndarray] = []
    trail: list[np.ndarray] = []
    replayed = None
    selected_label = "zero_a"
    try:
        for _ in range(2500):
            if completed == EPISODE_INDEX:
                if bool(env._ball_released[0]):
                    trail.append(env._ball_pos[0].cpu().numpy().copy())
                renderer.update_scene(env.data[0], camera=camera, scene_option=scene_option)
                decorate(renderer, env, trail)
                title = (
                    "ZERO RESIDUAL / REFERENCE ONLY"
                    if group == "zero" else "EXP-006 FROZEN SELECTOR"
                )
                frames.append(panel_overlay(renderer.render(), title, expected))

            actions = (
                torch.zeros((1, vec.num_actions), dtype=torch.float32)
                if selector is None else selector(obs)
            )
            obs, _reward, _done, extras = vec.step(actions)
            episode_rows = extras.get("episodes", [])
            if episode_rows:
                if completed == EPISODE_INDEX:
                    replayed = episode_rows[0]
                    if selector is not None and selector.decision_records:
                        selected_label = str(
                            selector.decision_records[-1]["selected_condition"]
                        )
                    break
                completed += 1
        if replayed is None:
            raise RuntimeError(f"did not reach episode {EPISODE_INDEX} for {group}")
    finally:
        renderer.close()
        vec.close()

    if abs(float(replayed["landing_error"]) - float(expected["landing_error"])) > 1e-6:
        raise RuntimeError(
            f"{group} replay mismatch: {replayed['landing_error']} != "
            f"{expected['landing_error']}"
        )
    if not replayed.get("legal_serve") or replayed.get("net_contact"):
        raise RuntimeError(f"{group} replay is not clean/legal")
    final = panel_overlay(frames[-1], (
        "ZERO RESIDUAL / REFERENCE ONLY"
        if group == "zero" else "EXP-006 FROZEN SELECTOR"
    ), expected, final=True)
    frames.extend([final] * FPS)
    return frames, replayed, selected_label


def title_frame() -> np.ndarray:
    image = Image.new("RGB", (PANEL_WIDTH * 2, PANEL_HEIGHT), (12, 16, 24))
    draw = ImageDraw.Draw(image)
    draw.text((38, 48), "CURRENT CENTER-SERVE EFFECT (PHYSICAL GRASP)", fill="white")
    draw.text((38, 88), "Same formal seed 61008 / episode 5", fill=(185, 215, 255))
    draw.text((38, 130), "Left: reference trajectory only", fill=(235, 235, 235))
    draw.text((38, 160), "Right: EXP-006 frozen one-shot residual selector", fill=(235, 235, 235))
    draw.text((38, 214), "Both serves are legal and have no net contact.", fill=(130, 255, 155))
    draw.text((38, 257), "This is a selected paired example, not a success-rate claim.", fill=(255, 205, 120))
    draw.text((38, 330), "Archived error: 0.377 m  ->  0.025 m", fill=(130, 255, 155))
    draw.text((38, 405), "EXP-007 did not pass its development gate and is not shown.", fill=(200, 205, 215))
    return np.asarray(image)


def main() -> None:
    if not MODEL_PATH.is_file() or not SPEC_PATH.is_file():
        raise FileNotFoundError("sealed EXP-006 selector artifacts are missing")
    expected = {
        group: strict_load(FORMAL_ROOT / group / "episodes.json")[EPISODE_INDEX]
        for group in ("zero", "selector")
    }
    zero_frames, zero_replay, zero_label = replay("zero", expected["zero"])
    selector_frames, selector_replay, selector_label = replay(
        "selector", expected["selector"]
    )
    length = max(len(zero_frames), len(selector_frames))
    zero_frames.extend([zero_frames[-1]] * (length - len(zero_frames)))
    selector_frames.extend([selector_frames[-1]] * (length - len(selector_frames)))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        VIDEO_PATH,
        fps=FPS,
        codec="libx264",
        quality=9,
        macro_block_size=None,
    )
    intro = title_frame()
    try:
        for _ in range(int(1.8 * FPS)):
            writer.append_data(intro)
        for left, right in zip(zero_frames, selector_frames):
            writer.append_data(np.concatenate([left, right], axis=1))
    finally:
        writer.close()

    summary = {
        "kind": "selected_paired_visualization_not_rate_estimate",
        "contract": "EXP-20261116-006",
        "formal_seed": SEED,
        "episode_index": EPISODE_INDEX,
        "model_sha256": MODEL_SHA256,
        "spec_sha256": SPEC_SHA256,
        "zero": {
            "selected_label": zero_label,
            "archived": expected["zero"],
            "replayed": zero_replay,
        },
        "selector": {
            "selected_label": selector_label,
            "archived": expected["selector"],
            "replayed": selector_replay,
        },
        "video": str(VIDEO_PATH),
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "video": str(VIDEO_PATH),
        "summary": str(SUMMARY_PATH),
        "zero_error_m": expected["zero"]["landing_error"],
        "selector_error_m": expected["selector"]["landing_error"],
        "selector_label": selector_label,
        "frames": int(1.8 * FPS) + length,
    }, indent=2))


if __name__ == "__main__":
    main()
