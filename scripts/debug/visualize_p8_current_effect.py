#!/usr/bin/env python3
"""Create a plot and representative MuJoCo replay for the current P8a baseline."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch

sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg, NET_X


RESULT_PATH = Path(
    "artifacts/drop_serve/eval/stage5_continuous_targets/p8a_y_only/"
    "p8a_quick_screen_seed0_ep30.json"
)
OUTPUT_DIR = RESULT_PATH.parent
PLOT_PATH = OUTPUT_DIR / "p8a_quick_screen_effect.png"
VIDEO_PATH = OUTPUT_DIR / "p8a_representative_replay.mp4"
REPLAY_TARGETS = [-0.55, -0.30, -0.10, 0.20, 0.55]


def make_plot() -> None:
    with RESULT_PATH.open() as f:
        result = json.load(f)

    rows = result["per_target"]
    target_y = np.array([r["target_y"] for r in rows])
    landing_y = np.array([r["mean_landing_y"] for r in rows])
    landing_std = np.array([r["std_landing_y"] for r in rows])
    hit20 = np.array([r["hit_20cm_rate"] for r in rows]) * 100.0
    legal = np.array([r["legal_serve_rate"] for r in rows]) * 100.0

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5.2))
    ax0.plot([-0.58, 0.58], [-0.58, 0.58], "--", color="0.55", label="ideal")
    ax0.errorbar(
        target_y,
        landing_y,
        yerr=landing_std,
        fmt="o-",
        capsize=3,
        color="#1565c0",
        label="mean landing Y +/- std",
    )
    ax0.axvspan(-0.55, -0.40, color="#ef5350", alpha=0.08)
    ax0.axvspan(0.40, 0.55, color="#ef5350", alpha=0.08)
    ax0.set(
        xlabel="requested target Y (m)",
        ylabel="actual landing Y (m)",
        title="Does the landing follow the requested target?",
        xlim=(-0.58, 0.58),
        ylim=(-0.58, 0.58),
    )
    ax0.grid(alpha=0.25)
    ax0.legend(loc="upper left")

    width = 0.035
    ax1.bar(target_y - width / 2, hit20, width=width, label="Hit@20cm", color="#fb8c00")
    ax1.bar(target_y + width / 2, legal, width=width, label="legal serve", color="#43a047")
    ax1.axhline(70, color="#fb8c00", linestyle="--", linewidth=1, label="P8 train threshold")
    ax1.set(
        xlabel="requested target Y (m)",
        ylabel="rate (%)",
        title="Accuracy and legal-serve robustness",
        xlim=(-0.58, 0.58),
        ylim=(0, 105),
    )
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower center", ncols=2)

    overall = result["overall"]
    fig.suptitle(
        "P8a current baseline | "
        f"legal={overall['legal_serve_rate']:.1%}, "
        f"Hit@20cm={overall['hit_20cm_rate']:.1%}, "
        f"mean error={overall['mean_error']:.3f} m, "
        f"P90={overall['p90_error']:.3f} m",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=170, bbox_inches="tight")
    plt.close(fig)


def add_target_marker(renderer: mujoco.Renderer, env: DropServeEnv, target_y: float) -> None:
    scene = renderer.scene
    if scene.ngeom >= scene.maxgeom:
        return
    table_id = env._table_geom_id
    table_top = (
        env.data[0].geom_xpos[table_id, 2]
        + env.model.geom_size[table_id, 2]
        + 0.006
    )
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=np.array([0.20, 0.004, 0.0]),
        pos=np.array([float(NET_X + 0.5), target_y, table_top]),
        mat=np.eye(3).reshape(-1),
        rgba=np.array([0.2, 1.0, 0.2, 0.45], dtype=np.float32),
    )
    scene.ngeom += 1


def render_frame(
    renderer: mujoco.Renderer,
    camera: mujoco.MjvCamera,
    env: DropServeEnv,
    target_y: float,
    subtitle: str = "",
) -> np.ndarray:
    renderer.update_scene(env.data[0], camera=camera)
    add_target_marker(renderer, env, target_y)
    frame = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(frame)
    draw.rectangle((0, 0, frame.width, 48), fill=(0, 0, 0))
    draw.text(
        (12, 8),
        f"P8a zero-residual replay | target=(2.47, {target_y:+.2f}) m | green disk = target",
        fill="white",
    )
    draw.text((12, 28), subtitle, fill=(255, 220, 120))
    return np.asarray(frame)


def replay_one(target_y: float, seed: int) -> tuple[list[np.ndarray], dict]:
    np.random.seed(seed)
    torch.manual_seed(seed)

    cfg = DropServeEnvCfg(num_envs=1)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 4
    cfg.target_mode = "fixed"
    cfg.fixed_target = (float(NET_X + 0.5), target_y)
    cfg.fixed_target_idx = None
    cfg.terminate_on_contact = False
    cfg.terminate_on_first_far_bounce = True
    cfg.use_target_reference_bank = True
    cfg.reference_selection_mode = "interpolate_y"
    cfg.perturb_joint_init = 0.01
    cfg.perturb_ball_pos = 0.005
    cfg.perturb_release_time = 0.010

    env = DropServeEnv(cfg=cfg, device="cpu")
    renderer = mujoco.Renderer(env.model, height=540, width=960)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [2.0, 0.0, 0.72]
    camera.distance = 4.0
    camera.azimuth = 125
    camera.elevation = -34

    frames: list[np.ndarray] = []
    episode = None
    actions = torch.zeros(1, env.num_actions)

    # Render every control step for a slowed-down, inspectable replay.
    for step in range(220):
        frame = render_frame(renderer, camera, env, target_y, f"control step {step}")
        frames.append(frame)
        _, _, dones, extras = env.step(actions)
        if int(dones[0].item()) != 0:
            episode = extras["episodes"][0]
            break

    if episode is None:
        episode = {"landing_xy": [float("nan"), float("nan")], "landing_error": None,
                   "legal_serve": False, "failure_reason": "no_completed_episode"}

    landing = episode.get("landing_xy") or [float("nan"), float("nan")]
    error = episode.get("landing_error")
    summary = (
        f"landing=({landing[0]:.3f}, {landing[1]:+.3f}) m | "
        f"error={error:.3f} m | legal={episode.get('legal_serve', False)}"
        if error is not None
        else f"no legal landing | reason={episode.get('failure_reason', '')}"
    )
    final_frame = frames[-1].copy()
    final_image = Image.fromarray(final_frame)
    draw = ImageDraw.Draw(final_image)
    draw.rectangle((0, final_image.height - 38, final_image.width, final_image.height), fill=(0, 0, 0))
    draw.text((12, final_image.height - 28), summary, fill=(255, 220, 120))
    final_frame = np.asarray(final_image)
    frames.extend([final_frame] * 25)

    renderer.close()
    env.close()
    return frames, episode


def make_video() -> None:
    writer = imageio.get_writer(
        VIDEO_PATH,
        fps=30,
        codec="libx264",
        quality=8,
        macro_block_size=None,
    )
    replay_summary = []
    try:
        for index, target_y in enumerate(REPLAY_TARGETS):
            frames, episode = replay_one(target_y, seed=100 + index)
            replay_summary.append({"target_y": target_y, "episode": episode})
            for frame in frames:
                writer.append_data(frame)
    finally:
        writer.close()

    with (OUTPUT_DIR / "p8a_representative_replay.json").open("w") as f:
        json.dump(replay_summary, f, indent=2)


def main() -> None:
    if not RESULT_PATH.is_file():
        raise FileNotFoundError(f"Run the P8a quick screen first: {RESULT_PATH}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    make_plot()
    make_video()
    print(f"plot:  {PLOT_PATH}")
    print(f"video: {VIDEO_PATH}")


if __name__ == "__main__":
    main()
