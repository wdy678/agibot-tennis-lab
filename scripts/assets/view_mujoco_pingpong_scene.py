"""Open the MuJoCo table-tennis scene: robot, table and ball.

    python scripts/assets/view_mujoco_pingpong_scene.py              # interactive
    python scripts/assets/view_mujoco_pingpong_scene.py --drop       # drop the ball on the table
    python scripts/assets/view_mujoco_pingpong_scene.py --shot out.png   # offscreen render

The robot holds the 'stand' keyframe pose but is NOT actively balanced: the
actuators are plain torque motors and this script sends zero torque, so it
collapses once physics runs. Use --hold to freeze it and watch only the ball.
"""

from __future__ import annotations

import argparse
import pathlib

import mujoco
import numpy as np

MODEL = (
    pathlib.Path(__file__).resolve().parents[2]
    / "deploy/src/models/bin/cfg/model/a3_pingpong_scene.xml"
)

parser = argparse.ArgumentParser()
parser.add_argument("--drop", action="store_true", help="place the ball above the far half and let it bounce")
parser.add_argument("--hold", action="store_true", help="freeze the robot so only the ball moves")
parser.add_argument("--shot", metavar="PNG", help="render one offscreen frame to PNG and exit")
parser.add_argument("--seconds", type=float, default=2.0, help="sim time to advance before --shot")
parser.add_argument(
    "--camera",
    default="scene_overview",
    help="camera name: scene_overview (default), table_side, torso_follow",
)
args = parser.parse_args()

model = mujoco.MjModel.from_xml_path(str(MODEL))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)

ball_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pingpong_ball_free")
ball_q = model.jnt_qposadr[ball_joint]

if args.drop:
    # Far half, clear of the net plane at x = 1.97 and of the robot.
    data.qpos[ball_q : ball_q + 3] = [2.57, 0.0, 1.26]
    data.qpos[ball_q + 3 : ball_q + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)

# Freezing the robot: zero out its dofs each step. The robot occupies
# qvel[0:37]; the ball's 6 dofs follow.
ROBOT_NV = 37


def step(m: mujoco.MjModel, d: mujoco.MjData) -> None:
    mujoco.mj_step(m, d)
    if args.hold:
        d.qvel[:ROBOT_NV] = 0.0
        d.qpos[:38] = m.key_qpos[0][:38]


print(f"model: {MODEL.name}  nq={model.nq} nv={model.nv} nu={model.nu} timestep={model.opt.timestep}")

if args.shot:
    renderer = mujoco.Renderer(model, height=720, width=1280)
    for _ in range(int(args.seconds / model.opt.timestep)):
        step(model, data)
    camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera)
    if camera < 0:
        raise SystemExit(f"no camera named {args.camera!r} in the model")
    renderer.update_scene(data, camera=camera)
    pixels = renderer.render()
    try:
        from PIL import Image

        Image.fromarray(pixels).save(args.shot)
    except ImportError:
        # Minimal PPM fallback so the script works without Pillow.
        out = pathlib.Path(args.shot).with_suffix(".ppm")
        with open(out, "wb") as fh:
            fh.write(b"P6\n%d %d\n255\n" % (pixels.shape[1], pixels.shape[0]))
            fh.write(np.ascontiguousarray(pixels).tobytes())
        print(f"Pillow not installed, wrote {out}")
    else:
        print(f"wrote {args.shot}")
    ball_z = data.qpos[ball_q + 2]
    print(f"ball at t={args.seconds}s: {np.round(data.qpos[ball_q:ball_q+3], 4)}  z={ball_z:.4f}")
else:
    import mujoco.viewer

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step(model, data)
            viewer.sync()
