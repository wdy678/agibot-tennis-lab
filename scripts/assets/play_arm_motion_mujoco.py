"""Play an a3_arm_dof_playback_v1 arm-motion YAML in the MuJoCo scene.

    python scripts/assets/play_arm_motion_mujoco.py back10_fast2_arm.yaml
    python scripts/assets/play_arm_motion_mujoco.py back10_fast2_arm.yaml --shot f226.png --frame 226
    python scripts/assets/play_arm_motion_mujoco.py back10_fast2_arm.yaml --report

Kinematic playback: the 14 arm joints are driven straight to the file's angles
each frame, with no PD loop or torque control. This checks the trajectory's
geometry and timing, NOT whether real actuators can track it.

Everything else is held at the 'stand' keyframe. The legs and waist are frozen
rather than simulated, because on the real robot they are driven by a separate
balance policy that this file does not contain. Physics is not stepped, so the
ball does not fall; pass --physics to step it instead (the robot will sag, since
the MuJoCo actuators are plain torque motors with no PD loop).
"""

from __future__ import annotations

import argparse
import pathlib

import mujoco
import numpy as np
import yaml

MODEL = (
    pathlib.Path(__file__).resolve().parents[2]
    / "deploy/src/models/bin/cfg/model/a3_pingpong_scene.xml"
)

parser = argparse.ArgumentParser()
parser.add_argument("motion", type=pathlib.Path, help="arm motion YAML")
parser.add_argument("--model", choices=["pingpong", "omnihand"], default="pingpong",
                    help="which model to use (default: pingpong)")
parser.add_argument("--camera", default="scene_overview")
parser.add_argument("--shot", metavar="PNG", help="render one frame and exit")
parser.add_argument("--frame", type=int, default=226, help="file frame for --shot")
parser.add_argument("--report", action="store_true", help="print trajectory analysis and exit")
parser.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
parser.add_argument("--physics", action="store_true", help="step physics instead of pure kinematics")
parser.add_argument("--loop", action="store_true", help="restart at the end")
parser.add_argument(
    "--strike",
    action="store_true",
    help="simulate the ball so the racket actually hits it: ball physics on, arm still kinematic",
)
parser.add_argument(
    "--contact-frame",
    type=int,
    default=226,
    help="file frame the ball should meet the racket at (--strike)",
)
parser.add_argument(
    "--release-frame",
    type=int,
    default=207,
    help="file frame the ball leaves the left palm (--strike); 207 is the run doc's nominal value",
)
parser.add_argument(
    "--free-camera",
    action="store_true",
    help="use the viewer's default free camera instead of --camera",
)
args = parser.parse_args()

motion = yaml.safe_load(args.motion.read_bytes())
fmt = motion.get("format_version", "")
if not fmt.startswith("a3_arm_dof_playback"):
    raise SystemExit(f"unexpected format_version: {fmt!r}")

joint_names: list[str] = motion["joint_names"]
qpos_traj = np.asarray(motion["joint_pos"], dtype=float)
fps = float(motion["fps"])
layout = motion.get("segment_layout", {})

# Select model based on --model argument
if args.model == "omnihand":
    MODEL = (
        pathlib.Path(__file__).resolve().parents[2]
        / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_scene.xml"
    )
else:
    MODEL = (
        pathlib.Path(__file__).resolve().parents[2]
        / "deploy/src/models/bin/cfg/model/a3_pingpong_scene.xml"
    )

model = mujoco.MjModel.from_xml_path(str(MODEL))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)

# Map file joint order -> model qpos addresses.
qadr = []
for name in joint_names:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise SystemExit(f"joint {name!r} not in {MODEL.name}")
    qadr.append(model.jnt_qposadr[jid])
qadr = np.asarray(qadr)

racket_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_racket")

# Velocity addresses for the same 14 joints, needed in --strike: the contact
# impulse depends on the racket's velocity, so driving qpos alone would make the
# racket look stationary and the ball would barely move.
vadr = np.asarray(
    [
        model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
        for n in joint_names
    ]
)

# Ball setup differs between models
if args.model == "omnihand":
    # OmniHand uses toss_ball with weld constraint
    ROBOT_NQ, ROBOT_NV = 54, 53
    ball_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "toss_ball_free")
    ball_q = model.jnt_qposadr[ball_joint]
    ball_v = model.jnt_dofadr[ball_joint]
    stand_qpos = model.key_qpos[0].copy()
    ball_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "toss_ball")
    ball_contype = int(model.geom_contype[ball_geom_id])
    ball_conaffinity = int(model.geom_conaffinity[ball_geom_id])
    BALL_RADIUS = float(model.geom_size[ball_geom_id][0])
    # Weld constraint for grasp/release
    weld_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_weld")
    if weld_id < 0:
        raise SystemExit("grasp_weld equality not found in OmniHand scene")
else:
    # Pingpong model uses pingpong_ball with collision switching
    ROBOT_NQ, ROBOT_NV = 38, 37
    ball_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pingpong_ball_free")
    ball_q = model.jnt_qposadr[ball_joint]
    ball_v = model.jnt_dofadr[ball_joint]
    stand_qpos = model.key_qpos[0].copy()
    ball_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pingpong_ball")
    ball_contype = int(model.geom_contype[ball_geom_id])
    ball_conaffinity = int(model.geom_conaffinity[ball_geom_id])
    BALL_RADIUS = float(model.geom_size[ball_geom_id][0])
    weld_id = -1  # No weld in pingpong model


def apply(frame: int) -> None:
    data.qpos[qadr] = qpos_traj[int(np.clip(frame, 0, len(qpos_traj) - 1))]


def apply_with_velocity(frame: int) -> None:
    """Drive the arm kinematically but keep the rest of the robot pinned.

    Physics then only advances the ball. The arm's qvel is set from a forward
    difference of the trajectory so contacts see the real racket speed.
    """
    f = int(np.clip(frame, 0, len(qpos_traj) - 1))
    f_next = min(f + 1, len(qpos_traj) - 1)
    # Pin everything that this file does not drive; on the real robot the legs
    # and waist are held by a separate balance policy.
    data.qpos[:ROBOT_NQ] = stand_qpos[:ROBOT_NQ]
    data.qvel[:ROBOT_NV] = 0.0
    data.qpos[qadr] = qpos_traj[f]
    data.qvel[vadr] = (qpos_traj[f_next] - qpos_traj[f]) * fps


if args.report:
    yaw = joint_names.index("right_wrist_yaw_joint")
    print(f"file        : {args.motion.name}")
    print(f"frames      : {len(qpos_traj)} @ {fps} Hz = {len(qpos_traj)/fps:.2f} s")
    print(f"segments    : {layout}")
    print(f"source      : {motion.get('source_motion')}")
    print()
    # Which joints actually move during the core segment?
    core_start = layout.get("core_start_frame", 151)
    core_end = core_start + layout.get("core", 83)
    core = qpos_traj[core_start:core_end]
    span = core.max(axis=0) - core.min(axis=0)
    print(f"core segment frames {core_start}..{core_end-1}, per-joint range (rad):")
    for n, s in sorted(zip(joint_names, span), key=lambda kv: -kv[1]):
        mark = "  <-- moves" if s > 1e-6 else ""
        print(f"  {n:<32} {s:.4f}{mark}")
    print()
    # Racket tip speed through the strike, from forward kinematics.
    print("racket site through the strike (forward kinematics, no dynamics):")
    prev = None
    for f in range(220, 234):
        apply(f)
        mujoco.mj_forward(model, data)
        p = data.site_xpos[racket_site].copy()
        v = np.linalg.norm(p - prev) * fps if prev is not None else 0.0
        prev = p
        print(
            f"  frame {f:3d}  t={(f-core_start)/fps*1000:+7.0f} ms  "
            f"yaw={qpos_traj[f][yaw]:+.4f}  racket=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f})  "
            f"|v|={v:5.2f} m/s"
        )
    raise SystemExit(0)

if args.shot:
    apply(args.frame)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=720, width=1280)
    cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera)
    renderer.update_scene(data, camera=cam if cam >= 0 else -1)
    from PIL import Image

    Image.fromarray(renderer.render()).save(args.shot)
    print(f"wrote {args.shot} (file frame {args.frame})")
    raise SystemExit(0)

def racket_pos_at(frame: int) -> np.ndarray:
    """Forward-kinematics racket site position at a file frame."""
    saved = data.qpos.copy()
    apply(frame)
    mujoco.mj_forward(model, data)
    p = data.site_xpos[racket_site].copy()
    data.qpos[:] = saved
    return p


def palm_pos_at(frame: int) -> np.ndarray:
    """Left-hand palm position for ball launch.

    For pingpong model: uses left_hand_collision geom centre.
    For OmniHand model: uses L_palm body position with grasp offset.
    """
    saved = data.qpos.copy()
    apply(frame)
    mujoco.mj_forward(model, data)
    
    if args.model == "omnihand":
        # OmniHand: use L_palm body position
        palm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "L_palm")
        if palm_id < 0:
            raise SystemExit("L_palm body not found in OmniHand model")
        p = data.xpos[palm_id].copy()
        # Apply the grasp offset (same as weld relpose)
        palm_mat = data.xmat[palm_id].reshape(3, 3)
        grasp_offset = np.array([0.042, -0.005, 0.055])  # from grasp_weld relpose
        p = p + palm_mat @ grasp_offset
    else:
        # Pingpong: use left_hand_collision geom
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_hand_collision")
        p = data.geom_xpos[gid].copy()
        # Lift clear of the hand mesh: its centre is deep inside the geom (half
        # height 0.085, bounding radius 0.114), so releasing the ball there makes
        # the contact solver eject it. The palm faces up in this hold pose.
        p[2] += float(model.geom_size[gid][2]) + BALL_RADIUS + 0.005
    
    data.qpos[:] = saved
    return p


def toss_launch() -> tuple[np.ndarray, np.ndarray, int]:
    """Ball start pose and velocity so it meets the racket at --contact-frame.

    The motion file only drives arm joints, and the left arm is frozen through
    the whole core segment, so the toss velocity is not in the file -- on the
    real robot it comes from the OmniHand fingers, which this asset lacks.
    A ball merely dropped from the palm falls 70.8 cm in the 380 ms before the
    strike and passes about 50 cm below the racket, so it must be given the
    upward velocity that a real toss imparts. Solve the ballistic arc instead of
    hard-coding it, so the numbers stay right if the frames change.
    """
    start = palm_pos_at(args.release_frame)
    target = racket_pos_at(args.contact_frame)
    dt = (args.contact_frame - args.release_frame) / fps
    if dt <= 0:
        raise SystemExit("--release-frame must come before --contact-frame")
    g = abs(model.opt.gravity[2])
    vel = np.empty(3)
    vel[:2] = (target[:2] - start[:2]) / dt
    vel[2] = ((target[2] - start[2]) + 0.5 * g * dt**2) / dt
    return start, vel, args.release_frame


import time

import mujoco.viewer

print(f"{args.motion.name}: {len(qpos_traj)} frames @ {fps} Hz, {len(qpos_traj)/fps:.2f} s")
print(f"segments: {layout}")
print("playing arm joints only; legs/waist held at the stand keyframe")

if args.strike:
    hold_pos, toss_vel, release_frame = toss_launch()
    print(
        f"strike mode: ball leaves the palm at frame {release_frame}, "
        f"pos ({hold_pos[0]:.3f}, {hold_pos[1]:.3f}, {hold_pos[2]:.3f}), "
        f"toss velocity ({toss_vel[0]:+.2f}, {toss_vel[1]:+.2f}, {toss_vel[2]:+.2f}) m/s, "
        f"meets racket at frame {args.contact_frame}"
    )

steps_per_frame = max(1, int(round((1.0 / fps) / model.opt.timestep)))

with mujoco.viewer.launch_passive(model, data) as viewer:
    if not args.free_camera:
        cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera)
        if cam >= 0:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = cam

    frame = 0
    t_next = time.perf_counter()
    while viewer.is_running():
        if args.strike:
            apply_with_velocity(frame)
            if args.model == "omnihand":
                # OmniHand: use weld constraint for grasp/release
                if frame < release_frame:
                    # Ball grasped: weld active, disable collision to avoid solver fighting weld
                    data.eq_active[weld_id] = 1
                    model.geom_contype[ball_geom_id] = 0
                    model.geom_conaffinity[ball_geom_id] = 0
                elif frame == release_frame:
                    # Release: deactivate weld, restore collision, impart toss velocity
                    data.eq_active[weld_id] = 0
                    model.geom_contype[ball_geom_id] = ball_contype
                    model.geom_conaffinity[ball_geom_id] = ball_conaffinity
                    # Zero ALL 6 velocity components (3 linear + 3 angular) before
                    # setting toss velocity. The constraint solver may have left
                    # residual angular velocity from tracking the moving palm.
                    data.qvel[ball_v : ball_v + 6] = 0.0
                    data.qvel[ball_v : ball_v + 3] = toss_vel
                    print(f"Frame {frame}: Set ball velocity to ({toss_vel[0]:+.4f}, {toss_vel[1]:+.4f}, {toss_vel[2]:+.4f})")
                    print(f"Frame {frame}: Ball pos = ({data.qpos[ball_q]:+.4f}, {data.qpos[ball_q+1]:+.4f}, {data.qpos[ball_q+2]:+.4f})")
            else:
                # Pingpong: use collision switching (original logic)
                if frame < release_frame:
                    # Pinned to the palm with collision disabled: the palm geom
                    # centre is inside the hand mesh, and this asset has no fingers
                    # to grip with, so leaving contacts on just flings the ball away.
                    model.geom_contype[ball_geom_id] = 0
                    model.geom_conaffinity[ball_geom_id] = 0
                    data.qpos[ball_q : ball_q + 3] = palm_pos_at(frame)
                    data.qpos[ball_q + 3 : ball_q + 7] = [1, 0, 0, 0]
                    data.qvel[ball_v : ball_v + 6] = 0.0
                elif frame == release_frame:
                    model.geom_contype[ball_geom_id] = ball_contype
                    model.geom_conaffinity[ball_geom_id] = ball_conaffinity
                    data.qpos[ball_q : ball_q + 3] = hold_pos
                    data.qvel[ball_v : ball_v + 3] = toss_vel
            # Step the full 1/fps so the ball's trajectory stays physical; the
            # arm is re-pinned at the top of each frame regardless.
            for _ in range(steps_per_frame):
                mujoco.mj_step(model, data)
            # Debug: track ball state through release
            if frame == release_frame:
                print(f"Frame {frame}: After {steps_per_frame} steps, ball vel = ({data.qvel[ball_v]:+.4f}, {data.qvel[ball_v+1]:+.4f}, {data.qvel[ball_v+2]:+.4f})")
                print(f"Frame {frame}: Ball pos = ({data.qpos[ball_q]:+.4f}, {data.qpos[ball_q+1]:+.4f}, {data.qpos[ball_q+2]:+.4f})")
            if frame == args.contact_frame:
                racket_pos = data.site_xpos[racket_site]
                ball_pos = data.qpos[ball_q:ball_q+3]
                dist = np.linalg.norm(ball_pos - racket_pos)
                print(f"Frame {frame}: ball=({ball_pos[0]:+.3f}, {ball_pos[1]:+.3f}, {ball_pos[2]:+.3f})  "
                      f"racket=({racket_pos[0]:+.3f}, {racket_pos[1]:+.3f}, {racket_pos[2]:+.3f})  "
                      f"dist={dist*1000:.1f} mm")
        elif args.physics:
            apply(frame)
            mujoco.mj_step(model, data)
        else:
            apply(frame)
            mujoco.mj_forward(model, data)
        viewer.sync()

        frame += 1
        if frame >= len(qpos_traj):
            if args.loop:
                frame = 0
            else:
                frame = len(qpos_traj) - 1
        t_next += 1.0 / (fps * args.speed)
        sleep = t_next - time.perf_counter()
        if sleep > 0:
            time.sleep(sleep)
        else:
            t_next = time.perf_counter()
