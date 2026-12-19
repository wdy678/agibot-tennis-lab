#!/usr/bin/env python3
"""Debug ball release at frame 207 and trajectory to frame 226."""

import pathlib
import numpy as np
import mujoco
import yaml

MODEL = pathlib.Path(__file__).resolve().parents[2] / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_scene.xml"
MOTION = pathlib.Path(__file__).resolve().parents[2] / "back10_fast2_arm.yaml"

# Load model
model = mujoco.MjModel.from_xml_path(str(MODEL))
data = mujoco.MjData(model)

# Load trajectory
motion = yaml.safe_load(MOTION.read_bytes())
joint_names = motion["joint_names"]
qpos_traj = np.asarray(motion["joint_pos"], dtype=float)
fps = float(motion["fps"])

# Map joints
qadr = []
for name in joint_names:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    qadr.append(model.jnt_qposadr[jid])
qadr = np.asarray(qadr)

# Velocity addresses
vadr = np.asarray([
    model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
    for n in joint_names
])

# Ball setup
ROBOT_NQ, ROBOT_NV = 54, 53
ball_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "toss_ball_free")
ball_q = model.jnt_qposadr[ball_joint]
ball_v = model.jnt_dofadr[ball_joint]
stand_qpos = model.key_qpos[0].copy()
ball_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "toss_ball")
ball_contype = int(model.geom_contype[ball_geom_id])
ball_conaffinity = int(model.geom_conaffinity[ball_geom_id])

# Weld
weld_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_weld")
racket_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_racket")

def apply(frame):
    data.qpos[qadr] = qpos_traj[int(np.clip(frame, 0, len(qpos_traj) - 1))]

def apply_with_velocity(frame):
    f = int(np.clip(frame, 0, len(qpos_traj) - 1))
    f_next = min(f + 1, len(qpos_traj) - 1)
    data.qpos[:ROBOT_NQ] = stand_qpos[:ROBOT_NQ]
    data.qvel[:ROBOT_NV] = 0.0
    data.qpos[qadr] = qpos_traj[f]
    data.qvel[vadr] = (qpos_traj[f_next] - qpos_traj[f]) * fps

def palm_pos_at(frame):
    saved = data.qpos.copy()
    apply(frame)
    mujoco.mj_forward(model, data)
    palm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "L_palm")
    p = data.xpos[palm_id].copy()
    palm_mat = data.xmat[palm_id].reshape(3, 3)
    grasp_offset = np.array([0.042, -0.005, 0.055])
    p = p + palm_mat @ grasp_offset
    data.qpos[:] = saved
    return p

def racket_pos_at(frame):
    saved = data.qpos.copy()
    apply(frame)
    mujoco.mj_forward(model, data)
    p = data.site_xpos[racket_site].copy()
    data.qpos[:] = saved
    return p

# Calculate toss velocity
release_frame = 207
contact_frame = 226
start = palm_pos_at(release_frame)
target = racket_pos_at(contact_frame)
dt = (contact_frame - release_frame) / fps
g = abs(model.opt.gravity[2])
toss_vel = np.empty(3)
toss_vel[:2] = (target[:2] - start[:2]) / dt
toss_vel[2] = ((target[2] - start[2]) + 0.5 * g * dt**2) / dt

print(f"Release frame: {release_frame}")
print(f"Contact frame: {contact_frame}")
print(f"Start (palm): ({start[0]:+.4f}, {start[1]:+.4f}, {start[2]:+.4f})")
print(f"Target (racket): ({target[0]:+.4f}, {target[1]:+.4f}, {target[2]:+.4f})")
print(f"dt: {dt:.4f} s")
print(f"Toss velocity: ({toss_vel[0]:+.4f}, {toss_vel[1]:+.4f}, {toss_vel[2]:+.4f}) m/s")
print()

# Reset and run to release frame
mujoco.mj_resetDataKeyframe(model, data, 0)
steps_per_frame = int(round((1.0 / fps) / model.opt.timestep))
print(f"Steps per frame: {steps_per_frame}")
print(f"Timestep: {model.opt.timestep*1000:.4f} ms")
print()

for frame in range(release_frame + 1):
    apply_with_velocity(frame)
    if frame < release_frame:
        data.eq_active[weld_id] = 1
        model.geom_contype[ball_geom_id] = 0
        model.geom_conaffinity[ball_geom_id] = 0
    elif frame == release_frame:
        data.eq_active[weld_id] = 0
        model.geom_contype[ball_geom_id] = ball_contype
        model.geom_conaffinity[ball_geom_id] = ball_conaffinity
        # Zero ALL velocity components
        data.qvel[ball_v:ball_v+6] = 0.0
        data.qvel[ball_v:ball_v+3] = toss_vel
        print(f"Frame {frame}: RELEASE")
        print(f"  Set ball vel to ({toss_vel[0]:+.4f}, {toss_vel[1]:+.4f}, {toss_vel[2]:+.4f})")
        print(f"  Ball pos: ({data.qpos[ball_q]:+.4f}, {data.qpos[ball_q+1]:+.4f}, {data.qpos[ball_q+2]:+.4f})")
        print(f"  Ball vel (all 6): ({data.qvel[ball_v]:+.4f}, {data.qvel[ball_v+1]:+.4f}, {data.qvel[ball_v+2]:+.4f}, "
              f"{data.qvel[ball_v+3]:+.4f}, {data.qvel[ball_v+4]:+.4f}, {data.qvel[ball_v+5]:+.4f})")
    
    # Step physics
    for _ in range(steps_per_frame):
        mujoco.mj_step(model, data)
    
    if frame == release_frame:
        print(f"  After {steps_per_frame} steps:")
        print(f"  Ball vel (all 6): ({data.qvel[ball_v]:+.4f}, {data.qvel[ball_v+1]:+.4f}, {data.qvel[ball_v+2]:+.4f}, "
              f"{data.qvel[ball_v+3]:+.4f}, {data.qvel[ball_v+4]:+.4f}, {data.qvel[ball_v+5]:+.4f})")
        print(f"  Ball pos: ({data.qpos[ball_q]:+.4f}, {data.qpos[ball_q+1]:+.4f}, {data.qpos[ball_q+2]:+.4f})")
        print()

# Continue to contact frame
print("Continuing to contact frame...")
for frame in range(release_frame + 1, contact_frame + 1):
    apply_with_velocity(frame)
    for _ in range(steps_per_frame):
        mujoco.mj_step(model, data)
    
    if frame in [210, 215, 220, 225, 226]:
        racket_pos = data.site_xpos[racket_site]
        ball_pos = data.qpos[ball_q:ball_q+3]
        ball_vel = data.qvel[ball_v:ball_v+3]
        dist = np.linalg.norm(ball_pos - racket_pos)
        print(f"Frame {frame}:")
        print(f"  Ball pos: ({ball_pos[0]:+.4f}, {ball_pos[1]:+.4f}, {ball_pos[2]:+.4f})")
        print(f"  Ball vel: ({ball_vel[0]:+.4f}, {ball_vel[1]:+.4f}, {ball_vel[2]:+.4f}) m/s")
        print(f"  Racket pos: ({racket_pos[0]:+.4f}, {racket_pos[1]:+.4f}, {racket_pos[2]:+.4f})")
        print(f"  Distance: {dist*1000:.2f} mm")
        print()
