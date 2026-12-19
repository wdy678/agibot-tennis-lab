#!/usr/bin/env python3
"""Two-pass ball release: first simulate to find actual positions, then compute correct velocity."""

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

def apply_with_velocity(frame):
    f = int(np.clip(frame, 0, len(qpos_traj) - 1))
    f_next = min(f + 1, len(qpos_traj) - 1)
    data.qpos[:ROBOT_NQ] = stand_qpos[:ROBOT_NQ]
    data.qvel[:ROBOT_NV] = 0.0
    data.qpos[qadr] = qpos_traj[f]
    data.qvel[vadr] = (qpos_traj[f_next] - qpos_traj[f]) * fps

release_frame = 207
contact_frame = 226
steps_per_frame = int(round((1.0 / fps) / model.opt.timestep))

print("=" * 80)
print("PASS 1: Simulate to find actual ball and racket positions")
print("=" * 80)

# First pass: simulate to release frame
mujoco.mj_resetDataKeyframe(model, data, 0)
for frame in range(release_frame + 1):
    apply_with_velocity(frame)
    data.eq_active[weld_id] = 1
    model.geom_contype[ball_geom_id] = 0
    model.geom_conaffinity[ball_geom_id] = 0
    for _ in range(steps_per_frame):
        mujoco.mj_step(model, data)

# Record actual ball position at release
actual_ball_pos = data.qpos[ball_q:ball_q+3].copy()
print(f"\nActual ball position at frame {release_frame}: ({actual_ball_pos[0]:+.4f}, {actual_ball_pos[1]:+.4f}, {actual_ball_pos[2]:+.4f})")

# Continue to contact frame (with weld still active to keep ball with palm)
for frame in range(release_frame + 1, contact_frame + 1):
    apply_with_velocity(frame)
    for _ in range(steps_per_frame):
        mujoco.mj_step(model, data)

# Record actual racket position at contact
actual_racket_pos = data.site_xpos[racket_site].copy()
print(f"Actual racket position at frame {contact_frame}: ({actual_racket_pos[0]:+.4f}, {actual_racket_pos[1]:+.4f}, {actual_racket_pos[2]:+.4f})")

# Calculate toss velocity from actual positions
dt = (contact_frame - release_frame) / fps
g = abs(model.opt.gravity[2])
toss_vel = np.empty(3)
toss_vel[:2] = (actual_racket_pos[:2] - actual_ball_pos[:2]) / dt
toss_vel[2] = ((actual_racket_pos[2] - actual_ball_pos[2]) + 0.5 * g * dt**2) / dt

print(f"\nCalculated toss velocity: ({toss_vel[0]:+.4f}, {toss_vel[1]:+.4f}, {toss_vel[2]:+.4f}) m/s")
print(f"dt: {dt:.4f} s")

print("\n" + "=" * 80)
print("PASS 2: Simulate with corrected toss velocity")
print("=" * 80)

# Second pass: re-simulate with corrected velocity
mujoco.mj_resetDataKeyframe(model, data, 0)
for frame in range(contact_frame + 1):
    apply_with_velocity(frame)
    
    if frame < release_frame:
        data.eq_active[weld_id] = 1
        model.geom_contype[ball_geom_id] = 0
        model.geom_conaffinity[ball_geom_id] = 0
    elif frame == release_frame:
        data.eq_active[weld_id] = 0
        model.geom_contype[ball_geom_id] = ball_contype
        model.geom_conaffinity[ball_geom_id] = ball_conaffinity
        data.qvel[ball_v:ball_v+6] = 0.0
        data.qvel[ball_v:ball_v+3] = toss_vel
        print(f"\nFrame {release_frame}: RELEASE with corrected velocity")
        print(f"  Ball pos: ({data.qpos[ball_q]:+.4f}, {data.qpos[ball_q+1]:+.4f}, {data.qpos[ball_q+2]:+.4f})")
        print(f"  Ball vel: ({toss_vel[0]:+.4f}, {toss_vel[1]:+.4f}, {toss_vel[2]:+.4f}) m/s")
    
    for _ in range(steps_per_frame):
        mujoco.mj_step(model, data)
    
    if frame in [release_frame, 210, 215, 220, 225, contact_frame]:
        racket_pos = data.site_xpos[racket_site]
        ball_pos = data.qpos[ball_q:ball_q+3]
        ball_vel = data.qvel[ball_v:ball_v+3]
        dist = np.linalg.norm(ball_pos - racket_pos)
        print(f"\nFrame {frame}:")
        print(f"  Ball pos: ({ball_pos[0]:+.4f}, {ball_pos[1]:+.4f}, {ball_pos[2]:+.4f})")
        print(f"  Ball vel: ({ball_vel[0]:+.4f}, {ball_vel[1]:+.4f}, {ball_vel[2]:+.4f}) m/s")
        print(f"  Racket pos: ({racket_pos[0]:+.4f}, {racket_pos[1]:+.4f}, {racket_pos[2]:+.4f})")
        print(f"  Distance: {dist*1000:.2f} mm")

print("\n" + "=" * 80)
if dist < 0.03:
    print(f"✓ SUCCESS: Ball is within 30 mm of racket at contact frame (dist={dist*1000:.1f} mm)")
else:
    print(f"✗ FAILED: Ball is {dist*1000:.1f} mm from racket at contact frame (target < 30 mm)")
print("=" * 80)
