#!/usr/bin/env python3
"""Check for collisions during ball flight."""

import pathlib
import numpy as np
import mujoco
import yaml

MODEL = pathlib.Path(__file__).resolve().parents[2] / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_scene.xml"
MOTION = pathlib.Path(__file__).resolve().parents[2] / "back10_fast2_arm.yaml"

model = mujoco.MjModel.from_xml_path(str(MODEL))
data = mujoco.MjData(model)

motion = yaml.safe_load(MOTION.read_bytes())
joint_names = motion["joint_names"]
qpos_traj = np.asarray(motion["joint_pos"], dtype=float)
fps = float(motion["fps"])

qadr = []
for name in joint_names:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    qadr.append(model.jnt_qposadr[jid])
qadr = np.asarray(qadr)

vadr = np.asarray([
    model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
    for n in joint_names
])

ROBOT_NQ, ROBOT_NV = 54, 53
ball_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "toss_ball_free")
ball_q = model.jnt_qposadr[ball_joint]
ball_v = model.jnt_dofadr[ball_joint]
stand_qpos = model.key_qpos[0].copy()
ball_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "toss_ball")
ball_contype = int(model.geom_contype[ball_geom_id])
ball_conaffinity = int(model.geom_conaffinity[ball_geom_id])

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

# First pass to get actual positions
mujoco.mj_resetDataKeyframe(model, data, 0)
for frame in range(release_frame + 1):
    apply_with_velocity(frame)
    data.eq_active[weld_id] = 1
    model.geom_contype[ball_geom_id] = 0
    model.geom_conaffinity[ball_geom_id] = 0
    for _ in range(steps_per_frame):
        mujoco.mj_step(model, data)

actual_ball_pos = data.qpos[ball_q:ball_q+3].copy()
for frame in range(release_frame + 1, contact_frame + 1):
    apply_with_velocity(frame)
    for _ in range(steps_per_frame):
        mujoco.mj_step(model, data)

actual_racket_pos = data.site_xpos[racket_site].copy()
dt = (contact_frame - release_frame) / fps
g = abs(model.opt.gravity[2])
toss_vel = np.empty(3)
toss_vel[:2] = (actual_racket_pos[:2] - actual_ball_pos[:2]) / dt
toss_vel[2] = ((actual_racket_pos[2] - actual_ball_pos[2]) + 0.5 * g * dt**2) / dt

print(f"Toss velocity: ({toss_vel[0]:+.4f}, {toss_vel[1]:+.4f}, {toss_vel[2]:+.4f}) m/s\n")

# Second pass with collision monitoring
mujoco.mj_resetDataKeyframe(model, data, 0)
print("Frame | Contacts | Ball velocity | Notes")
print("-" * 80)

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
    
    for _ in range(steps_per_frame):
        mujoco.mj_step(model, data)
    
    # Check for contacts involving the ball
    ball_contacts = []
    for i in range(data.ncon):
        contact = data.contact[i]
        geom1_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1)
        geom2_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2)
        if contact.geom1 == ball_geom_id or contact.geom2 == ball_geom_id:
            other_geom = geom2_name if contact.geom1 == ball_geom_id else geom1_name
            ball_contacts.append(other_geom)
    
    if frame >= release_frame and (frame <= release_frame + 2 or frame in [220, 221, 222, 223, 224, 225, 226]):
        ball_vel = data.qvel[ball_v:ball_v+3]
        contact_str = f"{len(ball_contacts)} contacts"
        if ball_contacts:
            names = [n if n else f"geom{contact.geom2 if contact.geom1 == ball_geom_id else contact.geom1}" for n in ball_contacts[:3]]
            contact_str += f" ({', '.join(names)})"
        print(f"{frame:5d} | {contact_str:30s} | ({ball_vel[0]:+.3f}, {ball_vel[1]:+.3f}, {ball_vel[2]:+.3f}) | ", end="")
        if frame == release_frame:
            print("RELEASE")
        elif ball_contacts:
            print("COLLISION!")
        else:
            print()
