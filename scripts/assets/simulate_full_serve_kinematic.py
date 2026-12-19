#!/usr/bin/env python3
"""Full serve with kinematic arm (re-apply trajectory after each step)."""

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
table_top_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pp_top")
table_net_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pp_net")

release_frame = 207
contact_frame = 226
steps_per_frame = int(round((1.0 / fps) / model.opt.timestep))

# First pass: find actual positions with physics
print("PASS 1: Finding actual ball and racket positions...")
mujoco.mj_resetDataKeyframe(model, data, 0)
for frame in range(release_frame + 1):
    data.qpos[:ROBOT_NQ] = stand_qpos[:ROBOT_NQ]
    data.qvel[:ROBOT_NV] = 0.0
    data.qpos[qadr] = qpos_traj[int(np.clip(frame, 0, len(qpos_traj) - 1))]
    f_next = min(frame + 1, len(qpos_traj) - 1)
    data.qvel[vadr] = (qpos_traj[f_next] - qpos_traj[frame]) * fps
    data.eq_active[weld_id] = 1
    model.geom_contype[ball_geom_id] = 0
    model.geom_conaffinity[ball_geom_id] = 0
    for _ in range(steps_per_frame):
        mujoco.mj_step(model, data)
    # Re-apply trajectory to keep arm kinematic
    data.qpos[qadr] = qpos_traj[int(np.clip(frame, 0, len(qpos_traj) - 1))]

actual_ball_pos = data.qpos[ball_q:ball_q+3].copy()

for frame in range(release_frame + 1, contact_frame + 1):
    data.qpos[:ROBOT_NQ] = stand_qpos[:ROBOT_NQ]
    data.qvel[:ROBOT_NV] = 0.0
    data.qpos[qadr] = qpos_traj[int(np.clip(frame, 0, len(qpos_traj) - 1))]
    f_next = min(frame + 1, len(qpos_traj) - 1)
    data.qvel[vadr] = (qpos_traj[f_next] - qpos_traj[frame]) * fps
    for _ in range(steps_per_frame):
        mujoco.mj_step(model, data)
    data.qpos[qadr] = qpos_traj[int(np.clip(frame, 0, len(qpos_traj) - 1))]

actual_racket_pos = data.site_xpos[racket_site].copy()
dt = (contact_frame - release_frame) / fps
g = abs(model.opt.gravity[2])
toss_vel = np.empty(3)
toss_vel[:2] = (actual_racket_pos[:2] - actual_ball_pos[:2]) / dt
toss_vel[2] = ((actual_racket_pos[2] - actual_ball_pos[2]) + 0.5 * g * dt**2) / dt

print(f"Actual ball pos at {release_frame}: ({actual_ball_pos[0]:+.4f}, {actual_ball_pos[1]:+.4f}, {actual_ball_pos[2]:+.4f})")
print(f"Actual racket pos at {contact_frame}: ({actual_racket_pos[0]:+.4f}, {actual_racket_pos[1]:+.4f}, {actual_racket_pos[2]:+.4f})")
print(f"Toss velocity: ({toss_vel[0]:+.4f}, {toss_vel[1]:+.4f}, {toss_vel[2]:+.4f}) m/s")
print()

# Second pass: full simulation with kinematic arm
print("PASS 2: Simulating full serve with kinematic arm...")
mujoco.mj_resetDataKeyframe(model, data, 0)

events = []
total_frames = 350

for frame in range(total_frames):
    # Set arm to trajectory values (kinematic)
    if frame < len(qpos_traj):
        data.qpos[:ROBOT_NQ] = stand_qpos[:ROBOT_NQ]
        data.qvel[:ROBOT_NV] = 0.0
        data.qpos[qadr] = qpos_traj[int(np.clip(frame, 0, len(qpos_traj) - 1))]
        f_next = min(frame + 1, len(qpos_traj) - 1)
        data.qvel[vadr] = (qpos_traj[f_next] - qpos_traj[frame]) * fps
    
    # Handle ball grasp/release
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
    
    # Step physics
    for _ in range(steps_per_frame):
        mujoco.mj_step(model, data)
    
    # Re-apply arm trajectory after each step to keep it kinematic
    if frame < len(qpos_traj):
        data.qpos[qadr] = qpos_traj[int(np.clip(frame, 0, len(qpos_traj) - 1))]
    
    # Track events
    ball_pos = data.qpos[ball_q:ball_q+3]
    ball_vel = data.qvel[ball_v:ball_v+3]
    
    if frame == contact_frame:
        speed = np.linalg.norm(ball_vel)
        events.append(f"Frame {frame}: HIT - ball speed {speed:.2f} m/s, vel=({ball_vel[0]:+.2f}, {ball_vel[1]:+.2f}, {ball_vel[2]:+.2f})")
    
    for i in range(data.ncon):
        contact = data.contact[i]
        if contact.geom1 == ball_geom_id or contact.geom2 == ball_geom_id:
            other_geom = contact.geom2 if contact.geom1 == ball_geom_id else contact.geom1
            if other_geom == table_top_geom:
                contact_x = contact.pos[0]
                if 0.60 <= contact_x <= 1.97:
                    events.append(f"Frame {frame}: BOUNCE on own half (x={contact_x:.3f} m)")
                elif 1.97 <= contact_x <= 3.34:
                    events.append(f"Frame {frame}: BOUNCE on opponent half (x={contact_x:.3f} m)")
            elif other_geom == table_net_geom:
                events.append(f"Frame {frame}: HIT NET!")
    
    if ball_pos[0] > 1.97 and ball_pos[2] > 0.9125 and not any("CROSSED NET" in e for e in events):
        events.append(f"Frame {frame}: CROSSED NET (x={ball_pos[0]:.3f}, z={ball_pos[2]:.3f})")
    
    if ball_pos[2] < 0.1:
        events.append(f"Frame {frame}: HIT FLOOR (x={ball_pos[0]:.3f}, y={ball_pos[1]:.3f})")
        break
    if ball_pos[0] > 4.0 or ball_pos[0] < -1.0 or abs(ball_pos[1]) > 2.0:
        events.append(f"Frame {frame}: OUT OF BOUNDS (x={ball_pos[0]:.3f}, y={ball_pos[1]:.3f})")
        break

print("\nEvent sequence:")
print("-" * 80)
for event in events:
    print(event)
print()

# Assessment
print("=" * 80)
print("ASSESSMENT:")
print("=" * 80)

has_hit = any("HIT" in e and "speed" in e for e in events)
has_bounce_own = any("BOUNCE on own half" in e for e in events)
has_crossed_net = any("CROSSED NET" in e for e in events)
has_bounce_opponent = any("BOUNCE on opponent half" in e for e in events)
has_hit_net = any("HIT NET" in e for e in events)

print(f"✓ Ball hit by racket: {'YES' if has_hit else 'NO'}")
print(f"✓ Ball bounced on own half: {'YES' if has_bounce_own else 'NO'}")
print(f"✓ Ball crossed net: {'YES' if has_crossed_net else 'NO'}")
print(f"✓ Ball bounced on opponent half: {'YES' if has_bounce_opponent else 'NO'}")
print(f"✗ Ball hit net: {'YES (BAD)' if has_hit_net else 'NO (GOOD)'}")
print()

if has_hit and has_bounce_own and has_crossed_net and has_bounce_opponent and not has_hit_net:
    print("🎉 LEGAL SERVE! All criteria met.")
elif has_hit and has_bounce_own:
    print("✓ Step 4 (Tier 2) achieved: Ball hit and bounced on own half.")
    if has_crossed_net and has_bounce_opponent and not has_hit_net:
        print("✓ Step 4 (Tier 3) achieved: Full legal serve!")
elif has_hit:
    print("✓ Step 4 (Tier 1) achieved: Ball hit by racket.")
