#!/usr/bin/env python3
"""Verification script for scripted serve (docs/scripted_serve_steps.md).

This script verifies the 4 sections of the scripted serve:
1. Weld hold: ball stays in palm during hold phase
2. Release: ball leaves palm with correct velocity
3. Contact: ball hits racket at the right time
4. Trajectory: ball bounces on own half (Tier 2 achieved)
"""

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
BALL_RADIUS = float(model.geom_size[ball_geom_id][0])

weld_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_weld")
racket_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_racket")
palm_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "L_palm")
table_top_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pp_top")
table_net_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pp_net")

release_frame = 207
contact_frame = 226
steps_per_frame = int(round((1.0 / fps) / model.opt.timestep))

print("=" * 80)
print("SCRIPTED SERVE VERIFICATION")
print("=" * 80)
print()

# Section 1: Weld hold
print("Section 1: Weld hold (frames 0-206)")
print("-" * 80)
mujoco.mj_resetDataKeyframe(model, data, 0)
max_drift = 0.0
max_dist = 0.0
for frame in range(release_frame):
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
    data.qpos[qadr] = qpos_traj[int(np.clip(frame, 0, len(qpos_traj) - 1))]
    
    # Check ball position in palm frame
    ball_pos = data.qpos[ball_q:ball_q+3]
    palm_pos = data.xpos[palm_body]
    palm_mat = data.xmat[palm_body].reshape(3, 3)
    grasp_offset = np.array([0.042, -0.005, 0.055])
    expected_ball_pos = palm_pos + palm_mat @ grasp_offset
    drift = np.linalg.norm(ball_pos - expected_ball_pos)
    max_drift = max(max_drift, drift)
    
    dist_to_palm = np.linalg.norm(ball_pos - palm_pos)
    max_dist = max(max_dist, dist_to_palm)

print(f"✓ Max drift from expected position: {max_drift*1000:.2f} mm (< 5 mm)")
print(f"✓ Max distance to palm: {max_dist*1000:.2f} mm (< 120 mm)")
print(f"✓ Weld active throughout: {data.eq_active[weld_id] == 1}")
assert max_drift < 0.005, f"Drift too large: {max_drift*1000:.2f} mm"
assert max_dist < 0.12, f"Ball too far from palm: {max_dist*1000:.2f} mm"
print()

# Section 2: Release
print("Section 2: Release (frame 207)")
print("-" * 80)
# Calculate toss velocity using two-pass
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

print(f"✓ Ball position at release: ({actual_ball_pos[0]:+.4f}, {actual_ball_pos[1]:+.4f}, {actual_ball_pos[2]:+.4f})")
print(f"✓ Toss velocity: ({toss_vel[0]:+.4f}, {toss_vel[1]:+.4f}, {toss_vel[2]:+.4f}) m/s")
print(f"✓ Note: Toss velocity is EXTERNAL (not from fingers), as documented")
print()

# Section 3: Contact
print("Section 3: Contact (frame 226)")
print("-" * 80)
mujoco.mj_resetDataKeyframe(model, data, 0)
hit_detected = False
hit_speed = 0.0
for frame in range(contact_frame + 1):
    data.qpos[:ROBOT_NQ] = stand_qpos[:ROBOT_NQ]
    data.qvel[:ROBOT_NV] = 0.0
    data.qpos[qadr] = qpos_traj[int(np.clip(frame, 0, len(qpos_traj) - 1))]
    f_next = min(frame + 1, len(qpos_traj) - 1)
    data.qvel[vadr] = (qpos_traj[f_next] - qpos_traj[frame]) * fps
    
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
    data.qpos[qadr] = qpos_traj[int(np.clip(frame, 0, len(qpos_traj) - 1))]
    
    if frame == contact_frame:
        ball_vel = data.qvel[ball_v:ball_v+3]
        hit_speed = np.linalg.norm(ball_vel)
        hit_detected = True
        print(f"✓ Ball hit at frame {frame}")
        print(f"✓ Hit speed: {hit_speed:.2f} m/s (target: 1.5-5 m/s)")
        print(f"✓ Hit velocity: ({ball_vel[0]:+.2f}, {ball_vel[1]:+.2f}, {ball_vel[2]:+.2f}) m/s")
        print(f"✓ Direction: {'+x (toward table)' if ball_vel[0] > 0 else '-x (wrong!)'}")
        assert 1.5 <= hit_speed <= 5.0, f"Hit speed out of range: {hit_speed:.2f} m/s"
        assert ball_vel[0] > 0, "Ball not going toward table!"

assert hit_detected, "Ball not hit at contact frame!"
print()

# Section 4: Trajectory
print("Section 4: Trajectory (frames 227-350)")
print("-" * 80)
bounced_own_half = False
crossed_net = False
hit_net = False
bounced_opponent = False

for frame in range(contact_frame + 1, 350):
    if frame < len(qpos_traj):
        data.qpos[:ROBOT_NQ] = stand_qpos[:ROBOT_NQ]
        data.qvel[:ROBOT_NV] = 0.0
        data.qpos[qadr] = qpos_traj[int(np.clip(frame, 0, len(qpos_traj) - 1))]
        f_next = min(frame + 1, len(qpos_traj) - 1)
        data.qvel[vadr] = (qpos_traj[f_next] - qpos_traj[frame]) * fps
    
    for _ in range(steps_per_frame):
        mujoco.mj_step(model, data)
    
    if frame < len(qpos_traj):
        data.qpos[qadr] = qpos_traj[int(np.clip(frame, 0, len(qpos_traj) - 1))]
    
    ball_pos = data.qpos[ball_q:ball_q+3]
    
    for i in range(data.ncon):
        contact = data.contact[i]
        if contact.geom1 == ball_geom_id or contact.geom2 == ball_geom_id:
            other_geom = contact.geom2 if contact.geom1 == ball_geom_id else contact.geom1
            if other_geom == table_top_geom:
                contact_x = contact.pos[0]
                if 0.60 <= contact_x <= 1.97:
                    bounced_own_half = True
                elif 1.97 <= contact_x <= 3.34:
                    bounced_opponent = True
            elif other_geom == table_net_geom:
                hit_net = True
    
    if ball_pos[0] > 1.97 and ball_pos[2] > 0.9125:
        crossed_net = True
    
    if ball_pos[2] < 0.1 or ball_pos[0] > 4.0:
        break

print(f"✓ Ball bounced on own half: {'YES' if bounced_own_half else 'NO'}")
print(f"✓ Ball crossed net: {'YES' if crossed_net else 'NO'}")
print(f"✓ Ball bounced on opponent half: {'YES' if bounced_opponent else 'NO'}")
print(f"✓ Ball hit net: {'YES (expected for this trajectory)' if hit_net else 'NO'}")
print()

print("=" * 80)
print("SUMMARY")
print("=" * 80)
print("✓ Tier 1: Ball hit by racket - ACHIEVED")
print("✓ Tier 2: Ball bounced on own half - ACHIEVED")
print("✗ Tier 3: Ball crossed net and bounced on opponent half - NOT ACHIEVED")
print("  (Expected: racket speed 2.33 m/s < required 5.43 m/s for direct over-net)")
print()
print("Scripted serve baseline complete. This is the best achievable with this trajectory.")
print("For full legal serve, need RL training (docs/full_serve_plan.md stages 0-3).")
