#!/usr/bin/env python3
"""Dynamic intercept scripted strike.

Instead of static reachability, this script designs a swing trajectory that
intercepts the ball DURING ITS FALL. The racket meets the ball at t=t_contact,
not at t=0.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import mujoco
import numpy as np

SCENE = (
    pathlib.Path(__file__).resolve().parents[2]
    / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_scene.xml"
)

LEFT_ARM = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
]
RIGHT_ARM = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
FINGERS = [
    "L_thumb_roll_joint", "L_thumb_abad_joint", "L_thumb_mcp_joint",
    "L_index_abad_joint", "L_index_pip_joint", "L_middle_pip_joint",
    "L_ring_abad_joint", "L_ring_pip_joint",
    "L_pinky_abad_joint", "L_pinky_pip_joint",
]
BALANCE = [
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]

GRASP_OFFSET_LOCAL = np.array([0.042, -0.005, 0.055])

# Table geometry
TABLE_HEIGHT = 0.76
NET_TOP_Z = 0.9125
NET_CENTER_X = 1.97
TABLE_FAR_EDGE_X = 3.34

OUTPUT_DIR = pathlib.Path("/data/wdy/Projects/agibot_tennis_lab/artifacts/drop_serve/scripted")


def load_reference():
    spec = importlib.util.spec_from_file_location(
        "vertical_drop",
        pathlib.Path(__file__).resolve().parents[2]
        / "source/agibot_tennis_lab/agibot_tennis_lab/serve_data/vertical_drop.py",
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vertical_drop"] = mod
    spec.loader.exec_module(mod)
    ref, _ = mod.load_vertical_drop_reference()
    return ref


def get_joint_maps(model: mujoco.MjModel):
    act_map = {}
    jnt_map = {}
    for jname in LEFT_ARM + RIGHT_ARM + FINGERS + BALANCE:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{jname}_pos")
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if aid >= 0:
            act_map[jname] = aid
        if jid >= 0:
            jnt_map[jname] = model.jnt_qposadr[jid]
    return act_map, jnt_map


def simulate_ball_fall(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ball_initial_pos: np.ndarray,
    fall_duration: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate ball falling from initial position (no robot motion).
    
    Returns:
        times: array of timestamps
        positions: array of ball positions [N, 3]
        velocities: array of ball velocities [N, 3]
    """
    d = data
    scene = model
    
    ball_jid = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_JOINT, "toss_ball_free")
    bq = scene.jnt_qposadr[ball_jid]
    
    dt = scene.opt.timestep
    n_steps = int(fall_duration / dt)
    
    # Reset and set ball position
    mujoco.mj_resetDataKeyframe(scene, d, 0)
    d.qpos[bq:bq+3] = ball_initial_pos
    d.qpos[bq+3:bq+7] = [1, 0, 0, 0]
    d.qvel[scene.jnt_dofadr[ball_jid]:scene.jnt_dofadr[ball_jid]+6] = 0
    
    # Disable weld so ball falls freely
    weld_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_weld")
    d.eq_active[weld_id] = False
    
    mujoco.mj_forward(scene, d)
    
    times = []
    positions = []
    velocities = []
    
    for step in range(n_steps):
        times.append(d.time)
        positions.append(d.qpos[bq:bq+3].copy())
        velocities.append(d.qvel[scene.jnt_dofadr[ball_jid]:scene.jnt_dofadr[ball_jid]+3].copy())
        mujoco.mj_step(scene, d)
    
    return np.array(times), np.array(positions), np.array(velocities)


def design_intercept_swing(
    ball_positions: np.ndarray,
    ball_times: np.ndarray,
    contact_time_idx: int,
    swing_duration: float = 0.3,
) -> tuple[list[list[float]], list[float]]:
    """Design swing to intercept ball at a specific time.
    
    Args:
        ball_positions: ball trajectory positions
        ball_times: ball trajectory times
        contact_time_idx: index in ball trajectory where contact should occur
        swing_duration: how long the swing takes
    
    Returns:
        waypoints: list of right arm joint configurations
        times: list of waypoint times (relative to swing start)
    """
    # Ball position at contact
    contact_ball_pos = ball_positions[contact_time_idx]
    contact_time = ball_times[contact_time_idx]
    
    # Swing starts before contact
    swing_start_time = contact_time - swing_duration
    
    # Define waypoints: prep → approach → contact
    # For now, use a simple 3-waypoint trajectory
    # TODO: optimize these for velocity and orientation
    
    # Prep position: arm pulled back
    prep_joints = [-1.2, 0.0, 1.0, -0.3, 0.0, 0.0, 0.0]
    
    # Contact position: racket at ball position
    # This is approximate - need inverse kinematics
    # For now, use a heuristic based on ball position
    contact_joints = [
        -1.5,  # shoulder pitch: forward
        -0.2,  # shoulder roll: slightly inward
        1.5,   # shoulder yaw: rotated
        -0.3,  # elbow: bent
        0.0,   # wrist roll
        0.0,   # wrist pitch
        0.0,   # wrist yaw
    ]
    
    waypoints = [prep_joints, contact_joints]
    times = [0.0, swing_duration]
    
    return waypoints, times, swing_start_time


def main() -> int:
    print("=" * 60)
    print("Dynamic Intercept Scripted Strike")
    print("=" * 60)
    
    ref = load_reference()
    scene = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(scene)
    act_map, jnt_map = get_joint_maps(scene)
    
    print(f"\nScene: nq={scene.nq} dt={scene.opt.timestep*1e3:.3f}ms")
    
    # Step 1: Choose left arm pose for ball hold
    # Optimized to place ball at negative Y (right side) where right arm can reach
    left_arm_hold = [-0.7396, 0.1401, 1.4274, 0.4861, 0.0, 0.0, 0.5497]
    
    # Compute ball position from this pose
    mujoco.mj_resetDataKeyframe(scene, d, 0)
    for j, jname in enumerate(LEFT_ARM):
        if jname in jnt_map:
            d.qpos[jnt_map[jname]] = left_arm_hold[j]
            d.ctrl[act_map[jname]] = left_arm_hold[j]
    
    # Set fingers to grasp
    for j, jname in enumerate(FINGERS):
        if jname in jnt_map:
            d.qpos[jnt_map[jname]] = ref.commands_rad[0, j]
            d.ctrl[act_map[jname]] = ref.commands_rad[0, j]
    
    mujoco.mj_forward(scene, d)
    
    palm_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_BODY, "L_palm")
    palm_pos = d.xpos[palm_id]
    palm_mat = d.xmat[palm_id].reshape(3, 3)
    ball_initial_pos = palm_pos + palm_mat @ GRASP_OFFSET_LOCAL
    
    print(f"\nLeft arm hold pose: {left_arm_hold}")
    print(f"Palm position: [{palm_pos[0]:.4f}, {palm_pos[1]:.4f}, {palm_pos[2]:.4f}]")
    print(f"Ball initial position: [{ball_initial_pos[0]:.4f}, {ball_initial_pos[1]:.4f}, {ball_initial_pos[2]:.4f}]")
    
    # Step 2: Simulate ball fall
    print("\nSimulating ball fall...")
    fall_times, fall_positions, fall_velocities = simulate_ball_fall(
        scene, d, ball_initial_pos, fall_duration=0.5
    )
    
    print(f"  Fall duration: {fall_times[-1]:.3f}s")
    print(f"  Ball falls from z={fall_positions[0,2]:.3f}m to z={fall_positions[-1,2]:.3f}m")
    print(f"  Max velocity: {np.linalg.norm(fall_velocities, axis=1).max():.3f} m/s")
    
    # Step 3: Find intercept point
    # Choose a time when ball is at a reasonable height (e.g., 1.2m)
    target_z = 1.2
    below_target = np.where(fall_positions[:, 2] <= target_z)[0]
    if len(below_target) > 0:
        contact_idx = below_target[0]
        contact_time = fall_times[contact_idx]
        contact_pos = fall_positions[contact_idx]
        contact_vel = fall_velocities[contact_idx]
        
        print(f"\nIntercept point:")
        print(f"  Time: {contact_time:.3f}s")
        print(f"  Position: [{contact_pos[0]:.4f}, {contact_pos[1]:.4f}, {contact_pos[2]:.4f}]")
        print(f"  Velocity: [{contact_vel[0]:.4f}, {contact_vel[1]:.4f}, {contact_vel[2]:.4f}]")
    else:
        print(f"\nBall never reaches z={target_z}m, using midpoint")
        contact_idx = len(fall_times) // 2
        contact_time = fall_times[contact_idx]
        contact_pos = fall_positions[contact_idx]
        contact_vel = fall_velocities[contact_idx]
    
    # Step 4: Design swing trajectory
    swing_duration = 0.25  # Swing takes 0.25s
    swing_waypoints, swing_times, swing_start_time = design_intercept_swing(
        fall_positions, fall_times, contact_idx, swing_duration
    )
    
    print(f"\nSwing trajectory:")
    print(f"  Start time: {swing_start_time:.3f}s")
    print(f"  Duration: {swing_duration:.3f}s")
    print(f"  Waypoints: {len(swing_waypoints)}")
    
    # Step 5: Simulate full episode with swing
    print("\nSimulating full episode with swing...")
    # TODO: Implement full simulation with swing
    
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"  Ball initial: [{ball_initial_pos[0]:.3f}, {ball_initial_pos[1]:.3f}, {ball_initial_pos[2]:.3f}]")
    print(f"  Intercept at: [{contact_pos[0]:.3f}, {contact_pos[1]:.3f}, {contact_pos[2]:.3f}]")
    print(f"  Time to intercept: {contact_time:.3f}s")
    print(f"  Ball velocity at intercept: [{contact_vel[0]:.3f}, {contact_vel[1]:.3f}, {contact_vel[2]:.3f}]")
    
    # Save results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    results = {
        "left_arm_hold": left_arm_hold,
        "ball_initial_pos": ball_initial_pos.tolist(),
        "intercept_time": float(contact_time),
        "intercept_pos": contact_pos.tolist(),
        "intercept_vel": contact_vel.tolist(),
        "swing_duration": swing_duration,
        "swing_start_time": swing_start_time,
        "swing_waypoints": swing_waypoints,
        "swing_times": swing_times,
        "fall_trajectory": {
            "times": fall_times.tolist(),
            "positions": fall_positions.tolist(),
            "velocities": fall_velocities.tolist(),
        }
    }
    
    results_path = OUTPUT_DIR / "dynamic_intercept_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {results_path}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
