#!/usr/bin/env python3
"""Check scripted strike reachability for the drop-serve task.

Finds the best left-arm/right-arm configuration for hitting a falling ball,
designs a swing trajectory, and verifies that the racket can reach the ball
with sufficient velocity to send it over the net.

Usage:
    python scripts/assets/check_drop_serve_scripted.py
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

# Best configuration found by workspace overlap search (1.61mm reach)
OPTIMAL_LEFT_ARM = [-0.3372, 1.4225, 1.3851, 0.3224, -2.4027, -0.6997, -0.6583]
OPTIMAL_RIGHT_ARM_INTERCEPT = [-1.8778, -0.5134, -1.5930, 0.2517, -2.6266, 1.2171, -0.2117]
OPTIMAL_BALL_POS = np.array([-0.1601, -0.5018, 1.4698])
OPTIMAL_RACKET_POS = np.array([-0.1605, -0.5029, 1.4687])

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


def design_swing_waypoints(
    intercept_joints: list[float],
    n_waypoints: int = 5,
    swing_duration: float = 0.3,
) -> tuple[list[list[float]], list[float]]:
    """Design swing waypoints from a prep position to the intercept.

    Returns:
        waypoints: list of n_waypoints joint configurations
        times: list of timestamps for each waypoint
    """
    # Start position: arm pulled back and slightly down
    start_joints = [
        intercept_joints[0] + 0.3,   # shoulder pitch more extended back
        intercept_joints[1],
        intercept_joints[2] - 0.3,   # shoulder yaw more to the right
        intercept_joints[3] - 0.2,   # elbow more bent
        intercept_joints[4],
        intercept_joints[5],
        intercept_joints[6],
    ]

    # Clip to joint ranges
    scene = mujoco.MjModel.from_xml_path(str(SCENE))
    ranges = np.array([
        scene.jnt_range[mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_JOINT, n)]
        for n in RIGHT_ARM
    ])
    for i in range(7):
        start_joints[i] = np.clip(start_joints[i], ranges[i, 0], ranges[i, 1])

    # Generate linear interpolation waypoints
    waypoints = []
    times = []
    for i in range(n_waypoints):
        frac = i / (n_waypoints - 1)
        wp = [s + frac * (e - s) for s, e in zip(start_joints, intercept_joints)]
        waypoints.append(wp)
        times.append(frac * swing_duration)

    return waypoints, times


def simulate_scripted_strike(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    act_map: dict,
    jnt_map: dict,
    left_arm_config: list[float],
    right_waypoints: list[list[float]],
    waypoint_times: list[float],
    finger_commands: np.ndarray,
    ball_initial_pos: np.ndarray,
) -> dict:
    """Simulate the full scripted strike episode.

    Returns dict with trajectory data and events.
    """
    d = data
    scene = model

    weld_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_weld")
    palm_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_BODY, "L_palm")
    ball_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_BODY, "toss_ball")
    ball_jid = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_JOINT, "toss_ball_free")
    bq = scene.jnt_qposadr[ball_jid]
    racket_site_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_SITE, "right_racket")

    dt = scene.opt.timestep
    control_dt = 0.02  # 50 Hz

    # Reset and set initial configuration
    mujoco.mj_resetDataKeyframe(scene, d, 0)

    # Set left arm
    for j, jname in enumerate(LEFT_ARM):
        if jname in jnt_map:
            d.qpos[jnt_map[jname]] = left_arm_config[j]
            d.ctrl[act_map[jname]] = left_arm_config[j]

    # Set fingers to grasp
    for j, jname in enumerate(FINGERS):
        if jname in jnt_map:
            d.qpos[jnt_map[jname]] = finger_commands[0, j]
            d.ctrl[act_map[jname]] = finger_commands[0, j]

    # Set balance to zero
    for jname in BALANCE:
        if jname in act_map:
            d.ctrl[act_map[jname]] = 0.0

    # Set right arm to start position BEFORE computing ball (affects robot posture)
    for j, jname in enumerate(RIGHT_ARM):
        if jname in jnt_map:
            d.qpos[jnt_map[jname]] = right_waypoints[0][j]
            d.ctrl[act_map[jname]] = right_waypoints[0][j]

    # Compute ball position from palm + grasp offset (like Stage B)
    mujoco.mj_forward(scene, d)
    grasp_offset_local = np.array([0.042, -0.005, 0.055])
    palm_pos = d.xpos[palm_id]
    palm_mat = d.xmat[palm_id].reshape(3, 3)
    ball_computed_pos = palm_pos + palm_mat @ grasp_offset_local

    # Set ball position
    d.qpos[bq:bq+3] = ball_computed_pos
    d.qpos[bq+3:bq+7] = [1, 0, 0, 0]

    mujoco.mj_forward(scene, d)

    # Record actual ball position
    ball_actual_pos = d.qpos[bq:bq+3].copy()
    print(f"Computed ball pos: [{ball_actual_pos[0]:.4f}, {ball_actual_pos[1]:.4f}, {ball_actual_pos[2]:.4f}]")
    print(f"Palm pos: [{palm_pos[0]:.4f}, {palm_pos[1]:.4f}, {palm_pos[2]:.4f}]")

    # Recording
    max_steps = int(5.0 / dt) + 1
    rec = {
        "time": [],
        "ball_pos": [],
        "ball_vel": [],
        "racket_pos": [],
        "racket_vel": [],
        "palm_pos": [],
        "weld_active": [],
    }

    ref_detachment = 3.359  # from reference data
    weld_disabled = False
    racket_contact_detected = False
    contact_time = None
    ball_pos_at_contact = None
    ball_vel_at_contact = None
    racket_vel_at_contact = None

    for step in range(max_steps):
        t = d.time

        # Update finger commands
        cmd_idx = min(int(t / control_dt), len(finger_commands) - 1)
        for j, jname in enumerate(FINGERS):
            if jname in act_map:
                d.ctrl[act_map[jname]] = finger_commands[cmd_idx, j]

        # Update right arm from waypoints
        wp_idx = 0
        for i, wt in enumerate(waypoint_times):
            if t >= wt:
                wp_idx = i
        if wp_idx < len(right_waypoints):
            for j, jname in enumerate(RIGHT_ARM):
                if jname in act_map:
                    d.ctrl[act_map[jname]] = right_waypoints[wp_idx][j]

        # Disable weld at reference detachment time
        if not weld_disabled and t >= ref_detachment:
            d.eq_active[weld_id] = False
            weld_disabled = True

        # Record state
        rec["time"].append(t)
        rec["ball_pos"].append(d.qpos[bq:bq+3].copy())
        rec["ball_vel"].append(d.qvel[scene.jnt_dofadr[ball_jid]:scene.jnt_dofadr[ball_jid]+3].copy())
        rec["racket_pos"].append(d.site_xpos[racket_site_id].copy())

        # Compute racket velocity from body velocity
        racket_body_id = scene.site_bodyid[racket_site_id]
        rec["racket_vel"].append(d.cvel[6*racket_body_id:6*racket_body_id+3].copy())
        rec["palm_pos"].append(d.xpos[palm_id].copy())
        rec["weld_active"].append(bool(d.eq_active[weld_id]))

        # Check for racket-ball contact
        if not racket_contact_detected and weld_disabled:
            ball_p = d.qpos[bq:bq+3]
            racket_p = d.site_xpos[racket_site_id]
            dist = np.linalg.norm(ball_p - racket_p)
            if dist < 0.06:  # 6cm contact threshold
                racket_contact_detected = True
                contact_time = t
                ball_pos_at_contact = ball_p.copy()
                ball_vel_at_contact = rec["ball_vel"][-1].copy()
                racket_vel_at_contact = rec["racket_vel"][-1].copy()

        # Check termination conditions
        ball_z = d.qpos[bq + 2]
        if ball_z < 0.01:  # Ball hit floor
            break
        if d.time > 4.5:  # Max simulation time
            break

        mujoco.mj_step(scene, d)

    # Convert to numpy arrays
    for k in rec:
        rec[k] = np.array(rec[k])

    # Compute results
    result = {
        "contact_detected": racket_contact_detected,
        "contact_time": contact_time,
        "ball_pos_at_contact": ball_pos_at_contact,
        "ball_vel_at_contact": ball_vel_at_contact,
        "racket_vel_at_contact": racket_vel_at_contact,
        "ball_final_pos": rec["ball_pos"][-1] if len(rec["ball_pos"]) > 0 else None,
        "ball_final_vel": rec["ball_vel"][-1] if len(rec["ball_vel"]) > 0 else None,
        "max_ball_height": float(np.max(rec["ball_pos"][:, 2])) if len(rec["ball_pos"]) > 0 else 0,
        "min_ball_height": float(np.min(rec["ball_pos"][:, 2])) if len(rec["ball_pos"]) > 0 else 0,
    }

    # Check if ball crossed net
    if racket_contact_detected:
        ball_x = rec["ball_pos"][:, 0]
        ball_z = rec["ball_pos"][:, 2]
        contact_idx = np.argmin(np.abs(rec["time"] - contact_time))
        after_contact_x = ball_x[contact_idx:]
        after_contact_z = ball_z[contact_idx:]
        crossed_net = np.any(after_contact_x > NET_CENTER_X)
        max_height_after = float(np.max(after_contact_z)) if len(after_contact_z) > 0 else 0
        result["crossed_net"] = bool(crossed_net)
        result["max_height_after_contact"] = max_height_after
    else:
        result["crossed_net"] = False
        result["max_height_after_contact"] = 0

    return result, rec


def main() -> int:
    print("=" * 60)
    print("Scripted Strike Reachability Check")
    print("=" * 60)

    ref = load_reference()
    scene = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(scene)
    act_map, jnt_map = get_joint_maps(scene)

    print(f"\nScene: nq={scene.nq} dt={scene.opt.timestep*1e3:.3f}ms")
    print(f"Optimal ball pos: [{OPTIMAL_BALL_POS[0]:.4f}, {OPTIMAL_BALL_POS[1]:.4f}, {OPTIMAL_BALL_POS[2]:.4f}]")
    print(f"Optimal racket pos: [{OPTIMAL_RACKET_POS[0]:.4f}, {OPTIMAL_RACKET_POS[1]:.4f}, {OPTIMAL_RACKET_POS[2]:.4f}]")
    print(f"Reach distance: {np.linalg.norm(OPTIMAL_BALL_POS - OPTIMAL_RACKET_POS)*1000:.1f} mm")

    # Design swing
    swing_waypoints, swing_times = design_swing_waypoints(
        OPTIMAL_RIGHT_ARM_INTERCEPT,
        n_waypoints=5,
        swing_duration=0.3,
    )
    print(f"\nSwing: {len(swing_waypoints)} waypoints over {swing_times[-1]:.2f}s")

    # Run simulation
    print("\nSimulating scripted strike...")
    result, rec = simulate_scripted_strike(
        scene, d, act_map, jnt_map,
        left_arm_config=OPTIMAL_LEFT_ARM,
        right_waypoints=swing_waypoints,
        waypoint_times=swing_times,
        finger_commands=ref.commands_rad,
        ball_initial_pos=OPTIMAL_BALL_POS,
    )

    # Print results
    print(f"\n{'=' * 60}")
    print("Results")
    print(f"{'=' * 60}")
    print(f"  Contact detected: {result['contact_detected']}")
    if result['contact_detected']:
        print(f"  Contact time: {result['contact_time']:.4f}s")
        print(f"  Ball pos at contact: [{result['ball_pos_at_contact'][0]:.4f}, {result['ball_pos_at_contact'][1]:.4f}, {result['ball_pos_at_contact'][2]:.4f}]")
        print(f"  Ball vel at contact: [{result['ball_vel_at_contact'][0]:.4f}, {result['ball_vel_at_contact'][1]:.4f}, {result['ball_vel_at_contact'][2]:.4f}]")
        print(f"  Racket vel at contact: [{result['racket_vel_at_contact'][0]:.4f}, {result['racket_vel_at_contact'][1]:.4f}, {result['racket_vel_at_contact'][2]:.4f}]")
        print(f"  Crossed net: {result['crossed_net']}")
        print(f"  Max height after contact: {result['max_height_after_contact']:.4f}m")
    print(f"  Ball final pos: {result['ball_final_pos']}")
    print(f"  Ball final vel: {result['ball_final_vel']}")

    # Save results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save trajectory
    traj_path = OUTPUT_DIR / "scripted_strike_trajectory.npz"
    np.savez(traj_path, **{k: v for k, v in rec.items()})
    print(f"\nTrajectory saved to: {traj_path}")

    # Save metrics
    metrics = {
        "optimal_left_arm": OPTIMAL_LEFT_ARM,
        "optimal_right_arm_intercept": OPTIMAL_RIGHT_ARM_INTERCEPT,
        "optimal_ball_pos": OPTIMAL_BALL_POS.tolist(),
        "optimal_racket_pos": OPTIMAL_RACKET_POS.tolist(),
        "reach_distance_mm": float(np.linalg.norm(OPTIMAL_BALL_POS - OPTIMAL_RACKET_POS) * 1000),
        "swing_waypoints": swing_waypoints,
        "swing_times": swing_times,
        "result": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in result.items()},
    }
    metrics_path = OUTPUT_DIR / "scripted_strike_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"Metrics saved to: {metrics_path}")

    # Summary
    print(f"\n{'=' * 60}")
    print("Summary")
    print(f"{'=' * 60}")
    if result['contact_detected']:
        print(f"  Contact: PASS (t={result['contact_time']:.3f}s)")
        if result['crossed_net']:
            print(f"  Net crossing: PASS")
        else:
            print(f"  Net crossing: FAIL (max height={result['max_height_after_contact']:.3f}m, need>{NET_TOP_Z:.3f}m)")
    else:
        print(f"  Contact: FAIL (racket never reached ball)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
