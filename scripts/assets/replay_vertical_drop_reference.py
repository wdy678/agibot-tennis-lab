#!/usr/bin/env python3
"""Replay vertical drop reference in MuJoCo scene.

Loads finger commands from the reference ZIP, applies them at 50 Hz to the
OmniHand scene, releases the ball by disabling the weld constraint, and
records the ball trajectory for comparison with the reference.

Usage:
    python scripts/assets/replay_vertical_drop_reference.py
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

FINGERS = [
    "L_thumb_roll_joint", "L_thumb_abad_joint", "L_thumb_mcp_joint",
    "L_index_abad_joint", "L_index_pip_joint", "L_middle_pip_joint",
    "L_ring_abad_joint", "L_ring_pip_joint",
    "L_pinky_abad_joint", "L_pinky_pip_joint",
]

LEFT_ARM = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
]

BALANCE = [
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]

DATA_DIR = pathlib.Path("/data/wdy/Projects/agibot_tennis_lab/data/serve_reference/vertical_drop/extracted")
OUTPUT_DIR = pathlib.Path("/data/wdy/Projects/agibot_tennis_lab/artifacts/drop_serve/audit")


def load_reference():
    """Load the vertical drop reference data."""
    spec = importlib.util.spec_from_file_location(
        "vertical_drop",
        pathlib.Path(__file__).resolve().parents[2]
        / "source/agibot_tennis_lab/agibot_tennis_lab/serve_data/vertical_drop.py",
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vertical_drop"] = mod
    spec.loader.exec_module(mod)
    ref, _ = mod.load_vertical_drop_reference(load_ball_trajectory=True)
    return ref


def get_actuator_map(model: mujoco.MjModel) -> dict[str, int]:
    """Map joint names to actuator indices."""
    mapping = {}
    for jname in FINGERS + LEFT_ARM + BALANCE:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{jname}_pos")
        if aid >= 0:
            mapping[jname] = aid
    return mapping


def get_joint_qpos_map(model: mujoco.MjModel) -> dict[str, int]:
    """Map joint names to qpos addresses."""
    mapping = {}
    for jname in FINGERS + LEFT_ARM + BALANCE:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            mapping[jname] = model.jnt_qposadr[jid]
    return mapping


def local_offset(data: mujoco.MjData, palm_id: int, ball_id: int) -> np.ndarray:
    """Ball position in palm local frame."""
    return data.xmat[palm_id].reshape(3, 3).T @ (data.xpos[ball_id] - data.xpos[palm_id])


def detect_release_events(
    ball_z: np.ndarray,
    ball_times: np.ndarray,
    initial_z: float,
    hand_contacts: np.ndarray | None = None,
) -> dict:
    """Detect key release events from ball trajectory."""
    events = {}

    # Detachment: when ball starts falling (z decreasing significantly)
    dz = np.diff(ball_z)
    # Find first sustained downward movement
    falling_threshold = -0.001  # 1 mm per step
    for i in range(len(dz)):
        if dz[i] < falling_threshold:
            events["detachment_time_s"] = float(ball_times[i])
            events["detachment_z_m"] = float(ball_z[i])
            break

    # 20cm drop point
    target_z = initial_z - 0.20
    for i in range(len(ball_z)):
        if ball_z[i] <= target_z:
            events["drop_20cm_time_s"] = float(ball_times[i])
            events["drop_20cm_xy"] = [float(ball_z[i]), 0]  # placeholder
            break

    return events


def main() -> int:
    print("=" * 60)
    print("Vertical Drop Reference Replay")
    print("=" * 60)

    ref = load_reference()
    print(f"\nReference: {ref.num_frames} frames, {ref.duration_s:.2f}s, {ref.actual_hz:.1f} Hz")

    scene = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(scene)

    weld_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_weld")
    palm_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_BODY, "L_palm")
    ball_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_BODY, "toss_ball")
    ball_jid = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_JOINT, "toss_ball_free")
    ball_qadr = scene.jnt_qposadr[ball_jid]

    act_map = get_actuator_map(scene)
    jnt_map = get_joint_qpos_map(scene)

    dt = scene.opt.timestep
    control_dt = 1.0 / 50.0  # 50 Hz command rate
    steps_per_command = max(1, int(round(control_dt / dt)))

    print(f"Scene: nq={scene.nq} neq={scene.neq} dt={dt*1e3:.3f} ms")
    print(f"Control: 50 Hz, {steps_per_command} physics steps per command")
    print(f"Weld id={weld_id}, Palm id={palm_id}, Ball id={ball_id}")

    # Reset to stand keyframe - use keyframe's native arm pose (all ctrl=0)
    # This gives a stable arm position even if it doesn't match reference height
    mujoco.mj_resetDataKeyframe(scene, d, 0)

    # Set finger joints to initial grasp configuration
    for j, jname in enumerate(FINGERS):
        if jname in jnt_map:
            d.qpos[jnt_map[jname]] = ref.commands_rad[0, j]

    # Compute forward kinematics to get palm position
    mujoco.mj_forward(scene, d)

    # Set ball position to match palm + grasp offset
    grasp_offset_local = np.array([0.042, -0.005, 0.055])
    palm_pos = d.xpos[palm_id].copy()
    palm_mat = d.xmat[palm_id].reshape(3, 3).copy()
    ball_target_pos = palm_pos + palm_mat @ grasp_offset_local
    d.qpos[ball_qadr:ball_qadr + 3] = ball_target_pos
    d.qpos[ball_qadr + 3:ball_qadr + 7] = [1, 0, 0, 0]  # quaternion identity

    # Re-compute forward kinematics with ball in place
    mujoco.mj_forward(scene, d)

    # Now record initial state
    initial_ball_pos = d.qpos[ball_qadr:ball_qadr + 3].copy()
    initial_offset = local_offset(d, palm_id, ball_id)
    print(f"\nInitial ball position: [{initial_ball_pos[0]:.4f}, {initial_ball_pos[1]:.4f}, {initial_ball_pos[2]:.4f}]")
    print(f"Initial palm position: [{d.xpos[palm_id][0]:.4f}, {d.xpos[palm_id][1]:.4f}, {d.xpos[palm_id][2]:.4f}]")
    print(f"Reference ball position: [0.3460, -0.0182, 1.5505] (different arm pose)")

    # Set ctrl for all joints to keyframe values (all zeros for arms/balance)
    for jname in LEFT_ARM + BALANCE:
        if jname in act_map:
            d.ctrl[act_map[jname]] = 0.0

    for j, jname in enumerate(FINGERS):
        if jname in act_map:
            d.ctrl[act_map[jname]] = ref.commands_rad[0, j]

    # No raised_left_arm dict needed - using keyframe pose
    raised_left_arm = {}

    # Simulation parameters
    total_time = ref.duration_s + 1.0  # simulate 1s past the command end
    total_steps = int(total_time / dt)

    # Recording arrays
    max_records = total_steps + 1
    rec_time = np.zeros(max_records)
    rec_ball_pos = np.zeros((max_records, 3))
    rec_ball_vel = np.zeros((max_records, 3))
    rec_palm_pos = np.zeros((max_records, 3))
    rec_local_offset = np.zeros((max_records, 3))
    rec_weld_active = np.zeros(max_records, dtype=bool)
    rec_hand_contacts = np.zeros(max_records, dtype=int)
    rec_cmd_idx = np.zeros(max_records, dtype=int)

    # Metrics
    max_slip_during_hold = 0.0
    weld_disabled = False
    detachment_time = None
    detach_z = None

    print(f"\nSimulating {total_time:.2f}s ({total_steps} steps)...")

    rec_idx = 0
    for step in range(total_steps):
        t = d.time

        # Get current command index (50 Hz)
        cmd_idx = min(int(t / control_dt), ref.num_frames - 1)

        # Apply finger commands (zero-order hold)
        for j, jname in enumerate(FINGERS):
            if jname in act_map:
                d.ctrl[act_map[jname]] = ref.commands_rad[cmd_idx, j]

        # Keep left arm and balance at zero ctrl (keyframe pose)
        for jname in LEFT_ARM + BALANCE:
            if jname in act_map:
                d.ctrl[act_map[jname]] = 0.0

        # Check if we should disable weld
        # Use reference detachment time as the trigger
        ref_metrics = ref.get_optimized_metrics()
        ref_detachment_time = ref_metrics.get("detachment_s", 3.359)

        if not weld_disabled and t >= ref_detachment_time:
            d.eq_active[weld_id] = False
            weld_disabled = True
            detachment_time = t
            detach_z = d.qpos[ball_qadr + 2]
            print(f"  Weld disabled at t={t:.4f}s (ref detachment={ref_detachment_time:.3f}s), ball_z={detach_z:.4f}m")

        # Step physics
        mujoco.mj_step(scene, d)

        # Record state
        rec_time[rec_idx] = t
        rec_ball_pos[rec_idx] = d.qpos[ball_qadr:ball_qadr + 3]
        rec_ball_vel[rec_idx] = d.qvel[scene.jnt_dofadr[ball_jid]:scene.jnt_dofadr[ball_jid] + 3]
        rec_palm_pos[rec_idx] = d.xpos[palm_id]
        rec_local_offset[rec_idx] = local_offset(d, palm_id, ball_id)
        rec_weld_active[rec_idx] = d.eq_active[weld_id]
        rec_cmd_idx[rec_idx] = cmd_idx

        # Track slip during hold
        if not weld_disabled:
            slip = np.linalg.norm(rec_local_offset[rec_idx] - initial_offset)
            max_slip_during_hold = max(max_slip_during_hold, slip)

        # Count hand contacts
        n_hand = 0
        for ci in range(d.ncon):
            c = d.contact[ci]
            g1_name = mujoco.mj_id2name(scene, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
            g2_name = mujoco.mj_id2name(scene, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
            if "ball" in g1_name.lower() or "ball" in g2_name.lower():
                if "palm" in g1_name.lower() or "palm" in g2_name.lower() or \
                   "thumb" in g1_name.lower() or "thumb" in g2_name.lower() or \
                   "finger" in g1_name.lower() or "finger" in g2_name.lower():
                    n_hand += 1
        rec_hand_contacts[rec_idx] = n_hand

        rec_idx += 1

    # Trim recordings
    rec_time = rec_time[:rec_idx]
    rec_ball_pos = rec_ball_pos[:rec_idx]
    rec_ball_vel = rec_ball_vel[:rec_idx]
    rec_palm_pos = rec_palm_pos[:rec_idx]
    rec_local_offset = rec_local_offset[:rec_idx]
    rec_weld_active = rec_weld_active[:rec_idx]
    rec_hand_contacts = rec_hand_contacts[:rec_idx]
    rec_cmd_idx = rec_cmd_idx[:rec_idx]

    # Compute metrics
    print(f"\n{'=' * 60}")
    print("Results")
    print(f"{'=' * 60}")

    # Hold phase metrics
    print(f"\n--- Hold Phase ---")
    print(f"  Max slip during hold: {max_slip_during_hold * 1000:.3f} mm")
    hold_ok = max_slip_during_hold < 0.005  # 5mm threshold
    print(f"  Hold stable (< 5mm): {'PASS' if hold_ok else 'FAIL'}")

    # Release metrics
    print(f"\n--- Release Phase ---")
    print(f"  Weld disabled at: {detachment_time:.4f}s" if detachment_time else "  Weld never disabled!")

    if detachment_time is not None:
        # Find ball position at 20cm drop FROM DETACHMENT POINT
        det_z = detach_z
        target_z = det_z - 0.20
        drop_20cm_idx = None
        for i in range(len(rec_time)):
            if rec_time[i] >= detachment_time and rec_ball_pos[i, 2] <= target_z:
                drop_20cm_idx = i
                break

        if drop_20cm_idx is not None:
            # Lateral error = distance from detachment xy to 20cm-drop xy
            det_xy = rec_ball_pos[np.argmin(np.abs(rec_time - detachment_time)), :2]
            drop_xy = rec_ball_pos[drop_20cm_idx, :2]
            lateral_error_20cm = np.linalg.norm(drop_xy - det_xy)
            print(f"  20cm drop reached at t={rec_time[drop_20cm_idx]:.4f}s")
            print(f"  Ball at detachment: [{det_xy[0]:.4f}, {det_xy[1]:.4f}]")
            print(f"  Ball at 20cm drop:  [{drop_xy[0]:.4f}, {drop_xy[1]:.4f}]")
            print(f"  Lateral error (from detachment): {lateral_error_20cm * 1000:.3f} mm")

            # Compare with reference
            ref_metrics = ref.get_optimized_metrics()
            ref_lat_err = ref_metrics.get("lateral_error_20cm_mm", None)
            if ref_lat_err is not None:
                print(f"  Reference lateral error: {ref_lat_err:.3f} mm")
                print(f"  Difference: {abs(lateral_error_20cm * 1000 - ref_lat_err):.3f} mm")
        else:
            print(f"  Ball did not drop 20cm (final z={rec_ball_pos[-1, 2]:.4f}m)")
            lateral_error_20cm = None

        # Check hand recontact
        recontact = False
        for i in range(len(rec_time)):
            if rec_time[i] > detachment_time and rec_hand_contacts[i] > 0:
                recontact = True
                print(f"  Hand recontact at t={rec_time[i]:.4f}s!")
                break
        if not recontact:
            print(f"  No hand recontact after release: PASS")

        # Lateral velocity at detachment
        det_idx = np.argmin(np.abs(rec_time - detachment_time))
        lat_vel = np.sqrt(rec_ball_vel[det_idx, 0] ** 2 + rec_ball_vel[det_idx, 1] ** 2)
        print(f"  Lateral velocity at detachment: {lat_vel:.4f} m/s")

    # Final state
    print(f"\n--- Final State ---")
    print(f"  Ball position: [{rec_ball_pos[-1, 0]:.4f}, {rec_ball_pos[-1, 1]:.4f}, {rec_ball_pos[-1, 2]:.4f}]")
    print(f"  Ball velocity: [{rec_ball_vel[-1, 0]:.4f}, {rec_ball_vel[-1, 1]:.4f}, {rec_ball_vel[-1, 2]:.4f}]")
    print(f"  Total drop: {(initial_ball_pos[2] - rec_ball_pos[-1, 2]) * 100:.1f} cm")

    # Save trajectory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    traj_path = OUTPUT_DIR / "replay_ball_trajectory.csv"
    header = "t_s,ball_x,ball_y,ball_z,vel_x,vel_y,vel_z,palm_x,palm_y,palm_z,offset_x,offset_y,offset_z,weld_active,hand_contacts,cmd_idx"
    data_out = np.column_stack([
        rec_time, rec_ball_pos, rec_ball_vel, rec_palm_pos,
        rec_local_offset, rec_weld_active.astype(float),
        rec_hand_contacts.astype(float), rec_cmd_idx.astype(float),
    ])
    np.savetxt(traj_path, data_out, delimiter=",", header=header, comments="")
    print(f"\nTrajectory saved to: {traj_path}")

    # Save metrics
    metrics = {
        "hold_max_slip_mm": float(max_slip_during_hold * 1000),
        "hold_ok": bool(hold_ok),
        "detachment_time_s": float(detachment_time) if detachment_time else None,
        "detachment_z_m": float(detach_z) if detach_z else None,
        "lateral_velocity_at_detachment_m_s": float(lat_vel) if detachment_time else None,
        "lateral_error_20cm_mm": float(lateral_error_20cm * 1000) if lateral_error_20cm is not None else None,
        "hand_recontact_after_release": bool(recontact) if detachment_time else None,
        "total_drop_cm": float((initial_ball_pos[2] - rec_ball_pos[-1, 2]) * 100),
        "reference_metrics": ref.get_optimized_metrics(),
        "physics_dt_s": float(dt),
        "command_hz": 50,
    }
    metrics_path = OUTPUT_DIR / "replay_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to: {metrics_path}")

    # Summary
    print(f"\n{'=' * 60}")
    print("Summary")
    print(f"{'=' * 60}")
    all_pass = hold_ok
    if detachment_time and lateral_error_20cm is not None:
        all_pass = all_pass and lateral_error_20cm < 0.005  # < 5mm
        all_pass = all_pass and not recontact
    print(f"  Hold stable (< 5mm slip): {'PASS' if hold_ok else 'FAIL'} ({max_slip_during_hold*1000:.3f} mm)")
    if lateral_error_20cm is not None:
        print(f"  Lateral error < 5mm (from detachment): {'PASS' if lateral_error_20cm < 0.005 else 'FAIL'} ({lateral_error_20cm*1000:.3f} mm)")
    if detachment_time:
        print(f"  No recontact: {'PASS' if not recontact else 'FAIL'}")
    print(f"\n  Overall: {'ALL PASS' if all_pass else 'SOME CHECKS FAILED'}")

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
