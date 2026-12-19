#!/usr/bin/env python3
"""Re-optimize left arm pose with proper ball-from-palm constraint.

The previous optimization placed the ball independently, but the weld constraint
means the ball position is determined by palm_pos + R @ grasp_offset. This script
finds the left arm configuration that places the palm (and thus the ball) within
the right arm's reachable workspace.
"""

from __future__ import annotations

import pathlib
import sys

import mujoco
import numpy as np
from scipy.optimize import minimize

SCENE = (
    pathlib.Path(__file__).resolve().parents[2]
    / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_scene.xml"
)

LEFT_ARM = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
]
RIGHT_ARM = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

GRASP_OFFSET_LOCAL = np.array([0.042, -0.005, 0.055])

# Target: right racket at a position where it can swing through the ball
# The racket should be slightly above and in front of the ball release point
# Must be on RIGHT SIDE (negative Y) where right arm can reach
TARGET_RACKET_POS = np.array([0.15, -0.20, 1.35])  # Right side, reachable by right arm


def get_joint_ids(model: mujoco.MjModel, joint_names: list[str]):
    act_ids = []
    jnt_ids = []
    for jname in joint_names:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{jname}_pos")
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if aid >= 0:
            act_ids.append(aid)
        if jid >= 0:
            jnt_ids.append(jid)
    return act_ids, jnt_ids


def compute_ball_from_palm(model: mujoco.MjModel, data: mujoco.MjData, left_arm_vals: np.ndarray):
    """Set left arm joints and compute ball position from palm + grasp offset."""
    d = data
    scene = model

    left_act_ids, left_jnt_ids = get_joint_ids(scene, LEFT_ARM)

    # Set left arm joints - use jnt_qposadr to get correct qpos addresses
    for i, jid in enumerate(left_jnt_ids):
        qpos_adr = scene.jnt_qposadr[jid]
        d.qpos[qpos_adr] = left_arm_vals[i]
    for i, aid in enumerate(left_act_ids):
        d.ctrl[aid] = left_arm_vals[i]

    mujoco.mj_forward(scene, d)

    palm_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_BODY, "L_palm")
    # MuJoCo position arrays are views into MjData.  Copy them before later
    # resets/forward passes, otherwise the saved diagnostic can silently
    # contain the final optimization state rather than this left-arm state.
    palm_pos = d.xpos[palm_id].copy()
    palm_mat = d.xmat[palm_id].reshape(3, 3)
    ball_pos = (palm_pos + palm_mat @ GRASP_OFFSET_LOCAL).copy()

    return ball_pos, palm_pos


def compute_racket_reach(model: mujoco.MjModel, data: mujoco.MjData, right_arm_vals: np.ndarray):
    """Set right arm joints and compute racket position."""
    d = data
    scene = model

    right_act_ids, right_jnt_ids = get_joint_ids(scene, RIGHT_ARM)

    # Set right arm joints - use jnt_qposadr to get correct qpos addresses
    for i, jid in enumerate(right_jnt_ids):
        qpos_adr = scene.jnt_qposadr[jid]
        d.qpos[qpos_adr] = right_arm_vals[i]
    for i, aid in enumerate(right_act_ids):
        d.ctrl[aid] = right_arm_vals[i]

    mujoco.mj_forward(scene, d)

    racket_site_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_SITE, "right_racket")
    racket_pos = d.site_xpos[racket_site_id].copy()

    return racket_pos


def objective(left_arm_vals: np.ndarray, model: mujoco.MjModel, data: mujoco.MjData):
    """Minimize distance between ball (from palm) and target racket position."""
    # Reset data
    mujoco.mj_resetDataKeyframe(model, data, 0)

    # Compute ball position from left arm
    ball_pos, palm_pos = compute_ball_from_palm(model, data, left_arm_vals)

    # Distance to target
    dist = np.linalg.norm(ball_pos - TARGET_RACKET_POS)

    # Penalty for palm too low (want ball above net height)
    height_penalty = max(0, 1.30 - ball_pos[2]) * 10.0

    return dist + height_penalty


def main() -> int:
    print("=" * 60)
    print("Re-optimization with Ball-from-Palm Constraint")
    print("=" * 60)

    scene = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(scene)

    # Get joint limits
    left_act_ids, left_jnt_ids = get_joint_ids(scene, LEFT_ARM)
    ranges = np.array([scene.jnt_range[jid] for jid in left_jnt_ids])
    # Avoid solutions sitting exactly on a hard joint stop.  This also makes
    # the saved pose robust to float32 rounding in the training config.
    joint_margin = 0.02
    ranges[:, 0] += joint_margin
    ranges[:, 1] -= joint_margin

    print(f"\nTarget racket pos: [{TARGET_RACKET_POS[0]:.3f}, {TARGET_RACKET_POS[1]:.3f}, {TARGET_RACKET_POS[2]:.3f}]")
    print(f"Grasp offset (local): [{GRASP_OFFSET_LOCAL[0]:.3f}, {GRASP_OFFSET_LOCAL[1]:.3f}, {GRASP_OFFSET_LOCAL[2]:.3f}]")

    # Initial guess: raised position
    x0 = np.array([0.5, 0.0, 0.0, -0.8, 0.0, 0.0, 0.0])

    print("\nOptimizing left arm configuration...")
    result = minimize(
        objective,
        x0,
        args=(scene, d),
        method='L-BFGS-B',
        bounds=ranges,
        options={'maxiter': 500, 'ftol': 1e-6}
    )

    print(f"Optimization: {result.message}")
    print(f"Final cost: {result.fun:.4f}")

    # Compute final positions
    mujoco.mj_resetDataKeyframe(scene, d, 0)
    optimal_left_arm = result.x
    ball_pos, palm_pos = compute_ball_from_palm(scene, d, optimal_left_arm)

    print(f"\nOptimal left arm joints:")
    for i, jname in enumerate(LEFT_ARM):
        print(f"  {jname}: {optimal_left_arm[i]:.4f} rad ({np.degrees(optimal_left_arm[i]):.2f}°)")

    print(f"\nPalm position: [{palm_pos[0]:.4f}, {palm_pos[1]:.4f}, {palm_pos[2]:.4f}]")
    print(f"Ball position (from palm): [{ball_pos[0]:.4f}, {ball_pos[1]:.4f}, {ball_pos[2]:.4f}]")
    print(f"Distance to target: {np.linalg.norm(ball_pos - TARGET_RACKET_POS)*1000:.1f} mm")

    # Now find optimal right arm configuration to reach the ball
    print("\n" + "=" * 60)
    print("Finding optimal right arm intercept configuration")
    print("=" * 60)

    def right_objective(right_arm_vals: np.ndarray):
        mujoco.mj_resetDataKeyframe(scene, d, 0)
        racket_pos = compute_racket_reach(scene, d, right_arm_vals)
        return np.linalg.norm(racket_pos - ball_pos)

    right_act_ids, right_jnt_ids = get_joint_ids(scene, RIGHT_ARM)
    right_ranges = np.array([scene.jnt_range[jid] for jid in right_jnt_ids])

    # Initial guess: arm forward
    right_x0 = np.array([-1.5, 0.0, 1.5, -0.3, 0.0, 0.0, 0.0])

    right_result = minimize(
        right_objective,
        right_x0,
        method='L-BFGS-B',
        bounds=right_ranges,
        options={'maxiter': 500, 'ftol': 1e-6}
    )

    print(f"Right arm optimization: {right_result.message}")
    print(f"Final distance: {right_result.fun*1000:.2f} mm")

    optimal_right_arm = right_result.x
    mujoco.mj_resetDataKeyframe(scene, d, 0)
    racket_pos = compute_racket_reach(scene, d, optimal_right_arm)

    print(f"\nOptimal right arm joints:")
    for i, jname in enumerate(RIGHT_ARM):
        print(f"  {jname}: {optimal_right_arm[i]:.4f} rad ({np.degrees(optimal_right_arm[i]):.2f}°)")

    print(f"\nRacket position: [{racket_pos[0]:.4f}, {racket_pos[1]:.4f}, {racket_pos[2]:.4f}]")
    print(f"Ball position:   [{ball_pos[0]:.4f}, {ball_pos[1]:.4f}, {ball_pos[2]:.4f}]")
    print(f"Reach distance:  {np.linalg.norm(ball_pos - racket_pos)*1000:.2f} mm")

    # Save results
    output = {
        "optimal_left_arm": optimal_left_arm.tolist(),
        "optimal_right_arm_intercept": optimal_right_arm.tolist(),
        "ball_pos_from_palm": ball_pos.tolist(),
        "palm_pos": palm_pos.tolist(),
        "racket_pos": racket_pos.tolist(),
        "reach_distance_mm": float(np.linalg.norm(ball_pos - racket_pos) * 1000),
        "target_racket_pos": TARGET_RACKET_POS.tolist(),
    }

    output_path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "artifacts/drop_serve/scripted/reoptimized_config_verified.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    import json
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nConfiguration saved to: {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
