#!/usr/bin/env python3
"""Joint optimization of left and right arm configurations.

Optimizes both arms together to ensure the ball (from left palm) is reachable
by the right racket, with the full robot state considered.
"""

from __future__ import annotations

import json
import pathlib
import sys

import mujoco
import numpy as np
from scipy.optimize import minimize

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

GRASP_OFFSET_LOCAL = np.array([0.042, -0.005, 0.055])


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


def objective(x: np.ndarray, model: mujoco.MjModel, data: mujoco.MjData):
    """Minimize distance between ball (from left palm) and right racket."""
    d = data
    scene = model

    # Split x into left and right arm configs
    left_arm_vals = x[:7]
    right_arm_vals = x[7:14]

    # Reset to keyframe
    mujoco.mj_resetDataKeyframe(scene, d, 0)

    # Set left arm
    left_act_ids, left_jnt_ids = get_joint_ids(scene, LEFT_ARM)
    for i, jid in enumerate(left_jnt_ids):
        d.qpos[jid] = left_arm_vals[i]
    for i, aid in enumerate(left_act_ids):
        d.ctrl[aid] = left_arm_vals[i]

    # Set right arm
    right_act_ids, right_jnt_ids = get_joint_ids(scene, RIGHT_ARM)
    for i, jid in enumerate(right_jnt_ids):
        d.qpos[jid] = right_arm_vals[i]
    for i, aid in enumerate(right_act_ids):
        d.ctrl[aid] = right_arm_vals[i]

    # Forward kinematics
    mujoco.mj_forward(scene, d)

    # Compute ball position from left palm
    palm_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_BODY, "L_palm")
    palm_pos = d.xpos[palm_id]
    palm_mat = d.xmat[palm_id].reshape(3, 3)
    ball_pos = palm_pos + palm_mat @ GRASP_OFFSET_LOCAL

    # Get right racket position
    racket_site_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_SITE, "right_racket")
    racket_pos = d.site_xpos[racket_site_id]

    # Distance
    dist = np.linalg.norm(ball_pos - racket_pos)

    # Height penalty: want ball above 1.3m (net is 0.9125m, want clearance)
    height_penalty = max(0, 1.3 - ball_pos[2]) * 5.0

    # X penalty: want ball in front of robot (positive X)
    x_penalty = max(0, -ball_pos[0]) * 2.0

    # Y penalty: want ball on RIGHT side (negative Y) so right arm can reach
    y_penalty = max(0, ball_pos[1]) * 10.0  # Strong penalty for positive Y

    return dist + height_penalty + x_penalty + y_penalty


def main() -> int:
    print("=" * 60)
    print("Joint Left-Right Arm Optimization")
    print("=" * 60)

    scene = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(scene)

    # Get joint limits
    left_act_ids, left_jnt_ids = get_joint_ids(scene, LEFT_ARM)
    right_act_ids, right_jnt_ids = get_joint_ids(scene, RIGHT_ARM)

    left_ranges = np.array([scene.jnt_range[jid] for jid in left_jnt_ids])
    right_ranges = np.array([scene.jnt_range[jid] for jid in right_jnt_ids])

    bounds = np.vstack([left_ranges, right_ranges])

    print(f"\nGrasp offset (local): [{GRASP_OFFSET_LOCAL[0]:.3f}, {GRASP_OFFSET_LOCAL[1]:.3f}, {GRASP_OFFSET_LOCAL[2]:.3f}]")
    print(f"Optimization: 14 variables (7 left + 7 right arm joints)")

    # Initial guess: zero pose for both arms
    x0 = np.zeros(14)

    print("\nOptimizing...")
    result = minimize(
        objective,
        x0,
        args=(scene, d),
        method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter': 1000, 'ftol': 1e-8}
    )

    print(f"Optimization: {result.message}")
    print(f"Final cost: {result.fun:.4f}")

    # Extract optimal configuration
    optimal_left_arm = result.x[:7]
    optimal_right_arm = result.x[7:14]

    # Verify
    mujoco.mj_resetDataKeyframe(scene, d, 0)

    left_act_ids, left_jnt_ids = get_joint_ids(scene, LEFT_ARM)
    for i, jid in enumerate(left_jnt_ids):
        d.qpos[jid] = optimal_left_arm[i]
    for i, aid in enumerate(left_act_ids):
        d.ctrl[aid] = optimal_left_arm[i]

    right_act_ids, right_jnt_ids = get_joint_ids(scene, RIGHT_ARM)
    for i, jid in enumerate(right_jnt_ids):
        d.qpos[jid] = optimal_right_arm[i]
    for i, aid in enumerate(right_act_ids):
        d.ctrl[aid] = optimal_right_arm[i]

    mujoco.mj_forward(scene, d)

    palm_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_BODY, "L_palm")
    palm_pos = d.xpos[palm_id]
    palm_mat = d.xmat[palm_id].reshape(3, 3)
    ball_pos = palm_pos + palm_mat @ GRASP_OFFSET_LOCAL

    racket_site_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_SITE, "right_racket")
    racket_pos = d.site_xpos[racket_site_id]

    reach_dist = np.linalg.norm(ball_pos - racket_pos)

    print(f"\n" + "=" * 60)
    print("Optimal Configuration")
    print("=" * 60)

    print(f"\nLeft arm joints:")
    for i, jname in enumerate(LEFT_ARM):
        print(f"  {jname}: {optimal_left_arm[i]:.4f} rad ({np.degrees(optimal_left_arm[i]):.2f}°)")

    print(f"\nRight arm joints:")
    for i, jname in enumerate(RIGHT_ARM):
        print(f"  {jname}: {optimal_right_arm[i]:.4f} rad ({np.degrees(optimal_right_arm[i]):.2f}°)")

    print(f"\nPalm position:   [{palm_pos[0]:.4f}, {palm_pos[1]:.4f}, {palm_pos[2]:.4f}]")
    print(f"Ball position:   [{ball_pos[0]:.4f}, {ball_pos[1]:.4f}, {ball_pos[2]:.4f}]")
    print(f"Racket position: [{racket_pos[0]:.4f}, {racket_pos[1]:.4f}, {racket_pos[2]:.4f}]")
    print(f"Reach distance:  {reach_dist*1000:.2f} mm")

    # Check feasibility
    print(f"\nFeasibility check:")
    print(f"  Ball height > 1.3m: {'PASS' if ball_pos[2] > 1.3 else 'FAIL'} ({ball_pos[2]:.3f}m)")
    print(f"  Ball in front (X>0): {'PASS' if ball_pos[0] > 0 else 'FAIL'} ({ball_pos[0]:.3f}m)")
    print(f"  Reach < 150mm: {'PASS' if reach_dist < 0.150 else 'FAIL'} ({reach_dist*1000:.1f}mm)")

    # Save
    output = {
        "optimal_left_arm": optimal_left_arm.tolist(),
        "optimal_right_arm_intercept": optimal_right_arm.tolist(),
        "ball_pos": ball_pos.tolist(),
        "palm_pos": palm_pos.tolist(),
        "racket_pos": racket_pos.tolist(),
        "reach_distance_mm": float(reach_dist * 1000),
    }

    output_path = pathlib.Path("/data/wdy/Projects/agibot_tennis_lab/artifacts/drop_serve/scripted/joint_optimized_config.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nConfiguration saved to: {output_path}")

    return 0 if reach_dist < 0.150 else 1


if __name__ == "__main__":
    sys.exit(main())
