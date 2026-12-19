"""Verify the grasp-weld + release mechanism for the OmniHand toss scene.

    python scripts/assets/test_weld_grasp_release.py

The scene's ``<weld>`` equality locks the toss ball to L_palm at the Isaac Lab
grasp offset. This script confirms:

1. The ball tracks the palm with zero slip while the weld is active.
2. Toggling ``eq_active`` off releases the ball into free flight.
3. (Optional) Running the arm controllers during hold shows the weld survives
   PD-driven arm motion.

No Isaac Sim or training checkpoint needed.
"""

from __future__ import annotations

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
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]
FINGERS = [
    "L_thumb_roll_joint", "L_thumb_abad_joint", "L_thumb_mcp_joint",
    "L_index_abad_joint", "L_index_pip_joint", "L_middle_pip_joint",
    "L_ring_abad_joint", "L_ring_pip_joint", "L_pinky_abad_joint",
    "L_pinky_pip_joint",
]


def local_offset(data: mujoco.MjData, palm_id: int, ball_id: int) -> np.ndarray:
    return data.xmat[palm_id].reshape(3, 3).T @ (data.xpos[ball_id] - data.xpos[palm_id])


def main() -> int:
    scene = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(scene)

    weld_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_weld")
    if weld_id < 0:
        print("FAIL: grasp_weld not found in scene")
        return 1

    palm_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_BODY, "L_palm")
    ball_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_BODY, "toss_ball")
    bj = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_JOINT, "toss_ball_free")
    bq = scene.jnt_qposadr[bj]
    vel_sensor = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_SENSOR, "toss_ball_framelinvel")
    vel_sensor_adr = scene.sensor_adr[vel_sensor]

    print(f"scene: nq={scene.nq} neq={scene.neq} timestep={scene.opt.timestep*1e3:.2f} ms")
    print(f"weld id={weld_id}, palm id={palm_id}, ball id={ball_id}")

    # --- Test 1: static hold (no ctrl) ---
    print("\n== Test 1: weld holds ball at rest (no ctrl) ==")
    mujoco.mj_resetDataKeyframe(scene, d, 0)
    mujoco.mj_forward(scene, d)
    offset0 = local_offset(d, palm_id, ball_id)
    max_slip = 0.0
    for _ in range(int(1.0 / scene.opt.timestep)):
        mujoco.mj_step(scene, d)
        slip = np.linalg.norm(local_offset(d, palm_id, ball_id) - offset0)
        max_slip = max(max_slip, slip)
    ball_z = d.qpos[bq + 2]
    print(f"  1.0 s 最大局部偏移变化: {max_slip*1000:.3f} mm")
    print(f"  球最终世界位置: [{d.qpos[bq]:.4f}, {d.qpos[bq+1]:.4f}, {d.qpos[bq+2]:.4f}]")
    ok1 = max_slip < 0.001
    print(f"  {'PASS' if ok1 else 'FAIL'}")

    # --- Test 2: hold with PD ctrl ---
    print("\n== Test 2: weld holds ball with arm PD control ==")
    mujoco.mj_resetDataKeyframe(scene, d, 0)
    targets = {}
    for jname in LEFT_ARM + FINGERS:
        aid = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{jname}_pos")
        jid = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if aid >= 0 and jid >= 0:
            targets[aid] = d.qpos[scene.jnt_qposadr[jid]]
    for aid, val in targets.items():
        d.ctrl[aid] = val
    mujoco.mj_forward(scene, d)
    offset0 = local_offset(d, palm_id, ball_id)
    max_slip = 0.0
    for _ in range(int(0.5 / scene.opt.timestep)):
        mujoco.mj_step(scene, d)
        slip = np.linalg.norm(local_offset(d, palm_id, ball_id) - offset0)
        max_slip = max(max_slip, slip)
    print(f"  0.5 s 最大局部偏移变化: {max_slip*1000:.3f} mm")
    palm_z = d.xpos[palm_id][2]
    print(f"  掌心世界高度: {palm_z:.4f} m")
    ok2 = max_slip < 0.01
    print(f"  {'PASS' if ok2 else 'FAIL'}")

    # --- Test 3: release ---
    print("\n== Test 3: release (weld off → ball free fall) ==")
    mujoco.mj_resetDataKeyframe(scene, d, 0)
    mujoco.mj_forward(scene, d)
    pos_before = d.qpos[bq : bq + 3].copy()
    d.eq_active[weld_id] = False
    timestamps = [0.05, 0.1, 0.2, 0.3]
    print(f"  释放前球位置: [{pos_before[0]:.4f}, {pos_before[1]:.4f}, {pos_before[2]:.4f}]")
    print(f"  {'t(s)':>6s}  {'z(m)':>8s}  {'vz(m/s)':>8s}  {'下落距离(cm)':>12s}")
    for t_target in timestamps:
        while d.time < t_target:
            mujoco.mj_step(scene, d)
        z = d.qpos[bq + 2]
        vz = d.sensordata[vel_sensor_adr + 2]  # framelinvel z component
        drop = pos_before[2] - z
        print(f"  {t_target:6.2f}  {z:8.4f}  {vz:8.3f}  {drop*100:12.1f}")
    fall_dist = np.linalg.norm(d.qpos[bq : bq + 3] - pos_before)
    ok3 = fall_dist > 0.01
    print(f"  总位移: {fall_dist*100:.1f} cm  {'PASS' if ok3 else 'FAIL'}")
    d.eq_active[weld_id] = True

    # --- Summary ---
    all_ok = ok1 and ok2 and ok3
    print(f"\n{'='*40}")
    print(f"{'ALL PASS' if all_ok else 'SOME FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
