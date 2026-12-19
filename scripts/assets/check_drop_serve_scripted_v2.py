#!/usr/bin/env python3
"""Physical scripted baseline for the dedicated drop-serve scene.

This is a diagnostic, not a learned policy.  It deliberately keeps the
racket away from the held ball, disables the grasp weld at the configured
release time, and then drives an IK-generated three-point swing through the
predicted free-fall path.  A strike is counted only when MuJoCo reports a
penetrating contact between the ball geom and the racket-face geom.

Run from the repository root with the project MuJoCo environment, for example:
    python scripts/assets/check_drop_serve_scripted_v2.py
"""

from __future__ import annotations

import json
import argparse
import pathlib

import mujoco
import numpy as np
from scipy.optimize import minimize


ROOT = pathlib.Path(__file__).resolve().parents[2]
SCENE = ROOT / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_scene.xml"
VERIFIED_CONFIG = ROOT / "artifacts/drop_serve/scripted/reoptimized_config_verified.json"
OUTPUT_DIR = ROOT / "artifacts/drop_serve/scripted"

LEFT_ARM = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint",
]
RIGHT_ARM = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
FINGERS = [
    "L_thumb_roll_joint", "L_thumb_abad_joint", "L_thumb_mcp_joint",
    "L_index_abad_joint", "L_index_pip_joint", "L_middle_pip_joint",
    "L_ring_abad_joint", "L_ring_pip_joint", "L_pinky_abad_joint",
    "L_pinky_pip_joint",
]

RELEASE_TIME = 0.65
CONTROL_DT = 0.02
GRAVITY = 9.81
BALL_RADIUS = 0.02
NET_X = 1.97
NET_TOP_Z = 0.9125
NET_WIDTH = 1.83


def ids(model: mujoco.MjModel, names: list[str], kind: mujoco.mjtObj):
    """Return qpos addresses or actuator ids for named scalar joints."""
    out = []
    for name in names:
        ident = mujoco.mj_name2id(model, kind, name)
        if ident < 0:
            raise RuntimeError(f"Missing {kind} named {name!r}")
        if kind == mujoco.mjtObj.mjOBJ_JOINT:
            out.append(int(model.jnt_qposadr[ident]))
        else:
            out.append(int(ident))
    return np.asarray(out, dtype=np.int64)


def solve_site_target(model: mujoco.MjModel, data: mujoco.MjData,
                      qpos_addrs: np.ndarray, site_id: int,
                      seed: np.ndarray, target: np.ndarray,
                      desired_normal: np.ndarray | None = None) -> np.ndarray:
    """Find a bounded right-arm pose for a Cartesian racket-site target."""
    joint_ids = np.asarray([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in RIGHT_ARM
    ])
    bounds = model.jnt_range[joint_ids].copy()
    # Leave a small margin so a baseline does not depend on limit contacts.
    bounds[:, 0] += 0.015
    bounds[:, 1] -= 0.015
    original = data.qpos[qpos_addrs].copy()
    if desired_normal is not None:
        desired_normal = np.asarray(desired_normal, dtype=np.float64)
        desired_normal /= np.linalg.norm(desired_normal) + 1e-12

    def objective(q: np.ndarray) -> float:
        data.qpos[qpos_addrs] = q
        mujoco.mj_forward(model, data)
        position_loss = np.sum((data.site_xpos[site_id] - target) ** 2)
        normal_loss = 0.0
        if desired_normal is not None:
            normal = data.site_xmat[site_id].reshape(3, 3)[:, 1]
            normal_loss = 0.01 * (1.0 - np.dot(normal, desired_normal)) ** 2
        return float(position_loss + normal_loss + 1e-5 * np.sum((q - seed) ** 2))

    result = minimize(
        objective, seed, method="L-BFGS-B", bounds=bounds,
        options={"maxiter": 300, "ftol": 1e-11},
    )
    data.qpos[qpos_addrs] = original
    mujoco.mj_forward(model, data)
    if not result.success and result.fun > 1e-4:
        raise RuntimeError(f"IK failed for target {target}: {result.message}")
    return result.x.astype(np.float64)


def contact_pair(data: mujoco.MjData, ball_geom: int, face_geom: int) -> tuple[bool, float | None]:
    """Return whether a real penetrating ball/face contact exists this substep."""
    for index in range(data.ncon):
        c = data.contact[index]
        if {int(c.geom1), int(c.geom2)} == {ball_geom, face_geom} and c.dist <= 0.0:
            return True, float(c.dist)
    return False, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("actuated", "kinematic"), default="actuated",
        help="actuated uses the model's position servos; kinematic isolates collision geometry.",
    )
    parser.add_argument(
        "--swing-y-offset", type=float, default=0.0,
        help="lateral offset in the hit/post Cartesian waypoint relative to the falling ball.",
    )
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    cfg = json.loads(VERIFIED_CONFIG.read_text())

    left_q = np.asarray(cfg["optimal_left_arm"], dtype=np.float64)
    right_seed = np.asarray(cfg["optimal_right_arm_intercept"], dtype=np.float64)
    left_qpos = ids(model, LEFT_ARM, mujoco.mjtObj.mjOBJ_JOINT)
    left_joint_ids = np.asarray([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in LEFT_ARM
    ], dtype=np.int64)
    left_dof = model.jnt_dofadr[left_joint_ids].astype(np.int64)
    left_act = ids(model, [f"{n}_pos" for n in LEFT_ARM], mujoco.mjtObj.mjOBJ_ACTUATOR)
    right_qpos = ids(model, RIGHT_ARM, mujoco.mjtObj.mjOBJ_JOINT)
    right_joint_ids = np.asarray([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in RIGHT_ARM
    ], dtype=np.int64)
    right_dof = model.jnt_dofadr[right_joint_ids].astype(np.int64)
    right_act = ids(model, [f"{n}_pos" for n in RIGHT_ARM], mujoco.mjtObj.mjOBJ_ACTUATOR)
    finger_qpos = ids(model, FINGERS, mujoco.mjtObj.mjOBJ_JOINT)
    finger_act = ids(model, [f"{n}_pos" for n in FINGERS], mujoco.mjtObj.mjOBJ_ACTUATOR)

    palm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "L_palm")
    racket_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_racket")
    ball_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "toss_ball")
    face_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_racket_collision")
    weld_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_weld")
    ball_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "toss_ball_free")
    ball_qpos = int(model.jnt_qposadr[ball_joint])
    ball_dof = int(model.jnt_dofadr[ball_joint])

    mujoco.mj_resetDataKeyframe(model, data, 0)
    # Match the environment's holding targets for joints outside the swing.
    for aid in range(model.nu):
        jid = int(model.actuator_trnid[aid, 0])
        data.ctrl[aid] = data.qpos[model.jnt_qposadr[jid]]
    data.qpos[left_qpos] = left_q
    data.ctrl[left_act] = left_q
    # Keep the hand closed enough for the weld, without replaying unrelated
    # reference data in this isolated baseline.
    finger_q = np.full(len(FINGERS), 0.5, dtype=np.float64)
    data.qpos[finger_qpos] = finger_q
    data.ctrl[finger_act] = finger_q
    mujoco.mj_forward(model, data)
    palm_pos = data.xpos[palm_id].copy()
    palm_mat = data.xmat[palm_id].reshape(3, 3).copy()
    palm_quat = data.xquat[palm_id].copy()
    ball0 = palm_pos + palm_mat @ np.array([0.042, -0.005, 0.055])
    data.qpos[ball_qpos:ball_qpos + 3] = ball0
    data.qpos[ball_qpos + 3:ball_qpos + 7] = palm_quat
    data.qvel[ball_dof:ball_dof + 6] = 0.0
    data.eq_active[weld_id] = 1
    mujoco.mj_forward(model, data)

    # Start to the left and below the held ball, then swing in +x/upward
    # through its predicted free-fall position.  This posture is checked with
    # actual MuJoCo contacts during the hold, not just by site distance.
    q_pre = solve_site_target(
        model, data, right_qpos, racket_site, right_seed,
        ball0 + np.array([-0.12, 0.0, -0.20]),
    )
    # Predicted free-fall positions at 0.14 s and 0.24 s after release.
    t_hit = 0.14
    t_post = 0.24
    q_hit = solve_site_target(
        model, data, right_qpos, racket_site, q_pre,
        ball0 + np.array([0.0, args.swing_y_offset, -0.5 * GRAVITY * t_hit**2]),
        desired_normal=np.array([-0.447, 0.0, -0.894]),
    )
    q_post = solve_site_target(
        model, data, right_qpos, racket_site, q_hit,
        ball0 + np.array([0.12, args.swing_y_offset, -0.5 * GRAVITY * t_post**2]),
        desired_normal=np.array([-0.447, 0.0, -0.894]),
    )
    waypoints = [(0.0, q_pre), (RELEASE_TIME, q_pre),
                 (RELEASE_TIME + t_hit, q_hit),
                 (RELEASE_TIME + t_post, q_post)]

    # The separated pre-release pose is set before any dynamics run.
    data.qpos[right_qpos] = q_pre
    data.ctrl[right_act] = q_pre
    mujoco.mj_forward(model, data)
    # Freeze every robot coordinate except the striking arm for this geometry
    # diagnostic.  With only the right arm actuated, the unregulated torso and
    # release arm otherwise move under gravity and shift the ball path.
    fixed_robot_qpos = data.qpos.copy()
    fixed_robot_qpos_mask = np.ones(model.nq, dtype=bool)
    fixed_robot_qpos_mask[ball_qpos:ball_qpos + 7] = False
    fixed_robot_qpos_mask[right_qpos] = False
    fixed_robot_dof_mask = np.ones(model.nv, dtype=bool)
    fixed_robot_dof_mask[ball_dof:ball_dof + 6] = False
    fixed_robot_dof_mask[right_dof] = False
    initial_gap = float(np.linalg.norm(data.qpos[ball_qpos:ball_qpos + 3]
                                       - data.site_xpos[racket_site]))

    rec = {"time": [], "ball_pos": [], "ball_vel": [], "racket_pos": [],
           "racket_vel": [], "palm_pos": [], "root_pos": [],
           "right_q": [], "right_target": [], "weld_active": [], "ncon": []}
    ball_contact_pairs = []
    released = False
    contact_time = None
    contact_dist = None
    contact_ball_pos = None
    contact_ball_vel = None
    contact_racket_vel = None
    pre_release_face_contact = False
    max_steps = int(4.0 / model.opt.timestep)
    next_control = 0.0
    q_cmd = q_pre.copy()
    previous_q_cmd = q_pre.copy()

    for _ in range(max_steps):
        now = float(data.time)
        if now >= RELEASE_TIME and not released:
            data.eq_active[weld_id] = 0
            released = True

        # Piecewise linear joint-space reference interpolation.
        if now <= waypoints[0][0]:
            q_cmd = waypoints[0][1]
        elif now >= waypoints[-1][0]:
            q_cmd = waypoints[-1][1]
        else:
            q_cmd = waypoints[-1][1]
            for (ta, qa), (tb, qb) in zip(waypoints[:-1], waypoints[1:]):
                if ta <= now <= tb:
                    frac = (now - ta) / max(tb - ta, 1e-9)
                    q_cmd = qa + frac * (qb - qa)
                    break
        if now + 1e-10 >= next_control:
            data.ctrl[right_act] = q_cmd
            next_control += CONTROL_DT

        # Pin the base/holding arm and all non-striking joints for this Stage-E
        # baseline. In actuated mode the right-arm position servos follow the
        # joint-space waypoints; kinematic mode is a geometry-only reference.
        data.qpos[fixed_robot_qpos_mask] = fixed_robot_qpos[fixed_robot_qpos_mask]
        data.qvel[fixed_robot_dof_mask] = 0.0
        if args.mode == "kinematic":
            data.qpos[right_qpos] = q_cmd
            data.qvel[right_dof] = (q_cmd - previous_q_cmd) / model.opt.timestep
            previous_q_cmd = q_cmd.copy()
        mujoco.mj_forward(model, data)

        mujoco.mj_step(model, data)
        data.qpos[fixed_robot_qpos_mask] = fixed_robot_qpos[fixed_robot_qpos_mask]
        data.qvel[fixed_robot_dof_mask] = 0.0
        mujoco.mj_forward(model, data)
        hit, dist = contact_pair(data, ball_geom, face_geom)
        if hit and not released:
            pre_release_face_contact = True
        if released and hit and contact_time is None:
            contact_time = float(data.time)
            contact_dist = dist
            contact_ball_pos = data.qpos[ball_qpos:ball_qpos + 3].copy()
            contact_ball_vel = data.qvel[ball_dof:ball_dof + 3].copy()
            racket_body = model.site_bodyid[racket_site]
            contact_racket_vel = data.cvel[racket_body, 3:6].copy()

        rec["time"].append(float(data.time))
        rec["ball_pos"].append(data.qpos[ball_qpos:ball_qpos + 3].copy())
        rec["ball_vel"].append(data.qvel[ball_dof:ball_dof + 3].copy())
        rec["racket_pos"].append(data.site_xpos[racket_site].copy())
        rec["racket_vel"].append(data.cvel[model.site_bodyid[racket_site], 3:6].copy())
        rec["palm_pos"].append(data.xpos[palm_id].copy())
        rec["root_pos"].append(data.qpos[:3].copy())
        rec["right_q"].append(data.qpos[right_qpos].copy())
        rec["right_target"].append(data.ctrl[right_act].copy())
        rec["weld_active"].append(bool(data.eq_active[weld_id]))
        rec["ncon"].append(int(data.ncon))
        for contact_index in range(data.ncon):
            c = data.contact[contact_index]
            if ball_geom in (int(c.geom1), int(c.geom2)):
                other_geom = int(c.geom2) if int(c.geom1) == ball_geom else int(c.geom1)
                geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other_geom)
                body_id = int(model.geom_bodyid[other_geom])
                body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
                ball_contact_pairs.append((
                    f"geom={geom_name!r}, body={body_name!r}",
                    float(c.dist), float(data.time),
                ))

        if data.qpos[ball_qpos + 2] < 0.01 or data.time >= 4.0:
            break

    for key in rec:
        rec[key] = np.asarray(rec[key])
    crossing_point = None
    if contact_time is not None:
        after_indices = np.where(rec["time"] >= contact_time)[0]
        for idx in after_indices[:-1]:
            p0 = rec["ball_pos"][idx]
            p1 = rec["ball_pos"][idx + 1]
            dx = p1[0] - p0[0]
            if dx > 0.0 and p0[0] < NET_X <= p1[0]:
                fraction = (NET_X - p0[0]) / dx
                crossing_point = p0 + fraction * (p1 - p0)
                break
    net_clearance = (
        float(crossing_point[2] - (NET_TOP_Z + BALL_RADIUS))
        if crossing_point is not None else None
    )
    net_half_width = NET_WIDTH / 2.0 - BALL_RADIUS
    crossed_net = bool(
        crossing_point is not None
        and net_clearance >= 0.0
        and abs(float(crossing_point[1])) <= net_half_width
    )

    result = {
        "scene": str(SCENE),
        "all_robot_joints_except_striking_arm_frozen_for_contact_diagnostic": True,
        "controller_mode": (
            "mujoco_position_actuators_prescribed_trajectory"
            if args.mode == "actuated"
            else "kinematic_geometry_only"
        ),
        "mode": args.mode,
        "swing_y_offset_m": args.swing_y_offset,
        "initial_ball_racket_site_gap_m": initial_gap,
        "pre_release_face_contact": pre_release_face_contact,
        "release_time_s": RELEASE_TIME,
        "contact_detected": contact_time is not None,
        "contact_time_s": contact_time,
        "contact_dist_m": contact_dist,
        "ball_pos_at_contact": None if contact_ball_pos is None else contact_ball_pos.tolist(),
        "ball_vel_at_contact": None if contact_ball_vel is None else contact_ball_vel.tolist(),
        "racket_vel_at_contact": None if contact_racket_vel is None else contact_racket_vel.tolist(),
        "crossed_net": crossed_net,
        "net_clearance_m": net_clearance,
        "net_plane_crossing_pos_m": (
            None if crossing_point is None else crossing_point.tolist()
        ),
        "cleared_net_top": bool(net_clearance is not None and net_clearance >= 0.0),
        "passed_between_net_posts": bool(
            crossing_point is not None
            and abs(float(crossing_point[1])) <= net_half_width
        ),
        "ball_contact_pairs_seen": sorted({str(name) for name, _, _ in ball_contact_pairs}),
        "q_pre": q_pre.tolist(), "q_hit": q_hit.tolist(), "q_post": q_post.tolist(),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / f"scripted_strike_metrics_{args.mode}.json").write_text(json.dumps(result, indent=2))
    np.savez(OUTPUT_DIR / f"scripted_strike_trajectory_{args.mode}.npz", **rec)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
