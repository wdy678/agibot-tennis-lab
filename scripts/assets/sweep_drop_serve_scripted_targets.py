#!/usr/bin/env python3
"""P1A: Credible scripted drop-serve parameter sweep.

Key improvements over initial sweep:
1. Real landing detection: toss_ball ↔ pp_top contact
2. Precise net crossing: interpolated segment crossing
3. Full impact diagnostics: pre/post velocity, racket state, contact info
4. Expanded sweep dimensions: independent pre/hit/post y offsets, desired_normal_y
5. Incremental save with --resume support
"""

from __future__ import annotations

import sys
import json
import csv
import argparse
from pathlib import Path
from datetime import datetime
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/agibot_tennis_lab/agibot_tennis_lab"))

import numpy as np
import mujoco
from scipy.optimize import minimize


# ── Constants ─────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_scene.xml"
VERIFIED_CONFIG = ROOT / "artifacts/drop_serve/scripted/reoptimized_config_verified.json"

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

CONTROL_DT = 0.02
GRAVITY = 9.81
NET_X = 1.97
NET_TOP_Z = 0.9125
NET_WIDTH = 1.83
TABLE_WIDTH = 1.525
TABLE_FAR_EDGE_X = 2.74
BALL_RADIUS = 0.02


# ── Helper functions ──────────────────────────────────────────────────────────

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


def net_crossing_point(prev_pos: np.ndarray, curr_pos: np.ndarray) -> Optional[np.ndarray]:
    """Interpolate ball center where forward segment crosses net plane."""
    dx = float(curr_pos[0] - prev_pos[0])
    if dx <= 0.0 or not (prev_pos[0] < NET_X <= curr_pos[0]):
        return None
    fraction = (NET_X - prev_pos[0]) / dx
    crossing_y = prev_pos[1] + fraction * (curr_pos[1] - prev_pos[1])
    crossing_z = prev_pos[2] + fraction * (curr_pos[2] - prev_pos[2])
    return np.array([NET_X, crossing_y, crossing_z], dtype=np.float64)


def segment_clears_net(prev_pos: np.ndarray, curr_pos: np.ndarray) -> tuple[bool, Optional[np.ndarray], Optional[float]]:
    """Check if segment clears net. Returns (clears, crossing_point, clearance)."""
    crossing = net_crossing_point(prev_pos, curr_pos)
    if crossing is None:
        return False, None, None
    crossing_z = float(crossing[2])
    crossing_y = float(crossing[1])
    net_clearance = crossing_z - (NET_TOP_Z + BALL_RADIUS)
    net_half_width = NET_WIDTH / 2.0 - BALL_RADIUS
    clears = crossing_z >= (NET_TOP_Z + BALL_RADIUS) and abs(crossing_y) <= net_half_width
    return clears, crossing, net_clearance


def is_opponent_table_landing(ball_pos: np.ndarray) -> bool:
    """Check if ball center is inside far playing surface."""
    return bool(
        NET_X <= ball_pos[0] <= TABLE_FAR_EDGE_X
        and abs(ball_pos[1]) <= TABLE_WIDTH / 2.0 - BALL_RADIUS
    )


def solve_site_target(model: mujoco.MjModel, data: mujoco.MjData,
                      qpos_addrs: np.ndarray, site_id: int,
                      seed: np.ndarray, target: np.ndarray,
                      desired_normal: np.ndarray) -> Optional[np.ndarray]:
    """Find bounded right-arm pose for Cartesian racket-site target."""
    joint_ids = np.asarray([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in RIGHT_ARM
    ])
    bounds = model.jnt_range[joint_ids].copy()
    bounds[:, 0] += 0.015
    bounds[:, 1] -= 0.015
    original = data.qpos[qpos_addrs].copy()
    
    desired_normal = np.asarray(desired_normal, dtype=np.float64)
    norm = np.linalg.norm(desired_normal)
    if norm > 1e-12:
        desired_normal = desired_normal / norm

    def objective(q: np.ndarray) -> float:
        data.qpos[qpos_addrs] = q
        mujoco.mj_forward(model, data)
        position_loss = np.sum((data.site_xpos[site_id] - target) ** 2)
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
        return None
    return result.x.astype(np.float64)


# ── Main trajectory runner ────────────────────────────────────────────────────

def run_single_trajectory(
    desired_normal_y: float,
    pre_y_offset: float,
    hit_y_offset: float,
    post_y_offset: float,
    post_x_offset: float,
    hit_delay_s: float,
    post_delay_s: float,
    release_time: float,
    target_xy: np.ndarray,
) -> dict:
    """Run one scripted trajectory with full diagnostics."""
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    cfg = json.loads(VERIFIED_CONFIG.read_text())

    # Setup joints
    left_q = np.asarray(cfg["optimal_left_arm"], dtype=np.float64)
    right_seed = np.asarray(cfg["optimal_right_arm_intercept"], dtype=np.float64)
    left_qpos = ids(model, LEFT_ARM, mujoco.mjtObj.mjOBJ_JOINT)
    left_act = ids(model, [f"{n}_pos" for n in LEFT_ARM], mujoco.mjtObj.mjOBJ_ACTUATOR)
    right_qpos = ids(model, RIGHT_ARM, mujoco.mjtObj.mjOBJ_JOINT)
    right_act = ids(model, [f"{n}_pos" for n in RIGHT_ARM], mujoco.mjtObj.mjOBJ_ACTUATOR)
    finger_qpos = ids(model, FINGERS, mujoco.mjtObj.mjOBJ_JOINT)
    finger_act = ids(model, [f"{n}_pos" for n in FINGERS], mujoco.mjtObj.mjOBJ_ACTUATOR)

    # Body IDs
    palm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "L_palm")
    racket_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_racket")
    racket_body = model.site_bodyid[racket_site]
    ball_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "toss_ball")
    table_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pp_top")
    ball_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "toss_ball")
    face_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_racket_collision")
    table_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pp_top")
    weld_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_weld")
    ball_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "toss_ball_free")
    ball_qpos = int(model.jnt_qposadr[ball_joint])
    ball_dof = int(model.jnt_dofadr[ball_joint])

    # Initialize
    mujoco.mj_resetDataKeyframe(model, data, 0)
    for aid in range(model.nu):
        jid = int(model.actuator_trnid[aid, 0])
        data.ctrl[aid] = data.qpos[model.jnt_qposadr[jid]]
    data.qpos[left_qpos] = left_q
    data.ctrl[left_act] = left_q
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

    # Generate waypoints with INDEPENDENT y offsets
    desired_normal = np.array([-0.447, desired_normal_y, -0.894])
    
    q_pre = solve_site_target(
        model, data, right_qpos, racket_site, right_seed,
        ball0 + np.array([-0.12, pre_y_offset, -0.20]),
        desired_normal,
    )
    if q_pre is None:
        return {"success": False, "error": "IK failed for q_pre"}

    q_hit = solve_site_target(
        model, data, right_qpos, racket_site, q_pre,
        ball0 + np.array([0.0, hit_y_offset, -0.5 * GRAVITY * hit_delay_s**2]),
        desired_normal,
    )
    if q_hit is None:
        return {"success": False, "error": "IK failed for q_hit"}

    q_post = solve_site_target(
        model, data, right_qpos, racket_site, q_hit,
        ball0 + np.array([post_x_offset, post_y_offset, -0.5 * GRAVITY * post_delay_s**2]),
        desired_normal,
    )
    if q_post is None:
        return {"success": False, "error": "IK failed for q_post"}

    waypoints = [(0.0, q_pre), (release_time, q_pre),
                 (release_time + hit_delay_s, q_hit),
                 (release_time + post_delay_s, q_post)]

    data.qpos[right_qpos] = q_pre
    data.ctrl[right_act] = q_pre
    mujoco.mj_forward(model, data)
    
    fixed_robot_qpos = data.qpos.copy()
    fixed_robot_qpos_mask = np.ones(model.nq, dtype=bool)
    fixed_robot_qpos_mask[ball_qpos:ball_qpos + 7] = False
    fixed_robot_qpos_mask[right_qpos] = False
    
    right_joint_ids = np.asarray([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in RIGHT_ARM
    ], dtype=np.int64)
    right_dof = model.jnt_dofadr[right_joint_ids].astype(np.int64)
    fixed_robot_dof_mask = np.ones(model.nv, dtype=bool)
    fixed_robot_dof_mask[ball_dof:ball_dof + 6] = False
    fixed_robot_dof_mask[right_dof] = False

    # Tracking variables
    contact_time = None
    ball_vel_pre_impact = None
    ball_vel_post_impact = None
    racket_pos_at_contact = None
    racket_vel_at_contact = None
    racket_normal_at_contact = None
    contact_normal_vec = None
    contact_force_vec = None
    contact_dist_val = None
    right_arm_q_at_contact = None
    right_arm_target_at_contact = None
    crossing_point = None
    net_clearance = None
    valid_net_cross = False
    landing_pos = None
    landing_time = None
    released = False
    contact_ended = False
    
    prev_ball_pos = ball0.copy()
    max_steps = int(4.0 / model.opt.timestep)
    next_control = 0.0

    for step in range(max_steps):
        now = float(data.time)
        
        # Release ball
        if now >= release_time and not released:
            data.eq_active[weld_id] = 0
            released = True

        # Interpolate waypoints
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

        # Freeze non-striking joints
        data.qpos[fixed_robot_qpos_mask] = fixed_robot_qpos[fixed_robot_qpos_mask]
        data.qvel[fixed_robot_dof_mask] = 0.0
        mujoco.mj_forward(model, data)
        
        # Save ball state BEFORE step for impact detection
        ball_pos_before = data.qpos[ball_qpos:ball_qpos + 3].copy()
        ball_vel_before = data.qvel[ball_dof:ball_dof + 3].copy()
        
        mujoco.mj_step(model, data)
        
        # Restore frozen joints
        data.qpos[fixed_robot_qpos_mask] = fixed_robot_qpos[fixed_robot_qpos_mask]
        data.qvel[fixed_robot_dof_mask] = 0.0
        mujoco.mj_forward(model, data)
        
        ball_pos_after = data.qpos[ball_qpos:ball_qpos + 3].copy()
        ball_vel_after = data.qvel[ball_dof:ball_dof + 3].copy()

        # Detect racket contact
        if released and not contact_ended:
            for c_idx in range(data.ncon):
                c = data.contact[c_idx]
                geom1 = int(c.geom1)
                geom2 = int(c.geom2)
                if {geom1, geom2} == {ball_geom, face_geom}:
                    if contact_time is None:
                        # First contact - save pre-impact velocity
                        contact_time = float(data.time)
                        ball_vel_pre_impact = ball_vel_before.copy()
                        racket_pos_at_contact = data.site_xpos[racket_site].copy()
                        racket_vel_at_contact = data.cvel[racket_body, 3:6].copy()
                        racket_normal_at_contact = data.site_xmat[racket_site].reshape(3, 3)[:, 1].copy()
                        contact_normal_vec = c.frame[:3].copy()
                        contact_force_vec = c.langmul * c.frame[:3] if hasattr(c, 'langmul') else np.zeros(3)
                        contact_dist_val = float(c.dist)
                        right_arm_q_at_contact = data.qpos[right_qpos].copy()
                        right_arm_target_at_contact = data.ctrl[right_act].copy()
                    # Contact ongoing
                    break
            else:
                # No contact this step
                if contact_time is not None:
                    # Contact just ended - save post-impact velocity
                    ball_vel_post_impact = ball_vel_after.copy()
                    contact_ended = True

        # Detect net crossing (interpolated)
        if released and crossing_point is None:
            clears, crossing, clearance = segment_clears_net(prev_ball_pos, ball_pos_after)
            if crossing is not None:
                crossing_point = crossing
                net_clearance = clearance
                valid_net_cross = clears

        # Detect table landing (real contact with pp_top)
        if released and landing_pos is None:
            for c_idx in range(data.ncon):
                c = data.contact[c_idx]
                geom1 = int(c.geom1)
                geom2 = int(c.geom2)
                if {geom1, geom2} == {ball_geom, table_geom} and c.dist <= 0.0:
                    landing_pos = ball_pos_after.copy()
                    landing_time = float(data.time)
                    break

        prev_ball_pos = ball_pos_after.copy()

        # Termination
        if landing_pos is not None:
            break
        if ball_pos_after[2] < 0.01 or data.time >= 4.0:
            break

    # Compute metrics
    result = {
        "parameters": {
            "desired_normal_y": desired_normal_y,
            "pre_y_offset": pre_y_offset,
            "hit_y_offset": hit_y_offset,
            "post_y_offset": post_y_offset,
            "post_x_offset": post_x_offset,
            "hit_delay_s": hit_delay_s,
            "post_delay_s": post_delay_s,
        },
        "contact": contact_time is not None,
        "contact_time_s": float(contact_time) if contact_time is not None else None,
        "contact_ended": contact_ended,
        "ball_velocity_pre_impact": ball_vel_pre_impact.tolist() if ball_vel_pre_impact is not None else None,
        "ball_velocity_post_impact": ball_vel_post_impact.tolist() if ball_vel_post_impact is not None else None,
        "ball_delta_velocity": (ball_vel_post_impact - ball_vel_pre_impact).tolist() if (ball_vel_pre_impact is not None and ball_vel_post_impact is not None) else None,
        "racket_position_at_contact": racket_pos_at_contact.tolist() if racket_pos_at_contact is not None else None,
        "racket_velocity_at_contact": racket_vel_at_contact.tolist() if racket_vel_at_contact is not None else None,
        "racket_normal_at_contact": racket_normal_at_contact.tolist() if racket_normal_at_contact is not None else None,
        "contact_normal": contact_normal_vec.tolist() if contact_normal_vec is not None else None,
        "contact_force": contact_force_vec.tolist() if contact_force_vec is not None else None,
        "contact_distance": float(contact_dist_val) if contact_dist_val is not None else None,
        "right_arm_q_at_contact": right_arm_q_at_contact.tolist() if right_arm_q_at_contact is not None else None,
        "right_arm_target_at_contact": right_arm_target_at_contact.tolist() if right_arm_target_at_contact is not None else None,
        "crossed_net": valid_net_cross,
        "net_clearance_m": float(net_clearance) if net_clearance is not None else None,
        "net_plane_crossing": crossing_point.tolist() if crossing_point is not None else None,
        "landed_on_table": landing_pos is not None,
        "landing_valid": landing_pos is not None and is_opponent_table_landing(landing_pos),
        "landing_pos": landing_pos.tolist() if landing_pos is not None else None,
        "landing_time_s": float(landing_time) if landing_time is not None else None,
        "target_xy": target_xy.tolist(),
    }
    
    if landing_pos is not None and is_opponent_table_landing(landing_pos):
        landing_xy = landing_pos[:2]
        landing_error = float(np.linalg.norm(landing_xy - target_xy))
        result["landing_xy"] = landing_xy.tolist()
        result["landing_error_m"] = landing_error
        result["success"] = landing_error < 0.30
    else:
        result["landing_xy"] = None
        result["landing_error_m"] = None
        result["success"] = False
    
    return result


# ── Sweep runner ──────────────────────────────────────────────────────────────

def run_sweep(sweep_config: dict, output_path: Path, resume: bool = False) -> list:
    """Run parameter sweep with incremental save."""
    results = []
    if resume and output_path.exists():
        with open(output_path) as f:
            data = json.load(f)
            results = data.get("results", [])
        print(f"Resumed from {len(results)} existing results")
    
    # Generate parameter combinations
    params_list = []
    for normal_y in sweep_config["desired_normal_y"]:
        for pre_y in sweep_config["pre_y_offset"]:
            for hit_y in sweep_config["hit_y_offset"]:
                for post_y in sweep_config["post_y_offset"]:
                    for post_x in sweep_config["post_x_offset"]:
                        for hit_delay in sweep_config["hit_delay_s"]:
                            for post_delay in sweep_config["post_delay_s"]:
                                params_list.append({
                                    "desired_normal_y": normal_y,
                                    "pre_y_offset": pre_y,
                                    "hit_y_offset": hit_y,
                                    "post_y_offset": post_y,
                                    "post_x_offset": post_x,
                                    "hit_delay_s": hit_delay,
                                    "post_delay_s": post_delay,
                                })
    
    # Filter already completed
    completed_keys = set()
    for r in results:
        p = r["parameters"]
        key = (p["desired_normal_y"], p["pre_y_offset"], p["hit_y_offset"],
               p["post_y_offset"], p["post_x_offset"], p["hit_delay_s"], p["post_delay_s"])
        completed_keys.add(key)
    
    target_xy = np.array(sweep_config["target_xy"])
    release_time = sweep_config.get("release_time", 0.65)
    
    total = len(params_list)
    remaining = total - len(completed_keys)
    
    print(f"Total combinations: {total}")
    print(f"Already completed: {len(completed_keys)}")
    print(f"Remaining: {remaining}")
    print()
    
    current = len(results)
    for params in params_list:
        key = (params["desired_normal_y"], params["pre_y_offset"], params["hit_y_offset"],
               params["post_y_offset"], params["post_x_offset"], params["hit_delay_s"], params["post_delay_s"])
        if key in completed_keys:
            continue
        
        current += 1
        print(f"[{current}/{total}]", end="")
        for k, v in params.items():
            if isinstance(v, float):
                print(f" {k}={v:+.2f}", end="")
            else:
                print(f" {k}={v}", end="")
        print(" | ", end="", flush=True)
        
        result = run_single_trajectory(
            params["desired_normal_y"],
            params["pre_y_offset"],
            params["hit_y_offset"],
            params["post_y_offset"],
            params["post_x_offset"],
            params["hit_delay_s"],
            params["post_delay_s"],
            release_time,
            target_xy,
        )
        result["parameters"] = params
        results.append(result)
        
        contact_str = "✓" if result["contact"] else "✗"
        net_str = "✓" if result["crossed_net"] else "✗"
        landing_str = "✓" if result["landed_on_table"] else "✗"
        error_str = f"{result['landing_error_m']:.3f}m" if result["landing_error_m"] is not None else "N/A"
        print(f"contact={contact_str} net={net_str} landing={landing_str} error={error_str}")
        
        # Incremental save
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "sweep_config": sweep_config,
                "results": results,
            }, f, indent=2)
    
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str, required=True, help="Output JSON path")
    parser.add_argument("--resume", action="store_true", help="Resume from existing results")
    parser.add_argument("--phase", type=str, default="p1a", choices=["p1a", "p1b", "p1c"],
                        help="Sweep phase: p1a=normal+velocity, p1b=lateral refinement, p1c=targets")
    parser.add_argument("--target-x", type=float, default=NET_X + 0.5)
    parser.add_argument("--target-y", type=float, default=0.0)
    parser.add_argument("--release-time", type=float, default=0.65)
    args = parser.parse_args()

    print("=" * 70)
    print(f"P1A Credible Sweep - Phase {args.phase}")
    print("=" * 70)

    # Define sweep configurations per phase
    if args.phase == "p1a":
        # Phase 1: Scan normal direction and lateral velocity
        sweep_config = {
            "desired_normal_y": [-0.60, -0.40, -0.20, 0.00, 0.20, 0.40, 0.60],
            "pre_y_offset": [-0.10, -0.05, 0.00, 0.05],
            "hit_y_offset": [-0.10, -0.06, -0.03, 0.00, 0.03],
            "post_y_offset": [-0.15, -0.08, 0.00, 0.08],
            "post_x_offset": [0.12],
            "hit_delay_s": [0.12],
            "post_delay_s": [0.20],
            "target_xy": [args.target_x, args.target_y],
            "release_time": args.release_time,
        }
    elif args.phase == "p1b":
        # Phase 2: Refine around best normal/lateral combo
        sweep_config = {
            "desired_normal_y": [-0.30, -0.20, -0.10, 0.00, 0.10],
            "pre_y_offset": [-0.08, -0.06, -0.04],
            "hit_y_offset": [-0.06, -0.04, -0.02, 0.00],
            "post_y_offset": [-0.10, -0.06, -0.02, 0.02],
            "post_x_offset": [0.08, 0.12, 0.16],
            "hit_delay_s": [0.10, 0.12, 0.14],
            "post_delay_s": [0.18, 0.20, 0.22],
            "target_xy": [args.target_x, args.target_y],
            "release_time": args.release_time,
        }
    else:  # p1c
        # Phase 3: Three targets (left, center, right)
        sweep_config = {
            "desired_normal_y": [-0.20, -0.10, 0.00, 0.10, 0.20],
            "pre_y_offset": [-0.06],
            "hit_y_offset": [-0.04, -0.02, 0.00],
            "post_y_offset": [-0.06, -0.02, 0.02],
            "post_x_offset": [0.12],
            "hit_delay_s": [0.12],
            "post_delay_s": [0.20],
            "target_xy": [args.target_x, args.target_y],
            "release_time": args.release_time,
        }

    output_path = Path(args.output)
    print(f"\nSweep config: {json.dumps(sweep_config, indent=2)}")
    print(f"Output: {output_path}")
    print()

    results = run_sweep(sweep_config, output_path, args.resume)

    # Summary
    print()
    print("=" * 70)
    print("SWEEP SUMMARY")
    print("=" * 70)
    
    valid = [r for r in results if r["landing_error_m"] is not None]
    print(f"Total runs: {len(results)}")
    print(f"Valid landings: {len(valid)}")
    
    if valid:
        valid.sort(key=lambda r: r["landing_error_m"])
        best = valid[0]
        print(f"\nBest result:")
        print(f"  Error: {best['landing_error_m']:.3f}m")
        print(f"  Parameters: {best['parameters']}")
        print(f"  Landing: {best['landing_pos']}")
        print(f"  Target: {best['target_xy']}")
        
        # Analyze post-impact velocity
        print(f"\nPost-impact velocity analysis:")
        vy_list = []
        for r in valid:
            if r["ball_velocity_post_impact"] is not None:
                vy = r["ball_velocity_post_impact"][1]
                vy_list.append(vy)
        if vy_list:
            print(f"  Mean vy: {np.mean(vy_list):.3f} m/s")
            print(f"  Std vy: {np.std(vy_list):.3f} m/s")
            print(f"  Min vy: {np.min(vy_list):.3f} m/s")
            print(f"  Max vy: {np.max(vy_list):.3f} m/s")
            print(f"  Positive vy count: {sum(1 for v in vy_list if v > 0)}/{len(vy_list)}")
            print(f"  Negative vy count: {sum(1 for v in vy_list if v < 0)}/{len(vy_list)}")

    print(f"\nResults saved to: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
