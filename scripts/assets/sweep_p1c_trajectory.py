#!/usr/bin/env python3
"""P1C: Trajectory optimization scan - fix net contact and optimize landing.

P1B showed that the closest trajectory (hit_x=-0.06, swing_y=-0.02) had:
- Net crossing height: 0.9376m (only 5mm above minimum 0.9325m)
- Net contact occurred: True (failed)
- Landing error: 0.475m (failed, target <= 0.30m)

P1C scans additional parameters:
- desired_normal_y: racket face lateral normal component
- desired_normal_z: racket face vertical normal component (pitch)
- hit_x_offset: forward hit position
- swing_y_offset: lateral swing position
- t_hit: time to hit waypoint
- t_post: time to post-hit waypoint

Two phases:
P1C-1: Fix net contact (scan normal and timing with fixed hit_x, swing_y)
P1C-2: Optimize landing (scan hit_x, swing_y, t_post around P1C-1 results)
"""

from __future__ import annotations

import json
import argparse
import pathlib
import sys
from datetime import datetime

import mujoco
import numpy as np
from scipy.optimize import minimize

# Import table geometry
ROOT = pathlib.Path(__file__).resolve().parents[2]
SCENE = ROOT / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_scene.xml"
VERIFIED_CONFIG = ROOT / "artifacts/drop_serve/scripted/reoptimized_config_verified.json"
OUTPUT_DIR = ROOT / "artifacts/drop_serve/scripted"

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
    "L_ring_abad_joint", "L_ring_pip_joint", "L_pinky_abad_joint",
    "L_pinky_pip_joint",
]

RELEASE_TIME = 0.65
CONTROL_DT = 0.02
GRAVITY = 9.81
BALL_RADIUS = 0.02

# Import serve_metrics directly (avoid agibot_tennis_lab.__init__ which triggers Isaac Lab deps)
sys.path.insert(0, str(ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))
from serve_metrics import (
    NET_CENTER_X as NET_X,
    NET_TOP_Z,
    NET_WIDTH,
    TABLE_WIDTH,
    TABLE_FAR_EDGE_X,
    interpolate_net_crossing,
    is_valid_net_crossing,
)

# Target landing zone (center of far half)
TARGET_X = NET_X + 0.5  # 2.47m
TARGET_Y = 0.0


def ids(model: mujoco.MjModel, names: list[str], kind: mujoco.mjtObj):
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


def solve_site_target(model, data, qpos_addrs, site_id, seed, target, desired_normal):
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

    def objective(q):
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


def run_trajectory(
    desired_normal_y: float,
    desired_normal_z: float,
    hit_x_offset: float,
    swing_y_offset: float,
    t_hit: float,
    t_post: float,
) -> dict:
    """Run one trajectory with given parameters."""
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    cfg = json.loads(VERIFIED_CONFIG.read_text())

    left_q = np.asarray(cfg["optimal_left_arm"], dtype=np.float64)
    right_seed = np.asarray(cfg["optimal_right_arm_intercept"], dtype=np.float64)
    left_qpos = ids(model, LEFT_ARM, mujoco.mjtObj.mjOBJ_JOINT)
    left_act = ids(model, [f"{n}_pos" for n in LEFT_ARM], mujoco.mjtObj.mjOBJ_ACTUATOR)
    right_qpos = ids(model, RIGHT_ARM, mujoco.mjtObj.mjOBJ_JOINT)
    right_act = ids(model, [f"{n}_pos" for n in RIGHT_ARM], mujoco.mjtObj.mjOBJ_ACTUATOR)
    finger_qpos = ids(model, FINGERS, mujoco.mjtObj.mjOBJ_JOINT)
    finger_act = ids(model, [f"{n}_pos" for n in FINGERS], mujoco.mjtObj.mjOBJ_ACTUATOR)

    palm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "L_palm")
    racket_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_racket")
    ball_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "toss_ball")
    face_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_racket_collision")
    table_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pp_top")
    net_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pp_net")
    weld_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_weld")
    ball_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "toss_ball_free")
    ball_qpos = int(model.jnt_qposadr[ball_joint])
    ball_dof = int(model.jnt_dofadr[ball_joint])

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

    # Generate waypoints with parameterized desired_normal
    desired_normal = np.array([-0.447, desired_normal_y, desired_normal_z])
    
    q_pre = solve_site_target(
        model, data, right_qpos, racket_site, right_seed,
        ball0 + np.array([-0.12, 0.0, -0.20]),
        desired_normal,
    )
    if q_pre is None:
        return {"success": False, "error": "IK failed for q_pre"}
    
    q_hit = solve_site_target(
        model, data, right_qpos, racket_site, q_pre,
        ball0 + np.array([hit_x_offset, swing_y_offset, -0.5 * GRAVITY * t_hit**2]),
        desired_normal,
    )
    if q_hit is None:
        return {"success": False, "error": "IK failed for q_hit"}
    
    q_post = solve_site_target(
        model, data, right_qpos, racket_site, q_hit,
        ball0 + np.array([hit_x_offset + 0.12, swing_y_offset, -0.5 * GRAVITY * t_post**2]),
        desired_normal,
    )
    if q_post is None:
        return {"success": False, "error": "IK failed for q_post"}

    waypoints = [(0.0, q_pre), (RELEASE_TIME, q_pre),
                 (RELEASE_TIME + t_hit, q_hit),
                 (RELEASE_TIME + t_post, q_post)]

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

    # Simulation
    contact_time = None
    ball_vel_pre = None
    ball_vel_post = None
    released = False
    contact_ended = False
    max_steps = int(4.0 / model.opt.timestep)
    next_control = 0.0
    q_cmd = q_pre.copy()
    
    # Two-bounce event tracking
    first_bounce_pos = None
    first_bounce_time = None
    second_bounce_pos = None
    second_bounce_time = None
    net_crossing_pos = None
    net_crossing_time = None
    net_contact_occurred = False
    net_contact_time = None
    net_contact_pos = None
    net_contact_geom_pair = None
    prev_ball_pos = None
    prev_ball_time = None
    prev_ball_x = None
    in_contact_with_table = False

    for _ in range(max_steps):
        now = float(data.time)
        if now >= RELEASE_TIME and not released:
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

        data.qpos[fixed_robot_qpos_mask] = fixed_robot_qpos[fixed_robot_qpos_mask]
        data.qvel[fixed_robot_dof_mask] = 0.0
        mujoco.mj_forward(model, data)

        # Save pre-step state
        ball_vel_before = data.qvel[ball_dof:ball_dof + 3].copy()
        
        mujoco.mj_step(model, data)
        
        data.qpos[fixed_robot_qpos_mask] = fixed_robot_qpos[fixed_robot_qpos_mask]
        data.qvel[fixed_robot_dof_mask] = 0.0
        mujoco.mj_forward(model, data)
        
        ball_vel_after = data.qvel[ball_dof:ball_dof + 3].copy()

        # Detect contact
        if released and not contact_ended:
            has_contact = False
            for c_idx in range(data.ncon):
                c = data.contact[c_idx]
                if {int(c.geom1), int(c.geom2)} == {ball_geom, face_geom} and c.dist <= 0.0:
                    has_contact = True
                    if contact_time is None:
                        contact_time = float(data.time)
                        ball_vel_pre = ball_vel_before.copy()
                    break
            
            if not has_contact and contact_time is not None:
                ball_vel_post = ball_vel_after.copy()
                contact_ended = True

        # Detect table contact (rising edge)
        ball_pos = data.qpos[ball_qpos:ball_qpos + 3].copy()
        ball_x = ball_pos[0]
        
        table_contact_now = False
        for c_idx in range(data.ncon):
            c = data.contact[c_idx]
            if {int(c.geom1), int(c.geom2)} == {ball_geom, table_geom} and c.dist <= 0.0:
                table_contact_now = True
                break
        
        # Check for ball ↔ net contact
        if not net_contact_occurred:
            for c_idx in range(data.ncon):
                c = data.contact[c_idx]
                if {int(c.geom1), int(c.geom2)} == {ball_geom, net_geom} and c.dist <= 0.0:
                    net_contact_occurred = True
                    net_contact_time = float(data.time)
                    net_contact_pos = c.pos.copy()
                    net_contact_geom_pair = (int(c.geom1), int(c.geom2))
                    break
        
        if table_contact_now and not in_contact_with_table:
            if first_bounce_pos is None:
                first_bounce_pos = ball_pos.copy()
                first_bounce_time = float(data.time)
            elif second_bounce_pos is None:
                second_bounce_pos = ball_pos.copy()
                second_bounce_time = float(data.time)
        
        in_contact_with_table = table_contact_now
        
        # Detect net crossing
        if prev_ball_pos is not None and prev_ball_time is not None and net_crossing_pos is None:
            crossing_pos, crossing_time = interpolate_net_crossing(
                prev_ball_pos, prev_ball_time, ball_pos, float(data.time), NET_X
            )
            if crossing_pos is not None:
                net_crossing_pos = crossing_pos
                net_crossing_time = crossing_time
        
        prev_ball_pos = ball_pos.copy()
        prev_ball_time = float(data.time)
        prev_ball_x = ball_x
        
        if second_bounce_pos is not None:
            break
        
        if data.qpos[ball_qpos + 2] < 0.01 or data.time >= 4.0:
            break

    # Compute metrics
    result = {
        "desired_normal_y": float(desired_normal_y),
        "desired_normal_z": float(desired_normal_z),
        "hit_x_offset": float(hit_x_offset),
        "swing_y_offset": float(swing_y_offset),
        "t_hit": float(t_hit),
        "t_post": float(t_post),
        "contact": bool(contact_time is not None),
        "contact_time_s": float(contact_time) if contact_time is not None else None,
        "ball_velocity_pre_impact": ball_vel_pre.tolist() if ball_vel_pre is not None else None,
        "ball_velocity_post_impact": ball_vel_post.tolist() if ball_vel_post is not None else None,
        "first_bounce_pos": first_bounce_pos.tolist() if first_bounce_pos is not None else None,
        "first_bounce_time_s": float(first_bounce_time) if first_bounce_time is not None else None,
        "first_bounce_near_side": bool(first_bounce_pos is not None and first_bounce_pos[0] < NET_X),
        "net_crossing_pos": net_crossing_pos.tolist() if net_crossing_pos is not None else None,
        "net_crossing_time_s": float(net_crossing_time) if net_crossing_time is not None else None,
        "net_crossing_height": float(net_crossing_pos[2]) if net_crossing_pos is not None else None,
        "net_crossing_lateral": float(net_crossing_pos[1]) if net_crossing_pos is not None else None,
        "net_contact_occurred": bool(net_contact_occurred),
        "net_contact_time_s": float(net_contact_time) if net_contact_time is not None else None,
        "net_contact_pos": net_contact_pos.tolist() if net_contact_pos is not None else None,
        "net_contact_geom_pair": list(net_contact_geom_pair) if net_contact_geom_pair is not None else None,
        "second_bounce_pos": second_bounce_pos.tolist() if second_bounce_pos is not None else None,
        "second_bounce_time_s": float(second_bounce_time) if second_bounce_time is not None else None,
        "second_bounce_far_side": bool(second_bounce_pos is not None and second_bounce_pos[0] > NET_X),
    }
    
    # Validate net crossing
    valid_net_cross = is_valid_net_crossing(net_crossing_pos, net_contact_occurred, BALL_RADIUS)
    result["valid_net_cross"] = bool(valid_net_cross)
    
    # Validate event order using strict timestamps: 
    # contact_time < first_bounce_time < net_crossing_time < second_bounce_time
    legal_event_order = False
    if (result["contact"] and result["first_bounce_pos"] is not None and 
        result["net_crossing_pos"] is not None and result["second_bounce_pos"] is not None):
        t_contact = result["contact_time_s"]
        t_first = result["first_bounce_time_s"]
        t_net = result["net_crossing_time_s"]
        t_second = result["second_bounce_time_s"]
        
        if (t_contact is not None and t_first is not None and 
            t_net is not None and t_second is not None):
            legal_event_order = (t_contact < t_first < t_net < t_second)
    
    first_bounce_near_side = result["first_bounce_near_side"]
    second_bounce_far_side = result["second_bounce_far_side"]
    
    result["legal_event_order"] = bool(legal_event_order)
    result["legal_event_order_full"] = bool(
        legal_event_order and first_bounce_near_side and second_bounce_far_side and valid_net_cross
    )
    
    # Use second bounce as landing
    if second_bounce_pos is not None:
        result["landing_pos"] = second_bounce_pos.tolist()
        result["landing_x"] = float(second_bounce_pos[0])
        result["landing_y"] = float(second_bounce_pos[1])
        result["crossed_net"] = bool(second_bounce_pos[0] > NET_X)
        result["landing_valid"] = bool(
            NET_X <= second_bounce_pos[0] <= TABLE_FAR_EDGE_X
            and abs(second_bounce_pos[1]) <= TABLE_WIDTH / 2.0 - BALL_RADIUS
        )
        if result["landing_valid"]:
            landing_xy = second_bounce_pos[:2]
            target = np.array([TARGET_X, TARGET_Y])
            result["landing_error_m"] = float(np.linalg.norm(landing_xy - target))
        else:
            result["landing_error_m"] = None
    else:
        result["landing_pos"] = None
        result["crossed_net"] = False
        result["landing_valid"] = False
        result["landing_error_m"] = None
    
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--phase", choices=["P1C-1", "P1C-2", "full"], default="full",
                       help="P1C-1: fix net contact, P1C-2: optimize landing, full: both")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-runs", type=int, default=None, help="Maximum number of runs")
    args = parser.parse_args()

    print("="*80)
    print(f"P1C SWEEP: {args.phase}")
    print("="*80)

    # P1C-1: Fix net contact (scan normal and timing)
    if args.phase in ["P1C-1", "full"]:
        print("\nPhase 1: Fix net contact")
        print("Scanning: normal_y, normal_z, t_hit, t_post")
        print("Fixed: hit_x=-0.06, swing_y=-0.02")
        
        hit_x_fixed = -0.06
        swing_y_fixed = -0.02
        
        normal_y_values = [-0.06, -0.03, 0.00, 0.03, 0.06]
        normal_z_values = [-0.92, -0.89, -0.86]  # Around current -0.894
        t_hit_values = [0.12, 0.14, 0.16]
        t_post_values = [0.22, 0.24, 0.26]
        
        results = []
        output_path = pathlib.Path(args.output)
        
        if args.resume and output_path.exists():
            with open(output_path) as f:
                data = json.load(f)
                results = data.get("results", [])
            print(f"Resumed from {len(results)} existing results")
        
        # Build completed set
        completed = set()
        for r in results:
            key = (r["desired_normal_y"], r["desired_normal_z"], r["t_hit"], r["t_post"])
            completed.add(key)
        
        total = len(normal_y_values) * len(normal_z_values) * len(t_hit_values) * len(t_post_values)
        count = len(results)
        
        print(f"Total combinations: {total}")
        print(f"Already completed: {len(completed)}")
        print(f"Remaining: {total - len(completed)}")
        print()

        for normal_y in normal_y_values:
            for normal_z in normal_z_values:
                for t_hit in t_hit_values:
                    for t_post in t_post_values:
                        key = (normal_y, normal_z, t_hit, t_post)
                        if key in completed:
                            continue
                        
                        if args.max_runs is not None and count >= args.max_runs:
                            print(f"\nReached max-runs limit ({args.max_runs}), stopping.")
                            break
                        
                        count += 1
                        print(f"[{count}/{total}] normal_y={normal_y:+.2f}, normal_z={normal_z:+.2f}, t_hit={t_hit:.2f}, t_post={t_post:.2f} | ", end="", flush=True)
                        
                        result = run_trajectory(normal_y, normal_z, hit_x_fixed, swing_y_fixed, t_hit, t_post)
                        results.append(result)
                        
                        contact_str = "✓" if result["contact"] else "✗"
                        legal_str = "✓" if result["legal_event_order"] else "✗"
                        net_contact_str = "✗" if result["net_contact_occurred"] else "✓"
                        valid_str = "✓" if result["landing_valid"] else "✗"
                        error_str = f"{result['landing_error_m']:.3f}m" if result.get("landing_error_m") else "N/A"
                        
                        print(f"contact={contact_str} legal={legal_str} net_ok={net_contact_str} valid={valid_str} error={error_str}")
                        
                        # Incremental save
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        with open(output_path, "w") as f:
                            json.dump({
                                "timestamp": datetime.now().isoformat(),
                                "phase": args.phase,
                                "results": results,
                            }, f, indent=2)
                    
                    if args.max_runs is not None and count >= args.max_runs:
                        break
                if args.max_runs is not None and count >= args.max_runs:
                    break
            if args.max_runs is not None and count >= args.max_runs:
                break
    
    # P1C-2: Optimize landing (scan hit_x, swing_y, t_post around best P1C-1 results)
    if args.phase in ["P1C-2", "full"]:
        print("\nPhase 2: Optimize landing position")
        # TODO: Implement P1C-2 after P1C-1 results are analyzed
        
        # Use best parameters from P1C-1 results
        # Best: normal_y=+0.06, normal_z=-0.92, t_hit=0.14 (error=0.238m)
        normal_y_fixed = 0.06
        normal_z_fixed = -0.92
        t_hit_fixed = 0.14
        t_post_values = [0.20, 0.22, 0.24]
        
        # Try to load P1C-1 results to override
        p1c1_candidates = [
            pathlib.Path(args.output).parent / "sweep_p1c_phase1.json",
            pathlib.Path(args.output.replace("p1c", "p1c_phase1")),
        ]
        for p1c1_path in p1c1_candidates:
            if p1c1_path.exists():
                with open(p1c1_path) as f:
                    p1c1_data = json.load(f)
                    p1c1_results = p1c1_data.get("results", [])
                    # Find best result (fully valid, lowest error)
                    best = None
                    for r in p1c1_results:
                        if (r.get("legal_event_order_full") and r.get("valid_net_cross") 
                            and r.get("landing_valid") and r.get("landing_error_m") is not None):
                            if best is None or r["landing_error_m"] < best["landing_error_m"]:
                                best = r
                    if best:
                        normal_y_fixed = best["desired_normal_y"]
                        normal_z_fixed = best["desired_normal_z"]
                        t_hit_fixed = best["t_hit"]
                        print(f"Using P1C-1 best: normal_y={normal_y_fixed}, normal_z={normal_z_fixed}, t_hit={t_hit_fixed}")
                break
        
        hit_x_values = [-0.08, -0.06, -0.04, -0.02]
        swing_y_values = [-0.06, -0.05, -0.04, -0.03, -0.02]
        
        results = []
        output_path = pathlib.Path(args.output)
        
        if args.resume and output_path.exists():
            with open(output_path) as f:
                data = json.load(f)
                results = data.get("results", [])
            print(f"Resumed from {len(results)} existing results")
        
        # Build completed set
        completed = set()
        for r in results:
            key = (r["hit_x_offset"], r["swing_y_offset"], r["t_post"])
            completed.add(key)
        
        total = len(hit_x_values) * len(swing_y_values) * len(t_post_values)
        count = len(results)
        
        print(f"Total combinations: {total}")
        print(f"Already completed: {len(completed)}")
        print(f"Remaining: {total - len(completed)}")
        print()

        for hit_x in hit_x_values:
            for swing_y in swing_y_values:
                for t_post in t_post_values:
                    key = (hit_x, swing_y, t_post)
                    if key in completed:
                        continue
                    
                    if args.max_runs is not None and count >= args.max_runs:
                        print(f"\nReached max-runs limit ({args.max_runs}), stopping.")
                        break
                    
                    count += 1
                    print(f"[{count}/{total}] hit_x={hit_x:+.2f}, swing_y={swing_y:+.2f}, t_post={t_post:.2f} | ", end="", flush=True)
                    
                    result = run_trajectory(normal_y_fixed, normal_z_fixed, hit_x, swing_y, t_hit_fixed, t_post)
                    results.append(result)
                    
                    contact_str = "✓" if result["contact"] else "✗"
                    legal_str = "✓" if result["legal_event_order"] else "✗"
                    net_contact_str = "✗" if result["net_contact_occurred"] else "✓"
                    valid_str = "✓" if result["landing_valid"] else "✗"
                    error_str = f"{result['landing_error_m']:.3f}m" if result.get("landing_error_m") else "N/A"
                    
                    print(f"contact={contact_str} legal={legal_str} net_ok={net_contact_str} valid={valid_str} error={error_str}")
                    
                    # Incremental save
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(output_path, "w") as f:
                        json.dump({
                            "timestamp": datetime.now().isoformat(),
                            "phase": args.phase,
                            "results": results,
                        }, f, indent=2)
                
                if args.max_runs is not None and count >= args.max_runs:
                    break
            if args.max_runs is not None and count >= args.max_runs:
                break

    # Summary
    print("\n" + "="*80)
    print(f"P1C SWEEP SUMMARY ({args.phase})")
    print("="*80)
    
    output_path = pathlib.Path(args.output)
    with open(output_path) as f:
        data = json.load(f)
    results = data.get("results", [])
    
    # Funnel statistics
    total = len(results)
    contact = sum(1 for r in results if r.get("contact"))
    first_bounce = sum(1 for r in results if r.get("first_bounce_pos") is not None)
    near_side = sum(1 for r in results if r.get("first_bounce_near_side"))
    net_cross = sum(1 for r in results if r.get("net_crossing_pos") is not None)
    no_net_contact = sum(1 for r in results if r.get("net_crossing_pos") is not None and not r.get("net_contact_occurred"))
    valid_net = sum(1 for r in results if r.get("valid_net_cross"))
    second_bounce = sum(1 for r in results if r.get("second_bounce_pos") is not None)
    far_side = sum(1 for r in results if r.get("second_bounce_far_side"))
    legal_order = sum(1 for r in results if r.get("legal_event_order"))
    legal_full = sum(1 for r in results if r.get("legal_event_order_full"))
    landing_valid = sum(1 for r in results if r.get("landing_valid"))
    fully_valid = sum(1 for r in results if r.get("legal_event_order_full") and r.get("valid_net_cross") and r.get("landing_valid"))
    error_le_030 = sum(1 for r in results if r.get("landing_error_m") is not None and r["landing_error_m"] <= 0.30)
    
    print(f"总轨迹数:              {total}")
    print(f"  → 击球成功数:        {contact}")
    print(f"  → 近台首弹数:        {first_bounce}")
    print(f"    → 近台侧:          {near_side}")
    print(f"  → 过网数:            {net_cross}")
    print(f"    → 无网接触:        {no_net_contact}")
    print(f"    → 合法过网:        {valid_net}")
    print(f"  → 远台二弹数:        {second_bounce}")
    print(f"    → 远台侧:          {far_side}")
    print(f"  → 时间顺序合法:      {legal_order}")
    print(f"  → 完全合法顺序:      {legal_full}")
    print(f"  → 落点有效:          {landing_valid}")
    print(f"  → 完全合法:          {fully_valid}")
    print(f"  → 误差 ≤ 0.30m:      {error_le_030}")
    print("="*80)
    
    if fully_valid > 0 and error_le_030 > 0:
        print(f"\n✓ P1C 通过！找到 {error_le_030} 条完全合法且误差 ≤ 0.30m 的轨迹")
        valid_results = [r for r in results if r.get("legal_event_order_full") and r.get("valid_net_cross") and r.get("landing_valid") and r.get("landing_error_m") is not None and r["landing_error_m"] <= 0.30]
        valid_results.sort(key=lambda r: r["landing_error_m"])
        print(f"\n最佳结果:")
        r = valid_results[0]
        print(f"  参数: normal_y={r['desired_normal_y']:+.2f}, normal_z={r['desired_normal_z']:+.2f}")
        print(f"        hit_x={r['hit_x_offset']:+.2f}, swing_y={r['swing_y_offset']:+.2f}")
        print(f"        t_hit={r['t_hit']:.2f}, t_post={r['t_post']:.2f}")
        print(f"  落点: [{r['landing_x']:.3f}, {r['landing_y']:.3f}]")
        print(f"  误差: {r['landing_error_m']:.3f}m")
        print(f"  过网高度: {r.get('net_crossing_height', 'N/A')}")
    else:
        print(f"\n✗ P1C 未通过")
        print("\n失败阶段分析:")
        if contact == 0:
            print("  - 击球失败：检查拍面 IK 和击球时序")
        if first_bounce == 0 and contact > 0:
            print("  - 近台弹跳失败：调整出球仰角或初始释放高度")
        if no_net_contact == 0 and net_cross > 0:
            print("  - 触网：继续增加拍面仰角和过网净空")
        if second_bounce == 0 and net_cross > 0:
            print("  - 远台弹跳失败：检查球速、碰撞恢复系数和轨迹仿真时长")
        if landing_valid == 0 and second_bounce > 0:
            print("  - 远台落点偏差：调整 hit_x_offset、t_post 和 normal_y")
    
    print(f"\nResults saved to: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
