#!/usr/bin/env python3
"""P1 multi-target scripted baseline: reproduce center, search left/right, validate.

Step 1: Reproduce center reference trajectory 10 times, save full config.
Step 2: Search left/center/right targets independently, replay each 10 times.
Step 3: Validate lateral ordering, archive results.
"""

from __future__ import annotations

import json
import argparse
import pathlib
import sys
import csv
from datetime import datetime

import mujoco
import numpy as np
from scipy.optimize import minimize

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

TARGETS = {
    "left":   np.array([2.47, -0.40]),
    "center": np.array([2.47,  0.00]),
    "right":  np.array([2.47, +0.40]),
}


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


def setup_model_and_ids():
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

    return {
        "model": model, "data": data, "cfg": cfg,
        "left_q": left_q, "right_seed": right_seed, "ball0": ball0,
        "left_qpos": left_qpos, "left_act": left_act,
        "right_qpos": right_qpos, "right_act": right_act,
        "finger_qpos": finger_qpos, "finger_act": finger_act,
        "palm_id": palm_id, "racket_site": racket_site,
        "ball_geom": ball_geom, "face_geom": face_geom,
        "table_geom": table_geom, "net_geom": net_geom,
        "weld_id": weld_id, "ball_qpos": ball_qpos, "ball_dof": ball_dof,
    }


def compute_ik_waypoints(ctx, params):
    model, data = ctx["model"], ctx["data"]
    desired_normal = np.array([-0.447, params["normal_y"], params["normal_z"]])
    hit_x = params["hit_x"]
    swing_y = params["swing_y"]
    t_hit = params["t_hit"]
    t_post = params["t_post"]

    q_pre = solve_site_target(
        model, data, ctx["right_qpos"], ctx["racket_site"], ctx["right_seed"],
        ctx["ball0"] + np.array([-0.12, 0.0, -0.20]),
        desired_normal,
    )
    if q_pre is None:
        return None

    q_hit = solve_site_target(
        model, data, ctx["right_qpos"], ctx["racket_site"], q_pre,
        ctx["ball0"] + np.array([hit_x, swing_y, -0.5 * GRAVITY * t_hit**2]),
        desired_normal,
    )
    if q_hit is None:
        return None

    q_post = solve_site_target(
        model, data, ctx["right_qpos"], ctx["racket_site"], q_hit,
        ctx["ball0"] + np.array([hit_x + 0.12, swing_y, -0.5 * GRAVITY * t_post**2]),
        desired_normal,
    )
    if q_post is None:
        return None

    return q_pre, q_hit, q_post


def run_trajectory(ctx, params, target_xy):
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    cfg = ctx["cfg"]

    left_q = ctx["left_q"]
    right_seed = ctx["right_seed"]
    ball0 = ctx["ball0"]
    left_qpos = ctx["left_qpos"]
    left_act = ctx["left_act"]
    right_qpos = ctx["right_qpos"]
    right_act = ctx["right_act"]
    finger_qpos = ctx["finger_qpos"]
    finger_act = ctx["finger_act"]
    palm_id = ctx["palm_id"]
    racket_site = ctx["racket_site"]
    ball_geom = ctx["ball_geom"]
    face_geom = ctx["face_geom"]
    table_geom = ctx["table_geom"]
    net_geom = ctx["net_geom"]
    weld_id = ctx["weld_id"]
    ball_qpos = ctx["ball_qpos"]
    ball_dof = ctx["ball_dof"]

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

    desired_normal = np.array([-0.447, params["normal_y"], params["normal_z"]])
    hit_x = params["hit_x"]
    swing_y = params["swing_y"]
    t_hit = params["t_hit"]
    t_post = params["t_post"]

    q_pre = solve_site_target(
        model, data, right_qpos, racket_site, right_seed,
        ball0 + np.array([-0.12, 0.0, -0.20]),
        desired_normal,
    )
    if q_pre is None:
        return {"success": False, "error": "IK failed for q_pre"}

    q_hit = solve_site_target(
        model, data, right_qpos, racket_site, q_pre,
        ball0 + np.array([hit_x, swing_y, -0.5 * GRAVITY * t_hit**2]),
        desired_normal,
    )
    if q_hit is None:
        return {"success": False, "error": "IK failed for q_hit"}

    q_post = solve_site_target(
        model, data, right_qpos, racket_site, q_hit,
        ball0 + np.array([hit_x + 0.12, swing_y, -0.5 * GRAVITY * t_post**2]),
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

    contact_time = None
    ball_vel_pre = None
    ball_vel_post = None
    released = False
    contact_ended = False
    max_steps = int(4.0 / model.opt.timestep)
    next_control = 0.0
    q_cmd = q_pre.copy()

    first_bounce_pos = None
    first_bounce_time = None
    second_bounce_pos = None
    second_bounce_time = None
    net_crossing_pos = None
    net_crossing_time = None
    net_contact_occurred = False
    prev_ball_pos = None
    prev_ball_time = None
    in_contact_with_table = False

    for _ in range(max_steps):
        now = float(data.time)
        if now >= RELEASE_TIME and not released:
            data.eq_active[weld_id] = 0
            released = True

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

        ball_vel_before = data.qvel[ball_dof:ball_dof + 3].copy()
        mujoco.mj_step(model, data)
        data.qpos[fixed_robot_qpos_mask] = fixed_robot_qpos[fixed_robot_qpos_mask]
        data.qvel[fixed_robot_dof_mask] = 0.0
        mujoco.mj_forward(model, data)
        ball_vel_after = data.qvel[ball_dof:ball_dof + 3].copy()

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

        ball_pos = data.qpos[ball_qpos:ball_qpos + 3].copy()

        table_contact_now = False
        for c_idx in range(data.ncon):
            c = data.contact[c_idx]
            if {int(c.geom1), int(c.geom2)} == {ball_geom, table_geom} and c.dist <= 0.0:
                table_contact_now = True
                break

        if not net_contact_occurred:
            for c_idx in range(data.ncon):
                c = data.contact[c_idx]
                if {int(c.geom1), int(c.geom2)} == {ball_geom, net_geom} and c.dist <= 0.0:
                    net_contact_occurred = True
                    break

        if table_contact_now and not in_contact_with_table:
            if first_bounce_pos is None:
                first_bounce_pos = ball_pos.copy()
                first_bounce_time = float(data.time)
            elif second_bounce_pos is None:
                second_bounce_pos = ball_pos.copy()
                second_bounce_time = float(data.time)

        in_contact_with_table = table_contact_now

        if prev_ball_pos is not None and prev_ball_time is not None and net_crossing_pos is None:
            crossing_pos, crossing_time = interpolate_net_crossing(
                prev_ball_pos, prev_ball_time, ball_pos, float(data.time), NET_X
            )
            if crossing_pos is not None:
                net_crossing_pos = crossing_pos
                net_crossing_time = crossing_time

        prev_ball_pos = ball_pos.copy()
        prev_ball_time = float(data.time)

        if second_bounce_pos is not None:
            break
        if data.qpos[ball_qpos + 2] < 0.01 or data.time >= 4.0:
            break

    result = {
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
        "second_bounce_pos": second_bounce_pos.tolist() if second_bounce_pos is not None else None,
        "second_bounce_time_s": float(second_bounce_time) if second_bounce_time is not None else None,
        "second_bounce_far_side": bool(second_bounce_pos is not None and second_bounce_pos[0] > NET_X),
    }

    valid_net_cross = is_valid_net_crossing(net_crossing_pos, net_contact_occurred, BALL_RADIUS)
    result["valid_net_cross"] = bool(valid_net_cross)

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

    result["legal_event_order"] = bool(legal_event_order)
    result["legal_event_order_full"] = bool(
        legal_event_order and result["first_bounce_near_side"]
        and result["second_bounce_far_side"] and valid_net_cross
    )

    if second_bounce_pos is not None:
        landing_xy = second_bounce_pos[:2]
        result["landing_x"] = float(second_bounce_pos[0])
        result["landing_y"] = float(second_bounce_pos[1])
        result["crossed_net"] = bool(second_bounce_pos[0] > NET_X)
        result["landing_valid"] = bool(
            NET_X <= second_bounce_pos[0] <= TABLE_FAR_EDGE_X
            and abs(second_bounce_pos[1]) <= TABLE_WIDTH / 2.0 - BALL_RADIUS
        )
        if result["landing_valid"]:
            result["landing_error_m"] = float(np.linalg.norm(landing_xy - target_xy))
        else:
            result["landing_error_m"] = None
    else:
        result["landing_x"] = None
        result["landing_y"] = None
        result["crossed_net"] = False
        result["landing_valid"] = False
        result["landing_error_m"] = None

    result["q_pre"] = q_pre.tolist()
    result["q_hit"] = q_hit.tolist()
    result["q_post"] = q_post.tolist()

    return result


def search_target(ctx, target_name, target_xy, search_grid, n_replay=10):
    """Search parameters for a target, return best result and replay stats."""
    print(f"\n{'='*60}")
    print(f"Searching target: {target_name} @ {target_xy.tolist()}")
    print(f"{'='*60}")

    best_result = None
    best_error = float("inf")
    best_params = None
    all_results = []

    for i, params in enumerate(search_grid):
        print(f"  [{i+1}/{len(search_grid)}] ", end="", flush=True)
        result = run_trajectory(ctx, params, target_xy)
        all_results.append({**params, **result})

        if result.get("legal_event_order_full") and result.get("landing_valid"):
            err = result.get("landing_error_m")
            if err is not None and err < best_error:
                best_error = err
                best_result = result
                best_params = params.copy()
                print(f"NEW BEST: error={err:.3f}m")
            else:
                print(f"valid, error={err:.3f}m")
        else:
            tags = []
            if not result["contact"]:
                tags.append("no_contact")
            if not result["valid_net_cross"]:
                tags.append("bad_net")
            if result.get("net_contact_occurred"):
                tags.append("net_touch")
            if not result["legal_event_order"]:
                tags.append("bad_order")
            if not result.get("landing_valid", False):
                tags.append("bad_landing")
            print(f"invalid: {', '.join(tags)}")

    if best_params is None:
        print(f"\n  FAILED: No valid trajectory found for {target_name}")
        return None, None, all_results

    print(f"\n  Best params for {target_name}: {best_params}")
    print(f"  Best error: {best_error:.3f}m")

    replay_results = []
    print(f"\n  Replaying {n_replay} times with frozen params...")
    for i in range(n_replay):
        r = run_trajectory(ctx, best_params, target_xy)
        replay_results.append(r)
        ok = r.get("legal_event_order_full") and r.get("landing_valid") and r.get("landing_error_m") is not None and r["landing_error_m"] <= 0.30
        err_str = f"{r['landing_error_m']:.3f}m" if r.get("landing_error_m") else "N/A"
        land_str = f"[{r.get('landing_x', 0):.3f}, {r.get('landing_y', 0):.3f}]" if r.get("landing_x") else "N/A"
        print(f"    #{i+1}: {'OK' if ok else 'FAIL'} error={err_str} landing={land_str}")

    success_count = sum(
        1 for r in replay_results
        if r.get("legal_event_order_full") and r.get("landing_valid")
        and r.get("landing_error_m") is not None and r["landing_error_m"] <= 0.30
    )

    landing_xs = [r["landing_x"] for r in replay_results if r.get("landing_x") is not None]
    landing_ys = [r["landing_y"] for r in replay_results if r.get("landing_y") is not None]
    errors = [r["landing_error_m"] for r in replay_results if r.get("landing_error_m") is not None]

    stats = {
        "n_replay": n_replay,
        "n_success": success_count,
        "success_rate": success_count / n_replay,
        "landing_x_mean": float(np.mean(landing_xs)) if landing_xs else None,
        "landing_x_std": float(np.std(landing_xs)) if landing_xs else None,
        "landing_y_mean": float(np.mean(landing_ys)) if landing_ys else None,
        "landing_y_std": float(np.std(landing_ys)) if landing_ys else None,
        "error_mean": float(np.mean(errors)) if errors else None,
        "error_std": float(np.std(errors)) if errors else None,
        "error_min": float(np.min(errors)) if errors else None,
        "error_max": float(np.max(errors)) if errors else None,
    }

    failure_reasons = []
    for r in replay_results:
        if not r.get("legal_event_order_full") or not r.get("landing_valid") or r.get("landing_error_m") is None or r["landing_error_m"] > 0.30:
            if not r["contact"]:
                failure_reasons.append("no_contact")
            elif r.get("net_contact_occurred"):
                failure_reasons.append("net_touch")
            elif not r["valid_net_cross"]:
                failure_reasons.append("bad_net_cross")
            elif not r["legal_event_order"]:
                failure_reasons.append("bad_order")
            elif not r.get("landing_valid"):
                failure_reasons.append("off_table")
            elif r.get("landing_error_m", 999) > 0.30:
                failure_reasons.append("error_too_large")
            else:
                failure_reasons.append("unknown")

    stats["failure_reasons"] = failure_reasons
    print(f"\n  Success rate: {stats['success_rate']:.0%}")
    if stats["error_mean"] is not None:
        print(f"  Error: {stats['error_mean']:.3f} +/- {stats['error_std']:.3f}m")

    return best_params, stats, all_results


def build_search_grid(base_params, param_ranges):
    """Build parameter grid from base + ranges."""
    grid = []
    keys = list(param_ranges.keys())

    def recurse(idx, current):
        if idx == len(keys):
            grid.append(current.copy())
            return
        key = keys[idx]
        for val in param_ranges[key]:
            current[key] = val
            recurse(idx + 1, current)

    recurse(0, base_params.copy())
    return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=["reproduce", "search", "full"], default="full")
    parser.add_argument("--n-replay", type=int, default=10)
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR / "p1_multi_target"))
    args = parser.parse_args()

    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ctx = setup_model_and_ids()

    # ===== STEP 1: Reproduce center reference =====
    if args.step in ["reproduce", "full"]:
        print("\n" + "="*80)
        print("STEP 1: Reproduce center reference trajectory")
        print("="*80)

        center_params = {
            "normal_y": 0.06,
            "normal_z": -0.92,
            "hit_x": -0.04,
            "swing_y": -0.03,
            "t_hit": 0.14,
            "t_post": 0.20,
        }

        center_result = run_trajectory(ctx, center_params, TARGETS["center"])
        center_result["parameters"] = center_params
        center_result["target_xy"] = TARGETS["center"].tolist()
        center_result["scene_path"] = str(SCENE)
        center_result["timestep"] = float(ctx["model"].opt.timestep)
        center_result["control_dt"] = CONTROL_DT
        center_result["release_time"] = RELEASE_TIME

        full_config = {
            "timestamp": datetime.now().isoformat(),
            "target_name": "center",
            "target_xy": TARGETS["center"].tolist(),
            "scene_path": str(SCENE),
            "config_path": str(VERIFIED_CONFIG),
            "timestep": float(ctx["model"].opt.timestep),
            "control_dt": CONTROL_DT,
            "release_time": RELEASE_TIME,
            "parameters": center_params,
            "desired_normal": [-0.447, center_params["normal_y"], center_params["normal_z"]],
            "q_pre": center_result["q_pre"],
            "q_hit": center_result["q_hit"],
            "q_post": center_result["q_post"],
            "waypoints": {
                "pre_offset": [-0.12, 0.0, -0.20],
                "hit_offset": [center_params["hit_x"], center_params["swing_y"],
                               -0.5 * GRAVITY * center_params["t_hit"]**2],
                "post_offset": [center_params["hit_x"] + 0.12, center_params["swing_y"],
                                -0.5 * GRAVITY * center_params["t_post"]**2],
            },
            "trajectory_result": {k: v for k, v in center_result.items() if k not in ["q_pre", "q_hit", "q_post"]},
        }

        config_path = output_dir / "center_reference_config.json"
        with open(config_path, "w") as f:
            json.dump(full_config, f, indent=2)
        print(f"  Full config saved to: {config_path}")

        replay_results = []
        print(f"\n  Replaying {args.n_replay} times...")
        for i in range(args.n_replay):
            r = run_trajectory(ctx, center_params, TARGETS["center"])
            replay_results.append(r)
            ok = (r.get("legal_event_order_full") and r.get("landing_valid")
                  and r.get("landing_error_m") is not None and r["landing_error_m"] <= 0.30)
            err_str = f"{r['landing_error_m']:.3f}m" if r.get("landing_error_m") else "N/A"
            land_str = f"[{r.get('landing_x', 0):.3f}, {r.get('landing_y', 0):.3f}]" if r.get("landing_x") else "N/A"
            print(f"    #{i+1}: {'OK' if ok else 'FAIL'} error={err_str} landing={land_str}")

        success_count = sum(
            1 for r in replay_results
            if r.get("legal_event_order_full") and r.get("landing_valid")
            and r.get("landing_error_m") is not None and r["landing_error_m"] <= 0.30
        )
        errors = [r["landing_error_m"] for r in replay_results if r.get("landing_error_m") is not None]
        landing_xs = [r["landing_x"] for r in replay_results if r.get("landing_x") is not None]
        landing_ys = [r["landing_y"] for r in replay_results if r.get("landing_y") is not None]

        reproduce_report = {
            "timestamp": datetime.now().isoformat(),
            "target": "center",
            "target_xy": TARGETS["center"].tolist(),
            "parameters": center_params,
            "n_replay": args.n_replay,
            "n_success": success_count,
            "success_rate": success_count / args.n_replay,
            "landing_x_mean": float(np.mean(landing_xs)) if landing_xs else None,
            "landing_x_std": float(np.std(landing_xs)) if landing_xs else None,
            "landing_y_mean": float(np.mean(landing_ys)) if landing_ys else None,
            "landing_y_std": float(np.std(landing_ys)) if landing_ys else None,
            "error_mean": float(np.mean(errors)) if errors else None,
            "error_std": float(np.std(errors)) if errors else None,
            "replay_details": replay_results,
        }

        reproduce_path = output_dir / "center_reproduce_10x.json"
        with open(reproduce_path, "w") as f:
            json.dump(reproduce_report, f, indent=2)
        print(f"\n  Reproduce report saved to: {reproduce_path}")
        print(f"  Success rate: {success_count}/{args.n_replay}")
        if errors:
            print(f"  Error: {np.mean(errors):.3f} +/- {np.std(errors):.3f}m")

    # ===== STEP 2: Search left/center/right targets =====
    if args.step in ["search", "full"]:
        print("\n" + "="*80)
        print("STEP 2: Multi-target baseline search")
        print("="*80)

        base_params = {"normal_y": 0.06, "normal_z": -0.92, "hit_x": -0.04, "swing_y": -0.03, "t_hit": 0.14, "t_post": 0.20}

        param_ranges = {
            "normal_y": [0.03, 0.06, 0.09],
            "swing_y": [-0.06, -0.04, -0.02, 0.00, 0.02],
            "t_post": [0.18, 0.20, 0.22, 0.24],
        }

        grid = build_search_grid(base_params, param_ranges)
        print(f"Search grid size: {len(grid)}")

        multi_results = {}
        for target_name in ["left", "center", "right"]:
            best_params, stats, all_results = search_target(
                ctx, target_name, TARGETS[target_name], grid, n_replay=args.n_replay
            )
            multi_results[target_name] = {
                "target_xy": TARGETS[target_name].tolist(),
                "best_params": best_params,
                "stats": stats,
                "all_results": all_results,
            }

        multi_path = output_dir / "multi_target_search.json"
        with open(multi_path, "w") as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "search_grid_size": len(grid),
                "results": multi_results,
            }, f, indent=2)
        print(f"\nMulti-target search saved to: {multi_path}")

        csv_path = output_dir / "multi_target_search.csv"
        with open(csv_path, "w", newline="") as f:
            writer = None
            for target_name in ["left", "center", "right"]:
                for r in multi_results[target_name]["all_results"]:
                    flat = {"target": target_name, **r}
                    flat_flat = {}
                    for k, v in flat.items():
                        if isinstance(v, (list, np.ndarray)):
                            flat_flat[k] = json.dumps(v)
                        elif v is None:
                            flat_flat[k] = ""
                        else:
                            flat_flat[k] = v
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=flat_flat.keys())
                        writer.writeheader()
                    writer.writerow(flat_flat)
        print(f"CSV saved to: {csv_path}")

    # ===== STEP 3: Validate and archive =====
    if args.step in ["search", "full"]:
        print("\n" + "="*80)
        print("STEP 3: Validation and archiving")
        print("="*80)

        archive = {
            "timestamp": datetime.now().isoformat(),
            "targets": {},
        }

        all_ok = True
        landing_ys = {}

        for target_name in ["left", "center", "right"]:
            if target_name not in multi_results or multi_results[target_name]["best_params"] is None:
                print(f"  FAIL: {target_name} has no valid trajectory")
                all_ok = False
                continue

            stats = multi_results[target_name]["stats"]
            params = multi_results[target_name]["best_params"]

            if stats["success_rate"] < 1.0:
                print(f"  WARNING: {target_name} success rate {stats['success_rate']:.0%} < 100%")

            if stats["error_mean"] is not None and stats["error_mean"] > 0.30:
                print(f"  FAIL: {target_name} mean error {stats['error_mean']:.3f}m > 0.30m")
                all_ok = False

            landing_ys[target_name] = stats.get("landing_y_mean")
            archive["targets"][target_name] = {
                "target_xy": TARGETS[target_name].tolist(),
                "best_params": params,
                "stats": stats,
            }

        if landing_ys.get("left") is not None and landing_ys.get("center") is not None and landing_ys.get("right") is not None:
            if landing_ys["left"] < landing_ys["center"] < landing_ys["right"]:
                print(f"\n  Lateral order CORRECT: y_left={landing_ys['left']:.3f} < y_center={landing_ys['center']:.3f} < y_right={landing_ys['right']:.3f}")
                archive["lateral_order_valid"] = True
            else:
                print(f"\n  FAIL: Lateral order WRONG: y_left={landing_ys['left']:.3f}, y_center={landing_ys['center']:.3f}, y_right={landing_ys['right']:.3f}")
                archive["lateral_order_valid"] = False
                all_ok = False
        else:
            archive["lateral_order_valid"] = False

        archive_path = output_dir / "p1_multi_target_archive.json"
        with open(archive_path, "w") as f:
            json.dump(archive, f, indent=2)
        print(f"\n  Archive saved to: {archive_path}")

        if all_ok:
            print("\n  P1 MULTI-TARGET BASELINE PASSED")
        else:
            print("\n  P1 MULTI-TARGET BASELINE FAILED")

    return 0


if __name__ == "__main__":
    sys.exit(main())
