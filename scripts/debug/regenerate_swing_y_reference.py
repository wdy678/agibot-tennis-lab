#!/usr/bin/env python3
"""Regenerate the physical-grasp center reference with different hit_x / swing_y.

The runtime only consumes q_pre / q_hit / q_post joint values (drop_serve.py
loads them directly from the reference JSON).  Editing the ``parameters``
sub-dict alone has no effect; the IK waypoints must be recomputed.

This script re-solves ONLY q_hit and q_post, keeping q_pre unchanged, using
the base JSON's own q_hit/q_post as the IK seed.  Both the strike and the
follow-through waypoints are shifted by the same world-space delta
``(dx, dy) = (hit_x_new - hit_x_base, swing_y_new - swing_y_base)``.  Site
Z, each waypoint's actual normal, and the natural-arm posture floor
``right_shoulder_roll_min_rad = -0.9`` are all preserved.  Because the shift
is relative to the seed's own FK site position, this generator is agnostic
to the ball0 convention originally used to build the base JSON.

Usage:
  python scripts/debug/regenerate_swing_y_reference.py \
      --base=.../center_reference_natural_arm_swingy_...json \
      --hit-x=-0.040,-0.045,-0.050

  python scripts/debug/regenerate_swing_y_reference.py \
      --swing-y=-0.032,-0.034 --hit-x=-0.040,-0.050

Each output is ``center_reference_natural_arm[_swingy_XX][_hitx_YY].json``.
Zero-shift (dx=dy=0) is a control row: the seeds are copied verbatim so the
output IS the baseline (no fresh IK drift on the self-motion manifold).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import mujoco
import numpy as np
from scipy.optimize import minimize

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCENE = ROOT / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_physical_grasp_scene.xml"
BASE_REF = ROOT / "artifacts/drop_serve/physical_grasp/center_reference_natural_arm.json"
OUT_DIR = ROOT / "artifacts/drop_serve/physical_grasp"

sys.path.insert(0, str(ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))
from mujoco_envs.tasks.drop_serve_cfg import BALL_IN_PALM_POS, LEFT_ARM_HOLD_POSE  # noqa: E402

RIGHT_ARM = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
LEFT_ARM = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
]

GRAVITY = 9.81
SHOULDER_ROLL_MIN_RAD = -0.9  # posture_constraints.right_shoulder_roll_min_rad


def _joint_qpos_adr(model, names):
    return np.asarray(
        [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in names],
        dtype=np.int64,
    )


def _palm_ball0(model):
    """Compute ball0 in the physical-grasp scene with the left hand at hold pose."""
    data = mujoco.MjData(model)
    left_adr = _joint_qpos_adr(model, LEFT_ARM)
    for aid in range(model.nu):
        jid = int(model.actuator_trnid[aid, 0])
        data.ctrl[aid] = data.qpos[model.jnt_qposadr[jid]]
    data.qpos[left_adr] = LEFT_ARM_HOLD_POSE
    for j, name in enumerate(LEFT_ARM):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for aid in range(model.nu):
            if int(model.actuator_trnid[aid, 0]) == jid:
                data.ctrl[aid] = LEFT_ARM_HOLD_POSE[j]
                break
    mujoco.mj_forward(model, data)
    palm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "L_palm")
    palm_pos = data.xpos[palm_id].copy()
    palm_mat = data.xmat[palm_id].reshape(3, 3).copy()
    ball0 = palm_pos + palm_mat @ np.asarray(BALL_IN_PALM_POS, dtype=np.float64)
    return ball0


def _solve_waypoint(model, right_adr, site_id, seed, target, target_normal):
    joint_ids = np.asarray(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in RIGHT_ARM], dtype=np.int64
    )
    bounds = model.jnt_range[joint_ids].copy()
    bounds[:, 0] += 0.015
    bounds[:, 1] -= 0.015
    # Natural-arm posture floor on shoulder_roll (joint index 1).
    bounds[1, 0] = max(bounds[1, 0], SHOULDER_ROLL_MIN_RAD)

    dn = np.asarray(target_normal, dtype=np.float64)
    n = np.linalg.norm(dn)
    if n > 1e-12:
        dn = dn / n

    data = mujoco.MjData(model)
    original = data.qpos[right_adr].copy()

    def objective(q):
        data.qpos[right_adr] = q
        mujoco.mj_forward(model, data)
        pos_loss = np.sum((data.site_xpos[site_id] - target) ** 2)
        normal = data.site_xmat[site_id].reshape(3, 3)[:, 1]
        # Match the normal of the *actual seeded pose*.  The JSON metadata
        # normal is only the historical IK request and is not, in general,
        # identical to the normal achieved by the natural-arm retarget.  A
        # squared vector error is quadratic near the solution; the previous
        # (1-dot)^2 objective was quartic near zero and allowed several degrees
        # of unintended face rotation.
        normal_loss = 0.05 * np.sum((normal - dn) ** 2)
        return float(pos_loss + normal_loss + 1e-5 * np.sum((q - seed) ** 2))

    result = minimize(objective, seed, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": 400, "ftol": 1e-11})
    data.qpos[right_adr] = original
    if not result.success and result.fun > 1e-4:
        raise RuntimeError(f"IK failed (fun={result.fun:.2e}): target={target}")
    return result.x.astype(np.float64)


def _site_position(model, right_adr, site_id, q):
    data = mujoco.MjData(model)
    data.qpos[right_adr] = q
    mujoco.mj_forward(model, data)
    return data.site_xpos[site_id].copy(), data.site_xmat[site_id].reshape(3, 3)[:, 1].copy()


def _angle_deg(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--swing-y", type=str, default=None,
                    help="comma-separated swing_y values, e.g. -0.035,-0.040,-0.045")
    ap.add_argument("--hit-x", type=str, default=None,
                    help="comma-separated hit_x values (world X shift on q_hit/q_post)")
    ap.add_argument("--base", type=str, default=str(BASE_REF))
    args = ap.parse_args()
    if args.swing_y is None and args.hit_x is None:
        raise SystemExit("Provide --swing-y and/or --hit-x")

    base = json.loads(pathlib.Path(args.base).read_text())
    params = dict(base["parameters"])
    q_pre = np.asarray(base["q_pre"], dtype=np.float64)
    q_hit_seed = np.asarray(base["q_hit"], dtype=np.float64)
    q_post_seed = np.asarray(base["q_post"], dtype=np.float64)
    old_swing_y = float(params["swing_y"])
    old_hit_x = float(params["hit_x"])

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    right_adr = _joint_qpos_adr(model, RIGHT_ARM)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_racket")
    ball0 = _palm_ball0(model)
    print(f"[gen] ball0 = [{ball0[0]:.4f} {ball0[1]:.4f} {ball0[2]:.4f}]  (reference only)")
    print(f"[gen] base hit_x={old_hit_x:.4f}, swing_y={old_swing_y:.4f}, "
          f"normal_y={params['normal_y']:.4f}")

    p_hit, n_hit = _site_position(model, right_adr, site_id, q_hit_seed)
    p_post, n_post = _site_position(model, right_adr, site_id, q_post_seed)
    print(f"[gen] seeded q_hit  site=[{p_hit[0]:+.4f} {p_hit[1]:+.4f} {p_hit[2]:+.4f}]  "
          f"normal.y={n_hit[1]:+.4f}")
    print(f"[gen] seeded q_post site=[{p_post[0]:+.4f} {p_post[1]:+.4f} {p_post[2]:+.4f}]  "
          f"normal.y={n_post[1]:+.4f}")

    sy_list = ([float(x) for x in args.swing_y.split(",")]
               if args.swing_y else [old_swing_y])
    hx_list = ([float(x) for x in args.hit_x.split(",")]
               if args.hit_x else [old_hit_x])

    for s in sy_list:
        for h in hx_list:
            dy = s - old_swing_y
            dx = h - old_hit_x
            hit_target = p_hit + np.array([dx, dy, 0.0])
            post_target = p_post + np.array([dx, dy, 0.0])
            if abs(dx) < 1e-12 and abs(dy) < 1e-12:
                # Zero-shift control row: return the seeds verbatim so the
                # generated file IS the baseline, not a fresh IK point on
                # the same site position but a subtly rotated face.
                q_hit_new = q_hit_seed.copy()
                q_post_new = q_post_seed.copy()
            else:
                q_hit_new = _solve_waypoint(model, right_adr, site_id,
                                            q_hit_seed, hit_target, n_hit)
                q_post_new = _solve_waypoint(model, right_adr, site_id,
                                             q_post_seed, post_target, n_post)
            p_hit_new, nh = _site_position(model, right_adr, site_id, q_hit_new)
            p_post_new, np_ = _site_position(model, right_adr, site_id, q_post_new)
            hit_pos_err = p_hit_new - hit_target
            post_pos_err = p_post_new - post_target
            hit_normal_err_deg = _angle_deg(nh, n_hit)
            post_normal_err_deg = _angle_deg(np_, n_post)
            if max(np.max(np.abs(hit_pos_err)), np.max(np.abs(post_pos_err))) > 5e-4:
                raise RuntimeError(f"IK position sanity failed for "
                                   f"s swing_y={s:+.4f}, hit_x={h:+.4f}")
            if max(hit_normal_err_deg, post_normal_err_deg) > 0.25:
                raise RuntimeError(f"IK normal sanity failed for "
                                   f"swing_y={s:+.4f}, hit_x={h:+.4f}")
            out = dict(base)
            out["source"] = (f"Natural-posture retarget, hit_x={h:.4f} "
                             f"(dx={dx:+.4f}), swing_y={s:.4f} (dy={dy:+.4f}) "
                             f"from {pathlib.Path(args.base).name}")
            out["parameters"] = {**params, "hit_x": h, "swing_y": s}
            out["q_hit"] = [round(float(x), 5) for x in q_hit_new]
            out["q_post"] = [round(float(x), 5) for x in q_post_new]
            out["generator_validation"] = {
                "world_x_delta_m": float(dx),
                "world_y_delta_m": float(dy),
                "hit_position_error_m": [float(x) for x in hit_pos_err],
                "post_position_error_m": [float(x) for x in post_pos_err],
                "hit_normal_error_deg": hit_normal_err_deg,
                "post_normal_error_deg": post_normal_err_deg,
                "q_pre_unchanged": True,
            }
            out.pop("validation", None)
            tag = ""
            if args.swing_y:
                tag += "_swingy_" + f"{s:+.4f}".replace("+", "p").replace("-", "n").replace(".", "")
            if args.hit_x:
                tag += "_hitx_" + f"{h:+.4f}".replace("+", "p").replace("-", "n").replace(".", "")
            path = OUT_DIR / f"center_reference_natural_arm{tag}.json"
            path.write_text(json.dumps(out, indent=2))
            print(f"[gen] hit_x={h:+.4f} swing_y={s:+.4f} -> {path.name}  "
                  f"hit_err=[{hit_pos_err[0]:+.4f} {hit_pos_err[1]:+.4f} {hit_pos_err[2]:+.4f}]  "
                  f"normal_err={hit_normal_err_deg:.3f}/{post_normal_err_deg:.3f}deg  "
                  f"roll={q_hit_new[1]:+.3f}/{q_post_new[1]:+.3f}")


if __name__ == "__main__":
    main()
