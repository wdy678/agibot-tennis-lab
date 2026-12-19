"""Smoke-check the MuJoCo table-tennis scene: geometry, bounce and racket contact.

Run with the project env:
    python scripts/assets/check_mujoco_pingpong_scene.py

Does not need Isaac Sim. Verifies that
  * a3_pingpong.xml (deploy entry) and a3_pingpong_scene.xml both compile,
  * the robot's qpos layout is unchanged between them,
  * table dimensions match the Isaac Lab procedural asset,
  * the ball bounces off the table with roughly the configured restitution,
  * the ball actually collides with the racket geoms rather than passing through.
"""

from __future__ import annotations

import pathlib
import sys

import mujoco
import numpy as np

MODEL_DIR = (
    pathlib.Path(__file__).resolve().parents[2]
    / "deploy/src/models/bin/cfg/model"
)

# Mirrors source/agibot_tennis_lab/agibot_tennis_lab/assets/table_tennis.py.
TABLE_LENGTH = 2.74
TABLE_WIDTH = 1.525
TABLE_HEIGHT = 0.76
NET_HEIGHT = 0.1525
NET_LENGTH = 1.83
TABLE_NEAR_EDGE_X = 0.60

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def geom_id(model: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)


print("== compile ==")
deploy = mujoco.MjModel.from_xml_path(str(MODEL_DIR / "a3_pingpong.xml"))
scene = mujoco.MjModel.from_xml_path(str(MODEL_DIR / "a3_pingpong_scene.xml"))
check("deploy entry compiles", deploy.nq == 38, f"nq={deploy.nq} nu={deploy.nu}")
check("scene compiles", scene.nq == 45, f"nq={scene.nq} nu={scene.nu}")
check(
    "deploy 'stand' keyframe present",
    mujoco.mj_name2id(deploy, mujoco.mjtObj.mjOBJ_KEY, "stand") >= 0,
)
check(
    "scene 'stand' keyframe present",
    mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_KEY, "stand") >= 0,
)

print("== robot layout preserved ==")
check(
    "actuator count identical",
    deploy.nu == scene.nu,
    f"{deploy.nu} vs {scene.nu}",
)
check(
    "robot qpos[0:38] identical in both keyframes",
    np.allclose(deploy.key_qpos[0], scene.key_qpos[0][:38]),
)
deploy_act = [
    mujoco.mj_id2name(deploy, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(deploy.nu)
]
scene_act = [
    mujoco.mj_id2name(scene, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(scene.nu)
]
check("actuator order identical", deploy_act == scene_act)

print("== table geometry ==")
top = geom_id(scene, "pp_top")
half = scene.geom_size[top]
pos = scene.geom_pos[top] + scene.body_pos[scene.geom_bodyid[top]]
check("top length 2.74", abs(2 * half[0] - TABLE_LENGTH) < 1e-6, f"{2*half[0]:.4f}")
check("top width 1.525", abs(2 * half[1] - TABLE_WIDTH) < 1e-6, f"{2*half[1]:.4f}")
surface_z = pos[2] + half[2]
check("surface height 0.76", abs(surface_z - TABLE_HEIGHT) < 1e-6, f"{surface_z:.4f}")
near_edge = pos[0] - half[0]
check(
    "near edge 0.60 m from robot",
    abs(near_edge - TABLE_NEAR_EDGE_X) < 1e-6,
    f"x={near_edge:.4f}",
)
net = geom_id(scene, "pp_net")
net_half = scene.geom_size[net]
net_pos = scene.geom_pos[net] + scene.body_pos[scene.geom_bodyid[net]]
check(
    "net height 0.1525 above surface",
    abs(2 * net_half[2] - NET_HEIGHT) < 1e-6
    and abs((net_pos[2] - net_half[2]) - TABLE_HEIGHT) < 1e-6,
    f"h={2*net_half[2]:.4f} base={net_pos[2]-net_half[2]:.4f}",
)
check("net length 1.83", abs(2 * net_half[1] - NET_LENGTH) < 1e-6, f"{2*net_half[1]:.4f}")

ball = geom_id(scene, "pingpong_ball")
check("ball radius 0.020", abs(scene.geom_size[ball][0] - 0.020) < 1e-9)
ball_body = scene.geom_bodyid[ball]
check(
    "ball mass 2.7 g",
    abs(scene.body_mass[ball_body] - 0.0027) < 1e-9,
    f"{scene.body_mass[ball_body]*1000:.2f} g",
)

print("== timestep ==")
check(
    "scene runs a finer step than deploy",
    scene.opt.timestep < deploy.opt.timestep,
    f"scene={scene.opt.timestep} deploy={deploy.opt.timestep}",
)
check(
    "deploy timestep still 1 ms",
    abs(deploy.opt.timestep - 0.001) < 1e-12,
    f"{deploy.opt.timestep}",
)

print("== cameras ==")
for cam in ("scene_overview", "table_side", "torso_follow"):
    check(
        f"camera {cam} present",
        mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_CAMERA, cam) >= 0,
    )
check(
    "offscreen framebuffer raised for 720p",
    scene.vis.global_.offwidth >= 1280 and scene.vis.global_.offheight >= 720,
    f"{scene.vis.global_.offwidth}x{scene.vis.global_.offheight}",
)

print("== bounce on table ==")
# Measure restitution by definition, e = -v_after / v_before across the first
# contact. Apex tracking is useless here: when contact goes unstable the ball
# is launched upward and a "high bounce" looks like success.
#
# Drop onto the far half, not the centre: x = 1.97 is the net plane. The far
# half also keeps the ball clear of the robot, which collapses under zero ctrl
# because the actuators are plain torque motors with no PD loop.
data = mujoco.MjData(scene)
mujoco.mj_resetDataKeyframe(scene, data, 0)
ball_qadr = scene.jnt_qposadr[
    mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_JOINT, "pingpong_ball_free")
]
ball_vadr = scene.jnt_dofadr[
    mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_JOINT, "pingpong_ball_free")
]
drop_height = 0.50
drop_x = 1.97 + 0.60
data.qpos[ball_qadr : ball_qadr + 3] = [drop_x, 0.0, TABLE_HEIGHT + drop_height]
data.qpos[ball_qadr + 3 : ball_qadr + 7] = [1, 0, 0, 0]
data.qvel[:] = 0.0

hit_table = False
v_before = None
e_measured = None
penetration = 0.0
contact_z = TABLE_HEIGHT + 0.020  # ball centre height at touch
steps = int(3.0 / scene.opt.timestep)
for _ in range(steps):
    prev_v = data.qvel[ball_vadr + 2]
    touching_before = hit_table_now = False
    for c in range(data.ncon):
        g1, g2 = data.contact[c].geom1, data.contact[c].geom2
        if ball in (g1, g2) and top in (g1, g2):
            touching_before = True
    mujoco.mj_step(scene, data)
    for c in range(data.ncon):
        g1, g2 = data.contact[c].geom1, data.contact[c].geom2
        if ball in (g1, g2) and top in (g1, g2):
            hit_table_now = True
    if hit_table_now:
        hit_table = True
        penetration = max(penetration, contact_z - data.qpos[ball_qadr + 2])
        if v_before is None:
            v_before = prev_v
    if v_before is not None and touching_before and not hit_table_now:
        e_measured = -data.qvel[ball_vadr + 2] / v_before
        break

check("ball contacted the table top", hit_table)
check("bounce completed within 3 s", e_measured is not None)
if e_measured is not None:
    # Measured 0.79..0.87 across 5..100 cm drops when tuning solref. Above 1.0
    # would mean the solver is injecting energy, which is the failure mode this
    # timestep and dampratio were chosen to avoid.
    check(
        "restitution in the measured band",
        0.70 < e_measured < 0.95,
        f"e={e_measured:.3f} (Isaac Lab nominal 0.88)",
    )
    check("no energy injection", e_measured < 1.0, f"e={e_measured:.3f}")
check(
    "penetration stays well under the ball radius",
    penetration < 0.002,
    f"{penetration*1000:.2f} mm of 20 mm radius",
)

print("== racket contact ==")
# Fire the ball at the racket face and confirm a contact pair is generated.
racket_geoms = {
    geom_id(scene, n)
    for n in ("right_racket_collision", "right_racket_handle_collision")
    if geom_id(scene, n) >= 0
}
check("racket collision geoms exist", bool(racket_geoms), f"{len(racket_geoms)} geoms")

data2 = mujoco.MjData(scene)
mujoco.mj_resetDataKeyframe(scene, data2, 0)
mujoco.mj_forward(scene, data2)
racket_site = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_SITE, "right_racket")
target = data2.site_xpos[racket_site].copy()
# Launch from 0.35 m in front along +X, aimed back at the racket.
start = target + np.array([0.35, 0.0, 0.0])
data2.qpos[ball_qadr : ball_qadr + 3] = start
data2.qpos[ball_qadr + 3 : ball_qadr + 7] = [1, 0, 0, 0]
data2.qvel[:] = 0.0
direction = target - start
direction /= np.linalg.norm(direction)
data2.qvel[ball_vadr : ball_vadr + 3] = direction * 3.0

racket_hit = False
min_dist = 1e9
for _ in range(600):
    mujoco.mj_step(scene, data2)
    min_dist = min(
        min_dist, float(np.linalg.norm(data2.qpos[ball_qadr : ball_qadr + 3] - target))
    )
    for c in range(data2.ncon):
        g1, g2 = data2.contact[c].geom1, data2.contact[c].geom2
        if ball in (g1, g2) and (g1 in racket_geoms or g2 in racket_geoms):
            racket_hit = True
            break
    if racket_hit:
        break
check(
    "ball registers contact with the racket",
    racket_hit,
    f"closest approach {min_dist*1000:.0f} mm",
)

print()
if failures:
    print(f"FAILED: {len(failures)} check(s): {', '.join(failures)}")
    sys.exit(1)
print("all checks passed")
