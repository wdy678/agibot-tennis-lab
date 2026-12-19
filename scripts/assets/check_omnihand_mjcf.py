"""Verify the converted OmniHand MJCF: joints, mimic coupling, and finger range.

    python scripts/assets/check_omnihand_mjcf.py

Checks the things the conversion could plausibly get wrong, rather than just
that the file loads: that every joint the Isaac Lab toss policy drives exists,
that the six mimic followers actually track their driver through the equality
constraints, and that commanding the fingers open and closed moves them.
"""

from __future__ import annotations

import pathlib
import sys

import mujoco
import numpy as np

MODEL = (
    pathlib.Path(__file__).resolve().parents[2]
    / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand.xml"
)

BALANCE = [
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]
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
MIMIC = [
    ("L_thumb_pip_joint", "L_thumb_mcp_joint", 1.33),
    ("L_thumb_dip_joint", "L_thumb_mcp_joint", 1.3),
    ("L_index_dip_joint", "L_index_pip_joint", 1.097),
    ("L_middle_dip_joint", "L_middle_pip_joint", 1.097),
    ("L_ring_dip_joint", "L_ring_pip_joint", 1.097),
    ("L_pinky_dip_joint", "L_pinky_pip_joint", 1.097),
]

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        failures.append(name)


print("== 加载 ==")
model = mujoco.MjModel.from_xml_path(str(MODEL))
data = mujoco.MjData(model)
check("模型编译", True, f"nq={model.nq} nv={model.nv} nu={model.nu} neq={model.neq}")
check("有 stand keyframe", mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand") >= 0)
check("浮动基座", model.nq == model.njnt + 6, f"nq={model.nq} njnt={model.njnt}")

print("\n== 策略需要的 32 个关节 ==")
missing = [
    j for j in BALANCE + LEFT_ARM + FINGERS
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) < 0
]
check("15 平衡 + 7 左臂 + 10 手指齐全", not missing, f"缺失: {missing}" if missing else "32/32")

print("\n== actuator ==")
check("actuator 数 = 31 本体 + 10 手指", model.nu == 41, f"nu={model.nu}")
finger_act = [
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{j}_pos") for j in FINGERS
]
check("10 个手指 actuator 存在", all(a >= 0 for a in finger_act))

print("\n== mimic 耦合（关键：MuJoCo 没有 mimic，靠 equality 约束）==")
check("equality 约束数 = 6", model.neq == 6, f"neq={model.neq}")
mujoco.mj_resetDataKeyframe(model, data, 0)
# Drive each mimic driver and see whether its follower tracks the multiplier.
for follower, driver, mult in MIMIC:
    fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, follower)
    did = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, driver)
    if fid < 0 or did < 0:
        check(f"{follower} <- {driver}", False, "关节不存在")
        continue
    mujoco.mj_resetDataKeyframe(model, data, 0)
    lo, hi = model.jnt_range[did]
    target = 0.6 * hi if hi > 0 else 0.6 * lo
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{driver}_pos")
    if aid >= 0:
        data.ctrl[aid] = target
    # Let the constraint settle.
    for _ in range(3000):
        mujoco.mj_step(model, data)
    dv = data.qpos[model.jnt_qposadr[did]]
    fv = data.qpos[model.jnt_qposadr[fid]]
    expected = mult * dv
    err = abs(fv - expected)
    check(
        f"{follower} = {mult} x {driver}",
        err < 0.05,
        f"driver={dv:+.4f} follower={fv:+.4f} 期望={expected:+.4f} 误差={err:.4f}",
    )

print("\n== 手指开合 ==")
mujoco.mj_resetDataKeyframe(model, data, 0)
closed = {}
for j in FINGERS:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)
    lo, hi = model.jnt_range[jid]
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{j}_pos")
    data.ctrl[aid] = hi if abs(hi) > abs(lo) else lo
    closed[j] = (jid, lo, hi)
for _ in range(4000):
    mujoco.mj_step(model, data)
moved = 0
for j, (jid, lo, hi) in closed.items():
    q = data.qpos[model.jnt_qposadr[jid]]
    if abs(q) > 0.05:
        moved += 1
check("指令闭合后手指有运动", moved >= 8, f"{moved}/10 个关节位移 > 0.05 rad")

print("\n== stand 位姿 ==")
mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)
pelvis_z = data.qpos[2]
check(
    "骨盆高度接近 a3_pingpong 的 1.068 m",
    0.95 < pelvis_z < 1.15,
    f"{pelvis_z:.4f} m",
)
ncon = data.ncon
deepest = min((data.contact[c].dist for c in range(ncon)), default=0.0)
check("初始无显著穿透", deepest > -0.005, f"最深 {deepest*1000:.2f} mm, {ncon} 个接触")

print("\n== L_palm 坐标系（Isaac Lab 按名字引用，放球和观测都用它）==")
palm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "L_palm")
check("L_palm body 存在", palm_id >= 0, "fusestatic=false 才保得住")

print("\n== 右手球拍（与 a3_pingpong.xml 对齐）==")
# Check collision geoms exist
racket_collision_geoms = [
    "right_hand_palm_collision",
    "right_hand_finger_collision",
    "right_hand_thumb_collision",
    "right_racket_collision",
    "right_racket_handle_collision",
]
for geom_name in racket_collision_geoms:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    check(f"碰撞几何 {geom_name} 存在", gid >= 0)

# Check right_racket site exists
racket_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_racket")
check("right_racket site 存在", racket_site_id >= 0)

# Check sensors exist
for sensor_name in [
    "right_racket_framepos",
    "right_racket_framequat",
    "right_racket_framelinvel",
    "right_racket_frameangvel",
]:
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name)
    check(f"传感器 {sensor_name} 存在", sid >= 0)

# Verify racket position matches a3_pingpong.xml
# Load the pingpong model to compare
pingpong_model_path = MODEL.parent.parent / "model" / "a3_pingpong.xml"
if pingpong_model_path.exists():
    pingpong_model = mujoco.MjModel.from_xml_path(str(pingpong_model_path))
    pingpong_data = mujoco.MjData(pingpong_model)
    mujoco.mj_resetDataKeyframe(pingpong_model, pingpong_data, 0)
    mujoco.mj_forward(pingpong_model, pingpong_data)
    pingpong_racket_id = mujoco.mj_name2id(
        pingpong_model, mujoco.mjtObj.mjOBJ_SITE, "right_racket"
    )
    if pingpong_racket_id >= 0:
        pingpong_racket_pos = pingpong_data.site_xpos[pingpong_racket_id].copy()
        # Get OmniHand racket position
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        omnihand_racket_pos = data.site_xpos[racket_site_id].copy()
        pos_diff = float(np.linalg.norm(pingpong_racket_pos - omnihand_racket_pos))
        check(
            "球拍位置与 a3_pingpong.xml 一致",
            pos_diff < 1e-6,
            f"差异 {pos_diff*1000:.6f} mm",
        )
    else:
        check("a3_pingpong.xml 有 right_racket site", False)
else:
    check("a3_pingpong.xml 存在", False, str(pingpong_model_path))

print("\n== 场景（含球与球桌）==")
scene_path = MODEL.with_name("a3_omnihand_scene.xml")
if not scene_path.exists():
    check("场景文件存在", False, str(scene_path))
else:
    scene = mujoco.MjModel.from_xml_path(str(scene_path))
    sdata = mujoco.MjData(scene)
    check(
        "场景编译",
        True,
        f"nq={scene.nq} nv={scene.nv} nu={scene.nu} ngeom={scene.ngeom}",
    )
    check(
        "机器人 qpos 布局不变（qpos[0:54]）",
        scene.nq == model.nq + 14,
        f"场景 nq={scene.nq}, 本体 nq={model.nq}, 两个球各 7",
    )
    check(
        "actuator 数与本体一致",
        scene.nu == model.nu,
        f"{scene.nu} vs {model.nu}",
    )
    for name in ("toss_ball", "pp_top", "pp_net"):
        gid = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_GEOM, name)
        check(f"几何 {name} 存在", gid >= 0)
    # Toss ball parameters must stay distinct from the strike ball's.
    tb = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_GEOM, "toss_ball")
    sb = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_GEOM, "pingpong_ball")
    if tb >= 0 and sb >= 0:
        check(
            "抛球用球摩擦高于击球用球（掌中不滑）",
            scene.geom_friction[tb][0] > scene.geom_friction[sb][0],
            f"toss {scene.geom_friction[tb][0]:.2f} vs strike {scene.geom_friction[sb][0]:.2f}",
        )
    mujoco.mj_resetDataKeyframe(scene, sdata, 0)
    mujoco.mj_forward(scene, sdata)
    deepest_s = min((sdata.contact[c].dist for c in range(sdata.ncon)), default=0.0)
    check(
        "场景 stand 位姿无显著穿透",
        deepest_s > -0.005,
        f"最深 {deepest_s*1000:.2f} mm, {sdata.ncon} 个接触",
    )
    # Is the toss ball actually sitting in the palm?
    bj = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_JOINT, "toss_ball_free")
    bq = scene.jnt_qposadr[bj]
    spalm = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_BODY, "L_palm")
    gap = float(np.linalg.norm(sdata.qpos[bq : bq + 3] - sdata.xpos[spalm]))
    check(
        "球在 L_palm 附近",
        gap < 0.12,
        f"球心到掌心 {gap*100:.1f} cm（抓取偏移标称 7.1 cm）",
    )
    # The Isaac Lab config notes the toss-ready palm sits near world
    # (0.22, 0.26, 1.16); an independent match validates the converted geometry.
    palm_w = sdata.xpos[spalm]
    check(
        "抛球准备位姿掌心与 Isaac Lab 注释一致",
        bool(np.allclose(palm_w, [0.22, 0.26, 1.16], atol=0.02)),
        f"实测 {np.round(palm_w, 4)} vs 注释 (0.22, 0.26, 1.16)",
    )

    print("\n== 球在掌中能否停住（抛球的前提）==")
    # Weld equality: the scene locks the ball to L_palm via a <weld> constraint.
    weld_id = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_weld")
    check("grasp_weld equality 存在", weld_id >= 0, f"neq={scene.neq}")
    # Hold the arm and fingers at the keyframe pose and simulate 0.5 s.
    mujoco.mj_resetDataKeyframe(scene, sdata, 0)
    targets = {}
    for jname in LEFT_ARM + FINGERS:
        aid = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{jname}_pos")
        jid = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if aid >= 0 and jid >= 0:
            targets[aid] = sdata.qpos[scene.jnt_qposadr[jid]]
    for aid, val in targets.items():
        sdata.ctrl[aid] = val
    mujoco.mj_forward(scene, sdata)
    # Measure drift in the PALM'S LOCAL FRAME, not world frame. The arm moves
    # under gravity/PD control, so world-frame drift is dominated by palm motion.
    # What matters is whether the ball slips relative to the palm.
    ball_body = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_BODY, "toss_ball")
    palm_mat0 = sdata.xmat[spalm].reshape(3, 3).copy()
    palm_pos0 = sdata.xpos[spalm].copy()
    ball_pos0 = sdata.xpos[ball_body].copy()
    local_offset0 = palm_mat0.T @ (ball_pos0 - palm_pos0)
    for _ in range(int(0.5 / scene.opt.timestep)):
        mujoco.mj_step(scene, sdata)
    palm_mat_f = sdata.xmat[spalm].reshape(3, 3)
    palm_pos_f = sdata.xpos[spalm]
    ball_pos_f = sdata.xpos[ball_body]
    local_offset_f = palm_mat_f.T @ (ball_pos_f - palm_pos_f)
    slip = float(np.linalg.norm(local_offset_f - local_offset0))
    check("0.5 s 后球在掌心中无滑动", slip < 0.01, f"局部偏移变化 {slip*1000:.2f} mm")
    # Weld release: toggle eq_active off and verify the ball detaches.
    if weld_id >= 0:
        sdata.eq_active[weld_id] = False
        pos_before_release = sdata.qpos[bq : bq + 3].copy()
        for _ in range(int(0.3 / scene.opt.timestep)):
            mujoco.mj_step(scene, sdata)
        fall = float(np.linalg.norm(sdata.qpos[bq : bq + 3] - pos_before_release))
        check("关闭 weld 后球自由下落", fall > 0.01, f"0.3 s 位移 {fall*100:.1f} cm")
        sdata.eq_active[weld_id] = True  # restore for any subsequent checks

print()
if failures:
    print(f"FAILED: {len(failures)} 项: {', '.join(failures)}")
    sys.exit(1)
print("全部通过")
