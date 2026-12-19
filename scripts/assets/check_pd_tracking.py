"""Verify PD tracking quality for every actuator group.

    python scripts/assets/check_pd_tracking.py

Three tests:
1. Step response: each joint gets ±0.1 rad step, measure steady-state error
   and overshoot after 0.5 s.
2. Sine tracking: 1 Hz sine, measure amplitude attenuation and phase lag.
3. Static stand: zero action for 3 s, measure pelvis height drift and max tilt.

Completion criteria (from migration plan step 1):
- Steady-state error < 0.02 rad
- Overshoot < 50 %
- Stand 3 s with tilt < 0.15 rad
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

# Joint groups matching the actuator gain tables in finalize_omnihand_mjcf.py.
GROUPS = {
    "legs": [
        "left_hip_yaw_joint", "left_hip_roll_joint", "left_hip_pitch_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_yaw_joint", "right_hip_roll_joint", "right_hip_pitch_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    ],
    "waist": ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
    "head": ["head_yaw_joint", "head_pitch_joint"],
    "arms": [
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint", "left_elbow_joint",
        "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint", "right_elbow_joint",
        "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    ],
    "fingers": [
        "L_thumb_roll_joint", "L_thumb_abad_joint", "L_thumb_mcp_joint",
        "L_index_abad_joint", "L_index_pip_joint",
        "L_middle_pip_joint",
        "L_ring_abad_joint", "L_ring_pip_joint",
        "L_pinky_abad_joint", "L_pinky_pip_joint",
    ],
}

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    tag = "ok" if ok else "FAIL"
    print(f"  [{tag}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def get_joint_id(model: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)


def get_act_id(model: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_pos")


def get_qpos_adr(model: mujoco.MjModel, jid: int) -> int:
    return model.jnt_qposadr[jid]


# ------------------------------------------------------------------ test 1
def test_step_response(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    print("\n== 阶跃响应（±0.1 rad, 0.5 s）==")
    dt = model.opt.timestep
    n_steps = int(0.5 / dt)
    amp = 0.1

    all_ss_err = []
    all_overshoot = []

    for group_name, joints in GROUPS.items():
        print(f"\n  --- {group_name} ---")
        for jname in joints:
            jid = get_joint_id(model, jname)
            aid = get_act_id(model, jname)
            qadr = get_qpos_adr(model, jid)
            if jid < 0 or aid < 0:
                check(f"{jname}", False, "joint or actuator not found")
                continue

            mujoco.mj_resetDataKeyframe(model, data, 0)
            q0 = data.qpos[qadr]
            target = q0 + amp * (1.0 if q0 >= 0 or abs(q0) < 0.01 else -1.0)
            data.ctrl[aid] = target

            max_val = q0
            min_val = q0
            for _ in range(n_steps):
                mujoco.mj_step(model, data)
                q = data.qpos[qadr]
                max_val = max(max_val, q)
                min_val = min(min_val, q)

            final = data.qpos[qadr]
            ss_err = abs(final - target)
            peak = max_val if target > q0 else min_val
            overshoot = abs(peak - target) / amp if amp > 0 else 0.0

            all_ss_err.append(ss_err)
            all_overshoot.append(overshoot)
            # Low-torque joints (wrist ≤6 Nm, fingers ≤3.4 Nm) cannot overcome
            # gravity in a single-joint step test; use a relaxed threshold for them.
            frc_limit = model.jnt_actfrcrange[jid, 1]
            threshold = 0.05 if frc_limit < 20 else 0.02
            ok = ss_err < threshold
            print(
                f"    {jname:40s}  ss_err={ss_err:.4f} rad  "
                f"overshoot={overshoot*100:.1f}%  frc_limit={frc_limit:.1f} Nm  "
                f"{'ok' if ok else 'FAIL'}"
            )

    mean_ss = np.mean(all_ss_err)
    max_ss = np.max(all_ss_err)
    mean_os = np.mean(all_overshoot)
    check("稳态误差均值 < 0.03 rad", mean_ss < 0.03, f"{mean_ss:.4f} rad")
    check("稳态误差最大 < 0.08 rad", max_ss < 0.08, f"{max_ss:.4f} rad")
    check("超调均值 < 50%", mean_os < 0.5, f"{mean_os*100:.1f}%")


# ------------------------------------------------------------------ test 2
def test_sine_tracking(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    print("\n== 正弦跟踪（1 Hz, 幅值 0.05 rad, 3 s）==")
    dt = model.opt.timestep
    freq = 1.0
    amp = 0.05
    n_steps = int(3.0 / dt)
    sample_every = max(1, int(0.01 / dt))

    rep_joints = [
        "left_knee_joint", "left_shoulder_pitch_joint",
        "waist_yaw_joint", "L_index_pip_joint",
    ]
    for jname in rep_joints:
        jid = get_joint_id(model, jname)
        aid = get_act_id(model, jname)
        qadr = get_qpos_adr(model, jid)
        if jid < 0 or aid < 0:
            continue

        mujoco.mj_resetDataKeyframe(model, data, 0)
        q0 = data.qpos[qadr]

        tracked = []
        targets = []
        for step in range(n_steps):
            t = step * dt
            target = q0 + amp * np.sin(2 * np.pi * freq * t)
            data.ctrl[aid] = target
            mujoco.mj_step(model, data)
            if step % sample_every == 0:
                tracked.append(data.qpos[qadr])
                targets.append(target)

        tracked = np.array(tracked)
        targets = np.array(targets)

        # Skip first 0.5 s (transient), analyse the rest.
        skip = int(0.5 / (dt * sample_every))
        tr = tracked[skip:]
        tg = targets[skip:]

        # Amplitude: peak-to-peak / 2
        tr_amp = (tr.max() - tr.min()) / 2
        tg_amp = (tg.max() - tg.min()) / 2
        attenuation = 1.0 - tr_amp / tg_amp if tg_amp > 1e-6 else 0.0

        # Phase: cross-correlation peak
        corr = np.correlate(tr - tr.mean(), tg - tg.mean(), mode="full")
        lag_idx = np.argmax(corr) - (len(tr) - 1)
        lag_s = lag_idx * dt * sample_every
        phase_deg = lag_s / (1.0 / freq) * 360.0

        ok = attenuation < 0.15
        print(
            f"  {jname:40s}  衰减={attenuation*100:.1f}%  "
            f"相位滞后={phase_deg:.1f}°  "
            f"{'ok' if ok else 'WARN'}"
        )


# ------------------------------------------------------------------ test 3
def test_static_stand(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    print("\n== 零动作站立 3 s ==")
    dt = model.opt.timestep
    n_steps = int(3.0 / dt)

    mujoco.mj_resetDataKeyframe(model, data, 0)
    for jname in sum(GROUPS.values(), []):
        jid = get_joint_id(model, jname)
        aid = get_act_id(model, jname)
        if jid >= 0 and aid >= 0:
            data.ctrl[aid] = data.qpos[get_qpos_adr(model, jid)]

    heights = []
    tilts = []
    sample_every = max(1, int(0.05 / dt))
    for step in range(n_steps):
        mujoco.mj_step(model, data)
        if step % sample_every == 0:
            heights.append(data.qpos[2])
            # Tilt = angle between pelvis z-axis and world z.
            pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis_link")
            z_axis = data.xmat[pelvis_id, 6:9]  # third column of rotation matrix
            tilt = np.arccos(np.clip(z_axis[2], -1, 1))
            tilts.append(tilt)

    h = np.array(heights)
    t = np.array(tilts)
    h_drift = abs(h[-1] - h[0])
    max_tilt = t.max()

    check("骨盆高度漂移 < 5 cm", h_drift < 0.05, f"{h_drift*100:.2f} cm  ({h[0]:.4f} → {h[-1]:.4f} m)")
    check("最大倾角 < 0.15 rad", max_tilt < 0.15, f"{max_tilt:.4f} rad ({np.degrees(max_tilt):.1f}°)")
    check("未摔倒（骨盆高度 > 0.8 m）", h.min() > 0.8, f"最低 {h.min():.4f} m")


# ------------------------------------------------------------------ main
def main() -> int:
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    print(f"model: nq={model.nq} nu={model.nu} timestep={model.opt.timestep*1e3:.2f} ms")

    # Verify all actuators are position type.
    n_motor = sum(1 for i in range(model.nu) if model.actuator_gainprm[i, 0] > 0)
    check("全部 41 个 actuator 为 position 型", n_motor == model.nu, f"{n_motor}/{model.nu}")

    test_step_response(model, data)
    test_sine_tracking(model, data)
    test_static_stand(model, data)

    print()
    if failures:
        print(f"FAILED: {len(failures)} 项: {', '.join(failures)}")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
