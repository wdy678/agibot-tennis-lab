#!/usr/bin/env python3
"""Verify foot contact observations: forces, CoP, contact flags."""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import mujoco
import numpy as np
from mujoco_envs.adapters import compute_foot_contacts, LEFT_FOOT_BODY, RIGHT_FOOT_BODY


def check(name: str, cond: bool, detail: str = ""):
    status = "✓" if cond else "✗"
    msg = f"  [{status}] {name}"
    if detail:
        msg += f"  {detail}"
    print(msg)
    return cond


def main():
    model = mujoco.MjModel.from_xml_path(
        "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand.xml"
    )
    data = mujoco.MjData(model)

    total_mass = sum(model.body_mass)
    total_weight = total_mass * 9.81

    print("=" * 70)
    print("Foot Contact Verification")
    print("=" * 70)
    print(f"Robot total mass: {total_mass:.2f} kg")
    print(f"Expected weight: {total_weight:.2f} N")
    print()

    left_foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, LEFT_FOOT_BODY)
    right_foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, RIGHT_FOOT_BODY)

    all_pass = True

    # ── Test 1: Standing still, weight conservation ──
    print("Test 1: Standing still (keyframe → step 500, settle)")
    mujoco.mj_resetDataKeyframe(model, data, 0)
    for _ in range(500):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)

    foot = compute_foot_contacts(model, data)
    total_force = foot['left_force'] + foot['right_force']
    weight_error = abs(total_force - total_weight) / total_weight * 100

    all_pass &= check(
        "Both feet have contact",
        foot['left_contact'] and foot['right_contact'],
        f"left={foot['left_contact']}, right={foot['right_contact']}"
    )
    all_pass &= check(
        "Weight conservation (error < 15%, includes dynamics)",
        weight_error < 15.0,
        f"total_force={total_force:.2f} N, error={weight_error:.2f}%"
    )
    all_pass &= check(
        "Left foot force > 0",
        foot['left_force'] > 0,
        f"{foot['left_force']:.2f} N"
    )
    all_pass &= check(
        "Right foot force > 0",
        foot['right_force'] > 0,
        f"{foot['right_force']:.2f} N"
    )
    print()

    # ── Test 2: Contact forces can change ──
    print("Test 2: Contact forces change with motion")
    mujoco.mj_resetDataKeyframe(model, data, 0)

    # Step to establish contact
    for _ in range(300):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)

    foot1 = compute_foot_contacts(model, data)
    force1 = foot1['left_force'] + foot1['right_force']

    # Apply some control to move
    for _ in range(100):
        data.ctrl[19] = 0.1  # left_hip_pitch
        data.ctrl[25] = -0.1  # right_hip_pitch
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)

    foot2 = compute_foot_contacts(model, data)
    force2 = foot2['left_force'] + foot2['right_force']

    all_pass &= check(
        "Contact forces change with motion",
        abs(force1 - force2) > 10.0,  # At least 10 N difference
        f"force1={force1:.2f} N, force2={force2:.2f} N, diff={abs(force1-force2):.2f} N"
    )
    all_pass &= check(
        "Both measurements reasonable (0 < force < 2*weight)",
        0 < force1 < 2 * total_weight and 0 < force2 < 2 * total_weight,
        f"force1={force1:.2f} N, force2={force2:.2f} N"
    )
    print()

    # ── Test 3: CoP movement ──
    print("Test 3: CoP position validity")
    mujoco.mj_resetDataKeyframe(model, data, 0)
    for _ in range(100):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)

    foot = compute_foot_contacts(model, data)

    # CoP should be finite and reasonable (within ~0.2m of foot center)
    all_pass &= check(
        "Left CoP is finite",
        np.all(np.isfinite(foot['left_cop'])),
        f"cop={foot['left_cop']}"
    )
    all_pass &= check(
        "Right CoP is finite",
        np.all(np.isfinite(foot['right_cop'])),
        f"cop={foot['right_cop']}"
    )
    all_pass &= check(
        "Left CoP magnitude < 0.2 m",
        np.linalg.norm(foot['left_cop']) < 0.2,
        f"|cop|={np.linalg.norm(foot['left_cop']):.4f} m"
    )
    all_pass &= check(
        "Right CoP magnitude < 0.2 m",
        np.linalg.norm(foot['right_cop']) < 0.2,
        f"|cop|={np.linalg.norm(foot['right_cop']):.4f} m"
    )
    print()

    # ── Test 4: No contact (robot in air) ──
    print("Test 4: No contact (robot lifted off ground)")
    mujoco.mj_resetDataKeyframe(model, data, 0)
    # Lift robot by raising z
    data.qpos[2] += 0.5
    mujoco.mj_forward(model, data)

    foot = compute_foot_contacts(model, data)

    all_pass &= check(
        "No left contact",
        not foot['left_contact'],
        f"left_contact={foot['left_contact']}"
    )
    all_pass &= check(
        "No right contact",
        not foot['right_contact'],
        f"right_contact={foot['right_contact']}"
    )
    all_pass &= check(
        "Left force = 0",
        foot['left_force'] == 0,
        f"{foot['left_force']:.2f} N"
    )
    all_pass &= check(
        "Right force = 0",
        foot['right_force'] == 0,
        f"{foot['right_force']:.2f} N"
    )
    all_pass &= check(
        "CoP is zero (sentinel)",
        np.all(foot['left_cop'] == 0) and np.all(foot['right_cop'] == 0),
        f"left_cop={foot['left_cop']}, right_cop={foot['right_cop']}"
    )
    all_pass &= check(
        "No NaN in any output",
        not np.isnan(foot['left_force']) and not np.isnan(foot['right_force'])
        and np.all(np.isfinite(foot['left_cop'])) and np.all(np.isfinite(foot['right_cop'])),
    )
    print()

    # ── Summary ──
    print("=" * 70)
    if all_pass:
        print("✓ All checks passed")
    else:
        print("✗ Some checks failed")
    print("=" * 70)

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
