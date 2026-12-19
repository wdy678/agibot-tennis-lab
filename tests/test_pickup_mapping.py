#!/usr/bin/env python3
"""A0 mapping/limit tests for the left-hand pickup model (contract §8.1.2/8.1.3).

Asserts the compiled pickup scene resolves by name to the Stage-A inventory
addresses, ranges, PD gains, force limits and mimic equalities.  Addresses are
asserted here only; runtime code resolves everything by name.
"""

import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "source" / "agibot_tennis_lab"))

from agibot_tennis_lab.mujoco_envs.tasks.left_hand_pickup import LeftHandPickupEnv
from agibot_tennis_lab.mujoco_envs.tasks import left_hand_pickup_cfg as cfg
from agibot_tennis_lab.mujoco_envs.pickup import a0_freeze as frz


def test_model_sizes_and_joint_addresses():
    env = LeftHandPickupEnv()
    m = env.model
    assert (m.nq, m.nv, m.nu, m.neq) == (68, 65, 41, 7)
    assert abs(float(m.opt.timestep) - 0.00025) < 1e-12
    for name, qadr, dadr, act in frz.EXPECTED_ARM:
        jid = int(frz._jid(m, name))
        assert int(m.jnt_qposadr[jid]) == qadr, name
        assert int(m.jnt_dofadr[jid]) == dadr, name
        assert frz._actuator_for_joint(m, jid) == act, name
    for name, qadr, dadr, act in frz.EXPECTED_HAND:
        jid = int(frz._jid(m, name))
        assert int(m.jnt_qposadr[jid]) == qadr, name
        assert int(m.jnt_dofadr[jid]) == dadr, name
        assert frz._actuator_for_joint(m, jid) == act, name
    assert env.arm_qadr == [12, 13, 14, 15, 16, 17, 18]
    assert env.hand_qadr == [19, 20, 21, 24, 25, 27, 29, 30, 32, 33]
    assert env.arm_act == [5, 6, 7, 8, 9, 10, 11]
    assert env.hand_act == [31, 32, 33, 34, 35, 36, 37, 38, 39, 40]


def test_joint_ranges():
    env = LeftHandPickupEnv()
    arm_lo_hi = [
        (-2.8798, 2.8798), (-0.0873, 2.6180), (-2.7925, 2.7925),
        (-0.9599, 1.7453), (-2.7925, 2.7925), (-1.6232, 1.6232),
        (-1.6232, 1.6232),
    ]
    hand_lo_hi = [
        (-1.1214, 0.0297), (-0.0454, 1.6423), (-0.8416, 0.0000),
        (0.0000, 0.1641), (0.0000, 1.4835), (0.0000, 1.4835),
        (-0.1693, 0.0000), (0.0000, 1.4835), (-0.1850, 0.0000),
        (0.0000, 1.4835),
    ]
    # Inventory §2 prints 4 decimals; the model carries the exact MJCF values.
    assert np.allclose(env.arm_range, np.array(arm_lo_hi), atol=1e-4)
    assert np.allclose(env.hand_range, np.array(hand_lo_hi), atol=1e-4)
    # PASSIVE mimic joints: thumb pip/dip in [-1.1345, 0], others [0, 1.7541]
    for jn, lo, hi in (
            ("L_thumb_pip_joint", -1.1345, 0.0),
            ("L_thumb_dip_joint", -1.1345, 0.0),
            ("L_index_dip_joint", 0.0, 1.7541),
            ("L_middle_dip_joint", 0.0, 1.7541),
            ("L_ring_dip_joint", 0.0, 1.7541),
            ("L_pinky_dip_joint", 0.0, 1.7541)):
        jid = int(frz._jid(env.model, jn))
        r = env.model.jnt_range[jid]
        assert abs(r[0] - lo) < 1e-3 and abs(r[1] - hi) < 1e-3, jn


def test_actuator_pd_and_force_limits():
    env = LeftHandPickupEnv()
    m = env.model
    for (name, _, _, act), (kp, kv) in zip(frz.EXPECTED_ARM, frz.EXPECTED_ARM_PD):
        assert abs(float(m.actuator_gainprm[act, 0]) - kp) < 1e-9, name
        assert abs(float(-m.actuator_biasprm[act, 2]) - kv) < 1e-9, name
        jid = int(frz._jid(m, name))
        assert int(m.jnt_actfrclimited[jid]) == 1
    for (name, _, _, act), fl in zip(frz.EXPECTED_HAND, frz.EXPECTED_HAND_FORCE):
        assert abs(float(m.actuator_gainprm[act, 0]) - 100.0) < 1e-9, name
        assert abs(float(-m.actuator_biasprm[act, 2]) - 1.0) < 1e-9, name
        jid = int(frz._jid(m, name))
        frc = m.jnt_actfrcrange[jid]
        assert abs(float(frc[0]) + fl) < 1e-6, name
        assert abs(float(frc[1]) - fl) < 1e-6, name


def test_mimic_equalities():
    env = LeftHandPickupEnv()
    m = env.model
    eq_joint = int(mujoco.mjtEq.mjEQ_JOINT)
    for name, qadr, src, factor in frz.EXPECTED_MIMIC:
        jid = int(frz._jid(m, name))
        sid = int(frz._jid(m, src))
        assert int(m.jnt_qposadr[jid]) == qadr
        rows = [e for e in range(m.neq)
                if int(m.eq_type[e]) == eq_joint
                and int(m.eq_obj1id[e]) == jid
                and int(m.eq_obj2id[e]) == sid]
        assert len(rows) == 1, name
        assert abs(float(m.eq_data[rows[0]][1]) - factor) < 1e-9, name
        assert abs(float(m.eq_data[rows[0]][0])) < 1e-12


def test_ball_and_support_geoms():
    env = LeftHandPickupEnv()
    m = env.model
    assert env.ball_qadr == 54
    assert env.ball_dadr == 53
    assert abs(float(m.body_mass[env.ball_body]) - 0.0027) < 1e-9
    assert abs(env.ball_radius - 0.02) < 1e-12
    for name, geom_name in cfg.SUPPORT_GEOMS.items():
        gid_ = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, geom_name))
        assert gid_ >= 0, name
        assert int(m.geom_type[gid_]) == int(mujoco.mjtGeom.mjGEOM_MESH)
    assert env.support_body_ids["thumb"] >= 0
    assert all(b >= 0 for b in env.support_body_ids["opposing"])
    assert env.palm_body >= 0


def test_verify_mapping_module():
    """The full A0 mapping verification must pass on this scene."""
    from agibot_tennis_lab.mujoco_envs.pickup.grasp_candidates import PickupKinematics
    kin = PickupKinematics()
    res = frz.verify_mapping(kin)
    failed = [c["name"] for c in res["checks"] if not c["pass"]]
    assert res["pass"], failed


if __name__ == "__main__":
    for fn in list(globals().values()):
        if callable(fn) and getattr(fn, "__name__", "").startswith("test_"):
            fn()
            print("ok", fn.__name__)
