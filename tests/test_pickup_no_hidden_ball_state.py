#!/usr/bin/env python3
"""A0 no-hidden-ball-state audit tests (contract §8.1.7).

Three layers: AST source scan, compiled-model scan, runtime rest/force check.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "source" / "agibot_tennis_lab"))

from agibot_tennis_lab.mujoco_envs.tasks.left_hand_pickup import LeftHandPickupEnv
from agibot_tennis_lab.mujoco_envs.pickup import audit


def test_source_audit():
    res = audit.audit_sources()
    assert res["ok"], res["violations"]
    # Every ball qpos/qvel write lives in the reset path.
    for w in res["ball_writes"]:
        assert w["function"] in audit.BALL_WRITE_FUNCS, w
        assert Path(w["file"]) == audit.ENV_PATH, w
    assert res["forbidden_attr"] == []
    assert res["mocap"] == []


def test_model_audit():
    env = LeftHandPickupEnv()
    res = audit.audit_model(env.model)
    assert res["ok"], res["violations"]
    # mjJNT_FREE == 0
    assert res["ball_joint_type"] == 0
    assert res["n_equalities"] == 7  # 1 pelvis weld + 6 mimic
    assert sorted(res["ball_excludes"]) == [
        "pingpong_black_Link", "pingpong_red_Link", "right_hand_pingpong_Link"]


def test_runtime_audit():
    env = LeftHandPickupEnv()
    res = audit.audit_runtime(env, steps=50)
    assert res["ok"], res["checks"]
    assert res["checks"]["xfrc_zero_on_ball"]
    assert res["checks"]["qfrc_applied_zero"]
    assert res["checks"]["ball_resting_translation_m"] <= 2e-3
    assert res["checks"]["ball_resting_quat_dot"] >= 0.999
    assert res["checks"]["parked_ball_distance_m"] >= 1.0


def test_step_does_not_touch_ball_state():
    """Direct behavioural check: 20 open-hand steps move the ball < 2 mm."""
    import numpy as np
    env = LeftHandPickupEnv()
    ball0 = env.data.qpos[env.ball_qadr:env.ball_qadr + 7].copy()
    for _ in range(20):
        action = np.concatenate([env.data.qpos[env.arm_qadr], [0.0]])
        env.step(action)
    ball1 = env.data.qpos[env.ball_qadr:env.ball_qadr + 7].copy()
    assert np.linalg.norm(ball1[:3] - ball0[:3]) <= 2e-3
    assert abs(float(np.dot(ball1[3:7], ball0[3:7]))) >= 0.999


if __name__ == "__main__":
    for fn in list(globals().values()):
        if callable(fn) and getattr(fn, "__name__", "").startswith("test_"):
            fn()
            print("ok", fn.__name__)
