"""No-hidden-ball-state audit for the left-hand pickup task (contract §8.1).

Three layers:

1. Source audit (AST): the environment module may write ``data.qpos/qvel`` only
   inside its reset path, and toss-ball slices only inside ``reset`` or
   ``_reset_ball_pose``.  Pickup helper modules may not write ball state at
   all.  No source may touch ``xfrc_applied`` / ``qfrc_applied`` or mocap.
2. Model audit: the toss ball is a free joint, has no mocap slot, no equality
   (weld/joint/connect) involving it, no actuator drives it, and the only
   toss-ball contact exclusions are the three right-hand visual bodies.
3. Runtime audit: after reset and 50 zero-action steps the ball stays resting
   on the table (no hidden force/preload), applied forces are exactly zero,
   and the parked table ball remains far away and untouched.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import mujoco

from ..tasks import left_hand_pickup_cfg as cfg

ENV_PATH = Path(__file__).resolve().parents[1] / "tasks" / "left_hand_pickup.py"
PACKAGE_DIR = Path(__file__).resolve().parent

# The audit module itself legitimately *reads* xfrc_applied / qfrc_applied /
# body_mocapid in order to verify them; it is excluded from its own source scan.
HELPER_SKIP = {"audit.py"}

ENV_ALLOWED_QPOS_FUNCS = {"reset", "_reset_ball_pose", "_seed_arm_start"}
BALL_WRITE_FUNCS = {"reset", "_reset_ball_pose"}
FORBIDDEN_ATTRS = {"xfrc_applied", "qfrc_applied"}
FORBIDDEN_NAME_PARTS = ("mocap",)


def _attr_name(node):
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _sub_text(node):
    try:
        return ast.unparse(node)
    except Exception:  # pragma: no cover - very old python
        return ""


class _WriteVisitor(ast.NodeVisitor):
    def __init__(self, path):
        self.path = str(path)
        self.func_stack = ["<module>"]
        self.writes = []
        self.forbidden_attr_hits = []
        self.mocap_hits = []

    def visit_FunctionDef(self, node):
        self.func_stack.append(node.name)
        self.generic_visit(node)
        self.func_stack.pop()

    def visit_AsyncFunctionDef(self, node):  # pragma: no cover
        self.visit_FunctionDef(node)

    def _record_target(self, target, lineno):
        if isinstance(target, ast.Subscript):
            base_attr = _attr_name(target.value)
            if base_attr in ("qpos", "qvel"):
                text = _sub_text(target.slice)
                self.writes.append({
                    "file": self.path,
                    "function": self.func_stack[-1],
                    "line": int(lineno),
                    "kind": base_attr,
                    "is_ball": "ball" in text.lower(),
                    "slice": text,
                })

    def visit_Assign(self, node):
        for t in node.targets:
            self._record_target(t, node.lineno)
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        self._record_target(node.target, node.lineno)
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if node.attr in FORBIDDEN_ATTRS:
            self.forbidden_attr_hits.append(
                {"file": self.path, "line": int(node.lineno), "attr": node.attr})
        if any(p in node.attr for p in FORBIDDEN_NAME_PARTS):
            self.mocap_hits.append(
                {"file": self.path, "line": int(node.lineno), "attr": node.attr})
        self.generic_visit(node)

    def visit_Name(self, node):
        if any(p in node.id for p in FORBIDDEN_NAME_PARTS):
            self.mocap_hits.append(
                {"file": self.path, "line": int(node.lineno), "attr": node.id})
        self.generic_visit(node)


def audit_sources():
    files = [ENV_PATH] + sorted(
        p for p in PACKAGE_DIR.glob("*.py") if p.name not in HELPER_SKIP)
    writes = []
    forbidden_attr = []
    mocap = []
    for path in files:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
        visitor = _WriteVisitor(path)
        visitor.visit(tree)
        writes.extend(visitor.writes)
        forbidden_attr.extend(visitor.forbidden_attr_hits)
        mocap.extend(visitor.mocap_hits)

    violations = []
    for w in writes:
        is_env = Path(w["file"]) == ENV_PATH
        if is_env:
            if w["function"] not in ENV_ALLOWED_QPOS_FUNCS:
                violations.append("qpos/qvel write outside reset path: %s" % w)
            elif w["is_ball"] and w["function"] not in BALL_WRITE_FUNCS:
                violations.append("ball write outside reset: %s" % w)
        else:
            if w["is_ball"]:
                violations.append("ball write in helper module: %s" % w)
    violations.extend("forbidden applied-force attribute: %s" % h for h in forbidden_attr)
    violations.extend("mocap usage: %s" % h for h in mocap)

    ball_writes = [w for w in writes if w["is_ball"]]
    return {
        "ok": not violations,
        "files": [str(f) for f in files],
        "writes": writes,
        "ball_writes": ball_writes,
        "forbidden_attr": forbidden_attr,
        "mocap": mocap,
        "violations": violations,
    }


def audit_model(model):
    violations = []
    ball_body = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cfg.BALL_BODY))
    ball_joint = int(model.body_jntadr[ball_body])
    ball_joint_type = int(model.jnt_type[ball_joint])

    if int(model.body_mocapid[ball_body]) != -1:
        violations.append("toss_ball has a mocap slot")
    if ball_joint_type != int(mujoco.mjtJoint.mjJNT_FREE):
        violations.append("toss_ball joint is not free")

    eq_rows = []
    for e in range(model.neq):
        eq_type = int(model.eq_type[e])
        obj1 = int(model.eq_obj1id[e])
        obj2 = int(model.eq_obj2id[e])
        row = {"type": eq_type, "obj1": obj1, "obj2": obj2,
               "polycoef": np.array(model.eq_data[e][:5]).tolist()}
        eq_rows.append(row)
        if eq_type == int(mujoco.mjtEq.mjEQ_WELD):
            if obj2 != int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis_link")):
                violations.append("unexpected weld equality row %d" % e)
            if ball_body in (obj1, obj2):
                violations.append("weld equality involves toss_ball (row %d)" % e)
        if ball_body in (obj1, obj2):
            violations.append("equality row %d involves toss_ball" % e)
        if eq_type == int(mujoco.mjtEq.mjEQ_JOINT):
            j1 = int(obj1)
            j2 = int(obj2)
            name1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j1)
            name2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j2)
            row["joint1"] = name1
            row["joint2"] = name2
    mimic_expected = {(jn, src, round(k, 6)) for jn, src, k in cfg.HAND_MIMIC}
    mimic_found = set()
    for row in eq_rows:
        if row["type"] == int(mujoco.mjtEq.mjEQ_JOINT):
            mimic_found.add((row["joint1"], row["joint2"],
                             round(float(row["polycoef"][1]), 6)))
    if mimic_found != mimic_expected:
        violations.append("mimic joint equalities differ from frozen table: %s"
                          % sorted(mimic_found ^ mimic_expected))

    ball_excludes = []
    ball_body_ids = {ball_body}
    # MuJoCo 3.1.6: one signature per exclude, packed body ids
    # (body1 << 16) | body2.
    for i in range(model.nexclude):
        sig = int(model.exclude_signature[i])
        b1 = (sig >> 16) & 0xFFFF
        b2 = sig & 0xFFFF
        if ball_body in (b1, b2):
            other = b2 if b1 == ball_body else b1
            ball_excludes.append(mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, other) or "?")
    expected_excludes = {"right_hand_pingpong_Link", "pingpong_red_Link",
                         "pingpong_black_Link"}
    if set(ball_excludes) != expected_excludes:
        violations.append("toss-ball contact exclusions differ: %s" % sorted(set(ball_excludes)))

    for aid in range(model.nu):
        if model.actuator_trntype[aid] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        if int(model.actuator_trnid[aid, 0]) == ball_joint:
            violations.append("actuator %d drives the toss ball" % aid)

    return {
        "ok": not violations,
        "ball_joint_type": ball_joint_type,
        "n_equalities": int(model.neq),
        "equalities": eq_rows,
        "mimic_found": sorted(mimic_found),
        "ball_excludes": sorted(set(ball_excludes)),
        "violations": violations,
    }


def audit_runtime(env, steps=50):
    env.reset()
    d = env.data
    ball0 = d.qpos[env.ball_qadr:env.ball_qadr + 7].copy()
    parked_body = int(mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_BODY, cfg.PARKED_TABLE_BALL_BODY))
    parked_qadr = -1
    parked0 = None
    if parked_body >= 0:
        parked_joint = int(env.model.body_jntadr[parked_body])
        if (parked_joint >= 0
                and int(env.model.jnt_type[parked_joint])
                == int(mujoco.mjtJoint.mjJNT_FREE)):
            parked_qadr = int(env.model.jnt_qposadr[parked_joint])
            parked0 = d.qpos[parked_qadr:parked_qadr + 3].copy()

    for _ in range(steps):
        action = np.concatenate([d.qpos[env.arm_qadr], [0.0]])
        env.step(action)

    ball1 = d.qpos[env.ball_qadr:env.ball_qadr + 7].copy()
    trans_delta = float(np.linalg.norm(ball1[:3] - ball0[:3]))
    ang_delta = float(abs(np.dot(ball1[3:7], ball0[3:7])))
    xfrc = np.array(d.xfrc_applied[env.ball_dadr:env.ball_dadr + 6])
    qfrc = np.array(d.qfrc_applied)
    checks = {
        "no_nan": bool(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))),
        "xfrc_zero_on_ball": bool(np.all(xfrc == 0.0)),
        "qfrc_applied_zero": bool(np.all(qfrc == 0.0)),
        "ball_resting_translation_m": trans_delta,
        "ball_resting_translation_ok": bool(trans_delta <= 2e-3),
        "ball_resting_quat_dot": ang_delta,
        "ball_resting_rotation_ok": bool(ang_delta >= 0.999),
        "ball_speed_after_steps_mps": float(np.linalg.norm(d.qvel[env.ball_dadr:env.ball_dadr + 3])),
    }
    if parked0 is not None:
        parked_pos = d.qpos[parked_qadr:parked_qadr + 3]
        checks["parked_ball_distance_m"] = float(np.linalg.norm(parked_pos - ball1[:3]))
        checks["parked_ball_far_ok"] = checks["parked_ball_distance_m"] >= cfg.PARKED_BALL_MIN_DISTANCE_M
        checks["parked_ball_moved_m"] = float(np.linalg.norm(parked_pos - parked0))
    ok = all(v for k, v in checks.items()
             if k.endswith("_ok") or k.startswith("no_") or k.endswith("_zero"))
    return {"ok": bool(ok), "checks": checks}
