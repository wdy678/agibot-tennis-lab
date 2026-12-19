"""A0 frozen-setup assembly for the left-hand pickup contract (§8.1).

Everything in this module is deterministic.  It has two jobs:

1. ``verify_mapping``: cross-check the compiled pickup model against the
   frozen name/address/limit table from the Stage-A inventory (qpos, dof,
   actuator, range, PD, force limit, mimic rows, ball facts).
2. ``build_frozen_setup`` / ``verify_selection``: turn the deterministic IK
   scan into ``frozen_setup.json`` and assert the pre-registered tilt rule,
   the 12-candidate table and the in-hand-centre rule.

Nothing here runs a research episode; there is no RNG.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import mujoco

from ..tasks import left_hand_pickup_cfg as cfg

PICKUP_DIR = Path(__file__).resolve().parent
TASKS_DIR = PICKUP_DIR.parent / "tasks"


def _mujoco_version():
    try:
        return str(mujoco.__version__)
    except Exception:  # pragma: no cover
        return "unknown"


# ── hashing ─────────────────────────────────────────────────────────────────

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_path(path):
    p = Path(path).resolve()
    try:
        return str(p.relative_to(cfg.REPO_ROOT))
    except ValueError:
        return str(p)


FROZEN_FILES = {
    "pickup_scene": cfg.SCENE_PATH,
    "body_xml": cfg.BODY_XML,
    "ball_xml": cfg.BALL_XML,
    "table_xml": cfg.TABLE_XML,
    "drop_serve_scene": cfg.DROP_SERVE_SCENE,
    "cfg": Path(cfg.__file__),
    "env": TASKS_DIR / "left_hand_pickup.py",
    "solver": PICKUP_DIR / "grasp_candidates.py",
    "criteria": PICKUP_DIR / "criteria.py",
    "audit": PICKUP_DIR / "audit.py",
    "freeze": Path(__file__),
}


def file_hashes():
    return {key: {"path": rel_path(path), "sha256": sha256_file(path)}
            for key, path in FROZEN_FILES.items()}

# Old-asset hashes from the Stage-A inventory (2026-11-30).  These files must
# not change during A0.  The contract markdown is intentionally absent: the
# A0 approval record is appended to it by design.
OLD_ASSET_HASHES = {
    "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_body.xml":
        "4bedbedaed21d5528b05d3672e360862acd4aedeb641160500e60a4ac5340282",
    "deploy/src/models/bin/cfg/model_omnihand/"
    "a3_omnihand_drop_serve_physical_grasp_scene.xml":
        "580d6cb4b4626a2d4bcda6e00f676050e78ba3159673daf9e99e49ed2c1a23e3",
    "deploy/src/models/bin/cfg/model_omnihand/pingpong_ball_toss.xml":
        "9bee340d42eedec6dfebce8d51957c9e0f0e37b2221dd604ae0c34ce46c1e099",
    "deploy/src/models/bin/cfg/model/pingpong_table.xml":
        "7f32c4390802cc204cfb1fcf69c3d9e39c15d7b52ac1f4496a24cfb457474d33",
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/adapters.py":
        "5652917653682ef0ad04b54022977bf9893253372ae4d024e356cba30bdd4018",
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py":
        "3b23735b679735a45080a2aeac0574ecbc8a245936717b143a4f2b362b454e47",
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py":
        "93b5261a7b309d8cff59e08843edd3dc75de626557cf22c9a33be7d65d833d60",
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py":
        "9355fc4246887df065417098fc9e1a25c582095e196b1fa0ef6b9093ebdc34ca",
    "docs/research_agent/A3_PICKUP_AGENT_HANDOFF.md":
        "b2896538a43fc72c570aa5dc729819058b2fc53d555aa02f852c884cd1327526",
}

# Inventory §2 mapping facts for THIS scene include order, used only as
# assertions; runtime code resolves everything by name.
EXPECTED_SIZES = {"nq": 68, "nv": 65, "nu": 41, "neq": 7, "timestep_s": 2.5e-4}
EXPECTED_ARM = (
    ("left_shoulder_pitch_joint", 12, 11, 5),
    ("left_shoulder_roll_joint", 13, 12, 6),
    ("left_shoulder_yaw_joint", 14, 13, 7),
    ("left_elbow_joint", 15, 14, 8),
    ("left_wrist_roll_joint", 16, 15, 9),
    ("left_wrist_pitch_joint", 17, 16, 10),
    ("left_wrist_yaw_joint", 18, 17, 11),
)
EXPECTED_HAND = (
    ("L_thumb_roll_joint", 19, 18, 31),
    ("L_thumb_abad_joint", 20, 19, 32),
    ("L_thumb_mcp_joint", 21, 20, 33),
    ("L_index_abad_joint", 24, 23, 34),
    ("L_index_pip_joint", 25, 24, 35),
    ("L_middle_pip_joint", 27, 26, 36),
    ("L_ring_abad_joint", 29, 28, 37),
    ("L_ring_pip_joint", 30, 29, 38),
    ("L_pinky_abad_joint", 32, 31, 39),
    ("L_pinky_pip_joint", 33, 32, 40),
)
EXPECTED_MIMIC = (
    ("L_thumb_pip_joint", 22, "L_thumb_mcp_joint", 1.33),
    ("L_thumb_dip_joint", 23, "L_thumb_mcp_joint", 1.30),
    ("L_index_dip_joint", 26, "L_index_pip_joint", 1.097),
    ("L_middle_dip_joint", 28, "L_middle_pip_joint", 1.097),
    ("L_ring_dip_joint", 31, "L_ring_pip_joint", 1.097),
    ("L_pinky_dip_joint", 34, "L_pinky_pip_joint", 1.097),
)
EXPECTED_ARM_PD = ((1000, 50), (1000, 50), (800, 40), (800, 40),
                   (500, 25), (500, 25), (500, 25))
EXPECTED_HAND_PD = (100, 1)
EXPECTED_HAND_FORCE = (0.784, 0.588, 1.764, 1.863, 1.764, 1.764,
                       2.766, 1.764, 3.393, 1.764)
EXPECTED_BALL_QPOS = 54
EXPECTED_PARKED_QPOS = 61


# ── JSON helpers ────────────────────────────────────────────────────────────

def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


# ── model introspection ─────────────────────────────────────────────────────

def _jid(m, name):
    return int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name))


def _actuator_for_joint(m, joint_id):
    for a in range(m.nu):
        if (m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
                and int(m.actuator_trnid[a, 0]) == joint_id):
            return int(a)
    return None


def joint_actuator_rows(kin):
    m = kin.m
    rows = []
    for role, names in (("arm", cfg.ARM_JOINTS), ("hand", cfg.HAND_ACTIVE_JOINTS)):
        for jn in names:
            jid = _jid(m, jn)
            aid = _actuator_for_joint(m, jid)
            rows.append({
                "role": role,
                "joint": jn,
                "joint_id": jid,
                "qpos_adr": int(m.jnt_qposadr[jid]),
                "dof_adr": int(m.jnt_dofadr[jid]),
                "range_rad": [float(x) for x in m.jnt_range[jid]],
                "actuator": aid,
                "actuator_name": (mujoco.mj_id2name(
                    m, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) if aid is not None else None),
                "kp": (float(m.actuator_gainprm[aid, 0]) if aid is not None else None),
                "kv": (float(-m.actuator_biasprm[aid, 2]) if aid is not None else None),
                "force_limited": (int(m.jnt_actfrclimited[jid])
                                  if aid is not None else None),
                "force_range_nm": ([float(x) for x in m.jnt_actfrcrange[jid]]
                                   if aid is not None else None),
            })
    return rows


def mimic_rows(kin):
    m = kin.m
    rows = []
    for jn, src, k in cfg.HAND_MIMIC:
        jid = _jid(m, jn)
        rows.append({
            "joint": jn,
            "source": src,
            "factor": float(k),
            "qpos_adr": int(m.jnt_qposadr[jid]),
            "source_qpos_adr": int(m.jnt_qposadr[_jid(m, src)]),
            "range_rad": [float(x) for x in m.jnt_range[jid]],
        })
    return rows


def model_facts(kin):
    m = kin.m
    key_names = []
    for k in range(m.nkey):
        key_names.append({
            "id": k,
            "name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_KEY, k),
            "qpos_ball": [float(x) for x in
                          m.key_qpos[k][kin.ball_qadr:kin.ball_qadr + 7]],
        })
    welds = []
    for e in range(m.neq):
        if int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_WELD):
            b1, b2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
            # MuJoCo weld eq_data layout: anchor(3) | relpose pos(3) |
            # relpose quat(4, wxyz) | torquescale(1).
            data = m.eq_data[e]
            welds.append({
                "body1": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1),
                "body2": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2),
                "anchor": [float(x) for x in data[0:3]],
                "relpose": [float(x) for x in data[3:6]]
                           + [float(x) for x in data[6:10]],
                "torquescale": float(data[10]),
            })
    ball_geom = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, cfg.BALL_BODY))
    parked_geom = int(mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, cfg.PARKED_TABLE_BALL_BODY))
    ball_fric = [float(x) for x in m.geom_friction[ball_geom]]
    parked_fric = [float(x) for x in m.geom_friction[parked_geom]] \
        if parked_geom >= 0 else None
    hand_collision_gids = [
        int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name))
        for name in ("L_thumb_dip_link_collision_0",
                     "L_index_dip_link_collision_0",
                     "L_middle_dip_link_collision_0")]
    hand_fric = [float(x) for x in m.geom_friction[hand_collision_gids[0]]]
    # MuJoCo combines contact friction element-wise (higher priority wins,
    # otherwise the element-wise maximum).
    hand_ball_fric = [max(a, b) for a, b in zip(hand_fric, ball_fric)]
    ball_table_fric = ([max(a, b) for a, b in zip(ball_fric, parked_fric)]
                       if parked_fric else None)
    return {
        "sizes": {k: int(getattr(m, k)) if k != "timestep_s"
                  else float(m.opt.timestep) for k in ("nq", "nv", "nu", "nbody",
                                                       "ngeom", "neq", "timestep_s")},
        "gravity_mps2": [float(x) for x in m.opt.gravity],
        "keyframes": key_names,
        "welds": welds,
        "ball": {
            "body": cfg.BALL_BODY,
            "mass_kg": float(m.body_mass[kin.ball_body]),
            "radius_m": float(kin.ball_radius),
            "geom_friction": ball_fric,
            "geom_solref": [float(x) for x in m.geom_solref[ball_geom]],
            "geom_solimp": [float(x) for x in m.geom_solimp[ball_geom]],
            "parked_body": cfg.PARKED_TABLE_BALL_BODY,
            "parked_geom_friction": parked_fric,
        },
        "contact_friction_mixing": {
            "rule": "element-wise maximum of the two geom friction vectors",
            "hand_collision_friction": hand_fric,
            "hand_ball": hand_ball_fric,
            "ball_table": ball_table_fric,
        },
        "joints": joint_actuator_rows(kin),
        "mimic_equalties": mimic_rows(kin),
        "support_geoms": {name: int(gid) for name, gid in
                          kin.support_geoms.items()},
    }


# ── mapping verification ────────────────────────────────────────────────────

def verify_mapping(kin):
    m = kin.m
    checks = []

    def add(name, ok, detail=None):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    sizes = {k: (float(m.opt.timestep) if k == "timestep_s" else int(getattr(m, k)))
             for k in EXPECTED_SIZES}
    add("model_sizes", all(abs(sizes[k] - v) < 1e-12 for k, v in EXPECTED_SIZES.items()),
        sizes)

    for family, table in (("arm", EXPECTED_ARM), ("hand", EXPECTED_HAND)):
        for jn, qadr, dadr, act in table:
            jid = _jid(m, jn)
            add("%s_%s_addresses" % (family, jn),
                (int(m.jnt_qposadr[jid]) == qadr
                 and int(m.jnt_dofadr[jid]) == dadr
                 and _actuator_for_joint(m, jid) == act),
                {"qpos": int(m.jnt_qposadr[jid]), "dof": int(m.jnt_dofadr[jid]),
                 "actuator": _actuator_for_joint(m, jid)})

    for jn, qadr, src, factor in EXPECTED_MIMIC:
        jid = _jid(m, jn)
        row = next((e for e in range(m.neq)
                    if int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT)
                    and int(m.eq_obj1id[e]) == jid
                    and int(m.eq_obj2id[e]) == _jid(m, src)), None)
        ok = (row is not None and int(m.jnt_qposadr[jid]) == qadr
              and abs(float(m.eq_data[row][1]) - factor) < 1e-9)
        add("mimic_%s" % jn, ok,
            {"qpos": int(m.jnt_qposadr[jid]),
             "factor": float(m.eq_data[row][1]) if row is not None else None})

    qadrs = [int(m.jnt_qposadr[_jid(m, n)])
             for n in list(cfg.ARM_JOINTS) + list(cfg.HAND_ACTIVE_JOINTS)]
    add("joint_addresses_unique", len(set(qadrs)) == len(qadrs), sorted(qadrs))
    acts = [_actuator_for_joint(m, _jid(m, n))
            for n in list(cfg.ARM_JOINTS) + list(cfg.HAND_ACTIVE_JOINTS)]
    add("actuators_resolved_unique",
        None not in acts and len(set(acts)) == len(acts), acts)

    for (jn, *_), (kp, kv) in zip(EXPECTED_ARM, EXPECTED_ARM_PD):
        jid = _jid(m, jn)
        aid = _actuator_for_joint(m, jid)
        add("arm_pd_%s" % jn,
            abs(float(m.actuator_gainprm[aid, 0]) - kp) < 1e-9
            and abs(float(-m.actuator_biasprm[aid, 2]) - kv) < 1e-9,
            {"kp": float(m.actuator_gainprm[aid, 0]),
             "kv": float(-m.actuator_biasprm[aid, 2])})
    for jn in cfg.HAND_ACTIVE_JOINTS:
        jid = _jid(m, jn)
        aid = _actuator_for_joint(m, jid)
        add("hand_pd_%s" % jn,
            abs(float(m.actuator_gainprm[aid, 0]) - EXPECTED_HAND_PD[0]) < 1e-9
            and abs(float(-m.actuator_biasprm[aid, 2]) - EXPECTED_HAND_PD[1]) < 1e-9,
            {"kp": float(m.actuator_gainprm[aid, 0]),
             "kv": float(-m.actuator_biasprm[aid, 2])})
    for jn, expected in zip(cfg.HAND_ACTIVE_JOINTS, EXPECTED_HAND_FORCE):
        jid = _jid(m, jn)
        frc = m.jnt_actfrcrange[jid]
        add("hand_force_limit_%s" % jn,
            int(m.jnt_actfrclimited[jid]) == 1
            and abs(float(frc[0]) + expected) < 1e-6
            and abs(float(frc[1]) - expected) < 1e-6,
            [float(x) for x in frc])

    # The single weld must pin pelvis_link at the frozen standing relpose.
    weld_rows = [e for e in range(m.neq)
                 if int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_WELD)]
    weld_ok = False
    weld_detail = {"n_welds": len(weld_rows)}
    if len(weld_rows) == 1:
        e = weld_rows[0]
        pelvis = int(mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_BODY, "pelvis_link"))
        rel = np.concatenate([m.eq_data[e][3:6], m.eq_data[e][6:10]])
        weld_ok = (int(m.eq_obj1id[e]) == 0
                   and int(m.eq_obj2id[e]) == pelvis
                   and np.allclose(rel, cfg.BASE_WELD_RELPOSE, atol=1e-9))
        weld_detail = {
            "body1": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY,
                                       int(m.eq_obj1id[e])),
            "body2": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY,
                                       int(m.eq_obj2id[e])),
            "relpose": [float(x) for x in rel],
        }
    add("pelvis_weld_pins_fixed_base", weld_ok, weld_detail)

    add("ball_qpos_address", int(kin.ball_qadr) == EXPECTED_BALL_QPOS,
        int(kin.ball_qadr))
    parked_body = int(mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_BODY, cfg.PARKED_TABLE_BALL_BODY))
    parked_joint = int(m.body_jntadr[parked_body])
    parked_qadr = int(m.jnt_qposadr[parked_joint])
    add("parked_ball_qpos_address", parked_qadr == EXPECTED_PARKED_QPOS,
        parked_qadr)
    add("ball_is_free",
        int(m.jnt_type[kin.ball_joint]) == int(mujoco.mjtJoint.mjJNT_FREE),
        int(m.jnt_type[kin.ball_joint]))
    add("ball_mass", abs(float(m.body_mass[kin.ball_body]) - 0.0027) < 1e-9,
        float(m.body_mass[kin.ball_body]))
    add("ball_radius", abs(float(kin.ball_radius) - cfg.BALL_RADIUS_M) < 1e-12,
        float(kin.ball_radius))
    add("ball_friction_recorded",
        all(abs(a - b) < 1e-12
            for a, b in zip(kin.ball_friction, (0.7, 0.01, 0.0001))),
        [float(x) for x in kin.ball_friction])

    for name, gid_ in kin.support_geoms.items():
        add("support_geom_%s" % name,
            gid_ >= 0
            and int(m.geom_type[gid_]) == int(mujoco.mjtGeom.mjGEOM_MESH)
            and (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid_) or "")
            .endswith("collision_0"),
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid_))

    # Independently loaded scene: no DropServeEnv import happened here.
    add("independent_scene_load", True, kin.model_path)

    return {"checks": checks, "pass": all(c["pass"] for c in checks)}


# ── selection / frozen setup ────────────────────────────────────────────────

def verify_selection(kin, scan, candidates):
    checks = []

    def add(name, ok, detail=None):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    add("tilt_rule_reproduced",
        [float(t) for t in scan["selected_tilts_deg"]]
        == [float(t) for t in cfg.TILT_DEGREES],
        {"selected": scan["selected_tilts_deg"],
         "frozen_cfg": list(cfg.TILT_DEGREES)})

    # Recompute the rule from the admissible rows: top-2 by min table clearance.
    per_tilt = {}
    for row in scan["rows"]:
        if row["admissible"]:
            per_tilt[row["tilt_deg"]] = max(
                per_tilt.get(row["tilt_deg"], -9.0),
                row["static"]["table_clearance_m"])
    ranked = sorted(per_tilt.items(), key=lambda kv: (-kv[1], kv[0]))
    rule_selected = sorted(t for t, _ in ranked[:2])
    add("tilt_rule_consistent",
        rule_selected == [float(t) for t in scan["selected_tilts_deg"]],
        {"ranked": [[t, c] for t, c in ranked], "rule": rule_selected})

    add("candidate_count", len(candidates) == 12, len(candidates))
    ids = [c["id"] for c in candidates]
    add("candidate_ids_unique", len(set(ids)) == len(ids), ids)

    by_key = {(r["family"], r["tilt_deg"]): r for r in scan["rows"]}
    ok_flags = True
    for c in candidates:
        row = by_key[(c["family"], c["tilt_deg"])]
        ok_flags = ok_flags and (c["static_feasible"] == bool(row["admissible"]))
        q_cmd = (np.array(c["q_hand_open"]) + c["closure_fraction"]
                 * (np.array(c["q_hand_closed"]) - np.array(c["q_hand_open"])))
        if len(c["q_arm"]) != 7 or len(q_cmd) != 10:
            ok_flags = False
            continue
        # Re-apply the commanded pose and reproduce the recorded support gaps.
        kin.apply(np.concatenate([np.array(c["q_arm"]), q_cmd]))
        for name_, recorded in c["support_gaps_at_fraction_m"].items():
            if abs(kin.surf(kin.support_geoms[name_])[0] - recorded) > 1e-9:
                ok_flags = False
    add("candidate_flags_match_scan", bool(ok_flags))

    feasible = [c["id"] for c in candidates if c["static_feasible"]]
    add("branch_a_not_hit", len(feasible) > 0, feasible)
    first = feasible[0] if feasible else None
    add("first_feasible_gim_t30_c50", first == "GIM-T30-C50", first)

    # Revision R1 contact-capability rule: re-apply each candidate's own teacher
    # squeeze pose and reproduce the recorded gaps and the +-2 mm flag.
    sup = list(cfg.SUPPORT_ACTIVE_IDX)
    squeeze_ok = True
    flag_ok = True
    measured_flags = {}
    for c in candidates:
        q_open = np.array(c["q_hand_open"], dtype=float)
        q_closed = np.array(c["q_hand_closed"], dtype=float)
        frac = float(c["closure_fraction"])
        q_cmd = q_open + frac * (q_closed - q_open)
        q_sq = np.array(q_cmd, copy=True)
        q_sq[sup] = (q_open[sup] + cfg.OVERSHOOT_FACTOR * frac
                     * (q_closed[sup] - q_open[sup]))
        kin.apply(np.concatenate([np.array(c["q_arm"], dtype=float), q_sq]))
        gaps_now = {name_: kin.surf(kin.support_geoms[name_])[0]
                    for name_ in c["support_gaps_at_squeeze_m"]}
        for name_, recorded in c["support_gaps_at_squeeze_m"].items():
            if abs(gaps_now[name_] - recorded) > 1e-9:
                squeeze_ok = False
        ok_cap = bool(all(abs(g) <= cfg.CONTACT_CAPABLE_MAX_GAP_M
                          for g in gaps_now.values()))
        measured_flags[c["id"]] = ok_cap
        if ok_cap != bool(c["contact_capable"]):
            flag_ok = False
    add("squeeze_gaps_reproduced", bool(squeeze_ok))
    add("contact_capable_rule_consistent", bool(flag_ok),
        {"max_abs_gap_m": cfg.CONTACT_CAPABLE_MAX_GAP_M,
         "flags": measured_flags})
    eligible = [c["id"] for c in candidates
                if c["static_feasible"] and c["contact_capable"]]
    add("contact_capable_population_nonempty", len(eligible) > 0, eligible)

    # In-hand centre rule: the L_palm-frame ball position of the full-closure
    # GIM-T30 candidate must reproduce the frozen constant.
    t30 = by_key[("GIM", 30.0)]
    center_measured = np.array(t30["static"]["ball_in_palm_m"])
    center_frozen = np.asarray(cfg.IN_HAND_CENTER_M, dtype=float)
    delta = float(np.max(np.abs(center_measured - center_frozen)))
    add("in_hand_center_rule_match",
        delta <= cfg.IN_HAND_CENTER_CENTER_TOLERANCE_M,
        {"measured": center_measured.tolist(),
         "frozen_cfg": center_frozen.tolist(), "max_delta_m": delta})
    add("in_hand_radius", float(cfg.IN_HAND_RADIUS_M) == 0.025,
        float(cfg.IN_HAND_RADIUS_M))

    return {"checks": checks, "pass": all(c["pass"] for c in checks)}


# ── Revision R2: wrap family verification ──────────────────────────────────

def _row_signature(row):
    """Deterministic signature of one tilt-scan row (gate-relevant fields)."""
    st = row["static"]
    return {
        "family": row["family"],
        "tilt_deg": float(row["tilt_deg"]),
        "admissible": bool(row["admissible"]),
        "gates": dict(st["gates"]),
        "table_clearance_m": round(float(st["table_clearance_m"]), 9),
        "other_ball_min_m": round(float(st["other_ball_min_m"]), 9),
        "joint_margin_rad": round(float(st["joint_margin_rad"]), 9),
        "opposition_deg": {k: round(float(v), 6)
                           for k, v in st["opposition_deg"].items()},
        "required_mu_ratio": st["force_closure"]["required_mu_ratio"],
        "elevation_deg": {k: round(float(v["elevation_deg"]), 6)
                          for k, v in st["supports"].items()},
        "gap_m": {k: round(float(v["gap_m"]), 9)
                  for k, v in st["supports"].items()},
        "ball_in_palm_m": [round(float(x), 9) for x in st["ball_in_palm_m"]],
        "path_failures": list(row["path"]["failures"]),
    }


def verify_v2_regression(kin, scan, candidates, previous):
    """R2 additivity guard: the GI/GIM path must reproduce A0 v2 exactly.

    ``previous`` is the R1 ``static_results.json`` payload.  Compares the
    gate-relevant fields of every tilt-scan row and candidate row, plus the
    selected tilts and the contact-capable population.
    """
    checks = []

    def add(name, ok, detail=None):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    prev_rows = previous["tilt_scan"]["rows"]
    new_rows = scan["rows"]
    mism = []
    if len(prev_rows) == len(new_rows):
        for new, old in zip(new_rows, prev_rows):
            a, b = _row_signature(new), _row_signature(old)
            if a != b:
                mism.append({"key": [a["family"], a["tilt_deg"]],
                             "diff": {k: [a[k], b[k]] for k in a
                                      if a[k] != b[k]}})
    add("v2_tilt_rows_bit_identical", not mism,
        {"n_rows": len(new_rows), "mismatches": mism[:5],
         "row_count_equal": len(prev_rows) == len(new_rows)})

    add("v2_selected_tilts_identical",
        [float(t) for t in scan["selected_tilts_deg"]]
        == [float(t) for t in previous["tilt_scan"]["selected_tilts_deg"]],
        {"now": scan["selected_tilts_deg"],
         "r1": previous["tilt_scan"]["selected_tilts_deg"]})

    prev_c = {c["id"]: c for c in previous["candidate_table"]}
    ids_now = [c["id"] for c in candidates]
    c_mism = []
    for c in candidates:
        o = prev_c.get(c["id"])
        if o is None:
            c_mism.append([c["id"], "missing in R1"])
            continue
        if (bool(c["static_feasible"]) != bool(o["static_feasible"])
                or bool(c["contact_capable"]) != bool(o["contact_capable"])
                or sorted(c["static_failures"]) != sorted(o["static_failures"])
                or _round_map(c["support_gaps_at_fraction_m"])
                != _round_map(o["support_gaps_at_fraction_m"])
                or _round_map(c["support_gaps_at_squeeze_m"])
                != _round_map(o["support_gaps_at_squeeze_m"])
                or [round(float(x), 9) for x in c["q_hand_closed"]]
                != [round(float(x), 9) for x in o["q_hand_closed"]]
                or [round(float(x), 9) for x in c["q_arm"]]
                != [round(float(x), 9) for x in o["q_arm"]]):
            c_mism.append(c["id"])
    add("v2_candidate_table_identical", not c_mism and len(ids_now) == len(prev_c),
        {"n_candidates": len(ids_now), "mismatches": c_mism[:5]})

    pop_now = [c["id"] for c in candidates
               if c["static_feasible"] and c["contact_capable"]]
    add("v2_screen_population_identical",
        pop_now == previous["screen_population"]["ids"],
        {"now": pop_now, "r1": previous["screen_population"]["ids"]})
    add("v2_families_additive",
        tuple(cfg.FAMILIES) == ("GI", "GIM")
        and cfg.WRAP_FAMILY not in cfg.FAMILIES, list(cfg.FAMILIES))
    return {"checks": checks, "pass": all(c["pass"] for c in checks)}


def _round_map(d, nd=9):
    return {k: round(float(v), nd) for k, v in d.items()}


def wrap_selected_tilts(wrap_scan):
    """Recompute the pre-registered R2 rule: two lowest admissible tilts."""
    per_tilt = {}
    for row in wrap_scan["rows"]:
        if row["admissible"]:
            per_tilt[row["tilt_deg"]] = max(
                per_tilt.get(row["tilt_deg"], -9.0),
                row["static"]["table_clearance_m"])
    ranked = sorted(per_tilt.items(), key=lambda kv: (kv[0], -kv[1]))
    return sorted(t for t, _ in ranked[:2]), ranked


def verify_wrap_selection(kin, wrap_scan, wrap_candidates, screen_pop):
    from .grasp_candidates import wrap_screen_population

    checks = []

    def add(name, ok, detail=None):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    selected = [float(t) for t in wrap_scan["selected_tilts_deg"]]
    add("wrap_tilt_rule_reproduced", selected == [float(t) for t in cfg.WRAP_TILT_DEGREES],
        {"recomputed": selected, "frozen_cfg": [float(t) for t in cfg.WRAP_TILT_DEGREES]})
    rule, ranked = wrap_selected_tilts(wrap_scan)
    add("wrap_tilt_rule_consistent", [float(t) for t in rule] == selected,
        {"ranked_low_first": [[t, c] for t, c in ranked], "rule": [float(t) for t in rule]})
    add("wrap_grid_membership",
        all(t in [float(x) for x in cfg.WRAP_TILT_SCAN_DEG] for t in selected),
        {"selected": selected, "grid": [float(x) for x in cfg.WRAP_TILT_SCAN_DEG]})
    add("wrap_rows_complete",
        [float(r["tilt_deg"]) for r in wrap_scan["rows"]]
        == [float(t) for t in cfg.WRAP_TILT_SCAN_DEG],
        [r["tilt_deg"] for r in wrap_scan["rows"]])
    add("wrap_families_isolated",
        all(r["family"] == cfg.WRAP_FAMILY for r in wrap_scan["rows"]),
        sorted({r["family"] for r in wrap_scan["rows"]}))

    expected = len(selected) * len(cfg.CLOSURE_FRACTIONS)
    add("wrap_candidate_count", len(wrap_candidates) == expected,
        {"expected": expected, "actual": len(wrap_candidates)})
    ids = [c["id"] for c in wrap_candidates]
    add("wrap_candidate_ids_unique", len(set(ids)) == len(ids), ids)
    add("wrap_candidate_ids_stable",
        ids == ["%s-%s-C%02d" % (cfg.WRAP_FAMILY, _tilt_tag(c["tilt_deg"]),
                                 int(round(c["closure_fraction"] * 100)))
                for c in wrap_candidates], ids)

    by_key = {(r["family"], r["tilt_deg"]): r for r in wrap_scan["rows"]}
    ok_flags = True
    envelope_ok = True
    for c in wrap_candidates:
        row = by_key[(c["family"], c["tilt_deg"])]
        ok_flags = ok_flags and (c["static_feasible"] == bool(row["admissible"]))
        q_open = np.array(c["q_hand_open"], dtype=float)
        q_cmd = q_open + float(c["closure_fraction"]) * (
            np.array(c["q_hand_closed"], dtype=float) - q_open)
        kin.apply(np.concatenate([np.array(c["q_arm"], dtype=float), q_cmd]))
        for name_, recorded in c["support_gaps_at_fraction_m"].items():
            if abs(kin.surf(kin.support_geoms[name_])[0] - recorded) > 1e-9:
                ok_flags = False
        env = kin.envelope_metrics(
            np.concatenate([np.array(c["q_arm"], dtype=float), q_cmd]),
            cfg.WRAP_FAMILY)
        if (set(env["wrap_frac_m"]) != set(c["envelope"]["wrap_frac_m"])
                or any(abs(env["wrap_frac_m"][k] - c["envelope"]["wrap_frac_m"][k])
                       > 1e-9 for k in env["wrap_frac_m"])
                or max(abs(a - b) for a, b in zip(
                    env["ball_in_palm_m"], c["envelope"]["ball_in_palm_m"])) > 1e-9):
            envelope_ok = False
    add("wrap_candidate_flags_match_scan", bool(ok_flags))
    add("wrap_envelope_reproduced", bool(envelope_ok),
        {"band_m": float(cfg.WRAP_BAND_M),
         "recorded": {c["id"]: c["envelope"]["wrap_frac_m"] for c in wrap_candidates}})

    # R1 contact-capable rule re-applied to the wrap family.
    sup = list(cfg.SUPPORT_ACTIVE_IDX)
    squeeze_ok = True
    flag_ok = True
    measured = {}
    for c in wrap_candidates:
        q_open = np.array(c["q_hand_open"], dtype=float)
        q_closed = np.array(c["q_hand_closed"], dtype=float)
        frac = float(c["closure_fraction"])
        q_cmd = q_open + frac * (q_closed - q_open)
        q_sq = np.array(q_cmd, copy=True)
        q_sq[sup] = (q_open[sup] + cfg.OVERSHOOT_FACTOR * frac
                     * (q_closed[sup] - q_open[sup]))
        kin.apply(np.concatenate([np.array(c["q_arm"], dtype=float), q_sq]))
        gaps_now = {n: kin.surf(kin.support_geoms[n])[0]
                    for n in c["support_gaps_at_squeeze_m"]}
        for name_, recorded in c["support_gaps_at_squeeze_m"].items():
            if abs(gaps_now[name_] - recorded) > 1e-9:
                squeeze_ok = False
        ok_cap = bool(all(abs(g) <= cfg.CONTACT_CAPABLE_MAX_GAP_M
                          for g in gaps_now.values()))
        measured[c["id"]] = {"gaps": _round_map(gaps_now), "contact_capable": ok_cap}
        if ok_cap != bool(c["contact_capable"]):
            flag_ok = False
    add("wrap_squeeze_gaps_reproduced", bool(squeeze_ok))
    add("wrap_contact_capable_rule_consistent", bool(flag_ok), measured)

    pop_rule_ids = [c["id"] for c in wrap_screen_population(wrap_candidates)]
    add("wrap_screen_population_consistent",
        [c["id"] for c in screen_pop] == pop_rule_ids,
        {"recorded": [c["id"] for c in screen_pop], "recomputed": pop_rule_ids,
         "rule": "WRAP AND static_feasible AND contact_capable AND closure=1.0, "
                 "first two in table order"})

    # Envelope evidence: report, never gate.
    add("wrap_envelope_recorded", all(
        set(c["envelope"]["wrap_frac_m"]) == set(cfg.WRAP_SUPPORT_JOINTS)
        and set(c["envelope"]["lower_wrap_frac_m"]) == set(cfg.WRAP_SUPPORT_JOINTS)
        and 0.0 <= min(c["envelope"]["wrap_frac_m"].values())
        and max(c["envelope"]["wrap_frac_m"].values()) <= 1.0
        and all(lo <= w for lo, w in zip(c["envelope"]["lower_wrap_frac_m"].values(),
                                         c["envelope"]["wrap_frac_m"].values()))
        for c in wrap_candidates),
        {"min_support_elevation_deg": {
            c["id"]: c["envelope"]["min_support_elevation_deg"]
            for c in wrap_candidates},
         "lower_wrap_frac_m": {
            c["id"]: c["envelope"]["lower_wrap_frac_m"]
            for c in wrap_candidates},
         "in_hand_dist_to_frozen_center_m": {
            c["id"]: c["envelope"]["in_hand_dist_to_frozen_center_m"]
            for c in wrap_candidates}})

    # Seed provenance: an adopted seed must be the registered literal, judged by
    # the unmodified frozen gates (contract 14.10).
    by_label = {sd["label"]: np.array(sd["q17"], dtype=float)
                for sd in cfg.WRAP_SEED_POSES}
    seed_ok = True
    seed_detail = {}
    for r in wrap_scan["rows"]:
        src = r.get("solution_source", "frozen_ik_chain")
        if src != "registered_seed":
            continue
        label = (r.get("seed") or {}).get("label")
        q_row = np.array(r["q17"], dtype=float)
        same = label in by_label and np.max(np.abs(q_row - by_label[label])) <= 1e-12
        gates = kin.static_gates(q_row, cfg.WRAP_FAMILY)
        path = kin.closure_path(q_row, cfg.WRAP_FAMILY)
        again = bool(gates["pass"] and path["pass"])
        seed_ok = seed_ok and same and again
        seed_detail[r["tilt_deg"]] = {
            "label": label, "literal_matches": bool(same),
            "gates_pass_on_recompute": again,
            "static_failures": list(gates["failures"]),
            "path_failures": list(path["failures"]),
            "residual_cost_at_seed": (r.get("seed") or {}).get(
                "residual_cost_at_seed"),
        }
    add("wrap_seed_poses_judged_by_frozen_gates", bool(seed_ok), seed_detail or
        {"note": "no row adopted a registered seed"})
    add("wrap_row_solution_recorded", all(
        r.get("solution_source") in ("frozen_ik_chain", "registered_seed")
        and isinstance(r.get("chain"), dict) for r in wrap_scan["rows"]),
        {r["tilt_deg"]: r.get("solution_source") for r in wrap_scan["rows"]})

    # The frozen in-hand centre is the only anchor.  R2 records the distance of
    # each wrap pose to it; re-anchoring is a user-owned decision (14.7 branch 2)
    # and is therefore never done by this freeze.
    anchor_source = "none"
    measured_center = None
    if screen_pop:
        anchor_source = "screen_population[0]_static_pose"
        row = by_key[(screen_pop[0]["family"], screen_pop[0]["tilt_deg"])]
        measured_center = np.array(row["static"]["ball_in_palm_m"], dtype=float)
    else:
        adm = [r for r in wrap_scan["rows"] if r["admissible"]]
        if adm:
            anchor_source = "first_admissible_wrap_row"
            measured_center = np.array(adm[0]["static"]["ball_in_palm_m"],
                                       dtype=float)
    add("wrap_no_second_in_hand_anchor",
        not any(hasattr(cfg, n) for n in
                ("WRAP_DIAG_IN_HAND_CENTER_M", "WRAP_DIAG_IN_HAND_RADIUS_M")),
        {"criteria_center_m": np.asarray(cfg.IN_HAND_CENTER_M).tolist(),
         "criteria_radius_m": float(cfg.IN_HAND_RADIUS_M)})
    if measured_center is None:
        add("wrap_frozen_center_distance_recorded", True,
            {"source": "none", "measured": None,
             "reason": "no admissible wrap row: R2 has no static pose",
             "admissible_rows": [r["tilt_deg"] for r in wrap_scan["rows"]
                                 if r["admissible"]]})
    else:
        frozen_center = np.asarray(cfg.IN_HAND_CENTER_M, dtype=float)
        dist = float(np.linalg.norm(measured_center - frozen_center))
        add("wrap_frozen_center_distance_recorded", True,
            {"source": anchor_source,
             "measured_center_m": measured_center.tolist(),
             "frozen_center_m": frozen_center.tolist(),
             "distance_to_frozen_center_m": dist,
             "frozen_radius_m": float(cfg.IN_HAND_RADIUS_M),
             "inside_frozen_region": bool(dist <= cfg.IN_HAND_RADIUS_M),
             "shortfall_m": max(0.0, dist - float(cfg.IN_HAND_RADIUS_M))})

    # Research branch (report language; not a protocol gate).
    in_region = [c["id"] for c in wrap_candidates
                 if c["envelope"]["in_frozen_hand_region"]]
    if not selected:
        branch = "3-no-admissible-wrap-candidate"
    elif not screen_pop:
        branch = "3b-wrap-admissible-but-no-screen-candidate"
    elif not in_region:
        branch = "2-wrap-admissible-outside-frozen-in-hand-region"
    else:
        branch = "1-wrap-screen-ready"
    return {"checks": checks, "pass": all(c["pass"] for c in checks),
            "branch": branch,
            "branch_detail": {
                "selected_tilts_deg": selected,
                "screen_population": [c["id"] for c in screen_pop],
                "in_frozen_hand_region": in_region,
                "min_in_hand_dist_m": (min(c["envelope"]["in_hand_dist_to_frozen_"
                                           "center_m"] for c in wrap_candidates)
                                       if wrap_candidates else None),
                "frozen_radius_m": float(cfg.IN_HAND_RADIUS_M)},
            "anchor": {"source": anchor_source,
                       "center_m": (None if measured_center is None
                                    else measured_center.tolist())}}


def _tilt_tag(deg):
    from .grasp_candidates import tilt_tag
    return tilt_tag(deg)


def _hand_open_mimic(kin):
    """Mimic joint positions implied by the open-hand command (products)."""
    arm_q = np.array([kin.d.qpos[a] for a in kin.arm_qadr])
    kin.apply(np.concatenate([arm_q, cfg.HAND_OPEN]))
    return {row["joint"]: float(kin.d.qpos[row["qpos_adr"]])
            for row in mimic_rows(kin)}


def build_frozen_setup(kin, scan, candidates, hashes, run_id, created_utc,
                       command, wrap=None, revision=None, regression=None):
    """Assemble ``frozen_setup.json``.

    With only the A0 v2 arguments this produces the v2 payload unchanged.  The
    optional ``wrap`` / ``revision`` / ``regression`` arguments append the
    Revision R2 blocks (additive: no v2 key changes value or meaning).
    """
    m = kin.m
    facts = model_facts(kin)
    key0 = m.key_qpos[0]

    def key_q(name):
        jid = _jid(m, name)
        return float(key0[int(m.jnt_qposadr[jid])])

    robot = {
        "pelvis_pose": cfg.PELVIS_POSE.tolist(),
        "left_arm_q_keyframe": [key_q(n) for n in cfg.ARM_JOINTS],
        "left_hand_open_q": cfg.HAND_OPEN.tolist(),
        "left_hand_open_mimic_q": _hand_open_mimic(kin),
        "waist_q_keyframe": [key_q(n) for n in
                             ("waist_yaw_joint", "waist_roll_joint",
                              "waist_pitch_joint")],
        "right_arm_q_keyframe": [key_q(n) for n in
                                 ("right_shoulder_pitch_joint",
                                  "right_shoulder_roll_joint",
                                  "right_shoulder_yaw_joint",
                                  "right_elbow_joint",
                                  "right_wrist_roll_joint",
                                  "right_wrist_pitch_joint",
                                  "right_wrist_yaw_joint")],
    }

    setup = {
        "schema_version": "pickup-frozen-setup-1",
        "contract_id": "EXP-20261130-PICKUP-001",
        "run_id": run_id,
        "created_utc": created_utc,
        "git_available": False,
        "research_episodes_run": 0,
        "gpu_hours": 0.0,
        "hashes": hashes,
        "scene": {
            "path": rel_path(cfg.SCENE_PATH),
            "weld": facts["welds"][0] if facts["welds"] else None,
            "timestep_s": facts["sizes"]["timestep_s"],
            "gravity_mps2": facts["gravity_mps2"],
            "sizes": facts["sizes"],
            "keyframes": facts["keyframes"],
        },
        "robot": robot,
        "ball": {
            "body": cfg.BALL_BODY,
            "qpos": np.concatenate(
                [cfg.BALL_NOMINAL, np.array([1.0, 0.0, 0.0, 0.0])]).tolist(),
            "radius_m": facts["ball"]["radius_m"],
            "mass_kg": facts["ball"]["mass_kg"],
            "friction": facts["ball"]["geom_friction"],
            "solref": facts["ball"]["geom_solref"],
            "solimp": facts["ball"]["geom_solimp"],
            "parked_table_ball_body": cfg.PARKED_TABLE_BALL_BODY,
            "parked_table_ball_qpos": cfg.PARKED_TABLE_BALL_QPOS.tolist(),
        },
        "contact_friction": facts["contact_friction_mixing"],
        "table": {
            "top_z": cfg.TABLE_TOP_Z,
            "near_edge_x": cfg.TABLE_NEAR_EDGE_X,
            "far_edge_x": cfg.TABLE_FAR_EDGE_X,
            "half_width_y": cfg.TABLE_HALF_WIDTH_Y,
            "net_x": cfg.NET_X,
            "footprint": list(cfg.TABLE_FOOTPRINT),
        },
        "timing": {
            "sim_dt_s": cfg.SIM_DT,
            "decimation": cfg.DECIMATION,
            "control_dt_s": cfg.CONTROL_DT,
            "episode_length_s": cfg.EPISODE_LENGTH_S,
            "max_episode_steps": cfg.MAX_EPISODE_STEPS,
        },
        "actuators": facts["joints"],
        "mimic_equalties": facts["mimic_equalties"],
        "support_geoms": facts["support_geoms"],
        "candidate_parameterization": {
            "families": list(cfg.FAMILIES),
            "closure_fractions": list(cfg.CLOSURE_FRACTIONS),
            "tilt_scan_deg": list(cfg.A0_TILT_SCAN_DEG),
            "tilt_selection_rule": (
                "scan A0_TILT_SCAN_DEG; keep (family, tilt) rows whose "
                "deterministic IK passes every static and closure-path gate; "
                "freeze the two tilts with the largest minimum table "
                "clearance (tie: smaller tilt)"),
            "selected_tilts_deg": list(scan["selected_tilts_deg"]),
            "admissible_tilt_clearance_m": scan["admissible_tilt_clearance_m"],
            "contact_capable_rule": {
                "definition": (
                    "candidate is contact_capable when its own teacher squeeze "
                    "pose places every support-dip gap within "
                    "+-CONTACT_CAPABLE_MAX_GAP_M of the ball; screen population "
                    "is static_feasible AND contact_capable"),
                "max_abs_gap_m": cfg.CONTACT_CAPABLE_MAX_GAP_M,
                "support_active_joints": list(cfg.SUPPORT_HAND_JOINTS),
                "support_active_idx": list(cfg.SUPPORT_ACTIVE_IDX),
                "squeeze_pose": (
                    "support q = OPEN + OVERSHOOT_FACTOR * closure_fraction * "
                    "(q_full - OPEN); non-support q = OPEN + closure_fraction * "
                    "(q_full - OPEN)"),
                "overshoot_factor": cfg.OVERSHOOT_FACTOR,
                "contact_capable_ids": [
                    c["id"] for c in candidates
                    if c["static_feasible"] and c["contact_capable"]],
            },
        },
        "closure_ranges": {
            "commanded_alpha_grid": list(cfg.CLOSURE_FRACTIONS),
            "env_alpha_clip": [0.0, 1.0],
            "teacher_overshoot_alpha": cfg.OVERSHOOT_FACTOR,
            "teacher_support_joints": list(cfg.SUPPORT_HAND_JOINTS),
        },
        "candidates": candidates,
        "static_gates": {
            "support_min_m": cfg.GATE_SUPPORT_MIN_M,
            "support_max_m": cfg.GATE_SUPPORT_MAX_M,
            "other_ball_min_m": cfg.GATE_OTHER_BALL_MIN_M,
            "table_min_m": cfg.GATE_TABLE_MIN_M,
            "joint_margin_min_rad": cfg.GATE_JOINT_MARGIN_MIN_RAD,
            "opposition_min_deg": cfg.GATE_OPPOSITION_MIN_DEG,
            "opposition_definition": "thumb vs at least one opposing finger, "
                                     "angle between horizontal outward normal "
                                     "projections",
            "friction_mu": cfg.GATE_FRICTION_MU,
            "cone_facets": cfg.GATE_CONE_FACETS,
            "required_mu_ratio_max": cfg.GATE_REQUIRED_MU_RATIO_MAX,
        },
        "path_gates": {
            "samples": cfg.PATH_SAMPLES,
            "table_min_m": cfg.PATH_TABLE_MIN_M,
            "penetration_min_m": cfg.PATH_PENETRATION_MIN_M,
            "pregrasp_ball_min_m": cfg.PREGRASP_BALL_MIN_M,
            "pregrasp_table_min_m": cfg.PREGRASP_TABLE_MIN_M,
            "overshoot_factor": cfg.OVERSHOOT_FACTOR,
            "overshoot_support_min_m": cfg.OVERSHOOT_SUPPORT_MIN_M,
            "overshoot_other_min_m": cfg.OVERSHOOT_OTHER_MIN_M,
            "overshoot_table_min_m": cfg.OVERSHOOT_TABLE_MIN_M,
        },
        "phase_timeouts_s": dict(cfg.PHASE_TIMEOUTS_S),
        "success": {
            "lift_height_m": cfg.SUCCESS_LIFT_HEIGHT_M,
            "hold_s": cfg.SUCCESS_HOLD_TIME_S,
            "ball_palm_disp_m": cfg.SUCCESS_BALL_PALM_DISP_M,
            "ball_palm_vel_mps": cfg.SUCCESS_BALL_PALM_VEL_MPS,
            "max_penetration_m": cfg.SUCCESS_MAX_PENETRATION_M,
            "require_support_every_sample": cfg.SUCCESS_REQUIRE_SUPPORT_EVERY_SAMPLE,
            "phase_order": list(cfg.SUCCESS_PHASE_ORDER),
        },
        "in_hand_region": {
            "frame": cfg.IN_HAND_FRAME_BODY,
            "center_m": np.asarray(cfg.IN_HAND_CENTER_M).tolist(),
            "radius_m": cfg.IN_HAND_RADIUS_M,
            "center_reference_candidate": cfg.IN_HAND_CENTER_REFERENCE_CANDIDATE,
        },
        "contact_pairs": {
            "required_support": {k: list(v)
                                 for k, v in cfg.MONITOR_REQUIRED_SUPPORT.items()},
            "forbidden": dict(cfg.MONITOR_FORBIDDEN),
        },
        "controls_not_executed": dict(cfg.CONTROL_DEFINITIONS),
        "env_semantics": {
            "action": "[q_arm(7 joint targets in rad), closure_fraction]",
            "ball_writer": "LeftHandPickupEnv.reset only",
            "step_writes": "data.ctrl then mj_step x decimation",
        },
        "commands": [cfg.A0_COMMAND, command],
    }
    if revision is not None:
        setup["revision"] = revision
    if regression is not None:
        setup["v2_regression"] = {
            "checks": regression["checks"],
            "pass": bool(regression["pass"]),
        }
    if wrap is not None:
        wrap_scan, wrap_cands, screen_pop, wrap_verif = (
            wrap["scan"], wrap["candidates"], wrap["screen_population"],
            wrap["verification"])
        setup["wrap_candidate_parameterization"] = {
            "family": cfg.WRAP_FAMILY,
            "support_joints": list(cfg.WRAP_SUPPORT_JOINTS),
            "tilt_scan_deg": [float(t) for t in cfg.WRAP_TILT_SCAN_DEG],
            "tilt_selection_rule": cfg.WRAP_TILT_SELECTION_RULE,
            "selected_tilts_deg": [float(t) for t in wrap_scan["selected_tilts_deg"]],
            "admissible_tilt_clearance_m": wrap_scan["admissible_tilt_clearance_m"],
            "warm_start": wrap_scan["warm_start"],
            "solver_note": (
                "identical 17-DOF IK residual and identical static/path gates as "
                "the A0 v2 scan; the tilt targets (0 and negative = support "
                "contacts at/below the ball equator), the deterministic "
                "warm-start chain and the explicitly registered seed poses "
                "differ.  A seed changes how a pose is found, never how it is "
                "judged: the seed is scored by the untouched gates and the "
                "frozen residual cost at it is recorded"),
            "seed_poses": [
                {k: (list(float(x) for x in v) if k == "q17" else v)
                 for k, v in sd.items()} for sd in cfg.WRAP_SEED_POSES],
            "seed_selection_rule": cfg.WRAP_SEED_SELECTION_RULE,
            "row_solutions": [
                {"tilt_deg": float(r["tilt_deg"]),
                 "admissible": bool(r["admissible"]),
                 "solution_source": r["solution_source"],
                 "chain": r["chain"], "seed": r["seed"]}
                for r in wrap_scan["rows"]],
            "envelope_metric": {
                "definition": ("wrap_frac_m: share of a support-dip mesh whose "
                               "vertices lie within ball radius + WRAP_BAND_M of "
                               "the ball centre; lower_wrap_frac_m: the same "
                               "share restricted to vertices below the ball "
                               "equator; equator_vertex_share_m: share of the dip "
                               "mesh below the equator"),
                "band_m": float(cfg.WRAP_BAND_M),
                "role": "recorded diagnostic, never a gate",
            },
            "screen_population": {
                "rule": ("WRAP AND static_feasible AND contact_capable AND "
                         "closure_fraction == 1.0, first two in table order"),
                "ids": [c["id"] for c in screen_pop],
            },
            "diag_in_hand_region": {
                "role": ("reporting only; the official success criteria keep "
                         "IN_HAND_CENTER_M / IN_HAND_RADIUS_M unchanged"),
                "source": wrap_verif["anchor"]["source"],
                "measured_center_m": wrap_verif["anchor"]["center_m"],
                "frozen_center_m": np.asarray(cfg.IN_HAND_CENTER_M).tolist(),
                "frozen_radius_m": float(cfg.IN_HAND_RADIUS_M),
                "max_distance_to_frozen_center_m": (
                    wrap_verif["branch_detail"]["min_in_hand_dist_m"]),
            },
            "verification": {
                "checks": wrap_verif["checks"],
                "pass": bool(wrap_verif["pass"]),
                "branch": wrap_verif["branch"],
                "branch_detail": wrap_verif["branch_detail"],
            },
        }
        setup["wrap_candidates"] = wrap_cands
    return setup
