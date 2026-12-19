#!/usr/bin/env python3
"""Extract environment contract from A3 OmniHand MuJoCo scene.

Outputs a JSON file with all body/geom/site/joint/actuator names,
physical parameters, and observation/action dimensions.
"""

import json
import sys
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

SCENE_PATH = Path("/data/wdy/Projects/agibot_tennis_lab/deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_scene.xml")


def extract_contract(scene_path: str) -> dict:
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)

    contract = {}

    # --- basic info ---
    contract["basic"] = {
        "scene_file": str(scene_path),
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
        "njnt": int(model.njnt),
        "neq": int(model.neq),
        "nsensor": int(model.nsensor),
        "timestep": float(model.opt.timestep),
        "gravity": model.opt.gravity.tolist(),
    }

    # --- bodies ---
    bodies = []
    for i in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or f"body_{i}"
        bodies.append({
            "id": i,
            "name": name,
            "parent": int(model.body_parentid[i]),
            "jntnum": int(model.body_jntnum[i]),
            "jntadr": int(model.body_jntadr[i]),
            "mass": float(model.body_mass[i]),
        })
    contract["bodies"] = bodies

    # --- joints ---
    joints = []
    for i in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or f"jnt_{i}"
        jnt_type = int(model.jnt_type[i])
        type_str = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}.get(jnt_type, str(jnt_type))
        body_id = int(model.jnt_bodyid[i])
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"
        entry = {
            "id": i,
            "name": name,
            "type": type_str,
            "qposadr": int(model.jnt_qposadr[i]),
            "dofadr": int(model.jnt_dofadr[i]),
            "body": body_name,
        }
        if jnt_type in (2, 3):
            entry["range"] = model.jnt_range[i].tolist()
        joints.append(entry)
    contract["joints"] = joints

    # --- geoms (selected: ball, racket, table, net, hands) ---
    key_geom_names = [
        "toss_ball", "strike_ball", "pp_ball",
        "pp_top", "pp_net", "table",
        "right_racket", "right_hand_palm", "right_hand_finger", "right_hand_thumb",
        "right_racket_collision", "right_racket_handle_collision",
        "right_hand_palm_collision", "right_hand_finger_collision", "right_hand_thumb_collision",
        "L_palm", "R_palm",
    ]
    geoms = []
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if any(k in name for k in key_geom_names) or name == "":
            body_id = int(model.geom_bodyid[i])
            body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"
            geoms.append({
                "id": i,
                "name": name,
                "type": int(model.geom_type[i]),
                "body": body_name,
                "contype": int(model.geom_contype[i]),
                "conaffinity": int(model.geom_conaffinity[i]),
                "friction": model.geom_friction[i].tolist(),
                "rgba": model.geom_rgba[i].tolist() if i < model.ngeom else None,
                "size": model.geom_size[i].tolist(),
            })
    contract["key_geoms"] = geoms

    # --- sites ---
    sites = []
    for i in range(model.nsite):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i) or f"site_{i}"
        body_id = int(model.site_bodyid[i])
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"
        sites.append({
            "id": i,
            "name": name,
            "body": body_name,
            "pos": model.site_pos[i].tolist(),
        })
    contract["sites"] = sites

    # --- actuators ---
    actuators = []
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"actuator_{i}"
        trnid = model.actuator_trnid[i]
        trntype = int(model.actuator_trntype[i])
        trntype_str = {0: "joint", 1: "jointinparent", 2: "site", 3: "tendon", 4: "body"}.get(trntype, str(trntype))
        target_name = ""
        if trntype in (0, 1) and trnid[0] >= 0:
            target_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, trnid[0]) or ""
        elif trntype == 2 and trnid[0] >= 0:
            target_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, trnid[0]) or ""
        entry = {
            "id": i,
            "name": name,
            "trntype": trntype_str,
            "trnid": int(trnid[0]),
            "target": target_name,
            "ctrllimited": bool(model.actuator_ctrllimited[i]),
        }
        if model.actuator_ctrllimited[i]:
            entry["ctrlrange"] = model.actuator_ctrlrange[i].tolist()
        actuators.append(entry)
    contract["actuators"] = actuators

    # --- equality constraints ---
    eqs = []
    for i in range(model.neq):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, i) or f"eq_{i}"
        eq_type = int(model.eq_type[i])
        type_str = {0: "connected", 1: "weld", 2: "joint", 3: "tendon", 4: "flex"}.get(eq_type, str(eq_type))
        eqs.append({
            "id": i,
            "name": name,
            "type": type_str,
            "obj1id": int(model.eq_obj1id[i]),
            "obj2id": int(model.eq_obj2id[i]),
            "active": bool(model.eq_active0[i]),
        })
    contract["equality_constraints"] = eqs

    # --- sensors ---
    sensors = []
    for i in range(model.nsensor):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i) or f"sensor_{i}"
        sensors.append({
            "id": i,
            "name": name,
            "type": int(model.sensor_type[i]),
            "dim": int(model.sensor_dim[i]),
        })
    contract["sensors"] = sensors

    # --- keyframes ---
    keyframes = {}
    for i in range(model.nkey):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, i) or f"key_{i}"
        keyframes[name] = {
            "qpos": model.key_qpos[i].tolist(),
            "ctrl": model.key_ctrl[i].tolist() if model.nu > 0 else [],
        }
    contract["keyframes"] = keyframes

    # --- joint categorization ---
    # Identify joint groups by name patterns
    joint_categories = {
        "balance_15": [],
        "left_arm_7": [],
        "right_arm_7": [],
        "head_2": [],
        "finger_10_active": [],
        "finger_passive": [],
    }

    for j in joints:
        n = j["name"]
        if j["type"] == "free":
            continue
        if any(k in n for k in ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll",
                                  "waist_yaw", "waist_roll", "waist_pitch"]):
            joint_categories["balance_15"].append(n)
        elif n.startswith("left_shoulder") or n.startswith("left_elbow") or n.startswith("left_wrist"):
            joint_categories["left_arm_7"].append(n)
        elif n.startswith("right_shoulder") or n.startswith("right_elbow") or n.startswith("right_wrist"):
            joint_categories["right_arm_7"].append(n)
        elif n.startswith("head_"):
            joint_categories["head_2"].append(n)
        elif n.startswith("L_") and "joint" in n:
            joint_categories["finger_10_active"].append(n)

    contract["joint_categories"] = joint_categories

    # --- ball parameters ---
    ball_info = {}
    for i in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or ""
        if "ball" in name.lower():
            ball_info[name] = {
                "mass": float(model.body_mass[i]),
                "body_id": i,
            }
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if "ball" in name.lower():
            ball_info.setdefault(name, {})
            ball_info[name].update({
                "geom_id": i,
                "radius": float(model.geom_size[i][0]),
                "friction": model.geom_friction[i].tolist(),
                "contype": int(model.geom_contype[i]),
                "conaffinity": int(model.geom_conaffinity[i]),
            })
    contract["ball_parameters"] = ball_info

    # --- table parameters ---
    table_info = {}
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if "pp_top" in name or "table" in name.lower():
            body_id = int(model.geom_bodyid[i])
            body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
            table_info[name] = {
                "geom_id": i,
                "body": body_name,
                "size": model.geom_size[i].tolist(),
                "friction": model.geom_friction[i].tolist(),
                "pos": model.geom_pos[i].tolist(),
            }
    contract["table_geoms"] = table_info

    # --- net parameters ---
    net_info = {}
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if "net" in name.lower():
            net_info[name] = {
                "geom_id": i,
                "size": model.geom_size[i].tolist(),
                "pos": model.geom_pos[i].tolist(),
            }
    contract["net_geoms"] = net_info

    # --- contact parameters ---
    contract["contact_params"] = {
        "condim": int(model.opt.condim) if hasattr(model.opt, 'condim') else "N/A",
        "integrator": int(model.opt.integrator),
        "cone": int(model.opt.cone),
        "noslip_iterations": int(model.opt.noslip_iterations) if hasattr(model.opt, 'noslip_iterations') else 0,
    }

    # --- stand keyframe analysis ---
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    contract["stand_keyframe_state"] = {
        "pelvis_height": float(data.qpos[2]),
        "ball_positions": {},
    }
    for body_name, info in ball_info.items():
        bid = info.get("body_id")
        if bid is not None:
            contract["stand_keyframe_state"]["ball_positions"][body_name] = data.xpos[bid].tolist()

    return contract


def main():
    scene_path = str(SCENE_PATH)
    if len(sys.argv) > 1:
        scene_path = sys.argv[1]

    print(f"Extracting contract from: {scene_path}")
    contract = extract_contract(scene_path)

    output_dir = Path("/data/wdy/Projects/agibot_tennis_lab/artifacts/drop_serve/audit")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "environment_contract.json"

    with open(output_path, "w") as f:
        json.dump(contract, f, indent=2, ensure_ascii=False)

    print(f"Contract written to: {output_path}")
    print(f"  nq={contract['basic']['nq']} nv={contract['basic']['nv']} nu={contract['basic']['nu']}")
    print(f"  nbody={contract['basic']['nbody']} ngeom={contract['basic']['ngeom']} njnt={contract['basic']['njnt']}")
    print(f"  timestep={contract['basic']['timestep']} gravity={contract['basic']['gravity']}")
    print(f"  bodies: {len(contract['bodies'])}")
    print(f"  joints: {len(contract['joints'])}")
    print(f"  actuators: {len(contract['actuators'])}")
    print(f"  equality constraints: {len(contract['equality_constraints'])}")
    print(f"  sensors: {len(contract['sensors'])}")
    print(f"  joint categories:")
    for cat, jlist in contract["joint_categories"].items():
        print(f"    {cat}: {len(jlist)} joints")


if __name__ == "__main__":
    main()
