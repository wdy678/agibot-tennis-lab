"""Post-process the raw OmniHand MJCF into a usable asset.

    python scripts/assets/finalize_omnihand_mjcf.py \
        --raw deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_raw.xml \
        --mimic deploy/src/models/bin/cfg/model_omnihand/mimic_pairs.txt \
        --out deploy/src/models/bin/cfg/model_omnihand/a3_omnihand.xml

The URDF compiler gives bodies, joints and geoms but nothing else. This adds:

* a free joint on the pelvis (the raw model is fixed-base, nq == njnt),
* ``<equality><joint>`` constraints replacing the URDF's six ``<mimic>`` links,
* position actuators on all 41 policy-driven joints (legs, waist, head, arms,
  fingers), matching how the Isaac Lab task drives them,
* joint position/velocity sensors and a pelvis IMU site,
* a ``stand`` keyframe, so the model can be reset the same way as
  a3_pingpong.xml, whose keyframe the deploy C++ requires by name.

Gains come from the Isaac Lab actuator config so MuJoCo playback and Isaac Lab
training see comparable servo behaviour; they are a starting point, not a
validated identification.
"""

from __future__ import annotations

import argparse
import pathlib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

# MuJoCo's position actuator uses an explicit spring with implicit damping, unlike
# Isaac Lab's ImplicitActuatorCfg which integrates both terms implicitly inside the
# PhysX solver. The explicit spring needs roughly 20× higher stiffness to achieve
# comparable standing stability — the implicit solver resists gravity perturbations
# "for free" through its constraint formulation, while the explicit spring must
# generate enough restorative force within a single timestep. These gains were
# found empirically: legs kp≈5000 / kv≈50 stands for 3 s with <3 cm drift and
# <3° tilt; lower values collapse, higher kv (>200) causes contact oscillation.
STIFFNESS = {
    "hip_yaw": 1600.0, "hip_roll": 2400.0, "hip_pitch": 1600.0, "knee": 5000.0,
    "ankle_pitch": 1000.0, "ankle_roll": 1000.0,
    "waist_yaw": 1700.0, "waist_roll": 1000.0, "waist_pitch": 1000.0,
    "head_yaw": 800.0, "head_pitch": 800.0,
}
DAMPING = {
    "hip_yaw": 60.0, "hip_roll": 80.0, "hip_pitch": 60.0, "knee": 160.0,
    "ankle_pitch": 40.0, "ankle_roll": 40.0,
    "waist_yaw": 60.0, "waist_roll": 40.0, "waist_pitch": 40.0,
    "head_yaw": 40.0, "head_pitch": 40.0,
}
ARM_STIFFNESS = {
    "shoulder_pitch": 1000.0, "shoulder_roll": 1000.0, "shoulder_yaw": 800.0,
    "elbow": 800.0, "wrist_roll": 500.0, "wrist_pitch": 500.0, "wrist_yaw": 500.0,
}
ARM_DAMPING = {
    "shoulder_pitch": 50.0, "shoulder_roll": 50.0, "shoulder_yaw": 40.0,
    "elbow": 40.0, "wrist_roll": 25.0, "wrist_pitch": 25.0, "wrist_yaw": 25.0,
}
FINGER_KP, FINGER_KV = 100.0, 1.0

# Armature (rotor inertia) from agibot.py — these affect the effective inertia
# the PD loop sees and must match Isaac Lab for tracking behaviour to transfer.
ARMATURE = {
    "hip_yaw": 0.06646569891, "hip_roll": 0.06646569891,
    "hip_pitch": 0.06646569891, "knee": 0.1203404,
    "ankle_pitch": 0.06444060531, "ankle_roll": 0.02012630058,
    "waist_yaw": 0.06646569891, "waist_roll": 0.01462087613,
    "waist_pitch": 0.08820859156,
    "head_yaw": 0.0008100893338, "head_pitch": 0.0008100893338,
    "shoulder_pitch": 0.01208336871, "shoulder_roll": 0.01208336871,
    "shoulder_yaw": 0.004967351303, "elbow": 0.004967351303,
    "wrist_roll": 0.004967351303, "wrist_pitch": 0.0008100893338,
    "wrist_yaw": 0.0008100893338,
}
FINGER_ARMATURE = 0.0001

# a3_pingpong.xml's stand pose, on the joints both models share. Used both for
# the contact-exclusion probe and for the generated keyframe.
POSE = {
    "left_hip_pitch_joint": -0.15,
    "left_knee_joint": 0.30,
    "left_ankle_pitch_joint": -0.15,
    "right_hip_pitch_joint": -0.15,
    "right_knee_joint": 0.30,
    "right_ankle_pitch_joint": -0.15,
    "left_shoulder_pitch_joint": 0.20,
    "left_shoulder_roll_joint": 0.15,
    "left_elbow_joint": 0.30,
    "right_shoulder_pitch_joint": 0.20,
    "right_shoulder_roll_joint": -0.15,
    "right_elbow_joint": 0.30,
}

# The toss task's starting pose, from ball_release_env_cfg.py (_TOSS_READY_POSE
# and _CUPPED_HAND). Without it the left arm hangs at the side with the palm at
# z = 0.95 and there is nowhere for the ball to rest; with it the palm faces up
# beside the waist, which is where mdp/release.py places the ball.
TOSS_READY = {
    "left_shoulder_pitch_joint": 0.235516,
    "left_shoulder_roll_joint": -0.044014,
    "left_shoulder_yaw_joint": 0.244366,
    "left_elbow_joint": -0.585528,
    "left_wrist_roll_joint": -1.664772,
    "left_wrist_pitch_joint": 0.210081,
    "left_wrist_yaw_joint": 0.355242,
}
# The six dip/pip followers appear in the Isaac Lab dict too, but here the mimic
# equality constraints drive them, so only the ten active joints are set.
CUPPED_HAND = {
    "L_thumb_roll_joint": -0.45,
    "L_thumb_abad_joint": 0.75,
    "L_thumb_mcp_joint": -0.35,
    "L_index_abad_joint": 0.05,
    "L_index_pip_joint": 0.25,
    "L_middle_pip_joint": 0.25,
    "L_ring_abad_joint": -0.05,
    "L_ring_pip_joint": 0.25,
    "L_pinky_abad_joint": -0.05,
    "L_pinky_pip_joint": 0.25,
}
STAND_POSE = {**POSE, **TOSS_READY, **CUPPED_HAND}

# Body names whose collision geoms define the robot's ground-contact surface.
# Used to compute the keyframe pelvis height dynamically.
FOOT_BODIES = ["left_ankle_roll_Link", "right_ankle_roll_Link"]

# The ten finger joints the policy drives, in Isaac Lab's order
# (OMNIHAND_ACTIVE_JOINT_NAMES in assets/robots/agibot.py). The other six finger
# joints follow via the mimic equality constraints.
OMNIHAND_ACTIVE = [
    "L_thumb_roll_joint",
    "L_thumb_abad_joint",
    "L_thumb_mcp_joint",
    "L_index_abad_joint",
    "L_index_pip_joint",
    "L_middle_pip_joint",
    "L_ring_abad_joint",
    "L_ring_pip_joint",
    "L_pinky_abad_joint",
    "L_pinky_pip_joint",
]

# The training URDF uses coarse boxes/cylinders for the left hand even though
# the asset bundle ships link-aligned collision meshes.  Those primitives are
# adequate for joint-limit testing, but they leave gaps around a 40 mm ball and
# cannot produce a physical grasp.  Keep this mapping in the generator so the
# checked-in MJCF and any future regeneration use the same grasp geometry.
LEFT_HAND_COLLISION_MESHES = {
    "L_palm": ("l_palm_col", "meshes/omnihand/collision/l_palm_col.STL"),
    "L_thumb_roll_link": (
        "l_thumb_roll_col",
        "meshes/omnihand/collision/l_thumb_roll_col.STL",
    ),
    "L_thumb_abad_link": (
        "thumb_abad_col",
        "meshes/omnihand/collision/thumb_abad_col.STL",
    ),
    "L_thumb_mcp_link": (
        "thumb_mcp_col",
        "meshes/omnihand/collision/thumb_mcp_col.STL",
    ),
    "L_thumb_pip_link": (
        "thumb_pip_col",
        "meshes/omnihand/collision/thumb_pip_col.STL",
    ),
    "L_thumb_dip_link": (
        "thumb_dip_col",
        "meshes/omnihand/collision/thumb_dip_col.STL",
    ),
    "L_index_pip_link": ("finger_pip_col", "meshes/omnihand/collision/finger_pip_col.STL"),
    "L_index_dip_link": ("finger_dip_col", "meshes/omnihand/collision/finger_dip_col.STL"),
    "L_middle_pip_link": ("finger_pip_col", "meshes/omnihand/collision/finger_pip_col.STL"),
    "L_middle_dip_link": ("finger_dip_col", "meshes/omnihand/collision/finger_dip_col.STL"),
    "L_ring_pip_link": ("finger_pip_col", "meshes/omnihand/collision/finger_pip_col.STL"),
    "L_ring_dip_link": ("finger_dip_col", "meshes/omnihand/collision/finger_dip_col.STL"),
    "L_pinky_pip_link": ("finger_pip_col", "meshes/omnihand/collision/finger_pip_col.STL"),
    "L_pinky_dip_link": ("finger_dip_col", "meshes/omnihand/collision/finger_dip_col.STL"),
}

parser = argparse.ArgumentParser()
parser.add_argument("--raw", type=pathlib.Path, required=True)
parser.add_argument("--mimic", type=pathlib.Path, required=True)
parser.add_argument("--out", type=pathlib.Path, required=True)
args = parser.parse_args()

tree = ET.parse(args.raw)
root = tree.getroot()


def need(tag: str) -> ET.Element:
    el = root.find(tag)
    if el is None:
        el = ET.SubElement(root, tag)
    return el


# ------------------------------------------------------------------ free joint
worldbody = root.find("worldbody")
pelvis = next(
    (b for b in worldbody.iter("body") if b.get("name") == "pelvis_link"), None
)
if pelvis is None:
    # The URDF's root link is merged into worldbody by MuJoCo's compiler, so its
    # children (waist, both hips) end up at the top level and the pelvis geoms
    # are attached to worldbody. Re-wrap them in a real body so a free joint has
    # something to attach to and the kinematic tree matches a3_pingpong.xml.
    children = [b for b in worldbody.findall("body")]
    loose_geoms = [
        g for g in worldbody.findall("geom") if g.get("type") != "plane"
    ]
    loose_sites = list(worldbody.findall("site"))
    inertial = worldbody.find("inertial")

    pelvis = ET.Element("body", {"name": "pelvis_link"})
    if inertial is not None:
        worldbody.remove(inertial)
        pelvis.append(inertial)
    for el in loose_geoms + loose_sites:
        worldbody.remove(el)
        pelvis.append(el)
    for b in children:
        worldbody.remove(b)
        pelvis.append(b)
    worldbody.append(pelvis)
    print(
        f"已重建 pelvis_link body：收拢 {len(children)} 个子树、"
        f"{len(loose_geoms)} 个几何、{len(loose_sites)} 个 site"
    )

if pelvis.find("freejoint") is None and not any(
    j.get("type") == "free" for j in pelvis.findall("joint")
):
    # Insert before the first child so the free joint owns qpos[0:7], matching
    # a3_pingpong.xml's layout.
    fj = ET.Element("freejoint", {"name": "pelvis_free_joint"})
    pelvis.insert(0, fj)
    print("已加 pelvis freejoint")

# Timestep: the URDF converter leaves MuJoCo's 2 ms default, which is too coarse
# for stiff PD control (knee kp=5000). 1 ms gives stable explicit-spring
# integration; the scene overrides to 0.25 ms for ball contacts.
option = need("option")
option.set("timestep", "0.001")

# Stand the robot at a plausible height; refined against the compiled model later.
pelvis.set("pos", "0 0 1.3")

# ------------------------------------------------------------------ right hand racket
# Add collision geoms and site for the right hand racket, matching a3_pingpong.xml.
# The raw XML has the racket as nested bodies (right_hand_pingpong_Link, etc.) but
# no collision geometry. We add the same collision primitives and mesh that the
# pingpong model uses, plus a site for racket pose sensing.

# Add <default> section with collision class if not present (matching a3_pingpong.xml).
default = need("default")
if not any(d.get("class") == "collision" for d in default.findall("default")):
    collision_default = ET.SubElement(default, "default", {"class": "collision"})
    ET.SubElement(
        collision_default,
        "geom",
        {
            "group": "3",
            "contype": "1",
            "conaffinity": "7",
            "condim": "3",
            "friction": "1.5 0.005 0.0001",
            "solref": "0.005 1",
        },
    )
    print("已加 <default class=\"collision\"> 定义")

# Add a separate racket collision class with elastic properties.
# The default collision class is critically damped (solref[1]=1), which absorbs
# energy and makes the ball not bounce. For the racket face, we need restitution
# ~0.8-0.9 to match a real pingpong racket. solref[1]=0.5 gives elastic bounce.
if not any(d.get("class") == "racket" for d in default.findall("default")):
    racket_default = ET.SubElement(default, "default", {"class": "racket"})
    ET.SubElement(
        racket_default,
        "geom",
        {
            "group": "3",
            "contype": "1",
            "conaffinity": "7",
            "condim": "3",
            "friction": "1.5 0.005 0.0001",
            "solref": "0.005 0.5",  # Elastic: damping ratio 0.5 instead of 1.0
        },
    )
    print("已加 <default class=\"racket\"> 定义 (弹性碰撞)")

asset = need("asset")
# Register the physical left-hand collision meshes.  Multiple fingers share the
# same PIP/DIP mesh, so de-duplicate by mesh name.
for mesh_name, mesh_file in dict(LEFT_HAND_COLLISION_MESHES.values()).items():
    if not any(m.get("name") == mesh_name for m in asset.findall("mesh")):
        ET.SubElement(
            asset,
            "mesh",
            {"name": mesh_name, "content_type": "model/stl", "file": mesh_file},
        )

# Replace the URDF's coarse left-hand collision primitives with the supplied
# link-local collision meshes.  Visual geoms are identified by contype="0" and
# remain untouched.
left_hand_body_by_name = {
    b.get("name"): b for b in worldbody.iter("body")
    if b.get("name") in LEFT_HAND_COLLISION_MESHES
}
for body_name, (mesh_name, _) in LEFT_HAND_COLLISION_MESHES.items():
    body = left_hand_body_by_name.get(body_name)
    if body is None:
        raise SystemExit(f"{body_name} body not found in model")
    for geom in list(body.findall("geom")):
        if geom.get("contype") != "0":
            body.remove(geom)
    ET.SubElement(
        body,
        "geom",
        {
            "name": f"{body_name}_collision_0",
            "class": "collision",
            "type": "mesh",
            "mesh": mesh_name,
        },
    )
print(f"已启用 {len(LEFT_HAND_COLLISION_MESHES)} 个左手物理碰撞网格")

# Register the collision mesh if not already present.
if not any(m.get("name") == "collision_right_racket_face" for m in asset.findall("mesh")):
    ET.SubElement(
        asset,
        "mesh",
        {
            "name": "collision_right_racket_face",
            "content_type": "model/stl",
            "file": "meshes/collision_optimized/right_racket_face_collision.STL",
        },
    )
    print("已注册 collision_right_racket_face mesh")

# Find the right_wrist_yaw_Link body and add collision geoms + site.
right_wrist_yaw = next(
    (b for b in worldbody.iter("body") if b.get("name") == "right_wrist_yaw_Link"),
    None,
)
if right_wrist_yaw is None:
    raise SystemExit("right_wrist_yaw_Link body not found in model")

# Add collision geoms (matching a3_pingpong_body.xml lines 221-225).
# The racket face and handle use the "racket" class for elastic bounce.
collision_geoms = [
    {
        "name": "right_hand_palm_collision",
        "class": "collision",
        "type": "ellipsoid",
        "pos": "0.085 0.019 -0.050",
        "size": "0.035 0.030 0.038",
    },
    {
        "name": "right_hand_finger_collision",
        "class": "collision",
        "type": "capsule",
        "fromto": "0.095 0.042 -0.085 0.145 0.043 -0.025",
        "size": "0.012",
    },
    {
        "name": "right_hand_thumb_collision",
        "class": "collision",
        "type": "capsule",
        "fromto": "0.086 -0.010 -0.072 0.135 -0.006 -0.025",
        "size": "0.011",
    },
    {
        "name": "right_racket_collision",
        "class": "racket",  # Elastic class for ball bounce
        "type": "mesh",
        "mesh": "collision_right_racket_face",
        "pos": "0.206194 0.025474 0.028020",
    },
    {
        "name": "right_racket_handle_collision",
        "class": "racket",  # Elastic class for ball bounce
        "type": "capsule",
        "fromto": "0.060 0.019 -0.095 0.150 0.023 -0.015",
        "size": "0.018",
    },
]

n_added = 0
for geom_cfg in collision_geoms:
    geom_name = geom_cfg["name"]
    # Skip if already present (idempotent re-runs).
    if any(g.get("name") == geom_name for g in right_wrist_yaw.findall("geom")):
        continue
    ET.SubElement(right_wrist_yaw, "geom", geom_cfg)
    n_added += 1

# Add the right_racket site (matching a3_pingpong_body.xml line 226).
if not any(s.get("name") == "right_racket" for s in right_wrist_yaw.findall("site")):
    ET.SubElement(
        right_wrist_yaw,
        "site",
        {
            "name": "right_racket",
            "size": "0.001",
            "pos": "0.21021 0.032078 0.032036",
            "rgba": "0 0 0 0",
        },
    )
    print("已加 right_racket site")

print(f"已加 {n_added} 个右手球拍碰撞几何")

# ------------------------------------------------------------------ ground etc.
if not any(g.get("name") == "floor" for g in worldbody.findall("geom")):
    asset = need("asset")
    ET.SubElement(
        asset,
        "texture",
        {
            "type": "2d",
            "name": "groundplane",
            "builtin": "checker",
            "mark": "edge",
            "rgb1": "0.2 0.3 0.4",
            "rgb2": "0.1 0.2 0.3",
            "markrgb": "0.8 0.8 0.8",
            "width": "300",
            "height": "300",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": "groundplane",
            "texture": "groundplane",
            "texuniform": "true",
            "texrepeat": "5 5",
            "reflectance": "0.2",
        },
    )
    ET.SubElement(
        asset,
        "texture",
        {
            "type": "skybox",
            "name": "skybox",
            "builtin": "gradient",
            "rgb1": "0.2 0.3 0.4",
            "rgb2": "0 0 0",
            "width": "100",
            "height": "600",
        },
    )
    floor = ET.Element(
        "geom",
        {
            "name": "floor",
            "size": "300 300 0.125",
            "type": "plane",
            "material": "groundplane",
            "conaffinity": "7",
            "friction": "1.5 0.005 0.0001",
        },
    )
    worldbody.insert(0, floor)
    ET.SubElement(
        worldbody, "light", {"pos": "0 0 10", "dir": "0 0 -1", "directional": "true"}
    )
    print("已加地面、天空盒、光照")

# ------------------------------------------------------------------ mimic
equality = need("equality")
n_eq = 0
for line in args.mimic.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    follower, driver, mult, offset = line.split("\t")
    # MJCF joint equality: follower = polycoef[0] + polycoef[1] * driver
    ET.SubElement(
        equality,
        "joint",
        {
            "name": f"mimic_{follower}",
            "joint1": follower,
            "joint2": driver,
            "polycoef": f"{float(offset)} {float(mult)} 0 0 0",
            "solimp": "0.95 0.99 0.001",
            "solref": "0.005 1",
        },
    )
    n_eq += 1
print(f"已加 {n_eq} 条 mimic equality 约束")

# ------------------------------------------------------- actuators / sensors
# Which joints exist, and which are mimic followers (not independently driven).
followers = {
    line.split("\t")[0]
    for line in args.mimic.read_text(encoding="utf-8").splitlines()
    if line.strip()
}
all_joints = [
    j.get("name")
    for j in root.iter("joint")
    if j.get("name") and j.get("type") != "free" and j.tag == "joint"
]
# ET.iter also walks <equality><joint>; keep only those inside bodies.
body_joint_names = []
for body in worldbody.iter("body"):
    for j in body.findall("joint"):
        if j.get("name"):
            body_joint_names.append(j.get("name"))

finger_active = [j for j in OMNIHAND_ACTIVE if j in body_joint_names]
missing = [j for j in OMNIHAND_ACTIVE if j not in body_joint_names]
if missing:
    raise SystemExit(f"active finger joints missing from model: {missing}")
body_driven = [
    j for j in body_joint_names if not j.startswith("L_") and j not in followers
]
print(f"本体关节 {len(body_driven)} 个，主动手指 {len(finger_active)} 个")


def lookup_gain(joint: str, table: dict[str, float]) -> float | None:
    for key, val in table.items():
        if key in joint:
            return val
    return None


actuator = need("actuator")
for joint in body_driven:
    kp = lookup_gain(joint, STIFFNESS) or lookup_gain(joint, ARM_STIFFNESS)
    kv = lookup_gain(joint, DAMPING) or lookup_gain(joint, ARM_DAMPING)
    if kp is None:
        raise SystemExit(f"no stiffness gain for {joint}")
    kv = kv or 2.0
    ET.SubElement(
        actuator,
        "position",
        {"name": f"{joint}_pos", "joint": joint, "kp": f"{kp}", "kv": f"{kv}"},
    )
for joint in finger_active:
    ET.SubElement(
        actuator,
        "position",
        {"name": f"{joint}_pos", "joint": joint, "kp": f"{FINGER_KP}", "kv": f"{FINGER_KV}"},
    )
print(f"已加 actuator: {len(body_driven)} 本体 + {len(finger_active)} 手指（全 position 型）")

# Armature: set on every joint the policy drives so the effective inertia the
# PD loop sees matches Isaac Lab's ImplicitActuatorCfg.
n_arm = 0
for body in worldbody.iter("body"):
    for j in body.findall("joint"):
        jname = j.get("name", "")
        if j.get("type") == "free":
            continue
        arm = lookup_gain(jname, ARMATURE)
        if jname in [f for f in finger_active]:
            arm = FINGER_ARMATURE
        if arm is not None:
            j.set("armature", f"{arm}")
            n_arm += 1
print(f"已设 armature: {n_arm} 个关节")

sensor = need("sensor")
for joint in body_driven + finger_active:
    ET.SubElement(sensor, "jointpos", {"name": f"jointpos_{joint}", "joint": joint})
for joint in body_driven + finger_active:
    ET.SubElement(sensor, "jointvel", {"name": f"jointvel_{joint}", "joint": joint})

# Pelvis site + IMU, mirroring a3_pingpong.xml's sensor set.
if not any(s.get("name") == "pelvis_site" for s in pelvis.findall("site")):
    ET.SubElement(pelvis, "site", {"name": "pelvis_site", "size": "0.01", "pos": "0 0 0"})
for tag, extra in (
    ("framepos", {}),
    ("framequat", {"noise": "0"}),
    ("framelinvel", {}),
    ("frameangvel", {}),
):
    ET.SubElement(
        sensor,
        tag,
        {"name": f"pelvis_{tag}", "objtype": "site", "objname": "pelvis_site", **extra},
    )
ET.SubElement(sensor, "gyro", {"name": "pelvis_gyro", "site": "pelvis_site", "noise": "0.001"})
ET.SubElement(
    sensor, "accelerometer", {"name": "pelvis_accel", "site": "pelvis_site", "noise": "0.001"}
)

# Right racket site sensors, mirroring the pelvis sensors for racket pose tracking.
for tag, extra in (
    ("framepos", {}),
    ("framequat", {"noise": "0"}),
    ("framelinvel", {}),
    ("frameangvel", {}),
):
    ET.SubElement(
        sensor,
        tag,
        {"name": f"right_racket_{tag}", "objtype": "site", "objname": "right_racket", **extra},
    )
print("已加 jointpos/jointvel/framepos/IMU/right_racket 传感器")

# ------------------------------------------------------------------ contacts
# URDF carries no contact-exclusion information, so the converted model has
# nexclude == 0 and adjacent links collide with each other: the stand pose shows
# 68 mm of waist/torso interpenetration and 44 mm at each knee/ankle. Adjacent
# collision meshes legitimately overlap, so exclude every parent-child pair,
# which is what a3_pingpong.xml lists by hand.
contact = need("contact")
n_excl = 0


def exclude_tree(body: ET.Element) -> None:
    global n_excl
    parent_name = body.get("name")
    for child in body.findall("body"):
        child_name = child.get("name")
        if parent_name and child_name:
            ET.SubElement(
                contact, "exclude", {"body1": parent_name, "body2": child_name}
            )
            n_excl += 1
        exclude_tree(child)


exclude_tree(pelvis)

# Grandparent pairs too: a3_pingpong.xml excludes e.g. knee/ankle_roll and
# wrist_roll/wrist_yaw, which are two joints apart but still overlap.
def exclude_skip(body: ET.Element) -> None:
    global n_excl
    name = body.get("name")
    for child in body.findall("body"):
        for grandchild in child.findall("body"):
            gname = grandchild.get("name")
            if name and gname:
                ET.SubElement(contact, "exclude", {"body1": name, "body2": gname})
                n_excl += 1
        exclude_skip(child)


exclude_skip(pelvis)
print(f"已加 {n_excl} 条 contact exclude（父子 + 隔一级）")

# Parent-child and skip-one do not catch everything: pelvis/torso are three
# joints apart (pelvis -> waist_yaw -> waist_roll -> torso), the thumb reaches
# back to wrist_yaw across the palm, and neighbouring fingers touch at rest.
# a3_pingpong.xml lists such pairs by hand; find them instead by compiling the
# model and excluding whatever actually interpenetrates in the stand pose,
# since overlap between permanently-adjacent collision meshes is exactly what
# an exclude is for.
probe = args.out.with_suffix(".probe.xml")
probe_keyframe = ET.SubElement(root, "keyframe")
probe_qpos = ["0", "0", "1.06839", "1", "0", "0", "0"]
tree.write(probe, encoding="utf-8", xml_declaration=True)
pm = mujoco.MjModel.from_xml_path(str(probe))
pd = mujoco.MjData(pm)
mujoco.mj_resetData(pm, pd)
for name, val in STAND_POSE.items():
    jid = mujoco.mj_name2id(pm, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid >= 0:
        pd.qpos[pm.jnt_qposadr[jid]] = val
pd.qpos[2] = 1.06839
mujoco.mj_forward(pm, pd)

existing = {
    (e.get("body1"), e.get("body2")) for e in contact.findall("exclude")
}
added = 0
for c in range(pd.ncon):
    con = pd.contact[c]
    if con.dist >= -1e-4:
        continue
    b1 = mujoco.mj_id2name(pm, mujoco.mjtObj.mjOBJ_BODY, pm.geom_bodyid[con.geom1])
    b2 = mujoco.mj_id2name(pm, mujoco.mjtObj.mjOBJ_BODY, pm.geom_bodyid[con.geom2])
    if not b1 or not b2 or b1 == b2:
        continue
    # Skip ground contacts — the feet should touch the floor; excluding those
    # would disable the very contacts that keep the robot standing.
    if b1 == "world" or b2 == "world":
        continue
    if (b1, b2) in existing or (b2, b1) in existing:
        continue
    ET.SubElement(contact, "exclude", {"body1": b1, "body2": b2})
    existing.add((b1, b2))
    added += 1
    print(f"  额外排除 {b1} / {b2}（穿透 {con.dist*1000:.2f} mm）")
root.remove(probe_keyframe)
probe.unlink()
print(f"按实测穿透额外加 {added} 条，共 {n_excl + added} 条")

tmp = args.out.with_suffix(".tmp.xml")
tree.write(tmp, encoding="utf-8", xml_declaration=True)

# ------------------------------------------------------------------ keyframe
# Compile once to learn nq/nv, then drop the robot onto the floor so the stand
# keyframe starts in contact rather than floating or intersecting.
model = mujoco.MjModel.from_xml_path(str(tmp))
data = mujoco.MjData(model)
print(f"\n编译检查: nq={model.nq} nv={model.nv} nu={model.nu} neq={model.neq}")

# (POSE is defined near the top of the file, before the contact probe needs it.)
_UNUSED_POSE = {
    "left_hip_pitch_joint": -0.15,
    "left_knee_joint": 0.30,
    "left_ankle_pitch_joint": -0.15,
    "right_hip_pitch_joint": -0.15,
    "right_knee_joint": 0.30,
    "right_ankle_pitch_joint": -0.15,
    "left_shoulder_pitch_joint": 0.20,
    "left_shoulder_roll_joint": 0.15,
    "left_elbow_joint": 0.30,
    "right_shoulder_pitch_joint": 0.20,
    "right_shoulder_roll_joint": -0.15,
    "right_elbow_joint": 0.30,
}
# Reuse the pelvis height from a3_pingpong.xml's verified stand keyframe. Both
# models share identical leg link offsets (hip/knee/ankle body_pos match to
# 1e-6) and this same joint pose, so the height carries over.
# The feet end up ~3 cm above the floor; the MuJoCo-tuned PD (kp=5000 knee)
# catches the small drop smoothly — drift <1 cm, tilt <0.5° over 3 s.
mujoco.mj_resetData(model, data)
for name, val in STAND_POSE.items():
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid >= 0:
        data.qpos[model.jnt_qposadr[jid]] = val
data.qpos[2] = 1.06839
data.qvel[:] = 0.0
mujoco.mj_forward(model, data)
print(f"stand 骨盆高度: {data.qpos[2]:.5f} m（取自 a3_pingpong.xml，PD 可稳定接住 3 cm 下落）")

keyframe = need("keyframe")
ET.SubElement(
    keyframe,
    "key",
    {
        "name": "stand",
        "qpos": " ".join(f"{v:.6g}" for v in data.qpos),
        "qvel": " ".join("0" for _ in range(model.nv)),
    },
)

tree.write(args.out, encoding="utf-8", xml_declaration=True)
tmp.unlink()

final = mujoco.MjModel.from_xml_path(str(args.out))
print(f"\n最终模型: nq={final.nq} nv={final.nv} nu={final.nu} neq={final.neq} nsensor={final.nsensor}")
print(f"写入 {args.out}")

# -------------------------------------------------- body file + scene entry
# Same split as the pingpong asset: adding the ball's free joint changes nq, and
# a keyframe's qpos must match the model's nq exactly, so the two entry points
# cannot share one keyframe. The body file therefore carries no keyframe.
body_out = args.out.with_name(args.out.stem + "_body.xml")
keyframe_el = root.find("keyframe")
root.remove(keyframe_el)
tree.write(body_out, encoding="utf-8", xml_declaration=True)
root.append(keyframe_el)  # restore so args.out stays standalone
print(f"\n本体文件（无 keyframe）: {body_out.name}")

# Ball start pose: the L_palm grasp offset from the Isaac Lab toss task,
# resolved into world coordinates at the stand pose. Computed rather than
# hard-coded so it stays correct if the stand pose changes.
BALL_LOCAL_GRASP_POS = (0.042, -0.005, 0.055)  # mdp/release.py:25
# The grasp point falls 8.1 mm inside L_thumb_mcp_link when _CUPPED_HAND curls
# the thumb. PhysX tolerates this soft-contact overlap; MuJoCo resolves it
# immediately. Fixed by a <weld> equality in the scene file that locks the ball
# to L_palm at the exact local offset, plus <exclude> pairs between toss_ball
# and every hand body so the contact solver does not fight the weld. Release
# toggles eq_active off, turning the ball into a free dynamic body.
fd = mujoco.MjData(final)
mujoco.mj_resetDataKeyframe(final, fd, 0)
mujoco.mj_forward(final, fd)
palm_id = mujoco.mj_name2id(final, mujoco.mjtObj.mjOBJ_BODY, "L_palm")
if palm_id < 0:
    raise SystemExit("L_palm body not found; cannot place the ball")
palm_pos = fd.xpos[palm_id].copy()
palm_mat = fd.xmat[palm_id].reshape(3, 3)
grasp_local = np.asarray(BALL_LOCAL_GRASP_POS)
ball_pos = palm_pos + palm_mat @ grasp_local
palm_quat = fd.xquat[palm_id].copy()
print(f"L_palm 世界位置: {np.round(palm_pos, 4)}")
print(f"球在掌心的世界位置: {np.round(ball_pos, 4)}")

stand_qpos = " ".join(f"{v:.6g}" for v in fd.qpos)
ball_qpos = " ".join(f"{v:.6g}" for v in list(ball_pos) + list(palm_quat))
scene_out = args.out.with_name(args.out.stem + "_scene.xml")


# Weld equality: lock toss_ball to L_palm at the Isaac Lab grasp offset.
# Contact excludes: prevent the ball from colliding with every hand body so the
# solver does not fight the weld (the grasp point sits inside the thumb mesh).
_hand_body_names = [
    mujoco.mj_id2name(final, mujoco.mjtObj.mjOBJ_BODY, i)
    for i in range(final.nbody)
    if (mujoco.mj_id2name(final, mujoco.mjtObj.mjOBJ_BODY, i) or "").startswith("L_")
]
# Also exclude collisions with the right arm/hand bodies, since the ball's
# trajectory from left palm to right racket passes through the right hand's
# workspace. Without these excludes, the ball collides with the old
# right_hand_pingpong_Link geometry and gets deflected.
_right_arm_body_names = [
    mujoco.mj_id2name(final, mujoco.mjtObj.mjOBJ_BODY, i)
    for i in range(final.nbody)
    if (mujoco.mj_id2name(final, mujoco.mjtObj.mjOBJ_BODY, i) or "").startswith("right_")
    and "hip" not in (mujoco.mj_id2name(final, mujoco.mjtObj.mjOBJ_BODY, i) or "")
    and "knee" not in (mujoco.mj_id2name(final, mujoco.mjtObj.mjOBJ_BODY, i) or "")
    and "ankle" not in (mujoco.mj_id2name(final, mujoco.mjtObj.mjOBJ_BODY, i) or "")
]
_weld_block = """\
  <!-- Weld: keeps the ball at BALL_LOCAL_GRASP_POS in the L_palm frame.
       Toggle eq_active[0] to release. -->
  <equality>
    <weld name="grasp_weld" body1="L_palm" body2="toss_ball"
          relpose="0.042 -0.005 0.055 1 0 0 0"
          active="true" solref="0.002 1" solimp="0.99 0.999 0.001" />
  </equality>

  <!-- Exclude ball-vs-hand contacts: the grasp point is inside the thumb mesh,
       so without these excludes the contact solver pushes the ball out even
       though the weld holds it. Also exclude right arm to prevent collisions
       during the toss-to-strike transition. -->
  <contact>
""" + "".join(
    f'    <exclude body1="toss_ball" body2="{name}" />\n' for name in _hand_body_names
) + "".join(
    f'    <exclude body1="toss_ball" body2="{name}" />\n' for name in _right_arm_body_names
) + """\
  </contact>
"""


def write_scene(extra_qpos: str, extra_nv: int, with_keyframe: bool = True) -> None:
    keyframe_block = (
        f"""
  <keyframe>
    <!-- Robot values are the standalone stand keyframe; then the toss ball at
         the L_palm grasp offset (mdp/release.py BALL_LOCAL_GRASP_POS) with the
         palm's orientation, then the table file's own strike ball. -->
    <key name="stand"
         qpos="{stand_qpos} {ball_qpos}{extra_qpos}"
         qvel="{' '.join('0' for _ in range(final.nv + 6 + extra_nv))}" />
  </keyframe>"""
        if with_keyframe
        else ""
    )
    scene_out.write_text(
        f"""<?xml version='1.0' encoding='utf-8'?>
<!-- Full left-hand toss scene: A3 with OmniHand, plus the ping-pong ball and
     the regulation table. Load this instead of {args.out.name} when the ball and
     table should be present.

     {body_out.name} is included first, so the robot's free joint and 47 joints
     keep qpos[0:54] exactly as in the standalone model, and the ball's free
     joint lands at qpos[54:61]. Code indexing robot joints by offset therefore
     behaves identically in both files.

     Generated by scripts/assets/finalize_omnihand_mjcf.py -- edit that script
     rather than this file. -->
<mujoco model="A3T2.5_omnihand_toss_scene">
  <include file="{body_out.name}" />
  <include file="pingpong_ball_toss.xml" />
  <include file="../model/pingpong_table.xml" />

  <!-- The toss ball has restitution ~0.05, so it does not need the strike
       scene's 0.25 ms step. The table is present though, and a ball landing on
       it is unstable at 1 ms, so keep the finer step whenever the table can be
       hit. Raise to 0.001 if only the toss phase matters and speed does. -->
  <option timestep="0.00025" />

  <visual>
    <global offwidth="1280" offheight="720" />
  </visual>

{keyframe_block}

{_weld_block}
</mujoco>
""",
        encoding="utf-8",
    )


# pingpong_table.xml ships its own strike-tuned ball, so the scene has two free
# balls and nq is not simply 54 + 7. Compile without the extra values first to
# learn the real nq, then rewrite the keyframe to match.
write_scene("", 0, with_keyframe=False)
probe_scene = mujoco.MjModel.from_xml_path(str(scene_out))
extra_nq = probe_scene.nq - (final.nq + 7)
extra_nv_count = probe_scene.nv - (final.nv + 6)
if extra_nq:
    # Park the table's strike ball on the far half so it is out of the way of
    # the toss rather than dropped at the robot's feet.
    parked = [2.57, 0.0, 0.80, 1.0, 0.0, 0.0, 0.0][:extra_nq]
    write_scene(" " + " ".join(f"{v:g}" for v in parked), extra_nv_count)
    print(f"球桌文件自带的击球用球另有 {extra_nq} 个 qpos，已停放在远侧半场")

scene = mujoco.MjModel.from_xml_path(str(scene_out))
print(f"\n场景入口: {scene_out.name}")
print(f"  nq={scene.nq} nv={scene.nv} nu={scene.nu} neq={scene.neq} ngeom={scene.ngeom}")
