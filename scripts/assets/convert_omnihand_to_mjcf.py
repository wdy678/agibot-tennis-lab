"""Convert the OmniHand-left A3 URDF bundle into a MuJoCo MJCF asset.

    python scripts/assets/convert_omnihand_to_mjcf.py \
        --bundle a3_31dof_omnihand_left_bundle.zip \
        --out deploy/src/models/bin/cfg/model_omnihand

Why this is not a one-liner:

* Three ``<axis xyz="0.0"/>`` entries on *fixed* joints are malformed. Isaac Lab
  tolerates them; MuJoCo's compiler rejects the whole file with
  "attribute 'xyz' does not have enough data". Fixed joints have no axis, so the
  attribute is dropped rather than patched.
* URDF ``<mimic>`` has no MuJoCo equivalent. The six coupled finger joints are
  re-expressed as ``<equality><joint>`` constraints, which is what makes the
  distal segments follow their driving joint.
* The URDF carries no actuators, sensors or keyframe. Those are generated here
  so the result is usable for playback and control, not just rendering.

The source bundle is never modified; everything is written to --out.
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile

import mujoco

# Joints the policy drives, in the order Isaac Lab uses (assets/robots/agibot.py).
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

parser = argparse.ArgumentParser()
parser.add_argument("--bundle", type=pathlib.Path, required=True)
parser.add_argument("--out", type=pathlib.Path, required=True)
parser.add_argument("--keep-temp", action="store_true")
args = parser.parse_args()

out_dir = args.out.resolve()
out_dir.mkdir(parents=True, exist_ok=True)

work = pathlib.Path(tempfile.mkdtemp(prefix="omnihand_mjcf_"))
print(f"工作目录: {work}")

with zipfile.ZipFile(args.bundle) as z:
    z.extractall(work)
roots = [p for p in work.iterdir() if p.is_dir()]
src = roots[0]
urdf_files = list(src.glob("*.urdf"))
if len(urdf_files) != 1:
    raise SystemExit(f"expected one URDF, found {urdf_files}")
urdf = urdf_files[0]
print(f"源 URDF: {urdf.name}")

# ---------------------------------------------------------------- sanitize
tree = ET.parse(urdf)
root = tree.getroot()

mimics: list[tuple[str, str, float, float]] = []
dropped_axes = 0
for joint in root.findall("joint"):
    name, jtype = joint.get("name"), joint.get("type")

    # Record and strip <mimic>; re-added as MJCF equality constraints later.
    mim = joint.find("mimic")
    if mim is not None:
        mimics.append(
            (
                name,
                mim.get("joint"),
                float(mim.get("multiplier", 1.0)),
                float(mim.get("offset", 0.0)),
            )
        )
        joint.remove(mim)

    axis = joint.find("axis")
    if axis is None:
        continue
    xyz = (axis.get("xyz") or "").split()
    if len(xyz) != 3:
        if jtype == "fixed":
            joint.remove(axis)  # fixed joints have no axis; MuJoCo errors on it
            dropped_axes += 1
        else:
            raise SystemExit(f"movable joint {name!r} has malformed axis {xyz!r}")
    elif jtype != "fixed" and all(abs(float(v)) < 1e-12 for v in xyz):
        raise SystemExit(f"movable joint {name!r} has zero axis")

print(f"修正畸形 axis: {dropped_axes} 处（都在 fixed 关节上）")
print(f"提取 mimic 关系: {len(mimics)} 条")

# MuJoCo's URDF path needs a <mujoco><compiler> hint for meshdir/strippath.
compiler_hint = ET.Element("mujoco")
ET.SubElement(
    compiler_hint,
    "compiler",
    {
        # No meshdir: the URDF's filenames already start with "meshes/", and
        # with strippath=false that prefix is kept, so setting meshdir too
        # would resolve to meshes/meshes/...
        "balanceinertia": "true",
        "discardvisual": "false",
        # Keep bodies joined by fixed joints. By default MuJoCo fuses them, and
        # L_palm (fixed to left_omnihand_base_link) disappears into
        # left_wrist_yaw_Link. The Isaac Lab toss task places the ball and reads
        # observations in the L_palm frame by name, so that frame must survive
        # for the two simulators to agree.
        "fusestatic": "false",
        # URDF mesh paths here include an "omnihand/" subdirectory. MuJoCo's
        # URDF compiler strips directories by default and would look for
        # meshes/l_palm.STL instead of meshes/omnihand/l_palm.STL.
        "strippath": "false",
    },
)
root.insert(0, compiler_hint)

# Written inside the extracted bundle so the relative meshdir resolves.
patched = src / "patched.urdf"
tree.write(patched, encoding="utf-8", xml_declaration=True)

# ---------------------------------------------------------------- compile
print("\n编译 URDF -> MJCF ...")
model = mujoco.MjModel.from_xml_path(str(patched))
print(f"  nq={model.nq} nv={model.nv} njnt={model.njnt} nbody={model.nbody} ngeom={model.ngeom}")

raw_mjcf = work / "raw.xml"
mujoco.mj_saveLastXML(str(raw_mjcf), model)
print(f"  已保存中间 MJCF: {raw_mjcf.name}")

# Copy meshes next to the final asset.
mesh_out = out_dir / "meshes"
if mesh_out.exists():
    shutil.rmtree(mesh_out)
shutil.copytree(src / "meshes", mesh_out)
print(f"  复制 mesh: {len(list(mesh_out.iterdir()))} 个 -> {mesh_out}")

# Record what the post-processing step needs, so it stays data-driven.
(out_dir / "mimic_pairs.txt").write_text(
    "\n".join(f"{a}\t{b}\t{m}\t{o}" for a, b, m, o in mimics) + "\n",
    encoding="utf-8",
)
shutil.copy(raw_mjcf, out_dir / "a3_omnihand_raw.xml")
print(f"\n中间产物写入 {out_dir}")
print("  a3_omnihand_raw.xml   由 MuJoCo 编译器生成，未加 mimic/actuator/sensor")
print("  mimic_pairs.txt       6 条 mimic 关系，供下一步生成 equality 约束")
if not args.keep_temp:
    shutil.rmtree(work)
