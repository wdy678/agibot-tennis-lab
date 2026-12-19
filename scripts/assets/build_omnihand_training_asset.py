#!/usr/bin/env python3
"""Build a deterministic Isaac-Lab training copy of the A3 + left OmniHand URDF.

The source bundle is never modified.  The derived copy only removes invalid
axis/limit tags from fixed joints and gives massless fixed marker links a tiny,
explicit inertia so they cannot silently become 1 kg bodies when fixed-joint
merging is disabled during diagnostics.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET


VIRTUAL_LINK_MASS_KG = 1.0e-4
VIRTUAL_LINK_INERTIA = 1.0e-10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    source_urdf = source / "a3_31dof_omnihand_left.urdf"
    output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source / "meshes", output / "meshes", dirs_exist_ok=True)

    tree = ET.parse(source_urdf)
    robot = tree.getroot()

    fixed_axes_removed: list[str] = []
    for joint in robot.findall("joint"):
        if joint.get("type") != "fixed":
            continue
        axis = joint.find("axis")
        if axis is not None:
            joint.remove(axis)
            fixed_axes_removed.append(joint.get("name", ""))
        limit = joint.find("limit")
        if limit is not None:
            joint.remove(limit)

    virtual_links_fixed: list[str] = []
    for link in robot.findall("link"):
        if link.find("inertial") is not None:
            continue
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
        ET.SubElement(inertial, "mass", {"value": f"{VIRTUAL_LINK_MASS_KG:.6g}"})
        ET.SubElement(
            inertial,
            "inertia",
            {
                "ixx": f"{VIRTUAL_LINK_INERTIA:.6g}",
                "ixy": "0",
                "ixz": "0",
                "iyy": f"{VIRTUAL_LINK_INERTIA:.6g}",
                "iyz": "0",
                "izz": f"{VIRTUAL_LINK_INERTIA:.6g}",
            },
        )
        virtual_links_fixed.append(link.get("name", ""))

    ET.indent(tree, space="  ")
    output_urdf = output / "a3_31dof_omnihand_left_training.urdf"
    tree.write(output_urdf, encoding="utf-8", xml_declaration=True)
    print(f"wrote={output_urdf}")
    print(f"fixed_axes_removed={fixed_axes_removed}")
    print(f"virtual_links_fixed={virtual_links_fixed}")


if __name__ == "__main__":
    main()
