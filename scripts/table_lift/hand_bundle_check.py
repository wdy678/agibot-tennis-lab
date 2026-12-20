"""Read only the left hand model, joint lists and meshes. Offline orders only."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from servo import audit

DIGEST = "95cfe4668c9e0149a74dd6b8dbb48807749be7076334cf6cd780de19e4fafd9f"
FOLDER = "a3_31dof_omnihand_left_bundle/"


def reorder(names, desired):
    """Indices to use as values[..., indices] for a named offline recording."""
    if len(names) != len(set(names)) or len(desired) != len(set(desired)) or set(names) != set(desired):
        raise ValueError("missing, duplicate or unexpected joint")
    index = {name: i for i, name in enumerate(names)}
    return [index[name] for name in desired]


def inspect_hand(m, attachment):
    assert audit.sha(Path(attachment)) == audit.sha(audit.BUNDLE) == DIGEST
    xml = ET.parse(audit.BODY)
    with ZipFile(attachment) as bundle:
        def read(name):
            return bundle.read(FOLDER + name)
        urdf = read("a3_31dof_omnihand_left.urdf")
        doc = ET.fromstring(urdf)
        file_order = read("joint_names_active_41.txt").decode().split()
        hand_order = read("omnihand_left_active_10.txt").decode().split()
        meshes = {}
        for el in xml.findall("asset/mesh"):
            name = el.get("file")
            if name.startswith("meshes/omnihand/"):
                digest = hashlib.sha256(read(name)).hexdigest()
                assert digest == audit.sha(audit.BODY.parent / name)
                meshes[name] = digest
    model_order = [m.joint(int(j)).name for j in m.actuator_trnid[:, 0]]
    assert hand_order == model_order[31:] and len(hand_order) == 10 and len(meshes) == 17
    to_model, to_file = reorder(file_order,model_order), reorder(model_order,file_order)
    assert np.array_equal(np.arange(41)[to_model][to_file], np.arange(41))
    links, mimic, limits = {}, {}, {}
    for joint in doc.findall("joint"):
        child = joint.find("child").get("link")
        if not child.startswith(("L_", "left_omnihand_base")):
            continue
        name = joint.get("name")
        body = m.body(child)
        assert m.body(int(m.body_parentid[body.id])).name == joint.find("parent").get("link")
        origin = joint.find("origin")
        xyz, rpy = (np.fromstring(origin.get(k, "0 0 0"), sep=" ") for k in ("xyz", "rpy"))
        angle = (Rotation.from_quat(np.roll(body.quat,-1)).inv()*Rotation.from_euler("xyz", rpy)).magnitude()
        pos = np.linalg.norm(body.pos-xyz)
        assert angle < 1e-6 and pos < 1e-7
        links[name] = dict(child=child, delta_m=pos, delta_rad=angle)
        if joint.get("type") == "fixed":
            continue
        ax = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        ref = m.joint(name)
        np.testing.assert_allclose(ax, ref.axis, atol=1e-8)
        span = np.array([float(joint.find("limit").get(k)) for k in ("lower","upper")])
        limits[name] = float(np.max(abs(ref.range-span)))
        assert limits[name] < 1e-5
        coupling = joint.find("mimic")
        if coupling is None:
            assert name in hand_order
        else:
            slot, = np.flatnonzero(m.eq_obj1id==ref.id)
            parent = coupling.get("joint")
            assert m.joint(parent).id == m.eq_obj2id[slot]
            coeff = [float(coupling.get(k)) for k in ("offset","multiplier")]
            np.testing.assert_allclose(m.eq_data[slot,:5], coeff+[0.,0.,0.], atol=1e-10)
            mimic[name] = dict(parent=parent, multiplier=coeff[1])
    assert len(mimic)==6 and len(limits)==16 and len(links)==24
    tips = {}
    for digit in ("thumb","index","ring"):
        name = f"L_{digit}_dip_link"
        col = doc.find(f'link[@name="{name}"]/collision')
        shape = col.find("geometry/cylinder")
        assert shape is not None
        geom = m.geom(name+"_collision_0")
        tips[digit] = dict(urdf_cylinder=shape.attrib, urdf_origin=col.find("origin").attrib,
                           mj_mesh=m.mesh(int(m.geom_dataid[geom.id])).name)
    return dict(archive_sha256=DIGEST, urdf_sha256=hashlib.sha256(urdf).hexdigest(),
                xml_sha256=audit.sha(audit.BODY), meshes=meshes, links=links, mimic=mimic,
                max_limit_error_rad=max(limits.values()), limits_rad=limits, tips=tips,
                model_order=model_order, file_order=file_order, hand_order=hand_order,
                index_base=0, file_to_model_indices=to_model, model_to_file_indices=to_file,
                differences=sum(i!=j for i,j in enumerate(to_model)))
