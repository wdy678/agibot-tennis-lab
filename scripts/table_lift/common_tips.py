"""TL19. A single ball-only contact surface per tip in each simulator."""
from pathlib import Path
import xml.etree.ElementTree as ET
from unittest.mock import patch

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

import paired_points as parent
from contact_probe import ORIGINAL
from criteria import Sensors
from inside_probe import FINGERS,fit
from paired_points import r
from scale_onset import TL17
from servo import audit
from tip_onset import TARGET, read

TL18 = TARGET.parent/"20261220-125008Z_EXP-20261220-TL18_scaled"
BASE_SOURCE = r.w.source
BASELINE = r.baseline
DIGITS = ("thumb","index","ring")


def names(digit):
    return f"L_{digit}_dip_link_collision_0",f"L_{digit}_contact_sphere"


def ids(m):
    return [(m.geom(mn).id,m.geom(sn).id) for mn,sn in map(names,DIGITS)]


def allowed(m):
    flags = m.geom_contype[:,None] & m.geom_conaffinity[None,:]
    np.fill_diagonal(flags,0)  # The same geom never forms a collision pair with itself.
    return (flags | flags.T) != 0


def source():
    base,order=BASE_SOURCE()
    pads=fit(base,2)
    tree=ET.parse(audit.BODY)
    for node in tree.findall("./asset/mesh"):
        node.set("file",str(audit.BODY.parent/node.get("file")))
    for part in audit.ALIGN:
        link=tree.find(f'.//body[@name="L_thumb_{part}_link"]')
        link.find(f'geom[@mesh="thumb_{part}_col"]').set(
            "quat",link.find(f'geom[@mesh="thumb_{part}"]').get("quat"))
    tree.find("option").set("timestep",str(r.STEP))
    table=ET.parse(audit.TABLE)
    table.find('.//geom[@name="pingpong_ball"]').attrib.update(contype="2",conaffinity="9")
    tree.getroot().extend(table.getroot())
    for digit,g in zip(DIGITS,FINGERS):
        mn,sn=names(digit)
        assert base.geom(mn).id==g
        link=tree.find(f'.//body[@name="L_{digit}_dip_link"]')
        link.find(f'geom[@name="{mn}"]').attrib.update(contype="16",conaffinity="17")
        rot=Rotation.from_quat(np.roll(base.geom_quat[g],-1))
        loc=base.geom_pos[g]+rot.apply(pads[g]["local_mm"]*.001)
        ET.SubElement(link,"geom",{"name":sn,"type":"sphere","size":".002",
            "pos":" ".join(map(str,loc)),"class":"collision","density":"0",
            "contype":"8","conaffinity":"0"})
    m=mj.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding="unicode"))
    m.opt.integrator=base.opt.integrator
    for field in ("qpos0","jnt_range","body_mass","body_pos","body_quat","body_inertia",
                  "body_ipos","body_iquat","dof_armature","actuator_gainprm",
                  "actuator_biasprm","actuator_trnid","eq_data","jnt_actfrcrange"):
        np.testing.assert_array_equal(getattr(m,field),getattr(base,field))
    assert m.ngeom==base.ngeom+3
    keep=np.delete(np.arange(m.ngeom),[s for g,s in ids(m)])
    for field in ("geom_pos","geom_quat","geom_type","geom_bodyid","geom_size",
                  "geom_solref","geom_solimp","geom_friction","geom_condim"):
        np.testing.assert_array_equal(getattr(m,field)[keep],getattr(base,field))
    expected=allowed(base)
    ball=base.geom("pingpong_ball").id
    for g in FINGERS:
        expected[ball,g]=expected[g,ball]=False
    current=allowed(m)
    np.testing.assert_array_equal(current[np.ix_(keep,keep)],expected)
    for g,s in ids(m):
        assert m.geom_bodyid[g]==m.geom_bodyid[s]
        assert np.flatnonzero(current[s]).tolist()==[m.geom("pingpong_ball").id]
        for field in ("geom_solref","geom_solimp","geom_friction","geom_condim"):
            np.testing.assert_array_equal(getattr(m,field)[g],getattr(m,field)[s])
    return m,order


class CommonSensors(Sensors):
    def __init__(self,m):
        groups,clouds=audit.hand_data(m)
        # Original 37 clearance shapes already enclose the three contact spheres.
        for digit,(_,sphere) in zip(DIGITS,ids(m)):
            groups[digit].remove(sphere)
        with patch.object(audit,"hand_data",return_value=(groups,clouds)):
            super().__init__(m)
        for mesh,sphere in ids(m):
            self.part[sphere]=self.part[mesh]


class CommonPlant(ORIGINAL):
    def __init__(self,m,q):
        super().__init__(m,q)
        meshes,spheres=map(set,zip(*ids(m)))
        for shape,g in self.geometry.items():
            if g in meshes:
                shape.set_collision_groups([16,4,0,0])
            elif g in spheres:
                shape.set_collision_groups([8,2,0,0])
            elif g==m.geom("pingpong_ball").id:
                shape.set_collision_groups([2,13,0,0])
            elif m.geom_bodyid[g] in (0,66):
                shape.set_collision_groups([4,19,0,0])

    def check(self,d):
        m=self.m
        result=super().check(d)
        groups={g:tuple(shape.get_collision_groups()[:2]) for shape,g in self.geometry.items()}
        ball=m.geom("pingpong_ball").id
        meshes,spheres=map(set,zip(*ids(m)))
        assert len(groups)==len(self.geometry)==75
        for a,(ta,ma) in groups.items():
            for b,(tb,mb) in groups.items():
                if a in spheres or b in spheres:
                    expected=ball in (a,b)
                elif ball in (a,b):
                    expected=a!=b and a not in meshes and b not in meshes
                else:
                    expected=(m.geom_bodyid[a] in (0,66))!=(m.geom_bodyid[b] in (0,66))
                assert bool(ta&mb)==bool(tb&ma)==expected,(a,b)
        result.update(contact_model="TL19-single",pairs=ids(m),body_positions_m=[
                m.geom_pos[s].copy() for g,s in ids(m)])
        return result


def baseline():
    for folder in (TARGET,TL18):
        assert audit.sha(folder/"episodes.json") in r.CONTRACT.read_text()
        assert audit.sha(folder/"episodes.json")==read(folder/"review.json")["episodes_sha"]
    assert all(abs(v["ball_mm"])<=.020 for v in read(TL18/"metrics.json")["differences"].values())
    return BASELINE()


def install():
    parent.install()
    r.HERE=Path(__file__).resolve()
    r.PARENTS.extend([TARGET,TL17,TL18])
    r.TESTS.append("test_common_tips.py")
    r.CONTRACT=r.ROOT/"docs/research_agent/contracts/EXP-20261220-TL19-common.md"
    r.w.source=source
    r.p.PhysxPlant=CommonPlant
    r.Sensors=CommonSensors
    r.baseline=baseline


if __name__=="__main__":
    install()
    r.main()
