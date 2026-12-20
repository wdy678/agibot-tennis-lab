"""Length-unit invariance test of the TL13 PhysX plant. Always return SI."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import physx_plant as pp
from contact_probe import r, ORIGINAL, controller

SCALE = {"metre":1., "dm":10., "cm":100.}
PROBE = r.PREV.parent/"20261219-020040Z_EXP-20261219-TL14B_probe"
SHAPE = pp.shape
TENDON = pp.px.PhysxArticulation.create_fixed_tendon


class ModelUnits:
    def __init__(self,m,L):
        self.m=m
        for field in ("body_pos","body_ipos","geom_pos","geom_size"):
            setattr(self,field,L*getattr(m,field))
        for field in ("body_inertia","dof_armature","actuator_gainprm","actuator_biasprm","jnt_actfrcrange"):
            setattr(self,field,L**2*getattr(m,field))
        self.opt=SimpleNamespace(gravity=m.opt.gravity*L)

    def __getattr__(self,name):
        return getattr(self.m,name)


def make_plant(mode):
    L=SCALE[mode]

    def scaled_tendon(body,*args,stiffness,damping,**kwargs):
        return TENDON(body,*args,stiffness=stiffness*L**2,damping=damping*L**2,**kwargs)

    def scaled_shape(m,g):
        if m.geom_type[g]==7:
            mu=float(m.geom_friction[g,0])
            mat=pp.px.PhysxMaterial(mu,mu,0.)
            vertices=pp.audit.mesh(m,g)
            geom=pp.px.PhysxCollisionShapeConvexMesh(vertices*1000,np.full(3,.001*L,np.float32),mat)
            loc=pp.P(m.geom_pos[g],m.geom_quat[g])
        else:
            geom,loc=SHAPE(m,g)
        geom.contact_offset=.00005*L
        geom.rest_offset=0.
        return geom,loc

    class Scaled(ORIGINAL):
        def __init__(self,m,q):
            x=q.copy()
            x[:3]*=L
            x[54:57]*=L
            with patch.object(pp,"shape",scaled_shape),patch.object(
                    pp.px.PhysxArticulation,"create_fixed_tendon",scaled_tendon):
                super().__init__(ModelUnits(m,L),x)

        def contacts(self):
            for a,b,d,*v in super().contacts():
                yield a,b,d/L,*(np.asarray(v[:3])/L),*v[3:6],v[6]/L,*(np.asarray(v[7:])/L)

        def state(self):
            q,v=super().state()
            q[:3]/=L
            q[54:57]/=L
            v[:3]/=L
            v[53:56]/=L
            return q,v

        def check(self,d):
            m=self.m.m
            pmax=amax=0.
            for i,link in self.links.items():
                if not i:
                    continue
                pose=link.entity_pose
                pmax=max(pmax,np.linalg.norm(pose.p/L-d.xpos[i]))
                amax=max(amax,(pp.rotation(d.xquat[i]).inv()*pp.rotation(pose.q)).magnitude())
                if i!=66:
                    np.testing.assert_allclose(link.mass,m.body_mass[i],rtol=1e-5)
                    np.testing.assert_allclose(link.inertia/L**2,m.body_inertia[i],rtol=1e-5)
            for j,joint in self.drives.items():
                np.testing.assert_allclose(joint.armature/L**2,[m.dof_armature[m.jnt_dofadr[j]]],rtol=1e-5)
            for sh in self.geometry:
                np.testing.assert_allclose(sh.contact_offset/L,.00005,rtol=1e-5)
            np.testing.assert_allclose(self.state()[0],d.qpos,atol=2e-7)
            assert pmax<=.00005 and amax<=.0001
            return dict(position_m=pmax,angle_rad=amax,length_scale=L,shapes=len(self.geometry))
    return Scaled


def batches():
    return [[r.job("P",mode,arm=a) for mode in SCALE] for a in "AB"]


def summary(rows,groups):
    passed=[e["profile"] for e in rows if e["safe_pass"] and e["arm"]=="B"]
    return dict(branch="S" if len(rows)==6 and "metre" not in passed and passed else "F",
                recovered=passed)


def install():
    r.HERE=Path(__file__).resolve()
    r.CONTRACT=r.ROOT/"docs/research_agent/contracts/EXP-20261219-TL14C-units.md"
    r.PARENTS=[r.sc.BASE,r.PREV,PROBE]
    r.TESTS=["test_unit_probe.py"]
    r.controller=controller
    r.batches=batches
    r.summary=summary
    r.p.PhysxPlant=make_plant("metre")


if __name__=="__main__":
    import sys,json
    install()
    if sys.argv[1]=="worker":
        r.p.PhysxPlant=make_plant(json.loads(sys.argv[3])["profile"])
    r.main()
