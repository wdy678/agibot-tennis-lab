"""Conservative internal spheres for diagnosing lost sphere/convex contacts."""
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial import ConvexHull
from scipy.optimize import minimize, LinearConstraint

from contact_probe import r, ORIGINAL, controller, pp, FINGERS
from servo import POSES, XYZ, audit

MODES={"stock":0,"pad2":2,"pad4":4,"pad6":6}


def fit(m,radius):
    d=mj.MjData(m)
    d.qpos[:54]=POSES[200]
    d.qpos[54:57]=XYZ
    mj.mj_forward(m,d)
    pads={}
    for g in FINGERS:
        v=audit.mesh(m,g)*1000
        equations=ConvexHull(v).equations
        A,b=equations[:,:3],-equations[:,3]
        x=1000*d.geom_xmat[g].reshape(3,3).T@(XYZ-d.geom_xpos[g])
        p=audit.point_to_hull(v,x)
        direction=(x-p)/np.linalg.norm(x-p)
        result=minimize(lambda y: .5*np.sum((y-x)**2), p-radius*direction,
                        jac=lambda y:y-x, method="SLSQP",tol=1e-9,
                        constraints=[LinearConstraint(A,-np.inf,b-radius-.001)])
        pos=result.x
        margin=(b-A@pos).min()-radius
        assert result.success and margin>.00099
        pads[g]=dict(local_mm=pos,clearance_mm=margin,nominal_gap_mm=np.linalg.norm(x-pos)-radius-20)
    return pads


def make_plant(mode):
    rad=MODES[mode]
    class Guarded(ORIGINAL):
        def __init__(self,m,q):
            super().__init__(m,q)
            self.pads=fit(m,rad) if rad else {}
            self.added=[]
            for g,rec in self.pads.items():
                mu=float(m.geom_friction[g,0])
                contact=pp.px.PhysxCollisionShapeSphere(rad*.001,pp.px.PhysxMaterial(mu,mu,0.))
                contact.contact_offset=.00005
                contact.rest_offset=0.
                contact.local_pose=pp.P(m.geom_pos[g],m.geom_quat[g])*pp.P(rec["local_mm"]*.001)
                contact.set_collision_groups([8,2,0,0])
                self.links[m.geom_bodyid[g]].attach(contact)
                self.geometry[contact]=g
                self.added.append(contact)
            if rad:
                for sh,g in self.geometry.items():
                    if g==m.geom("pingpong_ball").id:
                        sh.set_collision_groups([2,13,0,0])

        def check(self,d):
            checks=super().check(d)
            for sh in self.added:
                assert list(sh.get_collision_groups())==[8,2,0,0]
            checks["radius_mm"]=rad
            checks["pads"]={str(k):v for k,v in self.pads.items()}
            return checks
    return Guarded


def batches():
    return [[r.job("P",mode,arm=a) for mode in MODES] for a in "AB"]


def summary(rows,groups):
    passed=[e["profile"] for e in rows if e["safe_pass"] and e["arm"]=="B"]
    return dict(branch="S" if len(rows)==8 and "stock" not in passed and passed else "F",
                recovered=passed)


def install():
    r.HERE=Path(__file__).resolve()
    r.CONTRACT=r.ROOT/"docs/research_agent/contracts/EXP-20261219-TL14D-inside.md"
    r.PARENTS=[r.sc.BASE,r.PREV]
    r.TESTS=["test_inside_probe.py"]
    r.controller=controller
    r.batches=batches
    r.summary=summary
    r.p.PhysxPlant=make_plant("stock")


if __name__=="__main__":
    import sys,json
    install()
    if sys.argv[1]=="worker":
        r.p.PhysxPlant=make_plant(json.loads(sys.argv[3])["profile"])
    r.main()
