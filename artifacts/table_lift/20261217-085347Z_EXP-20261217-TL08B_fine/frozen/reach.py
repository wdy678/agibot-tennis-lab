"""Generate a standing-to-reach reference with fixed soles and horizontal COM."""
import numpy as np
import mujoco as mj
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
from servo import POSES, FEET, STEP, XYZ, smooth
from retarget import GuidedServo

REST_S = .4
REACH_S = 2.0
PREFIX = round((REST_S+REACH_S)/STEP)
START_ARM = [.22,.135,0.,.42,0.,-.30,0.]
START_FINGERS = [-.34,.62,-.24,.06,.25,.25,-.06,.30,-.07,.32]


def path(m):
    finish = POSES[0].copy()
    b = mj.MjData(m)
    b.qpos[:54] = finish
    b.qpos[54:57] = XYZ
    mj.mj_forward(m,b)
    ids = [m.body(f).id for f in FEET]
    feet = b.xpos[ids].copy()
    rot = b.xmat[ids].reshape(2,3,3).copy()
    com = b.subtree_com[1,:2].copy()
    tilt = Rotation.from_quat(finish[[4,5,6,3]]).as_rotvec()
    start = finish.copy()
    start[2] = 1.055
    start[7:12] = 0
    start[12:19] = START_ARM
    start[35:42] = [.18,-.14,0,.55,0,0,0]
    start[m.jnt_qposadr[m.actuator_trnid[31:,0]]] = START_FINGERS
    start[m.jnt_qposadr[m.eq_obj1id]] = m.eq_data[:,1]*start[m.jnt_qposadr[m.eq_obj2id]]
    v = np.r_[0:2,41:53]
    q = np.r_[0:2,42:54]
    J = np.zeros((15,m.nv))
    result = []
    knots = np.linspace(0,1,81)
    for u in reversed(knots):
        # Start from the bent-knee branch and follow it toward upright stance.
        b.qpos[2:42] = (1-u)*start[2:42]+u*finish[2:42]
        b.qpos[3:7] = Rotation.from_rotvec(u*tilt).as_quat()[[3,0,1,2]]
        b.qpos[12] -= .22*np.sin(np.pi*u)
        for _ in range(12):
            mj.mj_kinematics(m,b)
            mj.mj_comPos(m,b)
            err = []
            for j,foot in enumerate(ids):
                mj.mj_jacBody(m,b,J[6*j:6*j+3],J[6*j+3:6*j+6],foot)
                err.extend(feet[j]-b.xpos[foot])
                err.extend(Rotation.from_matrix(rot[j]@b.xmat[foot].reshape(3,3).T).as_rotvec())
            mj.mj_jacSubtreeCom(m,b,J[12:],1)
            err.extend(com-b.subtree_com[1,:2])
            if np.linalg.norm(err)<1e-10:
                break
            b.qpos[q] += np.linalg.solve(J[:14,v],err)
        assert np.linalg.norm(err)<1e-9
        result.append(b.qpos[:54].copy())
    assert np.allclose(result[0],finish)
    return CubicSpline(knots,result[::-1])


def standing(m,trajectory):
    d=mj.MjData(m)
    d.qpos[:54]=trajectory(0.)
    d.qpos[54:57]=XYZ
    mj.mj_forward(m,d)
    return d


class ReachServo(GuidedServo):
    def __init__(self,m,arm,observation,trajectory):
        super().__init__(m,arm,observation)
        self.trajectory=trajectory

    def control(self,d,step,lift_step,feet_N,load):
        if step>=PREFIX:
            return super().control(d,step-PREFIX,lift_step,feet_N,load)
        u=np.clip((STEP*step-REST_S)/REACH_S,0.,1.)
        phase=smooth(u)
        speed=30*u**2*(1-u)**2/REACH_S
        q=self.trajectory(phase)[self.dofs+1]
        v=self.trajectory(phase,1)[self.dofs+1]*speed
        return np.clip(q+(self.balance(d,feet_N)+self.kd*v)/self.kp,*self.limits.T)
