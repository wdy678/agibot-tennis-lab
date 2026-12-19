"""TL01. Only the returned position commands go to the live model."""
import sys
from pathlib import Path
import json

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
TL00 = ROOT / "artifacts/table_lift/20261216-0132Z_TL00_geometry"
sys.path.insert(0, str(TL00))
import audit

SEED = 1261601
STEP = .00025
SKIP = 8
DT = STEP * SKIP
XYZ = audit.XYZ
FEET = ("left_ankle_roll_Link", "right_ankle_roll_Link")
POSES = np.array([p["robot_qpos"] for p in json.loads(audit.POSTURES.read_text())])
BUCKETS = {"center": (0, 0), "x_plus": (1, 0), "x_minus": (-1, 0),
           "y_plus": (0, 1), "y_minus": (0, -1)}
CONFIG = dict(step_s=STEP, control_steps=SKIP, seed=SEED, gravity=9.81,
              integrator="implicitfast", candidate="thumb_aligned", buckets_mm=BUCKETS,
              arm_correction_tau=.012, arm_damping_length=.023,
              arm_orientation_length=.075, max_arm_offset_rad=.25,
              ankle_cop_gain=1.20, ankle_cop_damping_s=.175,
              closure_s=.68, preload_s=.10, force_target_N=.105,
              force_filter_s=.006, force_limits_N=[.045,.225],
              slip_feedback_per_m=1750., grip_integral_per_N_s=2.,
              grip_proportional_per_N=.043, grip_bias_limit=.065)


def build():
    m = audit.model(True)
    m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    assert m.opt.timestep == STEP and mj.__version__ == "3.1.6"
    assert np.array_equal(m.opt.gravity, [0., 0., -9.81])
    assert m.nq == 61 and m.nu == 41 and m.neq == 6
    assert m.jnt_type[0] == m.jnt_type[-1] == mj.mjtJoint.mjJNT_FREE
    assert m.body_mass[m.body("pingpong_ball").id] == .0027
    assert all(m.joint(j).name.startswith("L_") for j in np.r_[m.eq_obj1id,m.eq_obj2id])
    assert not m.opt.disableflags and np.all(m.actuator_gear[:, 0] == 1)
    hand, _ = audit.hand_data(m)
    for g in sum(hand.values(), []):
        if m.geom_contype[g]:
            for name in ("pp_top","pingpong_ball"):
                other = m.geom(name).id
                assert ((m.geom_conaffinity[other] & m.geom_contype[g]) or
                        (m.geom_contype[other] & m.geom_conaffinity[g]))
                assert m.geom_friction[g,0] == 1.5
    return m


def initial(m, bucket):
    d = mj.MjData(m)
    d.qpos[:54] = POSES[0]
    d.qpos[54:57] = XYZ
    mj.mj_forward(m,d)
    idx = m.body("left_wrist_yaw_Link").id
    goal = d.xpos[idx] + np.r_[BUCKETS[bucket],0.] * .001
    R = d.xmat[idx].reshape(3,3).copy()
    J = np.zeros((6,m.nv))
    for _ in range(8):
        delta = np.r_[goal-d.xpos[idx], Rotation.from_matrix(
            R@d.xmat[idx].reshape(3,3).T).as_rotvec()]
        if np.linalg.norm(delta) < 1e-10:
            break
        mj.mj_jacBody(m,d,J[:3],J[3:],idx)
        d.qpos[12:19] += np.linalg.lstsq(J[:,11:18],delta,rcond=None)[0]
        mj.mj_forward(m,d)
    assert np.linalg.norm(goal-d.xpos[idx]) < 5e-5
    assert np.linalg.norm(d.xmat[idx].reshape(3,3)-R)<1e-6
    assert np.all(d.qpos[7:54]>=m.jnt_range[1:-1,0])
    assert np.all(d.qpos[7:54]<=m.jnt_range[1:-1,1])
    return d


def smooth(x):
    x = min(1.,max(0.,x))
    return x**3*(10+x*(-15+6*x))


def height(t, lift):
    if lift is None or t < lift:
        return .1*(1-smooth((t-.5)/1.5))
    return .01*smooth((t-lift)/.4)+.14*smooth((t-lift-.6)/1.6)


class Servo:
    def __init__(self,m,arm):
        self.m = m
        self.arm = arm
        self.dofs = m.jnt_dofadr[m.actuator_trnid[:,0]]
        self.kp = m.actuator_gainprm[:,0]
        self.kd = -m.actuator_biasprm[:,2]
        self.limits = m.jnt_range[m.actuator_trnid[:,0]]
        self.palm = m.body("L_palm").id
        self.feet = [m.body(f).id for f in FEET]
        # Smooth the redundant torso solution near z=0. The palm target stays exact.
        self.body = CubicSpline(np.arange(10,151,10)*.001,POSES[210::10],axis=0)
        self.open = POSES[100,self.dofs[31:]+1]
        self.span = POSES[200,self.dofs[31:]+1]-self.open
        ref = mj.MjData(m)
        ref.qpos[:54] = POSES[200]
        mj.mj_forward(m,ref)
        self.R = ref.xmat[self.palm].reshape(3,3).copy()
        self.center = self.R.T@(XYZ-ref.xpos[self.palm])
        self.wrist = ref.body("left_wrist_yaw_Link").xpos.copy()
        self.trim = np.zeros(7)
        self.palm_i = np.zeros(3)
        self.support = np.ones(2)*.5
        self.vel = np.zeros(3)
        self.last_com = None
        self.force = np.zeros(3)
        self.grip_i = np.zeros(3)
        self.phi = np.zeros(3)
        self.demand = 0.
        self.J = np.zeros((6,m.nv))

    def balance(self,d,feet_N):
        # Gravity and bias torques minus the estimated support wrench.
        # All terms are mapped to actuator targets. No applied force in the model.
        tau = d.qfrc_bias.copy()
        com = d.subtree_com[1]
        if self.last_com is not None:
            self.vel += .12*((com-self.last_com)/DT-self.vel)
        self.last_com = com.copy()
        total = sum(feet_N)
        if total>100:
            self.support += .04*(feet_N/total-self.support)
        share = np.clip(.5 + (com[1] / .244) + .08*(.5-self.support[0]), .38,.62)
        dx = CONFIG['ankle_cop_gain']*(com[0]-.035)+CONFIG['ankle_cop_damping_s']*self.vel[0]
        cop = np.clip(com[0]+dx,-.010,.093)
        for i,f in enumerate(self.feet):
            point = np.array([cop,d.xpos[f,1],0.])
            mj.mj_jac(self.m,d,self.J[:3],None,point,f)
            tau -= self.J[2]*(share if i==0 else 1-share)*9.81*self.m.body_subtreemass[1]
        for k in range(self.m.neq):
            slave = self.m.jnt_dofadr[self.m.eq_obj1id[k]]
            master = self.m.jnt_dofadr[self.m.eq_obj2id[k]]
            tau[master] += self.m.eq_data[k,1]*tau[slave]
        return tau[self.dofs]

    def wrist_trim(self,d,target,qarm):
        # Track a virtual center between the three fingertips in world coordinates.
        W = d.xmat[self.palm].reshape(3,3)
        center = d.xpos[self.palm]+W@self.center
        err = target-center
        mj.mj_jac(self.m,d,self.J[:3],self.J[3:],center,self.palm)
        J = self.J[:,11:18].copy()
        angular = Rotation.from_matrix(self.R@W.T).as_rotvec()
        wt = CONFIG['arm_orientation_length']
        J[3:] *= wt
        residual = np.r_[err,wt*angular] + J@(d.qpos[12:19]-qarm)
        self.palm_i += DT*(3.0*err-1.2*self.palm_i)
        self.palm_i = np.clip(self.palm_i,-.002,.002)
        residual[:3] += .7*err+self.palm_i
        corr = J.T@np.linalg.solve(J@J.T+CONFIG['arm_damping_length']**2*np.eye(6),residual)
        maximum = CONFIG['max_arm_offset_rad']
        self.trim += DT/CONFIG['arm_correction_tau']*(np.clip(corr,-maximum,maximum)-self.trim)
        return center

    def fingers(self,t,center,ball,load):
        if self.arm == 'A' or t<=2.:
            return self.open
        self.force += DT/CONFIG['force_filter_s']*(load-self.force)
        elapsed = t-2.
        close = smooth(elapsed/CONFIG['closure_s'])
        preload = smooth((elapsed-CONFIG['closure_s'])/CONFIG['preload_s'])
        dz = ball[2]-center[2]
        self.demand = preload * np.clip(
            CONFIG['force_target_N']*np.exp(np.clip(-CONFIG['slip_feedback_per_m']*dz,-2.,2.)),
            *CONFIG['force_limits_N'])
        # Initial touch estimate and force-dependent deflection along each closing ray.
        # Small corrections equalize load while preserving lateral restoring stiffness.
        nominal = close*np.array([1.017,1.011,1.007])
        nominal += self.demand*np.array([.222,.192,.226])
        error = np.clip(self.demand-self.force,-.25,.25)
        bias = CONFIG['grip_bias_limit']
        self.grip_i += DT*(CONFIG['grip_integral_per_N_s']*error-2.0*self.grip_i)
        self.grip_i = np.clip(self.grip_i,-bias,bias)
        desired = nominal+self.grip_i+CONFIG['grip_proportional_per_N']*error
        speed = np.where(self.force>.004, .65, 3.1)
        self.phi += np.clip(desired-self.phi,-DT*1.5,DT*speed)
        return self.open+self.span*self.phi[[0,0,0,1,1,1,2,2,2,2]]

    def control(self,d,step,lift_step,feet_N,load):
        t = STEP*step
        lift = None if lift_step is None else lift_step*STEP
        h = height(t,lift)
        hdot = (height(t+.001,lift)-height(t-.001,lift))/.002
        q = self.body(h)[self.dofs+1]
        v = self.body(h,1)[self.dofs+1]*hdot
        v[31:] = 0.
        target = XYZ+[0.,0.,h]
        center = self.wrist_trim(d,target,q[5:12])
        q[5:12] += self.trim
        q[31:] = self.fingers(t,center,d.qpos[54:57],load)
        ctrl = q+(self.balance(d,feet_N)+self.kd*v)/self.kp
        return np.clip(ctrl,*self.limits.T)

