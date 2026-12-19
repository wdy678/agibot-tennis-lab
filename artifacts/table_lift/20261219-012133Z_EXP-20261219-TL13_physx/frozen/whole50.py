"""50 Hz sampled whole-body controller. No gate, plant data or ball state."""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from servo import CONFIG as C, STEP, XYZ, height, smooth
from packet import PacketServo, RAMP
from reach import PREFIX, REST_S, REACH_S
from retarget import JOINTS, START, DURATION

PERIOD=80
DT=PERIOD*STEP
MODES={"Z":(False,False),"ZL":(True,False),"R":(False,True)}


class Receiver:
    """Plant-side reconstruction. R requires an actual interpolating drive."""
    def __init__(self,mode):
        self.ramp=MODES[mode][1]
        self.tick=0

    def update(self,i,tx):
        if i!=self.tick or (tx is None)!=(i%PERIOD!=0):
            raise ValueError("receiver clock")
        self.tick+=8
        if tx is not None:
            self.prev=self.last if i else tx.copy()
            self.last=tx.copy()
        if self.ramp:
            return self.prev+(self.last-self.prev)*((i%PERIOD)/PERIOD)
        return self.last


class Whole50(PacketServo):
    def __init__(self,m,arm,observation,trajectory,mode):
        super().__init__(m,arm,observation,trajectory)
        self.mode=mode
        self.guard=MODES[mode][0]
        self.limit=m.jnt_actfrcrange[m.actuator_trnid[:,0],1]
        self.limited=np.zeros(41,dtype=int)

    def balance(self,d,feet):
        com=d.subtree_com[1]
        tau=d.qfrc_bias.copy()
        if self.last_com is not None:
            self.vel+=(1-.88**10)*((com-self.last_com)/DT-self.vel)
        self.last_com=com.copy()
        total=feet.sum()
        if total>100:
            self.support+=(1-.96**10)*(feet/total-self.support)
        share=np.clip(.5+com[1]/.244+.08*(.5-self.support[0]),.38,.62)
        correction=C['ankle_cop_gain']*(com[0]-.035)+C['ankle_cop_damping_s']*self.vel[0]
        cop=np.clip(com[0]+correction,-.010,.093)
        for j,body in enumerate(self.feet):
            point=np.array([cop,d.xpos[body,1],0.])
            mj.mj_jac(self.m,d,self.J[:3],None,point,body)
            tau-=self.J[2]*(share if j==0 else 1-share)*9.81*self.m.body_subtreemass[1]
        for j in range(self.m.neq):
            slave=self.m.jnt_dofadr[self.m.eq_obj1id[j]]
            master=self.m.jnt_dofadr[self.m.eq_obj2id[j]]
            tau[master]+=self.m.eq_data[j,1]*tau[slave]
        return tau[self.dofs]

    def track(self,d,h,qarm):
        W=d.xmat[self.palm].reshape(3,3)
        center=d.xpos[self.palm]+W@self.center
        self.commanded_center=XYZ+[0.,0.,h]+self.halfway*self.shift
        err=self.commanded_center-center
        mj.mj_jac(self.m,d,self.J[:3],self.J[3:],center,self.palm)
        J=self.J[:,11:18].copy()
        wt=C['arm_orientation_length']
        J[3:]*=wt
        res=np.r_[err,wt*Rotation.from_matrix(self.R@W.T).as_rotvec()]+J@(d.qpos[12:19]-qarm)
        self.palm_i=np.clip(self.palm_i+DT*(3*err-1.2*self.palm_i),-.002,.002)
        res[:3]+=.7*err+self.palm_i
        corr=J.T@np.linalg.solve(J@J.T+C['arm_damping_length']**2*np.eye(6),res)
        cap=C['max_arm_offset_rad']
        self.trim+=(1-np.exp(-DT/C['arm_correction_tau']))*(np.clip(corr,-cap,cap)-self.trim)

    def close(self,t,load):
        if self.arm=="A" or t<=2:
            return self.open
        self.force+=(1-np.exp(-DT/C['force_filter_s']))*(load-self.force)
        elapsed=t-2
        self.demand=C['force_target_N']*smooth((elapsed-C['closure_s'])/C['preload_s'])
        nominal=smooth(elapsed/C['closure_s'])*np.array([1.017,1.011,1.007])
        nominal+=self.demand*np.array([.222,.192,.226])
        error=np.clip(self.demand-self.force,-.25,.25)
        bias=C['grip_bias_limit']
        self.grip_i=np.clip(self.grip_i+DT*(C['grip_integral_per_N_s']*error-2*self.grip_i),-bias,bias)
        desired=nominal+self.grip_i+C['grip_proportional_per_N']*error
        self.phi+=np.clip(desired-self.phi,-DT*1.5,DT*np.where(self.force>.004,.65,3.1))
        return self.open+self.span*self.phi[[0,0,0,1,1,1,2,2,2,2]]

    def command(self,step,robot_q,robot_v,support,load):
        if step!=self.next_tick:
            raise ValueError("unexpected tick")
        if any(x.shape!=(n,) or not np.isfinite(x).all() for x,n in
               zip((robot_q,robot_v,support,load),(54,53,2,3))):
            raise ValueError("invalid packet")
        if min(*support,*load)<0 or abs(np.linalg.norm(robot_q[3:7])-1)>1e-5:
            raise ValueError("invalid load or orientation")
        self.next_tick+=PERIOD
        d=self.robot
        d.qpos[:54],d.qvel[:53]=robot_q,robot_v
        mj.mj_kinematics(self.m,d)
        mj.mj_comPos(self.m,d)
        mj.mj_comVel(self.m,d)
        mj.mj_rne(self.m,d,0,d.qfrc_bias)
        j=step-PREFIX
        if j<0:
            u=np.clip((step*STEP-REST_S)/REACH_S,0,1)
            q=self.trajectory(smooth(u))[self.dofs+1]
            v=self.trajectory(smooth(u),1)[self.dofs+1]*(30*u**2*(1-u)**2/REACH_S)
        else:
            self.tripod=self.tripod+1 if min(load)>=.02 else 0
            if self.lift is None and ((self.arm=="A" and j==12000) or
                (self.arm=="B" and j>=8000 and self.tripod>=4)):
                self.lift=j
            t=j*STEP
            lift=None if self.lift is None else self.lift*STEP
            h=height(t,lift)
            hdot=(height(t+.001,lift)-height(t-.001,lift))/.002
            u=np.clip((t-START)/DURATION,0.,1.)
            self.halfway=smooth(u)
            delta=self.correction(h)
            pos=self.body(h).copy()
            vel=self.body(h,1)*hdot
            pos[JOINTS]+=self.halfway*delta
            vel[JOINTS]+=30*u**2*(1-u)**2/DURATION*delta+self.halfway*hdot*self.correction(h,1)
            q,v=pos[self.dofs+1],vel[self.dofs+1]
            v[31:]=0.
            self.track(d,h,q[5:12])
            q[5:12]+=smooth(t/RAMP)*self.trim
            q[31:]=self.close(t,load)
        cmd=q+(self.balance(d,support)+self.kd*v)/self.kp
        if self.guard:
            zero=robot_q[self.dofs+1]+self.kd*robot_v[self.dofs]/self.kp
            margin=.82*self.limit/self.kp
            self.limited+=abs(cmd-zero)>margin
            cmd=np.clip(cmd,zero-margin,zero+margin)
        return np.clip(cmd,*self.limits.T)
