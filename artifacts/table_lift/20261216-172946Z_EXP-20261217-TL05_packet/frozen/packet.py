"""Offline control boundary. No I/O, ball state, contact IDs or evaluator input."""
import mujoco as mj
import numpy as np
from reach import ReachServo, PREFIX
from servo import STEP, SKIP, XYZ, height, smooth
from retarget import JOINTS, START, DURATION

RAMP=.25


class PacketServo(ReachServo):
    def __init__(self,m,arm,observation,trajectory):
        super().__init__(m,arm,observation,trajectory)
        self.robot=mj.MjData(m)
        self.next_tick=0
        self.tripod=0
        self.lift=None

    def command(self,step,robot_q,robot_v,support,pressures):
        """Consume a 500 Hz robot sample and preceding 4 kHz pressure window."""
        if step!=self.next_tick:
            raise ValueError("unexpected tick")
        inputs=(robot_q,robot_v,support,pressures)
        shapes=((54,),(53,),(2,),(SKIP if step else 0,3))
        if any(a.shape!=s or not np.isfinite(a).all() for a,s in zip(inputs,shapes)):
            raise ValueError("invalid sensor packet")
        if (pressures<0).any() or (support<0).any() or abs(np.linalg.norm(robot_q[3:7])-1)>1e-5:
            raise ValueError("invalid support, pressure or orientation")
        self.next_tick+=SKIP
        for j,forces in enumerate(pressures,step-SKIP-PREFIX):
            self.tripod=self.tripod+1 if min(forces)>=.02 else 0
            if self.lift is None and j%SKIP==0:
                if self.arm=="B" and j>=8000 and self.tripod>=200:
                    self.lift=j
                if self.arm=="A" and j==12000:
                    self.lift=j
        load=pressures[-1] if step else np.zeros(3)
        d=self.robot
        d.qpos[:54]=robot_q
        d.qvel[:53]=robot_v
        # Kinematics and rigid-body terms only. No forward contact solve.
        mj.mj_kinematics(self.m,d)
        mj.mj_comPos(self.m,d)
        mj.mj_comVel(self.m,d)
        mj.mj_rne(self.m,d,0,d.qfrc_bias)
        if step<PREFIX:
            return super().control(d,step,None,support,load)
        t=STEP*(step-PREFIX)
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
        q=pos[self.dofs+1]
        v=vel[self.dofs+1]*1.
        v[31:]=0.
        center=self.wrist_trim(d,XYZ+[0.,0.,h],q[5:12])
        q[5:12]+=smooth(t/RAMP)*self.trim
        # Zero relative height term gives the nominal preload profile.
        q[31:]=self.fingers(t,center,center,load)
        return np.clip(q+(self.balance(d,support)+self.kd*v)/self.kp,*self.limits.T)
