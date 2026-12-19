"""Feed forward a scene translation through waist yaw and the left arm."""
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from servo import Servo, STEP, XYZ, smooth, height

JOINTS=np.r_[7,12:19]
KNOTS=np.arange(0,151,10)*.001
START=.25
DURATION=1.2


class GuidedServo(Servo):
    def __init__(self,m,arm,observation):
        super().__init__(m,arm)
        self.shift=np.r_[observation["xy_m"],XYZ[2]]-XYZ
        self.correction=CubicSpline(KNOTS,[self.solve(h) for h in KNOTS])
        self.commanded_center=XYZ.copy()
        self.halfway=0.

    def solve(self,h):
        # Scratch kinematics only. Base posture and both legs stay on their
        # nominal reference. Match the exact original palm orientation.
        tmp=mj.MjData(self.m)
        q=self.body(h)[:54]
        tmp.qpos[:54]=q
        tmp.qpos[3:7]/=np.linalg.norm(tmp.qpos[3:7])
        mj.mj_kinematics(self.m,tmp)
        goal=tmp.xpos[self.palm]+self.shift
        nominal=tmp.xmat[self.palm].reshape(3,3).copy()
        J=np.zeros((6,self.m.nv))
        for _ in range(7):
            mj.mj_comPos(self.m,tmp)
            current=tmp.xmat[self.palm].reshape(3,3)
            error=np.r_[goal-tmp.xpos[self.palm],Rotation.from_matrix(nominal@current.T).as_rotvec()]
            if np.linalg.norm(error)<1e-10:
                break
            mj.mj_jacBody(self.m,tmp,J[:3],J[3:],self.palm)
            tmp.qpos[JOINTS]+=np.linalg.lstsq(J[:,JOINTS-1],error,rcond=None)[0]
            mj.mj_kinematics(self.m,tmp)
        assert np.linalg.norm(error)<1e-7
        assert np.all(tmp.qpos[JOINTS]>=self.m.jnt_range[JOINTS-6,0])
        assert np.all(tmp.qpos[JOINTS]<=self.m.jnt_range[JOINTS-6,1])
        return tmp.qpos[JOINTS]-q[JOINTS]

    def wrist_trim(self,d,target,qarm):
        self.commanded_center=target+self.halfway*self.shift
        return super().wrist_trim(d,self.commanded_center,qarm)

    def control(self,d,step,lift_step,feet_N,load):
        t=STEP*step
        lift=None if lift_step is None else lift_step*STEP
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
        v=vel[self.dofs+1]
        v[31:]=0.
        # Original arm and balance feedback uses the robot state.
        # The horizontal ball estimate comes exclusively from locate(rgb).
        center=self.wrist_trim(d,XYZ+[0.,0.,h],q[5:12])
        q[5:12]+=self.trim
        q[31:]=self.fingers(t,center,[None,None,d.qpos[56]],load)
        return np.clip(q+(self.balance(d,feet_N)+self.kd*v)/self.kp,*self.limits.T)

