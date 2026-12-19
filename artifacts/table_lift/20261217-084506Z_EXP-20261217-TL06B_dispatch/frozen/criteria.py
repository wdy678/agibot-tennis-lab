"""TL01 acceptance at the physics rate. Distances are metres, forces newtons."""
from collections import deque

import mujoco as mj
import numpy as np

from servo import FEET, SKIP, STEP, XYZ, audit

PARTS = ("thumb","index","middle","ring","pinky","palm")
LIMIT = 30800
FLAGS = ("table","hand","touch","invalid_body")
PHASE = ("settle","approach","close","probe","pause","raise","enter","hold")
TRIPOD = [0,1,3]


class Sensors:
    def __init__(self,m):
        self.m = m
        groups,self.clouds = audit.hand_data(m)
        self.gs = np.array(sum([groups[k] for k in PARTS],[]))
        self.part = {int(g):i for i,k in enumerate(PARTS) for g in groups[k]}
        self.start = np.cumsum([0]+[len(groups[k]) for k in PARTS[:-1]])
        self.radii = audit.reach_bounds(m,groups,self.clouds)
        self.feet = [m.body(f).id for f in FEET]
        self.ball = m.geom("pingpong_ball").id
        self.floor = m.geom("floor").id
        self.table = set(np.where(m.geom_bodyid==m.body("pingpong_table").id)[0])
        self.top = m.geom("pp_top").id
        self.palm = m.body("L_palm").id
        self.wrist = m.body("left_wrist_yaw_Link").id
        assert len(self.gs)==37

    def read(self,d):
        m = self.m
        distance = d.geom_xpos[self.gs,2]-.761
        for j,g in enumerate(self.gs):
            distance[j] += ((self.clouds[g] @ d.geom_xmat[g,6:9]).min()
                            if g in self.clouds else -m.geom_size[g,0])
        clear = np.minimum.reduceat(distance,self.start)
        # Conservative possible one-step motion using current velocity and acceleration.
        bound = self.radii@(np.abs(d.qvel)+STEP*np.abs(d.qacc))*STEP
        loads = np.zeros(6)
        support = np.zeros(2)
        tabletop = hand = touch = invalid = False
        depth = 0.
        contacts = []
        f = np.empty(6)
        for k,c in enumerate(d.contact):
            a,b = int(c.geom1),int(c.geom2)
            mj.mj_contactForce(m,d,k,f)
            contacts.append((a,b,c.dist,*c.pos,*c.frame[:3],*f[:3]))
            if self.ball in (a,b):
                other = b if a==self.ball else a
                if other in self.part:
                    hand = True
                    loads[self.part[other]] += max(0.,f[0])
                    depth = max(depth,-c.dist)
                elif other == self.top:
                    tabletop = True
                else:
                    invalid = True
            elif a in self.table or b in self.table:
                if a in self.part or b in self.part:
                    touch = True
                else:
                    invalid = True
            elif self.floor in (a,b):
                body = m.geom_bodyid[b if a==self.floor else a]
                if body in self.feet:
                    support[self.feet.index(body)] += max(0.,f[0])
                else:
                    invalid = True
        return dict(ball=d.qpos[54:57].copy(), speed=np.linalg.norm(d.qvel[53:56]),
                    feet=d.xpos[self.feet].copy(), wrist=d.xpos[self.wrist].copy(),
                    palm=d.xpos[self.palm].copy(), rotation=d.xmat[self.palm].copy(),
                    support=support, force=loads, clearance=clear, lowest=int(self.gs[distance.argmin()]),
                    forecast=clear.min()-bound, penetration=depth,
                    flags=np.array([tabletop,hand,touch,invalid],dtype=bool)), contacts


class Gate:
    def __init__(self,arm):
        self.arm = arm
        self.n = -1
        self.lift = self.off = self.hold = self.grasp = None
        self.tripod = 0
        self.max_tripod = 0
        self.missing = np.zeros(2,dtype=int)
        self.recent = deque(maxlen=80)
        self.rest = deque(maxlen=20)
        self.reasons = []
        self.passed = False
        self.slip = self.drift = None
        self.stage = 0

    def check(self,i,row):
        if i!=self.n+1 or not all(np.isfinite(x).all() for x in row.values()):
            self.reasons = ["P_record"]
            return True
        self.n = i
        fail = self.reasons.append
        b = row["ball"]
        xy = np.linalg.norm(b[:2]-XYZ[:2])
        h = b[2]-XYZ[2]
        table, hand, touch, invalid = row["flags"]
        load = row["force"]
        if touch:
            fail("T_touch")
        if min(row["clearance"]) < .002:
            fail("T_clearance")
        elif row["forecast"] < .002:
            fail("T_prediction")
        if i==0:
            self.orig = row["feet"][:,:2].copy()
        self.missing = np.where(row["support"]>0,0,self.missing+1)
        if self.missing.max()>=200:
            fail("W_support")
        if i>=200 and max(np.linalg.norm(row["feet"][:,:2]-self.orig,axis=1))>.010:
            fail("W_foot")
        if invalid:
            fail("W_other_contact")
        if 1600<=i<=2000:
            self.rest.append(bool(table))
            if (len(self.rest)==20 and not any(self.rest)) or abs(h)>.000010 or hand or row["speed"]>.005:
                fail("W_rest")
        if self.arm=="A" and (hand or xy>.002):
            fail("W_open")
        if row["penetration"]>.001:
            fail("G_penetration")
        self.stage = 0 if i<2000 else 1 if i<8000 else 2
        if self.arm=="B":
            self.tripod = self.tripod+1 if min(load[TRIPOD])>=.02 else 0
            self.max_tripod = max(self.tripod,self.max_tripod)
            if self.tripod>=200 and self.grasp is None:
                self.grasp = i
            if self.lift is None and xy>.005:
                fail("G_rolled")
            if self.off is None and h>.002 and not table:
                self.off = i
                if self.grasp is None or self.grasp>=i:
                    fail("G_early")
            if self.off is not None:
                branch = "G" if self.lift is None or i-self.lift<2400 else "H"
                if table:
                    fail(branch+"_retouch")
                if load.sum()<=0:
                    fail(branch+"_lost")
                self.recent.append(load[0]>=.01 and max(load[1:5])>=.01)
                if len(self.recent)==80 and sum(self.recent)<76:
                    fail(branch+"_opposition")
        if self.lift is None:
            if self.arm=="A" and i==12000:
                self.lift = i
            if self.arm=="B" and i>=8000 and i%SKIP==0 and self.tripod>=200:
                self.lift = i
            if i>=12000 and self.lift is None:
                fail("G_no_grip")
        if self.lift is not None:
            dt = i-self.lift
            self.stage = 3 if dt<1600 else 4 if dt<2400 else 5 if dt<8800 else 6
            if self.arm=="B" and 1600<=dt<2400 and (table or not .007<=h<=.013):
                fail("G_probe")
            if dt>=8800:
                inside = .920<=b[2]<=.940
                local = row["rotation"].reshape(3,3).T@(b-row["palm"])
                if self.hold is None and (self.arm=="A" or inside):
                    self.hold = i
                    self.base = local.copy()
                    self.xy = b[:2].copy()
                if self.hold is None and dt>=10800:
                    fail("H_enter")
                if self.hold is not None:
                    self.stage = 7
                    if self.arm=="B":
                        self.slip = np.linalg.norm(local-self.base)
                        self.drift = np.linalg.norm(b[:2]-self.xy)
                        if not inside:
                            fail("H_height")
                        if self.slip>.003 or self.drift>.005:
                            fail("H_slide")
                    if i-self.hold>=8000 and not self.reasons:
                        self.passed = True
        if i>=LIMIT and not self.passed and not self.reasons:
            fail("H_timeout")
        return self.passed or bool(self.reasons)

