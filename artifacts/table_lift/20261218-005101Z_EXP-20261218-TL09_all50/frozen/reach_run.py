"""Continuous standing and picking. No reset at the reference transition."""
import json
from pathlib import Path
import sys
import time

import mujoco as mj
import numpy as np
from PIL import Image

import wide
from wide import tl
from reach import path as trajectory, standing, ReachServo, PREFIX, REST_S, REACH_S
from servo import STEP, SKIP, XYZ, ROOT, POSES, audit
from criteria import Gate, PHASE, LIMIT, TRIPOD
from run import SCRIPTS, SENSE, summarize

PHASES = PHASE + ("stand","reach")
SEED = 1261704


class Sequence:
    """Use an open-hand guard on the prefix. Keep the original foot reference."""
    def __init__(self,arm):
        self.pre = Gate("A")
        self.pick = Gate(arm)
        self.current = self.pre

    def check(self,i,row):
        if i < PREFIX:
            self.stage = 8 if i*STEP<REST_S else 9
            return self.pre.check(i,row)
        if i==PREFIX:
            self.pick.missing[:] = self.pre.missing
        self.current = self.pick
        done = self.pick.check(i-PREFIX,row)
        if i==PREFIX:
            self.pick.orig = self.pre.orig
        if i<PREFIX+200 and np.linalg.norm(row["feet"][:,:2]-self.pre.orig,axis=1).max()>.010:
            self.pick.reasons.append("W_foot")
            done = True
        self.stage = self.pick.stage
        return done

    def absolute(self):
        from types import SimpleNamespace
        g = self.current
        times = {k:None if getattr(g,k) is None else PREFIX+getattr(g,k)
                 for k in ("grasp","lift","off","hold")}
        return SimpleNamespace(**times, passed=g.passed, reasons=g.reasons,
                               max_tripod=g.max_tripod, stage=min(self.stage,7))


def stats(z,bucket,arm,gate=None):
    shift = np.r_[wide.POINTS[bucket],0]*.001
    assert np.allclose(z["ball"][0],XYZ+shift,atol=1e-12,rtol=0)
    assert np.array_equal(z["ball"],z["qpos"][:,54:57])
    view = tl.evaluate_frame(z,shift)
    view["qpos"]=z["qpos"].copy()
    view["qpos"][:,54:57]-=shift
    if gate is None:
        gate=Sequence(arm)
        for i in range(len(z["step"])):
            stop=gate.check(i,{k:view[k][i] for k in SENSE})
            assert stop==(i==len(z["step"])-1) and z["phase"][i]==gate.stage
    result=summarize(view,bucket,arm,gate.absolute())
    del result["wrist_errors_mm"]
    result.update(seed=SEED,start_xy_mm=z["ball"][0,:2]*1000,
                  fixed_center_error_mm=np.linalg.norm(shift)*1000,last_phase=PHASES[gate.stage],
                  reach_clearance_mm=z["clearance"][:PREFIX].min()*1000,
                  start_wrist_mm=z["wrist"][0]*1000,reach_end_mm=z["wrist"][min(PREFIX,result["steps"])]*1000,
                  final_force_N=z["force"][-1,TRIPOD])
    if result["hold_start"] is not None and arm=="B":
        h=1000*(z["ball"][result["hold_start"]:,2]-XYZ[2])
        result["hold_range_mm"]=[h.min(),h.max()]
    return result


def static(m):
    tr=trajectory(m)
    d=standing(m,tr)
    sensors=tl.Sensors(m)
    r,_=sensors.read(d)
    assert r["wrist"][0]<=.20 and np.array_equal(d.qpos[3:7],[1.,0.,0.,0.])
    checks=dict(initial=d.qpos[:54].copy(),wrist=r["wrist"],errors_mm={})
    with tl.camera_view(m) as cam:
        for key,offset in wide.POINTS.items():
            d.qpos[54:56]=XYZ[:2]+np.asarray(offset)*.001
            mj.mj_forward(m,d)
            obs=tl.locate(tl.capture(cam,d))
            err=np.linalg.norm(obs["xy_m"]-d.qpos[54:56])*1000
            assert err<=.5
            checks["errors_mm"][key]=err
            ReachServo(m,"B",obs,tr)
    d.qpos[54:57]=XYZ
    distances=[]
    for u in np.linspace(0,1,401):
        d.qpos[:54]=tr(u)
        mj.mj_forward(m,d)
        assert np.all(d.qpos[7:54]>=m.jnt_range[1:-1,0])
        assert np.all(d.qpos[7:54]<=m.jnt_range[1:-1,1])
        row,_=sensors.read(d)
        assert not d.ncon and not d.time
        assert np.max(abs(row["feet"]-r["feet"]))<1e-6
        distances.append(row["clearance"].min())
    assert min(distances)>.002 and np.allclose(d.qpos[:54],POSES[0])
    checks["path_min_mm"]=min(distances)*1000
    return checks

def episode(m,sensor,renderer,bucket,arm,out,start,log):
    stem=bucket+"_"+arm
    log("start",stem)
    tr=trajectory(m)
    d=standing(m,tr)
    d.qpos[54:56]+=np.asarray(wide.POINTS[bucket])*.001
    mj.mj_forward(m,d)
    offset=d.qpos[54:57]-XYZ
    rgb=tl.capture(renderer,d)
    photo=out/(stem+"_rgb.png")
    Image.fromarray(rgb).save(photo)
    metadata=dict(bucket=bucket,arm=arm,seed=SEED,image=photo.name,image_sha=audit.sha(photo),
                  passed=False,failures=["V_detection"],steps=0)
    try:
        observation=tl.locate(rgb)
    except ValueError as exc:
        metadata.update(reason=str(exc))
        return metadata
    metadata.update(observation=observation,
                    localization_mm=np.linalg.norm(observation["xy_m"]-d.qpos[54:56])*1000)
    log(stem,"observation",observation,"error_mm",metadata["localization_mm"])
    if metadata["localization_mm"]>.5:
        metadata["failures"]=["V_accuracy"]
        return metadata
    servo=ReachServo(m,arm,observation,tr)
    gate=Sequence(arm)
    targets=np.array([d.xpos[sensor.wrist].copy(),servo.wrist])
    support,load=np.zeros(2),np.zeros(3)
    rows,contacts={},[]
    for i in range(LIMIT+PREFIX+1):
        if i%SKIP==0:
            mj.mj_forward(m,d)
            d.ctrl[:]=servo.control(d,i,gate.pick.lift,support,load)
        mj.mj_forward(m,d)
        if (abs(d.time-i*STEP)>1e-8 or np.any(d.warning.number) or
            not all(np.isfinite(x).all() for x in (d.qpos,d.qvel,d.ctrl,d.qacc))):
            raise RuntimeError("time, warning or finite check")
        row,pairs=sensor.read(d)
        support,load=row["support"],row["force"][TRIPOD]
        stop=gate.check(i,tl.evaluate_frame(row,offset))
        if i%200==0 and time.monotonic()-start>1800:
            gate.current.reasons.insert(0,"P_timeout")
            stop=True
        row.update(step=i,time=d.time,qpos=d.qpos,qvel=d.qvel,command=d.ctrl,
                   actuator=d.actuator_force,com=d.subtree_com[1],phase=gate.stage,
                   closure=servo.phi,demand=servo.demand,ncon=len(pairs),
                   commanded_center=servo.commanded_center)
        for k,x in row.items():
            if i==0:
                rows[k]=np.empty((LIMIT+PREFIX+1,)+np.shape(x),dtype=np.asarray(x).dtype)
            rows[k][i]=x
        contacts.extend((i,*c) for c in pairs)
        if i%4000==0 or stop:
            log(stem,i,PHASES[gate.stage],"clearance_mm",round(row["clearance"].min()*1000,4),
                "lift_mm",round((row["ball"][2]-.78)*1000,4),
                "load_N",load.round(4).tolist(),"stop",gate.current.reasons)
        if stop:
            break
        mj.mj_step(m,d)
    z={k:x[:i+1] for k,x in rows.items()}
    z["contacts"]=np.asarray(contacts,dtype=float).reshape(-1,13)
    z["wrist_goals"]=targets
    path=out/(stem+".npz")
    np.savez_compressed(path,**z)
    metadata.update(path=path.name,sha256=audit.sha(path))
    metadata.update(stats(z,bucket,arm,gate))
    return metadata


def verify(out):
    manifest=json.loads((out/"manifest.json").read_text())
    for key,root in (("inputs",ROOT),("snapshot",out),("implementation",ROOT)):
        assert all(audit.sha(root/p)==h for p,h in manifest[key].items())
    assert manifest["planned"]==tl.normalized(tl.PLAN) and manifest["seed"]==SEED
    data=json.loads((out/"episodes.json").read_text())
    for e in data:
        photo=out/e["image"]
        assert audit.sha(photo)==e["image_sha"]
        try:
            detected=tl.locate(np.asarray(Image.open(photo)))
        except ValueError:
            assert e["failures"]==["V_detection"]
            continue
        assert tl.normalized(detected)==e["observation"]
        if "path" not in e:
            assert e["failures"]==["V_accuracy"]
            continue
        path=out/e["path"]
        assert audit.sha(path)==e["sha256"]
        with np.load(path) as f:
            z=dict(f)
        error=1000*np.linalg.norm(detected["xy_m"]-z["ball"][0,:2])
        assert error==e["localization_mm"] and error<=.5
        assert np.array_equal(z["qpos"][0,:54],manifest["preflight"]["initial"])
        assert np.allclose(z["commanded_center"][PREFIX+6000:,:2],detected["xy_m"],rtol=0,atol=1e-10)
        replay=tl.normalized(stats(z,e["bucket"],e["arm"]))
        for k,value in replay.items():
            assert value==e[k],k
        print("verified",e["path"],replay["frames"],e["failures"])
    assert tl.normalized(tl.aggregate(data))==json.loads((out/"metrics.json").read_text())
    print("branch",tl.aggregate(data)["branch"])


if __name__=="__main__":
    wide.run(sys.modules[__name__],"EXP-20261217-TL04-reach",wide.POINTS,SEED,
             [SCRIPTS/"reach.py",SCRIPTS/"reach_run.py",ROOT/"tests/table_lift/test_reach.py"],
             dict(stand_s=REST_S,reach_s=REACH_S,prefix_steps=PREFIX),static,PHASES)
