"""Local sampled-control development. Each trial owns a fresh plant and controller."""
import json
from pathlib import Path
import shutil
import sys
import time

import mujoco as mj
import numpy as np

import body_rate as b
from closer import POINTS
from whole50 import Whole50, Receiver, MODES, PERIOD, PREFIX
from hope_pick import locate, synthetic, STAMP
from run import now, save, SCRIPTS
from servo import STEP, XYZ, ROOT, TL00, audit
from criteria import TRIPOD

G10=TL00.parent/"20261217-085347Z_EXP-20261217-TL08B_fine"
CONTRACT=ROOT/"docs/research_agent/contracts/EXP-20261218-TL09-all50.md"
SEED=1261809
BASE_X=.010
REFERENCE="b3933d043307ef2d737a67a350ec6b9fac11754e540647163c32d2b1a6712063"


def source():
    assert mj.__version__=="3.1.6"
    assert audit.sha(G10/"manifest.json")==REFERENCE
    assert b.load(G10/"frozen/config.json")["positions_mm"]==b.tl.normalized(POINTS)
    m,names=b.model()
    assert m.neq==6 and np.all(m.eq_type==mj.mjtEq.mjEQ_JOINT)
    return m,names


def context(seed,points):
    np.random.seed(seed)
    b.rr.SEED=seed
    b.rr.wide.POINTS=points


def observe(d,tr,bias):
    pair=synthetic(d.qpos[54:57].copy(),d.qpos[:7].copy(),bias)
    obs=locate(pair,STAMP,tr(0.))
    return pair,obs


def sample(i,q,v,support,force):
    local=q[:54].copy()
    local[0]-=BASE_X
    return (i,local,v[:53].copy(),support.copy(),force[TRIPOD].copy())


def rollout(m,tr,case,points,out,seed,bias=(0.,0.),remote=None):
    context(seed,points)
    d=b.setup(m,case,tr,points[case.bucket])
    assert not d.time and not d.ncon and not d.qfrc_applied.any() and not d.xfrc_applied.any()
    shift=d.qpos[54:57].copy()-XYZ
    pair,obs=observe(d,tr,bias)
    err=np.linalg.norm(np.array(obs["xy_m"])+[BASE_X,0]-d.qpos[54:56])*1000
    e=dict(vars(case),key=case.key,seed=seed,bias_mm=bias,cdr=pair,observation=obs,
           localization_mm=err,passed=False,steps=0)
    if err>.5:
        return dict(e,failures=["V_accuracy"])
    try:
        s=Whole50(m,case.arm,obs,tr,case.group) if remote is None else remote(case,obs)
    except (AssertionError,np.linalg.LinAlgError) as exc:
        return dict(e,failures=["K_ik"],reason=type(exc).__name__)
    sensor=b.tl.Sensors(m)
    gate=b.rr.Sequence(case.arm)
    limits=m.jnt_actfrcrange[m.actuator_trnid[:,0],1]
    receiver=Receiver(case.group)
    goals=np.array([d.xpos[sensor.wrist].copy(), s.wrist])
    n=PREFIX+b.rr.LIMIT+1
    rows,contacts,tx,packets={ },[],[],[]
    support,force=np.zeros(2),np.zeros(6)
    for i in range(n):
        cmd=None
        if i%PERIOD==0:
            data=sample(i,d.qpos,d.qvel,support,force)
            cmd=s.command(*data)
            packets.append(np.concatenate(data[1:]))
            tx.append(cmd.copy())
        if i%8==0:
            d.ctrl[:]=receiver.update(i,cmd)
        mj.mj_forward(m,d)
        if abs(d.time-i*STEP)>1e-8 or np.any(d.warning.number) or not all(
                np.isfinite(x).all() for x in (d.qpos,d.qvel,d.ctrl,d.qacc)):
            raise RuntimeError("invalid integration")
        row,pairs=sensor.read(d)
        support,force=row["support"],row["force"]
        stop=b.check_step(gate,i,row,shift,d.actuator_force,limits)
        row.update(step=i,time=d.time,qpos=d.qpos,qvel=d.qvel,command=d.ctrl,actuator=d.actuator_force,
                   com=d.subtree_com[1],phase=gate.stage,ncon=len(pairs))
        for k,x in row.items():
            if i==0:
                rows[k]=np.empty((n,)+np.shape(x),dtype=np.asarray(x).dtype)
            rows[k][i]=x
        contacts.extend((i,*c) for c in pairs)
        if stop:
            break
        mj.mj_step(m,d)
    if remote is not None:
        s.finish()
    z={k:x[:i+1] for k,x in rows.items()}
    z.update(contacts=np.asarray(contacts,dtype=float).reshape(-1,13),wrist_goals=goals,
             tx=np.array(tx),packets=np.array(packets),ticks=np.arange(len(tx))*PERIOD)
    e.update(b.rr.stats(z,case.bucket,case.arm,gate))
    ctrl_lift=None if s.lift is None else s.lift+PREFIX
    if case.arm=="B" and ctrl_lift is not None and (e["lift_start"] is None or ctrl_lift<e["lift_start"]):
        e.update(passed=False,failures=e["failures"]+["G_sample_early"])
    if e["passed"] and ctrl_lift is None:
        e.update(passed=False,failures=["G_no_command"])
    ratio=np.abs(z["actuator"])/limits
    k,j=np.unravel_index(np.argmax(ratio),ratio.shape)
    path=out/(case.key+".npz")
    assert not path.exists()
    np.savez(path,**z)
    e.update(path=path.name,sha256=audit.sha(path),tx_count=len(tx),controller_lift=ctrl_lift,
             limited_counts=s.limited,peak_ratio=ratio[k,j],peak_step=k,
             peak_joint=m.joint(int(m.actuator_trnid[j,0])).name,requested=z["actuator"][k,j],
             limit=limits[j],max_feet_mm=max(e["foot_max_mm"]),min_forecast_mm=z["forecast"].min()*1000,
             last_speed_mm_s=1000*z["speed"][-1],max_body_jump_rad=np.max(abs(np.diff(z["tx"][:,:31],axis=0)),initial=0.),
             max_hand_jump_rad=np.max(abs(np.diff(z["tx"][:,31:],axis=0)),initial=0.))
    return e


def static(m,tr,modes):
    result={}
    for mode in modes:
        case=b.Case(mode,"smoke","B",10)
        d=b.setup(m,case,tr,(0,0))
        _,obs=observe(d,tr,(0,0))
        assert np.allclose(obs["xy_m"],[.65,.24],rtol=0,atol=1e-12)
        s=Whole50(m,case.arm,obs,tr,mode)
        cmd=s.command(*sample(0,d.qpos,d.qvel,np.zeros(2),np.zeros(6)))
        assert cmd.shape==(41,) and np.isfinite(cmd).all() and d.time==0
        result[mode]=cmd
    return result


def freeze(out,contract,config,plan,checks,extra=()):
    assert out.parent==TL00.parent and not out.exists()
    out.mkdir()
    snap=out/"frozen"
    snap.mkdir()
    original=b.load(b.BASE/"manifest.json")
    paths=list(SCRIPTS.glob("*.py"))+[contract,ROOT/"tests/table_lift/test_whole50.py",TL00/"audit.py",*extra]
    for p in set(paths):
        shutil.copy2(p,snap/p.name)
    save(snap/"config.json",config)
    inputs=dict(original["inputs"])
    for p in (b.BASE/"frozen/model.mjb",b.BASE/"manifest.json",G10/"manifest.json",G10/"episodes.json",audit.POSTURES,b.ORDER):
        inputs[str(p.relative_to(ROOT))]=audit.sha(p)
    save(out/"manifest.json",dict(run_id=out.name,contract=contract.stem,started_utc=now(),
          command=[sys.executable,*sys.argv],cwd=str(ROOT),git_available=False,seed=config["seed"],
          python=sys.version,mujoco=mj.__version__,numpy=np.__version__,planned=plan,inputs=inputs,static=checks,
          implementation={str(p.relative_to(ROOT)):audit.sha(p) for p in paths},
          snapshot={str(p.relative_to(out)):audit.sha(p) for p in snap.iterdir()}))


def develop(out,modes):
    m,names=source()
    tr=b.trajectory(m)
    checks=static(m,tr,modes)
    plan=[b.Case(md,"smoke",a,10) for md in modes for a in "AB"]
    freeze(out,CONTRACT,dict(seed=SEED,modes={g:MODES[g] for g in modes},joints=names,step=STEP,
           period=PERIOD,points_mm=POINTS,advance_mm=10,simulated_P1="initial pelvis",force="last single frame"),
           [vars(c) for c in plan],checks)
    start=time.monotonic()
    eps=[]
    with (out/"run.log").open("x") as log:
        for case in plan:
            if case.arm=="B" and not eps[-1]["passed"]:
                continue
            if time.monotonic()-start>1800:
                break
            print(now(),case.key,"start",file=log,flush=True)
            e=rollout(m,tr,case,POINTS,out,SEED)
            eps.append(e)
            save(out/"episodes.json",eps)
            row=[case.key,e["steps"],e["failures"],e.get("peak_joint"),e.get("peak_ratio"),e.get("max_feet_mm"),e.get("hold_range_mm")]
            print(now(),*row,file=log,flush=True)
            print(*row,flush=True)
        save(out/"metrics.json",dict(passed=[e["key"] for e in eps if e["passed"]],
             missing=[c.key for c in plan if c.key not in {e["key"] for e in eps}],
             branch="S" if any(e["passed"] and e["arm"]=="B" for e in eps) else "F"))
        print(now(),"done",time.monotonic()-start,file=log)


if __name__=="__main__":
    if sys.argv[1]=="static":
        m,names=source()
        print("static",list(static(m,b.trajectory(m),MODES)))
    elif sys.argv[1]=="develop":
        develop(Path(sys.argv[2]).resolve(),sys.argv[3:])
