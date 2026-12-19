"""Single-use TL01-R2 runner and deterministic archive verification."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import mujoco as mj
import numpy as np

from servo import (ROOT,TL00,CONFIG,SEED,STEP,SKIP,XYZ,BUCKETS,Servo,audit,
                   build,initial)
from criteria import Gate,Sensors,PARTS,FLAGS,PHASE,LIMIT,TRIPOD

CONTRACT = ROOT / "docs/research_agent/contracts/EXP-20261216-TL01-R2-table-lift.md"
SCRIPTS = Path(__file__).resolve().parent
PLAN = [(b,a) for b in BUCKETS for a in "AB"]
SENSE = ("ball","wrist","palm","rotation","speed","feet","support","force",
         "clearance","lowest","forecast","penetration","flags")


def now():
    return datetime.now(timezone.utc).isoformat()


def save(p,obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,
                              default=lambda x:x.tolist())+"\n")
    tmp.replace(p)


def validate_sources():
    sources = json.loads((TL00/"manifest.json").read_text())["sha256"]
    assert all(audit.sha(ROOT/path)==h for path,h in sources.items())
    for p in (audit.BODY,audit.TABLE,audit.POSTURES):
        assert audit.sha(p) in CONTRACT.read_text()
    return sources


def preflight(m):
    sensor = Sensors(m)
    base = initial(m,"center")
    tests = {}
    for bucket in BUCKETS:
        d = initial(m,bucket)
        measured = 1000*(d.xpos[sensor.wrist]-base.xpos[sensor.wrist])
        assert np.linalg.norm(measured-np.r_[BUCKETS[bucket],0])<.05
        r,cs = sensor.read(d)
        assert not cs and min(r["clearance"])>.10
        for arm in ("A","B"):
            servo = Servo(m,arm)
            g = Gate(arm)
            assert not g.check(0,r)
            ctrl = servo.control(d,0,None,r["support"],r["force"][TRIPOD])
            assert np.isfinite(ctrl).all() and d.time==0
        tests[bucket] = dict(wrist_mm=measured,qpos=d.qpos.copy())
    return tests


def run_one(m,sensor,bucket,arm,out,start,log):
    servo = Servo(m,arm)
    d = initial(m,bucket)
    gate = Gate(arm)
    name = bucket+"_"+arm
    log("start",name)
    rows,contacts = {},[]
    support,load = np.zeros(2),np.zeros(3)
    references = np.array([initial(m,"center").xpos[sensor.wrist].copy(),servo.wrist])
    for i in range(LIMIT+1):
        if i%SKIP==0:
            # State feedback is current, pressure feedback comes from the last substep.
            mj.mj_forward(m,d)
            d.ctrl[:] = servo.control(d,i,gate.lift,support,load)
        mj.mj_forward(m,d)
        if (abs(d.time-i*STEP)>1e-8 or np.any(d.warning.number) or
                not all(np.isfinite(x).all() for x in (d.qpos,d.qvel,d.ctrl,d.qacc))):
            raise RuntimeError("time, warning or finite check")
        row,pairs = sensor.read(d)
        support,load = row["support"],row["force"][TRIPOD]
        stop = gate.check(i,row)
        if i%200==0 and time.monotonic()-start>1800:
            gate.reasons.insert(0,"P_timeout")
            stop = True
        row.update(step=i,time=d.time,qpos=d.qpos,qvel=d.qvel,command=d.ctrl,
                   actuator=d.actuator_force,com=d.subtree_com[1],phase=gate.stage,
                   closure=servo.phi,demand=servo.demand,ncon=len(pairs))
        for k,x in row.items():
            if i==0:
                rows[k] = np.empty((LIMIT+1,)+np.shape(x),dtype=np.asarray(x).dtype)
            rows[k][i] = x
        contacts.extend((i,*c) for c in pairs)
        if i%2000==0 or stop:
            log(name,i,PHASE[gate.stage],"clearance_mm",round(row["clearance"].min()*1000,4),
                "lift_mm",round((row["ball"][2]-.78)*1000,4),
                "load_N",load.round(4).tolist(),"stop",gate.reasons)
        if stop:
            break
        mj.mj_step(m,d)
    trace = {k:x[:i+1] for k,x in rows.items()}
    trace["contacts"] = np.array(contacts,dtype=float).reshape(-1,13)
    trace["wrist_goals"] = references
    path = out/(name+".npz")
    assert not path.exists()
    np.savez_compressed(path,**trace)
    result = summarize(trace,bucket,arm,gate)
    result.update(path=path.name,sha256=audit.sha(path))
    return result


def summarize(z,bucket,arm,gate=None):
    n = len(z["step"])
    assert np.array_equal(z["step"],np.arange(n))
    assert np.max(abs(z["time"]-z["step"]*STEP))<1e-8
    assert np.array_equal(z["qpos"][:,54:57],z["ball"])
    assert z["command"].shape==(n,41)
    assert np.array_equal(z["ncon"],np.bincount(z["contacts"][:,0].astype(int),minlength=n))
    assert all(np.isfinite(v).all() for v in z.values())
    if gate is None:
        gate = Gate(arm)
        for j in range(n):
            done = gate.check(j,{k:z[k][j] for k in SENSE})
            assert done==(j==n-1)
            assert z["phase"][j]==gate.stage
    assert gate.passed or gate.reasons
    j = int(np.argmin(z["clearance"].min(1)))
    heights = 1000*(z["ball"][:,2]-XYZ[2])
    xy = np.linalg.norm(z["ball"][:,:2]-XYZ[:2],axis=1)*1000
    foot = np.linalg.norm(z["feet"][:,:,:2]-z["feet"][0,:,:2],axis=2)*1000
    wrist_err = {str(t):(z["wrist"][t]-z["wrist_goals"][int(t==8000)])*1000
                 for t in (0,2000,8000) if t<n}
    slip = drift = None
    if arm=="B" and gate.hold is not None:
        s = slice(gate.hold,None)
        loc = np.einsum("nji,nj->ni",z["rotation"][s].reshape(-1,3,3),z["ball"][s]-z["palm"][s])
        slip = np.linalg.norm(loc-loc[0],axis=1).max()*1000
        drift = np.linalg.norm(z["ball"][s,:2]-z["ball"][gate.hold,:2],axis=1).max()*1000
    return dict(bucket=bucket,arm=arm,steps=n-1,frames=n,
                seed=SEED,passed=gate.passed,failures=gate.reasons,
                last_phase=PHASE[gate.stage],first_tripod_complete=gate.grasp,
                lift_start=gate.lift,off=gate.off,hold_start=gate.hold,
                longest_tripod_ms=gate.max_tripod*.25,
                post_off_loss_frames=int((z["force"][gate.off:].sum(1)<=0).sum()) if gate.off is not None else None,
                hold_s=(n-1-gate.hold)*STEP if gate.hold is not None else 0.,
                hand_table_steps=int(z["flags"][:,2].sum()),hand_ball_steps=int(z["flags"][:,1].sum()),
                min_clearance_mm=z["clearance"].min()*1000,per_part_min_mm=z["clearance"].min(0)*1000,
                min_step=j,min_geom=int(z["lowest"][j]),peak_lift_mm=heights.max(),
                final_lift_mm=heights[-1],xy_max_mm=xy.max(),max_slip_mm=slip,
                max_drift_mm=drift,penetration_mm=z["penetration"].max()*1000,
                foot_max_mm=foot.max(0),wrist_errors_mm=wrist_err)


def aggregate(eps):
    assert [(e["bucket"],e["arm"]) for e in eps]==PLAN[:len(eps)]
    assert all(e["passed"] for e in eps[:-1])
    complete = len(eps)==len(PLAN)
    branch = eps[-1]["failures"][0][0] if eps[-1]["failures"] else ("S" if complete else "pending")
    groups = {}
    for smoke in (True,False):
        for arm in "AB":
            subset = [e for e in eps if (e["bucket"]=="center")==smoke and e["arm"]==arm]
            group = dict(planned=1 if smoke else 4,completed=len(subset),
                         success=sum(e["passed"] for e in subset))
            for key in ("min_clearance_mm","peak_lift_mm","hold_s","max_slip_mm","max_drift_mm",
                        "post_off_loss_frames","xy_max_mm","penetration_mm","longest_tripod_ms"):
                values = [e[key] for e in subset if e[key] is not None]
                group[key] = dict(n=len(values))
                if values:
                    worst = min if key in ("min_clearance_mm","peak_lift_mm","hold_s","longest_tripod_ms") else max
                    group[key].update(mean=np.mean(values),p90=np.percentile(values,90),worst=worst(values))
            groups[("smoke_" if smoke else "screen_")+arm] = group
    return dict(branch=branch,coverage_complete=complete,groups=groups,
                missing=PLAN[len(eps):],failures=[e["failures"] for e in eps if e["failures"]])


def verify(out):
    man = json.loads((out/"manifest.json").read_text())
    assert all(audit.sha(ROOT/p)==h for p,h in man["inputs"].items())
    assert all(audit.sha(out/p)==h for p,h in man["snapshot"].items())
    assert all(audit.sha(ROOT/p)==h for p,h in man["implementation"].items())
    data = json.loads((out/"episodes.json").read_text())
    for e in data:
        path = out/e["path"]
        assert audit.sha(path)==e["sha256"]
        with np.load(path) as archive:
            z = dict(archive)
        result = summarize(z,e["bucket"],e["arm"])
        for key,value in result.items():
            assert json.loads(json.dumps(value,default=lambda v:v.tolist()))==e[key],key
        assert np.array_equal(z["qpos"][0],man["preflight"][e["bucket"]]["qpos"])
        print("verified",path.name,result["frames"],result["failures"])
    expected = json.loads(json.dumps(aggregate(data),default=lambda x:x.tolist()))
    assert expected==json.loads((out/"metrics.json").read_text())
    print("branch",expected["branch"])


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--execute",type=Path)
    mode.add_argument("--verify",type=Path)
    args = parser.parse_args()
    if args.verify:
        return verify(args.verify)
    np.random.seed(SEED)
    sources = validate_sources()
    m = build()
    checks = preflight(m)
    if args.preflight:
        print("no integration", {k:q["wrist_mm"] for k,q in checks.items()})
        return
    out = args.execute.resolve()
    assert out.parent==TL00.parent and "TL01-R2" in out.name
    out.mkdir(exist_ok=False)
    snapshot = out/"frozen"
    snapshot.mkdir()
    code = [SCRIPTS/p for p in ("servo.py","criteria.py","run.py")]
    code += [ROOT/"tests/table_lift/test_tl01.py",CONTRACT]
    for p in code:
        shutil.copy2(p,snapshot/p.name)
    save(snapshot/"config.json",CONFIG)
    mj.mj_saveModel(m,str(snapshot/"model.mjb"),None)
    save(out/"manifest.json",dict(run_id=out.name,contract=CONTRACT.stem,command=[sys.executable,*sys.argv],
         cwd=os.getcwd(),git_available=False,started_utc=now(),seed=SEED,planned=PLAN,
         max_wall_s=1800,python=sys.version,mujoco=mj.__version__,numpy=np.__version__,
         parts=PARTS,flags=FLAGS,phases=PHASE,preflight=checks,inputs=sources,
         contacts="step geom1 geom2 distance_m point_xyz normal_xyz normal_force_N friction_1_N friction_2_N",
         snapshot={str(p.relative_to(out)):audit.sha(p) for p in snapshot.iterdir()},
         implementation={str(p.relative_to(ROOT)):audit.sha(p) for p in code}))
    start = time.monotonic()
    with (out/"run.log").open("x") as f:
        def log(*items):
            print(now(),*items,file=f,flush=True)
            print(*items,flush=True)
        try:
            log("frozen manifest",audit.sha(out/"manifest.json"))
            sensor = Sensors(m)
            eps = []
            for bucket,arm in PLAN:
                ep = run_one(m,sensor,bucket,arm,out,start,log)
                eps.append(ep)
                save(out/"episodes.json",eps)
                save(out/"metrics.json",aggregate(eps))
                if not ep["passed"]:
                    break
            log("finished",aggregate(eps)["branch"],"wall_s",time.monotonic()-start)
        except BaseException:
            traceback.print_exc(file=f)
            raise


if __name__=="__main__":
    main()

