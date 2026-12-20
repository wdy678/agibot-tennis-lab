"""Offline quick screens. Independent plants, same packet-only controller and guards."""
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
import sapien
import physx_screen as p
import sensor_screen as sc
from contact50 import Contact50
from screen_evidence import same_messages, check_run
from physx_screen import w, STEP, PERIOD, PREFIX, SENSE, save, now, Sensors, XYZ, TRIPOD
from servo import audit
from transfer_audit import BUS, mapping

ROOT = w.ROOT
PREV = w.TL00.parent/"20261219-012133Z_EXP-20261219-TL13_physx"
CONTRACT = ROOT/"docs/research_agent/contracts/EXP-20261219-TL14-close.md"
SEED = p.SEED
HERE = Path(__file__).resolve()
POINTS = sc.POINTS
TESTS = ["test_contact50.py"]
PARENTS = [sc.BASE, PREV]


def job(domain, profile, scenario="ideal", k="smoke", arm="B"):
    return dict(key="_".join([domain,profile,scenario,k,arm]),domain=domain,profile=profile,
                scenario=scenario,bucket=k,arm=arm)


def batches():
    return [[job(g,"fine",arm="A") for g in "SP"],
            [job(g,u) for u in Contact50.PROFILES for g in "SP"]]


def controller(m,tr,j,obs):
    return Contact50(m,j["arm"],obs,tr,"ZL",profile=j["profile"])


def faults(j,m):
    return sc.Faults(j["scenario"],j["bucket"],m)


def start(m,tr,j):
    k,a = j["bucket"],j["arm"]
    w.context(SEED,POINTS)
    d = w.b.setup(m,w.b.Case("ZL",k,a,10),tr,POINTS[k])
    f = faults(j,m)
    pair,obs = f.observe(d,tr,None)
    err = 1000*np.linalg.norm(np.asarray(obs["xy_m"])+[.01,0]-d.qpos[54:56])
    assert err <= .5
    return d,f,pair,obs,err,controller(m,tr,j,obs)


def run_one(out,j):
    m,_ = w.source()
    tr = w.b.trajectory(m)
    k,a = j["bucket"],j["arm"]
    d,f,pair,obs,err,s = start(m,tr,j)
    target = j["domain"]=="P"
    init = {}
    if target:
        plant = p.PhysxPlant(m,d.qpos)
        init = plant.check(d)
        m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)
    sensor = Sensors(m)
    gate = w.b.rr.Sequence(a)
    limits = m.jnt_actfrcrange[m.actuator_trnid[:,0],1]
    shift = np.r_[POINTS[k],0]*.001
    goals = np.array([d.xpos[sensor.wrist],s.wrist])
    rows,contacts,packets,tx = {},[],[],[]
    support,force = np.zeros(2),np.zeros(6)
    n = PREFIX + w.b.rr.LIMIT + 1
    for i in range(n):
        if target:
            q,v = plant.state()
            d.qacc[:] = (v-d.qvel)/STEP
            d.qpos[:],d.qvel[:] = q,v
            mj.mj_fwdPosition(m,d)
            assert not d.ncon
            row,_ = sensor.read(d)
            pairs = list(plant.contacts()) if i else []
            p.contact_row(sensor,row,pairs)
            support,force = row["support"],row["force"]
        else:
            q,v = d.qpos,d.qvel
        cmd = None
        if i%PERIOD==0:
            packet = f.sample(i,q,v,support,force)
            cmd = s.command(*packet)
            packets.append(np.concatenate(packet[1:]))
            tx.append(cmd.copy())
        if i%8==0:
            delivered = f.update(i,cmd)
            if target:
                if not i or not np.array_equal(delivered,active):
                    plant.set_command(delivered)
            else:
                d.ctrl[:] = delivered
            active = delivered
        if target:
            effort = p.pd(m,q,v,active)
        else:
            mj.mj_forward(m,d)
            assert abs(d.time-i*STEP)<1e-8 and not np.any(d.warning.number)
            row,pairs = sensor.read(d)
            support,force = row["support"],row["force"]
            effort = d.actuator_force
        if not all(np.isfinite(x).all() for x in (q,v,active,effort,d.qacc)):
            raise ArithmeticError("integration failed")
        done = w.b.check_step(gate,i,row,shift,effort,limits)
        row.update(step=i,time=i*STEP,phase=gate.stage,command=active,actuator=effort,
                   qpos=q,qvel=v,ncon=len(pairs))
        for key,x in row.items():
            if not i:
                rows[key] = np.empty((n,)+np.shape(x),dtype=np.asarray(x).dtype)
            rows[key][i] = x
        contacts.extend((i,*c) for c in pairs)
        if done:
            break
        if target:
            plant.scene.step()
        else:
            mj.mj_step(m,d)
    z = {key:value[:i+1] for key,value in rows.items()}
    z.update(contacts=np.asarray(contacts,dtype=float).reshape(-1,14 if target else 13),
             wrist_goals=goals,packets=np.array(packets),tx=np.array(tx),ticks=np.arange(len(tx))*PERIOD)
    e = describe(m,z,j,gate,s)
    e.update(cdr=pair,observation=obs,localization_mm=err,initial=init)
    path = out/(j["key"]+".npz")
    with path.open("xb") as stream:
        np.savez(stream,**z)
    e.update(path=path.name,sha256=audit.sha(path))
    save(out/(j["key"]+".json"),e)


def describe(m,z,j,gate,s):
    e = p.result(z,j["bucket"],j["arm"],gate,None if s.lift is None else s.lift+PREFIX,m)
    e.update(j)
    e.update(seed=SEED,engine="PhysX CPU" if j["domain"]=="P" else "MuJoCo",
             extra=getattr(s,"extra",0.), locked=getattr(s,"locked",False))
    spec,_,_ = mapping(m)
    e.update(sc.diagnostics(z["qpos"],z["qvel"],spec,len(z["ticks"])))
    forces = z["force"][:,TRIPOD]
    e.update(peak_N=forces.max(0),contact_frames=(forces>0).sum(0),
             safe_pass=bool(e["passed"] and not e["speed_exceed"] and not e["position_exceed"]))
    return e


def git(*args):
    return subprocess.check_output(["git",*args],text=True,cwd=ROOT).strip()


def baseline():
    check_run(PREV)
    sc.hashes(sc.BASE)
    assert audit.sha(PREV/"episodes.json") in CONTRACT.read_text()
    for root,domain in [(sc.BASE,"S"),(PREV,"P")]:
        for e in w.b.load(root/"episodes.json"):
            if e["key"].startswith(domain+"_smoke_"):
                assert audit.sha(root/e["path"])==e["sha256"]
    return p.static()


def freeze(out,groups,checks):
    assert out.parent==w.TL00.parent and not out.exists()
    out.mkdir()
    files = list(w.SCRIPTS.glob("*.py"))+[CONTRACT,w.TL00/"audit.py",w.SCRIPTS/"whole50_env.sh"]
    files += [ROOT/"tests/table_lift"/x for x in TESTS]
    inputs = dict(w.b.load(sc.BASE/"manifest.json")["inputs"])
    for path in [BUS, *[root/name for root in PARENTS for name in ("episodes.json","manifest.json")]]:
        inputs[str(path.relative_to(ROOT))] = audit.sha(path)
    assert all(audit.sha(ROOT/k)==v for k,v in inputs.items())
    impl = {}
    for path in files:
        key = str(path.relative_to(ROOT))
        impl[key]=audit.sha(path)
        dest=out/"frozen"/key
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(path,dest)
    config = dict(batches=groups,points_mm=POINTS,step_s=STEP,period=PERIOD,seed=SEED,
                  model="TL11/S",target="TL13/P",advance_mm=10,checks=checks)
    save(out/"frozen/config.json",config)
    save(out/"manifest.json",dict(run_id=out.name,started_utc=now(),contract=CONTRACT.stem,
        command=[sys.executable,*sys.argv],cwd=str(ROOT),python=sys.version,
        git_available=True,commit=git("rev-parse","HEAD"),dirty=bool(git("status","--porcelain")),
        status=git("status","--porcelain"),mujoco=mj.__version__,sapien=sapien.__version__,numpy=np.__version__,
        lib_hashes=[audit.sha(Path(sapien.pysapien.__file__)),audit.sha(next(Path(mj.__file__).parent.glob("libmujoco.so.*")))],
        seed=SEED,inputs=inputs,implementation=impl,config=config,config_sha=audit.sha(out/"frozen/config.json")))


def summary(rows,groups):
    pairs = {profile:all(any(e["safe_pass"] and e["profile"]==profile and e["arm"]=="B"
              and e["domain"]==domain for e in rows) for domain in "SP") for profile in Contact50.PROFILES}
    selected = next((k for k,v in pairs.items() if v),None)
    return dict(selected=selected,branch="S" if selected and len(rows)==8 else "F",pairs=pairs)


def advance(rows):
    return all(e["safe_pass"] for e in rows if e["arm"]=="A")


def metrics(rows,groups):
    planned = [j["key"] for group in groups for j in group]
    keys = [e["key"] for e in rows]
    assert keys==planned[:len(keys)] and len(set(keys))==len(keys)
    result = summary(rows,groups)
    result.update(launched=len(rows),planned=len(planned),missing=planned[len(rows):],
                  failures={e["key"]:e["failures"] for e in rows if not e["safe_pass"]})
    return result


def execute(out):
    groups = batches()
    checks = baseline()
    m,_ = w.source()
    tr = w.b.trajectory(m)
    for j in sum(groups,[]):
        d,f,_,_,_,s = start(m,tr,j)
        cmd = s.command(*f.sample(0,d.qpos,d.qvel,np.zeros(2),np.zeros(6)))
        assert np.isfinite(cmd).all() and not d.time
    freeze(out,groups,checks)
    start_time = time.monotonic()
    def task(j):
        with (out/(j["key"]+".log")).open("x") as stream:
            subprocess.run([sys.executable,str(HERE),"worker",str(out),json.dumps(j)],check=True,
                    stdout=stream,stderr=subprocess.STDOUT,timeout=max(1,1200-time.monotonic()+start_time))
        e = w.b.load(out/(j["key"]+".json"))
        assert e["key"]==j["key"]
        return e
    rows = []
    with (out/"run.log").open("x") as log, ThreadPoolExecutor(6) as pool:
        for group in groups:
            print(now(),"start",[j["key"] for j in group],file=log,flush=True)
            for e in pool.map(task,group):
                rows.append(e)
                save(out/"episodes.json",rows)
                print(now(),e["key"],e["steps"],e["failures"],e["safe_pass"],file=log,flush=True)
            save(out/"metrics.json",metrics(rows,groups))
            if not advance(rows):
                break
        print(now(),"end",len(rows),file=log,flush=True)
    print(metrics(rows,groups))


def main():
    mode=sys.argv[1]
    if mode=="static":
        print(baseline()["position_m"])
    elif mode=="execute":
        execute(Path(sys.argv[2]).resolve())
    elif mode=="worker":
        run_one(Path(sys.argv[2]),json.loads(sys.argv[3]))

if __name__=="__main__":
    main()
