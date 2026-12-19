"""TL13. Same 50 Hz controller, independent PhysX plant. Offline only."""
from pathlib import Path
import sys
import time
import subprocess
from unittest.mock import patch
import numpy as np
import mujoco as mj
import sapien
from physx_plant import PhysxPlant
import sensor_screen as sc
from sensor_screen import BASE, POINTS, w, save, now, Slew50, mapping, SENSE, PERIOD
import whole50_review as review
from criteria import Sensors, TRIPOD
from run import summarize
from servo import XYZ, STEP
from reach import PREFIX

CONTRACT = w.ROOT/"docs/research_agent/contracts/EXP-20261219-TL13-physx.md"
SEED = 1261810
PLAN = [("smoke","A")] + [(k,"B") for k in POINTS]


def initial(m,tr,k,a):
    case = w.b.Case("ZL",k,a,10)
    d = w.b.setup(m,case,tr,POINTS[k])
    pair,obs = w.observe(d,tr,(0.,0.))
    assert np.linalg.norm(np.array(obs["xy_m"])+[.01,0]-d.qpos[54:56]) < .0005
    s = Slew50(m,a,obs,tr,"ZL")
    return d,s,pair,obs


def static():
    assert sapien.__version__ == "3.0.2"
    sc.hashes(BASE)
    for p in (BASE/"manifest.json",BASE/"episodes.json",w.SCRIPTS/"slew50.py",w.SCRIPTS/"criteria.py"):
        assert w.audit.sha(p) in CONTRACT.read_text()
    m,_ = w.source()
    tr = w.b.trajectory(m)
    d,s,_,_ = initial(m,tr,"smoke","B")
    plant = PhysxPlant(m,d.qpos)
    checks = plant.check(d)
    q,v = plant.state()
    assert not np.any(v) and not d.time
    cmd = s.command(*w.sample(0,q,v,np.zeros(2),np.zeros(6)))
    plant.set_command(cmd)
    np.testing.assert_allclose([float(j.drive_target[0]) for j in plant.joints],cmd,atol=2e-7)
    checks["first_command"] = cmd
    return checks


def contact_row(sensor, row, contacts):
    top = hand = touch = invalid = False
    for a,b,separation,*fields in contacts:
        force = fields[6]
        if sensor.ball in (a,b):
            other = b if a==sensor.ball else a
            if other in sensor.part:
                hand = True
                row["force"][sensor.part[other]] += force
                row["penetration"] = max(row["penetration"],-separation)
            elif other == sensor.top:
                top = True
            else:
                invalid = True
        elif a in sensor.table or b in sensor.table:
            if a in sensor.part or b in sensor.part:
                touch = True
            else:
                invalid = True
        elif sensor.floor in (a,b):
            body = sensor.m.geom_bodyid[b if a==sensor.floor else a]
            if body in sensor.feet:
                row["support"][sensor.feet.index(body)] += force
            else:
                invalid = True
    row["flags"][:] = top,hand,touch,invalid


def pd(m,q,v,u):
    targets = m.actuator_trnid[:,0]
    return (m.actuator_gainprm[:,0]*(u-q[m.jnt_qposadr[targets]])
            + m.actuator_biasprm[:,2]*v[m.jnt_dofadr[targets]])


def result(z,k,a,gate,ctrl_lift,m):
    view = w.b.tl.evaluate_frame(z,np.r_[POINTS[k],0]*.001)
    view["qpos"] = z["qpos"].copy()
    view["qpos"][:,54:57] = view["ball"]
    e = summarize(view,k,a,gate.absolute())
    e.pop("wrist_errors_mm")
    if a=="B" and ctrl_lift is not None and (e["lift_start"] is None or ctrl_lift<e["lift_start"]):
        e.update(passed=False,failures=e["failures"]+["G_sample_early"])
    if e["passed"] and ctrl_lift is None:
        e.update(passed=False,failures=["G_no_command"])
    limit = m.jnt_actfrcrange[m.actuator_trnid[:,0],1]
    ratio = np.abs(z["actuator"])/limit
    i,j = np.unravel_index(ratio.argmax(),ratio.shape)
    e.update(key=f"P_{k}_{a}",seed=SEED,engine="PhysX CPU",controller_lift=ctrl_lift,
             last_phase=w.b.rr.PHASES[gate.stage],max_feet_mm=max(e["foot_max_mm"]),
             peak_ratio=ratio[i,j],peak_step=i,peak_joint=m.joint(int(m.actuator_trnid[j,0])).name,
             last_speed_mm_s=z["speed"][-1]*1000,final_support_N=z["support"][-1],
             final_force_N=z["force"][-1,TRIPOD],min_forecast_mm=z["forecast"].min()*1000,
             tx_count=len(z["tx"]))
    return e


def worker(out,k,a):
    m,_ = w.source()
    tr = w.b.trajectory(m)
    d,s,pair,obs = initial(m,tr,k,a)
    plant = PhysxPlant(m,d.qpos)
    static_checks = plant.check(d)
    sensor = Sensors(m)
    # Geometry query only. No MuJoCo dynamics, contacts or collision forces.
    m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)
    limit = m.jnt_actfrcrange[m.actuator_trnid[:,0],1]
    shift = np.r_[POINTS[k],0]*.001
    gate = w.b.rr.Sequence(a)
    rows,contacts,packets,tx = {},[],[],[]
    goals = np.array([d.xpos[sensor.wrist],s.wrist])
    n = PREFIX + w.b.rr.LIMIT + 1
    for i in range(n):
        q,v = plant.state()
        d.qacc[:] = (v-d.qvel)/STEP
        d.qpos[:],d.qvel[:] = q,v
        mj.mj_fwdPosition(m,d)
        assert not d.ncon and np.isfinite(q).all() and np.isfinite(v).all()
        row,_ = sensor.read(d)
        pairs = list(plant.contacts()) if i else []
        contact_row(sensor,row,pairs)
        if i%PERIOD==0:
            packet = w.sample(i,q,v,row["support"],row["force"])
            cmd = s.command(*packet)
            plant.set_command(cmd)
            packets.append(np.concatenate(packet[1:]))
            tx.append(cmd.copy())
        effort = pd(m,q,v,cmd)
        done = w.b.check_step(gate,i,row,shift,effort,limit)
        row.update(step=i,time=i*STEP,phase=gate.stage,command=cmd,actuator=effort,
                   qpos=q,qvel=v,ncon=len(pairs))
        for key,x in row.items():
            if not i:
                rows[key] = np.empty((n,)+np.shape(x),dtype=np.asarray(x).dtype)
            rows[key][i] = x
        contacts.extend((i,*c) for c in pairs)
        if done:
            break
        plant.scene.step()
    z = {key:value[:i+1] for key,value in rows.items()}
    z.update(contacts=np.asarray(contacts,dtype=float).reshape(-1,14),wrist_goals=goals,
             packets=np.array(packets),tx=np.array(tx),ticks=np.arange(len(tx))*PERIOD)
    e = result(z,k,a,gate,None if s.lift is None else s.lift+PREFIX,m)
    p = out/(e["key"]+".npz")
    np.savez(p,**z)
    e.update(path=p.name,sha256=w.audit.sha(p),cdr=pair,observation=obs,initial=static_checks)
    save(out/(e["key"]+".json"),e)


def verify(out):
    from screen_evidence import check_run, same_messages
    man = check_run(out)
    assert man["planned"] == [list(x) for x in PLAN]
    eps = w.b.load(out/"episodes.json")
    m,_ = w.source()
    tr = w.b.trajectory(m)
    spec,_,_ = mapping(m)
    sources = {e["key"]:e for e in w.b.load(BASE/"episodes.json")}
    rec = {}
    for e in eps:
        k,a = e["bucket"],e["arm"]
        old = sources[f"S_{k}_{a}"]
        assert old["passed"] and same_messages(old["cdr"],e["cdr"])
        with patch.object(review,"Whole50",Slew50):
            rec[old["key"]] = review.review_one(BASE, old, m, tr, POINTS)
        assert e == w.b.load(out/(e["key"]+".json")) and w.audit.sha(out/e["path"]) == e["sha256"]
        with np.load(out/e["path"]) as archive:
            z = dict(archive)
        d,s,_,obs = initial(m,tr,k,a)
        np.testing.assert_allclose(z["qpos"][0],d.qpos,atol=2e-7)
        assert obs == e["observation"]
        n = len(z["step"])
        ticks = np.arange(0,n,PERIOD)
        np.testing.assert_array_equal(z["ticks"],ticks)
        np.testing.assert_array_equal(z["command"],z["tx"][np.arange(n)//PERIOD])
        limit = m.jnt_actfrcrange[m.actuator_trnid[:,0],1]
        gate = w.b.rr.Sequence(a)
        shift = np.r_[POINTS[k],0]*.001
        con = z["contacts"]
        np.testing.assert_allclose(abs((con[:,7:10]*con[:,11:]).sum(1))/STEP,con[:,10],rtol=2e-5,atol=1e-6)
        sensor = Sensors(m)
        j = 0
        for i in range(n):
            reconstructed = dict(force=np.zeros(6),support=np.zeros(2),flags=np.zeros(4,bool),penetration=0.)
            records = con[j:j+z["ncon"][i],1:]
            assert np.array_equal(records[:,:2],records[:,:2].astype(int))
            contact_row(sensor,reconstructed,[(int(x),int(y),*rest) for x,y,*rest in records])
            j += z["ncon"][i]
            for name,x in reconstructed.items():
                assert np.array_equal(x,z[name][i])
            q,v = z["qpos"][i],z["qvel"][i]
            if i%PERIOD==0:
                pkt = w.sample(i,q,v,z["support"][i],z["force"][i])
                np.testing.assert_array_equal(np.concatenate(pkt[1:]),z["packets"][i//PERIOD])
                np.testing.assert_allclose(s.command(*pkt),z["command"][i],atol=1e-10,rtol=0)
            tau = pd(m,q,v,z["command"][i])
            assert np.array_equal(tau,z["actuator"][i])
            done = w.b.check_step(gate,i,{name:z[name][i] for name in SENSE},shift,tau,limit)
            assert done == (i==n-1)
        assert j==len(con)
        stats = result(z,k,a,gate,None if s.lift is None else s.lift+PREFIX,m)
        assert all(e[name]==x for name,x in w.b.tl.normalized(stats).items())
        rec[e["key"]] = sc.diagnostics(z["qpos"],z["qvel"],spec,len(ticks))
    assert [(e["bucket"],e["arm"]) for e in eps] == PLAN[:len(eps)]
    assert len(eps)==(6 if all(e["passed"] for e in eps[:2]) else 2)
    scores = {}
    for a in "AB":
        rows = [e for e in eps if e["arm"]==a]
        scores[a] = dict(source_passed=len(rows),target_passed=sum(e["passed"] for e in rows),
                         started=len(rows),planned=sum(arm==a for _,arm in PLAN))
    ok = len(eps)==6 and all(e["passed"] and not rec[e["key"]]["speed_exceed"] and
                              not rec[e["key"]]["position_exceed"] for e in eps)
    metrics = dict(scores=scores,branch="S" if ok else "F",not_started=PLAN[len(eps):])
    for name,obj in [("metrics",metrics),("review",rec)]:
        dest = out/(name+".json")
        if not dest.exists():
            save(dest,obj)
        assert w.b.load(dest)==w.b.tl.normalized(obj)
    print(metrics)


def execute(out):
    checks = static()
    lib = Path(sapien.pysapien.__file__)
    config = dict(seed=SEED,step=STEP,period=PERIOD,points_mm=POINTS,
                  sapien=sapien.__version__,physics_lib_sha256=w.audit.sha(lib),control="TL11")
    w.freeze(out,CONTRACT,config,PLAN,checks,[w.ROOT/"tests/table_lift/test_physx_screen.py",
             BASE/"manifest.json",BASE/"episodes.json"])
    eps = []
    start = time.monotonic()
    with (out/"run.log").open("x") as log:
        for k,a in PLAN:
            if len(eps)==2 and not all(e["passed"] for e in eps):
                break
            key = f"P_{k}_{a}"
            print(now(),key,"start",file=log,flush=True)
            with (out/(key+".log")).open("x") as stream:
                subprocess.run([sys.executable,__file__,"worker",str(out),k,a],stdout=stream,
                               stderr=subprocess.STDOUT,check=True,timeout=max(1,1800-time.monotonic()+start))
            e = w.b.load(out/(key+".json"))
            eps.append(e)
            save(out/"episodes.json",eps)
            print(now(),key,e["steps"],e["failures"],e["peak_ratio"],file=log,flush=True)
        print(now(),"done",len(eps),file=log)
    verify(out)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "static":
        print(static())
    elif mode == "worker":
        worker(Path(sys.argv[2]),*sys.argv[3:])
    elif mode in ("execute","verify"):
        globals()[mode](Path(sys.argv[2]).resolve())
