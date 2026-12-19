"""TL10. A separate, pinned MuJoCo 3.1.6 controller and independent plant processes."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline

import whole50_run as w
from whole50_review import hashes, review_one
from whole50_run import b, save, audit, now, SCRIPTS, ROOT, TL00, Whole50
from servo import XYZ

HERE=Path(__file__).resolve()
CONTRACT=ROOT/"docs/research_agent/contracts/EXP-20261218-TL10-transfer.md"
BASE=TL00.parent/"20261218-005101Z_EXP-20261218-TL09_all50"
RUNTIME=TL00.parent/"runtime-tl09"
TARGET_LIB=RUNTIME/"mujoco/libmujoco.so.3.3.7"
SEED=1261810
NEW={f"n{i}":(x,y) for i,(x,y) in enumerate((x,y) for x in (-25,30,65) for y in (-100,100))}
BIAS={"dxp":(.4,0.),"dxm":(-.4,0.),"dyp":(0.,.4),"dym":(0.,-.4)}
POINTS={**w.POINTS,**NEW,**dict.fromkeys(BIAS,(0,0))}
NINE={k for k,(x,y) in w.POINTS.items() if x<=40 and abs(y)<=70}
ENV={"S":"3.1.6","T":"3.3.7"}


def plan():
    return [dict(domain=g,bucket=k,arm=a,key=f"{g}_{k}_{a}") for k in POINTS
            for a in ("AB" if k=="smoke" else "B") for g in ENV]


def environment(domain):
    env=os.environ.copy()
    paths=[p for p in env.get("PYTHONPATH","").split(":") if p and Path(p).resolve()!=RUNTIME]
    if domain=="T":
        paths.insert(0,str(RUNTIME))
    env["PYTHONPATH"]=":".join(paths)
    return env


def serve():
    assert mj.__version__=="3.1.6"
    m=mj.MjModel.from_binary_path(str(b.BASE/"frozen/model.mjb"))
    tr=b.trajectory(m)
    arm,xy=json.loads(sys.stdin.readline())
    try:
        s=Whole50(m,arm,dict(xy_m=xy),tr,"ZL")
    except (AssertionError,np.linalg.LinAlgError):
        print("IK",flush=True)
        return
    print(json.dumps(s.wrist.tolist()),flush=True)
    for line in sys.stdin:
        i,q,v,sup,f=json.loads(line)
        cmd=s.command(i,*map(np.array,(q,v,sup,f)))
        print(json.dumps(cmd.tolist(),allow_nan=False),flush=True)
    print(json.dumps([s.lift,s.limited.tolist()]),flush=True)


class Client:
    def __init__(self,case,obs):
        self.proc=subprocess.Popen([sys.executable,str(HERE),"serve"],text=True,env=environment("S"),
                                  stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        answer=self.send([case.arm,obs["xy_m"]])
        if answer=="IK":
            self.proc.stdin.close()
            if self.proc.wait()!=0:
                raise RuntimeError("controller crash")
            raise np.linalg.LinAlgError("IK")
        self.wrist=np.array(json.loads(answer))
        self.n=0

    def send(self,payload):
        self.proc.stdin.write(json.dumps(payload,allow_nan=False)+"\n")
        self.proc.stdin.flush()
        return self.proc.stdout.readline().strip()

    def command(self,i,*inputs):
        assert i==self.n*80
        self.n+=1
        y=np.asarray(json.loads(self.send([i,*[x.tolist() for x in inputs]])))
        assert y.shape==(41,) and np.isfinite(y).all()
        return y

    def finish(self):
        self.proc.stdin.close()
        self.lift,self.limited=json.loads(self.proc.stdout.readline())
        assert self.proc.wait()==0


def target():
    assert mj.__version__==ENV["T"] and audit.sha(TARGET_LIB) in CONTRACT.read_text()
    m=audit.model(True)
    m.opt.integrator=mj.mjtIntegrator.mjINT_IMPLICITFAST
    assert m.opt.timestep==.00025 and m.neq==6 and m.nu==41 and m.nv==59
    assert np.all(m.eq_type==mj.mjtEq.mjEQ_JOINT)
    return m


def signature(m):
    fields=("actuator_gainprm","actuator_biasprm","actuator_gear","jnt_actfrcrange","jnt_range",
            "actuator_trnid","geom_friction","geom_solref","geom_solimp","body_mass","eq_type")
    return dict(names=[m.joint(int(j)).name for j in m.actuator_trnid[:,0]],
                gravity=m.opt.gravity.tolist(),step=m.opt.timestep,integrator=int(m.opt.integrator),
                **{k:getattr(m,k).tolist() for k in fields})


def static():
    man=hashes(BASE)
    assert audit.sha(BASE/"manifest.json") in CONTRACT.read_text()
    for name in ("whole50.py","whole50_run.py","hope_pick.py"):
        assert audit.sha(SCRIPTS/name) in CONTRACT.read_text()
    assert b.load(BASE/"metrics.json")["branch"]=="S" and "ZL_smoke_B" in b.load(BASE/"review.json")
    m,names=w.source()
    tr=b.trajectory(m)
    info=json.loads(subprocess.check_output([sys.executable,str(HERE),"target"],env=environment("T")))
    src=signature(m)
    for key,val in src.items():
        if key=="names":
            assert val==info[key]
        else:
            np.testing.assert_allclose(val,info[key],atol=1e-10,rtol=1e-10,err_msg=key)
    old={}
    for e in b.load(w.G10/"episodes.json"):
        if e["group"]!="G10" or e["arm"]!="B":
            continue
        p=w.G10/e["image"]
        assert audit.sha(p)==e["image_sha"]
        try:
            point=b.tl.locate(np.asarray(Image.open(p)))["xy_m"]
            err=np.linalg.norm(point-(XYZ[:2]+np.array(w.POINTS[e["bucket"]])*.001))*1000
            old[e["bucket"]]=float(err) if err<=.5 else "V_accuracy"
        except ValueError:
            old[e["bucket"]]="V_detection"
    assert len(old)==19
    checks={}
    for k,xy in POINTS.items():
        case=b.Case("ZL",k,"B",10)
        d=b.setup(m,case,tr,xy)
        _,obs=w.observe(d,tr,BIAS.get(k,(0,0)))
        try:
            s=Whole50(m,"B",obs,tr,"ZL")
            checks[k]="ok"
        except (AssertionError,np.linalg.LinAlgError):
            checks[k]="K_ik"
    c=Client(case,obs)
    packet=w.sample(0,d.qpos,d.qvel,np.zeros(2),np.zeros(6))
    np.testing.assert_array_equal(c.command(*packet),s.command(*packet))
    c.finish()
    print("static signatures match. RGB",sum(not isinstance(x,str) for x in old.values()),
          "IK misses",[k for k,v in checks.items() if v!="ok"],flush=True)
    return dict(model=src,legacy_rgb_mm=old,ik=checks,reference=dict(knots=tr.x,coeff=tr.c),
                source_lib=audit.sha(next(Path(mj.__file__).parent.glob("libmujoco.so.*"))),
                target_lib=audit.sha(TARGET_LIB),controller_manifest=man["run_id"])


def worker(out,job):
    g,k=job["domain"],job["bucket"]
    assert mj.__version__==ENV[g]
    m=target() if g=="T" else mj.MjModel.from_binary_path(str(b.BASE/"frozen/model.mjb"))
    ref=b.load(out/"manifest.json")["static"]["reference"]
    tr=CubicSpline.construct_fast(np.array(ref["coeff"]),np.array(ref["knots"]),extrapolate=True)
    case=b.Case("ZL",k,job["arm"],10)
    print(now(),job["key"],mj.__version__,"start",flush=True)
    e=w.rollout(m,tr,case,POINTS,out/g,SEED,BIAS.get(k,(0.,0.)),Client)
    e.update(domain=g,key=job["key"],version=mj.__version__)
    if "path" in e:
        e["path"]=g+"/"+e["path"]
    save(out/(e["key"]+".json"),e)
    print(now(),e["key"],e["failures"],e["steps"],flush=True)


def summary(eps):
    done=[e["key"] for e in eps]
    missing=[c["key"] for c in plan() if c["key"] not in done]
    assert len(done)==len(set(done)) and set(done).issubset({c["key"] for c in plan()})
    groups={}
    for g in ENV:
        group=[e for e in eps if e["domain"]==g]
        for setname,keys in (("old",w.POINTS),("new",NEW),("bias",BIAS),("inner",NINE),("A",{"smoke"})):
            subset=[e for e in group if e["bucket"] in keys and e["arm"]==("A" if setname=="A" else "B")]
            stats=dict(n=len(subset),planned=len(keys),passed=[e["bucket"] for e in subset if e["passed"]],
                       failed={e["bucket"]:e["failures"] for e in subset if not e["passed"]},
                       dynamics=sum("path" in e for e in subset))
            for field in ("max_feet_mm","min_clearance_mm","min_forecast_mm","peak_ratio","hold_s","max_slip_mm",
                          "max_drift_mm","localization_mm","max_hand_jump_rad","max_body_jump_rad","final_lift_mm"):
                vals=[e[field] for e in subset if e.get(field) is not None]
                worst=min if field.startswith("min_") or field=="hold_s" else max
                stats[field]=dict(n=len(vals),mean=np.mean(vals),p90=np.percentile(vals,90),worst=worst(vals)) if vals else {"n":0}
            groups[g+"_"+setname]=stats
    src,dst=[{e["bucket"] for e in eps if e["arm"]=="B" and e["domain"]==g and e["passed"]
              and e["bucket"] not in BIAS} for g in ENV]
    branch=("F" if any(not e["passed"] and e["bucket"]=="smoke" for e in eps) else "I" if missing
            else "C" if NINE-src else "D" if src-dst or NINE-dst else "S")
    return dict(branch=branch,planned=len(plan()),started=len(eps),missing=missing,groups=groups,
                retained=sorted(src&dst),lost=sorted(src-dst),gained=sorted(dst-src))


def execute(out):
    checks=static()
    config=dict(seed=SEED,points_mm=POINTS,advance_mm=10,mode="ZL",domain=ENV,period=80,step=.00025,
                bias_mm=BIAS,controller="3.1.6 pipe",old=list(w.POINTS),new=list(NEW),nine=sorted(NINE),
                input="ROS2 Humble synthetic CDR, P1 aligned to initial pelvis, single pair",
                force="single previous physics frame at 50 Hz",max_workers=8)
    w.freeze(out,CONTRACT,config,plan(),checks,[SCRIPTS/"whole50_env.sh",ROOT/"tests/table_lift/test_transfer50.py"])
    for g in ENV:
        (out/g).mkdir()
    start=time.monotonic()
    eps=[]
    stopped=set()
    def task(job):
        with (out/(job["key"]+".log")).open("x") as stream:
            subprocess.run([sys.executable,str(HERE),"worker",str(out),json.dumps(job)],check=True,
                           stdout=stream,stderr=subprocess.STDOUT,env=environment(job["domain"]),
                           timeout=max(.1,1800-(time.monotonic()-start)))
        e=b.load(out/(job["key"]+".json"))
        assert e["key"]==job["key"] and e["version"]==ENV[job["domain"]]
        return e
    with (out/"run.log").open("x") as log,ThreadPoolExecutor(8) as pool:
        for batch in [plan()[:2],plan()[2:4]]+[plan()[i:i+8] for i in range(4,len(plan()),8)]:
            tasks=[c for c in batch if c["domain"] not in stopped]
            if not tasks:
                continue
            print(now(),"starting",[c["key"] for c in tasks],file=log,flush=True)
            for e in pool.map(task,tasks):
                eps.append(e)
                if e["bucket"]=="smoke" and not e["passed"]:
                    stopped.add(e["domain"])
                print(now(),e["key"],e["failures"],e.get("peak_ratio"),file=log,flush=True)
                print(e["key"],e["failures"],e.get("max_feet_mm"),flush=True)
                save(out/"episodes.json",eps)
            save(out/"metrics.json",summary(eps))
        print(now(),"branch",summary(eps)["branch"],"elapsed",time.monotonic()-start,file=log)


def verify(out):
    man=hashes(out)
    assert man["planned"]==plan() and man["static"]["target_lib"]==audit.sha(TARGET_LIB)
    eps=b.load(out/"episodes.json")
    assert b.load(out/"metrics.json")==b.tl.normalized(summary(eps))
    assert all(e==b.load(out/(e["key"]+".json")) for e in eps)
    def task(e):
        assert e["version"]==ENV[e["domain"]] and e["seed"]==SEED and e["group"]=="ZL"
        assert e["bias_mm"]==list(BIAS.get(e["bucket"],(0.,0.)))
        return review_one(out,e,source_model,reference,POINTS)
    source_model,_=w.source()
    reference=b.trajectory(source_model)
    import multiprocessing as mp
    global _check
    _check=task
    with mp.get_context("fork").Pool(6) as pool:
        checks=dict(zip([e["key"] for e in eps],pool.map(check,eps)))
    if (out/"review.json").exists():
        assert b.load(out/"review.json")==b.tl.normalized(checks)
    else:
        save(out/"review.json",checks)
    print("review",len(checks),sum(v.get("frames",0) for v in checks.values()))


def check(e):
    return _check(e)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="serve":
        serve()
    elif mode=="target":
        print(json.dumps(signature(target())))
    elif mode=="static":
        static()
    elif mode=="worker":
        worker(Path(sys.argv[2]),json.loads(sys.argv[3]))
    elif mode=="execute":
        execute(Path(sys.argv[2]).resolve())
    elif mode=="verify":
        verify(Path(sys.argv[2]).resolve())
