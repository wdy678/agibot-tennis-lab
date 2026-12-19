"""Run TL02 once per new archive. Read-only validation via --verify."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import mujoco as mj
import numpy as np
from PIL import Image

import run as base
from criteria import Gate, Sensors, PARTS, FLAGS, PHASE, LIMIT, TRIPOD
from locate import CAMERA, capture, locate, camera_view
from retarget import GuidedServo, START, DURATION, KNOTS
from servo import ROOT, TL00, XYZ, STEP, SKIP, POSES, audit, initial, CONFIG

BASE = TL00.parent/"20261216-022507Z_EXP-20261216-TL01-R2_dynamics"
CONTRACT = ROOT/"docs/research_agent/contracts/EXP-20261216-TL02-visual-pick.md"
SEED = 1261602
POINTS = dict(smoke=(-5,12.5),left=(0,25),right=(0,-25),near=(-10,0),far=(10,0),
              near_left=(-10,25),near_right=(-10,-25),far_left=(10,25),far_right=(10,-25))
PLAN = [("smoke","A")]+[(p,"B") for p in POINTS]
MODEL = BASE/"frozen/model.mjb"


def scene():
    assert mj.__version__=="3.1.6"
    assert audit.sha(BASE/"manifest.json") in CONTRACT.read_text()
    previous = json.loads((BASE/"manifest.json").read_text())
    for p,h in previous["snapshot"].items():
        assert audit.sha(BASE/p)==h
    for p,h in previous["implementation"].items():
        assert audit.sha(ROOT/p)==h
    assert all(audit.sha(ROOT/p)==h for p,h in previous["inputs"].items())
    model=mj.MjModel.from_binary_path(str(MODEL))
    assert model.opt.timestep==STEP and model.neq==6 and model.nu==41
    assert all(model.eq_type==mj.mjtEq.mjEQ_JOINT)
    return model,previous["inputs"]


def evaluate_frame(row,shift):
    # Horizontal coordinates for R2 gate only. Robot/ball state is never changed.
    return dict(row,ball=row["ball"]-shift,palm=row["palm"]-shift)


def summarize(raw,bucket,arm,gate=None):
    # TL01's report assumed the nominal ball center, so shift both the palm and
    # ball by the same initial offset in this temporary report view.
    offset=raw["qpos"][0,54:57]-XYZ
    assert np.allclose(offset,np.r_[POINTS[bucket],0]*.001,atol=1e-12,rtol=0)
    assert np.array_equal(raw["ball"],raw["qpos"][:,54:57])
    assert np.array_equal(raw["qpos"][0,:54],POSES[0])
    view=evaluate_frame(raw,offset)
    view["qpos"]=raw["qpos"].copy()
    view["qpos"][:,54:57]-=offset
    result=base.summarize(view,bucket,arm,gate)
    result["seed"]=SEED
    result["wrist_offset_from_nominal_mm"]=result.pop("wrist_errors_mm")
    result["final_force_N"]=raw["force"][-1,TRIPOD]
    result["start_xy_mm"]=raw["ball"][0,:2]*1000
    result["fixed_center_error_mm"]=np.linalg.norm(offset)*1000
    if result["hold_start"] is not None and arm=="B":
        h=1000*(raw["ball"][result["hold_start"]:,2]-XYZ[2])
        result["hold_range_mm"]=[h.min(),h.max()]
    return result


def episode(m,sensor,renderer,bucket,arm,out,start,log):
    stem=bucket+"_"+arm
    log("start",stem)
    d=initial(m,"center")
    d.qpos[54:56]+=np.asarray(POINTS[bucket])*.001
    mj.mj_forward(m,d)
    offset=d.qpos[54:57]-XYZ
    rgb=capture(renderer,d)
    photo=out/(stem+"_rgb.png")
    Image.fromarray(rgb).save(photo)
    metadata=dict(bucket=bucket,arm=arm,seed=SEED,image=photo.name,image_sha=audit.sha(photo),
                  passed=False,failures=["V_detection"],steps=0)
    try:
        observation=locate(rgb)
    except ValueError as exc:
        metadata.update(reason=str(exc))
        return metadata
    metadata.update(observation=observation,
                    localization_mm=np.linalg.norm(observation["xy_m"]-d.qpos[54:56])*1000)
    log(stem,"observation",observation,"error_mm",metadata["localization_mm"])
    if metadata["localization_mm"]>.5:
        metadata["failures"]=["V_accuracy"]
        return metadata
    servo=GuidedServo(m,arm,observation)
    gate=Gate(arm)
    targets=np.array([d.xpos[sensor.wrist].copy(),servo.wrist])
    support,load=np.zeros(2),np.zeros(3)
    rows,contacts={},[]
    for i in range(LIMIT+1):
        if i%SKIP==0:
            mj.mj_forward(m,d)
            d.ctrl[:]=servo.control(d,i,gate.lift,support,load)
        mj.mj_forward(m,d)
        if (abs(d.time-i*STEP)>1e-8 or np.any(d.warning.number) or
            not all(np.isfinite(x).all() for x in (d.qpos,d.qvel,d.ctrl,d.qacc))):
            raise RuntimeError("time, warning or finite check")
        row,pairs=sensor.read(d)
        support,load=row["support"],row["force"][TRIPOD]
        stop=gate.check(i,evaluate_frame(row,offset))
        if i%200==0 and time.monotonic()-start>1800:
            gate.reasons.insert(0,"P_timeout")
            stop=True
        row.update(step=i,time=d.time,qpos=d.qpos,qvel=d.qvel,command=d.ctrl,
                   actuator=d.actuator_force,com=d.subtree_com[1],phase=gate.stage,
                   closure=servo.phi,demand=servo.demand,ncon=len(pairs),
                   commanded_center=servo.commanded_center)
        for k,x in row.items():
            if i==0:
                rows[k]=np.empty((LIMIT+1,)+np.shape(x),dtype=np.asarray(x).dtype)
            rows[k][i]=x
        contacts.extend((i,*c) for c in pairs)
        if i%4000==0 or stop:
            log(stem,i,PHASE[gate.stage],"clearance_mm",round(row["clearance"].min()*1000,4),
                "lift_mm",round((row["ball"][2]-.78)*1000,4),
                "load_N",load.round(4).tolist(),"stop",gate.reasons)
        if stop:
            break
        mj.mj_step(m,d)
    z={k:x[:i+1] for k,x in rows.items()}
    z["contacts"]=np.asarray(contacts,dtype=float).reshape(-1,13)
    z["wrist_goals"]=targets
    path=out/(stem+".npz")
    np.savez_compressed(path,**z)
    metadata.update(path=path.name,sha256=audit.sha(path))
    metadata.update(summarize(z,bucket,arm,gate))
    return metadata


def aggregate(eps):
    assert [(e["bucket"],e["arm"]) for e in eps]==PLAN[:len(eps)]
    failures=[(e["bucket"],e["failures"]) for e in eps if not e["passed"]]
    groups={}
    for group,subset in (("smoke_A",eps[:1]),("smoke_B",eps[1:2]),("screen_B",eps[2:]),
                         ("all_B",eps[1:])):
        scores=dict(n=len(subset),success=sum(e["passed"] for e in subset))
        for k in ("localization_mm","fixed_center_error_mm","min_clearance_mm","peak_lift_mm",
                  "hold_s","max_slip_mm","max_drift_mm","xy_max_mm","penetration_mm","post_off_loss_frames"):
            values=[e[k] for e in subset if e.get(k) is not None]
            scores[k]=dict(n=len(values))
            if values:
                scores[k].update(mean=np.mean(values),p90=np.percentile(values,90),
                                 minimum=min(values),maximum=max(values))
        groups[group]=scores
    branch=next((b for b in "PTWVGH" if any(r.startswith(b) for _,rs in failures for r in rs)),
                "S" if len(eps)==len(PLAN) and not failures else "pending")
    return dict(branch=branch,groups=groups,failures=failures,missing=PLAN[len(eps):])


def normalized(value):
    return json.loads(json.dumps(value,default=lambda x:x.tolist(),allow_nan=False))


def verify(out):
    manifest=json.loads((out/"manifest.json").read_text())
    for key,root in (("inputs",ROOT),("snapshot",out),("implementation",ROOT)):
        assert all(audit.sha(root/p)==h for p,h in manifest[key].items())
    data=json.loads((out/"episodes.json").read_text())
    for e in data:
        photo=out/e["image"]
        assert audit.sha(photo)==e["image_sha"]
        try:
            detected=locate(np.asarray(Image.open(photo)))
        except ValueError:
            assert e["failures"]==["V_detection"]
            continue
        assert normalized(detected)==e["observation"]
        if "path" not in e:
            assert e["failures"]==["V_accuracy"]
            continue
        path=out/e["path"]
        assert audit.sha(path)==e["sha256"]
        with np.load(path) as f:
            z=dict(f)
        error=1000*np.linalg.norm(detected["xy_m"]-z["ball"][0,:2])
        assert error==e["localization_mm"] and error<=.5
        assert np.allclose(z["commanded_center"][6000:,:2],detected["xy_m"],rtol=0,atol=1e-10)
        replay=normalized(summarize(z,e["bucket"],e["arm"]))
        for k,value in replay.items():
            assert value==e[k],k
        print("verified",e["path"],replay["frames"],e["failures"])
    assert normalized(aggregate(data))==json.loads((out/"metrics.json").read_text())
    print("branch",aggregate(data)["branch"])


def execute(out):
    m,sources=scene()
    np.random.seed(SEED)
    assert out.parent==TL00.parent and "TL02" in out.name
    out.mkdir(exist_ok=False)
    frozen=out/"frozen"
    frozen.mkdir()
    code=[base.SCRIPTS/(p+".py") for p in ("servo","criteria","run","locate","retarget","visual_run")]
    code+=[ROOT/"tests/table_lift/test_tl02.py",CONTRACT]
    for p in code+[MODEL]:
        shutil.copy2(p,frozen/p.name)
    base.save(frozen/"config.json",dict(seed=SEED,positions_mm=POINTS,camera=CAMERA,near_scale=.001,
              shift_start_s=START,shift_duration_s=DURATION,knots_m=KNOTS,
              inherited_parameters={k:v for k,v in CONFIG.items() if k not in ("seed","buckets_mm")}))
    base.save(out/"manifest.json",dict(run_id=out.name,contract=CONTRACT.stem,command=[sys.executable,*sys.argv],
        cwd=os.getcwd(),git_available=False,started_utc=base.now(),seed=SEED,planned=PLAN,
        max_wall_s=1800,python=sys.version,mujoco=mj.__version__,numpy=np.__version__,
        parts=PARTS,flags=FLAGS,phases=PHASE,inputs=sources,
        contacts="step geom1 geom2 distance_m point_xyz normal_xyz normal_force_N friction_1_N friction_2_N",
        snapshot={str(p.relative_to(out)):audit.sha(p) for p in frozen.iterdir()},
        implementation={str(p.relative_to(ROOT)):audit.sha(p) for p in code}))
    start=time.monotonic()
    with (out/"run.log").open("x") as f:
        def log(*items):
            print(base.now(),*items,file=f,flush=True)
            print(*items,flush=True)
        try:
            log("frozen manifest",audit.sha(out/"manifest.json"))
            sensor=Sensors(m)
            eps=[]
            with camera_view(m) as renderer:
                for bucket,arm in PLAN:
                    ep=episode(m,sensor,renderer,bucket,arm,out,start,log)
                    eps.append(ep)
                    base.save(out/"episodes.json",eps)
                    base.save(out/"metrics.json",aggregate(eps))
                    if not ep["passed"] and (bucket=="smoke" or
                            any(r[0] in "PTW" for r in ep["failures"]) or not eps[-2]["passed"]):
                        break
            log("finished",aggregate(eps)["branch"],"wall_s",time.monotonic()-start)
        except BaseException:
            traceback.print_exc(file=f)
            raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute",type=Path)
    mode.add_argument("--verify",type=Path)
    args=parser.parse_args()
    if args.execute:
        execute(args.execute.resolve())
    else:
        verify(args.verify.resolve())

