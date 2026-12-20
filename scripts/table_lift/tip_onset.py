"""TL17. First contact in an isolated native physics scene, no robot commands."""
import os
from pathlib import Path
import subprocess
import sys
import time

import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree

from hand_bundle_check import inspect_hand
from inside_probe import FINGERS, pp, r, fit
from servo import POSES, STEP, XYZ, audit
from receiver_screen import PRELOAD

MODES = ("S_ball", "P_ball", "S_mesh", "S_cooked", "P_mesh")
TIPS = dict(zip(("thumb","index","ring"), FINGERS))
TARGET = r.PREV.parent / "20261220-095239Z_EXP-20261220-TL16_points"
THRESHOLD = 1e-5
TOL_MM = .020
STEPS = 400
SPEED = .020
RADIUS = .020
STANDOFF = .0008
read = r.w.b.load
normal = r.w.b.tl.normalized


def install():
    r.HERE = Path(__file__).resolve()
    r.CONTRACT = r.ROOT / "docs/research_agent/contracts/EXP-20261220-TL17-onset.md"
    r.PARENTS = [r.sc.BASE,r.PREV,PRELOAD,TARGET]
    r.TESTS = ["test_tip_onset.py"]
    r.SEED = r.sc.SEED
    r.POINTS = {}


def jobs():
    return [dict(key=f"{digit}_{mode}", digit=digit, mode=mode)
            for digit in TIPS for mode in MODES]


def scene_data(m, digit):
    g = TIPS[digit]
    d = mj.MjData(m)
    d.qpos[:54] = POSES[200]
    d.qpos[54:57] = XYZ
    mj.mj_forward(m, d)
    x = d.geom_xmat[g].reshape(3,3).T @ (XYZ-d.geom_xpos[g])
    vertices = audit.mesh(m, g)
    shape, _ = pp.shape(m, g)
    cooked = np.array(shape.vertices * shape.scale, float)
    p = audit.point_to_hull(vertices, x)
    n = (x-p)/np.linalg.norm(x-p)
    tangent = p + RADIUS*n
    old = next(e for e in read(PRELOAD/"episodes.json") if e["key"] == "P_pad2-p17_ideal_smoke_B")
    pad = np.array(old["initial"]["pads"][str(g)]["local_mm"])*.001
    return dict(mesh=vertices, cooked=cooked, pad=pad, tangent=tangent, axis=n,
                start=tangent+n*STANDOFF, velocity=-n*SPEED)


def error(v, w):
    return float(max(cKDTree(a).query(b)[0].max() for a,b in [(v,w),(w,v)]))


def vector(x):
    return " ".join(map(str, x))


def mj_scene(m, g, a, mode):
    def material(k):
        return " ".join(f'{x}="{vector(getattr(m, "geom_"+x)[k])}"'
                        for x in ("friction","solref","solimp"))
    if mode == "S_ball":
        asset = ""
        tip = f'type="sphere" size=".002" pos="{vector(a["pad"])}"'
    else:
        vertices = a["cooked" if mode=="S_cooked" else "mesh"]
        asset = f'<asset><mesh name="tip" vertex="{vector(vertices.ravel())}"/></asset>'
        tip = 'type="mesh" mesh="tip"'
    xml = f"""<mujoco><option gravity="0 0 0" timestep="{STEP}" integrator="implicitfast"/>
    {asset}<worldbody><geom {tip} {material(g)}/>
    <body pos="{vector(a['start'])}"><freejoint/>
    <geom type="sphere" size=".020" mass=".0027" {material(142)}/></body></worldbody></mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    data.qvel[:3] = a["velocity"]
    mj.mj_forward(model,data)
    np.testing.assert_allclose(model.body_inertia[1],m.body_inertia[67],rtol=1e-6)
    assert model.opt.solver == m.opt.solver and model.opt.cone == m.opt.cone
    if mode != "S_ball":
        points = model.mesh_vert.astype(float)@data.geom_xmat[0].reshape(3,3).T + data.geom_xpos[0]
        geom_error = error(points, vertices)
    else:
        geom_error = np.linalg.norm(data.geom_xpos[0]-a["pad"])
    def advance():
        x,v = data.qpos[:3].copy(),data.qvel[:3].copy()
        mj.mj_step(model,data)
        assert not np.any(data.warning.number)
        force = 0.
        wrench = np.zeros(6)
        for i in range(data.ncon):
            mj.mj_contactForce(model,data,i,wrench)
            force += max(0.,wrench[0])
        return x,v,data.qvel[:3].copy(),force
    return geom_error, advance


def px_scene(m, g, a, mode):
    px, sp = pp.px, pp.sp
    cfg = px.get_scene_config()
    cfg.gravity = np.zeros(3)
    cfg.enable_tgs = cfg.enable_enhanced_determinism = cfg.enable_pcm = True
    px.set_scene_config(cfg)
    system = px.PhysxCpuSystem()
    scene = sp.Scene([system])
    scene.set_timestep(STEP)
    static, ball = px.PhysxRigidStaticComponent(), px.PhysxRigidDynamicComponent()
    if mode == "P_ball":
        tip = px.PhysxCollisionShapeSphere(.002,px.PhysxMaterial(1.5,1.5,0.))
        tip.local_pose = pp.P(a["pad"])
        tip.contact_offset,tip.rest_offset = .00005,0.
        geom_error = np.linalg.norm(tip.local_pose.p-a["pad"])
    else:
        tip, _ = pp.shape(m,g)
        geom_error = error(np.array(tip.vertices*tip.scale,float),a["cooked"])
    sphere, _ = pp.shape(m,142)
    tip.set_collision_groups([1,6,0,0])
    sphere.set_collision_groups([2,5,0,0])
    static.attach(tip)
    ball.attach(sphere)
    ball.mass = m.body_mass[67]
    ball.cmass_local_pose = pp.P()
    ball.inertia = m.body_inertia[67]
    ball.linear_damping = ball.angular_damping = 0.
    for body, pos in [(static,np.zeros(3)),(ball,a["start"])]:
        entity = sp.Entity()
        entity.add_component(body)
        entity.pose = pp.P(pos)
        scene.add_entity(entity)
    ball.solver_position_iterations,ball.solver_velocity_iterations = 32,8
    ball.linear_velocity = a["velocity"]
    np.testing.assert_allclose(ball.inertia,m.body_inertia[67],rtol=1e-6)
    def advance():
        x, v = np.array(ball.entity_pose.p,float), np.array(ball.linear_velocity,float)
        scene.step()
        force = sum(abs(float(pt.impulse@pt.normal))/STEP
                    for contact in system.get_contacts() for pt in contact.points)
        return x,v,np.array(ball.linear_velocity,float),force
    return geom_error, advance


def build(m,j):
    a = scene_data(m,j["digit"])
    factory = mj_scene if j["mode"][0]=="S" else px_scene
    delta, advance = factory(m,TIPS[j["digit"]],a,j["mode"])
    assert delta <= 1e-6
    return a,delta,advance


def summarize(j, z):
    x,v,u,f = (z[k] for k in ("x","v","u","force"))
    assert np.isfinite(np.column_stack((x,v,u,f))).all()
    assert 0 < len(x) <= STEPS and np.all(f[:-1]<=THRESHOLD)
    assert len(x)==STEPS or f[-1]>THRESHOLD
    np.testing.assert_allclose(x[0],z["start"],atol=1e-7)
    np.testing.assert_allclose(v[0],z["velocity"],atol=1e-7)
    np.testing.assert_array_equal(v[1:],u[:-1])
    depth = float(1000*((z["tangent"]-x[-1])@z["axis"]))
    observed = bool(f[-1]>THRESHOLD)
    return dict(**j, steps=len(f), observed=observed, depth_mm=depth if observed else None,
                end_depth_mm=depth, force_N=float(f[-1]), normal_speed_before=float(-v[-1]@z["axis"]),
                delta_v_m_s=float(np.linalg.norm(u[-1]-v[-1])), geom_error_mm=float(z["geom_error_m"]*1000))


def worker(out,j):
    np.random.seed(r.SEED)
    m,_=r.w.source()
    a,delta,advance=build(m,j)
    steps=[]
    for _ in range(STEPS):
        step=advance()
        steps.append(step)
        if step[3]>THRESHOLD:
            break
    z=dict(zip(("x","v","u","force"),map(np.array,zip(*steps))))
    z.update(a,geom_error_m=delta)
    e=summarize(j,z)
    path=out/(j["key"]+".npz")
    with path.open("xb") as stream:
        np.savez(stream,**z)
    r.save(out/(j["key"]+".json"),dict(**e,sha256=audit.sha(path),path=path.name))


def stats(rows):
    by={x["key"]:x["depth_mm"] for x in rows}
    diffs={}
    for digit in TIPS:
        def gap(b,a):
            x,y = [by.get(digit+"_"+k) for k in (b,a)]
            return None if x is None or y is None else x-y
        diffs[digit] = dict(ball_mm=gap("P_ball","S_ball"), cooking_mm=gap("S_cooked","S_mesh"),
                            residual_mm=gap("P_mesh","S_cooked"), total_mm=gap("P_mesh","S_mesh"))
    valid = len(rows)==len(jobs()) and all(e["ball_mm"] is not None and
             abs(e["ball_mm"])<=TOL_MM for e in diffs.values())
    supported = all(x["observed"] for x in rows) and all(
        e["residual_mm"] is not None and abs(e["residual_mm"])<=TOL_MM for e in diffs.values())
    return dict(branch=("S" if supported else "F") if valid else "incomplete",
                launched=len(rows),planned=len(jobs()),differences=diffs,
                missing=[j["key"] for j in jobs()[len(rows):]])


def check_bundle():
    m,_=r.w.source()
    hand=inspect_hand(m,os.environ.get("A3ZIP",audit.BUNDLE))
    count=0
    for ep in read(TARGET/"episodes.json"):
        assert audit.sha(TARGET/ep["path"])==ep["sha256"]
        with np.load(TARGET/ep["path"]) as z:
            tx=z["tx"]
            bundle=tx[:,hand["model_to_file_indices"]]
            np.testing.assert_array_equal(bundle[:,hand["file_to_model_indices"]],tx)
            np.testing.assert_array_equal(bundle[:,12:22],tx[:,31:])
            count+=len(tx)
    hand.update(roundtrip_packets=count,source_sha=audit.sha(TARGET/"episodes.json"))
    return hand


def static():
    checks = r.baseline()
    hand = check_bundle()
    assert hand["archive_sha256"] in r.CONTRACT.read_text()
    assert audit.sha(PRELOAD/"episodes.json") in r.CONTRACT.read_text()
    m,_=r.w.source()
    assert m.geom("pingpong_ball").id==142 and m.geom_size[142,0]==RADIUS
    checks.update(hand=hand,probe=dict(speed_m_s=SPEED,steps=STEPS,threshold_N=THRESHOLD,
                  resolution_mm=SPEED*STEP*1000, tolerance_mm=TOL_MM,gravity=0.,frame="tip local"))
    checks["geometry_m"]={j["key"]:build(m,j)[1] for j in jobs()}
    return checks


def execute(out):
    checks=static()
    plan=jobs()
    r.freeze(out,[plan[:2],plan[2:]],checks)
    r.save(out/"hand_bundle.json",checks["hand"])
    start=time.monotonic()
    rows=[]
    with (out/"run.log").open("x") as log:
        for j in plan:
            print(r.now(),"start",j["key"],file=log,flush=True)
            subprocess.run([sys.executable,str(r.HERE),"worker",str(out),j["key"]],check=True,
                           stdout=log,stderr=subprocess.STDOUT,timeout=max(1,600-time.monotonic()+start))
            e=read(out/(j["key"]+".json"))
            rows.append(e)
            r.save(out/"episodes.json",rows)
            score=stats(rows)
            r.save(out/"metrics.json",score)
            print(r.now(),e,file=log,flush=True)
            if len(rows)==2:
                smoke=score["differences"]["thumb"]["ball_mm"]
                if smoke is None or abs(smoke)>TOL_MM:
                    break
        print(r.now(),"end",len(rows),file=log)
    print(score)


def verify(out):
    man=read(out/"manifest.json")
    assert audit.sha(out/"frozen/config.json")==man["config_sha"]
    assert read(out/"frozen/config.json")==man["config"]
    assert man["config"]["checks"]["hand"]==read(out/"hand_bundle.json")==normal(check_bundle())
    for field in ("inputs","implementation"):
        for key,sha in man[field].items():
            assert audit.sha(r.ROOT/key)==sha
            if field=="implementation":
                assert audit.sha(out/"frozen"/key)==sha
    rows=read(out/"episodes.json")
    assert stats(rows)==read(out/"metrics.json")
    assert man["config"]["batches"]==[jobs()[:2],jobs()[2:]]
    assert len(rows) in (2,len(jobs()))
    m,_=r.w.source()
    for j,e in zip(jobs(),rows):
        assert e==read(out/(j["key"]+".json"))
        path=out/e["path"]
        assert audit.sha(path)==e["sha256"]
        with np.load(path) as z:
            for key,value in scene_data(m,j["digit"]).items():
                np.testing.assert_array_equal(z[key],value)
            assert all(e[k]==value for k,value in summarize(j,z).items())
            n=e["steps"]
            expected=z["start"] + z["velocity"]*STEP*np.arange(n)[:,None]
            assert np.max(abs(expected-z["x"])) < 2e-6
            impulse=np.linalg.norm((z["u"]-z["v"])*.0027,axis=1)
            assert np.all(impulse+1e-9>=z["force"]*STEP)
            assert np.all(impulse<=z["force"]*STEP*1.81+1e-9)
            if e["observed"]:
                assert e["delta_v_m_s"]>0.
    review=dict(episodes_sha=audit.sha(out/"episodes.json"),frames=sum(e["steps"] for e in rows),
                records=len(rows),hand_sha=audit.sha(out/"hand_bundle.json"),verified_momentum=True)
    if not (out/"review.json").exists():
        r.save(out/"review.json",review)
    assert read(out/"review.json")==review
    print(review)


if __name__=="__main__":
    install()
    mode=sys.argv[1]
    if mode=="static":
        checks=static()
        print("max shape error m",max(checks["geometry_m"].values()),"packets",checks["hand"]["roundtrip_packets"])
    elif mode=="execute":
        execute(Path(sys.argv[2]).resolve())
    elif mode=="worker":
        worker(Path(sys.argv[2]),next(j for j in jobs() if j["key"]==sys.argv[3]))
    elif mode=="verify":
        verify(Path(sys.argv[2]).resolve())
