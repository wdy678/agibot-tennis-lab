"""TL18. Keep the external hull constant while varying three PhysX factors."""
from pathlib import Path
import sys

import numpy as np

import tip_onset as t
from tip_onset import pp, r, audit, STEP, read

TL17 = r.PREV.parent / "20261220-124158Z_EXP-20261220-TL17_onset"
CASES = {f"L{length}K{cook}P{int(pcm)}": (length, cook, pcm)
         for length in (1, 10) for pcm in (True, False) for cook in (1000, 10)}
REFERENCE = next(iter(CASES))
BASE_PX = t.px_scene
BASE_STATIC = t.static


def jobs():
    return [dict(key=f"{digit}_{mode}", digit=digit, mode=mode)
            for digit in t.TIPS for mode in ("S_ball", "P_ball", "S_cooked", *CASES)]


def hull(vertices, length, cook, mu):
    tip = pp.px.PhysxCollisionShapeConvexMesh(
        vertices*cook, np.full(3,length/cook,np.float32), pp.px.PhysxMaterial(mu,mu,0.))
    tip.contact_offset,tip.rest_offset = .00005*length,0.
    return tip


def px_scene(m,g,a,mode):
    if mode not in CASES:
        return BASE_PX(m,g,a,mode)
    length,cook,pcm = CASES[mode]
    px,sp = pp.px,pp.sp
    cfg = px.get_scene_config()
    cfg.gravity = np.zeros(3)
    cfg.enable_tgs = cfg.enable_enhanced_determinism = True
    cfg.enable_pcm = pcm
    px.set_scene_config(cfg)
    assert px.get_scene_config().enable_pcm == pcm
    system = px.PhysxCpuSystem()
    scene = sp.Scene([system])
    scene.set_timestep(STEP)
    static,ball = px.PhysxRigidStaticComponent(),px.PhysxRigidDynamicComponent()
    tip = hull(a["mesh"],length,cook,float(m.geom_friction[g,0]))
    verts = np.array(tip.vertices*tip.scale,float)/length
    assert len(verts)==len(a["cooked"])==129
    geom_error = t.error(verts,a["cooked"])
    a.update(effective_m=verts, factors=np.array([length,cook,int(pcm)]))
    mu = float(m.geom_friction[142,0])
    sphere = px.PhysxCollisionShapeSphere(t.RADIUS*length,px.PhysxMaterial(mu,mu,0.))
    sphere.contact_offset,sphere.rest_offset = .00005*length,0.
    tip.set_collision_groups([1,6,0,0])
    sphere.set_collision_groups([2,5,0,0])
    static.attach(tip)
    ball.attach(sphere)
    ball.mass = m.body_mass[67]
    ball.cmass_local_pose = pp.P()
    ball.inertia = m.body_inertia[67]*length**2
    ball.linear_damping = ball.angular_damping = 0.
    for body,pos in [(static,np.zeros(3)),(ball,a["start"])]:
        entity = sp.Entity()
        entity.add_component(body)
        entity.pose = pp.P(pos*length)
        scene.add_entity(entity)
    ball.solver_position_iterations,ball.solver_velocity_iterations = 32,8
    ball.linear_velocity = a["velocity"]*length
    np.testing.assert_allclose(ball.inertia/length**2,m.body_inertia[67],rtol=1e-6)
    def advance():
        x,v = np.array(ball.entity_pose.p,float)/length,np.array(ball.linear_velocity,float)/length
        scene.step()
        force = sum(abs(float(pt.impulse @ pt.normal))/(STEP*length)
                    for contact in system.get_contacts() for pt in contact.points)
        return x,v,np.array(ball.linear_velocity,float)/length,force
    return geom_error,advance


def stats(rows):
    old = {e["key"]:e["depth_mm"] for e in read(TL17/"episodes.json")}
    by = {x["key"]:x["depth_mm"] for x in rows}
    diffs = {}
    for digit in t.TIPS:
        prefix = digit+"_"
        def gap(b,a):
            return None if a is None or b is None else b-a
        ref = by.get(prefix+"S_cooked")
        diffs[digit] = dict(ball_mm=gap(by.get(prefix+"P_ball"),by.get(prefix+"S_ball")),
                            control_mm=gap(by.get(prefix+REFERENCE),old[prefix+"P_mesh"]),
                            mj_control_mm=gap(ref,old[prefix+"S_cooked"]),
                            residual_mm={mode:gap(by.get(prefix+mode),ref) for mode in CASES})
    def ok(value):
        return value is not None and abs(value)<=t.TOL_MM
    valid = len(rows)==len(jobs()) and all(ok(v[k]) for v in diffs.values()
                        for k in ("ball_mm","control_mm","mj_control_mm"))
    selected = [k for k in CASES if valid and all(ok(v["residual_mm"][k]) for v in diffs.values())]
    return dict(branch=("S" if selected else "F") if valid else "incomplete",
                launched=len(rows),planned=len(jobs()),differences=diffs,eligible=selected,
                selected=next(iter(selected),None),missing=[j["key"] for j in jobs()[len(rows):]])


def static():
    assert audit.sha(TL17/"episodes.json") in r.CONTRACT.read_text()
    checked = read(TL17/"review.json")
    assert checked["episodes_sha"]==audit.sha(TL17/"episodes.json")
    for e in read(TL17/"episodes.json"):
        assert audit.sha(TL17/e["path"])==e["sha256"]
    out = BASE_STATIC()
    out.update(factors=CASES)
    return out


def install():
    t.install()
    r.HERE = Path(__file__).resolve()
    r.CONTRACT = r.ROOT / "docs/research_agent/contracts/EXP-20261220-TL18-scaled.md"
    r.PARENTS.append(TL17)
    r.TESTS.append("test_scale_onset.py")
    t.jobs,t.stats,t.px_scene,t.static = jobs,stats,px_scene,static


def verify(out):
    for e in read(out/"episodes.json"):
        if e["mode"] in CASES:
            with np.load(out/e["path"]) as z:
                np.testing.assert_array_equal(z["factors"],CASES[e["mode"]])
                delta = t.error(z["effective_m"],z["cooked"])
                assert delta<=1e-6 and 1000*delta==e["geom_error_mm"]
    t.verify(out)


if __name__=="__main__":
    install()
    mode=sys.argv[1]
    if mode=="static":
        print(max(static()["geometry_m"].values()))
    elif mode=="execute":
        t.execute(Path(sys.argv[2]).resolve())
    elif mode=="worker":
        t.worker(Path(sys.argv[2]),next(j for j in jobs() if j["key"]==sys.argv[3]))
    elif mode=="verify":
        verify(Path(sys.argv[2]).resolve())
