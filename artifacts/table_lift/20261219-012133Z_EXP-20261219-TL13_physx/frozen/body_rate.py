"""TL06. Rate limit only the 31 body setpoints. No hardware transport."""
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import sys
import time
import traceback
import mujoco as mj
import numpy as np
from PIL import Image

from packet_run import PacketServo, trajectory, DESIGN, SEED, baseline, static, rr, tl
from servo import SKIP, STEP, ROOT, TL00, XYZ, audit
from reach import PREFIX, standing
from run import now, save, SCRIPTS, SENSE

BASE = TL00.parent / "20261216-172946Z_EXP-20261217-TL05_packet"
CONTRACT = ROOT / "docs/research_agent/contracts/EXP-20261217-TL06-body-50hz.md"
ORDER = ROOT / "config/joint_order_agibot_a3.yaml"
BODY = 31
PERIOD = 80
BUDGET = 1800


@dataclass(frozen=True)
class Case:
    group: str
    bucket: str
    arm: str
    advance_mm: int = 0

    @property
    def key(self):
        return f"{self.group}_{self.bucket}_{self.arm}"


def design():
    return [Case(g, k, a) for k in DESIGN for a in ("AB" if k == "smoke" else "B")
            for g in ("C500", "D50")]


def load(p):
    return json.loads(p.read_text())


def model():
    assert audit.sha(BASE / "manifest.json") == "63da8d7e29e8ff91a7f13f13497b10f0298a1fe3daffe5852ceba92401c2fc2b"
    man = load(BASE / "manifest.json")
    for key, root in (("snapshot", BASE), ("implementation", ROOT), ("inputs", ROOT)):
        assert all(audit.sha(root / p) == h for p, h in man[key].items()), key
    m, _ = baseline()
    names = [m.joint(int(j)).name for j in m.actuator_trnid[:, 0]]
    assert names[:BODY] == [s.split()[1] for s in ORDER.read_text().splitlines()
                            if s.strip().startswith("- ")]
    assert len(set(names)) == 41 and all(n.startswith("L_") for n in names[BODY:])
    assert m.opt.timestep == STEP == .00025 and SKIP == 8 and PERIOD * STEP == .02
    assert np.all(m.actuator_gear[:, 0] == 1) and np.all(m.jnt_actfrclimited[m.actuator_trnid[:, 0]])
    limits = m.jnt_actfrcrange[m.actuator_trnid[:, 0]]
    assert np.all(limits[:, 1] > 0) and np.array_equal(-limits[:, 0], limits[:, 1])
    return m, names


class Transport:
    def __init__(self, group):
        self.every = {"C500": 8, "D50": 80}[group]
        self.next = 0
        self.last = np.empty(41)

    def apply(self, step, cmd):
        if step != self.next or cmd.shape != (41,) or not np.isfinite(cmd).all():
            raise ValueError("invalid clock or command")
        self.next += SKIP
        mask = np.ones(41, dtype=bool)
        mask[:BODY] = step % self.every == 0
        self.last[mask] = cmd[mask]
        return self.last.copy(), mask


def controller(m, case, obs, tr):
    local = dict(obs, xy_m=np.asarray(obs["xy_m"]) - [case.advance_mm * .001, 0.])
    return PacketServo(m, case.arm, local, tr)


def packet(s, case, i, q, v, support, pressures):
    local = q[:54].copy()
    local[0] -= .001 * case.advance_mm
    return s.command(i, local, v[:53], support, pressures)


def setup(m, case, tr, offset):
    d = standing(m, tr)
    d.qpos[0] += case.advance_mm * .001
    d.qpos[54:56] += np.asarray(offset) * .001
    mj.mj_forward(m, d)
    return d


def check_step(gate, i, row, shift, actuator, limit):
    stop = gate.check(i, tl.evaluate_frame(row, shift))
    if np.any(np.abs(actuator) > limit):
        gate.current.reasons.append("E_effort")
        gate.current.passed = False
        stop = True
    return stop


def describe(m, e, z, gate):
    e.update(rr.stats(z, e["bucket"], e["arm"], gate))
    lim = m.jnt_actfrcrange[m.actuator_trnid[:, 0], 1]
    ratio = np.abs(z["actuator"]) / lim
    tick, idx = np.unravel_index(np.argmax(ratio), ratio.shape)
    j = np.max(abs(np.diff(z["command"][:, :BODY], axis=0)), initial=0.)
    lift = e["lift_start"]
    writes = np.flatnonzero(z["mask"][:, 0]) * SKIP
    after = writes[writes > lift] if lift is not None else []
    first = int(after[0]) if len(after) else None
    e.update(peak_ratio=ratio[tick, idx], peak_step=tick, peak_joint=m.joint(int(m.actuator_trnid[idx,0])).name,
             requested=z["actuator"][tick, idx], limit=lim[idx], max_jump_rad=j,
             min_forecast_mm=z["forecast"].min()*1000, max_feet_mm=max(e["foot_max_mm"]),
             first_body_write_after_trigger=first,
             body_delay_ms=None if first is None else (first-lift)*.25,
             min_hold_mm=None if "hold_range_mm" not in e else e["hold_range_mm"][0],
             max_hold_mm=None if "hold_range_mm" not in e else e["hold_range_mm"][1])
    return e


def episode(m, tr, sensor, cam, case, points, out, start, log, transport=Transport, make=controller):
    name = case.key
    log("start", name)
    d = setup(m, case, tr, points[case.bucket])
    shift = d.qpos[54:57].copy() - XYZ
    rgb = tl.capture(cam, d)
    photo = out / (name + "_rgb.png")
    Image.fromarray(rgb).save(photo)
    e = dict(vars(case), seed=rr.SEED, key=name, image=photo.name, image_sha=audit.sha(photo),
             passed=False, failures=["V_detection"], steps=0)
    try:
        obs = tl.locate(rgb)
    except ValueError as exc:
        return dict(e, reason=str(exc))
    e.update(observation=obs, localization_mm=np.linalg.norm(obs["xy_m"]-d.qpos[54:56])*1000)
    if e["localization_mm"] > .5:
        return dict(e, failures=["V_accuracy"])
    try:
        s = make(m, case, obs, tr)
    except (AssertionError, np.linalg.LinAlgError) as exc:
        return dict(e, failures=["K_ik"], reason=type(exc).__name__)
    wire = transport(case.group)
    gate = rr.Sequence(case.arm)
    goals = np.array([d.xpos[sensor.wrist].copy(), s.wrist])
    limit = m.jnt_actfrcrange[m.actuator_trnid[:, 0], 1]
    n = rr.LIMIT + PREFIX + 1
    rows, contacts, candidates, masks = {}, [], [], []
    support = np.zeros(2)
    for i in range(n):
        if i % SKIP == 0:
            mj.mj_forward(m, d)
            f = rows["force"][i-SKIP:i, tl.TRIPOD] if i else np.empty((0,3))
            cmd = packet(s, case, i, d.qpos, d.qvel, support, f)
            assert s.lift == gate.pick.lift
            target, mask = wire.apply(i, cmd)
            d.ctrl[mask] = target[mask]
            assert np.array_equal(d.ctrl, target)
            candidates.append(cmd)
            masks.append(mask)
        mj.mj_forward(m, d)
        row, pairs = sensor.read(d)
        support = row["support"]
        stop = check_step(gate, i, row, shift, d.actuator_force, limit)
        if (abs(d.time-i*STEP)>1e-8 or np.any(d.warning.number) or not
                all(np.isfinite(x).all() for x in (d.qpos, d.qvel, d.ctrl, d.qacc))):
            gate.current.reasons.append("P_numeric")
            stop = True
        if i % 200 == 0 and time.monotonic()-start > BUDGET:
            gate.current.reasons.append("P_timeout")
            stop = True
        row.update(step=i, time=d.time, qpos=d.qpos, qvel=d.qvel, command=d.ctrl,
                   actuator=d.actuator_force, com=d.subtree_com[1], phase=gate.stage,
                   closure=s.phi, demand=s.demand, ncon=len(pairs), commanded_center=s.commanded_center)
        for k, x in row.items():
            if i == 0:
                rows[k] = np.empty((n,)+np.shape(x), dtype=np.asarray(x).dtype)
            rows[k][i] = x
        contacts.extend((i,*c) for c in pairs)
        if stop:
            break
        mj.mj_step(m,d)
    z = {k:x[:i+1] for k,x in rows.items()}
    z.update(contacts=np.asarray(contacts,dtype=float).reshape(-1,13), wrist_goals=goals,
             candidate=np.asarray(candidates), mask=np.asarray(masks))
    path = out / (name+".npz")
    assert not path.exists()
    np.savez_compressed(path, **z)
    e.update(path=path.name, sha256=audit.sha(path))
    return describe(m, e, z, gate)


def reconstruct(cmd, mask, n, period):
    count = (n+SKIP-1)//SKIP
    assert cmd.shape == mask.shape == (count,41)
    ticks = np.arange(count)*SKIP
    assert np.array_equal(mask[:, :BODY], np.tile((ticks % period == 0)[:,None], (1,BODY)))
    assert mask[:, BODY:].all()
    applied = cmd[np.arange(n)//SKIP].copy()
    applied[:, :BODY] = cmd[(np.arange(n)//period)*(period//SKIP), :BODY]
    return applied


def verify(m, tr, out, e, period, make=controller):
    assert audit.sha(out/e["image"]) == e["image_sha"]
    case = Case(**{k:e[k] for k in Case.__annotations__})
    if "path" not in e:
        assert not e["passed"]
        return {"precheck":e["failures"]}
    assert audit.sha(out/e["path"]) == e["sha256"]
    obs = tl.locate(np.asarray(Image.open(out/e["image"])))
    assert obs == e["observation"]
    with np.load(out/e["path"]) as f:
        z = dict(f)
    n = len(z["step"])
    shift = z["ball"][0]-XYZ
    gate = rr.Sequence(case.arm)
    limit = m.jnt_actfrcrange[m.actuator_trnid[:, 0], 1]
    for i in range(n):
        stop = check_step(gate,i,{k:z[k][i] for k in SENSE},shift,z["actuator"][i],limit)
        assert stop == (i == n-1) and gate.stage == z["phase"][i]
    replay = describe(m, dict(bucket=case.bucket,arm=case.arm), z, gate)
    assert all(np.array_equal(e[k],v) for k,v in replay.items()), case.key
    s = make(m,case,obs,tr)
    cmd = []
    for i in range(0,n,SKIP):
        foot = z["support"][i-1] if i else np.zeros(2)
        cmd.append(packet(s,case,i,z["qpos"][i],z["qvel"][i],foot,z["force"][max(0,i-SKIP):i,tl.TRIPOD]))
    cmd = np.asarray(cmd)
    u = reconstruct(cmd,z["mask"],n,period)
    err = float(np.max(abs(cmd-z["candidate"])))
    actual = float(np.max(abs(u-z["command"])))
    # An episode can terminate before the next packet observes the trigger.
    known = gate.pick.lift if e["lift_start"] is not None and e["lift_start"]<len(cmd)*SKIP-SKIP else None
    assert max(err,actual) <= 1e-9 and s.lift == known
    return dict(ticks=len(cmd), frames=n, max_candidate_error_rad=err, max_target_error_rad=actual,
                mask_ok=True, trigger_ok=True, gate_ok=True)


def summarize(eps, plan, branch):
    assert [e["key"] for e in eps] == [c.key for c in plan[:len(eps)]]
    result = dict(branch=branch, started=len(eps), missing=[c.key for c in plan[len(eps):]], groups={})
    for g in dict.fromkeys(c.group for c in plan):
        for a in "AB":
            sub = [e for e in eps if e["group"]==g and e["arm"]==a]
            stats = dict(planned=sum(c.group==g and c.arm==a for c in plan),
                         started=len(sub), passed=sum(e["passed"] for e in sub),
                         failures={e["key"]:e["failures"] for e in sub if not e["passed"]})
            for k in ("max_jump_rad","peak_ratio","max_feet_mm","min_clearance_mm","min_forecast_mm",
                      "hold_s","min_hold_mm","max_hold_mm","max_slip_mm","max_drift_mm","localization_mm"):
                v = [e[k] for e in sub if e.get(k) is not None]
                stats[k] = dict(n=len(v), mean=np.mean(v), p90=np.percentile(v,90), low=min(v), high=max(v),
                                worst=min(v) if k.startswith("min_") or k=="hold_s" else max(v)) if v else dict(n=0)
            result["groups"][g+"_"+a] = stats
    return result


def freeze(out, contract, plan, names, checks, extras, cfg):
    assert "status: Approved" in contract.read_text()
    assert out.parent==TL00.parent
    out.mkdir(exist_ok=False)
    frozen = out/"frozen"
    frozen.mkdir()
    ref = load(BASE/"manifest.json")
    paths = [ROOT/p for p in ref["implementation"]] + [contract,ORDER,Path(__file__).resolve(),*extras]
    for p in paths+[BASE/"frozen/model.mjb"]:
        shutil.copy2(p, frozen/p.name)
    settings = load(BASE/"frozen/config.json")
    settings.update(cfg)
    save(frozen/"config.json",settings)
    save(out/"manifest.json",dict(run_id=out.name, contract=contract.stem, git_available=False,
         command=[sys.executable,*sys.argv], cwd=str(Path.cwd()), started_utc=now(), max_wall_s=BUDGET,
         python=sys.version, mujoco=mj.__version__, numpy=np.__version__, seed=settings["seed"],
         actuation_order=names, planned=[vars(c) for c in plan], preflight=checks, flags=tl.FLAGS,
         phases=rr.PHASES, parts=tl.PARTS, contacts=ref["contacts"],
         inputs=dict(ref["inputs"],**{str((BASE/"manifest.json").relative_to(ROOT)):audit.sha(BASE/"manifest.json")}),
         implementation={str(p.relative_to(ROOT)):audit.sha(p) for p in paths},
         snapshot={str(p.relative_to(out)):audit.sha(p) for p in frozen.iterdir()}))


def main():
    m,names = model()
    rr.SEED,rr.wide.POINTS = SEED,DESIGN
    np.random.seed(SEED)
    checks = static(m)
    assert np.allclose(checks["initial"],load(BASE/"manifest.json")["preflight"]["initial"])
    print("preflight OK",checks["errors_mm"],flush=True)
    if sys.argv[1]=="static":
        return
    assert sys.argv[1]=="execute"
    out,plan = Path(sys.argv[2]).resolve(),design()
    freeze(out,CONTRACT,plan,names,checks,[ROOT/"tests/table_lift/test_body_rate.py"],
           dict(period_steps={"C500":8,"D50":80},hand_period_steps=8,hold="zero_order"))
    tr, sensor, start = trajectory(m),tl.Sensors(m),time.monotonic()
    eps, review = [], {}
    with (out/"run.log").open("x") as f, tl.camera_view(m) as cam:
        def log(*args):
            print(now(), *args, file=f, flush=True)
            print(*args, flush=True)
        try:
            log("manifest",audit.sha(out/"manifest.json"))
            for case in plan:
                e = episode(m,tr,sensor,cam,case,DESIGN,out,start,log)
                eps.append(e)
                save(out/"episodes.json",eps)
                log(case.key, e["steps"],e["failures"],e.get("peak_ratio"),e.get("peak_joint"))
                review[case.key] = verify(m,tr,out,load(out/"episodes.json")[-1],
                                          8 if case.group=="C500" else 80)
                save(out/"review.json",review)
                branch = "pending"
                if not e["passed"]:
                    branch = "P" if any(r.startswith("P") for r in e["failures"]) else case.group[0]
                elif len(eps)==len(plan):
                    branch = "S"
                save(out/"metrics.json",summarize(eps,plan,branch))
                if branch!="pending":
                    break
            log("finished",branch,"elapsed_s",time.monotonic()-start)
        except BaseException:
            traceback.print_exc(file=f)
            raise


if __name__=="__main__":
    main()
