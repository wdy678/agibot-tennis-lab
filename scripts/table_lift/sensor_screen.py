"""TL12. Synthetic sensor/transport faults only, isolated from physical grading."""
from pathlib import Path
import sys
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation

import whole50_run as w
from whole50_review import hashes
from slew50 import Slew50
from hope_pick import synthetic, locate, STAMP
from run import save, now, SENSE
from transfer_audit import mapping
from whole50 import Receiver, PERIOD

BASE = w.TL00.parent / "20261218-010439Z_EXP-20261218-TL11_slew"
CONTRACT = w.ROOT / "docs/research_agent/contracts/EXP-20261219-TL12-sensors.md"
POINTS = {k: w.POINTS[k] for k in ("smoke", "p00", "p02", "p06", "p08")}
GROUPS = ("ideal", "quant", "footless", "blind", "pose", "far", "joint", "delay", "mixed", "late")
SEED = 1261912
RAW = w.sample
GRAM = .00980665
MAX_TICKS = 510


def tactile(load):
    """One synthetic taxel in each of thumb, index and ring. No real calibration."""
    counts = np.zeros(16 + 18 * 4 + 78 + 102, np.uint8)
    sites = [0, 16, 52]
    counts[sites] = np.rint(load / GRAM).clip(0, 255)
    return counts, counts[sites].astype(float) * GRAM


class Faults:
    def __init__(self, group, point, m):
        assert group in GROUPS
        self.group = group
        self.delay = {"delay": 16, "mixed": 16, "late": 80}.get(group, 0)
        self.drops = (100, 250) if group == "late" else ()
        self.combined = group in ("late", "mixed")
        self.joint = self.combined or group == "joint"
        rng = np.random.default_rng([SEED, list(POINTS).index(point)])
        self.ball, self.base = rng.normal(0, .1, (2, 2))
        self.yaw = rng.normal(0, .01)
        self.dq = rng.normal(0, .0001, (MAX_TICKS, 47))
        self.dv = rng.normal(0, .001, (MAX_TICKS, 47))
        self.offset = rng.uniform(-.0002, .0002, 41)
        self.feet = rng.normal(0, 1, (MAX_TICKS, 2))
        self.limits = m.jnt_range[m.actuator_trnid[:,0]].copy()
        self.clock = Receiver("ZL")
        self.counts = []

    def observe(self, d, tr, bias):
        base = d.qpos[:7].copy()
        ball = d.qpos[54:57].copy()
        now_ns = STAMP
        if self.combined or self.group == "pose":
            base[:2] += self.base * .001
            base[3:7] = Rotation.from_euler("z", self.yaw, degrees=True).as_quat()[[3,0,1,2]]
            pair = [synthetic(ball, base, self.ball, STAMP)[0],
                    synthetic(ball, base, stamp=STAMP-5000000)[1]]
            now_ns += 15000000
        else:
            pair = synthetic(ball, base, (1., 0.) if self.group == "far" else (0., 0.))
        return pair, locate(pair, now_ns, tr(0.))

    def sample(self, i, *data):
        _, q, v, support, load = RAW(i, *data)
        t = i // PERIOD
        counts, reconstructed = tactile(load)
        self.counts.append(counts)
        if self.combined or self.group in ("quant", "footless", "blind"):
            load = reconstructed
        if self.group == "footless":
            support[:] = 0
        if self.group == "blind":
            load[:] = 0
        if self.combined:
            support = np.maximum(0, support + self.feet[t])
        if self.joint:
            q[7:] += self.dq[t]
            v[6:] += self.dv[t]
        return i, q, v, support, load

    def update(self, i, tx):
        self.clock.update(i, tx)
        if tx is not None and i // PERIOD not in self.drops:
            self.pending = tx.copy()
            if self.joint:
                self.pending = np.clip(tx + self.offset, *self.limits.T)
            if not i:
                self.active = self.pending
            self.due = i + self.delay
        # A full-period delay must apply the previous packet at the boundary.
        if self.delay == PERIOD:
            if i % PERIOD == 0:
                self.active = getattr(self, "staged", self.active)
                self.staged = self.pending
        elif i == self.due:
            self.active = self.pending
        return self.active


def plan():
    return [("ideal","smoke","A")] + [(g,k,"B") for g in GROUPS for k in POINTS]


def worker(out, g, k, arm):
    m, _ = w.source()
    tr = w.b.trajectory(m)
    f = Faults(g, k, m)
    folder = out / g
    folder.mkdir(exist_ok=True)
    case = w.b.Case("ZL", k, arm, 10)
    with patch.multiple(w, Whole50=Slew50, sample=f.sample, observe=f.observe,
                        Receiver=lambda mode: f):
        e = w.rollout(m, tr, case, POINTS, folder, SEED)
    e.update(key=f"{g}_{k}_{arm}", scenario=g, delay_ms=f.delay*.25)
    e.pop("bias_mm")  # Full two-stream observation is recorded in cdr.
    if "path" in e:
        e["path"] = str(Path(g) / e["path"])
        p = folder / (case.key + "_taxels.npy")
        np.save(p, np.array(f.counts))
        e.update(raw_taxels=str(p.relative_to(out)), taxel_sha=w.audit.sha(p))
    save(out / (e["key"] + ".json"), e)


def verify_one(out, e, m, tr, spec):
    g, k = e["scenario"], e["bucket"]
    case = w.b.Case("ZL", k, e["arm"], 10)
    w.context(SEED, POINTS)
    f = Faults(g, k, m)
    d = w.b.setup(m, case, tr, POINTS[k])
    pair, obs = f.observe(d, tr, None)
    from screen_evidence import same_messages
    assert same_messages(pair,e["cdr"]) and obs == e["observation"]
    error = 1000 * np.linalg.norm(np.array(obs["xy_m"])+[.01,0]-d.qpos[54:56])
    assert abs(error - e["localization_mm"]) < 1e-9
    if error > .5:
        assert e["failures"] == ["V_accuracy"] and not e["passed"] and "path" not in e
        return dict(frames=0)
    s = Slew50(m, case.arm, obs, tr, "ZL")
    assert w.audit.sha(out/e["path"]) == e["sha256"]
    assert w.audit.sha(out/e["raw_taxels"]) == e["taxel_sha"]
    with np.load(out/e["path"]) as archive:
        z = dict(archive)
    q, v = z["qpos"], z["qvel"]
    assert np.array_equal(q[0], d.qpos)
    n = len(q)
    ticks = np.arange(0, n, PERIOD)
    assert np.array_equal(z["ticks"], ticks) and len(ticks) == e["tx_count"]
    tx = []
    for j, i in enumerate(ticks):
        data = f.sample(i, q[i], v[i], z["support"][i-1] if i else np.zeros(2),
                        z["force"][i-1] if i else np.zeros(6))
        np.testing.assert_array_equal(np.concatenate(data[1:]), z["packets"][j])
        tx.append(s.command(*data))
    np.testing.assert_array_equal(np.array(f.counts), np.load(out/e["raw_taxels"]))
    np.testing.assert_allclose(z["tx"], tx, atol=1e-10, rtol=0)
    idx = np.maximum(0, (np.arange(n) - f.delay)//PERIOD)
    for skip in f.drops:
        idx[idx == skip] = skip - 1
    applied = np.asarray(tx)[idx]
    if f.joint:
        applied = np.clip(applied + f.offset, *f.limits.T)
    np.testing.assert_allclose(z["command"], applied, atol=1e-10, rtol=0)
    limit = m.jnt_actfrcrange[m.actuator_trnid[:,0],1]
    gate = w.b.rr.Sequence(case.arm)
    shift = q[0,54:57] - w.XYZ
    for i in range(n):
        done = w.b.check_step(gate, i, {key:z[key][i] for key in SENSE}, shift,
                              z["actuator"][i], limit)
        assert done == (i == n-1) and gate.stage == z["phase"][i]
    stats = w.b.rr.stats(z, k, case.arm, gate)
    lift = None if s.lift is None else s.lift + w.PREFIX
    assert lift == e["controller_lift"]
    if case.arm == "B" and lift is not None and (stats["lift_start"] is None or lift < stats["lift_start"]):
        stats.update(passed=False,failures=stats["failures"] + ["G_sample_early"])
    if stats["passed"] and lift is None:
        stats.update(passed=False,failures=["G_no_command"])
    assert all(e[key] == val for key,val in w.b.tl.normalized(stats).items())
    return diagnostics(q, v, spec, len(ticks))


def diagnostics(q, v, spec, count):
    def field(k):
        return np.array([r[k] for r in spec])
    angles = q[:,field("qpos")]
    speed = abs(v[:,field("qvel")]) / field("velocity")
    margin = np.minimum(angles-field("lower"), field("upper")-angles)
    return dict(frames=len(q), samples=count, min_margin_rad=margin.min(),
                max_speed_ratio=speed.max(), worst_joint=spec[speed.max(0).argmax()]["name"],
                position_exceed=int((margin<0).any(axis=1).sum()),
                speed_exceed=int((speed>1).any(axis=1).sum()))


def summarize(eps, review):
    groups = {}
    for g in GROUPS:
        rows = [e for e in eps if e["scenario"] == g and e["arm"] == "B"]
        feet = [e["max_feet_mm"] for e in rows if "path" in e]
        bad = [e["bucket"] for e in rows if review[e["key"]].get("position_exceed")
               or review[e["key"]].get("speed_exceed")]
        groups[g] = dict(passed=sum(e["passed"] for e in rows), total=len(rows),
                         by_point={e["bucket"]:e["failures"] or ["ok"] for e in rows},
                         limit_violations=bad, physical=len(feet),
                         foot_mean_max_mm=[np.mean(feet),max(feet)] if feet else None)
    full = [(e["scenario"], e["bucket"], e["arm"]) for e in eps] == plan()
    ok = all(groups[g]["passed"] == 5 and not groups[g]["limit_violations"] for g in ("ideal","mixed"))
    return dict(groups=groups, branch=("S" if ok else "F") if full else "incomplete",
                total=len(eps), frames=sum(r["frames"] for r in review.values()))


def verify(out):
    from screen_evidence import check_run
    man = check_run(out)
    eps = w.b.load(out/"episodes.json")
    assert man["planned"] == [list(x) for x in plan()]
    m, _ = w.source()
    tr = w.b.trajectory(m)
    spec, _, _ = mapping(m)
    review = {}
    for e in eps:
        assert e == w.b.load(out/(e["key"] + ".json"))
        review[e["key"]] = verify_one(out, e, m, tr, spec)
    for name, content in [("review",review),("metrics",summarize(eps,review))]:
        p = out / (name+".json")
        if not p.exists():
            save(p,content)
        assert w.b.load(p) == w.b.tl.normalized(content)
    print(now(), "verified", len(eps))


def static():
    hashes(BASE)
    for p in (BASE/"manifest.json",BASE/"episodes.json",w.SCRIPTS/"slew50.py",w.SCRIPTS/"criteria.py"):
        assert w.audit.sha(p) in CONTRACT.read_text()
    m, names = w.source()
    tr = w.b.trajectory(m)
    checks = {}
    for g,k,arm in plan():
        f = Faults(g,k,m)
        d = w.b.setup(m,w.b.Case("ZL",k,arm,10),tr,POINTS[k])
        _, obs = f.observe(d,tr,None)
        error = 1000*np.linalg.norm(np.array(obs["xy_m"])+[.01,0]-d.qpos[54:56])
        checks[f"{g}_{k}_{arm}"] = error
        if error <= .5:
            s = Slew50(m,arm,obs,tr,"ZL")
            cmd = s.command(*f.sample(0,d.qpos,d.qvel,np.zeros(2),np.zeros(6)))
            assert np.isfinite(f.update(0,cmd)).all()
        assert d.time == 0
    return dict(seed=SEED,points=POINTS,joints=names,groups=GROUPS,gram_N=GRAM,
                period=PERIOD,step=w.STEP), checks


def execute(out):
    config, checks = static()
    w.freeze(out,CONTRACT,config,plan(),checks,[w.ROOT/"tests/table_lift/test_sensor_screen.py",
             BASE/"manifest.json",BASE/"episodes.json"])
    start = time.monotonic()
    def task(job):
        key = "_".join(job)
        with (out/(key+".log")).open("x") as stream:
            subprocess.run([sys.executable,__file__,"worker",str(out),*job],check=True,
                           stdout=stream,stderr=subprocess.STDOUT,timeout=max(1,1800-time.monotonic()+start))
        return w.b.load(out/(key+".json"))
    eps = []
    with (out/"run.log").open("x") as log, ThreadPoolExecutor(6) as pool:
        for batch in [plan()[:1],plan()[1:2]] + [plan()[i:i+6] for i in range(2,len(plan()),6)]:
            print(now(), "start",batch,file=log,flush=True)
            for e in pool.map(task,batch):
                eps.append(e)
                save(out/"episodes.json",eps)
                print(now(),e["key"],e["failures"],e["steps"],file=log,flush=True)
            if len(eps)<=2 and not eps[-1]["passed"]:
                break
        print(now(),"done",len(eps),file=log)
    verify(out)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "static":
        print(static()[1])
    elif mode == "worker":
        worker(Path(sys.argv[2]),*sys.argv[3:])
    elif mode in ("execute","verify"):
        globals()[mode](Path(sys.argv[2]).resolve())
