"""Short diagnostic under a previously received command. No new controller packets."""
import json
from pathlib import Path
import subprocess
import sys
import time

import mujoco as mj
import numpy as np

import paired_points as parent
from paired_points import r
from contact_probe import FINGERS

SOURCE = r.PREV.parent / "20261220-095239Z_EXP-20261220-TL16_points"
CUT = 21841
LOOK = 8
BACK = 80


def setup():
    parent.install()
    r.HERE = Path(__file__).resolve()
    r.CONTRACT = r.ROOT / "docs/research_agent/contracts/EXP-20261220-TL16B-replay.md"
    r.PARENTS.append(SOURCE)
    r.TESTS.append("test_contact_replay.py")


def bounds(e):
    center = e["bucket"] == "smoke"
    cut = CUT if center else e["steps"]
    assert cut // r.PERIOD == (cut + LOOK) // r.PERIOD and cut > BACK
    assert e["safe_pass"] == center
    if not center:
        assert e["failures"] in (["G_lost"], ["H_lost"]) and e["off"] < cut
    return cut, cut + LOOK


def inputs():
    manifest = r.w.b.load(SOURCE/"manifest.json")
    for key, sha in manifest["implementation"].items():
        assert r.audit.sha(r.ROOT/key) == sha
    digest = r.audit.sha(SOURCE/"episodes.json")
    assert digest in r.CONTRACT.read_text()
    assert digest == r.w.b.load(SOURCE/"review.json")["episodes_sha"]
    selected = [e for e in r.w.b.load(SOURCE/"episodes.json") if e["domain"] == "P" and e["arm"] == "B"]
    assert [e["bucket"] for e in selected] == list(r.POINTS)
    for e in selected:
        bounds(e)
        assert r.audit.sha(SOURCE/e["path"]) == e["sha256"]
    return selected


def diagnostics(e, frames, q, force):
    cut, end = bounds(e)
    np.testing.assert_array_equal(frames, np.arange(cut-BACK, end+1))
    finger = force[:, r.TRIPOD]
    assert np.isfinite(q).all() and np.isfinite(force).all()
    if not e["safe_pass"]:
        assert force[BACK].sum() == 0 and force[BACK-1].sum() > 0
    m, _ = r.w.source()
    d = mj.MjData(m)
    sensor = r.Sensors(m)
    local = []
    gaps = []
    idx = list(FINGERS)
    pads = np.array([e["initial"]["pads"][str(g)]["local_mm"] for g in idx])
    for row in q:
        d.qpos[:] = row
        mj.mj_forward(m, d)
        ball = row[54:57]
        local.append(1000*d.xmat[sensor.palm].reshape(3, 3).T@(ball-d.xpos[sensor.palm]))
        centers = 1000*d.geom_xpos[idx] + np.einsum("ijk,ik->ij", d.geom_xmat[idx].reshape(3, 3, 3), pads)
        gaps.append(1000*(np.linalg.norm(centers-1000*ball, axis=1)-22))
    travel = np.linalg.norm(np.array(local)-local[BACK], axis=1)
    post = finger[BACK+1:]
    def first(mask):
        hits = np.flatnonzero(mask)
        return float((hits[0]+1)*.25) if len(hits) else None
    return dict(first_positive_ms=first(post.max(1)>0), tripod_ms=first(post.min(1)>=.02),
                tripod_frames=int((post.min(1)>=.02).sum()), end_N=post[-1].tolist(),
                gap_estimate_um=gaps[BACK].tolist(), before_5ms_mm=float(travel[BACK-20:BACK].max()),
                after_2ms_mm=float(travel[BACK+1:].max()), final_height_mm=float(1000*(q[-1,56]-.78)))


def worker(out, e):
    cut, end = bounds(e)
    m, _ = r.w.source()
    tr = r.w.b.trajectory(m)
    d, *_ = r.start(m, tr, e)
    plant = r.p.PhysxPlant(m, d.qpos)
    assert r.w.b.tl.normalized(plant.check(d)) == e["initial"]
    sensor = r.Sensors(m)
    with np.load(SOURCE/e["path"]) as a:
        q, v, commands, force = (a[key] for key in ["qpos", "qvel", "command", "force"])
    overlap = min(len(q), end+1)
    assert overlap == (end+1 if e["safe_pass"] else cut+1)
    assert np.all(commands[:overlap] == commands[(np.arange(overlap)//80)*80])
    records, contacts = [], []
    err = np.zeros(3)
    for i in range(end+1):
        pos, vel = plant.state()
        if i < overlap:
            err[:2] = np.maximum(err[:2], [abs(pos-q[i]).max(), abs(vel-v[i]).max()])
            assert err.max() <= 1e-9, (i, err)
        if i >= cut-BACK:
            pairs = list(plant.contacts())
            row = dict(flags=np.zeros(4, bool), force=np.zeros(6), penetration=0., support=np.zeros(2))
            r.p.contact_row(sensor, row, pairs)
            if i < overlap:
                err[2] = max(err[2], abs(row["force"]-force[i]).max())
                assert err[2] <= 1e-9, (i, err)
            records.append((i, pos, vel, row["force"]))
            contacts.extend((i, *c) for c in pairs)
        if i < end:
            if i % r.PERIOD == 0:
                assert i <= cut
                if not i or not np.array_equal(commands[i], commands[i-1]):
                    plant.set_command(commands[i])
            plant.scene.step()
    arrays = dict(zip(("step", "qpos", "qvel", "force"), map(np.array, zip(*records))))
    arrays.update(contacts=np.array(contacts), command=commands[cut])
    file = out / (e["key"]+".npz")
    with file.open("xb") as stream:
        np.savez(stream, **arrays)
    record = dict(key=e["key"], bucket=e["bucket"], cut=cut, overlap=overlap, errors=err, path=file.name,
                  sha256=r.audit.sha(file), source_sha=e["sha256"], original_pass=e["safe_pass"],
                  **diagnostics(e, arrays["step"], arrays["qpos"], arrays["force"]))
    r.save(out/(e["key"]+".json"), record)


def summarize(rows):
    hits = sum(x["tripod_ms"] is not None for x in rows[1:])
    return dict(planned=5, launched=len(rows), recovered=hits, failures_examined=len(rows)-1,
                branch=("S" if hits == 4 else "M" if hits else "F") if len(rows)==5 else "incomplete")


def execute(out):
    selected = inputs()
    plans = [dict(key=e["key"], window=bounds(e), source_sha=e["sha256"]) for e in selected]
    checks = r.baseline()
    checks.update(look=LOOK, back=BACK, source=str(SOURCE), method="fixed command replay")
    r.freeze(out, [plans[:1], plans[1:]], checks)
    start = time.monotonic()
    rows = []
    with (out/"run.log").open("x") as log:
        for e in selected:
            print(r.now(), "start", e["key"], file=log, flush=True)
            subprocess.run([sys.executable, str(r.HERE), "worker", str(out), e["key"]],
                           check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=max(1, 600-time.monotonic()+start))
            rows.append(r.w.b.load(out/(e["key"]+".json")))
            r.save(out/"episodes.json", rows)
            r.save(out/"metrics.json", summarize(rows))
            print(r.now(), rows[-1], file=log, flush=True)
        print(r.now(), "end", len(rows), file=log)
    print(summarize(rows))


def verify(out):
    man = r.w.b.load(out/"manifest.json")
    for key in ("inputs","implementation"):
        for p, h in man[key].items():
            assert r.audit.sha(r.ROOT/p)==h
            if key=="implementation":
                assert r.audit.sha(out/"frozen"/p)==h
    assert r.audit.sha(out/"frozen/config.json") == man["config_sha"]
    rows = r.w.b.load(out/"episodes.json")
    assert len(rows) == 5 and summarize(rows) == r.w.b.load(out/"metrics.json")
    m, _ = r.w.source()
    sn = r.Sensors(m)
    for e, row in zip(inputs(), rows):
        assert row == r.w.b.load(out/(e["key"]+".json"))
        assert row["source_sha"] == e["sha256"] and max(row["errors"]) <= 1e-9
        assert r.audit.sha(out/row["path"]) == row["sha256"]
        with np.load(out/row["path"]) as a:
            z = dict(a)
        with np.load(SOURCE/e["path"]) as a:
            mask = z["step"] < row["overlap"]
            for k in ("qpos","qvel","force"):
                np.testing.assert_allclose(z[k][mask],a[k][z["step"][mask]],atol=1e-9,rtol=0)
            np.testing.assert_array_equal(z["command"], a["command"][row["cut"]])
        rebuilt = np.zeros_like(z["force"])
        for c in z["contacts"]:
            a,b = map(int,c[1:3])
            if sn.ball in (a,b):
                other = b if a==sn.ball else a
                if other in sn.part:
                    rebuilt[int(c[0])-z["step"][0],sn.part[other]] += abs(c[7:10]@c[11:])/r.STEP
        np.testing.assert_allclose(rebuilt, z["force"], atol=1e-6, rtol=2e-5)
        result = diagnostics(e,z["step"],z["qpos"],z["force"])
        assert all(row[k]==v for k,v in result.items())
    review=dict(episodes_sha=r.audit.sha(out/"episodes.json"), frames=sum(x["overlap"] for x in rows),
                windows=len(rows), new_frames=4*LOOK, max_error=max(max(x["errors"]) for x in rows))
    if not (out/"review.json").exists():
        r.save(out/"review.json", review)
    assert review == r.w.b.load(out/"review.json")
    print(review)


if __name__ == "__main__":
    setup()
    mode = sys.argv[1]
    if mode == "static":
        print(len(inputs()),r.baseline()["position_m"])
    elif mode == "worker":
        selected = r.w.b.load(SOURCE/"episodes.json")
        worker(Path(sys.argv[2]), next(e for e in selected if e["key"]==sys.argv[3]))
    elif mode == "execute":
        execute(Path(sys.argv[2]).resolve())
    elif mode == "verify":
        verify(Path(sys.argv[2]).resolve())
