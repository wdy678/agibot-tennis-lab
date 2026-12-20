"""TL20. Freeze a centre-only choice before considering the four other positions."""
from pathlib import Path
import sys

import common_tips as common
from common_tips import r, read, audit
from retain50 import controller, LEVELS

PREVIOUS = r.PREV.parent / "20261220-125533Z_EXP-20261220-TL19_common"
FREEZE = r.freeze
BASELINE = common.baseline


def pair(mode, point="smoke", arm="B"):
    return [r.job(g, "raw-"+mode, k=point, arm=arm) for g in "SP"]


def screen():
    return [pair("p17",arm="A"), pair("p17")+pair("r03"), pair("r06")+pair("r09")]


def winner(rows):
    by_key = {e["key"]: e["safe_pass"] for e in rows}
    if not all(by_key.get(j["key"]) for j in screen()[0]):
        return None
    if not all(j["key"] in by_key for j in sum(screen(), [])):
        return None
    good = [mode for mode in LEVELS if all(by_key[j["key"]] for j in pair(mode))]
    return good[0] if good and "p17" not in good else None


def corners(mode):
    return [pair(mode, "p00")+pair(mode, "p02"), pair(mode, "p06")+pair(mode, "p08")]


def stages(rows):
    mode = winner(rows)
    return screen() + (corners(mode) if mode is not None else [])


def summary(rows, groups):
    mode = winner(rows)
    by_domain = {g:[e["bucket"] for e in rows if e["arm"]=="B" and e["safe_pass"]
                    and e["domain"]==g and e["profile"]=="raw-"+str(mode)] for g in "SP"}
    matched = [k for k in r.POINTS if all(k in pts for pts in by_domain.values())]
    branch = "S" if len(matched)==5 else ("M" if mode and len(rows)==18 else "F")
    profiles = {p:[g for g in "SP" if any(e["key"]==pair(p)["SP".index(g)]["key"]
                and e["safe_pass"] for e in rows)] for p in LEVELS}
    return dict(branch=branch,selected=mode,centre=profiles,passed=by_domain,
                matched=matched,ceiling=18,unlaunched_corners=8 if mode is None else 0)


def baseline():
    assert read(PREVIOUS/"review.json")["episodes_sha"]==audit.sha(PREVIOUS/"episodes.json")
    assert audit.sha(PREVIOUS/"episodes.json") in r.CONTRACT.read_text()
    checks = BASELINE()
    checks.update(selection="lowest passing increment at centre with failed baseline",
                  conditional={p:corners(p) for p in LEVELS if p!="p17"})
    return checks


def batches():
    # The manifest records the fixed screen plus the complete conditional schedule.
    return screen()


def execute(out):
    import json
    import subprocess
    import time
    from concurrent.futures import ThreadPoolExecutor
    checks = baseline()
    groups = screen()
    m,_ = r.w.source()
    tr = r.w.b.trajectory(m)
    for group in groups + sum(checks["conditional"].values(), []):
        for job in group:
            r.start(m,tr,job)
    FREEZE(out, groups, checks)
    start = time.monotonic()
    def task(j):
        with (out/(j["key"]+".log")).open("x") as stream:
            subprocess.run([sys.executable,str(r.HERE),"worker",str(out),json.dumps(j)],
                check=True,stdout=stream,stderr=subprocess.STDOUT,
                timeout=max(1,1200-time.monotonic()+start))
        row = read(out/(j["key"]+".json"))
        assert row["key"] == j["key"]
        return row
    rows=[]
    with (out/"run.log").open("x") as log,ThreadPoolExecutor(4) as pool:
        for i in range(5):
            plan=stages(rows)
            if i >= len(plan):
                break
            group=plan[i]
            print(r.now(),"start",[j["key"] for j in group],file=log,flush=True)
            for e in pool.map(task,group):
                rows.append(e)
                r.save(out/"episodes.json",rows)
                print(r.now(),e["key"],e["steps"],e["failures"],e["safe_pass"],file=log,flush=True)
            r.save(out/"metrics.json",r.metrics(rows,stages(rows)))
            if not r.advance(rows):
                break
            if i==2:
                print(r.now(),"centre selection",winner(rows),file=log,flush=True)
        print(r.now(),"end",len(rows),file=log)
    print(read(out/"metrics.json"))


def install():
    common.install()
    r.HERE=Path(__file__).resolve()
    r.CONTRACT=r.ROOT/"docs/research_agent/contracts/EXP-20261220-TL20-retain.md"
    r.PARENTS.append(PREVIOUS)
    r.TESTS.append("test_retain50.py")
    r.controller,r.batches,r.summary=controller,batches,summary
    r.baseline,r.execute=baseline,execute
    r.advance=lambda rows: all(e["safe_pass"] for e in rows if e["arm"]=="A")


if __name__=="__main__":
    install()
    r.main()
