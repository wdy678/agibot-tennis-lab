"""Regrade a TL20 run using the archived model, contacts, packets and branch plan."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import retain_screen as screen
import wire_review
from grip_evidence import details
from pair_report import write
from retain_screen import r, read, audit


def plan(manifest, episodes):
    cfg = manifest["config"]
    assert manifest["seed"] == cfg["seed"] == r.SEED
    assert cfg["period"] == r.PERIOD and cfg["step_s"] == r.STEP
    assert cfg["points_mm"] == r.w.b.tl.normalized(r.POINTS)
    assert cfg["batches"] == screen.screen()
    choices = cfg["checks"]["conditional"]
    assert choices == {u: screen.corners(u) for u in ("r03", "r06", "r09")}
    groups = list(cfg["batches"])
    # Only read centre trials to select the extension, never the corner scores.
    centre = episodes[:10]
    keys = {e["key"] for e in centre if e["safe_pass"]}
    if any(j["key"] not in keys for j in groups[0]):
        groups = groups[:1]
    else:
        passing = [mode for mode in ("p17", "r03", "r06", "r09")
                   if all(j["key"] in keys for j in screen.pair(mode))]
        if passing and passing[0] != "p17":
            groups.extend(choices[passing[0]])
    jobs = sum(groups, [])
    assert [e["key"] for e in episodes] == [j["key"] for j in jobs]
    assert all(e["seed"] == r.SEED for e in episodes)
    return jobs


def verify(out):
    screen.install()
    manifest = read(out/"manifest.json")
    assert manifest["contract"] == r.CONTRACT.stem
    for name, digest in manifest["inputs"].items():
        assert audit.sha(r.ROOT/name) == digest, name
    for name, digest in manifest["implementation"].items():
        assert audit.sha(r.ROOT/name) == digest == audit.sha(out/"frozen"/name), name
    assert audit.sha(out/"frozen/config.json") == manifest["config_sha"]
    assert read(out/"frozen/config.json") == manifest["config"]
    eps = read(out/"episodes.json")
    jobs = plan(manifest, eps)
    score = read(out/"metrics.json")
    assert r.metrics(eps, screen.stages(eps)) == score
    assert (out/"run.log").read_text().splitlines()[-1].endswith(f"end {len(eps)}")
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(wire_review.review, [
            (out, "retain_screen", j, e) for j, e in zip(jobs, eps)]))
    baseline = read(screen.PREVIOUS/"episodes.json")
    result = dict(episodes={e["key"]: x for e, x in zip(eps, rows)},
                  frames=sum(x["frames"] for x in rows), ticks=sum(x["packets"] for x in rows),
                  verifier_sha=audit.sha(Path(__file__)), episodes_sha=audit.sha(out/"episodes.json"),
                  baseline_identical=eps[:4] == baseline[:4])
    if len(eps) >= 10:
        for i in (2, 3):
            with np.load(out/eps[i]["path"]) as first:
                for e in eps[i+2:10:2]:
                    assert e["controller_lift"] == eps[i]["controller_lift"]
                    stop = e["controller_lift"] // r.PERIOD + 1
                    with np.load(out/e["path"]) as z:
                        np.testing.assert_array_equal(z["tx"][:stop], first["tx"][:stop])
    path = out/"review.json"
    if not path.exists():
        r.save(path, result)
    assert r.w.b.tl.normalized(result) == read(path)
    print("checked", len(eps), result["frames"], result["ticks"], score["branch"])
    return eps, score, result


def report(out):
    eps, score, review = verify(out)
    mode = score["selected"]
    if mode:
        passed = score["passed"]
        verdict = (f"中心筛选选中 {mode}。MuJoCo 通过 {len(passed['S'])}/5，"
                   f"PhysX 通过 {len(passed['P'])}/5。共同通过 {len(score['matched'])}/5。"
                   "中心参与选型，五个开发点均不用于估计部署成功率。")
    else:
        verdict = "未进入四角测试。"
    notes = ["中心前四条与 TL19 原记录完全一致。" if review["baseline_identical"]
             else "未复现 TL19 逐字节一致性，需另查差异。"]
    for e in eps:
        if "G_sample_early" in e["failures"]:
            ms = (e["lift_start"]-e["controller_lift"])*r.STEP*1000
            notes.append(f"{e['key']} 的试提指令比物理判据允许时刻早 {ms:.2f} ms。")
    notes.append("两端均用三处半径 2 mm 的局部球面处理指端与球的接触。")
    detail = " ".join(notes) + "\n" + details(out)
    if not (out/"report.md").exists():
        write(out, verdict, detail, "中心对照与各增量先比较，四角只测试所选参数。",
              "先核查触觉采样间隙和指力范围。保留现有门槛，不直接下发至真机。")


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve())
