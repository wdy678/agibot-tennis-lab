"""Matched centre and four corner trials with the TL15 winner."""
from pathlib import Path

import receiver_screen as parent
from receiver_screen import r

RECEIVER = r.PREV.parent / "20261220-094849Z_EXP-20261220-TL15_receiver"
PROFILE = "raw-p17"


def batches():
    def pair(k, arm="B"):
        return [r.job(g, PROFILE, k=k, arm=arm) for g in "SP"]
    corners = [j for k in r.POINTS if k != "smoke" for j in pair(k)]
    return [pair("smoke", "A"), pair("smoke"), corners[:4], corners[4:]]


def advance(rows):
    return all(e["safe_pass"] for e in rows if e["bucket"] == "smoke")


def summary(rows, groups):
    passed = {g: [e["bucket"] for e in rows if e["domain"] == g and
                  e["arm"] == "B" and e["safe_pass"]] for g in "SP"}
    matched = [k for k in r.POINTS if all(k in v for v in passed.values())]
    complete = len(rows) == sum(map(len, groups))
    return dict(branch="S" if complete and advance(rows) and len(matched) == 5 else "F",
                passed=passed, matched=matched)


def install():
    parent.install()
    score = r.w.b.load(RECEIVER/"metrics.json")
    assert score["selected"]+"-p17" == PROFILE and score["conditions"] == ["ideal"]
    r.HERE = Path(__file__).resolve()
    r.CONTRACT = r.ROOT / "docs/research_agent/contracts/EXP-20261220-TL16-points.md"
    r.PARENTS.append(RECEIVER)
    r.TESTS.append("test_paired_points.py")
    r.batches, r.summary, r.advance = batches, summary, advance


if __name__ == "__main__":
    install()
    r.main()
