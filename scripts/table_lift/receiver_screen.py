"""TL15. Arrival-time projection using sampled local feedback only."""
from pathlib import Path

import numpy as np

import preload_screen as base
from preload_screen import r
from slew50 import CONTROLLED

PRELOAD = r.PREV.parent / "20261219-020912Z_EXP-20261219-TL14F_preload"
MODES = {"raw": None, "g80": (.80, .0043), "g70": (.70, .0039)}
SCENARIOS = ("ideal", "mixed", "late", "joint")


class LocalGuard(r.sc.Faults):
    def __init__(self, group, point, m, mode):
        super().__init__(group, point, m)
        self.fraction, self.cap = MODES[mode]
        ids = m.actuator_trnid[:, 0]
        self.angles = m.jnt_qposadr[ids]
        self.speeds = m.jnt_dofadr[ids]
        kp = m.actuator_gainprm[:, 0]
        self.damping = -m.actuator_biasprm[:, 2] / kp
        self.radius = self.fraction * m.jnt_actfrcrange[ids, 1] / kp
        self.pending = {}
        self.previous = None

    def sample(self, i, *data):
        packet = super().sample(i, *data)
        self.zero = packet[1][self.angles] + self.damping * packet[2][self.speeds]
        return packet

    def project(self, target):
        cmd = np.clip(target, self.zero - self.radius, self.zero + self.radius)
        if self.previous is not None:
            last = self.previous[CONTROLLED]
            cmd[CONTROLLED] = last + np.clip(cmd[CONTROLLED] - last, -self.cap, self.cap)
        self.previous = np.clip(cmd, *self.limits.T)
        return self.previous

    def update(self, i, tx):
        self.clock.update(i, tx)
        if tx is not None and i // r.PERIOD not in self.drops:
            # The initial pose is preloaded, consistent with the default receiver.
            self.pending[i + self.delay if i else 0] = tx.copy()
        if i in self.pending:
            cmd = self.project(self.pending.pop(i))
            self.active = np.clip(cmd + self.offset, *self.limits.T) if self.joint else cmd
        return self.active


def faults(j, m):
    mode = j["profile"].split("-")[0]
    args = (j["scenario"], j["bucket"], m)
    if mode == "raw":
        return r.sc.Faults(*args)
    return LocalGuard(*args, mode)


def batches():
    def group(scenario, arm):
        return [r.job(g, mode+"-p17", scenario, arm=arm) for mode in MODES for g in "SP"]
    return [group("ideal", "A")] + [group(s, "B") for s in SCENARIOS]


def summary(rows, groups):
    good = {e["key"] for e in rows if e["safe_pass"]}
    def both(mode, scenario):
        return all(r.job(g, mode+"-p17", scenario)["key"] in good for g in "SP")
    pairs = {mode: [s for s in SCENARIOS if both(mode, s)] for mode in MODES}
    depth = {mode: next((i for i, s in enumerate(SCENARIOS[:3]) if s not in p), 3)
             for mode, p in pairs.items()}
    best = max(MODES, key=depth.get)
    complete = len(rows) == sum(map(len, groups))
    recovery = "late" not in pairs["raw"] and depth[best] == 3
    return dict(branch="S" if complete and recovery else "F", pairs=pairs,
                selected=best if complete and depth[best] else None,
                conditions=list(SCENARIOS[:depth[best]]) if complete else [])


def install():
    base.install()
    r.HERE = Path(__file__).resolve()
    r.CONTRACT = r.ROOT / "docs/research_agent/contracts/EXP-20261220-TL15-receiver.md"
    r.SEED = r.sc.SEED
    r.PARENTS.append(PRELOAD)
    r.TESTS.append("test_receiver_screen.py")
    r.batches = batches
    r.faults = faults
    r.summary = summary


if __name__ == "__main__":
    install()
    r.main()
