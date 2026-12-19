"""50 Hz alternatives and failure-contained local simulation cohorts."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np

import body_rate as b

CONTRACT = b.ROOT/"docs/research_agent/contracts/EXP-20261217-TL06B-output.md"
GROUPS = ["C500","M50","L50"]


class Output:
    def __init__(self, group):
        self.group = group
        self.next = 0
        self.queue = deque(maxlen=10)

    def apply(self, i, x):
        if i != self.next or not np.isfinite(x).all() or x.shape != (41,):
            raise ValueError("clock or targets")
        self.next += 8
        mask = np.ones(41,dtype=bool)
        if self.group=="C500":
            return x.copy(), mask
        assert self.group in ("M50","L50")
        self.queue.append(x[:31].copy())
        y = x.copy()
        if self.group=="M50":
            if i%80==0:
                self.held = np.mean(self.queue,axis=0)
            y[:31] = self.held
            mask[:31] = i%80==0
        else:
            if i%80==0:
                self.prev = self.curr if i else x[:31].copy()
                self.curr = x[:31].copy()
            y[:31] = self.prev+(self.curr-self.prev)*((i%80)/80)
        return y,mask


def independent(cmd, mask, n, group):
    assert len(cmd)==len(mask)==(n+7)//8 and mask[:,31:].all()
    y = cmd.copy()
    t = np.arange(len(cmd))
    assert np.array_equal(mask[:,:31],np.broadcast_to(((t%10==0) if group=="M50" else t>=0)[:,None],(len(t),31)))
    if group=="M50":
        for k in range(10,len(cmd),10):
            y[k,:31] = cmd[k-9:k+1,:31].mean(0)
        y[:,:31] = y[t//10*10,:31]
    elif group=="L50":
        a = (t%10)[:,None]/10
        y[:,:31] = (1-a)*cmd[np.maximum(t//10-1,0)*10,:31] + a*cmd[t//10*10,:31]
    else:
        assert group=="C500"
    return y[np.arange(n)//8]


def configure(near):
    if near:
        import closer as experiment
        return experiment
    return sys.modules[__name__]


def trial(args):
    from unittest.mock import patch
    out,case,points,seed,start,near = args
    exp = configure(near)
    b.rr.SEED, b.rr.wide.POINTS = seed,points
    np.random.seed(seed)
    m,_ = b.model()
    tr = b.trajectory(m)
    with (out/(case.key+".log")).open("x") as log:
        def record(*args):
            print(b.now(),*args,file=log,flush=True)
        with b.tl.camera_view(m) as cam:
            e=b.episode(m,tr,b.tl.Sensors(m),cam,case,points,out,start,record,exp.Output)
        b.save(out/(case.key+".json"),e)
        with patch.object(b,"reconstruct",exp.independent):
            v=b.verify(m,tr,out,b.load(out/(case.key+".json")),case.group)
        if "path" in e:
            with np.load(out/e["path"]) as raw:
                step=8 if case.group=="C500" else 80
                x=raw["candidate"][:, :31]
                tx=x[::step//8].copy()
                if case.group=="M50":
                    for i in range(1,len(tx)):
                        tx[i]=x[i*10-9:i*10+1].mean(0)
                sent = np.arange(len(tx))*step
                b.save(out/(case.key+"_tx.json"),dict(step=sent,body=tx))
                v["tx_hash"]=b.audit.sha(out/(case.key+"_tx.json"))
                v["tx_count"]=len(tx)
                if e["lift_start"] is not None:
                    after=sent[sent>e["lift_start"]]
                    v["first_tx_after_trigger"]=int(after[0]) if len(after) else None
        record(e["failures"],v)
        return e,v


def batch(out,plan,points,seed,near,workers=5):
    eps,checks=[],{}
    start=time.monotonic()
    with (out/"run.log").open("x") as log, ProcessPoolExecutor(workers,mp_context=mp.get_context("spawn")) as pool:
        def record(*args):
            print(b.now(),*args,file=log,flush=True)
            print(*args,flush=True)
        record("manifest",b.audit.sha(out/"manifest.json"))
        batches=configure(near).schedule(plan)
        active=set(c.group for c in plan)
        for subset in batches:
            cases=[c for c in subset if c.group in active]
            if not cases:
                continue
            assert time.monotonic()-start < b.BUDGET
            record("start",[c.key for c in cases])
            for e,v in pool.map(trial,[(out,c,points,seed,start,near) for c in cases]):
                eps.append(e)
                checks[e["key"]]=v
                record(e["key"],e["failures"],e.get("last_phase"),e.get("peak_ratio"),e.get("max_feet_mm"))
                b.save(out/"episodes.json",eps)
                b.save(out/"review.json",checks)
                if e["bucket"]=="smoke" and not e["passed"]:
                    active.discard(e["group"])
                assert not any(f.startswith("P") for f in e["failures"])
        done={e["key"]:e for e in eps}
        ordered=[c for c in plan if c.key in done]+[c for c in plan if c.key not in done]
        eps=[done[c.key] for c in ordered if c.key in done]
        b.save(out/"episodes.json",eps)
        result=b.summarize(eps,ordered,"pending")
        result.update(configure(near).decision(eps,plan))
        b.save(out/"metrics.json",result)
        record("finished",result["branch"],time.monotonic()-start)


def schedule(plan):
    return [[c for c in plan if c.bucket=="smoke" and c.arm==a] for a in "AB"]+[
        [c for c in plan if c.bucket!="smoke"]]


def decision(eps,plan):
    good=[g for g in GROUPS if sum(e["passed"] for e in eps if e["group"]==g)==6]
    return dict(branch="C" if "C500" not in good else next((g for g in GROUPS[1:] if g in good),"D"),complete_groups=good)


def preflight():
    assert b.audit.sha(b.SCRIPTS/"body_rate.py") in CONTRACT.read_text()
    prev=next(b.TL00.parent.glob("*_EXP-20261217-TL06_body"))
    assert b.audit.sha(prev/"manifest.json") in CONTRACT.read_text()
    m,names=b.model()
    b.rr.wide.POINTS=b.DESIGN
    checks=b.static(m)
    return m,names,checks


def main():
    m,names,checks=preflight()
    print("preflight OK",flush=True)
    if sys.argv[1]=="static":
        return
    assert sys.argv[1]=="execute"
    out=Path(sys.argv[2]).resolve()
    plan=[b.Case(g,k,a) for k in b.DESIGN for a in ("AB" if k=="smoke" else "B") for g in GROUPS]
    b.freeze(out,CONTRACT,plan,names,checks,[Path(__file__).resolve(),b.ROOT/"tests/table_lift/test_dispatch.py"],
             dict(period_steps=dict(C500=8,M50=80,L50=80),hand_period_steps=8,workers=5))
    batch(out,plan,b.DESIGN,b.SEED,False)


if __name__=="__main__":
    main()
