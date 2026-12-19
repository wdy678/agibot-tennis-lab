"""TL05. Adapt the unmodified TL04 sampler to the offline packet controller."""
import json
import sys
from collections import deque
from unittest.mock import patch
import numpy as np
import reach_run as rr
from reach import path as trajectory, PREFIX
from packet import PacketServo, RAMP
from servo import SKIP, audit, ROOT, TL00
from wide import tl, run, POINTS, SCRIPTS, baseline
from run import save

SEED=1261705
DESIGN={b:xy for b,xy in POINTS.items() if b=="smoke" or "_" in b}
BASE=TL00.parent/"20261216-172619Z_EXP-20261217-TL04_reach"


def static(m):
    assert audit.sha(BASE/"manifest.json")=="a0178d750c96e21579aefd105af7aefa0417d78f064ed1ab5e6c174c28c020e8"
    ref=json.loads((BASE/"manifest.json").read_text())
    assert all(audit.sha(ROOT/p)==h for p,h in ref["implementation"].items())
    assert np.all(m.actuator_gear[:,0]==1) and np.all(m.jnt_actfrclimited[m.actuator_trnid[:,0]])
    return rr.static(m)


def episode(m,sensor,renderer,bucket,arm,out,start,log):
    window=deque(maxlen=SKIP)
    original=sensor.read

    def sample(data):
        row,pairs=original(data)
        window.append(row["force"][tl.TRIPOD])
        return row,pairs

    class Adapter(PacketServo):
        def control(self,d,step,lift_step,feet_N,load):
            packet=np.array(window).reshape(-1,3)
            command=self.command(step,d.qpos[:54].copy(),d.qvel[:53].copy(),feet_N,packet)
            # The evaluator is a separate observer, never the command source.
            assert self.lift==lift_step
            return command

    with patch.object(sensor,"read",sample), patch.object(rr,"ReachServo",Adapter):
        return rr.episode(m,sensor,renderer,bucket,arm,out,start,log)


def verify(out):
    rr.verify(out)
    m,_=baseline()
    tr=trajectory(m)
    lim=m.jnt_actfrcrange[m.actuator_trnid[:,0],1]
    entries={}
    for e in json.loads((out/"episodes.json").read_text()):
        if not e.get("path"):
            continue
        s=PacketServo(m,e["arm"],e["observation"],tr)
        with np.load(out/e["path"]) as z:
            q,v,sup,f,u,a=(z[k] for k in ("qpos","qvel","support","force","command","actuator"))
        errors=[]
        for i in range(0,len(q),SKIP):
            support=sup[i-1] if i else np.zeros(2)
            cmd=s.command(i,q[i,:54].copy(),v[i,:53].copy(),support,f[max(0,i-SKIP):i,tl.TRIPOD])
            errors.append(np.max(abs(cmd-u[i:min(i+SKIP,len(u))])))
        lift=None if s.lift is None else s.lift+PREFIX
        entries[e["path"]]=dict(peak_ratio=np.max(abs(a)/lim),exceed_steps=int((abs(a)>lim).any(1).sum()),
                               peak_command_error_rad=max(errors),lift_matches=lift==e["lift_start"],
                               ticks=len(errors))
    result=tl.aggregate(json.loads((out/"episodes.json").read_text()))
    if result["branch"]=="S" and not all(r["peak_command_error_rad"]<=1e-9 and r["lift_matches"] and
                                         r["exceed_steps"]==0 for r in entries.values()):
        result["branch"]="E"
    report=dict(branch=result["branch"],episodes=entries)
    p=out/"packet_review.json"
    if p.exists():
        assert json.loads(p.read_text())==tl.normalized(report)
    else:
        save(p,report)
    print(report)


if __name__=="__main__":
    rr.SEED=SEED
    rr.wide.POINTS=DESIGN
    run(sys.modules[__name__],"EXP-20261217-TL05-packet",DESIGN,SEED,
        [SCRIPTS/n for n in ("reach.py","reach_run.py","packet.py","packet_run.py")]+
        [ROOT/"tests/table_lift/test_packet.py"],dict(stand_s=rr.REST_S,reach_s=rr.REACH_S,
        prefix_steps=PREFIX,trim_ramp_s=RAMP,ball_height_feedback=False,
        base_manifest_sha256=audit.sha(BASE/"manifest.json")),static,rr.PHASES)
