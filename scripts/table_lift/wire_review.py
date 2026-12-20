"""Offline audit of packet replay, received targets, contacts, gates and joint limits."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import importlib
import numpy as np
import pair_screen as r
from pair_screen import w, audit, ROOT, STEP, PERIOD, SENSE, TRIPOD, same_messages, save


def load_runner(module):
    if module != "pair_screen":
        importlib.import_module(module).install()


def review(data):
    out,module,j,e = data
    load_runner(module)
    assert e == w.b.load(out/(j["key"]+".json"))
    path=out/e["path"]
    assert path.name==j["key"]+".npz" and audit.sha(path)==e["sha256"]
    m,_=w.source()
    tr=w.b.trajectory(m)
    d,f,pair,obs,err,s=r.start(m,tr,j)
    assert obs==e["observation"] and same_messages(pair,e["cdr"]) and abs(e["localization_mm"]-err)<1e-9
    with np.load(path) as a:
        z=dict(a)
    q,v=z["qpos"],z["qvel"]
    np.testing.assert_allclose(q[0],d.qpos,atol=2e-7,rtol=0)
    n=len(q)
    target=j["domain"]=="P"
    ticks=np.arange(0,n,PERIOD)
    np.testing.assert_array_equal(ticks,z["ticks"])
    tx=[]
    for t,i in enumerate(ticks):
        u=i if target else i-1
        pkt=f.sample(i,q[i],v[i],z["support"][u] if i else np.zeros(2),z["force"][u] if i else np.zeros(6))
        np.testing.assert_array_equal(np.concatenate(pkt[1:]),z["packets"][t])
        tx.append(s.command(*pkt))
    tx=np.array(tx)
    error=abs(tx-z["tx"]).max()
    # Independent reconstruction from archived packets at actual arrival boundaries.
    ids=m.actuator_trnid[:,0]
    received=[]
    arrivals=[]
    for k,cmd in enumerate(tx):
        at=k*PERIOD+f.delay if k else 0
        if k in f.drops or at>=n:
            continue
        if hasattr(f, "fraction"):
            packet=z["packets"][at//PERIOD]
            x=packet[m.jnt_qposadr[ids]]
            dx=packet[54+m.jnt_dofadr[ids]]
            kp=m.actuator_gainprm[:,0]
            torque=kp*(cmd-x)+m.actuator_biasprm[:,2]*dx
            bound=m.jnt_actfrcrange[ids,1]*f.fraction
            cmd=cmd+(np.clip(torque,-bound,bound)-torque)/kp
            if received:
                for joint in (35,38):
                    old=received[-1][joint]
                    cmd[joint]=np.clip(cmd[joint],old-f.cap,old+f.cap)
            cmd=np.clip(cmd,*f.limits.T)
        arrivals.append(at)
        received.append(cmd)
    delivered=np.repeat(received,np.diff(arrivals+[n]),axis=0)
    if f.joint:
        delivered=np.clip(delivered+f.offset,*f.limits.T)
    application=abs(delivered-z["command"]).max()
    assert max(error,application)<1e-9
    ids=m.actuator_trnid[:,0]
    request=(z["command"]-q[:,m.jnt_qposadr[ids]])*m.actuator_gainprm[:,0]+v[:,m.jnt_dofadr[ids]]*m.actuator_biasprm[:,2]
    np.testing.assert_allclose(request,z["actuator"],atol=1e-9,rtol=0)
    contacts=z["contacts"]
    if target:
        projected=abs((contacts[:,7:10]*contacts[:,11:]).sum(1))/STEP
        np.testing.assert_allclose(projected,contacts[:,10],rtol=2e-5,atol=1e-6)
    sides=contacts[:,1:3].astype(int)
    def force(one,others):
        use=(((sides[:,0]==one)&np.isin(sides[:,1],others))|((sides[:,1]==one)&np.isin(sides[:,0],others)))
        c=contacts[use]
        return np.bincount(c[:,0].astype(int),weights=np.maximum(0,c[:,10]),minlength=n)
    sn=r.Sensors(m)
    for i,body in enumerate(sn.feet):
        np.testing.assert_allclose(force(sn.floor,np.flatnonzero(m.geom_bodyid==body)),z["support"][:,i],atol=1e-9,rtol=0)
    for i in range(6):
        np.testing.assert_allclose(force(sn.ball,[g for g,k in sn.part.items() if k==i]),z["force"][:,i],atol=1e-9,rtol=0)
    gate=w.b.rr.Sequence(j["arm"])
    shift=np.r_[r.POINTS[j["bucket"]],0]*.001
    for i in range(n):
        done=w.b.check_step(gate,i,{key:z[key][i] for key in SENSE},shift,z["actuator"][i],m.jnt_actfrcrange[ids,1])
        assert done==(i==n-1) and gate.stage==z["phase"][i]
    stats=r.describe(m,z,j,gate,s)
    assert all(e[k]==val for k,val in w.b.tl.normalized(stats).items())
    return dict(frames=n,packets=len(ticks),command_error_rad=error,applied_error_rad=application,
                peak_ratio=e["peak_ratio"],peak_speed=e["max_speed_ratio"],failed=e["failures"],safe_pass=e["safe_pass"])


def verify(out,module):
    load_runner(module)
    m=w.b.load(out/"manifest.json")
    for f,h in m["inputs"].items():
        assert audit.sha(ROOT/f)==h, f
    for f,h in m["implementation"].items():
        assert audit.sha(ROOT/f)==h==audit.sha(out/"frozen"/f),f
    assert audit.sha(out/"frozen/config.json")==m["config_sha"]
    assert w.b.load(out/"frozen/config.json")==m["config"]
    groups=r.batches()
    assert m["config"]["batches"]==groups and m["seed"]==r.SEED
    jobs=sum(groups,[])
    eps=w.b.load(out/"episodes.json")
    assert [e["key"] for e in eps]==[j["key"] for j in jobs[:len(eps)]]
    assert len(eps)==len(jobs) or not r.advance(eps)
    assert r.metrics(eps,groups)==w.b.load(out/"metrics.json")
    with ProcessPoolExecutor(5) as pool:
        rows=list(pool.map(review,[(out,module,j,e) for j,e in zip(jobs,eps)]))
    result=dict(episodes={e["key"]:x for e,x in zip(eps,rows)},
                frames=sum(x["frames"] for x in rows),ticks=sum(x["packets"] for x in rows),
                verifier_sha=audit.sha(Path(__file__)),episodes_sha=audit.sha(out/"episodes.json"))
    path=out/"review.json"
    if not path.exists():
        save(path,result)
    assert w.b.tl.normalized(result)==w.b.load(path)
    print("checked",len(eps),result["frames"],result["ticks"])


if __name__=="__main__":
    verify(Path(sys.argv[1]).resolve(),sys.argv[2] if len(sys.argv)>2 else "pair_screen")
