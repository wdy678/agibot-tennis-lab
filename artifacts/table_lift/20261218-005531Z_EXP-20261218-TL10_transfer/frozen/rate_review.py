"""Offline audit of actual body transmissions, contact events and physical state."""
import json
from pathlib import Path
import sys
from collections import Counter
import numpy as np
import body_rate as b


def windows(valid,n):
    sums=np.cumsum(np.r_[0,valid],dtype=np.int64)
    return sums[n:]-sums[:-n]


def review(d):
    man=b.load(d/"manifest.json")
    for group,root in (("snapshot",d),("implementation",b.ROOT),("inputs",b.ROOT)):
        for p,h in man[group].items():
            assert b.audit.sha(root/p)==h,p
    cfg=b.load(d/"frozen/config.json")
    eps=b.load(d/"episodes.json")
    checks=b.load(d/"review.json")
    metrics=b.load(d/"metrics.json")
    planned=[b.Case(**c) for c in man["planned"]]
    done=[e["key"] for e in eps]
    assert len(done)==len(set(done))==metrics["started"]
    assert set(done)==set(checks)
    assert [c.key for c in planned if c.key not in done]==metrics["missing"]
    assert all(e["seed"]==cfg["seed"]==man["seed"] for e in eps)
    assert metrics["groups"]==b.tl.normalized(b.summarize(eps,[c for c in planned if c.key in done]+
            [c for c in planned if c.key not in done],metrics["branch"])["groups"])
    m=b.mj.MjModel.from_binary_path(str(d/"frozen/model.mjb"))
    lim=m.jnt_actfrcrange[m.actuator_trnid[:,0],1]
    sites={}
    pairs={}
    issues=Counter()
    for e in eps:
        name=e["key"]
        g=e["group"]
        xy=cfg["positions_mm"][e["bucket"]]
        assert b.audit.sha(d/e["image"])==e["image_sha"]
        if "path" not in e:
            assert not e["passed"] and e["failures"][0][0] in "KV"
            assert man["preflight"]["stations"][g][e["bucket"]]==e["failures"][0]
            issues[e["failures"][0]]+=1
            continue
        assert b.audit.sha(d/e["path"])==e["sha256"]
        with np.load(d/e["path"]) as ar:
            z={k:ar[k] for k in ("qpos","step","command","candidate","actuator","feet","support",
                                  "force","clearance","forecast","contacts","phase","flags","speed","penetration")}
        q=z["qpos"]
        n=len(q)
        assert np.allclose(q[0,54:56]*1000,np.array(xy)+[660,240],atol=1e-8,rtol=0)
        assert np.array_equal(z["step"],np.arange(n))
        assert abs(q[0,0]-.001*e["advance_mm"]-.0107455492)<1e-7
        assert checks[name]["max_target_error_rad"]<=1e-9 and checks[name]["max_candidate_error_rad"]<=1e-9
        assert checks[name]["mask_ok"] and checks[name]["trigger_ok"] and checks[name]["gate_ok"]
        assert np.array_equal(z["command"][::8,31:],z["candidate"][:,31:])
        c=z["contacts"]
        assert set(map(tuple,np.unique(c[:,1:3].astype(int),axis=0))) <= {
            (0,111),(0,125),(142,126),(142,45),(142,51),(142,63)}
        def normals(geom):
            rows=c[c[:,2]==geom]
            return np.bincount(rows[:,0].astype(int),weights=rows[:,10],minlength=n)
        for k,geom in [(0,111),(1,125)]:
            assert np.allclose(normals(geom),z["support"][:,k],atol=1e-10,rtol=0)
            assert min(windows(normals(geom)>0,200))>=1
        forces=np.array([normals(gid) for gid in [45,51,63]]).T
        assert np.allclose(forces,z["force"][:,[0,1,3]],atol=1e-10,rtol=0)
        feet=np.linalg.norm(z["feet"][:,:,:2]-z["feet"][0,:,:2],axis=2)*1000
        assert feet[200:].max()<=10 and abs(feet.max()-e["max_feet_mm"])<1e-8
        assert min(z["forecast"])>=.002 and z["clearance"].min()>=.002 and not z["flags"][:,2:].any()
        assert abs(np.max(abs(z["actuator"])/lim)-e["peak_ratio"])<1e-9
        xx=z["command"][:,:31]
        period=8 if g=="C500" else 80
        tx=z["candidate"][::period//8,:31].copy()
        if g=="M50":
            for i in range(1,len(tx)):
                tx[i]=z["candidate"][i*10-9:i*10+1,:31].mean(0)
        if "tx_hash" in checks[name]:
            p=d/(name+"_tx.json")
            assert b.audit.sha(p)==checks[name]["tx_hash"]
            sent=b.load(p)
            assert np.array_equal(sent["step"],np.arange(len(tx))*period)
            assert np.array_equal(tx,sent["body"])
        j=np.arange(n)//period
        if g in ("L50",) or g.startswith("G"):
            frac=((np.arange(n)%80)//8)[:,None]/10.
            y=tx[np.maximum(j-1,0)]*(1-frac)+tx[j]*frac
        else:
            y=tx[j]
        err=abs(xx-y).max()
        assert err<=1e-9
        sites[name]=dict(frames=n,sent=len(tx),body_error_rad=err,max_foot_mm=feet.max(),
                         min_clearance_mm=z["clearance"].min()*1000,max_tx_step_rad=np.max(abs(np.diff(tx,axis=0))))
        if not e["passed"]:
            reason=e["failures"][0]
            issues[reason]+=1
            sites[name]["failure"]=reason
            if reason=="W_rest":
                assert z["speed"][-1]>.005
                sites[name].update(speed_at_stop_mm_s=z["speed"][-1]*1000,height_error_mm=(q[-1,56]-.78)*1000)
            elif reason=="E_effort":
                assert np.any(abs(z["actuator"][-1])>lim)
            continue
        assert e["peak_ratio"]<=1
        if e["bucket"]=="smoke":
            if e["arm"]=="A":
                pairs[g]=q[:17601].copy()
            else:
                assert np.array_equal(pairs[g],q[:17601])
        for j in (1600,11200):
            assert z["speed"][j:j+401].max()<=.005
            assert np.abs(q[j:j+401,56]-.78).max()<=1e-5
            assert min(windows(z["flags"][j:j+401,0],20))>=1
        if e["arm"]=="B":
            t=e["lift_start"]
            assert forces[t-199:t+1].min()>=.02
            heights=1000*(q[:,56]-.78)
            probe=heights[t+1600:t+2400]
            assert min(probe)>=7 and max(probe)<=13
            off=e["off"]
            assert not z["flags"][off:,0].any() and forces[off:].sum(1).min()>0
            assert min(windows((forces[off:,0]>=.01)&(forces[off:,1:].max(1)>=.01),80))>=76
            assert n-1-e["hold_start"]==8000 and np.allclose(e["hold_range_mm"],[heights[-8001:].min(),heights[-8001:].max()])
            assert heights[-8001:].min()>=140 and heights[-8001:].max()<=160
            assert e["max_slip_mm"]<=3 and e["max_drift_mm"]<=5 and z["penetration"].max()<=.001
        else:
            assert not z["flags"][:,1].any()
    res=dict(started=len(eps),trajectories=len(sites),frames=sum(e["frames"] for e in sites.values()),
             failures=dict(issues),contacts_and_transmission_checks=True,sites=sites)
    dest=d/"independent.json"
    if dest.exists():
        assert b.load(dest)==b.tl.normalized(res)
    else:
        b.save(dest,res)
    print(d.name,len(eps),len(sites),res["frames"],issues,flush=True)


if __name__=="__main__":
    for s in sys.argv[1:]:
        review(Path(s))
