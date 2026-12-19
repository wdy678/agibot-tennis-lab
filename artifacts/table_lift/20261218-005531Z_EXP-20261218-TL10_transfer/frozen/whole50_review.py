"""Recompute 50 Hz packets, independent receiver and physics gates from archives."""
from pathlib import Path
import sys
import numpy as np

from whole50_run import (b, source, audit, locate, STAMP, XYZ, Whole50, MODES,
                         TRIPOD, PREFIX, save, context, ROOT)
from run import SENSE


def hashes(out):
    man=b.load(out/"manifest.json")
    for key,root in (("inputs",ROOT),("implementation",ROOT),("snapshot",out)):
        for p,h in man[key].items():
            assert audit.sha(root/p)==h,p
    return man


def review_one(out,e,m,tr,points):
    context(e["seed"],points)
    obs=locate(e["cdr"],STAMP,tr(0.))
    assert obs==e["observation"] and e["advance_mm"]==10
    xy=XYZ[:2]+np.array(points[e["bucket"]])*.001
    error=1000*np.linalg.norm(obs["xy_m"]+np.array([.01,0])-xy)
    assert abs(error-e["localization_mm"])<1e-8
    if error>.5:
        assert e["failures"]==["V_accuracy"] and not e["passed"]
        return dict(failures=e["failures"])
    try:
        s=Whole50(m,e["arm"],obs,tr,e["group"])
    except (AssertionError,np.linalg.LinAlgError):
        assert e["failures"]==["K_ik"] and not e["passed"] and "path" not in e
        return dict(failures=e["failures"])
    assert audit.sha(out/e["path"])==e["sha256"]
    with np.load(out/e["path"]) as zf:
        z=dict(zf)
    q=z["qpos"]
    n=len(q)
    assert np.allclose(q[0,54:56],xy,atol=1e-10,rtol=0)
    assert np.allclose(q[0,:54],tr(0.)+np.r_[.01,np.zeros(53)],atol=1e-9,rtol=0)
    ticks=np.arange(0,n,80)
    assert np.array_equal(ticks,z["ticks"]) and len(ticks)==len(z["tx"])==e["tx_count"]
    packets=np.column_stack((q[ticks,:54],z["qvel"][ticks,:53],
                             np.vstack([np.zeros(2),z["support"][ticks[1:]-1]]),
                             np.vstack([np.zeros(3),z["force"][ticks[1:]-1][:,TRIPOD]])))
    packets[:,0]-=.01
    assert packets.shape==(len(ticks),112) and np.array_equal(packets,z["packets"])
    tx=np.stack([s.command(int(i),p[:54],p[54:107],p[107:109],p[109:]) for i,p in zip(ticks,packets)])
    cmd_error=np.abs(tx-z["tx"]).max()
    j=np.arange(n)//80
    if MODES[e["group"]][1]:
        u=(np.arange(n)%80//8)[:,None]*.1
        rx=tx[j]*u+tx[np.maximum(j-1,0)]*(1-u)
    else:
        rx=tx[j]
    rx_error=np.abs(rx-z["command"]).max()
    assert max(cmd_error,rx_error)<=1e-9
    assert e["controller_lift"]==(s.lift+PREFIX if s.lift is not None else None)
    assert np.array_equal(e["limited_counts"],s.limited)
    # Recompute normal loads without using the saved sensor classifier output.
    contacts=z["contacts"]
    ids=contacts[:,1:3].astype(int)
    def loads(g1,g2):
        pick=(((ids[:,0]==g1)&np.isin(ids[:,1],g2))|((ids[:,1]==g1)&np.isin(ids[:,0],g2)))
        a=contacts[pick]
        return np.bincount(a[:,0].astype(int),weights=np.maximum(a[:,10],0.),minlength=n)
    sensors=b.tl.Sensors(m)
    for j,body in enumerate(sensors.feet):
        np.testing.assert_allclose(loads(sensors.floor,np.flatnonzero(m.geom_bodyid==body)),
                                   z["support"][:,j],atol=1e-9,rtol=0)
    for j in range(6):
        np.testing.assert_allclose(loads(sensors.ball,[g for g,p in sensors.part.items() if p==j]),
                                   z["force"][:,j],atol=1e-9,rtol=0)
    limit=m.jnt_actfrcrange[m.actuator_trnid[:,0],1]
    assert abs(np.max(abs(z["actuator"])/limit)-e["peak_ratio"])<1e-9
    gate=b.rr.Sequence(e["arm"])
    shift=q[0,54:57]-XYZ
    for i in range(n):
        stop=b.check_step(gate,i,{k:z[k][i] for k in SENSE},shift,z["actuator"][i],limit)
        assert stop==(i==n-1) and gate.stage==z["phase"][i]
    stats=b.rr.stats(z,e["bucket"],e["arm"],gate)
    if e["arm"]=="B" and e["controller_lift"] is not None and (
        stats["lift_start"] is None or e["controller_lift"]<stats["lift_start"]):
        stats.update(passed=False,failures=stats["failures"]+["G_sample_early"])
    if stats["passed"] and e["controller_lift"] is None:
        stats.update(passed=False,failures=["G_no_command"])
    for k,v in b.tl.normalized(stats).items():
        assert e[k]==v,(e["key"],k,e[k],v)
    return dict(frames=n,tx=len(tx),command_error_rad=cmd_error,applied_error_rad=rx_error,
                lift=e["controller_lift"],gate_lift=e["lift_start"],failures=e["failures"],
                feet_max_mm=max(stats["foot_max_mm"]),forecast_mm=z["forecast"].min()*1000,
                supported_contact_check=True)


if __name__=="__main__":
    out=Path(sys.argv[1]).resolve()
    man=hashes(out)
    pts=b.load(out/"frozen/config.json")["points_mm"]
    m,_=source()
    tr=b.trajectory(m)
    eps=b.load(out/"episodes.json")
    checks={e["key"]:review_one(out,e,m,tr,pts) for e in eps}
    planned=[b.Case(**c).key for c in man["planned"]]
    assert len(eps)==len(checks)
    expected=dict(passed=[e["key"] for e in eps if e["passed"]],missing=[c for c in planned if c not in checks],
                  branch="S" if any(e["arm"]=="B" and e["passed"] for e in eps) else "F")
    assert b.load(out/"metrics.json")==expected
    if (out/"review.json").exists():
        assert b.load(out/"review.json")==b.tl.normalized(checks)
    else:
        save(out/"review.json",checks)
    print(checks)
