"""Post-run only. Check model limits, missing interfaces and the static-ball failures."""
from pathlib import Path
import sys
import numpy as np
import transfer50 as t
from transfer_audit import mapping, BUS
from run import save


def inspect(out):
    m,names=t.w.source()
    allj,active,interface=mapping(m)
    assert names==[r["name"] for r in active]
    def field(key):
        return np.array([r[key] for r in allj])
    records={}
    for e in t.b.load(out/"episodes.json"):
        if "path" not in e:
            continue
        assert t.audit.sha(out/e["path"])==e["sha256"]
        with np.load(out/e["path"]) as z:
            qpos=z["qpos"]
            qvel=z["qvel"]
            q=qpos[:,field("qpos")]
            v=qvel[:,field("qvel")]
            margin=np.minimum(q-field("lower"),field("upper")-q)
            k,j=np.unravel_index(margin.argmin(),margin.shape)
            speed=abs(v)/field("velocity")
            a,h=np.unravel_index(speed.argmax(),speed.shape)
            force=z["force"]
            r=dict(position_margin_rad=margin[k,j],pos_joint=allj[j]["name"],pos_step=k,
                   speed_ratio=speed[a,h],speed_joint=allj[h]["name"],speed_step=a,
                   position_exceed_frames=(margin<0).any(axis=1).sum(),
                   velocity_exceed_frames=(speed>1).any(axis=1).sum(),
                   hand_table_frames=z["flags"][:,2].sum(),hold_force_mean_N=None)
            np.testing.assert_allclose(np.linalg.norm(qvel[:,53:56],axis=1),z["speed"],rtol=0,atol=1e-12)
            if e.get("hold_start") is not None and e["arm"]=="B":
                r["hold_force_mean_N"]=force[e["hold_start"]:][:,[0,1,3]].mean(0)
                r["trigger_lag_ms"]=(e["controller_lift"]-e["lift_start"])*.25
            if e["failures"]==["W_rest"]:
                r["rest"]=dict(t_s=z["time"][-1],speed_mm_s=1000*qvel[-1,53:56],
                     ball_delta_mm=1000*(qpos[-1,54:57]-qpos[0,54:57]),flags=z["flags"][-1],
                     hand_ball_frames=z["flags"][:,1].sum(),foot_mm=e["max_feet_mm"])
            records[e["key"]]=r
    outdata=dict(interface=interface,records=records,inputs={str(p):t.audit.sha(p) for p in
        [BUS,t.audit.BUNDLE,Path(__file__),out/"episodes.json",out/"review.json",t.SCRIPTS/"transfer_audit.py"]})
    p=out/"diagnostics.json"
    if not p.exists():
        save(p,outdata)
    assert t.b.load(p)==t.b.tl.normalized(outdata)
    for g in "ST":
        entries=[(k,v) for k,v in records.items() if k.startswith(g)]
        print(g,len(entries),"position",min((v["position_margin_rad"],k,v["pos_joint"]) for k,v in entries),
              "speed",max((v["speed_ratio"],k,v["speed_joint"]) for k,v in entries))
        for k in ("position_exceed_frames","velocity_exceed_frames","hand_table_frames"):
            print(k,sum(v[k] for _,v in entries))
        print("rest",[(k,round(v["rest"]["speed_mm_s"][2],5)) for k,v in entries if "rest" in v])
    return outdata


if __name__=="__main__":
    inspect(Path(sys.argv[1]).resolve())
