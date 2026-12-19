"""Independent checks on TL03–05 raw contacts. No integration or calls to Gate."""
from pathlib import Path
import json
import sys
import numpy as np
import mujoco as mj

D = Path(sys.argv[1])
model = mj.MjModel.from_binary_path(str(D/"frozen/model.mjb"))
assert model.neq==6 and all(model.eq_type==mj.mjtEq.mjEQ_JOINT)
assert model.geom("pp_top").id==126 and model.geom("pingpong_ball").id==142
assert [model.body(model.geom_bodyid[g]).name for g in (45,51,63)] == [
    "L_thumb_dip_link","L_index_dip_link","L_ring_dip_link"]
summary = {}


def windows(x, n):
    sums = np.cumsum(np.r_[0,x],dtype=np.int64)
    return sums[n:]-sums[:-n]


manifest=json.loads((D/"manifest.json").read_text())
config=json.loads((D/"frozen/config.json").read_text())
prefix=config.get("prefix_steps",0)
positions={k:np.array(v)+[660,240] for k,v in config["positions_mm"].items()}
episodes=json.loads((D/"episodes.json").read_text())
assert [[e["bucket"],e["arm"]] for e in episodes]==manifest["planned"]
assert all(e["seed"]==manifest["seed"] for e in episodes)
assert len(set(map(tuple,positions.values())))==len(positions)
first=None
for bucket,xy_mm in positions.items():
    for arm in ("AB" if bucket=="smoke" else "B"):
        key = bucket+"_"+arm
        with np.load(D/(key+".npz")) as raw:
            z = dict(raw)
        q = z["qpos"]
        n = len(q)
        assert np.array_equal(q[:,54:57],z["ball"])
        assert np.array_equal(np.arange(n),z["step"])
        if first is None:
            first=q[0,:54].copy()
        assert np.array_equal(first,q[0,:54])
        assert np.allclose(q[0,54:56]*1000,xy_mm,atol=1e-8,rtol=0)
        assert np.linalg.norm(z["commanded_center"][prefix+8000,:2]*1000-xy_mm)<=.5
        if arm=="A":
            reference=q[:prefix+8001].copy()
        elif bucket=="smoke":
            assert np.array_equal(reference,q[:prefix+8001])
        contacts = z["contacts"]
        assert np.array_equal(z["ncon"],np.bincount(contacts[:,0].astype(int),minlength=n))
        allowed = {(0,111),(0,125),(142,126)}
        if arm=="B":
            allowed |= {(142,45),(142,51),(142,63)}
        assert set(map(tuple,contacts[:,1:3].astype(int)))==allowed
        def normals(g):
            rows=contacts[contacts[:,2]==g]
            return np.bincount(rows[:,0].astype(int),rows[:,10],minlength=n)
        tab = np.zeros(n,dtype=bool)
        tab[contacts[contacts[:,2]==126,0].astype(int)] = True
        assert np.array_equal(z["flags"][:,0],tab)
        assert z["clearance"].min()>=.002 and z["forecast"].min()>=.002
        feet=1000*np.linalg.norm(z["feet"][:,:,:2]-z["feet"][0,:,:2],axis=2)
        for g in [111,125]:
            assert min(windows(normals(g)>0,200))>=1
        assert feet[200:].max()<=10
        rest=slice(prefix+1600,prefix+2001)
        h=1000*(q[:,56]-.780)
        xy=1000*np.linalg.norm(q[:,54:56]-q[0,54:56],axis=1)
        assert min(windows(tab[rest],20))>=1 and max(abs(h[rest]))<=.01
        assert max(np.linalg.norm(z["qvel"][rest,53:56],axis=1))<=.005
        if prefix:
            assert z["wrist"][0,0]<=.20 and np.array_equal(q[0,3:7],[1,0,0,0])
            assert max(xy[:prefix])<=2 and not z["flags"][:prefix,1].any()
            assert min(windows(tab[1600:2001],20))>=1 and max(abs(h[1600:2001]))<=.01
            assert max(np.linalg.norm(z["qvel"][1600:2001,53:56],axis=1))<=.005
        result=dict(frames=n,min_forecast_mm=z["forecast"].min()*1000,
                    min_palm_mm=z["clearance"][:,5].min()*1000,min_clearance_mm=1000*z["clearance"][:,:5].min(),
                    foot_max_mm=feet.max(),wrist_end_offset_nominal_mm=1000*np.linalg.norm(
                        z["wrist"][prefix+8000]-z["wrist_goals"][1]),height_final_mm=h[-1],
                    hand_table_contact_steps=0,contact_pairs=sorted(allowed))
        if arm=="B":
            force=np.stack([normals(g) for g in [45,51,63]],axis=1)
            assert np.allclose(force,z["force"][:,[0,1,3]],rtol=0,atol=1e-12)
            assert np.max(force[rest])==0 and z["penetration"].max()<=.001
            lift=int(np.where(z["phase"]==3)[0][0])
            assert min(force[lift-199:lift+1].ravel())>=.02
            assert max(xy[:lift+1])<=5
            off=int(np.where((h>2)&~tab)[0][0])
            assert lift<off and not any(tab[off:])
            assert min(force[off:].sum(1))>0
            dual=(force[off:,0]>=.01)&(force[off:,1:].max(1)>=.01)
            assert min(windows(dual,80))>=76
            probe=h[lift+1600:lift+2400]
            assert len(probe)==800 and min(probe)>=7 and max(probe)<=13
            start=int(np.where(z["phase"]==7)[0][0])
            assert prefix+8000<=lift<=prefix+12000 and n-1-start==8000 and 8800<=start-lift<=10800
            hold=h[start:]
            assert min(hold)>=140 and max(hold)<=160
            pos=q[start:,54:57]
            local=((pos-z["palm"][start:])[:,None,:]@z["rotation"][start:].reshape(-1,3,3))[:,0,:]
            slip=max(np.linalg.norm(local-local[0],axis=1))*1000
            drift=max(np.linalg.norm(pos[:,:2]-pos[0,:2],axis=1))*1000
            assert slip<=3 and drift<=5
            result.update(hold_range_mm=[min(hold),max(hold)],probe_range_mm=[min(probe),max(probe)],
                          off_step=off,hold_start=start,hold_s=(n-1-start)/4000,slip_mm=slip,
                          horizontal_drift_mm=drift,minimum_paired_fraction=min(windows(dual,80))/80,
                          mean_hold_force_N=force[start:].mean(axis=0),prelift_xy_mm=max(xy[:lift+1]),
                          min_three_force_after_lift_N=force[off:].min())
        else:
            assert max(xy)<=2 and n==prefix+28801
        result["wrist_start_mm"]=z["wrist"][0]*1000
        result["wrist_at_reach_mm"]=z["wrist"][prefix]*1000
        summary[key]=result
        print(key,n,round(result["min_clearance_mm"],4),result.get("hold_range_mm"))
data=json.dumps(summary,indent=2,allow_nan=False,default=lambda v:v.tolist())+"\n"
path=D/"review.json"
if path.exists():
    assert data==path.read_text()
else:
    path.write_text(data)

