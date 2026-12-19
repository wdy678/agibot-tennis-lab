"""Compare recorded physical steps, URDF limits and the local sim2sim bus. No hardware I/O."""
import csv
import json
from pathlib import Path
import sys
import zipfile
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import yaml

from servo import ROOT, audit, STEP
from run import save

ORDER=ROOT/"config/joint_order_agibot_a3.yaml"
BUS=ROOT/"deploy/src/models/bin/cfg/a3_pingpong_iceoryx_cfg.yaml"


def load_json(p):
    return json.loads(p.read_text())


def mapping(m):
    with zipfile.ZipFile(audit.BUNDLE) as bundle:
        urdf,=[p for p in bundle.namelist() if p.endswith(".urdf")]
        xml=ET.fromstring(bundle.read(urdf))
    bus=yaml.safe_load(BUS.read_text())["MujocoSimModule"]
    joints={j["bind_joint"]:group["topic"] for group in bus["subscriber_options"] for j in group["options"]["joints"]}
    states={j["bind_joint"]:group["topic"] for group in bus["publisher_options"] if group["type"]=="joint_sensor"
            for j in group["options"]["joints"]}
    aids={j:i for i,j in enumerate(m.actuator_trnid[:,0])}
    rows=[]
    for j in range(1,m.njnt-1):
        name=m.joint(j).name
        spec=xml.find(f'joint[@name="{name}"]')
        limit=spec.find("limit")
        mimic=spec.find("mimic")
        assert (j not in aids)==(mimic is not None)
        rows.append(dict(name=name,qpos=int(m.jnt_qposadr[j]),qvel=int(m.jnt_dofadr[j]),
                    sim_actuator=aids.get(j),sim_command=joints.get(name),sim_state=states.get(name),
                    coupled_to=mimic.get("joint") if mimic is not None else None,
                    ratio=float(mimic.get("multiplier")) if mimic is not None else None,
                    **{k:float(limit.get(k)) for k in ("lower","upper","effort","velocity")}))
    active=sorted((r for r in rows if r["sim_actuator"] is not None),key=lambda r:r["sim_actuator"])
    order=[r["name"] for r in active]
    assert len(set(order))==41 and len(rows)==47 and (m.actuator_gear[:,0]==1).all()
    return rows,active,dict(body_order_matches=order[:31]==yaml.safe_load(ORDER.read_text())["joint_order"],
          sim_model=bus["simulation_model_path"],missing_commands=sorted(set(order)-set(joints)),
          missing_states=sorted(set(order)-set(states)),
          publishers=[(g["topic"],g["frequency"]) for g in bus["publisher_options"]])


def audit_one(out):
    man=load_json(out/"manifest.json")
    assert all(audit.sha(out/p)==h for p,h in man["snapshot"].items())
    m=mj.MjModel.from_binary_path(str(out/"frozen/model.mjb"))
    allj,active,interface=mapping(m)
    for name,rows in (("joint_map.csv",allj),):
        path=out/name
        if not path.exists():
            with path.open("x") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    def fields(rows,k):
        return np.asarray([r[k] for r in rows])
    names=fields(active,"name")
    v=fields(allj,"velocity")
    effort=fields(active,"effort")
    records={}
    for e in load_json(out/"episodes.json"):
        source=out/e["path"]
        assert audit.sha(source)==e["sha256"]
        with np.load(source) as z:
            q=z["qpos"][:,fields(allj,"qpos")]
            dq=z["qvel"][:,fields(allj,"qvel")]
            a=z["actuator"]
            u=z["command"][::8]
            force=z["force"][:,[0,1,3]]
        def peak(value,cols=names):
            t,j=np.unravel_index(value.argmax(),value.shape)
            return dict(joint=cols[j],step=int(t),value=float(value[t,j]))
        ratio=abs(a)/effort
        limit=np.maximum(fields(allj,"lower")-q,q-fields(allj,"upper"))
        wr=list(names).index("left_wrist_yaw_joint")
        item=dict(frames=len(q),max_effort_ratio=peak(ratio),
                  effort_over_steps=int(np.any(ratio>1,axis=1).sum()),
                  effort_over_joints=names[np.any(ratio>1,axis=0)].tolist(),
                  wrist_peak_Nm=float(abs(a[:,wr]).max()),
                  wrist_handover_Nm=float(a[9600,wr]),wrist_jump_rad=float(abs(u[1200,wr]-u[1199,wr])),
                  velocity_ratio=peak(abs(dq)/v,fields(allj,"name")),
                  position_margin_rad=-float(limit.max()),
                  cmd_velocity_ratio=float((abs(np.diff(u,axis=0))/(.002*fields(active,"velocity"))).max()),
                  peak_requests_Nm=abs(a).max(0).tolist(),
                  peak_speeds_rad_s=abs(dq).max(0).tolist())
        if e["arm"]=="B":
            item["hold_mean_force_N"]=force[e["hold_start"]:].mean(0).tolist()
            # Pure signal timing diagnostic. Never feed these samples back into the simulator.
            item["subsample_trigger_delta_ms"]={}
            for rate in [4000,500,250,100]:
                stride=4000//rate
                n=rate//20
                delays=[]
                for phase in range(stride):
                    ok=(force[phase::stride]>=.02).all(1)
                    c=np.cumsum(np.r_[0,ok],dtype=np.int64)
                    idx=np.flatnonzero(c[n:]-c[:-n]==n)
                    if idx.size:
                        tick=phase+(idx[0]+n-1)*stride
                        delays.append((int(tick)-e["lift_start"])*STEP*1000)
                item["subsample_trigger_delta_ms"][str(rate)]=dict(phases=stride,found=len(delays),
                      earliest_ms=min(delays,default=None),latest_ms=max(delays,default=None))
        records[e["path"]]=item
    result=dict(inputs={str(p):audit.sha(p) for p in (ORDER,BUS,audit.BUNDLE,out/"manifest.json",
                out/"joint_map.csv",out/"episodes.json",Path(__file__))},interface=interface,
                actuator_order=names.tolist(),joint_order=fields(allj,"name").tolist(),records=records)
    dest=out/"transfer.json"
    if not dest.exists():
        save(dest,result)
    assert load_json(dest)==json.loads(json.dumps(result))
    for k in ("wrist_peak_Nm","wrist_handover_Nm","wrist_jump_rad","effort_over_steps",
              "cmd_velocity_ratio","position_margin_rad"):
        print(k,min(r[k] for r in records.values()),max(r[k] for r in records.values()))
    for k in ("max_effort_ratio","velocity_ratio"):
        print(k,max((r[k] for r in records.values()),key=lambda x:x["value"]))
    print(interface)
    print("sum",sum(r["frames"] for r in records.values()))
    print("trigger",records["smoke_B.npz"]["subsample_trigger_delta_ms"])


if __name__=="__main__":
    for p in sys.argv[1:]:
        audit_one(Path(p).resolve())
