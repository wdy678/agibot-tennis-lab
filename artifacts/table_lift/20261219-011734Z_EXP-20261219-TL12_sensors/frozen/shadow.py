"""Replay a synchronized sensor recording without importing a robot SDK or sending commands."""
import argparse
import json
from pathlib import Path

import numpy as np
from packet import PacketServo
from reach import path, PREFIX
from wide import baseline, tl
from servo import SKIP, audit
from run import save


def check(m,z):
    names=np.array([m.joint(j).name for j in range(1,48)])
    if not np.array_equal(names,z["joints"]):
        raise ValueError("joint order must match the 47 rows of joint_map.csv")
    n=len(z["time_ns"])
    for k,shape in dict(time_ns=(n,),q=(n,54),v=(n,53),support_N=(n,2),
                        pressure_N=(SKIP*(n-1),3),pressure_ns=(SKIP*(n-1),),
                        xy_m=(2,)).items():
        if z[k].shape!=shape or not np.isfinite(z[k]).all():
            raise ValueError("invalid "+k)
    if n<2 or n>5051 or not np.array_equal(z["time_ns"],np.arange(n)*2000000):
        raise ValueError("expected a synchronized 2 ms time base starting at zero")
    if not np.array_equal(z["pressure_ns"],np.arange(SKIP*(n-1))*250000):
        raise ValueError("expected the preceding eight pressure samples for each tick after zero")
    if np.any(z["support_N"][0]!=0):
        raise ValueError("expected zero support at initialization")
    if (z["q"][:,7:]<m.jnt_range[1:-1,0]).any() or (z["q"][:,7:]>m.jnt_range[1:-1,1]).any():
        raise ValueError("state exceeds model joint bounds")


def replay(m,z):
    check(m,z)
    s=PacketServo(m,"B",dict(xy_m=z["xy_m"]),path(m))
    commands=[]
    for i in range(len(z["time_ns"])):
        j=i*SKIP
        commands.append(s.command(j,z["q"][i],z["v"][i],z["support_N"][i],
                                  z["pressure_N"][max(0,j-SKIP):j]))
    return np.array(commands),None if s.lift is None else PREFIX+s.lift


def example(out,m):
    e=next(r for r in json.loads((out/"episodes.json").read_text()) if r["path"]=="smoke_B.npz")
    assert audit.sha(out/e["path"])==e["sha256"]
    with np.load(out/e["path"]) as z:
        u=z["command"][::SKIP]
        n=len(u)
        count=(n-1)*SKIP
        data=dict(joints=np.array([m.joint(j).name for j in range(1,48)]),time_ns=np.arange(n)*2000000,
                  q=z["qpos"][::SKIP,:54],v=z["qvel"][::SKIP,:53],xy_m=e["observation"]["xy_m"],
                  support_N=np.vstack((np.zeros(2),z["support"][SKIP-1:count:SKIP])),
                  pressure_N=z["force"][:count,tl.TRIPOD],pressure_ns=np.arange(count)*250000)
    p=out/"shadow_input.npz"
    with p.open("xb") as f:
        np.savez_compressed(f,**data)
    with np.load(p,allow_pickle=False) as f:
        data=dict(f)
    simulated,lift=replay(m,data)
    error=abs(simulated-u).max()
    assert error<=1e-9 and lift==e["lift_start"]
    save(out/"shadow_check.json",dict(source=e["path"],source_sha256=e["sha256"],ticks=n,
         input_sha256=audit.sha(p),tool_sha256=audit.sha(Path(__file__)),max_command_error_rad=error,
         lift_step=lift,hardware=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--example",type=Path)
    group.add_argument("--read",type=Path)
    args=parser.parse_args()
    model,_=baseline()
    if args.example:
        example(args.example,model)
    else:
        with np.load(args.read,allow_pickle=False) as f:
            commands,lift=replay(model,dict(f))
        print(json.dumps(dict(ticks=len(commands),lift_step=lift,offline_only=True,
                              max_command_change_rad=float(abs(np.diff(commands,axis=0)).max()))))
