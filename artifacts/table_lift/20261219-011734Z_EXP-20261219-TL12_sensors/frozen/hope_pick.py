"""Offline /ball/point and /P1/pose after HOPE's adapter. No DDS participant."""
import base64
import gzip
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from geometry_msgs.msg import PointStamped, PoseStamped
from rclpy.serialization import deserialize_message, serialize_message

TYPES = {"/ball/point": PointStamped, "/P1/pose": PoseStamped}
ORIGIN = np.array([.6, .7625, .76])  # HOPE near corner in MuJoCo
STAMP = 1000000000


def synthetic(ball, base, bias_mm=(0.,0.), stamp=STAMP):
    """Sensor side only. P1 is already offset-corrected by the upstream adapter."""
    records = []
    for topic, cls in TYPES.items():
        msg = cls()
        msg.header.frame_id = "world"
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 10**9)
        if cls is PointStamped:
            p = msg.point
            xyz = ball - ORIGIN + np.r_[bias_mm, 0.]*.001
        else:
            p = msg.pose.position
            xyz = base[:3] - ORIGIN
            q = msg.pose.orientation
            q.w, q.x, q.y, q.z = map(float,base[3:7])
        p.x, p.y, p.z = map(float,xyz)
        records.append(dict(topic=topic, m=dict(cdr_base64=base64.b64encode(serialize_message(msg)).decode())))
    return records


def decode(record):
    topic = record.get("topic",record.get("m",{}).get("topic"))
    if topic not in TYPES:
        raise ValueError("unknown topic")
    msg = deserialize_message(base64.b64decode(record["m"]["cdr_base64"],validate=True), TYPES[topic])
    s = msg.header.stamp
    if msg.header.frame_id != "world" or s.sec < 0 or s.nanosec >= 10**9:
        raise ValueError("invalid frame or clock")
    return topic, s.sec*10**9+s.nanosec, msg


def locate(pair, now_ns, nominal_base):
    if len(pair)!=2:
        raise ValueError("expected one ball and one base pose")
    messages = {topic:(t,msg) for topic,t,msg in map(decode,pair)}
    if set(messages)!=set(TYPES):
        raise ValueError("missing pose or point")
    tb, ball = messages["/ball/point"]
    tp, robot = messages["/P1/pose"]
    if min(tb,tp)<=0 or abs(tb-tp)>20000000 or any(not -10000000<=now_ns-t<=100000000 for t in (tb,tp)):
        raise ValueError("stale, future or unsynchronized pair")
    def xyz(p):
        return np.array([p.x,p.y,p.z])
    p, b = xyz(ball.point), xyz(robot.pose.position)
    q = robot.pose.orientation
    quat = [q.x,q.y,q.z,q.w]
    if not np.isfinite(np.r_[p,b,quat]).all() or abs(np.linalg.norm(quat)-1)>1e-5:
        raise ValueError("invalid pose")
    if not (0<=p[0]<=2.74 and -1.525<=p[1]<=0 and abs(p[2]-.020)<=.003):
        raise ValueError("point outside resting plane")
    # Standing reference has identity orientation. A separate physical extrinsic
    # is required if P1 denotes anything other than the initial pelvis frame.
    local = nominal_base[:3] + Rotation.from_quat(quat).inv().apply(p-b)
    return dict(xy_m=local[:2].tolist(),world_m=p.tolist(),p1_m=b.tolist(),
                stamps_ns=[tb,tp],sim_m=(p+ORIGIN).tolist())


def replay(path, nominal_base):
    """Read-only CDR pair extraction. Header-relative pairing, no estimate of live latency."""
    recent = {}
    with gzip.open(Path(path),'rt') as f:
        for line in f:
            r=json.loads(line)
            if r.get("topic",r.get("m",{}).get("topic")) not in TYPES:
                continue
            key,stamp,_=decode(r)
            if key in recent and stamp<=recent[key][0]:
                raise ValueError("out of order")
            recent[key]=(stamp,r)
            if len(recent)==2:
                clock=[t for t,_ in recent.values()]
                if max(clock)-min(clock)<=20000000:
                    yield locate([r for _,r in recent.values()],max(clock),nominal_base)
