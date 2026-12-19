"""Read only a stationary segment of a HOPE monitor CDR file. No ROS node or device output."""
import argparse
import json
from pathlib import Path
import numpy as np
from hope_pick import replay


def check(path):
    pairs=list(replay(path,np.zeros(3)))
    if not pairs:
        raise ValueError("no synchronized /ball/point and /P1/pose CDR pairs")
    world=np.array([p["world_m"] for p in pairs])
    p1=np.array([p["p1_m"] for p in pairs])
    stamps=np.asarray([p["stamps_ns"] for p in pairs])
    xy=np.array([p["xy_m"] for p in pairs])
    def stats(x):
        middle=np.median(x,axis=0)
        r=np.linalg.norm(x-middle,axis=1)*1000
        return dict(median_m=middle.tolist(),p90_deviation_mm=float(np.percentile(r,90)),
                    max_deviation_mm=float(max(r)))
    return dict(pairs=len(pairs),unique_ball_frames=len(np.unique(stamps[:,0])),
                unique_p1_frames=len(np.unique(stamps[:,1])),
                max_header_skew_ms=float(np.max(np.abs(stamps[:,1]-stamps[:,0]))*1e-6),
                ball_world=stats(world),p1_world=stats(p1),relative_p1_xy=stats(xy),
                caution="Header times and per-accepted-pair spread only. No ground truth or extrinsic calibration.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("messages",type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.messages),ensure_ascii=False,indent=2,allow_nan=False))
