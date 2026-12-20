"""Zero-step comparison of source tips, PhysX hulls and diagnostic spheres."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import ConvexHull

import contact_probe as cp
from gap_review import gaps
from servo import audit

r = cp.r


def signed_max_mm(pts_mm, equations, radius=0.):
    """Largest signed outward plane distance, not a Hausdorff distance."""
    return float((pts_mm @ equations[:, :3].T + equations[:, 3] + radius).max())


def measure(root):
    digest = audit.sha(root/"episodes.json")
    assert digest == r.w.b.load(root/"review.json")["episodes_sha"]
    records = r.w.b.load(root/"episodes.json")
    m, _ = r.w.source()
    tr = r.w.b.trajectory(m)
    d, *_ = r.p.initial(m, tr, "smoke", "B")
    stock, pad = [next(e for e in records if e["arm"] == "B" and e["profile"] == k+"-p17")
                  for k in ("stock", "pad2")]
    source = {g: audit.mesh(m, g) for g in cp.FINGERS}
    cooked = {}
    tips = {}
    for g, v in source.items():
        shape, _ = cp.pp.shape(m,g)
        h = np.asarray(shape.vertices*shape.scale, float)
        cooked[g] = h
        old, new = ConvexHull(v*1000), ConvexHull(h*1000)
        sphere = np.array(pad["initial"]["pads"][str(g)]["local_mm"])
        rad = pad["initial"]["radius_mm"]
        tips[g] = dict(vertices=[len(v),len(h)], convex_volume_ratio=new.volume/old.volume,
                       max_source_outside_cooked_mm=signed_max_mm(1000*v, new.equations),
                       max_pad_outside_source_mm=signed_max_mm(sphere, old.equations, rad),
                       max_pad_outside_cooked_mm=signed_max_mm(sphere, new.equations, rad))
        assert tips[g]["max_pad_outside_source_mm"] <= -.00099
    frames = {}
    for e in [stock,pad]:
        assert audit.sha(root/e["path"]) == e["sha256"]
        with np.load(root/e["path"]) as a:
            q, force = a["qpos"], a["force"]
        frames[e["key"]] = [dict(step=i,source_gap_mm=gaps(m,d,q[i],source),
                                cooked_gap_mm=gaps(m,d,q[i],cooked),load_N=force[i,r.TRIPOD])
                            for i in (20240,20640,20800,20960,21120,21600)]
    return dict(episodes_sha=digest, script_sha=audit.sha(Path(__file__)), tips=tips, frames=frames)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    data = json.loads(json.dumps(measure(root),default=lambda x:x.tolist()))
    path = root/"tip_geometry.json"
    if not path.exists():
        r.save(path,data)
    assert data == r.w.b.load(path)
    print(data["tips"])
