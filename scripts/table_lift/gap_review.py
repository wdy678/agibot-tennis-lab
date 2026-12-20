"""Zero-step geometry diagnostic. Actual logged ball position is evaluation-only."""
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from contact_probe import r, ORIGINAL, FINGERS
from servo import audit


def gaps(m,d,q,hulls):
    d.qpos[:]=q
    mj.mj_forward(m,d)
    result=[]
    for g in FINGERS:
        W=d.geom_xmat[g].reshape(3,3)
        x=W.T@(q[54:57]-d.geom_xpos[g])
        result.append(1000*(np.linalg.norm(audit.point_to_hull(hulls[g],x)-x)-.02))
    return result


def main(out):
    m,_=r.w.source()
    tr=r.w.b.trajectory(m)
    d,s,*_=r.p.initial(m,tr,"smoke","B")
    plant=ORIGINAL(m,d.qpos)
    original={g:audit.mesh(m,g) for g in FINGERS}
    cooked={g:np.asarray(sh.vertices*sh.scale,dtype=float) for sh,g in plant.geometry.items() if g in FINGERS}
    data=dict(vertex_counts={str(g):[len(original[g]),len(cooked[g])] for g in FINGERS},checkpoints={})
    for root,key in [(r.sc.BASE,"S_smoke_B"),(r.PREV,"P_smoke_B")]:
        e=next(e for e in r.w.b.load(root/"episodes.json") if e["key"]==key)
        assert audit.sha(root/e["path"])==e["sha256"]
        with np.load(root/e["path"]) as z:
            q=z["qpos"]
            records=[]
            for i in (19600,20000,20400,20760,21050,21600):
                original_mm=gaps(m,d,q[i],original)
                cooked_mm=gaps(m,d,q[i],cooked)
                R=d.xmat[s.palm].reshape(3,3)
                center=d.xpos[s.palm]+R@s.center
                records.append(dict(step=i,palm_m=d.xpos[s.palm].copy(),virtual_error_mm=1000*(center-q[i,54:57]),
                    original_mm=original_mm,cooked_mm=cooked_mm,
                    angle_rad=Rotation.from_matrix(s.R@R.T).magnitude()))
            data["checkpoints"][key]=records
    x,y=[rows[3] for rows in data["checkpoints"].values()]
    data["delta_palm_mm"]=1000*(y["palm_m"]-x["palm_m"])
    data["hashes"]={str(path.relative_to(r.ROOT)):audit.sha(path) for path in
        (Path(__file__).resolve(),r.PREV/"episodes.json",r.sc.BASE/"episodes.json")}
    path=out/"gap_review.json"
    if not path.exists():
        r.save(path,data)
    assert r.w.b.tl.normalized(data)==r.w.b.load(path)
    print(data["vertex_counts"],x,y)
if __name__=="__main__":
    main(Path(sys.argv[1]))
