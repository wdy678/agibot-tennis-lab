"""Generate compact 50 Hz data and contact evidence from TL12 and TL13 logs."""
from pathlib import Path
import sys
import numpy as np
import sensor_screen as sc
from screen_evidence import check_run
from run import save

def export(folder):
    man = check_run(folder)
    rows = sc.w.b.load(folder/"episodes.json")
    datasets, stats = {}, {}
    for e in rows:
        if "path" not in e:
            stats[e["key"]] = {"rejected":e["failures"]}
            continue
        path = folder/e["path"]
        assert sc.w.audit.sha(path)==e["sha256"]
        with np.load(path) as z:
            tick = z["ticks"]
            for key in ["ticks","tx","packets"]:
                datasets[e["key"]+"_"+key] = z[key]
            for key in ["qpos","qvel","command","support","force","ball","palm"]:
                datasets[e["key"]+"_"+key] = z[key][tick]
            if "raw_taxels" in e:
                datasets[e["key"]+"_taxels"] = np.load(folder/e["raw_taxels"])
            force = z["force"][:,[0,1,3]]
            stats[e["key"]] = dict(samples=len(tick), contact_frames=(force>0).sum(axis=0),
                peak_N=force.max(axis=0), above_002_frames=(force>=.02).sum(axis=0),
                final_ball_mm_s=z["qvel"][-1,53:56]*1000,
                min_base_height_m=z["qpos"][:,2].min(), hand_table=int(z["flags"][:,2].sum()))
    if "TL13" in man["contract"]:
        old = next(e for e in sc.w.b.load(sc.BASE/"episodes.json") if e["key"]=="S_smoke_B")
        assert sc.w.audit.sha(sc.BASE/old["path"])==old["sha256"]
        with np.load(sc.BASE/old["path"]) as src, np.load(folder/"P_smoke_B.npz") as dst:
            n = len(dst["step"])
            for name,z in [("source",src),("target",dst)]:
                datasets[name+"_force_N"] = z["force"][:n,[0,1,3]]
                datasets[name+"_palm_m"] = z["palm"][:n]
            stats["palm_delta_at_source_grip_mm"] = (dst["palm"][20760]-src["palm"][20760])*1000
    packed = folder/"samples50.npz"
    if not packed.exists():
        np.savez_compressed(packed,**datasets)
    with np.load(packed) as saved:
        assert set(saved)==set(datasets) and all(np.array_equal(saved[k],v) for k,v in datasets.items())
    files = [packed,folder/"manifest.json",folder/"episodes.json",folder/"review.json",folder/"metrics.json",
             *[sc.w.SCRIPTS/name for name in ("screen_export.py","screen_evidence.py",
                      "physx_screen.py","sensor_screen.py")]]
    data = dict(episodes=stats,sha256={str(p.relative_to(sc.w.ROOT)):sc.w.audit.sha(p) for p in files})
    p = folder/"sample_index.json"
    if not p.exists():
        save(p,data)
    assert sc.w.b.load(p)==sc.w.b.tl.normalized(data)
    print(folder,packed.stat().st_size,len(datasets))


if __name__=="__main__":
    for arg in sys.argv[1:]:
        export(Path(arg).resolve())
