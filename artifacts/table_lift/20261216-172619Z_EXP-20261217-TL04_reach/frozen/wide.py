"""Run the frozen TL02 evaluator on a new development design, in a fresh process."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import mujoco as mj
import numpy as np
import visual_run as tl
from servo import ROOT, TL00, audit, XYZ
from run import now, save, SCRIPTS

REF = TL00.parent / "20261216-024037Z_EXP-20261216-TL02_visual"
SEED = 1261703
POINTS = dict(smoke=(0,0),left=(0,70),right=(0,-70),near=(-40,0),far=(40,0),
              near_left=(-40,70),near_right=(-40,-70),far_left=(40,70),far_right=(40,-70))
for j,xy in enumerate(np.random.default_rng(SEED).integers([-40,-70],[41,71],size=(4,2))):
    POINTS[f"draw{j+1}"] = xy.tolist()


def baseline():
    m, sources = tl.scene()
    assert audit.sha(REF/"manifest.json")=="62fc229ef520ebc405d01ffc7a1de47e0aa2b66ea3ab985be4a214aa4c7ac3fe"
    man = json.loads((REF/"manifest.json").read_text())
    for key, root in (("snapshot",REF),("implementation",ROOT),("inputs",ROOT)):
        assert all(audit.sha(root/p)==h for p,h in man[key].items())
    return m, dict(sources, **{str((REF/"manifest.json").relative_to(ROOT)):audit.sha(REF/"manifest.json")})


def run(protocol, contract, points, seed, extra, config, preflight, phases=tl.PHASE):
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["static","execute","verify"])
    parser.add_argument("archive",type=Path,nargs="?")
    args = parser.parse_args()
    # Imported runner reads these frozen design parameters at call time.
    tl.POINTS, tl.SEED = points, seed
    tl.PLAN = [("smoke","A")]+[(b,"B") for b in points]
    np.random.seed(seed)
    m, sources = baseline()
    if args.mode=="verify":
        return protocol.verify(args.archive.resolve())
    checks = preflight(m)
    print("static",checks,flush=True)
    if args.mode=="static":
        return
    out = args.archive.resolve()
    assert out.parent==TL00.parent and contract.split("-")[2] in out.name
    out.mkdir(exist_ok=False)
    frozen = out/"frozen"
    frozen.mkdir()
    code = [ROOT/p for p in json.loads((REF/"manifest.json").read_text())["implementation"]]
    code += [SCRIPTS/"wide.py",ROOT/"docs/research_agent/contracts"/(contract+".md"),*extra]
    for p in code+[tl.MODEL]:
        shutil.copy2(p,frozen/p.name)
    params = json.loads((REF/"frozen/config.json").read_text())
    params.update(seed=seed,positions_mm=points,**config)
    save(frozen/"config.json",params)
    save(out/"manifest.json",dict(run_id=out.name,contract=contract,command=[sys.executable,*sys.argv],
         cwd=os.getcwd(),git_available=False,started_utc=now(),seed=seed,planned=tl.PLAN,preflight=checks,
         max_wall_s=1800,python=sys.version,mujoco=mj.__version__,numpy=np.__version__,
         parts=tl.PARTS,flags=tl.FLAGS,phases=phases,inputs=sources,
         contacts="step geom1 geom2 distance_m point_xyz normal_xyz normal_force_N friction_1_N friction_2_N",
         snapshot={str(p.relative_to(out)):audit.sha(p) for p in frozen.iterdir()},
         implementation={str(p.relative_to(ROOT)):audit.sha(p) for p in code}))
    start = time.monotonic()
    with (out/"run.log").open("x") as f:
        def log(*items):
            print(now(),*items,file=f,flush=True)
            print(*items,flush=True)
        try:
            log("frozen manifest",audit.sha(out/"manifest.json"))
            sensor = tl.Sensors(m)
            eps = []
            with tl.camera_view(m) as renderer:
                for bucket,arm in tl.PLAN:
                    ep = protocol.episode(m,sensor,renderer,bucket,arm,out,start,log)
                    eps.append(ep)
                    save(out/"episodes.json",eps)
                    save(out/"metrics.json",tl.aggregate(eps))
                    if not ep["passed"] and (bucket=="smoke" or
                            any(r[0] in "PTW" for r in ep["failures"]) or not eps[-2]["passed"]):
                        break
            log("finished",tl.aggregate(eps)["branch"],"wall_s",time.monotonic()-start)
        except BaseException:
            traceback.print_exc(file=f)
            raise


def static(m):
    d=tl.initial(m,"center")
    checks={}
    with tl.camera_view(m) as camera:
        for key,xy in POINTS.items():
            d.qpos[54:56]=XYZ[:2]+np.asarray(xy)*.001
            mj.mj_forward(m,d)
            obs=tl.locate(tl.capture(camera,d))
            checks[key]=np.linalg.norm(obs["xy_m"]-d.qpos[54:56])*1000
            assert checks[key]<=.5 and not d.time
            tl.GuidedServo(m,"B",obs)
    return checks


if __name__=="__main__":
    run(tl,"EXP-20261217-TL03-wide",POINTS,SEED,[],{},static)
