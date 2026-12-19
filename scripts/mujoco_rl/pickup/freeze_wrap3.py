#!/usr/bin/env python3
"""R6 freeze (contract EXP-20261202-PICKUP-003 §6): WRAP3 population, 0 episodes.

Builds the registered low-wrap three-finger scan on top of the A0 v4 frozen
setup, re-verifies every recorded number, audits the runtime, and writes a
new ``frozen_setup.json`` that *carries the parent A0 v4 fields forward*
byte-for-byte (candidate tables, gates, hashes, ...) plus the R6 blocks:

* ``wrap3_candidates`` -- the two certified WRAP3 rows;
* ``r6_candidate_parameterization`` -- registered grid/rule, ranking,
  population ids, verification report and the solver module hash;
* ``metrology_self_test`` -- the frozen GIM3-E40x30-C100 row and its R5-
  certified R4 dwell gaps, used by the R6 A1 tool as a tool-integrity gate;
* a ``hashes`` row for ``pickup/wrap3.py`` (the only new byte-frozen file;
  runner/tools/contract are recorded in the run manifests, R3 precedent).

Exit code 0 = freeze pass; 3 = protocol error (no episode may run).
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "source" / "agibot_tennis_lab"))

from agibot_tennis_lab.mujoco_envs.pickup import a0_freeze as frz  # noqa: E402
from agibot_tennis_lab.mujoco_envs.pickup import audit, criteria, wrap3  # noqa: E402
from agibot_tennis_lab.mujoco_envs.pickup.grasp_candidates import (  # noqa: E402
    PickupKinematics)
from agibot_tennis_lab.mujoco_envs.tasks import (  # noqa: E402
    left_hand_pickup_cfg as cfg)
from agibot_tennis_lab.mujoco_envs.tasks.left_hand_pickup import (  # noqa: E402
    LeftHandPickupEnv)

CONTRACT_ID = "EXP-20261202-PICKUP-003"
PARENT_A0_DEFAULT = "20261201-1609_A0-pickup-static-r3"
RUN_ID_RE = re.compile(r"^\d{8}-\d{4}_[A-Za-z0-9._-]+$")
# R4 recomputed physical dwell gaps (T/I/M, mm) of GIM3-E40x30-C100, already
# re-certified by the R5 A1 run (20261202-0927, delta <= 0.0003 mm).  The R6
# A1 tool replays these with zero trim before certifying WRAP3.
METRO_REF_MM = {"thumb": 14.414, "index": 2.327, "middle": 3.914}
METRO_TOL_MM = 0.5


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    return frz.sha256_file(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-root",
                    default=str(REPO / "artifacts" / "left_hand_pickup"))
    ap.add_argument("--parent-a0-run", default=PARENT_A0_DEFAULT)
    args = ap.parse_args()
    if not RUN_ID_RE.match(args.run_id):
        ap.error("run id must match YYYYMMDD-HHMM_<short-name>")
    out_root = Path(args.out_root)
    run_dir = out_root / args.run_id
    if run_dir.exists():
        ap.error("run directory already exists: %s" % run_dir)
    parent_dir = out_root / args.parent_a0_run
    parent_path = parent_dir / "frozen_setup.json"
    if not parent_path.is_file():
        ap.error("parent A0 frozen setup not found: %s" % parent_path)
    parent = json.loads(parent_path.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True)
    log_file = open(run_dir / "run.log", "w", encoding="utf-8")

    def log(*parts):
        line = " ".join(str(p) for p in parts)
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    started_utc = utc_now()
    t0 = time.time()
    command = "cd %s && %s %s" % (
        REPO, sys.executable,
        " ".join([str(Path(__file__).relative_to(REPO))] + sys.argv[1:]))
    import mujoco
    import numpy as np
    try:
        import scipy
        scipy_v = scipy.__version__
    except Exception:  # pragma: no cover
        scipy_v = None
    env_facts = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "scipy": scipy_v,
    }
    log("== R6 freeze (WRAP3 low-wrap three-finger), 0 episodes ==")
    log("run_id:", args.run_id)
    log("command:", command)
    log("parent A0:", parent_path)
    log("environment:", json.dumps(env_facts, default=str))

    # 1. parent frozen integrity -------------------------------------------
    parent_rows = []
    for key, row in parent["hashes"].items():
        actual = sha256_file(REPO / row["path"])
        parent_rows.append({"key": key, "path": row["path"],
                            "expected": row["sha256"], "actual": actual,
                            "ok": actual == row["sha256"]})
    parent_ok = all(r["ok"] for r in parent_rows)
    log("[1] parent frozen files: %d/%d unchanged" % (
        sum(r["ok"] for r in parent_rows), len(parent_rows)))

    # 2. WRAP3 scan + selection verification --------------------------------
    kin = PickupKinematics()
    t_scan = time.time()
    scan = wrap3.scan_wrap3(kin)
    cands = wrap3.build_wrap3_candidate_table(scan)
    pop_ids = list(scan["screen_population_ids"])
    verif = wrap3.verify_wrap3_selection(kin, scan, cands, pop_ids)
    failed = [c["name"] for c in verif["checks"] if not c["pass"]]
    log("[2] WRAP3 scan %.1f s; grid %s; gap target %.4f m; admissible %s; "
        "ranked %s; population %s" % (
            time.time() - t_scan,
            [[int(a), int(b)] for a, b in wrap3.R6_ELEVATION_GRID_DEG],
            wrap3.R6_STATIC_GAP_TARGET_M,
            [r["id"] for r in scan["rows"] if r["admissible"]],
            scan["ranked_ids"], pop_ids))
    for row in scan["rows"]:
        st, win = row["static"], row["contact_window"] or {}
        log("     %s adm=%s gaps_mm=%s elev=%s az=%s tab=%.2f mm window "
            "n=%s first=%s tab_min=%s" % (
                row["id"], row["admissible"],
                {k: round(v["gap_m"] * 1000, 3)
                 for k, v in st["supports"].items()},
                {k: round(v["elevation_deg"], 1)
                 for k, v in st["supports"].items()},
                {k: round(v, 1)
                 for k, v in row["candidate"]["contact_azimuth_deg"].items()},
                st["table_clearance_m"] * 1000.0,
                win.get("n_steps"), win.get("first_step"),
                ("%.2f" % (win["table_min_m"] * 1000.0))
                if win.get("table_min_m") is not None else None))
    if failed or len(pop_ids) == 0:
        log("     FAILED:", ", ".join(failed) or "empty population")
        log("[2] PROTOCOL ERROR: WRAP3 selection verification failed")
        log_file.close()
        return 3

    # 3. audits (0 episodes) -------------------------------------------------
    pop_rows = [c for c in cands if c["id"] in pop_ids]
    env = LeftHandPickupEnv()
    env.set_grasp(dict(pop_rows[0]))
    src_audit = audit.audit_sources()
    model_audit = audit.audit_model(env.model)
    runtime_audit = audit.audit_runtime(env)
    synthetic = criteria.run_synthetic_checks()
    log("[3] audits: sources=%s model=%s runtime=%s; criteria synthetic %d/%d"
        % (src_audit["ok"], model_audit["ok"], runtime_audit["ok"],
           sum(1 for r in synthetic["results"] if r["ok"]),
           len(synthetic["results"])))

    # 4. assemble the R6 frozen setup ---------------------------------------
    setup = dict(parent)  # carry every A0 v4 field forward
    setup["run_id"] = args.run_id
    setup["created_utc"] = started_utc
    setup["revision"] = "EXP-20261202-PICKUP-003/R6"
    setup["r6_contract_id"] = CONTRACT_ID
    setup["parent_a0"] = {
        "run": args.parent_a0_run,
        "frozen_setup": str(parent_path.relative_to(REPO)),
        "frozen_setup_sha256": sha256_file(parent_path),
    }
    setup["hashes"] = dict(parent["hashes"])
    wrap3_sha = sha256_file(Path(wrap3.__file__))
    setup["hashes"]["r6_solver_wrap3"] = {
        "path": str(Path(wrap3.__file__).resolve().relative_to(REPO)),
        "sha256": wrap3_sha,
    }
    gim3_row = next(c for c in parent["r3_candidates"]
                    if c["id"] == "GIM3-E40x30-C100")
    setup["metrology_self_test"] = {
        "candidate": gim3_row,
        "reference_mm": METRO_REF_MM,
        "tolerance_mm": METRO_TOL_MM,
        "source": "R4 metrology replay, re-certified by the R5 A1 run "
                  "20261202-0927 (delta <= 0.0003 mm)",
        "purpose": "R6 A1 tool-integrity gate: zero-trim prefix to step 144 "
                   "must reproduce these physical dwell gaps before any "
                   "WRAP3 candidate is certified",
    }
    setup["r6_candidate_parameterization"] = {
        "family": wrap3.R6_FAMILY,
        "arm_source_seed": wrap3.R6_ARM_SOURCE_SEED,
        "static_gap_target_m": wrap3.R6_STATIC_GAP_TARGET_M,
        "elevation_grid_deg": [[float(a), float(b)]
                               for a, b in wrap3.R6_ELEVATION_GRID_DEG],
        "gate_family_key": wrap3.R6_GATE_FAMILY_KEY,
        "selection_rule": wrap3.R6_SELECTION_RULE,
        "screen_budget_episodes": wrap3.R6_BUDGET_EPISODES,
        "screen_candidates": wrap3.R6_SCREEN_CANDIDATES,
        "solver_module": wrap3.solver_module_record(),
        "design_notes": wrap3.R6_DESIGN_NOTES,
        "screen_population": {
            "rule": wrap3.R6_SELECTION_RULE,
            "ids": list(pop_ids),
        },
        "ranked_ids": list(scan["ranked_ids"]),
        "verification": verif,
        "note": ("WRAP3 shares the WRAP three-finger support set; frozen "
                 "gates are evaluated with that family key because the frozen "
                 "support_names_for() must not change (R3 precedent)."),
    }
    setup["wrap3_candidates"] = cands
    setup["research_episodes_run"] = 0
    with open(run_dir / "frozen_setup.json", "w", encoding="utf-8") as f:
        json.dump(frz.to_jsonable(setup), f, indent=1, sort_keys=False)
    setup_sha = sha256_file(run_dir / "frozen_setup.json")

    # 5. metrics / manifest --------------------------------------------------
    checks = {
        "parent_hashes": bool(parent_ok),
        "r6_selection_checks": bool(verif["pass"]),
        "r6_population_nonempty": bool(len(pop_ids) > 0),
        "audit_sources": bool(src_audit["ok"]),
        "audit_model": bool(model_audit["ok"]),
        "audit_runtime": bool(runtime_audit["ok"]),
        "criteria_synthetic": bool(synthetic["ok"]),
        "research_episodes_zero": True,
    }
    overall = all(checks.values())
    elapsed = time.time() - t0
    metrics = {
        "contract_id": CONTRACT_ID,
        "run_id": args.run_id,
        "stage": "R6-freeze",
        "research_episodes": 0,
        "git_available": False,
        "parent_a0": args.parent_a0_run,
        "population": list(pop_ids),
        "ranked_ids": list(scan["ranked_ids"]),
        "rows": [{"id": r["id"], "admissible": r["admissible"],
                  "static_gaps_mm": {k: v["gap_m"] * 1e3 for k, v in
                                     r["static"]["supports"].items()},
                  "elevations_deg": {k: v["elevation_deg"] for k, v in
                                     r["static"]["supports"].items()},
                  "azimuths_deg": r["candidate"]["contact_azimuth_deg"],
                  "squeeze_gaps_mm": {k: v * 1e3 for k, v in
                                      r["candidate"]
                                      ["support_gaps_at_squeeze_m"].items()},
                  "table_closed_mm": r["static"]["table_clearance_m"] * 1e3,
                  "window": {"n_steps": (r["contact_window"] or {}).get(
                      "n_steps"),
                      "first_step": (r["contact_window"] or {}).get(
                          "first_step"),
                      "table_min_mm": ((r["contact_window"] or {}).get(
                          "table_min_m") or 0.0) * 1e3},
                  "mu_ratio": r["candidate"]["force_closure"][
                      "required_mu_ratio"]}
                 for r in scan["rows"]],
        "checks": checks,
        "overall_pass": bool(overall),
        "elapsed_s": float(elapsed),
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(frz.to_jsonable(metrics), f, indent=1)
    tool_paths = {
        "freeze_wrap3": "scripts/mujoco_rl/pickup/freeze_wrap3.py",
        "wrap3": "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/"
                 "pickup/wrap3.py",
        "teacher": "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/"
                   "pickup/teacher.py",
        "contract_r6": "docs/research_agent/contracts/"
                       "EXP-20261202-PICKUP-003-low-wrap-three-finger.md",
        "parent_frozen_setup": str(parent_path.relative_to(REPO)),
        "frozen_setup": str((run_dir / "frozen_setup.json").relative_to(REPO)),
    }
    manifest = {
        "schema_version": "pickup-r6-freeze-manifest-1",
        "contract_id": CONTRACT_ID,
        "run_id": args.run_id,
        "stage": "R6-freeze",
        "research_episodes": 0,
        "git_available": False,
        "command": command,
        "environment": env_facts,
        "parent_a0": args.parent_a0_run,
        "parent_frozen_setup_sha256": sha256_file(parent_path),
        "file_sha256": {k: sha256_file(REPO / v) for k, v in tool_paths.items()},
        "frozen_setup_sha256": setup_sha,
        "population": list(pop_ids),
        "pass": bool(overall),
        "created_utc": started_utc,
        "elapsed_s": float(elapsed),
    }
    with open(run_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, default=float)
    log("[4] wrote frozen_setup.json sha256=%s" % setup_sha[:16])
    log("[5] R6 freeze %s; elapsed %.1f s; 0 episodes" % (
        "PASS" if overall else "FAIL", elapsed))
    log_file.close()
    return 0 if overall else 3


if __name__ == "__main__":
    sys.exit(main())
