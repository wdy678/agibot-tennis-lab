#!/usr/bin/env python3
"""R10 freeze (contract EXP-20261203-PICKUP-007 §6): WRAP3B population, 0 episodes.

Builds the registered middle-contact three-finger family (WRAP3B) on top of
the R6 freeze, re-verifies every recorded number (dense middle-pip scan,
selection rule, frozen gates, teacher-v9 zero-trim preflight), audits the
runtime, and writes a new ``frozen_setup.json`` that *carries the R6 frozen
fields forward* (candidate tables, gates, hashes, metrology self-test, ...)
plus the R10 blocks:

* ``wrap3b_candidates`` -- the admissible WRAP3B rows (each carrying its
  ``middle_engagement`` record and full 201-point pip gap curve);
* ``r10_candidate_parameterization`` -- registered grid/rule, dense-scan
  window, contact tolerance, ranking, population ids, verification report
  and the solver module hash.

R11 mode (``--contract-id EXP-20261210-PICKUP-008``, contract §5/§6): the
same WRAP3B scan is replayed deterministically and the frozen R10 Eneg5x15
row must be reproduced field-by-field (tol 1e-12, relative); the screen
population shrinks to the candidates with >= 1 passing g* row in the parent
R10 A1 preload scan (``--parent-r10-a1``, SHA256-bound), selected with
``--candidates``.  The output carries every R6/R10 frozen field forward and
adds ``r11_candidate_parameterization`` (population rule, selection basis,
parent A1 binding, reproduction report).

Exit code 0 = freeze pass; 3 = protocol error or static branch C-1 (no
admissible WRAP3B row -> no episode may run).  In both failure cases the
frozen setup, metrics and manifest are still written as evidence.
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
from agibot_tennis_lab.mujoco_envs.pickup import (  # noqa: E402
    audit, criteria, wrap3b)
from agibot_tennis_lab.mujoco_envs.pickup.grasp_candidates import (  # noqa: E402
    PickupKinematics)
from agibot_tennis_lab.mujoco_envs.tasks.left_hand_pickup import (  # noqa: E402
    LeftHandPickupEnv)

CONTRACT_ID = "EXP-20261203-PICKUP-007"
CONTRACT_ID_R11 = "EXP-20261210-PICKUP-008"
PARENT_R6_DEFAULT = "20261202-1011_A0-pickup-static-r6"
PARENT_R10_DEFAULT = "20261203-1724_A0-pickup-static-r10"
PARENT_R10_A1_DEFAULT = "20261203-1725_A1-static-pose-r10"
R10_FROZEN_SETUP_SHA256 = (
    "4fe05bffa8a62b7cb9aebffc2ef68fb6c36e0feb1f6231b82e6d14d7f32a8a52")
R10_A1_PRELOAD_SCAN_SHA256 = (
    "6e082d251a7c8bc4a57c5f14a534b3a41c6584cca083aac07d03b4011cb3bccf")
R11_SCREEN_BUDGET_EPISODES = 3
R11_SCREEN_CANDIDATES = 1
R11_POPULATION_RULE = (
    "population = candidates with >=1 passing g* row in the parent R10 A1 "
    "preload scan (run 20261203-1725_A1-static-pose-r10, preload_scan.json "
    "SHA256 bound); the shrink is the only protocol change of "
    "EXP-20261210-PICKUP-008")
RUN_ID_RE = re.compile(r"^\d{8}-\d{4}_[A-Za-z0-9._-]+$")


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    return frz.sha256_file(path)


def compare_docs(a, b, tol=1e-12, path="", diffs=None, counter=None):
    """Recursive JSON-value comparison; floats within a relative tolerance.

    Used by the R11 freeze to reproduce the frozen R10 Eneg5x15 candidate row
    field-by-field before any A1 or screen may run (contract §5/§6).
    """
    if diffs is None:
        diffs = []
    if counter is None:
        counter = {"fields": 0, "floats": 0}
    counter["fields"] += 1
    if isinstance(a, dict) and isinstance(b, dict):
        ka, kb = set(a), set(b)
        for k in sorted(ka - kb):
            diffs.append("%s/%s: missing in parent" % (path, k))
        for k in sorted(kb - ka):
            diffs.append("%s/%s: missing in reproduced" % (path, k))
        for k in sorted(ka & kb):
            compare_docs(a[k], b[k], tol, "%s/%s" % (path, k), diffs, counter)
        return diffs, counter
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append("%s: length %d != %d" % (path, len(a), len(b)))
            return diffs, counter
        for i, (x, y) in enumerate(zip(a, b)):
            compare_docs(x, y, tol, "%s[%d]" % (path, i), diffs, counter)
        return diffs, counter
    if isinstance(a, bool) or isinstance(b, bool):
        if a is not b:
            diffs.append("%s: %r != %r" % (path, a, b))
        return diffs, counter
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        counter["floats"] += 1
        scale = max(1.0, abs(float(a)), abs(float(b)))
        if abs(float(a) - float(b)) > tol * scale:
            diffs.append("%s: %r != %r" % (path, a, b))
        return diffs, counter
    if a != b:
        diffs.append("%s: %r != %r" % (path, a, b))
    return diffs, counter


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-root",
                    default=str(REPO / "artifacts" / "left_hand_pickup"))
    ap.add_argument("--contract-id", choices=(CONTRACT_ID, CONTRACT_ID_R11),
                    default=CONTRACT_ID)
    ap.add_argument("--parent-r6-run", default=PARENT_R6_DEFAULT)
    ap.add_argument("--parent-r10-run", default=PARENT_R10_DEFAULT,
                    help="R11 only: the parent R10 freeze run directory")
    ap.add_argument("--parent-r10-a1", default=PARENT_R10_A1_DEFAULT,
                    help="R11 only: the parent R10 A1 run (preload scan)")
    ap.add_argument("--candidates", nargs="+", default=None,
                    help="R11 only: the preregistered single screen id")
    args = ap.parse_args()
    if not RUN_ID_RE.match(args.run_id):
        ap.error("run id must match YYYYMMDD-HHMM_<short-name>")
    r11 = args.contract_id == CONTRACT_ID_R11
    if r11 and (not args.candidates or len(args.candidates) != 1):
        ap.error("R11 (EXP-20261210-PICKUP-008) requires exactly one "
                 "--candidates id")
    if not r11 and args.candidates:
        ap.error("--candidates is an R11 (EXP-20261210-PICKUP-008) option")
    out_root = Path(args.out_root)
    run_dir = out_root / args.run_id
    if run_dir.exists():
        ap.error("run directory already exists: %s" % run_dir)
    parent_run = args.parent_r10_run if r11 else args.parent_r6_run
    parent_dir = out_root / parent_run
    parent_path = parent_dir / "frozen_setup.json"
    if not parent_path.is_file():
        ap.error("parent frozen setup not found: %s" % parent_path)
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
    if r11:
        log("== R11 freeze (single-candidate WRAP3B population), "
            "0 episodes ==")
    else:
        log("== R10 freeze (WRAP3B middle-contact three-finger), "
            "0 episodes ==")
    log("run_id:", args.run_id)
    log("command:", command)
    log("parent %s:" % ("R10" if r11 else "R6"), parent_path)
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
    if r11:
        parent_sha = sha256_file(parent_path)
        parent_sha_ok = parent_sha == R10_FROZEN_SETUP_SHA256
        log("[1] parent R10 frozen_setup sha256=%s expected=%s %s" % (
            parent_sha, R10_FROZEN_SETUP_SHA256,
            "OK" if parent_sha_ok else "MISMATCH"))
        parent_ok = bool(parent_ok and parent_sha_ok)
    if not parent_ok:
        for r in parent_rows:
            if not r["ok"]:
                log("     DRIFT %s: %s" % (r["key"], r["path"]))
        log("[1] PROTOCOL ERROR: parent frozen files drifted")
        log_file.close()
        return 3

    # 2. WRAP3B scan + selection verification -------------------------------
    kin = PickupKinematics()
    t_scan = time.time()
    scan = wrap3b.scan_wrap3b(kin)
    cands = wrap3b.build_wrap3b_candidate_table(scan)
    pop_ids = list(scan["screen_population_ids"])
    verif = wrap3b.verify_wrap3b_selection(kin, scan, cands, pop_ids)
    failed = [c["name"] for c in verif["checks"] if not c["pass"]]
    log("[2] WRAP3B scan %.1f s; grid %s; gap target %.4f m; pip window "
        "+-%.3f rad x %d pts (step %.6g rad); tol %.4f mm; admissible %s; "
        "ranked %s; population %s" % (
            time.time() - t_scan,
            [[float(a), float(b)] for a, b in wrap3b.R10_ELEVATION_GRID_DEG],
            wrap3b.R10_STATIC_GAP_TARGET_M,
            wrap3b.R10_MIDDLE_PIP_WINDOW_RAD, wrap3b.R10_MIDDLE_PIP_POINTS,
            wrap3b.R10_MIDDLE_PIP_STEP_RAD,
            wrap3b.R10_CONTACT_TOL_M * 1e3,
            [r["id"] for r in scan["rows"] if r["admissible"]],
            scan["ranked_ids"], pop_ids))
    for row in scan["rows"]:
        st, win = row["static"], row["contact_window"] or {}
        eng = row["middle_engagement"]
        log("     %s adm=%s pip0=%.6f sel=%s gapM=%s mm vs gapI=%.4f mm "
            "(d=%s mm) gaps_mm=%s elev=%s az=%s tab=%.2f mm window n=%s "
            "first=%s tab_min=%s" % (
                row["id"], row["admissible"], eng["pip0_rad"],
                None if eng["selected_pip_rad"] is None
                else round(eng["selected_pip_rad"], 6),
                None if eng["selected_gap_m"] is None
                else round(eng["selected_gap_m"] * 1e3, 4),
                row["candidate"]["support_gaps_at_fraction_m"]["index"]
                * 1e3,
                None if eng["delta_vs_index_m"] is None
                else round(eng["delta_vs_index_m"] * 1e3, 4),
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
        if not row["admissible"]:
            log("       reasons:", row["reason_failures"])
    if failed:
        log("     FAILED:", ", ".join(failed))
        log("[2] PROTOCOL ERROR: WRAP3B selection verification failed")
    if len(pop_ids) == 0:
        log("[2] STATIC BRANCH C-1: no admissible WRAP3B row; the middle-"
            "contact lever is closed; no A1 and no screen may run")
    freeze_ok = bool(not failed and len(pop_ids) > 0)

    # 2b. R11 population shrink (contract §5; the only protocol change) -----
    selection_basis = None
    reproduction = None
    rule_ok = True
    repro_ok = True
    screen_ids = list(pop_ids)
    a1_scan_path = out_root / args.parent_r10_a1 / "preload_scan.json"
    if r11:
        a1_sha = (sha256_file(a1_scan_path)
                  if a1_scan_path.is_file() else None)
        a1_sha_ok = a1_sha == R10_A1_PRELOAD_SCAN_SHA256
        log("[2b] parent R10 A1 preload scan: %s sha256=%s %s" % (
            a1_scan_path, a1_sha,
            "OK" if a1_sha_ok else "MISMATCH (expected %s)"
            % R10_A1_PRELOAD_SCAN_SHA256))
        scan_doc = (json.loads(a1_scan_path.read_text(encoding="utf-8"))
                    if a1_scan_path.is_file() else {"candidates": {}})
        r10_pop = list((parent.get("r10_candidate_parameterization") or {})
                       .get("screen_population", {}).get("ids") or [])
        pass_rows = {}
        for cid in r10_pop:
            rec = (scan_doc.get("candidates") or {}).get(cid) or {}
            rows = rec.get("rows") or {}
            targets = {g_key: bool(row.get("pass"))
                       for g_key, row in rows.items()}
            pass_rows[cid] = {
                "n_pass": sum(1 for v in targets.values() if v),
                "targets": targets,
                "selected_gap_m": rec.get("selected_gap_m"),
            }
        passing = [cid for cid in r10_pop if pass_rows[cid]["n_pass"] >= 1]
        rule_ok = bool(
            a1_sha_ok
            and sorted(passing) == sorted(args.candidates)
            and len(passing) == R11_SCREEN_CANDIDATES
            and len(pass_rows) == len(r10_pop)
            and all(pass_rows[cid]["n_pass"] == 0
                    for cid in r10_pop if cid not in passing))
        screen_ids = list(args.candidates) if rule_ok else passing
        selection_basis = {
            "rule": R11_POPULATION_RULE,
            "parent_r10_a1": args.parent_r10_a1,
            "parent_r10_a1_scan": str(a1_scan_path.relative_to(REPO))
            if a1_scan_path.is_file() else None,
            "parent_r10_a1_scan_sha256": a1_sha,
            "expected_scan_sha256": R10_A1_PRELOAD_SCAN_SHA256,
            "r10_population": r10_pop,
            "pass_rows": pass_rows,
            "passing_ids": passing,
            "registered_candidates": list(args.candidates),
            "ok": rule_ok,
        }
        log("[2b] population rule: pass rows %s; passing %s; registered %s; "
            "%s" % (
                {cid: pass_rows[cid]["n_pass"] for cid in pass_rows},
                passing, list(args.candidates),
                "OK" if rule_ok else "PROTOCOL ERROR"))
        # Frozen-row reproduction: the R10 Eneg5 candidate row must replay
        # field-by-field before any A1 may run (contract §5/§6).
        repro_id = args.candidates[0]
        parent_row = next(
            (row for row in parent.get("wrap3b_candidates") or []
             if row.get("id") == repro_id), None)
        new_row = next(
            (row for row in cands if row["id"] == repro_id), None)
        counter = {"fields": 0, "floats": 0}
        if parent_row is None or new_row is None:
            repro_ok = False
            diffs = ["missing row: parent=%s reproduced=%s" % (
                parent_row is not None, new_row is not None)]
        else:
            new_json = json.loads(json.dumps(frz.to_jsonable(new_row)))
            diffs, counter = compare_docs(new_json, parent_row)
        repro_ok = bool(repro_ok and not diffs)
        reproduction = {
            "row_id": repro_id,
            "parent_run": args.parent_r10_run,
            "match": repro_ok,
            "fields_compared": counter["fields"],
            "float_fields_compared": counter["floats"],
            "tolerance": 1e-12,
            "diffs": diffs[:20],
        }
        log("[2b] frozen %s row reproduction: %s (%d fields, %d floats, "
            "tol 1e-12)" % (repro_id, "MATCH" if repro_ok else "MISMATCH",
                            counter["fields"], counter["floats"]))
        for d in diffs[:20]:
            log("       DIFF", d)
        freeze_ok = bool(freeze_ok and rule_ok and repro_ok)

    # 3. audits (0 episodes) -------------------------------------------------
    audit_ids = screen_ids if r11 else pop_ids
    pop_rows = [c for c in cands if c["id"] in audit_ids] or [cands[0]]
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

    # 4. assemble the frozen setup -------------------------------------------
    setup = dict(parent)  # carry every R6/R10 frozen field forward
    setup["run_id"] = args.run_id
    setup["created_utc"] = started_utc
    if r11:
        setup["revision"] = "EXP-20261210-PICKUP-008/R11"
        setup["r11_contract_id"] = CONTRACT_ID_R11
        setup["parent_r10"] = {
            "run": args.parent_r10_run,
            "frozen_setup": str(parent_path.relative_to(REPO)),
            "frozen_setup_sha256": sha256_file(parent_path),
            "expected_sha256": R10_FROZEN_SETUP_SHA256,
        }
        setup["parent_r10_a1"] = {
            "run": args.parent_r10_a1,
            "preload_scan": str(a1_scan_path.relative_to(REPO))
            if a1_scan_path.is_file() else None,
            "preload_scan_sha256": (selection_basis or {}).get(
                "parent_r10_a1_scan_sha256"),
            "expected_scan_sha256": R10_A1_PRELOAD_SCAN_SHA256,
        }
        setup["r11_candidate_parameterization"] = {
            "family": scan["family"],
            "arm_source_seed": scan["arm_source_seed"],
            "static_gap_target_m": scan["gap_target_m"],
            "elevation_grid_deg": scan["elevation_grid_deg"],
            "gate_family_key": scan["gate_family_key"],
            "middle_pip_rule": scan["middle_pip_rule"],
            "selection_rule": scan["selection_rule"],
            "teacher_version": scan["teacher_version"],
            "screen_budget_episodes": R11_SCREEN_BUDGET_EPISODES,
            "screen_candidates": R11_SCREEN_CANDIDATES,
            "solver_module": wrap3b.solver_module_record(),
            "screen_population": {
                "rule": R11_POPULATION_RULE,
                "ids": list(screen_ids),
            },
            "ranked_ids": list(scan["ranked_ids"]),
            "selection_basis": selection_basis,
            "reproduction": reproduction,
            "verification": verif,
            "note": ("R10 family blocks are carried forward unchanged; the "
                     "only R11 change is the pre-registered population "
                     "shrink, and the frozen Eneg5x15 row is reproduced "
                     "field-by-field (EXP-20261210-PICKUP-008 §5)."),
        }
        setup["wrap3b_candidates"] = cands
    else:
        setup["revision"] = "EXP-20261203-PICKUP-007/R10"
        setup["r10_contract_id"] = CONTRACT_ID
        setup["parent_r6"] = {
            "run": args.parent_r6_run,
            "frozen_setup": str(parent_path.relative_to(REPO)),
            "frozen_setup_sha256": sha256_file(parent_path),
        }
        setup["r10_candidate_parameterization"] = {
            "family": scan["family"],
            "arm_source_seed": scan["arm_source_seed"],
            "static_gap_target_m": scan["gap_target_m"],
            "elevation_grid_deg": scan["elevation_grid_deg"],
            "gate_family_key": scan["gate_family_key"],
            "middle_pip_rule": scan["middle_pip_rule"],
            "selection_rule": scan["selection_rule"],
            "teacher_version": scan["teacher_version"],
            "screen_budget_episodes": wrap3b.R10_BUDGET_EPISODES,
            "screen_candidates": wrap3b.R10_SCREEN_CANDIDATES,
            "solver_module": wrap3b.solver_module_record(),
            "screen_population": {
                "rule": scan["selection_rule"],
                "ids": list(pop_ids),
            },
            "ranked_ids": list(scan["ranked_ids"]),
            "verification": verif,
            "note": ("WRAP3B shares the WRAP three-finger support set; frozen "
                     "gates are evaluated with that family key and teacher-v9 "
                     "plans are built from a plain-data WRAP view of the row "
                     "because support_names_for()/teacher.py must not change "
                     "(R3/R6 precedent)."),
        }
        setup["wrap3b_candidates"] = cands
    setup["hashes"] = dict(parent["hashes"])
    wrap3b_sha = sha256_file(Path(wrap3b.__file__))
    setup["hashes"]["r10_solver_wrap3b"] = {
        "path": str(Path(wrap3b.__file__).resolve().relative_to(REPO)),
        "sha256": wrap3b_sha,
    }
    metro = dict(setup.get("metrology_self_test") or {})
    metro["carried_from_r6"] = args.parent_r6_run
    setup["metrology_self_test"] = metro
    setup["research_episodes_run"] = 0
    with open(run_dir / "frozen_setup.json", "w", encoding="utf-8") as f:
        json.dump(frz.to_jsonable(setup), f, indent=1, sort_keys=False)
    setup_sha = sha256_file(run_dir / "frozen_setup.json")

    # 5. metrics / manifest --------------------------------------------------
    checks = {
        "parent_hashes": bool(parent_ok),
        "r10_selection_checks": bool(verif["pass"]),
        "r10_population_nonempty": bool(len(pop_ids) > 0),
        "audit_sources": bool(src_audit["ok"]),
        "audit_model": bool(model_audit["ok"]),
        "audit_runtime": bool(runtime_audit["ok"]),
        "criteria_synthetic": bool(synthetic["ok"]),
        "research_episodes_zero": True,
    }
    if r11:
        checks["r11_population_rule"] = bool(rule_ok)
        checks["r11_frozen_row_reproduction"] = bool(repro_ok)
        checks["r11_parent_a1_sha"] = bool(
            (selection_basis or {}).get("parent_r10_a1_scan_sha256")
            == R10_A1_PRELOAD_SCAN_SHA256)
    overall = all(checks.values())
    elapsed = time.time() - t0
    metrics = {
        "contract_id": args.contract_id,
        "run_id": args.run_id,
        "stage": "R11-freeze" if r11 else "R10-freeze",
        "research_episodes": 0,
        "git_available": False,
        "parent_r6": args.parent_r6_run,
        "population": list(screen_ids if r11 else pop_ids),
        "ranked_ids": list(scan["ranked_ids"]),
        "rows": [{
            "id": r["id"],
            "admissible": r["admissible"],
            "reason_failures": r["reason_failures"],
            "middle_engagement": {
                "pip0_rad": r["middle_engagement"]["pip0_rad"],
                "selected_pip_rad": r["middle_engagement"][
                    "selected_pip_rad"],
                "selected_gap_mm": (
                    None if r["middle_engagement"]["selected_gap_m"] is None
                    else r["middle_engagement"]["selected_gap_m"] * 1e3),
                "delta_vs_index_mm": (
                    None if r["middle_engagement"]["delta_vs_index_m"] is
                    None else
                    r["middle_engagement"]["delta_vs_index_m"] * 1e3),
                "within_tolerance": r["middle_engagement"][
                    "within_tolerance"],
                "n_points_in_band": (r["candidate"].get("scan") or {}).get(
                    "middle_pip", {}).get("n_points_in_band"),
            },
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
            "preflight": {
                "pass": r["preflight"]["pass"],
                "per_target_pass": r["preflight"]["per_target_pass"],
                "steps_equal_to_step_234":
                    r["preflight"]["steps_equal_to_step_234"],
                "window_steps_consistent":
                    r["preflight"]["window_steps_consistent"],
            },
            "mu_ratio": r["candidate"]["force_closure"][
                "required_mu_ratio"],
        } for r in scan["rows"]],
        "checks": checks,
        "overall_pass": bool(overall),
        "elapsed_s": float(elapsed),
    }
    if r11:
        metrics["parent_r10"] = args.parent_r10_run
        metrics["selection_basis"] = selection_basis
        metrics["reproduction"] = reproduction
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(frz.to_jsonable(metrics), f, indent=1)
    tool_paths = {
        "freeze_wrap3b": "scripts/mujoco_rl/pickup/freeze_wrap3b.py",
        "wrap3b": "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/"
                  "pickup/wrap3b.py",
        "wrap3": "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/"
                 "pickup/wrap3.py",
        "teacher": "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/"
                   "pickup/teacher.py",
        "contract_r10": "docs/research_agent/contracts/"
                        "EXP-20261203-PICKUP-007-middle-contact-wedge.md",
        "parent_frozen_setup": str(parent_path.relative_to(REPO)),
        "frozen_setup": str((run_dir / "frozen_setup.json").relative_to(REPO)),
    }
    if r11:
        tool_paths["contract_r11"] = (
            "docs/research_agent/contracts/"
            "EXP-20261210-PICKUP-008-single-candidate-lift.md")
        if a1_scan_path.is_file():
            tool_paths["parent_r10_a1_preload_scan"] = str(
                a1_scan_path.relative_to(REPO))
    manifest = {
        "schema_version": ("pickup-r11-freeze-manifest-1" if r11
                           else "pickup-r10-freeze-manifest-1"),
        "contract_id": args.contract_id,
        "run_id": args.run_id,
        "stage": "R11-freeze" if r11 else "R10-freeze",
        "research_episodes": 0,
        "git_available": False,
        "command": command,
        "environment": env_facts,
        "parent_r6": args.parent_r6_run,
        "parent_frozen_setup_sha256": sha256_file(parent_path),
        "file_sha256": {k: sha256_file(REPO / v) for k, v in tool_paths.items()},
        "frozen_setup_sha256": setup_sha,
        "population": list(screen_ids if r11 else pop_ids),
        "static_branch": ("none" if overall else
                          ("C-1" if not len(screen_ids if r11 else pop_ids)
                           else "protocol-error")),
        "pass": bool(overall),
        "created_utc": started_utc,
        "elapsed_s": float(elapsed),
    }
    if r11:
        manifest["parent_r10"] = args.parent_r10_run
        manifest["parent_r10_a1"] = args.parent_r10_a1
        manifest["parent_r10_a1_scan_sha256"] = (
            selection_basis or {}).get("parent_r10_a1_scan_sha256")
        manifest["r11_population_rule_ok"] = bool(rule_ok)
        manifest["r11_reproduction_match"] = bool(repro_ok)
    with open(run_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, default=float)
    log("[4] wrote frozen_setup.json sha256=%s" % setup_sha[:16])
    log("[5] R%s freeze %s%s; elapsed %.1f s; 0 episodes" % (
        "11" if r11 else "10",
        "PASS" if overall else "FAIL",
        "" if overall or len(screen_ids if r11 else pop_ids)
        else " (static branch C-1)",
        elapsed))
    log_file.close()
    return 0 if overall else 3


if __name__ == "__main__":
    sys.exit(main())
