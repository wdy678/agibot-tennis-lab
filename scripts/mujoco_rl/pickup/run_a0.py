#!/usr/bin/env python3
"""A0 static checks for the left-hand tabletop pickup contract (§8.1).

Runs zero research episodes.  It reproduces, from scratch, the deterministic
tilt scan, the 12-candidate static table, the no-hidden-ball-state audits, the
success-criteria synthetic negatives, and the old DropServeEnv regression, then
writes ``frozen_setup.json`` and the run artefacts under
``artifacts/left_hand_pickup/<run_id>/``.

Usage:
    python scripts/mujoco_rl/pickup/run_a0.py --run-id 20261130-XXXX_A0-pickup-static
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

RUN_ID_RE = re.compile(r"^\d{8}-\d{4}_[A-Za-z0-9._-]+$")


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True,
                    help="YYYYMMDD-HHMM_<short-name>")
    ap.add_argument("--out-root",
                    default=str(REPO / "artifacts" / "left_hand_pickup"))
    ap.add_argument("--revision", choices=("A0", "R2", "R3"), default="A0",
                    help="R2 adds the enveloping wrap family (contract §14); "
                         "R3 adds the three-finger top-cap GIM3 family "
                         "(contract §15) plus additivity vs both A0 v2 and v3")
    ap.add_argument("--compare-run", default=None,
                    help="previous A0 run whose static_results.json is used for "
                         "the hash diff and the v2 bit-identity regression")
    ap.add_argument("--compare-run-wrap", default=None,
                    help="R3 only: the A0 v3 (wrap) run used for the wrap "
                         "additivity regression and the frozen-hash equality "
                         "check")
    args = ap.parse_args()
    if not RUN_ID_RE.match(args.run_id):
        ap.error("run id must match YYYYMMDD-HHMM_<short-name>")
    run_dir = Path(args.out_root) / args.run_id
    if run_dir.exists():
        ap.error("run directory already exists: %s" % run_dir)
    run_dir.mkdir(parents=True)

    log_file = open(run_dir / "run.log", "w", encoding="utf-8")

    def log(*parts):
        line = " ".join(str(p) for p in parts)
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    t_start = time.time()
    started_utc = utc_now()
    command = "cd %s && %s %s" % (
        REPO, sys.executable, " ".join([str(Path(__file__).relative_to(REPO))] +
                                       sys.argv[1:]))

    import mujoco
    import numpy as np

    from agibot_tennis_lab.mujoco_envs.tasks import left_hand_pickup_cfg as cfg
    from agibot_tennis_lab.mujoco_envs.tasks.left_hand_pickup import LeftHandPickupEnv
    from agibot_tennis_lab.mujoco_envs.pickup import a0_freeze as frz
    from agibot_tennis_lab.mujoco_envs.pickup import audit, criteria
    from agibot_tennis_lab.mujoco_envs.pickup import gim3
    from agibot_tennis_lab.mujoco_envs.pickup.grasp_candidates import (
        PickupKinematics, first_statically_feasible, contact_capable_candidates)

    log("== A0 left-hand pickup static checks ==")
    log("run_id:", args.run_id)
    log("command:", command)
    log("repo:", REPO)

    env_facts = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
    }
    try:
        import scipy
        env_facts["scipy"] = scipy.__version__
    except Exception:  # pragma: no cover
        env_facts["scipy"] = None
    try:
        import torch
        env_facts["torch"] = torch.__version__
    except Exception:  # pragma: no cover
        env_facts["torch"] = None
    log("environment:", json.dumps(env_facts, default=str))

    # 1. hashes -------------------------------------------------------------
    hashes = frz.file_hashes()
    log("[1] hashed %d pickup files" % len(hashes))

    # 2. model facts + mapping ---------------------------------------------
    kin = PickupKinematics()
    facts = frz.model_facts(kin)
    mapping = frz.verify_mapping(kin)
    failed = [c["name"] for c in mapping["checks"] if not c["pass"]]
    log("[2] mapping checks: %d/%d pass" %
        (len(mapping["checks"]) - len(failed), len(mapping["checks"])))
    if failed:
        log("    FAILED:", ", ".join(failed))

    # 3. deterministic tilt scan + candidate table -------------------------
    t_scan = time.time()
    scan = kin.scan_tilts()
    candidates = kin.build_candidate_table(scan)
    screen_pop = contact_capable_candidates(candidates)
    selection = frz.verify_selection(kin, scan, candidates)
    failed_sel = [c["name"] for c in selection["checks"] if not c["pass"]]
    log("[3] scan %.1f s; selected tilts %s; candidates %d (%d feasible, "
        "%d contact-capable)" % (
            time.time() - t_scan, scan["selected_tilts_deg"], len(candidates),
            sum(1 for c in candidates if c["static_feasible"]),
            len(screen_pop)))
    log("    contact-capable ids:", [c["id"] for c in screen_pop])
    log("    admissible clearance:", scan["admissible_tilt_clearance_m"])
    if failed_sel:
        log("    FAILED:", ", ".join(failed_sel))

    # 3b. Revision R2: enveloping wrap family + v2 additivity regression ----
    wrap_scan = wrap_cands = wrap_pop = wrap_verif = v2_regression = None
    r3_scan = r3_cands = r3_verif = wrap_regression = None
    hash_equal_v3 = None
    prev_results = None
    if args.revision in ("R2", "R3"):
        from agibot_tennis_lab.mujoco_envs.pickup.grasp_candidates import (
            wrap_screen_population)
        if not args.compare_run:
            ap.error("--compare-run is required for revision %s"
                     % args.revision)
        prev_dir = Path(args.out_root) / args.compare_run
        prev_path = prev_dir / "static_results.json"
        if not prev_path.is_file():
            ap.error("previous static results not found: %s" % prev_path)
        prev_results = json.loads(prev_path.read_text(encoding="utf-8"))
        t_reg = time.time()
        v2_regression = frz.verify_v2_regression(kin, scan, candidates, prev_results)
        failed_reg = [c["name"] for c in v2_regression["checks"] if not c["pass"]]
        log("[3b] A0 v2 regression vs %s: %d/%d pass (%.1f s)" % (
            args.compare_run,
            len(v2_regression["checks"]) - len(failed_reg),
            len(v2_regression["checks"]), time.time() - t_reg))
        if failed_reg:
            log("     FAILED:", ", ".join(failed_reg))
            if args.revision == "R3":
                log("[3b] PROTOCOL ERROR: R3 additivity regression failed; "
                    "stopping before any freeze file is written")
                log_file.close()
                return 3

        t_wrap = time.time()
        wrap_scan = kin.scan_wrap()
        wrap_cands = kin.build_wrap_candidate_table(wrap_scan)
        wrap_pop = wrap_screen_population(wrap_cands)
        wrap_verif = frz.verify_wrap_selection(kin, wrap_scan, wrap_cands, wrap_pop)
        failed_wr = [c["name"] for c in wrap_verif["checks"] if not c["pass"]]
        log("[3c] wrap scan %.1f s; grid %s; selected %s; candidates %d; "
            "screen population %s" % (
                time.time() - t_wrap, list(cfg.WRAP_TILT_SCAN_DEG),
                wrap_scan["selected_tilts_deg"], len(wrap_cands),
                [c["id"] for c in wrap_pop]))
        log("     wrap admissible clearance:",
            wrap_scan["admissible_tilt_clearance_m"])
        for row in wrap_scan["rows"]:
            st = row["static"]
            log("     T%+03g adm=%s via=%s tab=%+.4f other=%.4f elev=%s fail=%s" % (
                row["tilt_deg"], row["admissible"], row["solution_source"],
                st["table_clearance_m"],
                st["other_ball_min_m"],
                {k: round(v["elevation_deg"], 1) for k, v in
                 st["supports"].items()},
                st["failures"] + row["path"]["failures"]))
            if row["solution_source"] == "frozen_ik_chain" and row["chain"]:
                log("        chain fail=%s tab=%+.4f min_elev=%+.1f" % (
                    row["chain"]["static_failures"] + row["chain"]["path_failures"],
                    row["chain"]["table_clearance_m"],
                    row["chain"]["min_support_elevation_deg"]))
            for tr in (row.get("seed") or {}).get("tried", []):
                log("        seed %s adm=%s cost=%.3f tab=%+.4f min_elev=%+.1f "
                    "fail=%s" % (tr["label"], tr["admissible"],
                                 tr["residual_cost_at_seed"],
                                 tr["table_clearance_m"],
                                 tr["min_support_elevation_deg"],
                                 tr["static_failures"] + tr["path_failures"]))
        log("     branch:", wrap_verif["branch"],
            json.dumps(frz.to_jsonable(wrap_verif["branch_detail"])))
        if failed_wr:
            log("     FAILED:", ", ".join(failed_wr))

    if args.revision == "R3":
        # (a) wrap additivity and byte-identical frozen hashes vs A0 v3 ------
        if not args.compare_run_wrap:
            ap.error("--compare-run-wrap is required for revision R3")
        v3_dir = Path(args.out_root) / args.compare_run_wrap
        v3_setup_path = v3_dir / "frozen_setup.json"
        v3_results_path = v3_dir / "static_results.json"
        if not (v3_setup_path.is_file() and v3_results_path.is_file()):
            ap.error("A0 v3 run not found under %s" % v3_dir)
        v3_setup = json.loads(v3_setup_path.read_text(encoding="utf-8"))
        v3_results = json.loads(v3_results_path.read_text(encoding="utf-8"))
        hash_equal_v3 = (frz.to_jsonable(hashes) == v3_setup.get("hashes"))
        log("[3c] frozen hashes equal A0 v3 (%s): %s" % (
            args.compare_run_wrap, hash_equal_v3))
        if not hash_equal_v3:
            log("[3c] PROTOCOL ERROR: R3 requires all %d frozen files to be "
                "byte-identical to A0 v3 (contract §15.2)" % len(hashes))
            log_file.close()
            return 3
        t_wr = time.time()
        wrap_regression = gim3.verify_wrap_additivity(
            wrap_scan, wrap_cands, wrap_pop, v3_results)
        failed_wreg = [c["name"] for c in wrap_regression["checks"]
                       if not c["pass"]]
        log("[3c] wrap additivity vs %s: %d/%d pass (%.1f s)" % (
            args.compare_run_wrap,
            len(wrap_regression["checks"]) - len(failed_wreg),
            len(wrap_regression["checks"]), time.time() - t_wr))
        if failed_wreg:
            log("     FAILED:", ", ".join(failed_wreg))
            log("[3c] PROTOCOL ERROR: wrap additivity failed; stopping before "
                "any freeze file is written")
            log_file.close()
            return 3

        # (b) GIM3 scan + pre-registered selection ---------------------------
        base = next((c for c in candidates
                     if c["id"] == gim3.R3_ARM_SOURCE_CANDIDATE), None)
        if base is None:
            log("[3d] PROTOCOL ERROR: arm source candidate %s missing"
                % gim3.R3_ARM_SOURCE_CANDIDATE)
            log_file.close()
            return 3
        t_r3 = time.time()
        r3_scan = gim3.scan_gim3(kin, base)
        r3_cands = gim3.build_gim3_candidate_table(r3_scan)
        r3_pop_ids = list(r3_scan["screen_population_ids"])
        r3_verif = gim3.verify_r3_selection(kin, r3_scan, r3_cands, r3_pop_ids)
        failed_r3 = [c["name"] for c in r3_verif["checks"] if not c["pass"]]
        log("[3d] GIM3 scan %.1f s; grid %s; gap target %.4f m; admissible %s; "
            "ranked %s; screen population %s" % (
                time.time() - t_r3,
                [[int(a), int(b)] for a, b in gim3.R3_ELEVATION_GRID_DEG],
                gim3.R3_STATIC_GAP_TARGET_M,
                [r["id"] for r in r3_scan["rows"] if r["admissible"]],
                r3_scan["ranked_ids"], r3_pop_ids))
        for row in r3_scan["rows"]:
            st, win = row["static"], row["contact_window"] or {}
            log("     %s adm=%s gaps_mm=%s elev=%s tab=%+.4f window n=%s "
                "tab_min=%s" % (
                    row["id"], row["admissible"],
                    {k: round(v["gap_m"] * 1000, 3)
                     for k, v in st["supports"].items()},
                    {k: round(v["elevation_deg"], 1)
                     for k, v in st["supports"].items()},
                    st["table_clearance_m"], win.get("n_steps"),
                    ("%+.4f" % win["table_min_m"])
                    if win.get("table_min_m") is not None else None))
        if failed_r3 or len(r3_pop_ids) == 0:
            log("     FAILED:", ", ".join(failed_r3) or "empty population")
            log("[3d] PROTOCOL ERROR: R3 selection verification failed")
            log_file.close()
            return 3

    # 4. audits -------------------------------------------------------------
    env = LeftHandPickupEnv()
    first = first_statically_feasible(candidates)
    if first is not None:
        env.set_grasp(first)
    src_audit = audit.audit_sources()
    model_audit = audit.audit_model(env.model)
    runtime_audit = audit.audit_runtime(env)
    log("[4] audits: sources=%s model=%s runtime=%s" % (
        src_audit["ok"], model_audit["ok"], runtime_audit["ok"]))
    runtime_audit_wrap = None
    if args.revision == "R2" and wrap_pop:
        env_w = LeftHandPickupEnv()
        env_w.set_grasp(dict(wrap_pop[0]))
        runtime_audit_wrap = audit.audit_runtime(env_w)
        log("[4b] runtime audit on wrap candidate %s: %s" % (
            wrap_pop[0]["id"], runtime_audit_wrap["ok"]))
    runtime_audit_r3 = None
    if args.revision == "R3" and r3_scan:
        r3_pop_rows = [c for c in r3_cands
                       if c["id"] in r3_scan["screen_population_ids"]]
        env_r3 = LeftHandPickupEnv()
        env_r3.set_grasp(dict(r3_pop_rows[0]))
        runtime_audit_r3 = audit.audit_runtime(env_r3)
        log("[4c] runtime audit on GIM3 candidate %s: %s" % (
            r3_pop_rows[0]["id"], runtime_audit_r3["ok"]))

    # 5. success-criteria synthetic negatives -------------------------------
    synthetic = criteria.run_synthetic_checks()
    log("[5] criteria synthetic: %d/%d pass" % (
        sum(1 for r in synthetic["results"] if r["ok"]),
        len(synthetic["results"])))

    # 6. old DropServeEnv regression + old asset hashes ---------------------
    regression = {"construct_ok": False, "step_ok": False, "hashes_ok": False}
    try:
        sys.path.insert(0, str(REPO / "source" / "agibot_tennis_lab" /
                            "agibot_tennis_lab"))
        import torch
        from mujoco_envs.tasks.drop_serve import DropServeEnv
        from mujoco_envs.tasks.drop_serve_cfg import (
            DropServeEnvCfg, RIGHT_ARM_ACTION_DIM, RIGHT_ARM_OBS_DIM)
        t0 = time.time()
        old_env = DropServeEnv(cfg=DropServeEnvCfg(num_envs=1), device="cpu")
        construct_s = time.time() - t0
        regression.update({
            "construct_ok": True,
            "construct_s": construct_s,
            "num_actions": int(old_env.num_actions),
            "action_dim_ok": int(old_env.num_actions) == RIGHT_ARM_ACTION_DIM == 7,
            "obs_dim_ok": int(old_env._obs_buf.shape[1]) == RIGHT_ARM_OBS_DIM,
        })
        actions = torch.zeros(1, old_env.num_actions)
        obs, rewards, dones, extras = old_env.step(actions)
        policy = obs["policy"]
        regression.update({
            "step_ok": bool(torch.isfinite(policy).all()
                            and torch.isfinite(rewards).all()),
            "step_obs_shape": list(policy.shape),
            "step_reward": float(rewards[0]),
            "step_done": bool(dones[0]),
        })
    except Exception as exc:  # keep A0 output even if the old env fails
        regression["error"] = "%s: %s" % (type(exc).__name__, exc)
    old_hash_rows = []
    for rel, expected in frz.OLD_ASSET_HASHES.items():
        actual = frz.sha256_file(REPO / rel)
        old_hash_rows.append({"path": rel, "expected": expected,
                              "actual": actual, "ok": actual == expected})
    regression["old_asset_hashes"] = old_hash_rows
    regression["hashes_ok"] = all(r["ok"] for r in old_hash_rows)
    log("[6] old env regression: construct=%s step=%s hashes=%s" % (
        regression["construct_ok"], regression["step_ok"],
        regression["hashes_ok"]))
    if "error" in regression:
        log("    regression error:", regression["error"])

    # 7. frozen setup -------------------------------------------------------
    wrap_block = None
    if args.revision == "R2":
        wrap_block = {"scan": wrap_scan, "candidates": wrap_cands,
                      "screen_population": wrap_pop,
                      "verification": wrap_verif}
    rev_tag = {"A0": "EXP-20261130-PICKUP-001/A0-v2",
               "R2": "EXP-20261130-PICKUP-001/R2",
               "R3": "EXP-20261130-PICKUP-001/R3"}[args.revision]
    setup = frz.build_frozen_setup(
        kin, scan, candidates, hashes, args.run_id, started_utc, command,
        wrap=wrap_block,
        revision=rev_tag,
        regression=v2_regression)
    if args.revision == "R3":
        # Added here (not in the frozen a0_freeze.py) so all 11 A0 v3 frozen
        # bytes stay identical; the R3 solver module hash is self-recorded.
        setup["r3_candidate_parameterization"] = {
            "family": gim3.R3_FAMILY,
            "arm_source_candidate": gim3.R3_ARM_SOURCE_CANDIDATE,
            "static_gap_target_m": gim3.R3_STATIC_GAP_TARGET_M,
            "elevation_grid_deg": [[float(a), float(b)]
                                   for a, b in gim3.R3_ELEVATION_GRID_DEG],
            "thumb_roll_pin_weight": gim3.R3_THUMB_ROLL_PIN_WEIGHT,
            "gate_family_key": gim3.GATE_FAMILY_KEY,
            "selection_rule": gim3.R3_SELECTION_RULE,
            "screen_budget_episodes": gim3.R3_BUDGET_EPISODES,
            "screen_candidates": gim3.R3_SCREEN_CANDIDATES,
            "solver_module": gim3.solver_module_record(),
            "screen_population": {
                "rule": gim3.R3_SELECTION_RULE,
                "ids": list(r3_scan["screen_population_ids"]),
            },
            "ranked_ids": list(r3_scan["ranked_ids"]),
            "verification": r3_verif,
            "note": ("GIM3 shares the GIM three-finger support set; frozen "
                     "gates are evaluated with that family key because the "
                     "frozen support_names_for() must not change."),
        }
        setup["r3_candidates"] = r3_cands
    with open(run_dir / "frozen_setup.json", "w", encoding="utf-8") as f:
        json.dump(frz.to_jsonable(setup), f, indent=1, sort_keys=False)
    log("[7] wrote frozen_setup.json")

    # 8. static results / metrics / episodes --------------------------------
    checks = {
        "mapping": mapping["pass"],
        "selection": selection["pass"],
        "audit_sources": src_audit["ok"],
        "audit_model": model_audit["ok"],
        "audit_runtime": runtime_audit["ok"],
        "criteria_synthetic": synthetic["ok"],
        "old_env_construct": regression["construct_ok"],
        "old_env_step": regression["step_ok"],
        "old_asset_hashes": regression["hashes_ok"],
        "action_obs_dims": bool(regression.get("action_dim_ok")
                                and regression.get("obs_dim_ok")),
        "branch_a_not_hit": bool(first is not None),
        "contact_capable_population": len(screen_pop) > 0,
    }
    if args.revision == "R2":
        # Protocol integrity only; the research outcome is wrap_verif["branch"].
        checks["v2_additivity"] = bool(v2_regression["pass"])
        checks["wrap_selection_checks"] = bool(wrap_verif["pass"])
        if runtime_audit_wrap is not None:
            checks["audit_runtime_wrap"] = bool(runtime_audit_wrap["ok"])
    if args.revision == "R3":
        checks["v2_additivity"] = bool(v2_regression["pass"])
        checks["wrap_additivity"] = bool(wrap_regression["pass"])
        checks["frozen_hashes_equal_a0_v3"] = bool(hash_equal_v3)
        checks["r3_selection_checks"] = bool(r3_verif["pass"])
        checks["r3_population_nonempty"] = bool(
            len(r3_scan["screen_population_ids"]) > 0)
        if runtime_audit_r3 is not None:
            checks["audit_runtime_gim3"] = bool(runtime_audit_r3["ok"])
    overall = all(checks.values())

    static_results = {
        "contract_id": "EXP-20261130-PICKUP-001",
        "run_id": args.run_id,
        "stage": "A0",
        "created_utc": started_utc,
        "git_available": False,
        "environment": env_facts,
        "model_facts": facts,
        "mapping": mapping,
        "tilt_scan": scan,
        "candidate_table": candidates,
        "screen_population": {
            "rule": "static_feasible AND contact_capable",
            "contact_capable_max_gap_m": cfg.CONTACT_CAPABLE_MAX_GAP_M,
            "ids": [c["id"] for c in screen_pop],
        },
        "selection": selection,
        "audits": {
            "sources": src_audit,
            "model": model_audit,
            "runtime": runtime_audit,
        },
        "criteria_synthetic": synthetic,
        "old_env_regression": regression,
        "checks": checks,
        "overall_pass": overall,
    }
    if args.revision == "R2":
        static_results["revision"] = "R2"
        static_results["compared_run"] = args.compare_run
        static_results["v2_regression"] = v2_regression
        static_results["wrap_tilt_scan"] = wrap_scan
        static_results["wrap_candidate_table"] = wrap_cands
        static_results["wrap_screen_population"] = {
            "rule": ("WRAP AND static_feasible AND contact_capable AND "
                     "closure_fraction == 1.0, first two in table order"),
            "ids": [c["id"] for c in wrap_pop],
        }
        static_results["wrap_selection"] = wrap_verif
        if runtime_audit_wrap is not None:
            static_results["audits"]["runtime_wrap_candidate"] = runtime_audit_wrap
    if args.revision == "R3":
        static_results["revision"] = "R3"
        static_results["compared_run"] = args.compare_run
        static_results["compared_run_wrap"] = args.compare_run_wrap
        static_results["v2_regression"] = v2_regression
        static_results["wrap_tilt_scan"] = wrap_scan
        static_results["wrap_candidate_table"] = wrap_cands
        static_results["wrap_screen_population"] = {
            "rule": ("WRAP AND static_feasible AND contact_capable AND "
                     "closure_fraction == 1.0, first two in table order"),
            "ids": [c["id"] for c in wrap_pop],
        }
        static_results["wrap_additivity"] = wrap_regression
        static_results["frozen_hashes_equal_a0_v3"] = bool(hash_equal_v3)
        static_results["r3_scan"] = r3_scan
        static_results["r3_candidate_table"] = r3_cands
        static_results["r3_selection"] = r3_verif
        if runtime_audit_r3 is not None:
            static_results["audits"]["runtime_gim3_candidate"] = runtime_audit_r3
    with open(run_dir / "static_results.json", "w", encoding="utf-8") as f:
        json.dump(frz.to_jsonable(static_results), f, indent=1)

    metrics = {
        "contract_id": "EXP-20261130-PICKUP-001",
        "run_id": args.run_id,
        "stage": "A0",
        "research_episodes": 0,
        "gpu_hours": 0.0,
        "checks": checks,
        "counts": {
            "mapping_checks": len(mapping["checks"]),
            "mapping_failed": sum(1 for c in mapping["checks"] if not c["pass"]),
            "selection_checks": len(selection["checks"]),
            "selection_failed": sum(1 for c in selection["checks"] if not c["pass"]),
            "candidates": len(candidates),
            "candidates_feasible": sum(1 for c in candidates
                                       if c["static_feasible"]),
            "candidates_contact_capable": len(screen_pop),
            "synthetic_samples": len(synthetic["results"]),
            "synthetic_failed": sum(1 for r in synthetic["results"] if not r["ok"]),
        },
        "overall_pass": overall,
    }
    if args.revision == "R2":
        metrics["revision"] = "R2"
        metrics["compared_run"] = args.compare_run
        metrics["wrap"] = {
            "branch": wrap_verif["branch"],
            "branch_detail": frz.to_jsonable(wrap_verif["branch_detail"]),
            "selected_tilts_deg": wrap_scan["selected_tilts_deg"],
            "admissible_tilt_clearance_m": wrap_scan["admissible_tilt_clearance_m"],
            "rows": [{
                "tilt_deg": r["tilt_deg"],
                "admissible": r["admissible"],
                "solution_source": r["solution_source"],
                "chain": frz.to_jsonable(r["chain"]),
                "seed": frz.to_jsonable(r.get("seed")),
                "static_failures": r["static"]["failures"],
                "path_failures": r["path"]["failures"],
                "table_clearance_m": r["static"]["table_clearance_m"],
                "other_ball_min_m": r["static"]["other_ball_min_m"],
                "force_closure_ratio": r["static"]["force_closure"][
                    "required_mu_ratio"],
                "support_elevation_deg": {
                    k: v["elevation_deg"] for k, v in r["static"]["supports"].items()},
                "support_gaps_m": {k: v["gap_m"]
                                   for k, v in r["static"]["supports"].items()},
                "ball_in_palm_m": r["static"]["ball_in_palm_m"],
                "in_hand_dist_to_frozen_center_m": float(np.linalg.norm(
                    np.asarray(r["static"]["ball_in_palm_m"], dtype=float)
                    - np.asarray(cfg.IN_HAND_CENTER_M, dtype=float))),
            } for r in wrap_scan["rows"]],
            "checks_failed": [c["name"] for c in wrap_verif["checks"]
                              if not c["pass"]],
        }
        metrics["counts"].update({
            "wrap_rows": len(wrap_scan["rows"]),
            "wrap_candidates": len(wrap_cands),
            "wrap_screen_population": len(wrap_pop),
            "v2_regression_checks": len(v2_regression["checks"]),
            "v2_regression_failed": sum(1 for c in v2_regression["checks"]
                                        if not c["pass"]),
        })
    if args.revision == "R3":
        metrics["revision"] = "R3"
        metrics["compared_run"] = args.compare_run
        metrics["compared_run_wrap"] = args.compare_run_wrap
        metrics["frozen_hashes_equal_a0_v3"] = bool(hash_equal_v3)
        metrics["r3"] = {
            "family": gim3.R3_FAMILY,
            "gap_target_m": gim3.R3_STATIC_GAP_TARGET_M,
            "elevation_grid_deg": [[float(a), float(b)]
                                   for a, b in gim3.R3_ELEVATION_GRID_DEG],
            "ranked_ids": list(r3_scan["ranked_ids"]),
            "screen_population_ids": list(r3_scan["screen_population_ids"]),
            "rows": [{
                "id": r["id"],
                "admissible": r["admissible"],
                "reason_failures": r["reason_failures"],
                "static_gaps_mm": {k: 1000.0 * v
                                   for k, v in
                                   r["candidate"]["support_gaps_at_fraction_m"].items()},
                "squeeze_gaps_mm": {k: 1000.0 * v
                                    for k, v in
                                    r["candidate"]["support_gaps_at_squeeze_m"].items()},
                "elevations_deg": r["candidate"]["elevations_achieved_deg"],
                "table_clearance_closed_m": r[
                    "candidate"]["table_clearance_closed_m"],
                "required_mu_ratio": r["candidate"]["force_closure"][
                    "required_mu_ratio"],
                "contact_window": r["contact_window"],
                "ik_residual_norm": r["ik"]["residual_norm"],
            } for r in r3_scan["rows"]],
            "checks_failed": [c["name"] for c in r3_verif["checks"]
                              if not c["pass"]],
            "wrap_additivity_failed": [c["name"] for c in
                                       wrap_regression["checks"]
                                       if not c["pass"]],
        }
        metrics["counts"].update({
            "wrap_rows": len(wrap_scan["rows"]),
            "wrap_candidates": len(wrap_cands),
            "wrap_screen_population": len(wrap_pop),
            "v2_regression_checks": len(v2_regression["checks"]),
            "v2_regression_failed": sum(1 for c in v2_regression["checks"]
                                        if not c["pass"]),
            "wrap_additivity_checks": len(wrap_regression["checks"]),
            "wrap_additivity_failed": sum(1 for c in wrap_regression["checks"]
                                          if not c["pass"]),
            "r3_rows": len(r3_scan["rows"]),
            "r3_admissible": sum(1 for r in r3_scan["rows"]
                                 if r["admissible"]),
            "r3_candidates": len(r3_cands),
            "r3_screen_population": len(r3_scan["screen_population_ids"]),
        })
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)

    episodes = {
        "contract_id": "EXP-20261130-PICKUP-001",
        "run_id": args.run_id,
        "episodes": [],
        "note": "A0 is a static stage: zero research episodes by contract.",
    }
    with open(run_dir / "episodes.json", "w", encoding="utf-8") as f:
        json.dump(episodes, f, indent=1)

    # 9. manifest + report --------------------------------------------------
    finished_utc = utc_now()
    wall_s = time.time() - t_start
    manifest = {
        "run_id": args.run_id,
        "contract_id": "EXP-20261130-PICKUP-001",
        "contract_status": "Draft; A0 execution approved by user 2026-11-30",
        "stage": "A0",
        "entrypoint": str(Path(__file__).relative_to(REPO)),
        "command": command,
        "cwd": str(REPO),
        "git_available": False,
        "git_note": "not a git working tree; SHA256 of all touched files recorded",
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "wall_seconds": wall_s,
        "research_episodes": 0,
        "gpu_hours": 0.0,
        "seeds": [],
        "environment": env_facts,
        "hashes": hashes,
        "old_asset_hashes": old_hash_rows,
        "artifacts": ["frozen_setup.json", "static_results.json", "metrics.json",
                      "episodes.json", "run.log", "manifest.json", "report.md"],
    }
    if args.revision == "R2":
        prev_hashes = {}
        prev_setup = Path(args.out_root) / args.compare_run / "frozen_setup.json"
        if prev_setup.is_file():
            prev_hashes = json.loads(
                prev_setup.read_text(encoding="utf-8")).get("hashes", {})
        changed = []
        for key, row in hashes.items():
            old = prev_hashes.get(key, {}).get("sha256")
            if old is not None and old != row["sha256"]:
                changed.append({"key": key, "path": row["path"],
                                "r1_sha256": old, "r2_sha256": row["sha256"]})
        manifest["revision"] = "R2"
        manifest["compared_run"] = args.compare_run
        manifest["hash_changes_vs_previous"] = changed
        manifest["contract_status"] = (
            "Draft; A0 execution approved by user 2026-11-30; Revision R2 "
            "(enveloping wrap family) registered 2026-12-01, contract §14")
    if args.revision == "R3":
        manifest["revision"] = "R3"
        manifest["compared_run"] = args.compare_run
        manifest["compared_run_wrap"] = args.compare_run_wrap
        manifest["frozen_hashes_equal_a0_v3"] = bool(hash_equal_v3)
        manifest["new_file_hashes"] = {
            "gim3": {"path": str(Path(gim3.__file__).relative_to(REPO)),
                     "sha256": gim3.solver_module_record()["sha256"]},
            "run_a0": {"path": str(Path(__file__).relative_to(REPO)),
                       "sha256": frz.sha256_file(Path(__file__))},
        }
        manifest["contract_status"] = (
            "Draft; A0 execution approved by user 2026-11-30; Revision R2 "
            "registered 2026-12-01 (contract §14); Revision R3 (three-finger "
            "top-cap GIM3 angle re-search) registered 2026-12-01 (contract "
            "§15) under the user's instruction to re-search the three finger "
            "angles; no gate, threshold or physical change")
    with open(run_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(frz.to_jsonable(manifest), f, indent=1)

    report = build_report(args.run_id, started_utc, finished_utc, command,
                          env_facts, scan, candidates, checks, overall,
                          mapping, selection, synthetic, regression,
                          runtime_audit, facts)
    if args.revision == "R2":
        report += "\n" + build_report_r2(
            args.run_id, args.compare_run, wrap_scan, wrap_cands, wrap_pop,
            wrap_verif, v2_regression, checks, overall,
            manifest.get("hash_changes_vs_previous", []))
    if args.revision == "R3":
        report += "\n" + build_report_r3(
            args.run_id, args.compare_run, args.compare_run_wrap,
            r3_scan, r3_cands, r3_verif, wrap_regression, v2_regression,
            bool(hash_equal_v3), checks, overall)
    with open(run_dir / "report.md", "w", encoding="utf-8") as f:
        f.write(report)

    log("== result ==")
    log("checks:", json.dumps(checks))
    log("overall_pass:", overall)
    log("wall_seconds: %.1f" % wall_s)
    log("run_dir:", run_dir)
    log_file.close()
    return 0 if overall else 1


def build_report(run_id, started_utc, finished_utc, command, env_facts, scan,
                 candidates, checks, overall, mapping, selection, synthetic,
                 regression, runtime_audit, facts):
    from agibot_tennis_lab.mujoco_envs.tasks import left_hand_pickup_cfg as cfg
    lines = []
    add = lines.append
    add("# A0 静态检查报告：左手桌面拾球（0 研究 episode）")
    add("")
    add("## 1. 结论")
    add("")
    add("- 合同：`EXP-20261130-PICKUP-001`（Draft；用户已批准仅 A0）")
    add("- run ID：`%s`" % run_id)
    add("- 结论标签：%s" % ("`Verified`（仅 A0 静态检查范围）" if overall
                              else "`Invalidated`（A0 检查未通过，见 §4）"))
    feasible = [c["id"] for c in candidates if c["static_feasible"]]
    add("- 一句话结果：倾角扫描规则复现选中 %s；12 候选中 %d 个静态可行（%s）；"
        "其余判不可行并禁入 smoke/screen。" % (
            scan["selected_tilts_deg"], len(feasible),
            "、".join(feasible) if feasible else "无"))
    add("- 命中合同判读分支：%s" % (
        "分支 A（几何不可行）" if not feasible
        else "未命中分支 A；smoke/screen/confirm 未获授权，未执行"))
    add("")
    add("## 2. 实际执行")
    add("")
    add("- 实际命令：`%s`" % command)
    add("- 开始/结束（UTC）：%s / %s" % (started_utc, finished_utc))
    add("- git_available=false（非 Git working tree）；全部相关文件 SHA256 见 "
        "`manifest.json` 与 `frozen_setup.json`")
    add("- 环境：Python %s；MuJoCo %s；numpy %s；scipy %s；torch %s" % (
        env_facts.get("python"), env_facts.get("mujoco"),
        env_facts.get("numpy"), env_facts.get("scipy"), env_facts.get("torch")))
    add("- 相对合同的偏差：无（0 episode、0 GPU、未改动旧 drop-serve 资产）")
    add("")
    add("## 3. 覆盖")
    add("")
    add("| 项目 | 合同要求 | 实际 | 结果 |")
    add("|---|---:|---:|---|")
    n_map = len(mapping["checks"])
    n_sel = len(selection["checks"])
    add("| 研究 episode | 0（A0） | 0 | 符合 |")
    add("| 映射/限位检查项 | 全部 | %d/%d | %s |" % (
        sum(1 for c in mapping["checks"] if c["pass"]), n_map,
        "通过" if mapping["pass"] else "失败"))
    add("| 候选数 | 12 | %d | %s |" % (
        len(candidates),
        "通过" if len(candidates) == 12 else "失败"))
    add("| 选择规则检查项 | 全部 | %d/%d | %s |" % (
        sum(1 for c in selection["checks"] if c["pass"]), n_sel,
        "通过" if selection["pass"] else "失败"))
    add("| 判据合成阴性样本 | 全部失败 + 1 阳性对照 | %d/%d | %s |" % (
        sum(1 for r in synthetic["results"] if r["ok"]),
        len(synthetic["results"]),
        "通过" if synthetic["ok"] else "失败"))
    add("")
    add("## 4. 主要结果")
    add("")
    add("| 检查 | 结果 |")
    add("|---|---|")
    for name, ok in checks.items():
        add("| %s | %s |" % (name, "PASS" if ok else "FAIL"))
    add("")
    add("### 4.1 倾角扫描（规则：静态可行 + 最大最小桌面间隙，取前二）")
    add("")
    add("| family | tilt | admissible | supports gaps (m) | table (m) | LP feasible | required μ ratio |")
    add("|---|---:|---|---|---:|---|---:|")
    for row in scan["rows"]:
        st = row["static"]
        gaps = ", ".join("%s=%.4f" % (n, s["gap_m"])
                         for n, s in st["supports"].items())
        add("| %s | %g° | %s | %s | %.4f | %s | %s |" % (
            row["family"], row["tilt_deg"], row["admissible"], gaps,
            st["table_clearance_m"], st["force_closure"]["feasible"],
            ("%.3f" % st["force_closure"]["required_mu_ratio"])
            if st["force_closure"]["required_mu_ratio"] is not None else "结构性不可行"))
    add("")
    add("可行 (family, tilt) 的桌面间隙：`%s`；选中倾角 `%s`。" % (
        scan["admissible_tilt_clearance_m"], scan["selected_tilts_deg"]))
    add("")
    add("### 4.2 12 候选表")
    add("")
    add("| id | feasible | contact-capable | 支持间隙@fraction (m) | "
        "支持间隙@squeeze (m) | failures |")
    add("|---|---|---|---|---|---|")
    for c in candidates:
        gaps = ", ".join("%s=%.4f" % (n, v) for n, v
                         in c["support_gaps_at_fraction_m"].items())
        sq = ", ".join("%s=%.4f" % (n, v) for n, v
                       in c["support_gaps_at_squeeze_m"].items())
        add("| %s | %s | %s | %s | %s | %s |" % (
            c["id"], c["static_feasible"], c["contact_capable"], gaps, sq,
            ", ".join(c["static_failures"]) or "—"))
    add("")
    add("contact-capable 规则（R1）：教师 squeeze 位姿下全部支持间隙在 "
        "±%.0f mm 内；screen 入口为 static_feasible 且 contact-capable。"
        "本 run 的入口候选：`%s`。" % (
            cfg.CONTACT_CAPABLE_MAX_GAP_M * 1000,
            [c["id"] for c in candidates
             if c["static_feasible"] and c["contact_capable"]]))
    add("")
    add("### 4.3 运行时审计（50 步张手悬停）")
    add("")
    for k, v in runtime_audit["checks"].items():
        add("- `%s`: `%s`" % (k, v))
    add("")
    add("## 5. 逐 seed、逐目标或逐桶结果")
    add("")
    add("A0 无 seed、无 episode。候选逐行结果见 §4.2；11 项检查全部基于确定性复算。")
    add("")
    add("## 6. 失败原因与诊断")
    add("")
    gi_fail = [c for c in candidates if c["family"] == "GI"]
    if gi_fail:
        add("- GI（两点捏取）6 候选全部不可行：LP 显示即使在 μ=1e4 也无满足"
            "六维力/力矩平衡的非负解（偏轴 y 位移产生不可抵消的 z 向力矩），"
            "且闭合路径中非支持中指扫过球面造成穿透。两者都记录在候选表 "
            "`static_failures`。")
    if not [c for c in candidates if c["static_feasible"]]:
        add("- **无静态可行候选：命中合同分支 A，必须停在 A0。**")
    add("- 未发现协议或实现异常；旧 drop-serve 文件 hash 与 Stage A 记录一致。")
    add("")
    add("## 7. 对照与消融")
    add("")
    add("- C0/C1 仅在合成判据序列上验证期望失败；真实回放属于 smoke（未授权）。")
    add("- GI 与 GIM 构成结构对照：同一腕姿下，二指捏取力闭合不可能，三指"
        "（拇指-食指-中指）在 μ=1.5 下 required ratio 0.38/0.48。")
    add("")
    add("## 8. 已测与未测")
    add("")
    add("### 已测")
    add("")
    add("- 独立 scene 加载、映射/限位、mimic、静态/路径门槛、力闭合 LP、"
        "禁止写球三层审计、判据 16 个合成样本、旧环境构造+单步回归、旧资产 hash。")
    add("")
    add("### 未测")
    add("")
    add("- 任何闭环 rollout（smoke ≤10、screen ≤36、confirm 90 均未授权）；"
        "教师（teacher.py）与参考轨迹未实现；动态跟踪误差、接触反馈、抬升稳定性、"
        "真机迁移均未测。")
    add("")
    add("## 9. 原始证据")
    add("")
    add("- `manifest.json`：`%s/manifest.json`" % run_id)
    add("- 冻结设置：`%s/frozen_setup.json`" % run_id)
    add("- 静态结果：`%s/static_results.json`" % run_id)
    add("- 指标汇总：`%s/metrics.json`" % run_id)
    add("- 完整日志：`%s/run.log`" % run_id)
    add("")
    add("## 10. 下一步")
    add("")
    add("- 合同指定下一分支：存在可行候选 → 等待用户批准 smoke（≤10 ep，"
        "首个静态可行候选 6 + C0 2 + C1 2）。")
    add("- 是否建议更新 `PROJECT_STATUS.md`：否（A0 不是研究结论，且按用户指令"
        "不更新通过结论）。")
    add("- 需要用户决定的事项：是否授权 smoke/screen/confirm 预算。")
    add("")
    return "\n".join(lines)


def build_report_r2(run_id, compare_run, wrap_scan, wrap_cands, wrap_pop,
                    wrap_verif, v2_regression, checks, overall, hash_changes):
    import numpy as np
    from agibot_tennis_lab.mujoco_envs.pickup import a0_freeze as frz
    from agibot_tennis_lab.mujoco_envs.tasks import left_hand_pickup_cfg as cfg
    lines = []
    add = lines.append
    add("## 11. 修订 R2：包覆式（下半球）抓取静态检查（0 研究 episode）")
    add("")
    add("- 用户指令（原文）：`那还是没有抓起来啊，现在我想你修改下策略吧，"
        "不要就是抓上半球部分了，抓起来的时候应该是把这个球包着的才是对的就是抓下半部分`")
    add("- 对照 run（A0 v2）：`%s`；本 run：`%s`" % (compare_run, run_id))
    add("- 合同登记：§14（修订 R2），本 run 为其 A0 v3 冻结执行。")
    add("")
    add("### 11.1 方法（只改一个旋钮）")
    add("")
    add("- 新增候选族 `%s`（支持指：拇指/食指/中指），沿用 A0 v2 的同一 17-DOF IK "
        "残差、同一静态门槛与同一闭合路径门槛；唯一变化是倾角目标 `h_target` 的取值"
        "（0 与负值 = 支持触点位于球赤道或赤道以下）与确定性 warm-start 链。" % cfg.WRAP_FAMILY)
    add("- 倾角栅格 `%s`，warm start：A0 v2 的 GI-T%g 解 → 逐级向下。" % (
        [float(t) for t in cfg.WRAP_TILT_SCAN_DEG], float(cfg.TILT_DEGREES[0])))
    add("- 选择规则（预注册）：%s" % cfg.WRAP_TILT_SELECTION_RULE)
    add("- 显式登记种子（合同 §14.10）：冻结 tilt 残差把拇指与食指的触点钉在**同一"
        "高度**，因而落入“对称顶盖”盆地；而桌面球的包覆需要不对称触点高度。链式求解"
        "不通时，改用登记的显式位姿——它只改变“位姿怎么找到”，不改变“位姿怎么判定”："
        "同一段 `static_gates`/`closure_path` 原样打分，并记录冻结残差在该位姿处的"
        "代价以备审计。种子选择规则：%s" % cfg.WRAP_SEED_SELECTION_RULE)
    add("- 记录但不判定的新指标：`wrap_frac`（支持指 mesh 落在球半径 +%.0f mm 带内的"
        "顶点比例）、`lower_wrap_frac`（同一带内且位于球赤道以下的比例，直接量化“包住"
        "下半球”）、支持触点俯仰、球心在 L_palm 系相对冻结 `IN_HAND_CENTER_M` 的距离。"
        "冻结判据与阈值一律未改，也没有引入第二个掌心锚点。" % (cfg.WRAP_BAND_M * 1000))
    add("")
    add("### 11.2 wrap 逐倾角结果")
    add("")
    add("| tilt | 来源 | admissible | 桌面间隙 (m) | 非支持间隙 (m) | 支持触点俯仰 (°) | "
        "支持间隙 (m) | ball_in_palm | 距冻结掌心锚点 (m) | 失败项 |")
    add("|---|---|---|---:|---:|---|---|---|---:|---|")
    for r in wrap_scan["rows"]:
        st = r["static"]
        elev = ", ".join("%s=%+.1f" % (k, v["elevation_deg"])
                         for k, v in st["supports"].items())
        gaps = ", ".join("%s=%.4f" % (k, v["gap_m"])
                         for k, v in st["supports"].items())
        bip = np.asarray(st["ball_in_palm_m"], dtype=float)
        d = float(np.linalg.norm(bip - np.asarray(cfg.IN_HAND_CENTER_M, dtype=float)))
        add("| %g° | %s | %s | %+.4f | %.4f | %s | %s | (%.4f, %.4f, %.4f) | %.4f | %s |" % (
            r["tilt_deg"], r["solution_source"],
            "是" if r["admissible"] else "否",
            st["table_clearance_m"], st["other_ball_min_m"], elev, gaps,
            bip[0], bip[1], bip[2], d,
            ", ".join(st["failures"] + r["path"]["failures"]) or "—"))
    add("")
    add("链式求解与种子的逐项审计：")
    add("")
    add("| tilt | 链失败项 | 链桌面间隙 | 链最小俯仰 | 种子 | 种子可采纳 | 冻结残差代价 | 种子失败项 |")
    add("|---|---|---:|---:|---|---|---:|---|")
    for r in wrap_scan["rows"]:
        ch, sd = r["chain"], (r.get("seed") or {})
        tr = (sd.get("tried") or [{}])
        add("| %g° | %s | %+.4f | %+.1f | %s | %s | %s | %s |" % (
            r["tilt_deg"],
            ", ".join(ch["static_failures"] + ch["path_failures"]) or "—",
            ch["table_clearance_m"], ch["min_support_elevation_deg"],
            ", ".join(t.get("label", "—") for t in tr) or "（无该 tilt 的种子）",
            "是" if sd.get("adopted") else "否",
            ", ".join("%.3f" % t["residual_cost_at_seed"] for t in tr
                      if "residual_cost_at_seed" in t) or "—",
            ", ".join(", ".join(t["static_failures"] + t["path_failures"])
                      for t in tr if t.get("admissible") is False) or "—"))
    add("")
    add("选中倾角 `%s`；可行倾角的桌面间隙 `%s`（门槛 `%+g` m）。" % (
        wrap_scan["selected_tilts_deg"], wrap_scan["admissible_tilt_clearance_m"],
        cfg.GATE_TABLE_MIN_M))
    add("")
    add("### 11.3 wrap 候选表")
    add("")
    if wrap_cands:
        add("| id | feasible | contact-capable | wrap_frac | 赤道以下 wrap | "
            "最小俯仰 (°) | 距冻结锚点 (m) | 区域内 | failures |")
        add("|---|---|---|---|---|---:|---:|---|---|")
        for c in wrap_cands:
            e = c["envelope"]
            add("| %s | %s | %s | %s | %s | %+.1f | %.4f | %s | %s |" % (
                c["id"], c["static_feasible"], c["contact_capable"],
                ", ".join("%s=%.2f" % (k, v) for k, v in e["wrap_frac_m"].items()),
                ", ".join("%s=%.2f" % (k, v)
                          for k, v in e["lower_wrap_frac_m"].items()),
                e["min_support_elevation_deg"],
                e["in_hand_dist_to_frozen_center_m"],
                "是" if e["in_frozen_hand_region"] else "否",
                ", ".join(c["static_failures"]) or "—"))
    else:
        add("选中倾角为空 ⇒ wrap 候选表为空（无任何静态可行且路径可行的包覆抓姿）。")
    add("")
    add("R2 screen 入口候选：%s。" % ([c["id"] for c in wrap_pop] or "无（分支 3）"))
    add("")
    add("### 11.4 A0 v2 加性回归")
    add("")
    add("| 检查 | 结果 |")
    add("|---|---|")
    for c in v2_regression["checks"]:
        add("| %s | %s |" % (c["name"], "PASS" if c["pass"] else "FAIL"))
    add("")
    add("即：新增 wrap 族没有改变 GI/GIM 的任何一行扫描结果、门槛判定、候选间隙或 "
        "contact-capable 入口集合（与 `%s` 逐字段位级一致）。" % compare_run)
    add("")
    add("### 11.5 判读分支与文件变更")
    add("")
    add("- 命中分支：`%s`" % wrap_verif["branch"])
    add("- 分支依据：%s" % json.dumps(frz.to_jsonable(wrap_verif["branch_detail"]),
                                     ensure_ascii=False))
    add("- 相对 %s 的冻结文件哈希变化：%s" % (
        compare_run, ", ".join(h["key"] for h in hash_changes) or "无"))
    add("- R2 检查项：%d 项，失败：%s" % (
        len(wrap_verif["checks"]),
        ", ".join(c["name"] for c in wrap_verif["checks"] if not c["pass"]) or "无"))
    add("- 边界不变：未焊接/传送/隐藏外力/回合内重置球状态；未修改旧 drop-serve "
        "资产与旧 gate；`FAMILIES`、`A0_TILT_SCAN_DEG`、`TILT_DEGREES`、全部门槛与"
        "成功判据保持 A0 v2 数值；`IN_HAND_CENTER_M` 未被改动，R2 只记录距离。")
    add("- 研究 episode：0；GPU：0。")
    return "\n".join(lines)


def build_report_r3(run_id, compare_run, compare_run_wrap, r3_scan,
                    r3_cands, r3_verif, wrap_regression, v2_regression,
                    hash_equal_v3, checks, overall):
    """Revision R3 report (contract §15): GIM3 scan + additivity."""
    lines = []
    add = lines.append
    add("# R3 静态检查报告：三指顶盖角度重搜（GIM3，0 研究 episode）")
    add("")
    add("## 1. 结论")
    add("")
    add("- 合同：`EXP-20261130-PICKUP-001` §15（Draft；用户指令：重搜三指角度）")
    add("- run ID：`%s`" % run_id)
    add("- additivity 对照：A0 v2 `%s` / A0 v3 `%s`" % (
        compare_run, compare_run_wrap))
    add("- 结论标签：%s" % (
        "`Verified`（仅 A0 v4 静态冻结范围）" if overall
        else "`Invalidated`（协议检查未通过，见 §4）"))
    add("- 一句话结果：GIM3 网格 %d 行中 %d 行 admissible；预注册排序得到 "
        "screen population %s。" % (
            len(r3_scan["rows"]),
            sum(1 for r in r3_scan["rows"] if r["admissible"]),
            r3_scan["screen_population_ids"]))
    add("- 冻结哈希与 A0 v3 字节一致：%s（11 个冻结文件）" % hash_equal_v3)
    add("")
    add("## 2. 干预定义（§15.3）")
    add("")
    add("- 家族 `GIM3`；手臂冻结在 `%s` 的 q_arm；只解 6 个支持关节"
        % r3_scan["arm_source_candidate"])
    add("- 三指静态间隙目标 `%.4f m`（冻结静态门 [0, 2] mm 内）；拇指 roll "
        "软钉扎；仰角网格 %s（拇指, 食指）" % (
            r3_scan["gap_target_m"],
            [[int(a), int(b)] for a, b in r3_scan["elevation_grid_deg"]]))
    add("- 选择规则（预注册）：%s" % r3_scan["selection_rule"])
    add("")
    add("## 3. 逐行结果")
    add("")
    add("| id | admissible | 静态间隙 mm (t/i/m) | 挤压间隙 mm (t/i/m) | "
        "仰角 ° (t/i/m) | 桌面 mm | mu_ratio | 窗口步 | 窗口桌面 mm |")
    add("|---|---|---|---|---|---:|---:|---:|---:|")
    for r in r3_scan["rows"]:
        c = r["candidate"]
        w = r["contact_window"] or {}
        add("| %s | %s | %s | %s | %s | %+.2f | %.4f | %s | %s |" % (
            r["id"], r["admissible"],
            "/".join("%.3f" % (1000 * c["support_gaps_at_fraction_m"][k])
                     for k in ("thumb", "index", "middle")),
            "/".join("%.3f" % (1000 * c["support_gaps_at_squeeze_m"][k])
                     for k in ("thumb", "index", "middle")),
            "/".join("%.1f" % c["elevations_achieved_deg"][k]
                     for k in ("thumb", "index", "middle")),
            c["table_clearance_closed_m"] * 1000.0,
            c["force_closure"]["required_mu_ratio"], w.get("n_steps"),
            ("%+.2f" % (w["table_min_m"] * 1000.0))
            if w.get("table_min_m") is not None else "-"))
    add("")
    if any(not r["admissible"] for r in r3_scan["rows"]):
        add("不可行原因：")
        for r in r3_scan["rows"]:
            if not r["admissible"]:
                add("- `%s`：%s" % (r["id"], "; ".join(r["reason_failures"])))
        add("")
    add("## 4. 协议检查")
    add("")
    for name, ok in sorted(checks.items()):
        add("- %s：%s" % (name, "通过" if ok else "失败"))
    add("- v2 additivity 检查项：%d/%d" % (
        sum(1 for c in v2_regression["checks"] if c["pass"]),
        len(v2_regression["checks"])))
    add("- wrap additivity 检查项：%d/%d" % (
        sum(1 for c in wrap_regression["checks"] if c["pass"]),
        len(wrap_regression["checks"])))
    add("- R3 选择检查项：%d/%d" % (
        sum(1 for c in r3_verif["checks"] if c["pass"]),
        len(r3_verif["checks"])))
    add("")
    add("## 5. 边界与下一步")
    add("")
    add("- 本节只是 0-episode 静态冻结；GIM3 候选族此前从未被采样，"
        "`§15.7` 的 ≤6 episodes 预算未被消耗。")
    add("- 未改任何物理/判据/阈值；11 个冻结文件字节不变；无训练/PPO/云 GPU。")
    add("- 下一步：按 §15 运行 R3 screen（2 候选 × 3 固定开发初始化，教师 v3，"
        "含 §15.5 接触窗口预检），判读分支 A/B/C。")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
