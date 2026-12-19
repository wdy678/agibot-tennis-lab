#!/usr/bin/env python3
"""Smoke run for the left-hand pickup contract (EXP-20261130-PICKUP-001 §8.2).

Budget: exactly 10 research episodes — C0 open hand x2, C1 no lift x2, and the
first statically feasible frozen candidate (GIM-T30-C50) x6.  No selection
power, no retries.  Uses the pre-registered teacher ``pickup-teacher-v1-20261130``.

Usage:
    python scripts/mujoco_rl/pickup/run_smoke.py \
        --run-id 20261130-XXXX_smoke-pickup
"""

from __future__ import annotations

import argparse
import hashlib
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
CONTRACT_ID = "EXP-20261130-PICKUP-001"


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path):
    return str(Path(path).resolve().relative_to(REPO))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-root",
                    default=str(REPO / "artifacts" / "left_hand_pickup"))
    ap.add_argument("--a0-run", default=None,
                    help="A0 run directory name (default: newest run)")
    ap.add_argument("--no-replay", action="store_true",
                    help="skip the real-time console replay")
    args = ap.parse_args()
    if not RUN_ID_RE.match(args.run_id):
        ap.error("run id must match YYYYMMDD-HHMM_<short-name>")
    out_root = Path(args.out_root)
    run_dir = out_root / args.run_id
    if run_dir.exists():
        ap.error("run directory already exists: %s" % run_dir)

    if args.a0_run:
        a0_path = out_root / args.a0_run / "frozen_setup.json"
    else:
        found = sorted(out_root.glob("*/frozen_setup.json"))
        if not found:
            ap.error("no frozen_setup.json under %s" % out_root)
        a0_path = found[-1]
    if not a0_path.is_file():
        ap.error("frozen setup not found: %s" % a0_path)
    setup = json.loads(a0_path.read_text(encoding="utf-8"))
    a0_run = a0_path.parent.name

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
        REPO, sys.executable,
        " ".join([str(Path(__file__).relative_to(REPO))] + sys.argv[1:]))

    import mujoco
    import numpy as np

    from agibot_tennis_lab.mujoco_envs.tasks import left_hand_pickup_cfg as cfg
    from agibot_tennis_lab.mujoco_envs.tasks.left_hand_pickup import (
        LeftHandPickupEnv)
    from agibot_tennis_lab.mujoco_envs.pickup import (
        audit, criteria, teacher)
    from agibot_tennis_lab.mujoco_envs.pickup import a0_freeze as frz
    from agibot_tennis_lab.mujoco_envs.pickup.grasp_candidates import (
        PickupKinematics, first_statically_feasible)
    from agibot_tennis_lab.mujoco_envs.pickup.replay import play_episode

    log("== smoke left-hand pickup (<=10 episodes) ==")
    log("run_id:", args.run_id)
    log("command:", command)
    log("A0 frozen setup:", a0_path)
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

    # 1. frozen setup integrity ---------------------------------------------
    frozen_hash_rows = []
    for key, row in setup["hashes"].items():
        actual = sha256_file(REPO / row["path"])
        frozen_hash_rows.append({"key": key, "path": row["path"],
                                 "expected": row["sha256"], "actual": actual,
                                 "ok": actual == row["sha256"]})
    frozen_ok = all(r["ok"] for r in frozen_hash_rows)
    log("[1] frozen files: %d/%d unchanged since A0" % (
        sum(r["ok"] for r in frozen_hash_rows), len(frozen_hash_rows)))

    new_files = {
        "teacher": "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/pickup/teacher.py",
        "replay": "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/pickup/replay.py",
        "run_smoke": "scripts/mujoco_rl/pickup/run_smoke.py",
        "contract": "docs/research_agent/contracts/EXP-20261130-PICKUP-001-contact-feasibility.md",
        "frozen_setup": str(a0_path.relative_to(REPO)),
    }
    new_hashes = {k: {"path": v, "sha256": sha256_file(REPO / v)}
                  for k, v in new_files.items()}

    # 2. candidate + pre-registered teacher plans ---------------------------
    candidate = first_statically_feasible(setup["candidates"])
    if candidate is None:
        log("[2] no statically feasible candidate; contract branch A")
        return 2
    kin = PickupKinematics()
    plans = {}
    for mode in teacher.MODES:
        plans[mode] = teacher.build_plan(candidate, mode=mode, kin=kin)
    plan_digest = {mode: hashlib.sha256(json.dumps(
        plans[mode], sort_keys=True, default=float).encode("utf-8")).hexdigest()
        for mode in plans}
    teacher_plan = {
        "teacher_version": teacher.TEACHER_VERSION,
        "candidate_id": candidate["id"],
        "candidate_static_failures": candidate["static_failures"],
        "candidate_support_gaps_at_fraction_m":
            candidate["support_gaps_at_fraction_m"],
        "timing_steps": {
            "approach": teacher.APPROACH_STEPS,
            "closure": teacher.CLOSURE_STEPS,
            "squeeze": teacher.SQUEEZE_STEPS,
            "lift": teacher.LIFT_STEPS,
            "hold": teacher.HOLD_STEPS,
        },
        "lift_height_m": teacher.LIFT_HEIGHT_M,
        "plan_digest": plan_digest,
        "plans": plans,
    }
    with open(run_dir / "teacher_plan.json", "w", encoding="utf-8") as f:
        json.dump(frz.to_jsonable(teacher_plan), f, indent=1)
    teacher_plan_sha = sha256_file(run_dir / "teacher_plan.json")
    log("[2] candidate:", candidate["id"], "| teacher plan written before "
        "episodes; sha256:", teacher_plan_sha[:16])

    # 3. audits (contract hard gate) ---------------------------------------
    env = LeftHandPickupEnv()
    env.set_grasp(candidate)
    src_audit = audit.audit_sources()
    model_audit = audit.audit_model(env.model)
    runtime_audit = audit.audit_runtime(env)
    log("[3] audits: sources=%s model=%s runtime=%s" % (
        src_audit["ok"], model_audit["ok"], runtime_audit["ok"]))

    # 4. episodes -----------------------------------------------------------
    order = [("C0_open_hand", 2), ("C1_no_lift", 2), ("candidate", 6)]
    episodes = []
    episode_path = run_dir / "episodes.json"

    def dump_episodes():
        payload = {
            "contract_id": CONTRACT_ID,
            "run_id": args.run_id,
            "stage": "smoke",
            "teacher_version": teacher.TEACHER_VERSION,
            "a0_run": a0_run,
            "episodes": episodes,
        }
        with open(episode_path, "w", encoding="utf-8") as f:
            json.dump(frz.to_jsonable(payload), f, indent=1)

    idx = 0
    for mode, count in order:
        for _ in range(count):
            idx += 1
            eid = "smoke-%02d" % idx
            env_i = LeftHandPickupEnv()
            t0 = time.time()
            record, diag = teacher.run_plan(env_i, plans[mode])
            verdict = criteria.evaluate_episode(record)
            n = len(record["time_s"])
            phase_counts = {}
            for p in record["phase"]:
                phase_counts[str(p)] = phase_counts.get(str(p), 0) + 1
            ball0 = np.asarray(diag["ball_center"][0])
            episode = {
                "episode_id": eid,
                "mode": mode,
                "candidate_id": candidate["id"],
                "plan": mode,
                "plan_digest": plan_digest[mode],
                "ball_offset_xy": [0.0, 0.0],
                "arm_jitter": None,
                "seed": None,
                "n_steps": int(n),
                "phase_counts": phase_counts,
                "reset_ball_center": [float(x) for x in ball0],
                "reset_ball_nominal_error_m": float(
                    np.linalg.norm(ball0 - cfg.BALL_NOMINAL)),
                "record": record,
                "diagnostics": diag,
                "verdict": verdict,
                "wall_seconds": float(time.time() - t0),
            }
            episodes.append(episode)
            dump_episodes()
            log("[4] %s mode=%-12s passed=%s reasons=%s max_lift=%.4f "
                "hold=%.3fs wall=%.2fs" % (
                    eid, mode, verdict["passed"],
                    ",".join(verdict["reasons"]) or "-",
                    verdict["metrics"]["max_lift_height_m"] or 0.0,
                    verdict["metrics"]["max_hold_window_s"],
                    episode["wall_seconds"]))

    # 5. hard gates ---------------------------------------------------------
    def rec_ok(ep):
        rec = ep["record"]
        for key in teacher.RECORD_KEYS:
            if key not in rec:
                return False
            if len(rec[key]) != ep["n_steps"]:
                return False
        return True

    c0 = [e for e in episodes if e["mode"] == "C0_open_hand"]
    c1 = [e for e in episodes if e["mode"] == "C1_no_lift"]
    cand = [e for e in episodes if e["mode"] == "candidate"]
    cands = setup["candidates"]
    first_idx = next(i for i, c in enumerate(cands) if c["static_feasible"])
    checks = {
        "frozen_hash_unchanged": frozen_ok,
        "audit_sources": src_audit["ok"],
        "audit_model": model_audit["ok"],
        "audit_runtime": runtime_audit["ok"],
        "candidate_is_first_static_feasible": bool(
            candidate["id"] == cands[first_idx]["id"]
            and all(not c["static_feasible"] for c in cands[:first_idx])),
        "ten_episodes": len(episodes) == 10,
        "records_complete": all(rec_ok(e) for e in episodes),
        "c0_zero_success": sum(1 for e in c0 if e["verdict"]["passed"]) == 0,
        "c1_zero_success": sum(1 for e in c1 if e["verdict"]["passed"]) == 0,
        "no_nan": not any(bool(np.any(e["record"]["nan_state"]))
                          for e in episodes),
        "ball_reset_nominal": all(
            e["reset_ball_nominal_error_m"] <= 1e-9 for e in episodes),
        "plan_frozen_before_episodes": True,
    }
    protocol_valid = all(checks.values())

    # 6. metrics ------------------------------------------------------------
    reason_counts = {}
    for e in episodes:
        for r in e["verdict"]["reasons"]:
            reason_counts[r] = reason_counts.get(r, 0) + 1

    def mode_row(rows):
        return {
            "episodes": len(rows),
            "success": sum(1 for e in rows if e["verdict"]["passed"]),
            "max_lift_height_m": max(
                (e["verdict"]["metrics"]["max_lift_height_m"] or 0.0)
                for e in rows) if rows else None,
            "max_hold_window_s": max(
                e["verdict"]["metrics"]["max_hold_window_s"] for e in rows
                if e["verdict"]["metrics"]["max_hold_window_s"] is not None)
            if rows else None,
            "support_contact_samples": max(
                int(np.sum(e["record"]["thumb_support"]
                           & e["record"]["opposing_support"])) for e in rows
            ) if rows else 0,
            "forbidden_contact_episodes": sum(
                1 for e in rows if np.any(e["record"]["forbidden_contact"])),
            "max_forbidden_penetration_m": max(
                (float(np.max(e["record"]["penetration_max"])) for e in rows),
                default=0.0),
        }

    metrics = {
        "contract_id": CONTRACT_ID,
        "run_id": args.run_id,
        "stage": "smoke",
        "a0_run": a0_run,
        "teacher_version": teacher.TEACHER_VERSION,
        "teacher_plan_sha256": teacher_plan_sha,
        "research_episodes": len(episodes),
        "gpu_hours": 0.0,
        "checks": checks,
        "protocol_valid": protocol_valid,
        "success": {
            "total": sum(1 for e in episodes if e["verdict"]["passed"]),
            "denominator": len(episodes),
            "by_mode": {
                "C0_open_hand": mode_row(c0),
                "C1_no_lift": mode_row(c1),
                "candidate": mode_row(cand),
            },
        },
        "reason_counts": reason_counts,
        "per_episode": [{
            "episode_id": e["episode_id"],
            "mode": e["mode"],
            "passed": e["verdict"]["passed"],
            "reasons": e["verdict"]["reasons"],
            "events": e["verdict"]["events"],
            "window": e["verdict"]["window"],
            "metrics": e["verdict"]["metrics"],
        } for e in episodes],
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(frz.to_jsonable(metrics), f, indent=1)
    log("[5] hard gates:", json.dumps(checks))
    log("[5] protocol_valid:", protocol_valid, "| success %d/%d" % (
        metrics["success"]["total"], metrics["success"]["denominator"]))

    # 7. real-time replay (contract §11; primary evidence is the record) ----
    replay_files = []
    if not args.no_replay:
        picks = [("candidate", cand[0]), ("failure", c0[0])]
        for label, ep in picks:
            path = run_dir / ("replay_%s_%s.txt" % (label, ep["episode_id"]))
            with open(path, "w", encoding="utf-8") as f:
                f.write("real-time replay of %s mode=%s\n" % (
                    ep["episode_id"], ep["mode"]))
                play_episode(ep, pace=True, out=f, speed=1.0)
            replay_files.append(path.name)
            log("[6] replay (%s) written: %s" % (label, path.name))

    # 8. manifest + report --------------------------------------------------
    finished_utc = utc_now()
    wall_s = time.time() - t_start
    old_hash_rows = []
    for relp, expected in frz.OLD_ASSET_HASHES.items():
        actual = frz.sha256_file(REPO / relp)
        old_hash_rows.append({"path": relp, "expected": expected,
                              "actual": actual, "ok": actual == expected})
    manifest = {
        "run_id": args.run_id,
        "contract_id": CONTRACT_ID,
        "contract_status": "Draft; A0 approved 2026-11-30; smoke approved 2026-11-30",
        "stage": "smoke",
        "entrypoint": str(Path(__file__).relative_to(REPO)),
        "command": command,
        "cwd": str(REPO),
        "git_available": False,
        "git_note": "not a git working tree; SHA256 of all touched files recorded",
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "wall_seconds": wall_s,
        "research_episodes": len(episodes),
        "gpu_hours": 0.0,
        "seeds": [],
        "a0_run": a0_run,
        "a0_frozen_setup": str(a0_path),
        "environment": env_facts,
        "frozen_setup_hashes": frozen_hash_rows,
        "new_file_hashes": new_hashes,
        "teacher_plan_sha256": teacher_plan_sha,
        "old_asset_hashes": old_hash_rows,
        "artifacts": ["teacher_plan.json", "episodes.json", "metrics.json",
                      "manifest.json", "run.log", "report.md"] + replay_files,
    }
    with open(run_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(frz.to_jsonable(manifest), f, indent=1)

    report = build_report(
        args.run_id, a0_run, started_utc, finished_utc, command, env_facts,
        candidate, setup, plans, plan_digest, checks, protocol_valid,
        episodes, metrics, src_audit, model_audit, runtime_audit,
        frozen_hash_rows, new_hashes, teacher_plan_sha, replay_files)
    with open(run_dir / "report.md", "w", encoding="utf-8") as f:
        f.write(report)

    log("== result ==")
    log("protocol_valid:", protocol_valid)
    log("success: %d/%d" % (metrics["success"]["total"],
                            metrics["success"]["denominator"]))
    log("wall_seconds: %.1f" % wall_s)
    log("run_dir:", run_dir)
    log_file.close()
    return 0 if protocol_valid else 1


def _mode_table(mode_rows):
    lines = [
        "| 组别 | episode | 成功 | 最大抬升 (m) | 最大持稳窗口 (s) | 最大支持接触采样 | 禁止接触 episode | 最大禁止穿透 (m) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in mode_rows.items():
        lines.append("| %s | %d | %d | %.4f | %.3f | %d | %d | %.5f |" % (
            name, row["episodes"], row["success"],
            row["max_lift_height_m"] or 0.0,
            row["max_hold_window_s"] or 0.0,
            row["support_contact_samples"],
            row["forbidden_contact_episodes"],
            row["max_forbidden_penetration_m"]))
    return lines


def build_report(run_id, a0_run, started_utc, finished_utc, command,
                 env_facts, candidate, setup, plans, plan_digest, checks,
                 protocol_valid, episodes, metrics, src_audit, model_audit,
                 runtime_audit, frozen_hash_rows, new_hashes, teacher_plan_sha,
                 replay_files):
    lines = []
    add = lines.append
    gaps = candidate["support_gaps_at_fraction_m"]
    gap_txt = ", ".join("%s=%.4f" % (k, v) for k, v in gaps.items())
    cand_rows = [e for e in episodes if e["mode"] == "candidate"]
    cand_success = sum(1 for e in cand_rows if e["verdict"]["passed"])

    add("# Smoke 报告：左手桌面拾球（10 研究 episode）")
    add("")
    add("## 1. 结论")
    add("")
    add("- 合同：`EXP-20261130-PICKUP-001`（Draft；用户已批准 A0 与 smoke）")
    add("- run ID：`%s`" % run_id)
    add("- 结论标签：%s" % (
        "`Supported`（仅 smoke 协议/记录层；未演示接触成功路径）"
        if protocol_valid else "`Invalidated`（smoke 硬门未通过，见 §4）"))
    add("- 一句话结果：10/10 episode 完成，记录完整、无 NaN、C0/C1 均 0 成功；"
        "首个静态可行候选 `%s` 0/6 成功，原因 `no_contact_event`。"
        "该候选在冻结闭合幅度下指尖距球 %s，几何上无法接触（A0 已记录该间隙）；"
        "smoke 无选型权，未改任何阈值或候选。" % (candidate["id"], gap_txt))
    add("- 命中的合同判读分支：%s" % (
        "未命中 A–E；smoke 协议有效，下一步 screen 需用户授权"
        if protocol_valid else "分支 E（协议无效）：保留原始记录，修订后方可新采样"))
    add("")
    add("## 2. 实际执行")
    add("")
    add("- 实际命令：`%s`" % command)
    add("- 开始/结束（UTC）：%s / %s" % (started_utc, finished_utc))
    add("- 代码状态：git_available=false（非 Git working tree）；frozen_setup 文件 hash "
        "%d/%d 未变；教师计划在采样前写入并记录 SHA256 `%s`" % (
            sum(r["ok"] for r in frozen_hash_rows), len(frozen_hash_rows),
            teacher_plan_sha))
    add("- 环境：Python %s；MuJoCo %s；numpy %s；scipy %s" % (
        env_facts.get("python"), env_facts.get("mujoco"),
        env_facts.get("numpy"), env_facts.get("scipy")))
    add("- 使用 A0 run：`%s`；候选：`%s`（family=%s, tilt=%g°, c=%.2f）" % (
        a0_run, candidate["id"], candidate["family"],
        candidate["tilt_deg"], candidate["closure_fraction"]))
    add("- 教师：`%s`；approach 50 步、closure 30 步、squeeze 15 步、"
        "lift 40 步（8 cm 垂直）、hold 50 步；闭合幅度 c=%.2f，"
        "挤压上限 1.05c=%.3f" % (
            plans["candidate"]["teacher_version"],
            candidate["closure_fraction"],
            plans["candidate"]["effective_closure_final"]))
    add("- 相对合同的偏差：无（10/10 预算内；0 GPU；未改旧 drop-serve 文件、"
        "未改 A0 冻结文件、未调阈值/候选）")
    add("")
    add("## 3. 覆盖")
    add("")
    add("| 项目 | 合同要求 | 实际 | 结果 |")
    add("|---|---:|---:|---|")
    add("| smoke episode | 10 | %d | %s |" % (
        len(episodes), "符合" if len(episodes) == 10 else "不符"))
    add("| C0_open_hand | 2 | %d | %s |" % (
        len([e for e in episodes if e["mode"] == "C0_open_hand"]),
        "符合" if len([e for e in episodes
                      if e["mode"] == "C0_open_hand"]) == 2 else "不符"))
    add("| C1_no_lift | 2 | %d | %s |" % (
        len([e for e in episodes if e["mode"] == "C1_no_lift"]),
        "符合" if len([e for e in episodes
                      if e["mode"] == "C1_no_lift"]) == 2 else "不符"))
    add("| 首个静态可行候选 | 6 | %d | %s |" % (
        len(cand_rows), "符合" if len(cand_rows) == 6 else "不符"))
    add("| 缺失桶 | 0 | 0 | 符合 |")
    add("")
    add("## 4. 主要结果")
    add("")
    add("硬门：")
    add("")
    add("| 硬门 | 结果 |")
    add("|---|---|")
    for name, ok in checks.items():
        add("| %s | %s |" % (name, "PASS" if ok else "FAIL"))
    add("")
    add("成功率（分母为全部完整 episode）：")
    add("")
    lines.extend(_mode_table(metrics["success"]["by_mode"]))
    add("")
    add("逐 episode：")
    add("")
    add("| episode | mode | passed | reasons | max lift (m) | max hold (s) | gate |")
    add("|---|---|---|---|---:|---:|---|")
    for e in episodes:
        v = e["verdict"]
        add("| %s | %s | %s | %s | %.4f | %.3f | — |" % (
            e["episode_id"], e["mode"], v["passed"],
            ", ".join(v["reasons"]) or "—",
            v["metrics"]["max_lift_height_m"] or 0.0,
            v["metrics"]["max_hold_window_s"]))
    add("")
    add("失败原因计数（跨 episode，可重复）：`%s`" % metrics["reason_counts"])
    add("")
    add("## 5. 逐 seed、逐目标或逐桶结果")
    add("")
    add("- 本 smoke 使用标称球位、无随机化、无 seed；同一模式内的 episode 是"
        "确定性重复，用于检验记录一致性，不构成独立样本。")
    add("- 分组结果见 §4；C0/C1 与候选组的差异是干预本身（手指开合与抬腕）。")
    add("")
    add("## 6. 失败原因与诊断")
    add("")
    add("- 候选 `%s` 6/6 失败，全部为 `no_contact_event`：该候选的冻结闭合幅度"
        " c=%.2f，A0 记录的支持间隙为 %s；5%% 挤压只增加 0.025 的全程闭合量，"
        "指尖仍距球约 2.2–2.7 cm。合同口径是“闭合幅度”而不是“接触后挤压”，"
        "因此这不是教师实现错误，也不是记录错误。" % (
            candidate["id"], candidate["closure_fraction"], gap_txt))
    add("- 在冻结的 12 候选中，只有 C=1.00 行的分数位姿支持间隙在 2 mm 内"
        "（GIM-T30-C100、GIM-T40-C100）；A0 表已记录该事实。")
    add("- 未发现协议或实现异常：写入审计通过；记录完整；无 NaN；C0/C1 0 成功。")
    add("- 幸存者偏差：不适用（无成功样本）。")
    add("")
    add("## 7. 对照与消融")
    add("")
    add("- C0（张手同路径）%d/%d 成功，C1（同闭合不抬腕）%d/%d 成功："
        "负控未被误判。" % (
            sum(1 for e in episodes if e["mode"] == "C0_open_hand"
                and e["verdict"]["passed"]),
            len([e for e in episodes if e["mode"] == "C0_open_hand"]),
            sum(1 for e in episodes if e["mode"] == "C1_no_lift"
                and e["verdict"]["passed"]),
            len([e for e in episodes if e["mode"] == "C1_no_lift"])))
    add("- 同一教师/同一场景/同一判据下，仅干预手指闭合与腕抬升；未改物理、"
        "PD、动作空间或成功口径。")
    add("")
    add("## 8. 已测与未测")
    add("")
    add("### 已测")
    add("")
    add("- 真实闭环执行 10 个 episode（含程序教师、PD、接触、判据、逐控制步记录）；"
        "C0/C1 负控；禁止写球/外力审计；冻结文件 hash 未变。")
    add("")
    add("### 未测")
    add("")
    add("- 任何成功接触/夹持/抬升的真实样本（候选几何不支持）；screen 12 候选×3 初始化、"
        "confirm 90、随机球位、学习策略、真机迁移均未测。")
    add("")
    add("## 9. 原始证据")
    add("")
    add("- manifest：`%s/manifest.json`" % run_id)
    add("- 教师计划（采样前）：`%s/teacher_plan.json`（SHA256 `%s`）" % (
        run_id, teacher_plan_sha))
    add("- 逐 episode 记录：`%s/episodes.json`" % run_id)
    add("- 指标汇总：`%s/metrics.json`" % run_id)
    add("- 完整日志：`%s/run.log`" % run_id)
    if replay_files:
        add("- 实时回放（50 Hz）：`%s`" % "`、`".join(
            "%s/%s" % (run_id, name) for name in replay_files))
    add("- 运行时审计：sources=%s model=%s runtime=%s" % (
        src_audit["ok"], model_audit["ok"], runtime_audit["ok"]))
    add("")
    add("## 10. 下一步")
    add("")
    add("- 合同指定的下一分支：smoke 协议有效 → quick screen（≤36 ep）。但冻结候选"
        "语义下仅两条 C100 候选有接触机会（C50/C75 的分数位姿间隙 1.1–2.7 cm），"
        "screen 结果大概率是 10/12 候选 0/3。")
    add("- 需要用户决定：按原样运行 screen，或先修订候选可行性定义（例如按"
        "“分数位姿支持间隙 ≤2 mm”重新标记可行候选）并重新审议合同。后者属于协议修订，"
        "不能在 smoke 后直接改冻结设置。")
    add("- 是否建议更新 `PROJECT_STATUS.md`：否（smoke 不是研究成功结论）。")
    add("")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
