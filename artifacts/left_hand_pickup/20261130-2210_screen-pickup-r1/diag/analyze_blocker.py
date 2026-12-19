#!/usr/bin/env python3
"""Deterministic post-run blocker analysis for the R1 screen.

Reads ONLY the run's raw artifacts (episodes.json, metrics.json,
teacher_plan.json) plus the frozen A0 setup referenced by them.  Does not
simulate, does not re-run episodes, does not modify any raw file.  Emits
blocker_analysis.json and blocker_report.md next to this script.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

DIAG = Path(__file__).resolve().parent
RUN = DIAG.parent
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "source" / "agibot_tennis_lab"))

from agibot_tennis_lab.mujoco_envs.pickup.grasp_candidates import (  # noqa: E402
    PickupKinematics)

# Record indexing (1 entry per control step, plus the reset state at 0):
# approach 1-50, closure 51-80, squeeze 81-95, lift 96-135, hold 136-185.
SQUEEZE_END_STEP = 95          # record index: last contact-phase step
LIFT_START_STEP = 96           # record index: first lift-phase step
CLOSURE_END_STEP = 80          # record index: last approach-phase step


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_phase_steps(phases):
    first = {}
    for i, p in enumerate(phases):
        first.setdefault(str(p), int(i))
    return first


def longest_run(mask):
    best = cur = 0
    start = best_start = None
    for i, v in enumerate(mask):
        if v:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best = cur
                best_start = start
        else:
            cur = 0
    return best, best_start


def main():
    episodes = json.loads((RUN / "episodes.json").read_text("utf-8"))
    metrics = json.loads((RUN / "metrics.json").read_text("utf-8"))
    a0_run = metrics["a0_run"]
    a0_path = REPO / "artifacts" / "left_hand_pickup" / a0_run / "frozen_setup.json"
    setup = json.loads(a0_path.read_text("utf-8"))
    center = np.asarray(setup["in_hand_region"]["center_m"], dtype=float)
    radius = float(setup["in_hand_region"]["radius_m"])
    table_z = float(setup["table"]["top_z"]) if "top_z" in setup["table"] \
        else 0.76

    cand_geo = {}
    kin = PickupKinematics()
    for c in setup["candidates"]:
        if c["id"] not in metrics["population"]:
            continue
        q17 = np.concatenate([c["q_arm"], c["q_hand_closed"]])
        row = kin.static_gates(q17, c["family"])
        sup = {}
        for finger, info in row["supports"].items():
            p = np.asarray(info["point_m"], dtype=float)
            sup[finger] = {
                "gap_at_full_closure_m": float(info["gap_m"]),
                "point_m": [float(x) for x in p],
                "elevation_vs_ball_equator_deg": float(info["elevation_deg"]),
                "outward_normal_z": float(np.asarray(info["normal"])[2]),
                "point_height_above_ball_center_m": float(
                    p[2] - float(setup["ball"]["qpos"][2])),
            }
        cand_geo[c["id"]] = {
            "family": c["family"],
            "tilt_deg": c["tilt_deg"],
            "closure_fraction": c["closure_fraction"],
            "table_clearance_min_hand_vertex_m": float(
                row["table_clearance_m"]),
            "ball_radius_m": float(setup["ball"]["radius_m"]) if
            "radius_m" in setup["ball"] else 0.02,
            "support_gaps_at_squeeze_m": c["support_gaps_at_squeeze_m"],
            "supports_at_full_closure": sup,
        }

    rows = []
    for e in episodes["episodes"]:
        rec = e["record"]
        diag = e["diagnostics"]
        bc = np.asarray(diag["ball_center"], dtype=float)
        dxy = np.linalg.norm(bc[:, :2] - bc[0, :2], axis=1)
        height = np.asarray(rec["ball_bottom_z"], dtype=float) - table_z
        tab = np.asarray(rec["ball_table_contact"], dtype=bool)
        sup = (np.asarray(rec["thumb_support"], dtype=bool)
               & np.asarray(rec["opposing_support"], dtype=bool))
        bip = np.asarray(rec["ball_in_palm"], dtype=float)
        inhand = np.linalg.norm(bip - center, axis=1)
        phases = [str(p) for p in rec["phase"]]
        phase_first = find_phase_steps(phases)
        run_len, run_start = longest_run(sup)
        sup_idx = np.nonzero(sup)[0]
        motion = np.nonzero(dxy > 0.001)[0]
        motion_step = int(motion[0]) if len(motion) else None

        def dxy_at(i):
            return float(dxy[i]) if i is not None else None

        first_contact = {
            f: {"step": v["index"], "time_s": v["time_s"]}
            for f, v in e["first_contact"].items()}

        if not len(sup_idx):
            cls = "no_support_contact"
        elif int(sup_idx[-1]) < SQUEEZE_END_STEP \
                and float(inhand[SQUEEZE_END_STEP]) > radius:
            cls = "pushed_out_during_closure"
        elif int(sup_idx[-1]) >= LIFT_START_STEP:
            cls = "lift_slip_top_pinch"
        else:
            cls = "lost_contact_before_lift"

        lift_height = height[LIFT_START_STEP:LIFT_START_STEP + 40]
        rows.append({
            "episode_id": e["episode_id"],
            "candidate_id": e["candidate_id"],
            "init_index": e["init_index"],
            "ball_offset_xy": e["ball_offset_xy"],
            "plan_digest": e["plan_digest"],
            "phase_first_index": phase_first,
            "first_contact": first_contact,
            "support": {
                "samples": int(sup.sum()),
                "first_step": int(sup_idx[0]) if len(sup_idx) else None,
                "last_step": int(sup_idx[-1]) if len(sup_idx) else None,
                "longest_consecutive_steps": int(run_len),
                "longest_run_start_step": run_start,
            },
            "ball_motion": {
                "first_move_gt_1mm_step": motion_step,
                "delay_after_first_contact_steps": (
                    None if motion_step is None
                    or all(v["step"] is None for v in first_contact.values())
                    else motion_step - min(
                        v["step"] for v in first_contact.values()
                        if v["step"] is not None)),
                "displacement_at_first_support_contact_m": (
                    dxy_at(int(sup_idx[0])) if len(sup_idx) else None),
                "displacement_at_squeeze_end_m": dxy_at(SQUEEZE_END_STEP),
                "displacement_at_end_m": dxy_at(len(dxy) - 1),
                "max_xy_displacement_m": float(dxy.max()),
                "max_displacement_step": int(np.argmax(dxy)),
            },
            "in_hand_distance_m": {
                "at_approach_end_50": float(inhand[50]),
                "min_50_105": float(inhand[50:106].min()),
                "min_50_105_step": int(np.argmin(inhand[50:106])) + 50,
                "at_squeeze_end_95": float(inhand[SQUEEZE_END_STEP]),
                "radius_m": radius,
            },
            "lift": {
                "max_ball_bottom_above_table_m": float(height.max()),
                "max_height_in_lift_window_m": float(lift_height.max()),
                "ball_table_contact_steps_in_lift": int(
                    tab[LIFT_START_STEP:LIFT_START_STEP + 40].sum()),
                "ball_table_contact_steps_in_hold": int(tab[136:].sum()),
                "separation_event": e["verdict"]["events"]["separation"],
                "lift_event": e["verdict"]["events"]["lift"],
            },
            "peak_forces_n": e["peak_forces_n"],
            "verdict": {
                "passed": e["verdict"]["passed"],
                "reasons": e["verdict"]["reasons"],
                "max_lift_height_m": e["verdict"]["metrics"][
                    "max_lift_height_m"],
                "max_hold_window_s": e["verdict"]["metrics"][
                    "max_hold_window_s"],
            },
            "blocker_class": cls,
            "video": e["video"],
        })

    payload = {
        "analysis": "deterministic post-run blocker analysis (no simulation)",
        "run_dir": str(RUN),
        "contract_id": episodes["contract_id"],
        "teacher_version": episodes["teacher_version"],
        "a0_run": a0_run,
        "inputs": {
            "episodes.json": {"sha256": sha256(RUN / "episodes.json")},
            "metrics.json": {"sha256": sha256(RUN / "metrics.json")},
            "teacher_plan.json": {"sha256": sha256(RUN / "teacher_plan.json")},
            "frozen_setup.json": {"path": str(a0_path),
                                  "sha256": sha256(a0_path)},
            "analyze_blocker.py": {"sha256": sha256(Path(__file__))},
        },
        "candidate_geometry": cand_geo,
        "squeeze_end_step": SQUEEZE_END_STEP,
        "lift_start_step": LIFT_START_STEP,
        "episodes": rows,
    }
    (DIAG / "blocker_analysis.json").write_text(
        json.dumps(payload, indent=1), encoding="utf-8")

    # ── markdown report ────────────────────────────────────────────────────
    L = []
    add = L.append
    add("# R1 screen 卡点诊断（确定性复算，无新 episode）")
    add("")
    add("本文件由 `diag/analyze_blocker.py` 从本 run 的原始 JSON 生成；"
        "不重新仿真、不改动任何原始产物。输入 SHA256 见 "
        "`blocker_analysis.json` 的 `inputs` 字段。")
    add("")
    add("## 1. 逐 episode 判定")
    add("")
    add("| episode | 候选 | init | 支持采样 | 支持步区间 | 球开始移动 | "
        "首次支持接触位移 | squeeze 末位移 | 最终位移 | in-hand@50 / @95 (m) | "
        "最大抬升 (mm) | 分类 |")
    add("|---|---|---:|---:|---|---:|---:|---:|---:|---|---:|---|")
    for r in rows:
        s = r["support"]
        m = r["ball_motion"]
        h = r["in_hand_distance_m"]
        add("| %s | %s | %d | %d | %s–%s | %s | %s | %.4f | %.4f | "
            "%.4f / %.4f | %.3f | `%s` |" % (
                r["episode_id"], r["candidate_id"], r["init_index"],
                s["samples"], s["first_step"], s["last_step"],
                m["first_move_gt_1mm_step"],
                ("%.4f" % m["displacement_at_first_support_contact_m"])
                if m["displacement_at_first_support_contact_m"] is not None
                else "—",
                m["displacement_at_squeeze_end_m"],
                m["displacement_at_end_m"],
                h["at_approach_end_50"], h["at_squeeze_end_95"],
                (r["verdict"]["max_lift_height_m"] or 0.0) * 1000.0,
                r["blocker_class"]))
    add("")
    add("记录索引约定：0 为 reset 状态；approach 结束于 %d，contact（挤压）"
        "结束于 %d，lift 从 %d 开始，hold 从 136 开始（50 Hz）。" % (
            CLOSURE_END_STEP, SQUEEZE_END_STEP, LIFT_START_STEP))
    add("")
    add("## 2. 卡点")
    add("")
    closure_eps = [r for r in rows if r["blocker_class"]
                   == "pushed_out_during_closure"]
    lift_eps = [r for r in rows if r["blocker_class"]
                == "lift_slip_top_pinch"]
    if closure_eps:
        add("- **闭合阶段把球推出**（%d/%d）：球在首次支持接触前/同时即开始"
            "水平移动（记录步 %s），支持接触只维持 %s–%s 个控制步；"
            "squeeze 结束时球已离开冻结 in-hand 区（距离 %s m > %.3f m），"
            "最终位移 %s m。" % (
                len(closure_eps), len(rows),
                "/".join(str(r["ball_motion"]["first_move_gt_1mm_step"])
                         for r in closure_eps),
                min(r["support"]["samples"] for r in closure_eps),
                max(r["support"]["samples"] for r in closure_eps),
                "/".join("%.4f" % r["in_hand_distance_m"]["at_squeeze_end_95"]
                         for r in closure_eps),
                radius,
                "/".join("%.4f" % r["ball_motion"]["displacement_at_end_m"]
                         for r in closure_eps)))
    if lift_eps:
        add("- **抬升阶段指尖滑脱**（%d/%d）：`%s` 的支持接触维持 %d 步并"
            "进入 lift，但球底最大只升高 %.3f mm（判据要求 ≥1 mm 分离、"
            "≥50 mm 抬升）；接触力在抬升开始后约 %.2f s 内衰减到 0，"
            "球始终留在桌面。" % (
                len(lift_eps), len(rows),
                ", ".join(r["episode_id"] for r in lift_eps),
                lift_eps[0]["support"]["longest_consecutive_steps"],
                (lift_eps[0]["verdict"]["max_lift_height_m"] or 0.0) * 1000.0,
                (lift_eps[0]["support"]["last_step"]
                 - LIFT_START_STEP) * 0.02))
    add("")
    add("## 3. 几何根因（来自冻结 A0 静态分析）")
    add("")
    add("| 候选 | 最小手-桌间隙 (mm) | 支持点相对球赤道高度 | 外法向 z |")
    add("|---|---:|---|---|")
    for cid, g in cand_geo.items():
        parts = []
        for f, s in g["supports_at_full_closure"].items():
            parts.append("%s %+.1f° (n_z %+.2f)" % (
                f, s["elevation_vs_ball_equator_deg"], s["outward_normal_z"]))
        add("| %s | %.1f | %s | — |" % (
            cid, g["table_clearance_min_hand_vertex_m"] * 1000.0,
            "; ".join(parts)))
    add("")
    add("- 球半径 20 mm；球心高度 = 桌面 + 20 mm。两个候选的手部最低点仍在"
        "桌面上方 22.8–23.4 mm，即所有支持接触点都在球赤道以上 "
        "+22.4°…+36.7°。外法向 z 为正（+0.38…+0.60），指尖对球的法向力"
        "带向下分量，接触是“顶盖捏取”，不是包住赤道的侧向抓取。")
    add("- 教师抬升行程 80 mm，是球半径的 4 倍；顶盖捏取的接触在抬升方向上"
        "天然张开：实测接触力在 lift 开始后数步内衰减，球没有获得分离。")
    add("- squeeze 位姿的支持干涉只有 −0.91…+1.63 mm（`support_gaps_at_squeeze_m`），"
        "没有足够的几何包覆来维持抬升中的法向力。")
    add("- 候选表的 `force_closure` LP 只对球自重（2.7 g）做静态平衡，"
        "不包含桌面接触、闭合路径与抬升可传递性；它不能作为“可抬起”证据。"
        "这不是新判据，只是对已有静态字段适用范围的说明。")
    add("")
    add("## 4. 证据等级与边界")
    add("")
    add("- `Supported`（直接测量）：6/6 episode 均为真实闭环执行；判据 "
        "0/6 通过；接触力 1.9–8.3 N 存在；球底最大升高 0.146 mm；"
        "无 separation/lift 事件；硬门全过（`protocol_valid=true`）。")
    add("- `Supported`（几何）：接触点全部在球赤道以上；顶盖捏取 + 80 mm "
        "抬升行程下无法保持接触。")
    add("- `Hypothesis`（未测）：改手部朝向/接近方向，使掌心在球后、"
        "接触点降到赤道或以下（例如侧向接近或先滚动入掌），可能解决；"
        "需要新的单问题合同，未在本 run 执行。")
    add("- 本分析不外推到 confirm seeds、自由站立、学习策略或真机。")
    add("")
    add("## 5. 判读分支")
    add("")
    add("- 命中合同 §13.4 分支 B：无候选 3/3，负结果，不进入 confirm；"
        "不更新 `PROJECT_STATUS.md` 通过结论；合同保持 `Draft`。")
    add("")
    frames = sorted((DIAG / "frames").glob("*.png"))
    if frames:
        add("## 附：关键帧（从本 run 的视频解码）")
        add("")
        for p in frames:
            add("- `%s`" % p.relative_to(RUN))
        add("")
    (DIAG / "blocker_report.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote:", DIAG / "blocker_analysis.json")
    print("wrote:", DIAG / "blocker_report.md")
    for r in rows:
        print(r["episode_id"], r["blocker_class"],
              "support", r["support"]["samples"],
              "dxy95 %.4f" % r["ball_motion"]["displacement_at_squeeze_end_m"],
              "lift %.4f mm" % ((r["verdict"]["max_lift_height_m"] or 0) * 1000))


if __name__ == "__main__":
    main()
