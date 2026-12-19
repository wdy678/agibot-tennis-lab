#!/usr/bin/env python3
"""R10 auxiliary visualization (contract EXP-20261203-PICKUP-007), 0 episodes.

Replays the A1 v9 preload static scan *with offscreen rendering* so the two
registered WRAP3B behaviours become visible:

* ``WRAP3B-Eneg10x15-C100`` @ g*=0.30 mm -- the ball is ejected during the
  15-step preload ramp + 5-step hold (registered A1 row: drift ≈ 67.6 mm,
  no finger contact at the hold end);
* ``WRAP3B-Eneg5x15-C100``  @ g*=0.30 mm -- stable three-finger static hold
  (registered A1 row: drift ≈ 0.14 mm, all three contacts).

The replay loop is the same measurement-only protocol as
``calibrate_static_pose_r7.preload_scan``: fresh env, ball at the nominal
dev-seed position (offset (0, 0)), plan steps 0-254 replayed with the
A1-certified constant trim, then the step-254 command held 50 more steps.
The rebuilt plan of the certified candidate must reproduce the
``teacher_plan.json`` digest bit-for-bit, and every measured drift / force /
pass verdict is compared against ``preload_scan.json`` before the run is
accepted.

The MP4s are an *auxiliary view*; verdicts remain the A1 rows in
``20261203-1725_A1-static-pose-r10``. This script spends no research episode
budget and never drives a verdict.

Usage::

    MUJOCO_GL=egl python scripts/mujoco_rl/pickup/viz_r10_preload_scan.py \
        --run-id 20261203-XXXX_viz-r10-preload
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import hashlib
import importlib.util
import json
import platform
import re
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "source" / "agibot_tennis_lab"))

CONTRACT_ID = "EXP-20261203-PICKUP-007"
DEFAULT_FREEZE = "20261203-1724_A0-pickup-static-r10"
DEFAULT_A1 = "20261203-1725_A1-static-pose-r10"
RUN_ID_RE = re.compile(r"^\d{8}-\d{4}_[A-Za-z0-9._-]+$")


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_script(name, relpath):
    spec = importlib.util.spec_from_file_location(name, REPO / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rel(path):
    return str(Path(path).resolve().relative_to(REPO))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-root",
                    default=str(REPO / "artifacts" / "left_hand_pickup"))
    ap.add_argument("--freeze-run", default=DEFAULT_FREEZE)
    ap.add_argument("--a1-run", default=DEFAULT_A1)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--cadence", type=int, default=2,
                    help="render every Nth control step (50 Hz -> 25 fps at 2)")
    ap.add_argument("--no-composite", action="store_true")
    args = ap.parse_args()
    if not RUN_ID_RE.match(args.run_id):
        ap.error("run id must match YYYYMMDD-HHMM_<short-name>")
    out_root = Path(args.out_root)
    freeze_dir = out_root / args.freeze_run
    a1_dir = out_root / args.a1_run
    inputs = {
        "frozen_setup": freeze_dir / "frozen_setup.json",
        "static_cert": a1_dir / "static_cert.json",
        "preload_scan": a1_dir / "preload_scan.json",
        "teacher_plan": a1_dir / "teacher_plan.json",
    }
    for name, path in inputs.items():
        if not path.is_file():
            ap.error("%s not found: %s" % (name, path))
    run_dir = out_root / args.run_id
    if run_dir.exists():
        ap.error("run directory already exists: %s" % run_dir)
    run_dir.mkdir(parents=True)
    video_dir = run_dir / "videos"
    video_dir.mkdir()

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

    # Heavy imports after MUJOCO_GL is set.
    import mujoco
    calib = load_script("calibrate_r7_viz",
                        "scripts/mujoco_rl/pickup/calibrate_static_pose_r7.py")
    rs = load_script("run_screen_viz",
                     "scripts/mujoco_rl/pickup/run_screen.py")
    from agibot_tennis_lab.mujoco_envs.pickup import teacher, wrap3b  # noqa
    from agibot_tennis_lab.mujoco_envs.pickup.render import EpisodeVideo  # noqa
    from agibot_tennis_lab.mujoco_envs.pickup.grasp_candidates import (  # noqa
        PickupKinematics)
    from agibot_tennis_lab.mujoco_envs.tasks import (  # noqa
        left_hand_pickup_cfg as cfg)
    from agibot_tennis_lab.mujoco_envs.tasks.left_hand_pickup import (  # noqa
        LeftHandPickupEnv)

    env_facts = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
    }
    log("== R10 A1 preload-scan auxiliary visualization (0 episodes) ==")
    log("run_id:", args.run_id)
    log("command:", command)
    log("freeze:", rel(inputs["frozen_setup"]))
    log("A1 run:", args.a1_run)
    log("environment:", json.dumps(env_facts, default=str))

    freeze = json.loads(inputs["frozen_setup"].read_text(encoding="utf-8"))
    cert = json.loads(inputs["static_cert"].read_text(encoding="utf-8"))
    scan_doc = json.loads(inputs["preload_scan"].read_text(encoding="utf-8"))
    tplan = json.loads(inputs["teacher_plan"].read_text(encoding="utf-8"))
    if freeze.get("r10_contract_id") != CONTRACT_ID:
        raise SystemExit("freeze contract mismatch: %r" % freeze.get(
            "r10_contract_id"))
    if cert.get("contract_id") != CONTRACT_ID or scan_doc.get(
            "contract_id") != CONTRACT_ID:
        raise SystemExit("A1 artifact contract mismatch")
    teacher_version = cert["teacher_version"]
    if teacher_version != teacher.TEACHER_VERSIONS["v9"]:
        raise SystemExit("expected teacher v9, got %r" % teacher_version)
    log("[1] loaded freeze + A1 cert/scan + teacher plan; teacher:",
        teacher_version)

    kin = PickupKinematics()
    wadr_kin = calib.waist_qadr(kin)

    def build_plan(cand, trim, g):
        for adr in wadr_kin:
            kin.d.qpos[adr] = 0.0
        return teacher.build_plan(
            wrap3b.plan_candidate(cand), mode="candidate", kin=kin,
            teacher_version=teacher_version, command_trim=trim,
            preload_gap_m=g)

    clips = []
    population = list(tplan["population"])
    log("[2] population:", population)
    for cid in population:
        cand = next(c for c in freeze["wrap3b_candidates"] if c["id"] == cid)
        rec = cert["candidates"][cid]
        trim = rec["final"]["command_trim"]
        trim_sha = calib.command_trim_sha(trim)
        if trim_sha != rec["final"]["command_trim_sha256"]:
            raise SystemExit("trim sha mismatch for %s" % cid)
        targets = list(rec["preload_scan"]["targets_m"])
        selected = rec["final"].get("preload_gap_m")
        if selected is None:
            g = float(max(targets))
            mode = "failing-deepest"
        else:
            g = float(selected)
            mode = "selected"
        ref = rec["preload_scan"]["rows"]["%.3e" % g]
        plan = build_plan(cand, trim, g)
        digest = calib.plan_sha(plan)
        expected = (tplan.get("plan_digest") or {}).get(cid)
        digest_ok = None if expected is None else bool(digest == expected)
        log("[3] %s: g*=%.2f mm (%s); plan digest %s%s" % (
            cid, g * 1e3, mode, digest[:16],
            "" if expected is None else
            (" == registered" if digest_ok else " != REGISTERED (%s)" %
             expected[:16])))
        if digest_ok is False:
            raise SystemExit("plan digest mismatch for %s" % cid)

        # ── replay + render (same loop as calib.preload_scan) ──────────────
        path = video_dir / ("%s_g%.2fmm.mp4" % (
            cid.replace("WRAP3B-", ""), g * 1e3))
        env = LeftHandPickupEnv()
        env.set_grasp({"q_hand_closed": np.asarray(plan["q_env_closed"],
                                                   dtype=float)})
        env.reset(ball_offset_xy=(0.0, 0.0))
        video = EpisodeVideo(
            env.model, path, width=args.width, height=args.height,
            fps=args.fps,
            title=("R10 A1 scan replay (AUX view) | %s | g*=%.2f mm"
                   % (cid, g * 1e3)))

        def emit(phase):
            st = env.get_full_state()
            video.add(
                env.data, phase=phase,
                time_s=float(st["sim_time_s"]),
                ball_bottom_z=float(st["ball_bottom_z"]),
                table_z=cfg.TABLE_TOP_Z,
                ball_center=st["ball_pose"][:3],
                supports=rs.support_flags(env),
                forces=teacher._support_forces(env))

        ball_qadr = env.ball_qadr
        ball_start = np.asarray(env.data.qpos[ball_qadr:ball_qadr + 3],
                                dtype=float).copy()
        pen_max = 0.0
        ball_anchor = None
        emit("init")
        for i in range(calib.PRELOAD_CHECKPOINT_STEP + 1):
            step = plan["steps"][i]
            env.step(np.concatenate([np.asarray(step["arm"], dtype=float),
                                     [float(step["alpha"])]]))
            st = env.get_full_state()
            pen_max = max(pen_max, float(
                st["contacts"]["ball_hand_penetration_m"]))
            if i == calib.PRELOAD_DRIFT_ANCHOR_STEP:
                ball_anchor = np.asarray(
                    env.data.qpos[ball_qadr:ball_qadr + 3],
                    dtype=float).copy()
            if i % args.cadence == 0:
                phase = step["phase"]
                if 235 <= i <= 249:
                    phase = "preload_ramp"
                elif 250 <= i <= 254:
                    phase = "preload_hold"
                emit(phase)
        if ball_anchor is None:
            raise RuntimeError("replay never reached the ramp anchor")
        last = plan["steps"][calib.PRELOAD_CHECKPOINT_STEP]
        action = np.concatenate([np.asarray(last["arm"], dtype=float),
                                 [float(last["alpha"])]])
        forces_series = {n: [] for n in calib.SUPPORTS}
        hold_snap = None
        for j in range(calib.PRELOAD_SCAN_HOLD_STEPS):
            env.step(action)
            st = env.get_full_state()
            pen_max = max(pen_max, float(
                st["contacts"]["ball_hand_penetration_m"]))
            snap = calib.support_contact_snapshot(env)
            for n in forces_series:
                forces_series[n].append(snap[n]["force_n"])
            hold_snap = snap
            if j % args.cadence == 0 or j == (
                    calib.PRELOAD_SCAN_HOLD_STEPS - 1):
                emit("scan_hold %d/%d" % (
                    j + 1, calib.PRELOAD_SCAN_HOLD_STEPS))
        ball_end = np.asarray(env.data.qpos[ball_qadr:ball_qadr + 3],
                              dtype=float).copy()
        drift = float(np.linalg.norm(ball_end - ball_anchor))
        force_mean = {
            n: float(np.mean(forces_series[n][-calib.PRELOAD_FORCE_AVG_STEPS:]))
            for n in forces_series}
        d = env.data
        q17 = np.concatenate([np.asarray(d.qpos[env.arm_qadr], dtype=float),
                              np.asarray(d.qpos[env.hand_qadr], dtype=float)])
        wadr_env = [int(env.model.jnt_qposadr[calib._jid(env.model, n)])
                    for n in calib.WAIST_NAMES]
        waist = np.asarray([float(d.qpos[a]) for a in wadr_env], dtype=float)
        gaps_phys, tab = calib.measure_gaps(kin, wadr_kin, q17, waist)

        violations = []
        if drift > calib.PRELOAD_DRIFT_MAX_M:
            violations.append("drift %.3f mm > %.1f mm" % (
                drift * 1e3, calib.PRELOAD_DRIFT_MAX_M * 1e3))
        for n in calib.SUPPORTS:
            if not hold_snap[n]["contact"]:
                violations.append("hold end: no %s contact" % n)
            if force_mean[n] < calib.PRELOAD_FORCE_MIN_N:
                violations.append("mean %s force %.4f N < %.2f N" % (
                    n, force_mean[n], calib.PRELOAD_FORCE_MIN_N))
        if tab < calib.TABLE_MIN_M:
            violations.append("table clearance %.2f mm < %.1f mm" % (
                tab * 1e3, calib.TABLE_MIN_M * 1e3))
        if pen_max > calib.PRELOAD_PENETRATION_MAX_M:
            violations.append("penetration %.3f mm > %.1f mm" % (
                pen_max * 1e3, calib.PRELOAD_PENETRATION_MAX_M * 1e3))
        passed = not violations

        # Acceptance: replay metrics must reproduce the registered A1 row.
        drift_delta = drift - float(ref["drift_m"])
        end_delta = np.asarray(ball_end) - np.asarray(ref["ball_end_xyz"])
        force_delta = {n: force_mean[n] - float(
            ref["force_mean_last25_n"][n]) for n in calib.SUPPORTS}
        contact_match = all(
            bool(hold_snap[n]["contact"]) == bool(
                ref["hold_end"][n]["contact"]) for n in calib.SUPPORTS)
        verdict_match = passed == bool(ref["pass"])
        reproduce = (abs(drift_delta) <= 1e-9
                     and float(np.max(np.abs(end_delta))) <= 1e-9
                     and all(abs(v) <= 1e-9 for v in force_delta.values())
                     and contact_match and verdict_match)
        log("[4] %s g*=%.2f mm replay: drift %.3f mm (ref %.3f, delta "
            "%.1e mm) forces %s N (ref %s) rep=%s" % (
                cid, g * 1e3, drift * 1e3, ref["drift_m"] * 1e3,
                drift_delta * 1e3,
                {n: round(force_mean[n], 4) for n in calib.SUPPORTS},
                {n: round(ref["force_mean_last25_n"][n], 4)
                 for n in calib.SUPPORTS}, reproduce))
        if not reproduce:
            log("[4] PROTOCOL ERROR: replay does not reproduce the A1 scan")
            video.finish("REPRODUCTION MISMATCH -- do not use", args.fps)
            video.close()
            raise SystemExit(3)

        verdict_text = "\n".join([
            "%s | %s | g*=%.2f mm" % (
                "PASS (registered row)" if passed else "FAIL (registered row)",
                cid, g * 1e3),
            "drift %.2f mm | hold-end contact T/I/M %d/%d/%d" % (
                drift * 1e3, hold_snap["thumb"]["contact"],
                hold_snap["index"]["contact"], hold_snap["middle"]["contact"]),
            "auxiliary replay of the A1 static scan -- not evidence",
        ])
        video.finish(verdict_text, hold_frames=args.fps)
        frames = video.n_frames
        video.close()

        clip = {
            "candidate_id": cid,
            "g_m": g,
            "mode": mode,
            "video": str(Path(path).relative_to(REPO)),
            "video_sha256": sha256_file(path),
            "frames": int(frames),
            "fps": args.fps,
            "plan_digest": digest,
            "plan_digest_registered": digest_ok,
            "drift_m": drift,
            "drift_ref_m": float(ref["drift_m"]),
            "drift_delta_m": drift_delta,
            "ball_start_xyz": [float(x) for x in ball_start],
            "ball_anchor_xyz": [float(x) for x in ball_anchor],
            "ball_end_xyz": [float(x) for x in ball_end],
            "ball_end_ref_xyz": ref["ball_end_xyz"],
            "hold_end": hold_snap,
            "force_mean_last25_n": force_mean,
            "force_mean_ref_n": ref["force_mean_last25_n"],
            "force_delta_n": force_delta,
            "table_clearance_m": tab,
            "table_ref_m": float(ref["table_clearance_m"]),
            "penetration_max_m": pen_max,
            "penetration_ref_m": float(ref["penetration_max_m"]),
            "violations": violations,
            "pass": passed,
            "pass_ref": bool(ref["pass"]),
            "reproduces_a1": {
                "drift": abs(drift_delta) <= 1e-9,
                "ball_end": float(np.max(np.abs(end_delta))) <= 1e-9,
                "forces": all(abs(v) <= 1e-9
                              for v in force_delta.values()),
                "hold_end_contact": contact_match,
                "verdict": verdict_match,
            },
        }
        clips.append(clip)

    # ── side-by-side composite (aligned by frame index) ───────────────────
    composite = None
    if not args.no_composite and len(clips) == 2:
        try:
            import imageio.v2 as imageio
            readers = [imageio.get_reader(str(REPO / c["video"]))
                       for c in clips]
            n = min(r.count_frames() for r in readers)
            cpath = video_dir / "compare_side_by_side.mp4"
            writer = imageio.get_writer(
                str(cpath), fps=args.fps, codec="libx264", quality=8,
                macro_block_size=None)
            for k in range(n):
                frames = [np.asarray(r.get_data(k)) for r in readers]
                writer.append_data(np.concatenate(frames, axis=1))
            writer.close()
            for r in readers:
                r.close()
            composite = {
                "video": str(cpath.relative_to(REPO)),
                "video_sha256": sha256_file(cpath),
                "frames": int(n),
                "layout": "left=%s right=%s" % (
                    clips[0]["candidate_id"], clips[1]["candidate_id"]),
            }
            log("[5] composite:", composite["video"], "(%d frames)" % n)
        except Exception as exc:  # pragma: no cover
            log("[5] composite skipped:", repr(exc))
    elif not args.no_composite:
        log("[5] composite skipped: need exactly 2 clips (got %d)"
            % len(clips))

    elapsed = time.time() - t0
    metrics = {
        "contract_id": CONTRACT_ID,
        "run_id": args.run_id,
        "stage": "R10-aux-viz-preload-scan",
        "kind": "auxiliary_view_not_evidence",
        "research_episodes": 0,
        "git_available": False,
        "source_a1_run": args.a1_run,
        "source_freeze_run": args.freeze_run,
        "clips": clips,
        "composite": composite,
        "note": ("Rendered replay of the A1 v9 preload static scan "
                 "(measurement-only, 0 episodes). Verdicts remain the A1 "
                 "rows in preload_scan.json; the video is a view."),
        "elapsed_s": float(elapsed),
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1, default=float)

    tool_paths = {
        "viz_script": str(Path(__file__).relative_to(REPO)),
        "calibrate_r7": ("scripts/mujoco_rl/pickup/"
                         "calibrate_static_pose_r7.py"),
        "run_screen": "scripts/mujoco_rl/pickup/run_screen.py",
        "teacher": ("source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/"
                    "pickup/teacher.py"),
        "wrap3b": ("source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/"
                   "pickup/wrap3b.py"),
        "render": ("source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/"
                   "pickup/render.py"),
    }
    manifest = {
        "schema_version": "pickup-r10-viz-manifest-1",
        "contract_id": CONTRACT_ID,
        "run_id": args.run_id,
        "stage": "R10-aux-viz-preload-scan",
        "kind": "auxiliary_view_not_evidence",
        "research_episodes": 0,
        "git_available": False,
        "command": command,
        "environment": env_facts,
        "created_utc": started_utc,
        "teacher_version": teacher_version,
        "inputs": {name: {"path": rel(path), "sha256": sha256_file(path)}
                   for name, path in inputs.items()},
        "file_sha256": {k: sha256_file(REPO / v)
                        for k, v in tool_paths.items()},
        "clips": [{k: c[k] for k in (
            "candidate_id", "g_m", "mode", "video", "video_sha256",
            "frames", "fps", "plan_digest", "drift_m", "drift_ref_m",
            "pass", "pass_ref", "reproduces_a1")} for c in clips],
        "composite": composite,
        "elapsed_s": float(elapsed),
    }
    with open(run_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, default=float)
    log("[6] wrote manifest.json + metrics.json; elapsed %.1f s; "
        "0 episodes" % elapsed)
    log_file.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
