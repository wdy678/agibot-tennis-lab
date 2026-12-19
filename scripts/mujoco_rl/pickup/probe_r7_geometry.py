#!/usr/bin/env python3
"""R7 design probe (0 episodes): where can three fingers actually hold?

Contract: EXP-20261202-PICKUP-004 (R7, force-managed closure).  This tool is
*read-only*: it never creates an episode, never writes ``data.qpos`` of a live
env and never applies any force.  It re-derives, on the frozen 17-DOF model and
the frozen R6 artefacts, the static facts the R7 intervention is registered on:

A. frozen-pose reproduction of both WRAP3 candidates (gaps / azimuth /
   elevation / opposition / 3-D pairwise angles / table clearance);
B. the design gap-vs-alpha curve along the *existing* v5 closure path
   (``_preclose_alpha`` recomputed, swept to the v5 creep end alpha = c, not
   to the static pose): per-support zero crossings, the alpha where the
   *worst* (minimum) support gap equals +0.30 mm (the v7 coarse-leg end
   ``alpha_fine_start``), the alpha minimising ``max_n |gap_n|`` (the v7 stop
   node ``alpha_stop``, searched inside [alpha_fine_start, 0.5 mm-peno]),
   the per-finger gaps at those nodes, and the coarse/fine per-step creep
   rates a v7 timing of 75+15 steps would produce;
C. the 1-DOF / 2-DOF near-contact reach windows (middle pip, index abad,
   thumb abad, thumb roll) with the horizontal opposition each node would give
   against the frozen opposing fingers -- the evidence that the middle finger
   cannot cover the measured -y open arc under the frozen opposition gate;
D. a deterministic recomputation of the R6 screen failure direction: per-step
   ball displacement azimuth vs the sampled finger-force net azimuth
   (``force = -F * u`` with ``u`` the outward normal returned by
   ``PickupKinematics.surf``), per episode of the frozen R6 screen.

Writes ``<out-root>/<run-id>/geometry_probe.json``, ``run.log`` and
``manifest.json``.  Research episodes: 0.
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

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "source" / "agibot_tennis_lab"))

from agibot_tennis_lab.mujoco_envs.pickup import teacher  # noqa: E402
from agibot_tennis_lab.mujoco_envs.pickup.grasp_candidates import (  # noqa: E402
    PickupKinematics)
from agibot_tennis_lab.mujoco_envs.tasks import (  # noqa: E402
    left_hand_pickup_cfg as cfg)

CONTRACT_ID = "EXP-20261202-PICKUP-004"
SCHEMA = "pickup-geometry-probe-r7-2"
RUN_ID_RE = re.compile(r"^\d{8}-\d{4}_[A-Za-z0-9._-]+$")
DEFAULT_R6_FREEZE = "20261202-1011_A0-pickup-static-r6"
DEFAULT_R6_SCREEN = "20261202-1030_screen-pickup-r6"
SUPPORTS = ("thumb", "index", "middle")

# R7 light-stop nodes (registered in the contract *after* this probe).
FINE_START_GAP_M = 3.0e-4        # +0.30 mm worst support gap, coarse leg end
STOP_SCAN_FLOOR_GAP_M = -5.0e-4  # search limit for the minimax stop node
V7_COARSE_STEPS = 75
V7_FINE_STEPS = 15
# Measured R6 escape sector: total displacement azimuths -94..-26 deg; the
# window below carries a 6 deg margin on both sides.
ESCAPE_ARC_DEG = (-100.0, -20.0)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _az_deg(v):
    return float(np.degrees(np.arctan2(v[1], v[0])))


def _el_deg(v):
    n = float(np.linalg.norm(v))
    return float(np.degrees(np.arcsin(np.clip(v[2] / max(n, 1e-12), -1, 1))))


def _angle_deg(a, b):
    ca = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
    return float(np.degrees(np.arccos(np.clip(ca, -1.0, 1.0))))


def _opposition_deg(u1, u2):
    """Frozen gate definition: angle of the horizontal outward-normal parts."""
    h1 = np.array([u1[0], u1[1], 0.0])
    h2 = np.array([u2[0], u2[1], 0.0])
    return _angle_deg(h1, h2)


def hand_pose(alpha, q_env_closed):
    return cfg.HAND_OPEN + float(alpha) * (np.asarray(q_env_closed) -
                                           cfg.HAND_OPEN)


def support_state(kin, q_arm, q_env_closed, alpha):
    q17 = np.concatenate([np.asarray(q_arm, float),
                          hand_pose(float(alpha), q_env_closed)])
    kin.apply(q17)
    out = {}
    for name in SUPPORTS:
        gap, point, u = kin.surf(kin.support_geoms[name])
        u = np.asarray(u, float)
        out[name] = {"gap_m": float(gap), "point_m": point.tolist(),
                     "u": u, "az_deg": _az_deg(point - cfg.BALL_NOMINAL),
                     "el_deg": _el_deg(point - cfg.BALL_NOMINAL)}
    return out


def worst_gap(kin, q_arm, q_env_closed, alpha):
    st = support_state(kin, q_arm, q_env_closed, alpha)
    return min(st[n]["gap_m"] for n in SUPPORTS)


def bisect_gap(kin, q_arm, q_env_closed, target_gap, lo, hi):
    """alpha in [lo, hi] with worst support gap == target (gap decreasing).

    Same 40-iteration deterministic bisection as ``teacher._preclose_alpha``;
    returns None when the target is not bracketed.
    """
    g_lo = worst_gap(kin, q_arm, q_env_closed, lo)
    g_hi = worst_gap(kin, q_arm, q_env_closed, hi)
    if not (g_lo >= target_gap >= g_hi):
        return None
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if worst_gap(kin, q_arm, q_env_closed, mid) >= target_gap:
            lo = mid
        else:
            hi = mid
    return float(lo)


def _max_abs_gap(kin, q_arm, q_env_closed, alpha):
    st = support_state(kin, q_arm, q_env_closed, alpha)
    return max(abs(st[n]["gap_m"]) for n in SUPPORTS)


def minimax_stop(kin, q_arm, q_env_closed, lo, hi, n=241):
    """alpha in [lo, hi] minimising max_n |support gap_n| (v7 stop node).

    Deterministic: dense scan, then 60 golden-section iterations confined to
    the bracketing scan interval.  Returns (alpha, max_abs_gap_m).
    """
    alphas = np.linspace(lo, hi, n)
    vals = [_max_abs_gap(kin, q_arm, q_env_closed, float(a)) for a in alphas]
    i = int(np.argmin(vals))
    a_lo = float(alphas[max(0, i - 1)])
    a_hi = float(alphas[min(n - 1, i + 1)])
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    x1 = a_hi - gr * (a_hi - a_lo)
    x2 = a_lo + gr * (a_hi - a_lo)
    f1 = _max_abs_gap(kin, q_arm, q_env_closed, x1)
    f2 = _max_abs_gap(kin, q_arm, q_env_closed, x2)
    for _ in range(60):
        if f1 <= f2:
            a_hi, x2, f2 = x2, x1, f1
            x1 = a_hi - gr * (a_hi - a_lo)
            f1 = _max_abs_gap(kin, q_arm, q_env_closed, x1)
        else:
            a_lo, x1, f1 = x1, x2, f2
            x2 = a_lo + gr * (a_hi - a_lo)
            f2 = _max_abs_gap(kin, q_arm, q_env_closed, x2)
    a_best = 0.5 * (a_lo + a_hi)
    return float(a_best), float(_max_abs_gap(kin, q_arm, q_env_closed,
                                             a_best))


def _arc_distance_deg(az, arc=ESCAPE_ARC_DEG):
    """Angular distance from azimuth ``az`` to the closed arc [arc0, arc1]."""
    if arc[0] <= az <= arc[1]:
        return 0.0
    return float(min(abs(az - arc[0]), abs(az - arc[1])))


def pose_window(kin, q_arm, q_env_closed, family, idx, name, n=161):
    """Near-contact window of one extra finger joint, plus gate side effects."""
    q_ref = np.concatenate([np.asarray(q_arm, float),
                            hand_pose(1.0, q_env_closed)])
    kin.apply(q_ref)
    lo, hi = kin.jrange[7 + idx]
    base = q_ref.copy()
    rows = []
    frozen = {
        "thumb": kin.surf(kin.support_geoms["thumb"])[2],
        "index": kin.surf(kin.support_geoms["index"])[2],
        "middle": kin.surf(kin.support_geoms["middle"])[2],
    }
    frozen = {k: np.asarray(v, float) for k, v in frozen.items()}
    others = [n for n in SUPPORTS if n != family]
    for v in np.linspace(lo, hi, n):
        q = base.copy()
        q[7 + idx] = float(v)
        kin.apply(q)
        gap, point, u = kin.surf(kin.support_geoms[family])
        u = np.asarray(u, float)
        rows.append({
            "joint_rad": float(v),
            "gap_m": float(gap),
            "az_deg": _az_deg(point - cfg.BALL_NOMINAL),
            "el_deg": _el_deg(point - cfg.BALL_NOMINAL),
            "opp_deg": {o: _opposition_deg(u, frozen[o]) for o in others},
            "u": u,
        })
    near = [r for r in rows if r["gap_m"] <= 2.0e-3]
    summary = None
    if near:
        summary = {
            "n_near": len(near),
            "az_range_deg": [min(r["az_deg"] for r in near),
                             max(r["az_deg"] for r in near)],
            "el_range_deg": [min(r["el_deg"] for r in near),
                             max(r["el_deg"] for r in near)],
            "joint_range_rad": [float(lo), float(hi)],
            "enters_escape_arc": bool(any(
                _arc_distance_deg(r["az_deg"]) == 0.0 for r in near)),
            "min_escape_arc_distance_deg": float(min(
                _arc_distance_deg(r["az_deg"]) for r in near)),
        }
        # The frozen opposition gate is only defined thumb-vs-others; the
        # gate passes when *any* thumb-other pair reaches 150 deg.
        if family == "thumb":
            gate_ok = [r for r in near
                       if max(r["opp_deg"].values())
                       >= cfg.GATE_OPPOSITION_MIN_DEG]
            at_or_below = [r for r in near if r["el_deg"] <= 0.0]
            both = [r for r in near
                    if r["el_deg"] <= 0.0
                    and max(r["opp_deg"].values())
                    >= cfg.GATE_OPPOSITION_MIN_DEG]
            summary["nodes_at_or_below_equator"] = len(at_or_below)
            summary["nodes_pass_opposition"] = len(gate_ok)
            summary["nodes_both"] = len(both)
            summary["az_window_both_deg"] = (
                [min(r["az_deg"] for r in both),
                 max(r["az_deg"] for r in both)] if both else None)
        else:
            # For index the gate pair is thumb-index; for the middle the
            # gate (already met by thumb-index) is not affected by its pose,
            # so its opposition numbers are informational only.
            gate_ok = [r for r in near
                       if r["opp_deg"]["thumb"]
                       >= cfg.GATE_OPPOSITION_MIN_DEG]
            summary["nodes_pass_opposition_vs_thumb"] = len(gate_ok)
            if gate_ok:
                summary["opp_window_az_deg"] = [
                    min(r["az_deg"] for r in gate_ok),
                    max(r["az_deg"] for r in gate_ok)]
    return {"family": family, "joint": name,
            "near_contact": summary,
            "rows": [{k: v for k, v in r.items() if k != "u"} for r in rows]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-root",
                    default=str(REPO / "artifacts" / "left_hand_pickup"))
    ap.add_argument("--r6-freeze", default=DEFAULT_R6_FREEZE)
    ap.add_argument("--r6-screen", default=DEFAULT_R6_SCREEN)
    args = ap.parse_args()
    if not RUN_ID_RE.match(args.run_id):
        ap.error("run id must match YYYYMMDD-HHMM_<short-name>")
    out_root = Path(args.out_root)
    run_dir = out_root / args.run_id
    if run_dir.exists():
        ap.error("run directory already exists: %s" % run_dir)
    freeze_dir = out_root / args.r6_freeze
    screen_dir = out_root / args.r6_screen
    freeze_path = freeze_dir / "frozen_setup.json"
    episodes_path = screen_dir / "episodes.json"
    for p in (freeze_path, episodes_path):
        if not p.is_file():
            ap.error("required R6 artefact not found: %s" % p)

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
    env_facts = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
    }
    log("== R7 geometry probe (0 episodes, static only) ==")
    log("run_id:", args.run_id)
    log("command:", command)
    log("r6 freeze:", freeze_path)
    log("r6 screen:", episodes_path)

    setup = json.loads(freeze_path.read_text(encoding="utf-8"))
    r6_meta = setup["r6_candidate_parameterization"]
    pop_ids = list(r6_meta["screen_population"]["ids"])
    by_id = {c["id"]: c for c in setup["wrap3_candidates"]}
    cands = [by_id[i] for i in pop_ids]
    kin = PickupKinematics()

    # ── A. frozen-pose reproduction ────────────────────────────────────────
    log("[A] frozen pose reproduction")
    frozen_rows = {}
    for cand in cands:
        q_arm = np.asarray(cand["q_arm"], float)
        q_env = np.asarray(cand["q_hand_closed"], float)
        q_env = q_env.copy()
        support = list(cfg.SUPPORT_ACTIVE_IDX)
        q_env[support] = cfg.HAND_OPEN[support] + cfg.OVERSHOOT_FACTOR * (
            q_env[support] - cfg.HAND_OPEN[support])
        st = support_state(kin, q_arm, q_env, 1.0)
        u3 = {n: st[n]["u"] for n in SUPPORTS}
        row = {
            "q_arm": q_arm.tolist(),
            "q_env_closed": q_env.tolist(),
            "supports": {n: {k: st[n][k] for k in
                             ("gap_m", "az_deg", "el_deg", "point_m")}
                         for n in SUPPORTS},
            "pairwise_3d_deg": {
                "thumb-index": _angle_deg(u3["thumb"], u3["index"]),
                "index-middle": _angle_deg(u3["index"], u3["middle"]),
                "middle-thumb": _angle_deg(u3["middle"], u3["thumb"]),
            },
            "opposition_frozen_deg": {
                "index": _opposition_deg(u3["thumb"], u3["index"]),
                "middle": _opposition_deg(u3["thumb"], u3["middle"]),
            },
            "table_clearance_m": float(kin.table_clearance()),
            "frozen_row_check": {
                "gap_delta_mm": {
                    n: (st[n]["gap_m"] - cand["support_gaps_at_squeeze_m"][n])
                    * 1e3 for n in SUPPORTS},
            },
        }
        frozen_rows[cand["id"]] = row
        log("    %s gaps_ok=%s opp=%s pairwise=%s" % (
            cand["id"],
            all(abs(v) < 1e-6 for v in row["frozen_row_check"]
                ["gap_delta_mm"].values()),
            {k: round(v, 1) for k, v in row["opposition_frozen_deg"].items()},
            {k: round(v, 1) for k, v in row["pairwise_3d_deg"].items()}))

    # ── B. design gap-vs-alpha along the v5 closure path ───────────────────
    log("[B] design gap-vs-alpha (v5 path swept to the creep end c; v7 nodes)")
    alpha_curves = {}
    for cand in cands:
        q_arm = np.asarray(cand["q_arm"], float)
        q_env = np.asarray(frozen_rows[cand["id"]]["q_env_closed"], float)
        c = float(cand["closure_fraction"])
        alpha_static = c / cfg.OVERSHOOT_FACTOR   # v5 quintic-closure end
        # α_pre is defined by teacher._preclose_alpha exactly as v5 does (the
        # bisection hi bound is the static-pose alpha; the root is unaffected
        # as long as g(hi) < R4_PRECLOSE_GAP_M, which holds here).
        alpha_pre = teacher._preclose_alpha(kin, q_arm, q_env, alpha_static)
        # v7 sweeps on to the *creep end* c = closure_fraction (1.0), which is
        # where v5 stops squeezing; the light-stop nodes live in (α_pre, c).
        alphas = np.linspace(alpha_pre, c, 181)
        nodes = []
        for a in alphas:
            st = support_state(kin, q_arm, q_env, float(a))
            nodes.append({
                "alpha": float(a),
                "gaps_mm": {n: st[n]["gap_m"] * 1e3 for n in SUPPORTS},
                "el_deg": {n: st[n]["el_deg"] for n in SUPPORTS},
            })
        # per-finger zero crossings (first alpha with gap <= 0)
        zero = {}
        for n in SUPPORTS:
            z = next((row["alpha"] for row in nodes
                      if row["gaps_mm"][n] <= 0.0), None)
            zero[n] = z
        a_fine = bisect_gap(kin, q_arm, q_env, FINE_START_GAP_M,
                            alpha_pre, c)
        a_floor = bisect_gap(kin, q_arm, q_env, STOP_SCAN_FLOOR_GAP_M,
                             alpha_pre, c)
        a_stop, max_abs_stop = (minimax_stop(kin, q_arm, q_env, a_fine, a_floor)
                                if (a_fine is not None and a_floor is not None)
                                else (None, None))
        st_fine = (support_state(kin, q_arm, q_env, a_fine)
                   if a_fine is not None else None)
        st_stop = (support_state(kin, q_arm, q_env, a_stop)
                   if a_stop is not None else None)
        g_pre = worst_gap(kin, q_arm, q_env, alpha_pre)
        g_c = worst_gap(kin, q_arm, q_env, c)
        row = {
            "closure_fraction": c,
            "alpha_static_pose": float(alpha_static),
            "alpha_pre": float(alpha_pre),
            "alpha_fine_start": a_fine,
            "alpha_stop_floor": a_floor,
            "alpha_stop": a_stop,
            "max_abs_gap_at_stop_mm": (max_abs_stop * 1e3
                                       if max_abs_stop is not None else None),
            "worst_gap_at_pre_mm": g_pre * 1e3,
            "worst_gap_at_static_pose_mm": worst_gap(
                kin, q_arm, q_env, alpha_static) * 1e3,
            "worst_gap_at_creep_end_mm": g_c * 1e3,
            "zero_crossing_alpha": zero,
            "gaps_at_fine_start_mm": (
                {n: st_fine[n]["gap_m"] * 1e3 for n in SUPPORTS}
                if st_fine else None),
            "gaps_at_stop_mm": ({n: st_stop[n]["gap_m"] * 1e3 for n in
                                 SUPPORTS} if st_stop else None),
            "creep_rate_v5_um_per_step": (
                (g_pre - g_c) / teacher.R4_CREEP_STEPS * 1e6),
            "coarse_rate_v7_um_per_step": (
                (g_pre - min(st_fine[n]["gap_m"] for n in SUPPORTS))
                / V7_COARSE_STEPS * 1e6 if st_fine else None),
            "fine_rate_v7_um_per_step": (
                (min(st_fine[n]["gap_m"] for n in SUPPORTS)
                 - min(st_stop[n]["gap_m"] for n in SUPPORTS))
                / V7_FINE_STEPS * 1e6 if (st_fine and st_stop) else None),
            "nodes": nodes,
        }
        alpha_curves[cand["id"]] = row
        log("    %s alpha_pre=%.6f fine=%.6f floor=%.6f stop=%.6f "
            "max|gap|@stop=%.3f mm zero=%s" % (
                cand["id"], alpha_pre,
                a_fine if a_fine is not None else -1,
                a_floor if a_floor is not None else -1,
                a_stop if a_stop is not None else -1,
                row["max_abs_gap_at_stop_mm"] or -1,
                {k: (round(v, 4) if v is not None else None)
                 for k, v in zero.items()}))
        if st_fine:
            log("      gaps at fine_start: %s mm; rates v5=%.0f coarse=%.0f"
                " fine=%.0f um/step" % (
                    {k: round(v, 3) for k, v in
                     row["gaps_at_fine_start_mm"].items()},
                    row["creep_rate_v5_um_per_step"],
                    row["coarse_rate_v7_um_per_step"] or 0.0,
                    row["fine_rate_v7_um_per_step"] or 0.0))
        if st_stop:
            log("      gaps at stop: %s mm design minimax" % (
                {k: round(v, 3)
                 for k, v in row["gaps_at_stop_mm"].items()},))

    # ── C. reach windows and the frozen-gate side effects ──────────────────
    log("[C] near-contact reach windows (2 mm band)")
    windows = {}
    for cand in cands:
        q_arm = np.asarray(cand["q_arm"], float)
        q_env = np.asarray(frozen_rows[cand["id"]]["q_env_closed"], float)
        hand_names = list(cfg.HAND_ACTIVE_JOINTS)
        probe_specs = [
            ("middle", "L_middle_pip_joint"),
            ("index", "L_index_abad_joint"),
            ("thumb", "L_thumb_abad_joint"),
            ("thumb", "L_thumb_roll_joint"),
        ]
        rows = {}
        for family, jname in probe_specs:
            idx = hand_names.index(jname)
            w = pose_window(kin, q_arm, q_env, family, idx, jname)
            key = "%s:%s" % (family, jname)
            rows[key] = w
            nc = w["near_contact"]
            log("    %s %s -> %s" % (
                cand["id"], key,
                {k: (round(v, 2) if isinstance(v, float) else v)
                 for k, v in (nc or {}).items() if k != "rows"}))
        windows[cand["id"]] = rows

    # ── D. R6 screen failure-direction recomputation ───────────────────────
    log("[D] R6 screen failure direction vs sampled force net")
    episodes = json.loads(episodes_path.read_text(encoding="utf-8"))["episodes"]
    esc = {}
    for ep in episodes:
        cid = ep["candidate_id"]
        cand = by_id[cid]
        q_arm = np.asarray(cand["q_arm"], float)
        q_env = np.asarray(frozen_rows[cid]["q_env_closed"], float)
        st = support_state(kin, q_arm, q_env, 1.0)
        u = {n: st[n]["u"] for n in SUPPORTS}
        diag = ep["diagnostics"]
        cen = np.asarray(diag["ball_center"], float)
        forces = {n: np.asarray(diag["%s_force_n" % n], float)
                  for n in SUPPORTS}
        alpha = np.asarray(diag["alpha_cmd"], float)
        phases = np.asarray(ep["record"]["phase"])
        n = min(len(cen), len(alpha), len(phases))
        disp = cen[1:n] - cen[:n - 1]
        # contact-phase steps = phase label 'contact'
        step_rows = []
        for i in range(n - 1):
            net = (-forces["thumb"][i] * u["thumb"]
                   - forces["index"][i] * u["index"]
                   - forces["middle"][i] * u["middle"])
            mag_h = float(np.linalg.norm(net[:2]))
            step_rows.append({
                "step": int(i),
                "phase": str(phases[i]),
                "disp_az_deg": _az_deg(disp[i]) if np.linalg.norm(disp[i]) > 1e-9 else None,
                "disp_mm": float(np.linalg.norm(disp[i]) * 1e3),
                "net_az_deg": _az_deg(net) if mag_h > 1e-9 else None,
                "net_h_n": mag_h,
                "net_z_n": float(net[2]),
            })
        contact_rows = [r for r in step_rows if r["phase"] == "contact"]
        first_move = next((r for r in contact_rows if r["disp_mm"] > 0.5),
                          None)
        max_force = max(step_rows, key=lambda r: r["net_h_n"])
        total = cen[min(len(cen) - 1, n - 1)] - cen[0]
        esc[ep["episode_id"]] = {
            "candidate_id": cid,
            "init_index": ep["init_index"],
            "ball_xy_displacement_max_m": ep["ball_xy_displacement_max_m"],
            "total_disp_az_deg": _az_deg(total),
            "total_disp_mm": float(np.linalg.norm(total) * 1e3),
            "first_contact": ep["first_contact"],
            "peak_forces_n": ep["peak_forces_n"],
            "first_gt_0p5mm_step": first_move,
            "max_net_force_step": max_force,
            "steps": step_rows,
        }
        log("    %s %s init%d: |dxy|=%.1f mm az=%.0f deg; max|F_net|="
            "%.2f N az=%s at step %d; first motion step %s az=%s" % (
                ep["episode_id"], cid, ep["init_index"],
                esc[ep["episode_id"]]["total_disp_mm"],
                esc[ep["episode_id"]]["total_disp_az_deg"],
                max_force["net_h_n"],
                ("%.0f" % max_force["net_az_deg"])
                if max_force["net_az_deg"] is not None else None,
                max_force["step"],
                first_move["step"] if first_move else None,
                ("%.0f" % first_move["disp_az_deg"])
                if first_move and first_move["disp_az_deg"] is not None
                else None))

    probe = {
        "contract_id": CONTRACT_ID,
        "schema_version": SCHEMA,
        "run_id": args.run_id,
        "stage": "R7-geometry-probe",
        "research_episodes": 0,
        "frozen_inputs": {
            "r6_freeze": str(freeze_path.relative_to(REPO)),
            "r6_freeze_sha256": sha256_file(freeze_path),
            "r6_screen": str(episodes_path.relative_to(REPO)),
            "r6_screen_sha256": sha256_file(episodes_path),
            "population": pop_ids,
        },
        "registered_constants": {
            "fine_start_gap_m": FINE_START_GAP_M,
            "stop_scan_floor_gap_m": STOP_SCAN_FLOOR_GAP_M,
            "coarse_steps_v7": V7_COARSE_STEPS,
            "fine_steps_v7": V7_FINE_STEPS,
            "stop_rule": "argmin_alpha max_n |support_gap_n(alpha)|",
            "escape_arc_deg": list(ESCAPE_ARC_DEG),
            "opposition_min_deg": cfg.GATE_OPPOSITION_MIN_DEG,
        },
        "frozen_pose": frozen_rows,
        "alpha_curves": alpha_curves,
        "reach_windows": windows,
        "escape_recomputation": esc,
        "created_utc": started_utc,
        "elapsed_s": float(time.time() - t0),
    }
    with open(run_dir / "geometry_probe.json", "w", encoding="utf-8") as f:
        json.dump(probe, f, indent=1, default=float)
    probe_sha = sha256_file(run_dir / "geometry_probe.json")
    manifest = {
        "schema_version": SCHEMA + "-manifest",
        "contract_id": CONTRACT_ID,
        "run_id": args.run_id,
        "stage": "R7-geometry-probe",
        "research_episodes": 0,
        "git_available": False,
        "command": command,
        "environment": env_facts,
        "file_sha256": {
            "probe_r7_geometry": sha256_file(Path(__file__).resolve()),
            "teacher": sha256_file(REPO / "source" / "agibot_tennis_lab"
                                   / "agibot_tennis_lab" / "mujoco_envs"
                                   / "pickup" / "teacher.py"),
            "grasp_candidates": sha256_file(REPO / "source"
                                            / "agibot_tennis_lab"
                                            / "agibot_tennis_lab"
                                            / "mujoco_envs" / "pickup"
                                            / "grasp_candidates.py"),
            "left_hand_pickup_cfg": sha256_file(REPO / "source"
                                                / "agibot_tennis_lab"
                                                / "agibot_tennis_lab"
                                                / "mujoco_envs" / "tasks"
                                                / "left_hand_pickup_cfg.py"),
            "geometry_probe.json": probe_sha,
        },
        "frozen_inputs_sha256": probe["frozen_inputs"],
        "probe_sha256": probe_sha,
        "created_utc": started_utc,
        "elapsed_s": float(time.time() - t0),
    }
    with open(run_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, default=float)
    log("[4] wrote geometry_probe.json sha256=%s; 0 episodes" % probe_sha[:16])
    log_file.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
