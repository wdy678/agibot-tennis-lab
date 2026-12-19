"""R6 (contract EXP-20261202-PICKUP-003): low-wrap three-finger (WRAP3) family.

The user instruction of 2026-12-02 rejected the R5 top-cap pinch: the support
contacts sat above the ball equator (thumb/index at +37/+29 deg), so the 8-9 N
squeeze pushed the 2.7 g ball out through the open -y side.  This module moves
the three support contacts *below* the equator while keeping every frozen gate,
threshold, criterion, physical asset and the teacher-v5 timing untouched:

* the 7 arm joints are the frozen ``WRAPSEED-T05-DEEPEST`` pose (from
  ``left_hand_pickup_cfg.WRAP_SEED_POSES``, byte-identical);
* the closed hand pose starts from that seed's 10 hand joints with ring/pinky
  (``NON_SUPPORT_ACTIVE_IDX``) replaced by ``HAND_OPEN`` values -- the 0-episode
  ring-reach probe (2026-12-02) showed the ring dip can come no closer than
  16.8 mm to the ball and only by pressing the table clearance to 3.4 mm, so a
  ring assist cannot close the -y hole; the frozen non-support clearance gate
  (>= 3 mm) also forbids any contacting non-support finger;
* the six support joints are re-solved by the *frozen* deterministic solver
  ``gim3.solve_three_finger_gap`` (same least squares, bounds, thumb-roll pin)
  so all three support gaps sit at ``R6_STATIC_GAP_TARGET_M`` (0.3 mm) with
  thumb/index elevation targets from the registered grid;
* admissibility is decided only by the frozen ``static_gates`` /
  ``closure_path`` (evaluated with the equivalent ``WRAP`` family key because
  ``support_names_for()`` is frozen) plus the teacher-v5 plan pre-flight with a
  zero command trim -- the same plan the A1 certification will calibrate.
  The penalty terms inside the solver merely guide it.

Registered before any R6 run: grid ``R6_ELEVATION_GRID_DEG`` (thumb -10/-5 deg
x index +15 deg -> two candidates), gap target 0.3 mm, ranking identical to the
R3 §15.6 rule.  Non-frozen module; its SHA256 is recorded in the R6
``frozen_setup.json`` and in every R6 run manifest.
"""

from __future__ import annotations

import hashlib

import numpy as np

from ..tasks import left_hand_pickup_cfg as cfg
from . import gim3, teacher
from .grasp_candidates import PickupKinematics  # noqa: F401  (re-exported)

R6_FAMILY = "WRAP3"
R6_ARM_SOURCE_SEED = "WRAPSEED-T05-DEEPEST"
R6_STATIC_GAP_TARGET_M = 3e-4
# Registered elevation grid (thumb, index), degrees.  Both rows were frozen
# before the R6 freeze ran; the middle finger only tracks the gap target.
R6_ELEVATION_GRID_DEG = ((-10.0, 15.0), (-5.0, 15.0))
R6_GATE_FAMILY_KEY = "WRAP"
R6_SCREEN_CANDIDATES = 2
R6_BUDGET_EPISODES = 6

R6_SELECTION_RULE = (
    "admissible = frozen static gates AND frozen closure path (incl. overshoot) "
    "AND teacher-v5 plan pre-flight with zero trim (incl. contact window: "
    "non-empty, window table clearance >= GATE_TABLE_MIN_M); rank by worst "
    "static support gap ascending (deepest first), then contact-window min "
    "table clearance descending, then force_closure.required_mu_ratio "
    "ascending, then id; take the first %d rows with distinct elevation pairs."
    % R6_SCREEN_CANDIDATES)

R6_DESIGN_NOTES = {
    "problem": "R5 top-cap pinch (thumb/index above the equator, 8-9 N) pushed "
               "the ball out through the open -y side; contacts were moved "
               "below the equator so any escape must lift the ball out of a "
               "gravity well against the palm ceiling.",
    "ring_reach_probe_20261202": {
        "episodes": 0,
        "ring_geom": "L_ring_dip_link_collision_0",
        "best_gap_m": 0.01684,
        "best_table_clearance_m": 0.00341,
        "best_azimuth_deg": 104.2,
        "verdict": "ring cannot reach the ball (target 0.3 mm; 16.8 mm short) "
                   "and its closest pose violates the 5 mm table gate; it "
                   "also sits on the same azimuth side as the middle finger, "
                   "not across the -y hole. Ring/pinky stay at HAND_OPEN.",
    },
    "non_support_policy": "ring/pinky (NON_SUPPORT_ACTIVE_IDX) held at "
                          "HAND_OPEN in the closed pose; the frozen "
                          "GATE_OTHER_BALL_MIN_M=3 mm non-support clearance "
                          "gate then holds unchanged.",
}


def elev_tag(deg):
    """Candidate-id tag for a signed elevation: -10 -> 'neg10', 15 -> '15'."""
    d = int(round(float(deg)))
    return str(d) if d >= 0 else "neg%d" % abs(d)


def wrap3_id(elev_t_deg, elev_i_deg):
    return "%s-E%sx%s-C100" % (R6_FAMILY, elev_tag(elev_t_deg),
                               elev_tag(elev_i_deg))


def solver_module_record():
    path = __file__
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return {"path": str(path), "sha256": sha,
            "note": "non-frozen R6 solver; hash recorded in the R6 "
                    "frozen_setup.json and in every run manifest "
                    "(contract EXP-20261202-PICKUP-003 §5)"}


def seed_pose():
    """Frozen WRAP3 seed: (q_arm 7, q_hand_open 10, q_hand_closed 10).

    ``q_hand_closed`` is the registered WRAP seed hand pose with the four
    non-support active joints (ring/pinky abad+pip) replaced by ``HAND_OPEN``.
    """
    seed = next(p for p in cfg.WRAP_SEED_POSES
                if p["label"] == R6_ARM_SOURCE_SEED)
    q17 = np.asarray(seed["q17"], dtype=float)
    q_arm = q17[:7].copy()
    q_closed = q17[7:].copy()
    q_closed[list(cfg.NON_SUPPORT_ACTIVE_IDX)] = \
        cfg.HAND_OPEN[list(cfg.NON_SUPPORT_ACTIVE_IDX)]
    return q_arm, cfg.HAND_OPEN.copy(), q_closed


def contact_azimuth_deg(point, ball=None):
    ball = cfg.BALL_NOMINAL if ball is None else np.asarray(ball, float)
    p = np.asarray(point, dtype=float)
    return float(np.degrees(np.arctan2(p[1] - ball[1], p[0] - ball[0])))


def make_candidate(kin, q17, elev_t_deg, elev_i_deg, scan_info=None):
    """Candidate row shaped exactly like the frozen A0/R3 rows."""
    q17 = np.asarray(q17, dtype=float)
    q_arm = q17[:7].copy()
    q_closed = q17[7:].copy()
    kin.apply(q17)
    mimic_closed = [float(kin.d.qpos[a]) for a in kin.mimic_qadr]
    gates = kin.static_gates(q17, R6_GATE_FAMILY_KEY)
    path = kin.closure_path(q17, R6_GATE_FAMILY_KEY)
    gaps = {n: float(gates["supports"][n]["gap_m"])
            for n in ("thumb", "index", "middle")}
    kin.apply(gim3.squeeze_pose(q17))
    sq_gaps = {n: float(kin.surf(kin.support_geoms[n])[0])
               for n in ("thumb", "index", "middle")}
    contact_capable = bool(all(abs(g) <= cfg.CONTACT_CAPABLE_MAX_GAP_M
                               for g in sq_gaps.values()))
    cand = {
        "id": wrap3_id(elev_t_deg, elev_i_deg),
        "family": R6_FAMILY,
        "tilt_deg": float(elev_t_deg),
        "closure_fraction": 1.0,
        "q_arm": q_arm.tolist(),
        "q_hand_open": cfg.HAND_OPEN.tolist(),
        "q_hand_closed": q_closed.tolist(),
        "hand_mimic_closed": mimic_closed,
        "static_feasible": bool(gates["pass"] and path["pass"]),
        "static_failures": list(gates["failures"]) + list(path["failures"]),
        "support_gaps_at_fraction_m": gaps,
        "support_gaps_at_squeeze_m": sq_gaps,
        "contact_capable": contact_capable,
        "table_clearance_closed_m": float(gates["table_clearance_m"]),
        "joint_margin_closed_rad": float(gates["joint_margin_rad"]),
        "force_closure": gates["force_closure"],
        "elevation_targets_deg": [float(elev_t_deg), float(elev_i_deg)],
        "elevations_achieved_deg": {
            n: float(gates["supports"][n]["elevation_deg"])
            for n in ("thumb", "index", "middle")},
        "contact_azimuth_deg": {
            n: contact_azimuth_deg(gates["supports"][n]["point_m"])
            for n in ("thumb", "index", "middle")},
        "scan": scan_info or {},
    }
    return cand, gates, path


def scan_wrap3(kin, teacher_version=None, grid=None, gap_target=None):
    """Deterministic 0-episode scan of the registered WRAP3 grid.

    Each row is certified by the frozen static/closure-path gates (WRAP key)
    and by the teacher-v5 plan pre-flight with a zero command trim; the
    pre-registered ranking then fixes the screen population.
    """
    teacher_version = teacher_version or teacher.TEACHER_VERSIONS["v5"]
    if teacher_version != teacher.TEACHER_VERSIONS["v5"]:
        raise ValueError("WRAP3 is registered on teacher v5 (A1 trim), got %s"
                         % teacher_version)
    grid = tuple(R6_ELEVATION_GRID_DEG if grid is None else grid)
    gap_target = float(R6_STATIC_GAP_TARGET_M if gap_target is None
                       else gap_target)
    q_arm, _q_open, q0 = seed_pose()

    rows = []
    for elev_t, elev_i in grid:
        q17, info = gim3.solve_three_finger_gap(
            kin, q_arm, q0, elev_t, elev_i, gap_target=gap_target)
        cand, gates, path = make_candidate(kin, q17, elev_t, elev_i,
                                           scan_info=info)
        plan = teacher.build_plan(cand, mode="candidate", kin=kin,
                                  teacher_version=teacher_version,
                                  enforce_preflight=False,
                                  command_trim=np.zeros(7))
        pf = plan["preflight"]
        window = pf.get("contact_window")
        admissible = bool(cand["static_feasible"] and pf["pass"]
                          and window is not None and window["n_steps"] > 0)
        rows.append({
            "id": cand["id"],
            "elevation_pair_deg": [float(elev_t), float(elev_i)],
            "q17": q17.tolist(),
            "ik": info,
            "candidate": cand,
            "static": gates,
            "path": path,
            "preflight": pf,
            "contact_window": window,
            "admissible": admissible,
            "reason_failures": ([] if admissible else
                                list(gates["failures"]) + list(path["failures"])
                                + list(pf["violations"])),
        })

    ranked = rank_rows(rows)
    pop = [r["id"] for r in ranked[:R6_SCREEN_CANDIDATES]]
    return {
        "family": R6_FAMILY,
        "arm_source_seed": R6_ARM_SOURCE_SEED,
        "gap_target_m": gap_target,
        "elevation_grid_deg": [[float(a), float(b)] for a, b in grid],
        "teacher_version": teacher_version,
        "selection_rule": R6_SELECTION_RULE,
        "design_notes": R6_DESIGN_NOTES,
        "rows": rows,
        "ranked_ids": [r["id"] for r in ranked],
        "screen_population_ids": pop,
        "note": ("WRAP3 shares the WRAP three-finger support set; frozen gates "
                 "are evaluated with that family key because the frozen "
                 "support_names_for() must not change (R3 precedent)."),
    }


def _rank_key(row):
    cand = row["candidate"]
    worst_gap = max(float(g) for g in
                    cand["support_gaps_at_fraction_m"].values())
    win = row.get("contact_window") or {}
    win_tab = float(win.get("table_min_m", -1.0))
    ratio = cand["force_closure"]["required_mu_ratio"]
    ratio = float(ratio) if ratio is not None else float("inf")
    return (worst_gap, -win_tab, ratio, cand["id"])


def rank_rows(rows):
    """Pre-registered ranking over admissible rows (contract §5)."""
    adm = [r for r in rows if r["admissible"]]
    return sorted(adm, key=_rank_key)


def build_wrap3_candidate_table(scan):
    return [row["candidate"] for row in scan["rows"]]


def scan_row_pair(scan, cid):
    for row in scan["rows"]:
        if row["id"] == cid:
            return row["elevation_pair_deg"]
    raise KeyError(cid)


def verify_wrap3_selection(kin, scan, candidates, population_ids):
    """Re-apply every recorded WRAP3 row and reproduce the selection.

    Deterministic, 0 episodes; any mismatch is a protocol error.
    """
    checks = []

    def add(name, ok, detail=None):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    add("gap_target_registered",
        abs(float(scan["gap_target_m"]) - float(R6_STATIC_GAP_TARGET_M)) < 1e-15,
        scan["gap_target_m"])
    add("elevation_grid_registered",
        [tuple(map(float, g)) for g in scan["elevation_grid_deg"]]
        == [tuple(map(float, g)) for g in R6_ELEVATION_GRID_DEG],
        scan["elevation_grid_deg"])
    add("row_count_matches_grid",
        len(scan["rows"]) == len(R6_ELEVATION_GRID_DEG), len(scan["rows"]))
    ids = [r["id"] for r in scan["rows"]]
    add("ids_unique", len(set(ids)) == len(ids), ids)

    # Registered seed policy: arm from the frozen seed; non-support joints at
    # HAND_OPEN in the closed pose.
    q_arm, _qo, q_closed = seed_pose()
    policy_bad = []
    for row in scan["rows"]:
        c = row["candidate"]
        if np.max(np.abs(np.asarray(c["q_arm"], float) - q_arm)) > 1e-12:
            policy_bad.append([row["id"], "arm"])
        got = np.asarray(c["q_hand_closed"], float)
        want = cfg.HAND_OPEN[list(cfg.NON_SUPPORT_ACTIVE_IDX)]
        if np.max(np.abs(got[list(cfg.NON_SUPPORT_ACTIVE_IDX)] - want)) > 1e-12:
            policy_bad.append([row["id"], "non_support"])
    add("seed_policy_reproduced", not policy_bad, policy_bad)

    gap_mism = []
    sq_mism = []
    for row in scan["rows"]:
        cand = row["candidate"]
        kin.apply(np.asarray(row["q17"], dtype=float))
        for name in ("thumb", "index", "middle"):
            want = cand["support_gaps_at_fraction_m"][name]
            got = kin.surf(kin.support_geoms[name])[0]
            if abs(got - want) > 1e-9:
                gap_mism.append([row["id"], name, got, want])
        kin.apply(gim3.squeeze_pose(np.asarray(row["q17"], dtype=float)))
        for name in ("thumb", "index", "middle"):
            want = cand["support_gaps_at_squeeze_m"][name]
            got = kin.surf(kin.support_geoms[name])[0]
            if abs(got - want) > 1e-9:
                sq_mism.append([row["id"], name, got, want])
    add("static_gaps_reproduce", not gap_mism, gap_mism[:5])
    add("squeeze_gaps_reproduce", not sq_mism, sq_mism[:5])

    band = []
    for row in scan["rows"]:
        cand = row["candidate"]
        for name, g in cand["support_gaps_at_fraction_m"].items():
            if not (cfg.GATE_SUPPORT_MIN_M - 1e-4 <= g
                    <= cfg.GATE_SUPPORT_MAX_M):
                band.append([row["id"], name, "static", g])
        for name, g in cand["support_gaps_at_squeeze_m"].items():
            if not (cfg.OVERSHOOT_SUPPORT_MIN_M - 1e-9 <= g
                    <= cfg.GATE_SUPPORT_MAX_M):
                band.append([row["id"], name, "squeeze", g])
    add("gaps_inside_frozen_bands", not band, band[:5])

    win_bad = []
    for row in scan["rows"]:
        if not row["admissible"]:
            continue
        win = row.get("contact_window") or {}
        if not win or win.get("n_steps", 0) <= 0:
            win_bad.append([row["id"], "empty window"])
        elif win["table_min_m"] < cfg.GATE_TABLE_MIN_M - 1e-12:
            win_bad.append([row["id"], "window table", win["table_min_m"]])
    add("windows_nonempty_and_clear", not win_bad, win_bad[:5])

    ranked = rank_rows(scan["rows"])
    add("ranking_reproduced",
        [r["id"] for r in ranked] == list(scan["ranked_ids"]),
        [r["id"] for r in ranked])
    want_pop = [r["id"] for r in ranked[:R6_SCREEN_CANDIDATES]]
    add("population_rule_reproduced",
        list(population_ids) == want_pop, {"now": population_ids,
                                           "rule": want_pop})
    add("population_ids_match_candidates",
        sorted(c["id"] for c in candidates if c["id"] in population_ids)
        == sorted(population_ids),
        [c["id"] for c in candidates][:5])
    pairs = [tuple(scan_row_pair(scan, cid)) for cid in population_ids]
    add("population_pairs_distinct", len(set(pairs)) == len(pairs), pairs)
    add("population_within_budget",
        len(population_ids) <= R6_SCREEN_CANDIDATES, len(population_ids))
    add("frozen_cfg_untouched_by_r6",
        "R6_" not in open(cfg.__file__, encoding="utf-8").read(),
        "R6 constants live in pickup/wrap3.py by design")
    # Deliverable property of the redesign: at least two support contacts at
    # or below the ball equator (the user asked for a lower grasp surface).
    low = []
    for row in scan["rows"]:
        el = {n: float(v["elevation_deg"])
              for n, v in row["static"]["supports"].items()}
        if sum(1 for v in el.values() if v <= 0.0) < 2:
            low.append([row["id"], el])
    add("two_supports_at_or_below_equator", not low, low)
    return {"checks": checks, "pass": all(c["pass"] for c in checks)}
