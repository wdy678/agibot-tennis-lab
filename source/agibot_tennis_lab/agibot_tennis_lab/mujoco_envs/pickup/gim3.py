"""R3 (contract §15): three-finger top-cap (GIM3) angle re-search.

The user asked (§14.13 → §15) to keep the fingers off the table and re-search
the *three-finger angles* so the hand closes onto the ball and lifts it.  The
frozen gates do not move: this module only proposes a different hand pose for
the same frozen ``PickupKinematics`` gates to judge.

Design (registered in contract §15.3, before any scan ran):

* the arm is frozen at the ``GIM-T30-C100`` pose (``R3_ARM_SOURCE_CANDIDATE``),
  so the ball-in-palm anchor and every planner/preflight constant keep their
  meaning; only the six support joints ``cfg.SUPPORT_ACTIVE_IDX`` are solved;
* all three static support gaps are driven to ``R3_STATIC_GAP_TARGET_M``
  (0.3 mm, inside the frozen ``[GATE_SUPPORT_MIN_M, GATE_SUPPORT_MAX_M]``
  band), so the frozen 5 % teacher squeeze lands at roughly -0.4/-1.6/-1.2 mm,
  i.e. just inside ``OVERSHOOT_SUPPORT_MIN_M = -2 mm`` -- the deepest *legal*
  squeeze the frozen thresholds allow;
* thumb/index elevation targets follow the grid ``R3_ELEVATION_GRID_DEG``;
  the middle finger only tracks the gap target (its feasible elevation is
  structurally capped near 22 deg), the thumb roll is soft-pinned to its
  frozen value;
* admissibility is decided *only* by the frozen ``static_gates`` /
  ``closure_path`` (including the overshoot sample) plus the teacher v3
  plan pre-flight (including the §15.5 contact-window rule).  The penalty
  terms here merely guide the solver.

Location note (§15.3): none of the A0 v3 frozen files may change for R3, so
this module is a *new* non-frozen file; its SHA256 is recorded in the A0 v4
``frozen_setup.json`` (``r3_candidate_parameterization.solver_module``) and in
every R3 run manifest.  ``support_names_for`` is frozen, so the GIM3 rows are
judged with the equivalent ``GIM`` key (same thumb/index/middle support set).
"""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.optimize import least_squares

from ..tasks import left_hand_pickup_cfg as cfg
from . import teacher
from .grasp_candidates import PickupKinematics, tilt_tag  # noqa: F401

R3_FAMILY = "GIM3"
R3_ARM_SOURCE_CANDIDATE = "GIM-T30-C100"
R3_STATIC_GAP_TARGET_M = 3e-4
R3_ELEVATION_GRID_DEG = ((30.0, 30.0), (35.0, 30.0), (40.0, 30.0),
                         (30.0, 35.0), (35.0, 35.0))
R3_THUMB_ROLL_PIN_WEIGHT = 200.0
R3_MARGIN_TARGET_RAD = 0.03
R3_SCREEN_CANDIDATES = 2
R3_BUDGET_EPISODES = 6

# GIM3 shares the GIM three-finger support set; support_names_for() is frozen
# and must keep raising on unknown families, so the gates are keyed "GIM".
GATE_FAMILY_KEY = "GIM"

R3_SELECTION_RULE = (
    "admissible = frozen static gates AND frozen closure path (incl. overshoot) "
    "AND teacher plan pre-flight (incl. contact window: non-empty, window table "
    "clearance >= GATE_TABLE_MIN_M); rank by worst static support gap ascending "
    "(deepest first), then contact-window min table clearance descending, then "
    "force_closure.required_mu_ratio ascending, then id; take the first %d rows "
    "with distinct elevation pairs." % R3_SCREEN_CANDIDATES)


def gim3_id(elev_t_deg, elev_i_deg):
    return "%s-E%dx%d-C100" % (R3_FAMILY, int(round(elev_t_deg)),
                               int(round(elev_i_deg)))


def solver_module_record():
    path = __file__
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return {"path": str(path), "sha256": sha,
            "note": "non-frozen R3 solver; hash recorded here and in every "
                    "run manifest (contract §15.3)"}


def solve_three_finger_gap(kin, q_arm, q0_closed, elev_t_deg, elev_i_deg,
                           gap_target=None):
    """Solve the six support joints so all three fingers sit ``gap_target``
    from the resting ball surface at the requested thumb/index elevations.

    Everything else (non-support joints, arm) stays at ``q0_closed`` / ``q_arm``.
    Returns ``(q17, info)``; the pose is *not* certified here -- the caller must
    apply the frozen gates.
    """
    gap_target = float(R3_STATIC_GAP_TARGET_M if gap_target is None
                       else gap_target)
    q_arm = np.asarray(q_arm, dtype=float)
    q0 = np.asarray(q0_closed, dtype=float)
    sup = list(cfg.SUPPORT_ACTIVE_IDX)
    r = kin.ball_radius
    ball = cfg.BALL_NOMINAL
    roll0 = float(q0[sup[0]])
    lo = kin.jrange[7:, 0] + 1e-3
    hi = kin.jrange[7:, 1] - 1e-3
    h_t = (r + gap_target) * np.sin(np.deg2rad(float(elev_t_deg)))
    h_i = (r + gap_target) * np.sin(np.deg2rad(float(elev_i_deg)))

    def residual(x):
        q = q0.copy()
        q[sup] = x
        kin.apply(np.concatenate([q_arm, q]))
        res = [R3_THUMB_ROLL_PIN_WEIGHT * (x[0] - roll0)]
        for name, h_tgt in (("thumb", h_t), ("index", h_i)):
            gap, point, _u = kin.surf(kin.support_geoms[name])
            res.append(200.0 * (gap - gap_target))
            res.append(100.0 * ((point[2] - ball[2]) - h_tgt))
        gap_m, _pm, _um = kin.surf(kin.support_geoms["middle"])
        res.append(200.0 * (gap_m - gap_target))
        Wi = kin.verts(kin.support_geoms["index"])
        Wm = kin.verts(kin.support_geoms["middle"])
        gim = float(np.linalg.norm(Wm[:, None, :] - Wi[None, :, :],
                                   axis=2).min())
        res.append(50.0 * max(0.0, cfg.MIDDLE_SELF_GAP_MIN_M - gim))
        x0, x1, y0, y1 = cfg.TABLE_FOOTPRINT
        tp = 0.0
        for gid in kin.hand_geoms:
            W = kin.verts(gid)
            inside = ((W[:, 0] >= x0) & (W[:, 0] <= x1)
                      & (W[:, 1] >= y0) & (W[:, 1] <= y1))
            if inside.any():
                tp = max(tp, (cfg.TABLE_TOP_Z + cfg.GATE_TABLE_MIN_M)
                         - float(W[inside, 2].min()))
        res.append(50.0 * max(0.0, tp))
        m = np.minimum(x - lo[sup], hi[sup] - x)
        res.append(20.0 * np.maximum(0.0, R3_MARGIN_TARGET_RAD - m).sum())
        return np.concatenate([np.atleast_1d(a) for a in res])

    sol = least_squares(residual, np.clip(q0[sup], lo[sup], hi[sup]),
                        bounds=(lo[sup], hi[sup]), max_nfev=600,
                        xtol=1e-12, ftol=1e-12)
    q_new = q0.copy()
    q_new[sup] = sol.x
    return np.concatenate([q_arm, q_new]), {
        "gap_target_m": gap_target,
        "elevation_targets_deg": [float(elev_t_deg), float(elev_i_deg)],
        "residual_norm": float(np.linalg.norm(sol.fun)),
        "nfev": int(sol.nfev),
        "thumb_roll_pin_weight": float(R3_THUMB_ROLL_PIN_WEIGHT),
    }


def squeeze_pose(q17):
    """Support joints at the frozen teacher overshoot beyond the closed pose."""
    q17 = np.asarray(q17, dtype=float)
    sup = list(cfg.SUPPORT_ACTIVE_IDX)
    q_sq = q17[7:].copy()
    q_sq[sup] = (cfg.HAND_OPEN[sup]
                 + cfg.OVERSHOOT_FACTOR * (q17[7:][sup] - cfg.HAND_OPEN[sup]))
    return np.concatenate([q17[:7], q_sq])


def make_candidate(kin, q17, elev_t_deg, elev_i_deg, scan_info=None):
    """Candidate row shaped like the frozen A0 rows (same field names)."""
    q17 = np.asarray(q17, dtype=float)
    q_arm = q17[:7].copy()
    q_closed = q17[7:].copy()
    kin.apply(q17)
    mimic_closed = [float(kin.d.qpos[a]) for a in kin.mimic_qadr]
    gates = kin.static_gates(q17, GATE_FAMILY_KEY)
    path = kin.closure_path(q17, GATE_FAMILY_KEY)
    gaps = {n: float(gates["supports"][n]["gap_m"])
            for n in ("thumb", "index", "middle")}
    kin.apply(squeeze_pose(q17))
    sq_gaps = {n: float(kin.surf(kin.support_geoms[n])[0])
               for n in ("thumb", "index", "middle")}
    contact_capable = bool(all(abs(g) <= cfg.CONTACT_CAPABLE_MAX_GAP_M
                               for g in sq_gaps.values()))
    cand = {
        "id": gim3_id(elev_t_deg, elev_i_deg),
        "family": R3_FAMILY,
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
        "scan": scan_info or {},
    }
    return cand, gates, path


def scan_gim3(kin, base_candidate, teacher_version=None, grid=None,
              gap_target=None):
    """Deterministic 0-episode scan of the registered elevation grid.

    ``base_candidate`` is the frozen ``GIM-T30-C100`` row (arm source and IK
    warm start).  Each row is certified by the frozen static/path gates and by
    the teacher plan pre-flight (which includes the §15.5 contact-window rule);
    the pre-registered ranking then fixes the screen population.
    """
    teacher_version = teacher_version or teacher.TEACHER_VERSION
    grid = tuple(R3_ELEVATION_GRID_DEG if grid is None else grid)
    q_arm = np.asarray(base_candidate["q_arm"], dtype=float)
    q0 = np.asarray(base_candidate["q_hand_closed"], dtype=float)

    rows = []
    for elev_t, elev_i in grid:
        q17, info = solve_three_finger_gap(
            kin, q_arm, q0, elev_t, elev_i, gap_target=gap_target)
        cand, gates, path = make_candidate(kin, q17, elev_t, elev_i,
                                           scan_info=info)
        plan = teacher.build_plan(cand, mode="candidate", kin=kin,
                                  teacher_version=teacher_version,
                                  enforce_preflight=False)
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
    pop = [r["id"] for r in ranked[:R3_SCREEN_CANDIDATES]]
    return {
        "family": R3_FAMILY,
        "arm_source_candidate": base_candidate["id"],
        "gap_target_m": float(R3_STATIC_GAP_TARGET_M if gap_target is None
                              else gap_target),
        "elevation_grid_deg": [[float(a), float(b)] for a, b in grid],
        "teacher_version": teacher_version,
        "selection_rule": R3_SELECTION_RULE,
        "rows": rows,
        "ranked_ids": [r["id"] for r in ranked],
        "screen_population_ids": pop,
        "note": ("GIM3 shares the GIM three-finger support set; frozen gates "
                 "are evaluated with that family key because the frozen "
                 "support_names_for() must not change (contract §15.3)."),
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
    """Pre-registered ranking over admissible rows (contract §15.6)."""
    adm = [r for r in rows if r["admissible"]]
    return sorted(adm, key=_rank_key)


def build_gim3_candidate_table(scan):
    return [row["candidate"] for row in scan["rows"]]


def verify_r3_selection(kin, scan, candidates, population_ids):
    """Re-apply every recorded GIM3 row and reproduce the selection.

    Deterministic, 0 episodes; any mismatch is a protocol error.
    """
    checks = []

    def add(name, ok, detail=None):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    add("gap_target_registered",
        abs(float(scan["gap_target_m"]) - float(R3_STATIC_GAP_TARGET_M)) < 1e-15,
        scan["gap_target_m"])
    add("elevation_grid_registered",
        [tuple(map(float, g)) for g in scan["elevation_grid_deg"]]
        == [tuple(map(float, g)) for g in R3_ELEVATION_GRID_DEG],
        scan["elevation_grid_deg"])
    add("row_count_matches_grid",
        len(scan["rows"]) == len(R3_ELEVATION_GRID_DEG), len(scan["rows"]))
    ids = [r["id"] for r in scan["rows"]]
    add("ids_unique", len(set(ids)) == len(ids), ids)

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
        kin.apply(squeeze_pose(np.asarray(row["q17"], dtype=float)))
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
    want_pop = [r["id"] for r in ranked[:R3_SCREEN_CANDIDATES]]
    add("population_rule_reproduced",
        list(population_ids) == want_pop, {"now": population_ids,
                                           "rule": want_pop})
    # Existence only: the population is stored in *rank* order while the
    # candidate table is in grid order, so order equality is certified by
    # ``ranking_reproduced`` / ``population_rule_reproduced`` instead.
    add("population_ids_match_candidates",
        sorted(c["id"] for c in candidates if c["id"] in population_ids)
        == sorted(population_ids),
        [c["id"] for c in candidates][:5])
    pairs = [tuple(scan_row_pair(scan, cid)) for cid in population_ids]
    add("population_pairs_distinct", len(set(pairs)) == len(pairs), pairs)
    add("population_within_budget",
        len(population_ids) <= R3_SCREEN_CANDIDATES, len(population_ids))
    add("frozen_cfg_untouched_by_r3",
        "R3_" not in open(cfg.__file__, encoding="utf-8").read(),
        "R3 constants live in pickup/gim3.py by design")
    return {"checks": checks, "pass": all(c["pass"] for c in checks)}


def scan_row_pair(scan, cid):
    for row in scan["rows"]:
        if row["id"] == cid:
            return row["elevation_pair_deg"]
    raise KeyError(cid)


def verify_wrap_additivity(wrap_scan, wrap_cands, wrap_pop, previous):
    """R3 additivity: the frozen WRAP scan path must reproduce A0 v3 exactly."""
    checks = []

    def add(name, ok, detail=None):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    def rnd(x, nd=9):
        return round(float(x), nd)

    mism = []
    prev_rows = previous["wrap_tilt_scan"]["rows"]
    if len(prev_rows) != len(wrap_scan["rows"]):
        add("wrap_rows_count_identical", False,
            [len(prev_rows), len(wrap_scan["rows"])])
    else:
        for new, old in zip(wrap_scan["rows"], prev_rows):
            st_n, st_o = new["static"], old["static"]
            if (new["tilt_deg"] != old["tilt_deg"]
                    or bool(new["admissible"]) != bool(old["admissible"])
                    or new["solution_source"] != old["solution_source"]
                    or rnd(st_n["table_clearance_m"])
                    != rnd(st_o["table_clearance_m"])
                    or rnd(st_n["other_ball_min_m"])
                    != rnd(st_o["other_ball_min_m"])
                    or {k: rnd(v["gap_m"]) for k, v in st_n["supports"].items()}
                    != {k: rnd(v["gap_m"]) for k, v in st_o["supports"].items()}
                    or sorted(new["path"]["failures"])
                    != sorted(old["path"]["failures"])):
                mism.append(new["tilt_deg"])
        add("wrap_rows_bit_identical", not mism, mism)
    add("wrap_selected_tilts_identical",
        [float(t) for t in wrap_scan["selected_tilts_deg"]]
        == [float(t) for t in previous["wrap_tilt_scan"]["selected_tilts_deg"]],
        wrap_scan["selected_tilts_deg"])

    prev_c = {c["id"]: c for c in previous["wrap_candidate_table"]}
    c_mism = []
    for c in wrap_cands:
        o = prev_c.get(c["id"])
        if o is None:
            c_mism.append([c["id"], "missing in A0 v3"])
            continue
        if (bool(c["static_feasible"]) != bool(o["static_feasible"])
                or bool(c["contact_capable"]) != bool(o["contact_capable"])
                or {k: rnd(v) for k, v in
                    c["support_gaps_at_squeeze_m"].items()}
                != {k: rnd(v) for k, v in
                    o["support_gaps_at_squeeze_m"].items()}
                or [rnd(x) for x in c["q_hand_closed"]]
                != [rnd(x) for x in o["q_hand_closed"]]
                or [rnd(x) for x in c["q_arm"]] != [rnd(x) for x in o["q_arm"]]):
            c_mism.append(c["id"])
    add("wrap_candidates_bit_identical",
        not c_mism and len(wrap_cands) == len(prev_c), c_mism[:5])
    prev_pop_ids = list(previous.get("wrap_screen_population", {}).get(
        "ids", []))
    add("wrap_population_identical",
        [c["id"] for c in wrap_pop] == prev_pop_ids,
        [c["id"] for c in wrap_pop])
    return {"checks": checks, "pass": all(c["pass"] for c in checks)}
