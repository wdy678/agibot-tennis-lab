"""R10 (contract EXP-20261203-PICKUP-007): middle-contact three-finger (WRAP3B).

R9 hit static branch C: in every preload-scan row the middle finger never
contacted at hold end, the index finger (the only other below-equator-reachable
support) sits *above* the equator (+20.1 deg achieved) and geometrically
unloads under an upward lift, and the thumb was the only continuous contact.
The R6 frozen rows show why: ``support_gaps_at_fraction_m`` has middle at
+0.300 mm -- a designed positive gap, i.e. the middle pad was never part of
the contact set.

This module keeps every frozen gate, threshold, criterion, physical asset,
the frozen arm seed and the teacher-v9 timing untouched; the *only* change is
that the middle finger's single active joint (``L_middle_pip_joint``) is
deterministically driven into contact on top of the unchanged thumb/index
solution:

* the 7 arm joints are the frozen ``WRAPSEED-T05-DEEPEST`` pose and the
  thumb/index/middle support joints come from the frozen deterministic solver
  ``gim3.solve_three_finger_gap`` (same registered elevation grid
  ``R10_ELEVATION_GRID_DEG``, gap target 0.3 mm, thumb-roll pin, bounds);
* the middle pip is then engaged with the *registered dense deterministic
  scan* (window ``[pip0 - 0.03, pip0 + 0.03]`` rad, 201 points, step
  3e-4 rad; ``pip0`` is the frozen-solver value).  The scan is required
  because the gate gap is a vertex-min measure that varies jaggedly with
  the joint (2026-12-03 design probe), so a local solver could jump past
  the contact window.  Selection: among scan points inside the frozen
  support band, minimise ``|gap_middle(pip) - gap_index(fraction)|``
  (same interference level as the index pad), tie-break
  ``|pip - pip0|``, then pip; the selected pose is admitted only if it
  also passes the frozen ``static_gates`` / ``closure_path`` and the
  teacher-v9 plan pre-flight with a zero command trim (all three
  registered preload targets g*, steps 0-234 identical across them);
* admissibility therefore requires: selected pip inside the frozen band
  ``[GATE_SUPPORT_MIN_M - 1e-4, GATE_SUPPORT_MAX_M]``, ``|gap_M - gap_I|
  <= R10_CONTACT_TOL_M`` (0.02 mm), static gates pass, closure path pass,
  teacher-v9 zero-trim preflight pass and a non-empty contact window.

``teacher.py`` must not change (contract §10), and its contact-window rule
looks the support set up by ``plan["family"]``; WRAP3B shares the frozen WRAP
support set, so plans are built from a plain-data ``WRAP`` view of the row
(``plan_candidate``) -- the same family-key convention R3/R6 use for the
frozen gates.  No byte of teacher.py changes.

Non-frozen module; its SHA256 is recorded in the R10 ``frozen_setup.json``
and in every R10 run manifest.
"""

from __future__ import annotations

import hashlib

import numpy as np

from ..tasks import left_hand_pickup_cfg as cfg
from . import gim3, teacher, wrap3
from .grasp_candidates import PickupKinematics  # noqa: F401  (re-exported)

R10_FAMILY = "WRAP3B"
R10_ARM_SOURCE_SEED = wrap3.R6_ARM_SOURCE_SEED          # byte-identical seed
R10_STATIC_GAP_TARGET_M = 3e-4                          # same as R6/R3
R10_ELEVATION_GRID_DEG = tuple(tuple(g) for g in wrap3.R6_ELEVATION_GRID_DEG)
R10_GATE_FAMILY_KEY = "WRAP"       # frozen gates; support_names_for() frozen
R10_MIDDLE_PIP_WINDOW_RAD = 0.03   # registered scan half-width around pip0
R10_MIDDLE_PIP_POINTS = 201
R10_MIDDLE_PIP_STEP_RAD = (2.0 * R10_MIDDLE_PIP_WINDOW_RAD
                           / (R10_MIDDLE_PIP_POINTS - 1))          # ~3e-4
R10_CONTACT_TOL_M = 2.0e-5         # middle vs index gap tolerance (0.02 mm)
R10_PRELOAD_ANCHOR_STEP = 234      # steps 0-234 are g*-independent (R9)
R10_SCREEN_CANDIDATES = 2
R10_BUDGET_EPISODES = 6

MIDDLE_PIP_HAND_IDX = cfg.SUPPORT_ACTIVE_IDX[
    cfg.SUPPORT_HAND_JOINTS.index("L_middle_pip_joint")]
MIDDLE_PIP_Q17_IDX = 7 + MIDDLE_PIP_HAND_IDX

R10_SELECTION_RULE = (
    "row admissible = selected middle-pip pose passes the frozen static gates "
    "and closure path (WRAP key, incl. overshoot), the teacher-v9 plan "
    "pre-flight with zero trim for every registered preload target (steps "
    "0-234 identical), the contact window is non-empty with window table "
    "clearance >= GATE_TABLE_MIN_M, the selected pip gap is inside the frozen "
    "support band and |gap_middle - gap_index| <= %g mm; rank admissible rows "
    "by worst static support gap ascending (deepest first), then contact-"
    "window min table clearance descending, then force_closure."
    "required_mu_ratio ascending, then id; take the first %d rows with "
    "distinct elevation pairs." % (R10_CONTACT_TOL_M * 1e3, R10_SCREEN_CANDIDATES))


def solver_module_record():
    path = __file__
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return {"path": str(path), "sha256": sha,
            "note": "non-frozen R10 solver; hash recorded in the R10 "
                    "frozen_setup.json and in every run manifest "
                    "(contract EXP-20261203-PICKUP-007 §6)"}


def plan_candidate(candidate):
    """Plain-data ``WRAP`` view of a WRAP3B row for ``teacher.build_plan``.

    ``teacher.py`` must not change (contract §10) and its contact-window rule
    looks the support set up by ``plan["family"]``; WRAP3B shares the frozen
    WRAP support set, so plans record the frozen gate family key.  Rows of
    any other family pass through untouched (v7/v8/v9 regression).
    """
    if candidate.get("family") == R10_FAMILY:
        return dict(candidate, family=R10_GATE_FAMILY_KEY)
    return candidate


def middle_pip_window(pip0):
    """Registered dense scan grid around the frozen-solver pip value."""
    pip0 = float(pip0)
    return np.linspace(pip0 - R10_MIDDLE_PIP_WINDOW_RAD,
                       pip0 + R10_MIDDLE_PIP_WINDOW_RAD,
                       R10_MIDDLE_PIP_POINTS)


def scan_middle_pip(kin, q17_solved):
    """Deterministic dense middle-pip scan at the solved fraction pose.

    Returns the full 201-point gap curve (gate口径 vertex-min gap of the
    middle pad), the index gap at the same pose, and the registered
    selection among points inside the frozen support band.  0 episodes.
    """
    q17 = np.asarray(q17_solved, dtype=float)
    pip0 = float(q17[MIDDLE_PIP_Q17_IDX])
    kin.apply(q17)
    gap_i = float(kin.surf(kin.support_geoms["index"])[0])
    lo_b = float(kin.jrange[MIDDLE_PIP_Q17_IDX, 0])
    hi_b = float(kin.jrange[MIDDLE_PIP_Q17_IDX, 1])
    band_lo = float(cfg.GATE_SUPPORT_MIN_M) - 1e-4
    band_hi = float(cfg.GATE_SUPPORT_MAX_M)
    curve = []
    for pip in middle_pip_window(pip0):
        p = float(pip)
        valid = bool(lo_b - 1e-12 <= p <= hi_b + 1e-12)
        gap_m = None
        if valid:
            q = q17.copy()
            q[MIDDLE_PIP_Q17_IDX] = p
            kin.apply(q)
            gap_m = float(kin.surf(kin.support_geoms["middle"])[0])
        curve.append([p, gap_m])
    valid_pts = [c for c in curve if c[1] is not None]
    in_band = [c for c in valid_pts if band_lo <= c[1] <= band_hi]

    def _key(c):
        return (abs(c[1] - gap_i), abs(c[0] - pip0), c[0])

    argmin = min(valid_pts, key=_key) if valid_pts else None
    selected = min(in_band, key=_key) if in_band else None
    return {
        "pip0_rad": pip0,
        "window_rad": [pip0 - R10_MIDDLE_PIP_WINDOW_RAD,
                       pip0 + R10_MIDDLE_PIP_WINDOW_RAD],
        "points": R10_MIDDLE_PIP_POINTS,
        "step_rad": R10_MIDDLE_PIP_STEP_RAD,
        "joint_bounds_rad": [lo_b, hi_b],
        "band_m": [band_lo, band_hi],
        "gap_index_at_fraction_m": gap_i,
        "objective": "argmin |gap_middle(pip) - gap_index(fraction)| within "
                     "the frozen band; tie argmin |pip - pip0|, then pip",
        "argmin_pip_rad": (None if argmin is None else argmin[0]),
        "argmin_gap_m": (None if argmin is None else argmin[1]),
        "argmin_selected": bool(
            argmin is not None and selected is not None
            and argmin[0] == selected[0] and argmin[1] == selected[1]),
        "n_points_in_band": len(in_band),
        "selected_pip_rad": (None if selected is None else selected[0]),
        "selected_gap_m": (None if selected is None else selected[1]),
        "selected_delta_vs_index_m": (
            None if selected is None else selected[1] - gap_i),
        "selected_within_tolerance": bool(
            selected is not None
            and abs(selected[1] - gap_i) <= R10_CONTACT_TOL_M),
        "tolerance_m": R10_CONTACT_TOL_M,
        "curve_pip_rad_gap_m": curve,
    }


def engage_middle_pip(kin, q17_solved):
    """Apply the selected pip to the solved pose (keeps pip0 if none passes)."""
    scan = scan_middle_pip(kin, q17_solved)
    q17 = np.asarray(q17_solved, dtype=float).copy()
    if scan["selected_pip_rad"] is not None:
        q17[MIDDLE_PIP_Q17_IDX] = scan["selected_pip_rad"]
    return {"q17": q17, "scan": scan}


def make_candidate(kin, q17, elev_t_deg, elev_i_deg, scan_info=None):
    """Candidate row shaped exactly like the frozen A0/R3/R6 rows."""
    cand, gates, path = wrap3.make_candidate(
        kin, q17, elev_t_deg, elev_i_deg, scan_info=scan_info)
    cand["id"] = "%s-E%sx%s-C100" % (
        R10_FAMILY, wrap3.elev_tag(elev_t_deg), wrap3.elev_tag(elev_i_deg))
    cand["family"] = R10_FAMILY
    return cand, gates, path


def preflight_v9_all_targets(kin, pcand):
    """Teacher-v9 zero-trim plan preflight for every registered preload g*.

    R9 established that plan steps 0-234 are identical across the three
    registered targets; WRAP3B re-checks that additivity.  The preload
    segment (>= step 235) differs per g*, so the window *table clearance* is
    evaluated per target and every target's preflight/window must pass; the
    recorded ``contact_window`` is the worst (minimum table clearance)
    target window.  ``pcand`` must already carry the family view
    (``plan_candidate``).
    """
    targets = tuple(teacher.R9_PRELOAD_GAP_TARGETS_M)
    plans = {}
    for g in targets:
        plans[g] = teacher.build_plan(
            pcand, mode="candidate", kin=kin,
            teacher_version=teacher.TEACHER_VERSIONS["v9"],
            enforce_preflight=False, command_trim=np.zeros(7),
            preload_gap_m=float(g))
    anchor = plans[targets[0]]
    want = anchor["steps"][:R10_PRELOAD_ANCHOR_STEP + 1]
    steps_equal = all(p["steps"][:R10_PRELOAD_ANCHOR_STEP + 1] == want
                      for p in plans.values())
    wins = {"%.3e" % g: (plans[g]["preflight"].get("contact_window") or {})
            for g in targets}
    steps_consistent = all(
        (w.get("n_steps"), w.get("first_step"))
        == (wins["%.3e" % targets[0]].get("n_steps"),
            wins["%.3e" % targets[0]].get("first_step"))
        for w in wins.values())
    windows_ok = all(int(w.get("n_steps", 0)) > 0
                     and float(w.get("table_min_m", -1.0))
                     >= cfg.GATE_TABLE_MIN_M - 1e-12
                     for w in wins.values())
    per = {"%.3e" % g: bool(plans[g]["preflight"]["pass"]) for g in targets}
    ok = bool(steps_equal and all(per.values()) and windows_ok)
    worst = min(wins.values(), key=lambda w: float(w.get("table_min_m", -1.0)))
    return {
        "teacher_version": teacher.TEACHER_VERSIONS["v9"],
        "targets_m": [float(g) for g in targets],
        "per_target_pass": per,
        "steps_equal_to_step_234": bool(steps_equal),
        "window_steps_consistent": bool(steps_consistent),
        "windows_by_target": wins,
        "pass": ok,
        "contact_window": dict(worst),
    }


def scan_wrap3b(kin, teacher_version=None, grid=None, gap_target=None):
    """Deterministic 0-episode scan of the registered WRAP3B grid."""
    teacher_version = teacher_version or teacher.TEACHER_VERSIONS["v9"]
    if teacher_version != teacher.TEACHER_VERSIONS["v9"]:
        raise ValueError("WRAP3B is registered on teacher v9 (preload carry), "
                         "got %s" % teacher_version)
    grid = tuple(tuple(g) for g in
                 (R10_ELEVATION_GRID_DEG if grid is None else grid))
    gap_target = float(R10_STATIC_GAP_TARGET_M if gap_target is None
                       else gap_target)
    q_arm, _q_open, q0 = wrap3.seed_pose()

    rows = []
    for elev_t, elev_i in grid:
        q17_solved, ik_info = gim3.solve_three_finger_gap(
            kin, q_arm, q0, elev_t, elev_i, gap_target=gap_target)
        eng = engage_middle_pip(kin, q17_solved)
        scan = eng["scan"]
        cand, gates, path = make_candidate(
            kin, eng["q17"], elev_t, elev_i,
            scan_info={"gim3": ik_info, "middle_pip": scan})
        cand["middle_engagement"] = {
            "pip0_rad": scan["pip0_rad"],
            "window_rad": scan["window_rad"],
            "points": scan["points"],
            "step_rad": scan["step_rad"],
            "selected_pip_rad": scan["selected_pip_rad"],
            "selected_gap_m": scan["selected_gap_m"],
            "delta_vs_index_m": scan["selected_delta_vs_index_m"],
            "tolerance_m": R10_CONTACT_TOL_M,
            "within_tolerance": scan["selected_within_tolerance"],
        }
        pf = preflight_v9_all_targets(kin, plan_candidate(cand))
        window = pf["contact_window"]
        contact_ok = bool(scan["selected_within_tolerance"])
        admissible = bool(cand["static_feasible"] and contact_ok
                          and pf["pass"] and window is not None
                          and int(window.get("n_steps", 0)) > 0)
        failures = []
        if not cand["static_feasible"]:
            failures.extend(cand["static_failures"])
        if not contact_ok:
            failures.append(
                "middle_pip_contact: %s vs index %s mm (tol %.3f mm)"
                % (None if scan["selected_gap_m"] is None
                   else round(scan["selected_gap_m"] * 1e3, 3),
                   round(scan["gap_index_at_fraction_m"] * 1e3, 3),
                   R10_CONTACT_TOL_M * 1e3))
        for g, ok_g in pf["per_target_pass"].items():
            if not ok_g:
                failures.append("preflight_g%s" % g)
        if not pf["steps_equal_to_step_234"]:
            failures.append("preflight_steps_not_additive")
        if not all(int(w.get("n_steps", 0)) > 0
                   and float(w.get("table_min_m", -1.0))
                   >= cfg.GATE_TABLE_MIN_M - 1e-12
                   for w in pf["windows_by_target"].values()):
            failures.append("preflight_window_gate")
        if window is None or int(window.get("n_steps", 0)) <= 0:
            failures.append("empty_contact_window")
        rows.append({
            "id": cand["id"],
            "elevation_pair_deg": [float(elev_t), float(elev_i)],
            "q17_solved": q17_solved.tolist(),
            "q17": eng["q17"].tolist(),
            "ik": ik_info,
            "middle_engagement": dict(cand["middle_engagement"]),
            "candidate": cand,
            "static": gates,
            "path": path,
            "preflight": pf,
            "contact_window": window,
            "admissible": admissible,
            "reason_failures": ([] if admissible else failures),
        })

    ranked = rank_rows(rows)
    pop = [r["id"] for r in ranked[:R10_SCREEN_CANDIDATES]]
    return {
        "family": R10_FAMILY,
        "arm_source_seed": R10_ARM_SOURCE_SEED,
        "gap_target_m": gap_target,
        "elevation_grid_deg": [[float(a), float(b)] for a, b in grid],
        "middle_pip_rule": {
            "window_rad": R10_MIDDLE_PIP_WINDOW_RAD,
            "points": R10_MIDDLE_PIP_POINTS,
            "step_rad": R10_MIDDLE_PIP_STEP_RAD,
            "tolerance_m": R10_CONTACT_TOL_M,
            "joint": "L_middle_pip_joint",
            "objective": "argmin |gap_middle(pip) - gap_index(fraction)| "
                         "within the frozen support band; tie argmin "
                         "|pip - pip0|, then pip",
            "note": "the gate gap is a vertex-min measure that varies "
                    "jaggedly with pip (2026-12-03 probe); a dense "
                    "registered scan replaces any local solver",
        },
        "gate_family_key": R10_GATE_FAMILY_KEY,
        "teacher_version": teacher_version,
        "selection_rule": R10_SELECTION_RULE,
        "rows": rows,
        "ranked_ids": [r["id"] for r in ranked],
        "screen_population_ids": pop,
        "note": ("WRAP3B shares the WRAP three-finger support set; frozen "
                 "gates are evaluated with that family key and the teacher "
                 "plan is built from a plain-data WRAP view of the row "
                 "because support_names_for()/teacher.py must not change "
                 "(R3/R6 precedent, contract EXP-20261203-PICKUP-007 §5)."),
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


def build_wrap3b_candidate_table(scan):
    return [row["candidate"] for row in scan["rows"]]


def scan_row_pair(scan, cid):
    for row in scan["rows"]:
        if row["id"] == cid:
            return row["elevation_pair_deg"]
    raise KeyError(cid)


def verify_wrap3b_selection(kin, scan, candidates, population_ids):
    """Re-apply every recorded WRAP3B row and reproduce the selection.

    Deterministic, 0 episodes; any mismatch is a protocol error.
    """
    checks = []

    def add(name, ok, detail=None):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    add("family_registered", scan.get("family") == R10_FAMILY, scan.get("family"))
    add("gap_target_registered",
        abs(float(scan["gap_target_m"]) - float(R10_STATIC_GAP_TARGET_M))
        < 1e-15, scan["gap_target_m"])
    add("elevation_grid_registered",
        [tuple(map(float, g)) for g in scan["elevation_grid_deg"]]
        == [tuple(map(float, g)) for g in R10_ELEVATION_GRID_DEG],
        scan["elevation_grid_deg"])
    rule = scan.get("middle_pip_rule") or {}
    add("middle_pip_rule_registered",
        abs(float(rule.get("window_rad", -1)) - R10_MIDDLE_PIP_WINDOW_RAD)
        < 1e-15
        and int(rule.get("points", -1)) == R10_MIDDLE_PIP_POINTS
        and abs(float(rule.get("step_rad", -1)) - R10_MIDDLE_PIP_STEP_RAD)
        < 1e-18
        and abs(float(rule.get("tolerance_m", -1)) - R10_CONTACT_TOL_M)
        < 1e-18, rule)
    add("row_count_matches_grid",
        len(scan["rows"]) == len(R10_ELEVATION_GRID_DEG), len(scan["rows"]))
    ids = [r["id"] for r in scan["rows"]]
    add("ids_unique", len(set(ids)) == len(ids), ids)
    add("ids_registered_family",
        all(i.startswith(R10_FAMILY + "-") for i in ids), ids)

    # Registered seed policy: arm from the frozen seed; non-support joints at
    # HAND_OPEN in the closed pose.
    q_arm, _qo, _qclosed = wrap3.seed_pose()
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

    # The registered pip scan must reproduce from the recorded solved pose:
    # same curve length, same selected pip and gap.
    pip_bad = []
    for row in scan["rows"]:
        rec = row["middle_engagement"]
        again = scan_middle_pip(kin, np.asarray(row["q17_solved"], float))
        if (abs(again["pip0_rad"] - float(rec["pip0_rad"])) > 1e-12
                or len(again["curve_pip_rad_gap_m"])
                != R10_MIDDLE_PIP_POINTS):
            pip_bad.append([row["id"], "scan_shape"])
            continue
        for name, got, want in (
                ("pip", again["selected_pip_rad"], rec["selected_pip_rad"]),
                ("gap", again["selected_gap_m"], rec["selected_gap_m"])):
            if (got is None) != (want is None):
                pip_bad.append([row["id"], name, got, want])
            elif got is not None and abs(got - want) > 1e-12:
                pip_bad.append([row["id"], name, got, want])
    add("middle_pip_selection_reproduced", not pip_bad, pip_bad[:5])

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

    # The R10 deliverable property: every *admissible* row must have the
    # middle pad within the contact tolerance of the index pad's interference.
    contact_bad = []
    for row in scan["rows"]:
        if not row["admissible"]:
            continue
        rec = row["middle_engagement"]
        g_m = rec["selected_gap_m"]
        g_i = float(row["candidate"]
                    ["support_gaps_at_fraction_m"]["index"])
        if (g_m is None or not (cfg.GATE_SUPPORT_MIN_M - 1e-4
                                <= float(g_m) <= cfg.GATE_SUPPORT_MAX_M)
                or abs(float(g_m) - g_i) > R10_CONTACT_TOL_M):
            contact_bad.append([row["id"], g_m, g_i])
    add("middle_contact_tolerance_met", not contact_bad, contact_bad[:5])

    # Deliverable property of the redesign (same as R6): support contacts at
    # or below the ball equator -- thumb and middle.
    low = []
    for row in scan["rows"]:
        el = {n: float(v["elevation_deg"])
              for n, v in row["static"]["supports"].items()}
        if sum(1 for v in el.values() if v <= 0.0) < 2:
            low.append([row["id"], el])
    add("two_supports_at_or_below_equator", not low, low)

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

    pf_bad = []
    for row in scan["rows"]:
        pf = row.get("preflight") or {}
        if not pf.get("steps_equal_to_step_234"):
            pf_bad.append([row["id"], "additivity"])
        if not pf.get("window_steps_consistent"):
            pf_bad.append([row["id"], "window_steps"])
        wins = pf.get("windows_by_target") or {}
        if len(wins) != len(tuple(teacher.R9_PRELOAD_GAP_TARGETS_M)):
            pf_bad.append([row["id"], "window_targets_missing"])
        for g, w in wins.items():
            if int(w.get("n_steps", 0)) <= 0:
                pf_bad.append([row["id"], "window_empty_g%s" % g])
            elif float(w.get("table_min_m", -1.0)) \
                    < cfg.GATE_TABLE_MIN_M - 1e-12:
                pf_bad.append([row["id"], "window_table_g%s" % g])
        if row["admissible"] and not pf.get("pass"):
            pf_bad.append([row["id"], "admissible_but_preflight_fail"])
    add("preflight_recorded_and_additive", not pf_bad, pf_bad[:5])

    ranked = rank_rows(scan["rows"])
    add("ranking_reproduced",
        [r["id"] for r in ranked] == list(scan["ranked_ids"]),
        [r["id"] for r in ranked])
    want_pop = [r["id"] for r in ranked[:R10_SCREEN_CANDIDATES]]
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
        len(population_ids) <= R10_SCREEN_CANDIDATES, len(population_ids))
    add("frozen_cfg_untouched_by_r10",
        "R10_" not in open(cfg.__file__, encoding="utf-8").read(),
        "R10 constants live in pickup/wrap3b.py by design")
    view_bad = []
    for row in scan["rows"]:
        c = row["candidate"]
        if c.get("family") != R10_FAMILY:
            view_bad.append([row["id"], "candidate_family", c.get("family")])
        elif plan_candidate(c).get("family") != R10_GATE_FAMILY_KEY:
            view_bad.append([row["id"], "plan_view"])
    add("plan_family_view_registered", not view_bad, view_bad[:5])
    return {"checks": checks, "pass": all(c["pass"] for c in checks)}
