"""Success criteria for the left-hand tabletop pickup task (contract §7).

The criteria consume a *recorded control-step sequence* (dict of numpy arrays,
one entry per 50 Hz control step) and return a verdict plus the reason codes
that fired.  The same function is used for real rollout evaluation and for the
A0 synthetic negative samples, so the negative samples prove the criteria are
not vacuously true.

Record keys (all length N):
    time_s          (N,)      control-step timestamps
    phase           (N,)      teacher phase label (approach/contact/separation/
                              lift/hold) -- used only for the ordering audit
    ball_bottom_z   (N,)      ball centre z minus ball radius
    ball_table_contact (N,)   bool, toss_ball vs table contact this step
    ball_in_palm    (N, 3)    ball centre in the L_palm frame
    ball_palm_rel_pos (N, 3)  ball centre minus palm origin in world frame
    ball_palm_rel_vel (N, 3)  relative linear velocity, world frame
    thumb_support   (N,)      bool, thumb support-mesh vs ball contact
    opposing_support (N,)     bool, index or middle support-mesh vs ball
    forbidden_contact (N,)    bool, any forbidden pair in monitor config
    penetration_max (N,)      deepest forbidden geometric penetration (m)
    joint_limit_violation (N,) bool
    nan_state       (N,)      bool
"""

from __future__ import annotations

import numpy as np

from ..tasks import left_hand_pickup_cfg as cfg

REQUIRED_KEYS = (
    "time_s", "phase", "ball_bottom_z", "ball_table_contact", "ball_in_palm",
    "ball_palm_rel_pos", "ball_palm_rel_vel", "thumb_support",
    "opposing_support", "forbidden_contact", "penetration_max",
    "joint_limit_violation", "nan_state",
)

PHASES = ("approach", "contact", "separation", "lift", "hold")


def _as_record(record):
    rec = {}
    for key in REQUIRED_KEYS:
        if key not in record:
            raise ValueError("missing record key: %s" % key)
        rec[key] = np.asarray(record[key])
    n = len(rec["time_s"])
    for key in REQUIRED_KEYS:
        if len(rec[key]) != n:
            raise ValueError("record key %s has wrong length" % key)
    return rec


def evaluate_episode(record):
    """Evaluate one control-step record against the frozen success criteria."""
    if not isinstance(record, dict):
        return {"passed": False, "reasons": ["bad_record"], "events": {},
                "window": None, "metrics": {}}
    try:
        rec = _as_record(record)
    except ValueError:
        return {"passed": False, "reasons": ["bad_record"], "events": {},
                "window": None, "metrics": {}}

    n = len(rec["time_s"])
    dt = float(cfg.CONTROL_DT)
    table_z = cfg.TABLE_TOP_Z
    reasons = []

    if n == 0:
        return {"passed": False, "reasons": ["bad_record"], "events": {},
                "window": None, "metrics": {}}

    if bool(np.any(rec["nan_state"])):
        reasons.append("nan_state")
    if bool(np.any(rec["joint_limit_violation"])):
        reasons.append("joint_limit")
    if float(np.max(rec["penetration_max"])) > cfg.SUCCESS_MAX_PENETRATION_M:
        reasons.append("penetration_exceeds")
    if bool(np.any(rec["forbidden_contact"])):
        reasons.append("forbidden_contact")

    # Phase order audit (teacher labels): the rank of the label must never
    # regress along the record.  Skipping phases is allowed; an unknown label
    # is a record error.
    phase_order_ok = True
    rank = np.array([PHASES.index(p) if p in PHASES else -1 for p in rec["phase"]],
                    dtype=int)
    if np.any(rank < 0):
        phase_order_ok = False
        reasons.append("bad_phase_order")
    else:
        if np.any(np.diff(rank) < 0):
            phase_order_ok = False
            reasons.append("bad_phase_order")

    supports = rec["thumb_support"].astype(bool) & rec["opposing_support"].astype(bool)
    contact_idx = np.nonzero(supports)[0]
    contact_event = int(contact_idx[0]) if len(contact_idx) else None

    height = rec["ball_bottom_z"] - table_z
    separated = height >= 0.001
    no_tab = ~rec["ball_table_contact"].astype(bool)
    separation_candidates = [
        i for i in range(n)
        if separated[i] and no_tab[i]
        and (contact_event is None or i > contact_event)
    ]
    separation_event = separation_candidates[0] if separation_candidates else None

    lift_candidates = [i for i in range(n) if height[i] >= cfg.SUCCESS_LIFT_HEIGHT_M]
    lift_event = lift_candidates[0] if lift_candidates else None
    if separation_event is not None and lift_event is not None and lift_event <= separation_event:
        lift_event = next((i for i in lift_candidates if i > separation_event), None)

    events = {"contact": contact_event, "separation": separation_event,
              "lift": lift_event}
    if contact_event is None:
        reasons.append("no_contact_event")
    elif separation_event is None:
        reasons.append("no_separation_event")
    elif lift_event is None:
        reasons.append("no_lift_event")

    center = np.asarray(cfg.IN_HAND_CENTER_M, dtype=float)
    in_hand = np.linalg.norm(rec["ball_in_palm"] - center, axis=1) <= cfg.IN_HAND_RADIUS_M
    rel_vel = np.linalg.norm(rec["ball_palm_rel_vel"], axis=1)

    base = (
        (height >= cfg.SUCCESS_LIFT_HEIGHT_M)
        & no_tab
        & in_hand
        & (rel_vel <= cfg.SUCCESS_BALL_PALM_VEL_MPS)
        & supports
    )

    # The hold window must begin once lift is achieved: the reference
    # ball-palm offset is frozen at the first sample at/after the lift event
    # that also satisfies the base conditions.  Later starts are not allowed,
    # otherwise a ball that slips and re-settles could masquerade as held.
    window_start = None
    if lift_event is not None:
        eligible = np.nonzero(base[lift_event:])[0]
        if len(eligible):
            window_start = int(lift_event + eligible[0])

    best = {"duration_s": -1.0, "start_index": None, "end_index": None,
            "blockers": set()}
    if window_start is not None:
        i = window_start
        ref = rec["ball_palm_rel_pos"][i]
        j = i
        blockers = set()
        while j + 1 < n:
            k = j + 1
            if not base[k]:
                blockers.add("base_condition_lost")
                break
            if np.linalg.norm(rec["ball_palm_rel_pos"][k] - ref) > cfg.SUCCESS_BALL_PALM_DISP_M:
                blockers.add("slip_exceeds")
                break
            j = k
        best = {"duration_s": float((j - i) * dt), "start_index": i,
                "end_index": j, "blockers": blockers}

    # Diagnose why the best window is short, mapping base-condition failures
    # inside the lift region to reason codes.
    if best["duration_s"] < cfg.SUCCESS_HOLD_TIME_S:
        reasons.append("hold_too_short")
        lift_region = [i for i in range(n) if height[i] >= cfg.SUCCESS_LIFT_HEIGHT_M]
        if lift_region:
            if any(not supports[i] for i in lift_region):
                reasons.append("no_support_during_hold")
            if any(rec["ball_table_contact"][i] for i in lift_region):
                reasons.append("ball_table_contact_in_hold")
            if any(not in_hand[i] for i in lift_region):
                reasons.append("outside_in_hand_region")
            if any(rel_vel[i] > cfg.SUCCESS_BALL_PALM_VEL_MPS for i in lift_region):
                reasons.append("relative_velocity_exceeds")
        if "slip_exceeds" in best["blockers"]:
            reasons.append("slip_exceeds")
        if (best["start_index"] is not None
                and best["duration_s"] <= 0.0
                and "base_condition_lost" in best["blockers"]):
            reasons.append("hold_interrupted")

    passed = (not reasons) and best["duration_s"] >= cfg.SUCCESS_HOLD_TIME_S
    metrics = {
        "max_ball_bottom_z_m": float(np.max(rec["ball_bottom_z"])) if n else None,
        "max_lift_height_m": float(np.max(height)) if n else None,
        "max_hold_window_s": float(max(best["duration_s"], 0.0)),
        "n_steps": int(n),
        "phase_order_ok": bool(phase_order_ok),
    }
    window = None
    if best["start_index"] is not None:
        window = {
            "start_index": int(best["start_index"]),
            "end_index": int(best["end_index"]),
            "start_s": float(rec["time_s"][best["start_index"]]),
            "end_s": float(rec["time_s"][best["end_index"]]),
            "duration_s": float(best["duration_s"]),
        }
    return {"passed": bool(passed), "reasons": sorted(set(reasons)),
            "events": events, "window": window, "metrics": metrics}


# ── Synthetic samples (contract §8.1 item 6) ───────────────────────────────

def _blank(n):
    return {
        "time_s": np.arange(n) * cfg.CONTROL_DT,
        "phase": np.array(["approach"] * n, dtype=object),
        "ball_bottom_z": np.full(n, cfg.TABLE_TOP_Z),
        "ball_table_contact": np.ones(n, dtype=bool),
        "ball_in_palm": np.zeros((n, 3)),
        "ball_palm_rel_pos": np.zeros((n, 3)),
        "ball_palm_rel_vel": np.zeros((n, 3)),
        "thumb_support": np.zeros(n, dtype=bool),
        "opposing_support": np.zeros(n, dtype=bool),
        "forbidden_contact": np.zeros(n, dtype=bool),
        "penetration_max": np.zeros(n),
        "joint_limit_violation": np.zeros(n, dtype=bool),
        "nan_state": np.zeros(n, dtype=bool),
    }


def _positive_base(n_steps=90):
    rec = _blank(n_steps)
    contact = 20
    lift = 34
    rec["phase"][:contact] = "approach"
    rec["phase"][contact:lift] = "contact"
    rec["phase"][lift:] = "hold"
    rec["ball_table_contact"][:lift - 4] = True
    rec["ball_table_contact"][lift - 4:] = False
    rec["thumb_support"][contact:] = True
    rec["opposing_support"][contact:] = True
    # ball settles 60 mm above the table through the hold window
    z = np.full(n_steps, cfg.TABLE_TOP_Z)
    z[contact:lift - 4] = np.linspace(cfg.TABLE_TOP_Z, cfg.TABLE_TOP_Z + 0.061,
                                      lift - 4 - contact)
    z[lift - 4:] = cfg.TABLE_TOP_Z + 0.060
    rec["ball_bottom_z"] = z
    rec["ball_in_palm"][:] = np.asarray(cfg.IN_HAND_CENTER_M, dtype=float)[None, :]
    return rec


def synthetic_samples():
    """Named synthetic records with the reason each one must produce."""
    samples = []

    pos = _positive_base()
    samples.append({"name": "positive_hold", "expect_pass": True,
                    "expect_reasons": [], "record": pos,
                    "note": "hand-built valid hold; guards against always-false criteria"})

    rec = _positive_base()
    rec["ball_bottom_z"][:] = cfg.TABLE_TOP_Z
    rec["ball_table_contact"][:] = True
    rec["thumb_support"][:] = False
    rec["opposing_support"][:] = False
    samples.append({"name": "ball_resting_on_table", "expect_pass": False,
                    "expect_reasons": ["no_contact_event"], "record": rec,
                    "note": "ball never leaves the table"})

    rec = _positive_base()
    rec["thumb_support"][:] = False
    rec["opposing_support"][:] = False
    samples.append({"name": "ball_pushed_not_lifted", "expect_pass": False,
                    "expect_reasons": ["no_contact_event"], "record": rec,
                    "note": "ball height short of the lift threshold"})

    rec = _positive_base()
    rec["thumb_support"][:] = True
    rec["opposing_support"][:] = True
    rec["thumb_support"][45:] = False
    rec["opposing_support"][45:] = False
    samples.append({"name": "ball_lifted_no_support_contact", "expect_pass": False,
                    "expect_reasons": ["no_support_during_hold"], "record": rec,
                    "note": "lifted but the hold window has no finger support"})

    rec = _positive_base()
    rec["ball_table_contact"][50:] = True
    samples.append({"name": "ball_lifted_with_table_contact", "expect_pass": False,
                    "expect_reasons": ["ball_table_contact_in_hold"], "record": rec,
                    "note": "ball-table contact inside the would-be hold"})

    rec = _positive_base()
    for i in range(50, len(rec["time_s"])):
        rec["ball_palm_rel_pos"][i, 0] = 0.012
    samples.append({"name": "ball_slip_gt_1cm", "expect_pass": False,
                    "expect_reasons": ["slip_exceeds"], "record": rec,
                    "note": "ball-palm relative displacement 12 mm"})

    rec = _positive_base()
    rec["ball_palm_rel_vel"][40:, 1] = 0.08
    samples.append({"name": "relative_velocity_too_high", "expect_pass": False,
                    "expect_reasons": ["relative_velocity_exceeds"], "record": rec,
                    "note": "ball-palm relative speed 8 cm/s"})

    rec = _positive_base()
    rec["ball_bottom_z"][:] = cfg.TABLE_TOP_Z + 0.03
    rec["ball_table_contact"][:] = False
    samples.append({"name": "lift_too_low", "expect_pass": False,
                    "expect_reasons": ["no_lift_event"], "record": rec,
                    "note": "peak lift 3 cm < 5 cm"})

    rec = _positive_base()
    rec["ball_in_palm"][50:, 0] += 0.05
    samples.append({"name": "outside_in_hand_region", "expect_pass": False,
                    "expect_reasons": ["outside_in_hand_region"], "record": rec,
                    "note": "ball 5 cm from the in-hand centre"})

    rec = _positive_base()
    rec["forbidden_contact"][10] = True
    samples.append({"name": "forbidden_contact", "expect_pass": False,
                    "expect_reasons": ["forbidden_contact"], "record": rec,
                    "note": "wrist-table contact during approach"})

    rec = _positive_base()
    rec["penetration_max"][30] = 0.003
    samples.append({"name": "penetration_exceeds", "expect_pass": False,
                    "expect_reasons": ["penetration_exceeds"], "record": rec,
                    "note": "3 mm geometric penetration"})

    rec = _positive_base()
    rec["joint_limit_violation"][12] = True
    samples.append({"name": "joint_limit", "expect_pass": False,
                    "expect_reasons": ["joint_limit"], "record": rec,
                    "note": "joint exceeded its range"})

    rec = _positive_base()
    rec["nan_state"][40] = True
    samples.append({"name": "nan_state", "expect_pass": False,
                    "expect_reasons": ["nan_state"], "record": rec,
                    "note": "non-finite state"})

    rec = _positive_base()
    rec["phase"][60:] = "approach"
    samples.append({"name": "bad_phase_order", "expect_pass": False,
                    "expect_reasons": ["bad_phase_order"], "record": rec,
                    "note": "teacher phase labels regress"})

    # Control expectations C0 / C1 (dynamic replay happens in smoke only).
    rec = _positive_base()
    rec["thumb_support"][:] = False
    rec["opposing_support"][:] = False
    rec["ball_bottom_z"][:] = cfg.TABLE_TOP_Z
    rec["ball_table_contact"][:] = True
    samples.append({"name": "C0_open_hand", "expect_pass": False,
                    "expect_reasons": ["no_contact_event"], "record": rec,
                    "note": "open fingers on the same wrist path"})

    rec = _positive_base()
    rec["ball_bottom_z"][:] = cfg.TABLE_TOP_Z
    rec["ball_table_contact"][:] = True
    samples.append({"name": "C1_no_lift", "expect_pass": False,
                    "expect_reasons": ["no_separation_event"], "record": rec,
                    "note": "closure without wrist lift"})

    return samples


def run_synthetic_checks():
    results = []
    ok = True
    for sample in synthetic_samples():
        verdict = evaluate_episode(sample["record"])
        reasons_ok = all(r in verdict["reasons"] for r in sample["expect_reasons"])
        pass_ok = verdict["passed"] == sample["expect_pass"]
        sample_ok = bool(reasons_ok and pass_ok)
        ok = ok and sample_ok
        results.append({
            "name": sample["name"],
            "note": sample["note"],
            "expect_pass": sample["expect_pass"],
            "got_passed": verdict["passed"],
            "expect_reasons": sample["expect_reasons"],
            "got_reasons": verdict["reasons"],
            "ok": sample_ok,
            "metrics": verdict["metrics"],
        })
    return {"ok": bool(ok), "results": results}
