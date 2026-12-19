#!/usr/bin/env python3
"""WP0-B: deterministic per-episode event-chain audit of EXP-20261118-009-R1 `near_b`.

This program runs **no simulation** and rewrites **no historical artifact**.  It reads the
three frozen R1 seed directories (1,200 raw episode records), the independent
EXP-20261118-009 formal run (900 raw records) and the R1 aggregate summary, then recomputes
from the raw fields only:

1. ``net_contact`` totals per condition and per seed;
2. ``failure_reason`` distributions per condition and per seed;
3. the ``net_cross`` / ``legal_serve`` / ``landed`` / ``far_side_bounce`` consistency matrix;
4. half-records and state-machine contradictions among net-touching episodes;
5. the index-aligned ``near_b`` vs ``zero_a`` pairing;
6. how many of the recorded net contacts coincide with an illegal or unlanded serve;
7. duplicate records and denominator integrity;
8. bucket coverage (12 buckets x 100 episodes).

Counter definitions (every number in the output obeys these):

``bucket``
    One ``(seed, condition)`` pair.  The R1 formal run declares 4 conditions x 3 seeds.
``denominator``
    Every complete episode record in the bucket.  No rate ever drops missed, unlanded or
    net-touching episodes; landing-only statistics are labelled as the valid-landing subset
    and always shipped with that subset's coverage.
``net_contact_count``
    Records whose raw boolean field ``net_contact`` is ``True``.  The field is taken as
    written; it is never re-derived from landing geometry.
``pair``
    Index ``i`` of one arm against index ``i`` of ``zero_a`` inside the *same* seed
    directory, which is the pairing R1 produced (one process rolls the whole quad).  A pair
    is ``aligned`` when ``release_time``, ``release_position`` and ``release_velocity`` are
    equal within the run manifest's ``protocol.pair_atol``.
``half record``
    A record where a field required by its own recorded event chain is missing, ``null``,
    non-finite or a zero sentinel, or where ``failure_reason`` / ``serve_state`` contradicts
    the recorded chain (see ``INVARIANTS``).
``invariant``
    A relation the producing state machine enforces by construction (``drop_serve.py``,
    SHA256 recorded per run, line numbers cited per invariant).  Any violation is an
    instrument fault, not a physics result.

Usage::

    python3 scripts/mujoco_rl/audit_r1_near_b_event_chain.py

The output path is validated: it must live under ``artifacts/drop_serve/research_inventory/``
and must not already exist, so a rerun can never overwrite an archived audit.  Exit status is
0 only when every verdict criterion passes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]

R1_ROOT_DEFAULT = (
    "artifacts/drop_serve/ppo_center/paired_sensitivity/"
    "20261118-2307_EXP-20261118-009-R1_formal"
)
R1_AGGREGATE_DEFAULT = (
    "artifacts/drop_serve/ppo_center/paired_sensitivity/"
    "20261118-2330_EXP-20261118-009-R1_aggregate"
)
EXP009_ROOT_DEFAULT = (
    "artifacts/drop_serve/ppo_center/evaluator_calibration/"
    "20261118-1910_EXP-20261118-009_formal"
)
OUT_DEFAULT = (
    "artifacts/drop_serve/research_inventory/r1_near_b_event_audit/event_chain_audit.json"
)
WRITABLE_PREFIX = "artifacts/drop_serve/research_inventory/"

SEEDS = (64101, 64102, 64103)
R1_CONDITIONS = ("zero_a", "zero_c", "near_a", "near_b")
EXP009_CONDITIONS = ("zero_a", "zero_b", "positive_late")
REFERENCE_CONDITION = "zero_a"
EXPECTED_EPISODES_PER_BUCKET = 100
PAIR_ATOL_FALLBACK = 1.0e-10

# Table geometry, quoted from source/agibot_tennis_lab/agibot_tennis_lab/serve_metrics.py
# lines 36-45.  ``verify_constants`` re-reads that file so a silent upstream edit shows up in
# the audit instead of being trusted.
SERVE_METRICS_PATH = "source/agibot_tennis_lab/agibot_tennis_lab/serve_metrics.py"
TABLE_GEOMETRY = {
    "NET_X": 1.97,
    "TABLE_NEAR_EDGE_X": 0.60,
    "TABLE_FAR_EDGE_X": 3.34,
    "TABLE_WIDTH": 1.525,
}

EVENT_FIELDS = (
    "contact",
    "near_side_bounce",
    "net_cross",
    "far_side_bounce",
    "net_contact",
    "landed",
    "legal_serve",
    "success",
)
CHAIN_FIELDS = ("net_cross", "legal_serve", "landed", "far_side_bounce")
RELEASE_FIELDS = ("release_time", "release_position", "release_velocity")

# Landing/target fields originate in float32 tensors, so a decimal target such as 2.47
# round-trips through JSON as 2.4700000286102295.  Compare at that precision, not at 0.
TARGET_TOL = 1.0e-6


class AuditInputError(RuntimeError):
    """An input file is missing, unreadable or shaped differently than declared."""


# --------------------------------------------------------------------------- helpers


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_finite(value: Any) -> bool:
    return is_number(value) and math.isfinite(float(value))


def is_finite_vector(value: Any, length: int) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == length
        and all(is_finite(item) for item in value)
    )


def max_abs_delta(a: Any, b: Any) -> float | None:
    """Largest componentwise delta; ``None`` when either side is not a finite vector."""
    if not isinstance(a, (list, tuple)) or not isinstance(b, (list, tuple)):
        return None
    if len(a) != len(b):
        return float("inf")
    deltas = []
    for x, y in zip(a, b):
        if not is_finite(x) or not is_finite(y):
            return None
        deltas.append(abs(float(x) - float(y)))
    return max(deltas) if deltas else 0.0


def percentile_linear(values: list[float], q: float) -> float | None:
    """NumPy's default ``linear`` percentile, reimplemented without a dependency."""
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * (q / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[int(rank)])
    return float(ordered[low] + (rank - low) * (ordered[high] - ordered[low]))


def mean(values: list[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def truthy(ep: dict, key: str) -> bool:
    return bool(ep.get(key))


def reason_of(ep: dict) -> str:
    value = ep.get("failure_reason")
    if value is None:
        return "<null>"
    if not isinstance(value, str):
        return f"<non-string:{type(value).__name__}>"
    return value if value else "<none>"


def canonical_record(ep: dict) -> str:
    return json.dumps(ep, sort_keys=True, separators=(",", ":"))


def event_signature(ep: dict) -> str:
    parts = [str(bool(ep.get(key))) for key in EVENT_FIELDS]
    parts.append(reason_of(ep))
    parts.append(str(ep.get("serve_state")))
    error = ep.get("landing_error")
    parts.append("NA" if error is None else f"{float(error):.9f}")
    landing = ep.get("landing_xy")
    parts.append(
        "NA"
        if not is_finite_vector(landing, 2)
        else f"{float(landing[0]):.9f},{float(landing[1]):.9f}"
    )
    return "|".join(parts)


def not_safe(predicate: Callable[[dict], bool], ep: dict) -> bool:
    try:
        return not predicate(ep)
    except Exception:
        # A record a predicate cannot even read is a finding, not a skip.
        return True


# ----------------------------------------------------------------------- invariants
# Every statement below is a relation the *producing* state machine enforces by
# construction, so breaking one means the record was not produced the way the
# protocol claims.  Sources are drop_serve.py as hashed in the run manifests.


def _l1(ep: dict) -> bool:
    return truthy(ep, "landed") == truthy(ep, "far_side_bounce")


def _l2(ep: dict) -> bool:
    return truthy(ep, "legal_serve") == truthy(ep, "far_side_bounce")


def _l3(ep: dict) -> bool:
    return (not truthy(ep, "far_side_bounce")) or truthy(ep, "net_cross")


def _l4(ep: dict) -> bool:
    return (not truthy(ep, "net_cross")) or truthy(ep, "near_side_bounce")


def _l5(ep: dict) -> bool:
    return (not truthy(ep, "near_side_bounce")) or truthy(ep, "contact")


def _l6(ep: dict) -> bool:
    return (not truthy(ep, "success")) or truthy(ep, "legal_serve")


def _l7(ep: dict) -> bool:
    error = ep.get("landing_error")
    if error is None:
        return not truthy(ep, "far_side_bounce")
    return truthy(ep, "far_side_bounce") and is_finite(error)


def _l8(ep: dict) -> bool:
    if not truthy(ep, "far_side_bounce"):
        return True
    landing = ep.get("landing_xy")
    if not is_finite_vector(landing, 2):
        return False
    return float(landing[0]) >= TABLE_GEOMETRY["NET_X"] - TARGET_TOL


def _l9(ep: dict) -> bool:
    if ep.get("serve_state") != 4:
        return True
    if truthy(ep, "far_side_bounce"):
        return True
    return reason_of(ep) in {"first_bounce_on_far_side", "second_bounce_on_near_side"}


def _l10(ep: dict) -> bool:
    return ep.get("serve_state") in (0, 1, 2, 3, 4)


def _l11(ep: dict) -> bool:
    return reason_of(ep) != "hit_net" or ep.get("serve_state") != 4


def _l12(ep: dict) -> bool:
    if not truthy(ep, "success"):
        return True
    error = ep.get("landing_error")
    return is_finite(error) and float(error) < 0.30


def _l13(ep: dict) -> bool:
    if not truthy(ep, "legal_serve"):
        return True
    return all(
        truthy(ep, key)
        for key in (
            "contact",
            "near_side_bounce",
            "net_cross",
            "far_side_bounce",
            "landed",
        )
    )


INVARIANTS: list[tuple[str, str, str, Callable[[dict], bool]]] = [
    ("L1", "landed == far_side_bounce (landed is its alias)", "drop_serve.py:1306-1307", _l1),
    ("L2", "legal_serve == far_side_bounce (same branch sets both)", "drop_serve.py:1306-1311", _l2),
    ("L3", "far_side_bounce implies net_cross (state 3 gate)", "drop_serve.py:1296-1307", _l3),
    ("L4", "net_cross implies near_side_bounce (state 2 gate)", "drop_serve.py:1276-1300", _l4),
    ("L5", "near_side_bounce implies racket contact (state 1 gate)", "drop_serve.py:1258-1280", _l5),
    ("L6", "success implies legal_serve", "drop_serve.py:1311-1317", _l6),
    ("L7", "landing_error present iff far_side_bounce", "drop_serve.py:1308-1310,1420", _l7),
    ("L8", "recorded landing x >= NET_X when far_side_bounce", "drop_serve.py:1305-1308", _l8),
    ("L9", "serve_state==4 only via a terminal bounce branch", "drop_serve.py:1284-1321", _l9),
    ("L10", "serve_state in {0,1,2,3,4}", "drop_serve.py:1253", _l10),
    ("L11", "failure_reason 'hit_net' never accompanies serve_state==4", "drop_serve.py:1714-1724", _l11),
    ("L12", "success implies landing_error < 0.30", "drop_serve.py:1313-1314", _l12),
    ("L13", "legal_serve implies the whole upstream chain", "drop_serve.py:1296-1317", _l13),
]


# ------------------------------------------------------------------ half-record checks


def is_nan_vector(value: Any, length: int) -> bool:
    """True when every component is a bare NaN (the environment's reset sentinel)."""
    return (
        isinstance(value, (list, tuple))
        and len(value) == length
        and all(isinstance(item, float) and math.isnan(item) for item in value)
    )


def sentinel_census(ep: dict) -> list[str]:
    """Count the *by-design* sentinels so they are never mistaken for half records.

    ``drop_serve.py`` resets ``_landing_xy``/``_landing_error`` to NaN at every episode
    reset (lines 984-985) and writes them only on the far-side bounce (1308-1310), but the
    record dump turns a NaN error into ``null`` (1420) while leaving the NaN coordinates as
    bare ``NaN`` tokens.  A non-landing episode therefore legitimately carries
    ``landing_xy == [NaN, NaN]``.
    """
    found: list[str] = []
    landing = ep.get("landing_xy")
    if is_nan_vector(landing, 2) and not truthy(ep, "far_side_bounce"):
        found.append("landing_xy_nan_sentinel_without_far_side_bounce")
    if ep.get("landing_error") is None and not truthy(ep, "far_side_bounce"):
        found.append("landing_error_null_sentinel_without_far_side_bounce")
    if ep.get("target_idx") == -1:
        found.append("target_idx_minus_one_fixed_single_target")
    return found


def half_record_findings(ep: dict, declared: dict) -> list[str]:
    """Return labels for records the protocol cannot fully interpret."""
    findings: list[str] = []
    for key in EVENT_FIELDS:
        if not isinstance(ep.get(key), bool):
            findings.append(f"non-boolean_event_field:{key}")

    if ep.get("release_time") is None:
        findings.append("release_time_null")
    elif not is_finite(ep.get("release_time")):
        findings.append("release_time_nonfinite")
    elif float(ep["release_time"]) <= 0.0:
        findings.append("release_time_nonpositive")

    for key in ("release_position", "release_velocity"):
        if ep.get(key) is None:
            findings.append(f"{key}_null")
        elif not is_finite_vector(ep[key], 3):
            findings.append(f"{key}_nonfinite_or_wrong_length")
        elif all(abs(float(item)) <= 1.0e-12 for item in ep[key]):
            findings.append(f"{key}_zero_sentinel")

    for key in ("prestrike_ball_pos", "prestrike_ball_vel"):
        if not is_finite_vector(ep.get(key), 3):
            findings.append(f"{key}_missing_or_nonfinite")

    landing = ep.get("landing_xy")
    landing_written = landing is not None and is_finite_vector(landing, 2) and any(
        abs(float(item)) > 1.0e-12 for item in landing
    )
    if truthy(ep, "far_side_bounce"):
        if not is_finite_vector(landing, 2):
            findings.append("landing_xy_missing_for_far_side_bounce")
        elif all(abs(float(item)) <= 1.0e-12 for item in landing):
            findings.append("landing_xy_zero_sentinel")
    elif landing_written:
        findings.append("landing_xy_present_without_far_side_bounce")
    if ep.get("landing_error") is not None and is_nan_vector(landing, 2):
        findings.append("landing_error_written_while_landing_xy_is_nan_sentinel")

    if ep.get("landing_error") is not None and not is_finite(ep.get("landing_error")):
        findings.append("landing_error_nonfinite")

    target = ep.get("target_xy")
    declared_target = declared.get("target_xy")
    if is_finite_vector(target, 2):
        if declared_target is not None and max_abs_delta(target, declared_target) > TARGET_TOL:
            findings.append("target_xy_differs_from_frozen_protocol")
    else:
        findings.append("target_xy_missing")
    if ep.get("target_idx") != declared.get("target_idx", -1):
        findings.append(f"target_idx_{ep.get('target_idx')}_not_frozen_single_target")

    if not is_number(ep.get("serve_state")):
        findings.append("serve_state_missing")

    if reason_of(ep) == "<none>" and not truthy(ep, "success"):
        findings.append("failure_without_any_recorded_reason")
    if reason_of(ep) not in {"<none>", "target_miss"} and truthy(ep, "success"):
        findings.append("success_with_failure_reason")

    if ep.get("physical_grasp") is not True:
        findings.append("physical_grasp_not_true")

    if "residual_authorized_steps" not in ep:
        findings.append("residual_step_log_absent")
    for key in (
        "residual_cmd_outside_authorized_max_rad",
        "residual_ctrl_minus_reference_outside_authorized_max_rad",
    ):
        if not is_finite(ep.get(key)):
            findings.append(f"{key}_missing_or_nonfinite")
    leak = ep.get("residual_cmd_outside_authorized_max_rad")
    if is_finite(leak) and abs(float(leak)) > 0.0:
        findings.append("residual_commanded_outside_authorized_window")
    return findings


def probe_signature(ep: dict) -> dict:
    """Which actuator indices the record shows a non-zero commanded residual on."""
    steps = ep.get("residual_authorized_steps") or []
    joints: dict[int, list[float]] = defaultdict(list)
    for row in steps:
        cmd = row.get("residual_cmd_rad")
        if not isinstance(cmd, (list, tuple)) or not all(is_finite(v) for v in cmd):
            continue
        for index, value in enumerate(cmd):
            if abs(float(value)) > 0.0:
                joints[index].append(abs(float(value)))
    magnitudes = [v for values in joints.values() for v in values]
    return {
        "authorized_steps": len(steps),
        "nonzero_joint_indices": sorted(joints),
        "commanded_abs_min_rad": min(magnitudes, default=0.0),
        "commanded_abs_max_rad": max(magnitudes, default=0.0),
        "distinct_commanded_magnitudes": sorted({round(v, 12) for v in magnitudes}),
    }


def probe_matches_declaration(signature: dict, declared: dict | None) -> bool:
    """Recorded commanded joints/amplitude vs the manifest probe declaration."""
    if declared is None:
        return not signature["nonzero_joint_indices"] and signature[
            "commanded_abs_max_rad"
        ] == 0.0
    expected_index = declared.get("joint_index")
    expected_rad = abs(float(declared.get("residual_rad", 0.0)))
    if signature["nonzero_joint_indices"] != [expected_index]:
        return False
    return abs(signature["commanded_abs_max_rad"] - expected_rad) <= 1.0e-9 and abs(
        signature["commanded_abs_min_rad"] - expected_rad
    ) <= 1.0e-9


# ------------------------------------------------------------------------- loading


def load_bucket_run(
    root: Path, seeds: tuple[int, ...], expected_conditions: tuple[str, ...], tag: str
) -> dict:
    """Read every seed directory of one run and validate its declared shape."""
    data: dict[str, Any] = {"root": str(root), "seeds": {}}
    for seed in seeds:
        seed_dir = root / f"seed{seed}"
        episodes_path = seed_dir / "episodes.json"
        manifest_path = seed_dir / "manifest.json"
        for path in (episodes_path, manifest_path):
            if not path.is_file():
                raise AuditInputError(f"[{tag}] missing input {path}")
        try:
            payload = json.loads(episodes_path.read_text())
        except json.JSONDecodeError as exc:
            raise AuditInputError(f"[{tag}] unparseable {episodes_path}: {exc}") from exc
        manifest = json.loads(manifest_path.read_text())
        if not isinstance(payload, dict):
            raise AuditInputError(
                f"[{tag}] {episodes_path} must map condition -> records, got "
                f"{type(payload).__name__}"
            )
        buckets: dict[str, list[dict]] = {}
        for condition, records in payload.items():
            if not isinstance(records, list) or not all(
                isinstance(item, dict) for item in records
            ):
                raise AuditInputError(
                    f"[{tag}] {episodes_path}[{condition}] is not a list of records"
                )
            buckets[condition] = records
        declared = list(manifest.get("protocol", {}).get("conditions", []))
        data["seeds"][str(seed)] = {
            "episodes_path": str(episodes_path),
            "metrics_path": str(seed_dir / "metrics.json"),
            "manifest": manifest,
            "buckets": buckets,
            "declared_conditions": declared,
            "missing_conditions": [c for c in expected_conditions if c not in buckets],
            "unexpected_conditions": [c for c in buckets if c not in expected_conditions],
            "record_counts": {c: len(r) for c, r in buckets.items()},
        }
    return data


# ------------------------------------------------------------------ bucket analytics


def analyze_bucket(
    records: list[dict],
    declared: dict,
    reference: list[dict] | None,
    probe_declaration: dict | None,
) -> dict:
    denominator = len(records)
    net_indices = [i for i, ep in enumerate(records) if truthy(ep, "net_contact")]

    violations: dict[str, list[int]] = {}
    for iid, _, _, predicate in INVARIANTS:
        hits = [
            index
            for index, ep in enumerate(records)
            if not_safe(predicate, ep)
        ]
        if hits:
            violations[iid] = hits

    half: dict[str, list[int]] = defaultdict(list)
    census: dict[str, list[int]] = defaultdict(list)
    for index, ep in enumerate(records):
        for label in half_record_findings(ep, declared):
            half[label].append(index)
        for label in sentinel_census(ep):
            census[label].append(index)

    chain_matrix: dict[str, dict[str, Any]] = {}
    pattern_counts = Counter(tuple(truthy(ep, k) for k in CHAIN_FIELDS) for ep in records)
    for pattern, count in sorted(pattern_counts.items(), key=lambda kv: -kv[1]):
        subset = [
            index
            for index, ep in enumerate(records)
            if tuple(truthy(ep, name) for name in CHAIN_FIELDS) == pattern
        ]
        broken = sorted(
            {
                iid
                for iid, _, _, predicate in INVARIANTS
                for i in subset
                if not_safe(predicate, records[i])
            }
        )
        key = "/".join(f"{n}={int(f)}" for n, f in zip(CHAIN_FIELDS, pattern))
        chain_matrix[key] = {
            "count": count,
            "share_of_bucket": count / denominator if denominator else None,
            "consistent": not broken,
            "violated_invariants": broken,
            "episode_indices": subset,
        }

    illegal_net = [i for i in net_indices if not truthy(records[i], "legal_serve")]
    unlanded_net = [i for i in net_indices if not truthy(records[i], "landed")]
    attribution = {
        "net_contact_episodes": len(net_indices),
        "net_contact_and_legal": sum(
            1 for i in net_indices if truthy(records[i], "legal_serve")
        ),
        "net_contact_and_illegal": len(illegal_net),
        "net_contact_and_unlanded": len(unlanded_net),
        "net_contact_illegal_chain_stopped_before_crossing": sum(
            1
            for i in illegal_net
            if not truthy(records[i], "net_cross")
        ),
        "net_contact_illegal_crossed_but_no_far_bounce": sum(
            1
            for i in illegal_net
            if truthy(records[i], "net_cross")
            and not truthy(records[i], "far_side_bounce")
        ),
        "net_contact_illegal_far_bounce_yet_not_legal": sum(
            1
            for i in illegal_net
            if truthy(records[i], "far_side_bounce")
        ),
        "net_contact_first_bounce_on_far_side": sum(
            1
            for i in illegal_net
            if reason_of(records[i]) == "first_bounce_on_far_side"
        ),
        "net_contact_second_bounce_on_near_side": sum(
            1
            for i in illegal_net
            if reason_of(records[i]) == "second_bounce_on_near_side"
        ),
        "net_contact_hit_net_reason": sum(
            1 for i in illegal_net if reason_of(records[i]) == "hit_net"
        ),
        "net_contact_landed_out_of_table_reason": sum(
            1 for i in illegal_net if reason_of(records[i]) == "landed_out_of_table"
        ),
        "net_contact_and_illegal_indices": illegal_net,
        "net_contact_and_unlanded_indices": unlanded_net,
        "serve_state_distribution_for_net_contact": dict(
            sorted(
                Counter(records[i].get("serve_state") for i in net_indices).items(),
                key=lambda kv: str(kv[0]),
            )
        ),
        "failure_reason_distribution_for_net_contact": dict(
            Counter(reason_of(records[i]) for i in net_indices).most_common()
        ),
        "illegal_net_contacts_whose_paired_reference_episode_was_legal": (
            sum(
                1
                for i in illegal_net
                if reference is not None
                and i < len(reference)
                and truthy(reference[i], "legal_serve")
            )
            if reference is not None
            else None
        ),
    }
    attribution["arithmetic_self_check_legal_plus_illegal"] = bool(
        attribution["net_contact_and_legal"] + attribution["net_contact_and_illegal"]
        == attribution["net_contact_episodes"]
    )
    attribution["arithmetic_self_check_illegal_cause_split"] = bool(
        attribution["net_contact_illegal_chain_stopped_before_crossing"]
        + attribution["net_contact_illegal_crossed_but_no_far_bounce"]
        + attribution["net_contact_illegal_far_bounce_yet_not_legal"]
        == attribution["net_contact_and_illegal"]
    )

    signatures = Counter(event_signature(ep) for ep in records)
    errors = [
        float(ep["landing_error"])
        for ep in records
        if ep.get("landing_error") is not None
    ]
    probe_rows = [probe_signature(ep) for ep in records]

    return {
        "denominator_all_complete_episodes": denominator,
        "net_contact_count": len(net_indices),
        "net_contact_rate_all_episodes": (
            len(net_indices) / denominator if denominator else None
        ),
        "net_contact_episode_indices": net_indices,
        "counts": {key: sum(1 for ep in records if truthy(ep, key)) for key in EVENT_FIELDS},
        "rates_all_complete_episodes": {
            key: (sum(1 for ep in records if truthy(ep, key)) / denominator
                  if denominator else None)
            for key in EVENT_FIELDS
        },
        "failure_reason_distribution": dict(
            Counter(reason_of(ep) for ep in records).most_common()
        ),
        "serve_state_distribution": dict(
            sorted(
                Counter(ep.get("serve_state") for ep in records).items(),
                key=lambda kv: str(kv[0]),
            )
        ),
        "event_chain_matrix": chain_matrix,
        "distinct_event_signature_patterns": len(signatures),
        "invariant_violations": violations,
        "half_record_findings": {k: v for k, v in sorted(half.items())},
        "by_design_sentinel_counts": {
            k: {"records": len(v), "episode_indices_first_10": v[:10]}
            for k, v in sorted(census.items())
        },
        "attribution": attribution,
        "duplicate_full_records": duplicate_groups(records, canonical_record),
        "duplicate_event_signatures": duplicate_groups(records, event_signature),
        "valid_landing_subset": {
            "count": len(errors),
            "coverage_of_bucket": len(errors) / denominator if denominator else None,
            "mean_error": mean(errors),
            "p90_error": percentile_linear(errors, 90.0),
            "hit_15cm_count_all_episodes_denominator": sum(1 for v in errors if v < 0.15),
            "hit_20cm_count_all_episodes_denominator": sum(1 for v in errors if v < 0.20),
        },
        "probe_command_audit": {
            "declared": probe_declaration,
            "records_matching_declaration": sum(
                1 for s in probe_rows if probe_matches_declaration(s, probe_declaration)
            ),
            "records_violating_declaration": sum(
                1 for s in probe_rows if not probe_matches_declaration(s, probe_declaration)
            ),
            "distinct_signatures": [
                {"signature": s, "records": count}
                for s, count in Counter(
                    json.dumps(s, sort_keys=True) for s in probe_rows
                ).most_common()
            ],
        },
    }


def duplicate_groups(records: list[dict], key_fn: Callable[[dict], str]) -> dict:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, ep in enumerate(records):
        groups[key_fn(ep)].append(index)
    duplicated = {k: v for k, v in groups.items() if len(v) > 1}
    return {
        "distinct_keys": len(groups),
        "duplicate_group_count": len(duplicated),
        "records_in_duplicate_groups": sum(len(v) for v in duplicated.values()),
        "duplicate_indices": list(duplicated.values())[:10],
        "duplicate_groups_truncated": len(duplicated) > 10,
    }


# ------------------------------------------------------------------------- pairing


def compare_pairing(reference: list[dict], candidate: list[dict], atol: float) -> dict:
    """Index-by-index release-state alignment plus the event-side bookkeeping."""
    pairs = min(len(reference), len(candidate))
    max_delta = {key: 0.0 for key in RELEASE_FIELDS}
    misaligned: list[dict] = []
    bit_identical = 0
    for index in range(pairs):
        ref, cand = reference[index], candidate[index]
        for key in RELEASE_FIELDS:
            if key == "release_time":
                a, b = ref.get(key), cand.get(key)
                delta = None if not (is_finite(a) and is_finite(b)) else abs(float(a) - float(b))
            else:
                delta = max_abs_delta(ref.get(key), cand.get(key))
            if delta is None:
                misaligned.append({"index": index, "field": key, "delta": None})
                continue
            max_delta[key] = max(max_delta[key], delta)
            if delta > atol:
                misaligned.append({"index": index, "field": key, "delta": delta})
        if (
            ref.get("release_time") == cand.get("release_time")
            and ref.get("release_position") == cand.get("release_position")
            and ref.get("release_velocity") == cand.get("release_velocity")
        ):
            bit_identical += 1

    both_net = [
        i
        for i in range(pairs)
        if truthy(candidate[i], "net_contact") and truthy(reference[i], "net_contact")
    ]
    candidate_only = [
        i
        for i in range(pairs)
        if truthy(candidate[i], "net_contact") and not truthy(reference[i], "net_contact")
    ]
    reference_only = [
        i
        for i in range(pairs)
        if not truthy(candidate[i], "net_contact") and truthy(reference[i], "net_contact")
    ]
    return {
        "reference_length": len(reference),
        "candidate_length": len(candidate),
        "length_match": len(reference) == len(candidate),
        "compared_pairs": pairs,
        "pair_atol_used": atol,
        "max_release_delta": max_delta,
        "misaligned_pair_count": len({item["index"] for item in misaligned}),
        "misaligned_pairs": misaligned[:20],
        "bit_identical_release_records": bit_identical,
        "net_contact_side_counts": {
            "both_arms_indices": both_net,
            "candidate_only_indices": candidate_only,
            "reference_only_indices": reference_only,
            "counts": {
                "both_arms": len(both_net),
                "candidate_only": len(candidate_only),
                "reference_only": len(reference_only),
            },
        },
        "event_field_differences": {
            key: sum(
                1
                for i in range(pairs)
                if truthy(candidate[i], key) != truthy(reference[i], key)
            )
            for key in EVENT_FIELDS
        },
        "legal_serve_flips": {
            "reference_legal_candidate_illegal": sum(
                1
                for i in range(pairs)
                if truthy(reference[i], "legal_serve")
                and not truthy(candidate[i], "legal_serve")
            ),
            "reference_illegal_candidate_legal": sum(
                1
                for i in range(pairs)
                if not truthy(reference[i], "legal_serve")
                and truthy(candidate[i], "legal_serve")
            ),
        },
    }


# ------------------------------------------------------------- reported vs recomputed


REPORTED_KEY_ALIASES = {
    "episodes": "episodes",
    "net_contact_rate": "net_contact_rate",
    "legal_serve_rate": "legal_serve_rate",
    "landed_rate": "landed_rate",
    "net_cross_rate": "net_cross_rate",
    "hit_15cm_rate": "hit_15cm_rate",
    "mean_error": "mean_error",
    "p90_error": "p90_error",
    "landing_coverage": "landing_coverage",
}

# Counts are not stored by the producing scripts; only the rates/metrics they wrote can be
# compared.  Count rows are therefore emitted with ``reported: null`` instead of guessed.
UNREPORTED_FIELDS = {
    "net_contact_episodes",
    "legal_serve_episodes",
    "landed_episodes",
    "net_cross_episodes",
    "hit_15_episodes",
}


def summarize_for_reporting(record_lists: list[list[dict]]) -> dict:
    """Collapse the per-seed record lists of one condition into one pooled recompute view."""
    rows = [
        {
            "denominator_all_complete_episodes": len(records),
            "counts": {
                key: sum(1 for ep in records if truthy(ep, key)) for key in EVENT_FIELDS
            },
        }
        for records in record_lists
    ]
    denominator = sum(r["denominator_all_complete_episodes"] for r in rows)
    errors: list[float] = []
    for records in record_lists:
        errors.extend(
            float(ep["landing_error"])
            for ep in records
            if ep.get("landing_error") is not None
        )
    counts = {key: sum(r["counts"][key] for r in rows) for key in EVENT_FIELDS}
    return {
        "denominator_all_complete_episodes": denominator,
        "net_contact_count": counts["net_contact"],
        "counts": counts,
        "net_contact_rate_all_episodes": (
            counts["net_contact"] / denominator if denominator else None
        ),
        "rates_all_complete_episodes": {
            key: (counts[key] / denominator if denominator else None) for key in EVENT_FIELDS
        },
        "valid_landing_subset": {
            "count": len(errors),
            "coverage_of_bucket": len(errors) / denominator if denominator else None,
            "mean_error": mean(errors),
            "p90_error": percentile_linear(errors, 90.0),
            "hit_15cm_count_all_episodes_denominator": sum(1 for v in errors if v < 0.15),
        },
    }


def compare_reported(recomputed: dict, reported: dict | None, label: str) -> dict:
    """Recomputed-vs-written-out numbers; any difference is a reporting fault."""
    if reported is None:
        return {"available": False, "label": label, "note": "no reported row on disk"}
    view = {
        "episodes": recomputed["denominator_all_complete_episodes"],
        "net_contact_episodes": recomputed["net_contact_count"],
        "legal_serve_episodes": recomputed["counts"]["legal_serve"],
        "landed_episodes": recomputed["counts"]["landed"],
        "net_cross_episodes": recomputed["counts"]["net_cross"],
        "hit_15_episodes": recomputed["valid_landing_subset"][
            "hit_15cm_count_all_episodes_denominator"
        ],
        "net_contact_rate": recomputed["net_contact_rate_all_episodes"],
        "legal_serve_rate": recomputed["rates_all_complete_episodes"]["legal_serve"],
        "landed_rate": recomputed["rates_all_complete_episodes"]["landed"],
        "net_cross_rate": recomputed["rates_all_complete_episodes"]["net_cross"],
        "hit_15cm_rate": (
            recomputed["valid_landing_subset"][
                "hit_15cm_count_all_episodes_denominator"
            ]
            / recomputed["denominator_all_complete_episodes"]
            if recomputed["denominator_all_complete_episodes"]
            else None
        ),
        "mean_error": recomputed["valid_landing_subset"]["mean_error"],
        "p90_error": recomputed["valid_landing_subset"]["p90_error"],
        "landing_coverage": recomputed["valid_landing_subset"]["coverage_of_bucket"],
    }
    fields: dict[str, Any] = {}
    mismatches: list[str] = []
    for name, mine in view.items():
        if name in UNREPORTED_FIELDS:
            fields[name] = {"mine": mine, "reported": None, "match": None,
                            "note": "producing script stored rates only, not counts"}
            continue
        theirs = reported.get(REPORTED_KEY_ALIASES[name])
        if mine is None or theirs is None:
            fields[name] = {"mine": mine, "reported": theirs, "match": None}
            continue
        diff = abs(float(theirs) - float(mine))
        match = diff <= 1.0e-9
        fields[name] = {
            "mine": mine,
            "reported": theirs,
            "abs_diff": diff,
            "match": bool(match),
        }
        if not match:
            mismatches.append(name)
    return {
        "available": True,
        "label": label,
        "fields": fields,
        "mismatching_fields": mismatches,
        "all_comparable_fields_match": not mismatches,
    }


# --------------------------------------------------------------- hash layer / guards


def hash_layer(manifests: dict[str, dict]) -> dict:
    """Compare the physics-relevant input hashes recorded by two runs."""
    tokens = (
        "mujoco_envs/tasks/drop_serve.py",
        "drop_serve_cfg.py",
        "base_env.py",
        "adapters.py",
        "_scene.xml",
        "center_reference",
    )
    physics_keys = sorted(
        {
            key
            for manifest in manifests.values()
            for key in manifest.get("input_sha256", {})
            if any(token in key for token in tokens)
        }
    )
    per_key = {}
    for key in physics_keys:
        values = {run: m.get("input_sha256", {}).get(key) for run, m in manifests.items()}
        per_key[key] = {"values": values, "identical": len(set(values.values())) == 1
                        and None not in values.values()}
    return {
        "runs_compared": sorted(manifests),
        "physics_keys": physics_keys,
        "per_key": per_key,
        "identical_physics_layer": bool(per_key)
        and all(v["identical"] for v in per_key.values()),
        "non_physics_keys_per_run": {
            run: sorted(set(m.get("input_sha256", {})) - set(physics_keys))
            for run, m in manifests.items()
        },
    }


def verify_constants() -> dict:
    path = ROOT / SERVE_METRICS_PATH
    if not path.is_file():
        return {"available": False, "note": f"{SERVE_METRICS_PATH} not found"}
    text = path.read_text()
    checks = {
        "NET_X": "NET_CENTER_X = TABLE_NEAR_EDGE_X + TABLE_LENGTH / 2  # 1.97 m" in text,
        "TABLE_NEAR_EDGE_X": "TABLE_NEAR_EDGE_X = 0.60" in text,
        "TABLE_FAR_EDGE_X": "TABLE_FAR_EDGE_X = TABLE_NEAR_EDGE_X + TABLE_LENGTH  # 3.34 m" in text,
        "TABLE_WIDTH": "TABLE_WIDTH = 1.525" in text,
    }
    return {
        "available": True,
        "values_used": TABLE_GEOMETRY,
        "serve_metrics_text_confirms": checks,
        "all_confirmed": all(checks.values()),
    }


def to_strict_json(value: Any) -> Any:
    """Replace bare NaN/Inf with strings so the deliverable is RFC-8259 parseable.

    ``episodes.json`` itself writes ``NaN`` tokens (Python's json default), which strict
    parsers such as ``jq`` or ``JSON.parse`` reject.  The audit keeps the information, marks
    it explicitly, and records the source convention in ``meta.definitions``.
    """
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, dict):
        return {key: to_strict_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_strict_json(item) for item in value]
    return value


def guard_output_path(out: Path) -> None:
    resolved = out.resolve()
    try:
        relative = resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise AuditInputError(f"refusing to write outside the repository: {resolved}") from exc
    text = relative.as_posix()
    if not text.startswith(WRITABLE_PREFIX):
        raise AuditInputError(
            f"output must live under {WRITABLE_PREFIX} (got {text}); historical run "
            "directories are read-only for this audit"
        )
    for blocked in ("paired_sensitivity", "evaluator_calibration"):
        if blocked in text:
            raise AuditInputError(f"output path touches a protected run directory: {text}")
    if resolved.exists():
        raise AuditInputError(
            f"refusing to overwrite an existing audit artifact: {resolved}. "
            "Choose a new file name (e.g. add a run-id suffix)."
        )


def cross_seed_duplicates(run: dict, conditions: tuple[str, ...]) -> dict:
    """Identical full records across different seeds would mean the seed did not take."""
    out = {}
    for condition in conditions:
        owners: dict[str, list[str]] = defaultdict(list)
        for seed in SEEDS:
            for index, ep in enumerate(run["seeds"][str(seed)]["buckets"][condition]):
                owners[canonical_record(ep)].append(f"seed{seed}:{index}")
        shared = [
            v for v in owners.values() if len({x.split(":")[0] for x in v}) > 1
        ]
        out[condition] = {
            "cross_seed_duplicate_group_count": len(shared),
            "examples": shared[:5],
        }
    return out


# ------------------------------------------------------------------------- main


def strict_json_probe(paths: list[Path]) -> dict:
    """Record whether each raw input parses under a strict (RFC-8259) JSON reader."""

    def reject(constant: str) -> None:
        raise ValueError(f"non-strict JSON constant: {constant}")

    out = {}
    for path in paths:
        try:
            json.loads(Path(path).read_text(), parse_constant=reject)
            out[str(path.relative_to(ROOT)) if _inside_root(path) else str(path)] = (
                "strict-parse OK"
            )
        except ValueError as exc:
            key = str(path.relative_to(ROOT)) if _inside_root(path) else str(path)
            out[key] = f"strict parse fails: {exc}"
    return out


def _inside_root(path: Path) -> bool:
    try:
        path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        return False
    return True


def build_output(args: argparse.Namespace) -> dict:
    r1_root = ROOT / args.r1_root
    exp009_root = ROOT / args.exp009_root
    aggregate_dir = ROOT / args.r1_aggregate

    r1 = load_bucket_run(r1_root, SEEDS, R1_CONDITIONS, "R1")
    exp009 = load_bucket_run(exp009_root, SEEDS, EXP009_CONDITIONS, "EXP-009")

    r1_manifest = r1["seeds"][str(SEEDS[0])]["manifest"]
    protocol = r1_manifest.get("protocol", {})
    atol = float(protocol.get("pair_atol", PAIR_ATOL_FALLBACK))
    declared_target = protocol.get("target_xy")
    declared = {"target_xy": declared_target, "target_idx": -1}
    probes = protocol.get("probes", {})
    probe_declaration = {
        name: probes.get(name) for name in R1_CONDITIONS
    }  # zero_a / zero_c -> None (must command exactly zero)

    aggregate_metrics_path = aggregate_dir / "metrics.json"
    aggregate_reported: dict = {}
    if aggregate_metrics_path.is_file():
        aggregate_reported = json.loads(
            aggregate_metrics_path.read_text()
        ).get("aggregate", {})
    pooled_reported = aggregate_reported.get("pooled_conditions", {})

    manifests = {
        "R1_formal": r1_manifest,
        "EXP-009_formal": exp009["seeds"][str(SEEDS[0])]["manifest"],
    }
    layer = hash_layer(manifests)

    per_seed: dict[str, Any] = {}
    bucket_rows: dict[str, dict[str, dict]] = {}
    records_map: dict[str, dict[str, list[dict]]] = {}
    for seed in SEEDS:
        entry = r1["seeds"][str(seed)]
        buckets = entry["buckets"]
        reference = buckets.get(REFERENCE_CONDITION, [])
        reported_seed: dict = {}
        seed_metrics = Path(entry["metrics_path"])
        if seed_metrics.is_file():
            reported_seed = (
                json.loads(seed_metrics.read_text())
                .get("seed_summary", {})
                .get("conditions", {})
            )
        rows: dict[str, dict] = {}
        seed_records: dict[str, list[dict]] = {}
        pairing: dict[str, Any] = {}
        for condition in R1_CONDITIONS:
            records = buckets.get(condition, [])
            seed_records[condition] = records
            analysis = analyze_bucket(
                records,
                declared,
                reference if condition != REFERENCE_CONDITION else None,
                probe_declaration.get(condition),
            )
            analysis["reported_vs_recomputed"] = compare_reported(
                analysis, reported_seed.get(condition), f"seed{seed}/{condition}"
            )
            rows[condition] = analysis
            if condition != REFERENCE_CONDITION:
                pairing[condition] = compare_pairing(reference, records, atol)
        bucket_rows[str(seed)] = rows
        records_map[str(seed)] = seed_records
        per_seed[str(seed)] = {
            "episodes_path": entry["episodes_path"],
            "record_counts": entry["record_counts"],
            "declared_conditions": entry["declared_conditions"],
            "missing_conditions": entry["missing_conditions"],
            "unexpected_conditions": entry["unexpected_conditions"],
            "pairing_vs_zero_a": pairing,
        }

    pooled: dict[str, Any] = {}
    for condition in R1_CONDITIONS:
        pooled_view = summarize_for_reporting(
            [records_map[str(seed)][condition] for seed in SEEDS]
        )
        merged_reasons: Counter = Counter()
        merged_violations: dict[str, list[str]] = defaultdict(list)
        merged_half: dict[str, list[str]] = defaultdict(list)
        merged_sentinels: dict[str, int] = defaultdict(int)
        for seed in SEEDS:
            row = bucket_rows[str(seed)][condition]
            merged_reasons.update(row["failure_reason_distribution"])
            for key, indices in row["invariant_violations"].items():
                merged_violations[key].extend(f"seed{seed}:ep{ i}" for i in indices)
            for key, indices in row["half_record_findings"].items():
                merged_half[key].extend(f"seed{seed}:ep{i}" for i in indices)
            for label, info in row["by_design_sentinel_counts"].items():
                merged_sentinels[label] += info["records"]
        pooled[condition] = {
            "view": pooled_view,
            "per_seed_net_contact": {
                str(seed): bucket_rows[str(seed)][condition]["net_contact_count"]
                for seed in SEEDS
            },
            "per_seed_episodes": {
                str(seed): bucket_rows[str(seed)][condition][
                    "denominator_all_complete_episodes"
                ]
                for seed in SEEDS
            },
            "failure_reason_distribution": dict(merged_reasons.most_common()),
            "invariant_violations": dict(sorted(merged_violations.items())),
            "half_record_findings": dict(sorted(merged_half.items())),
            "by_design_sentinel_counts": dict(sorted(merged_sentinels.items())),
            "attribution": merge_attribution(
                [bucket_rows[str(seed)][condition]["attribution"] for seed in SEEDS]
            ),
            "reported_vs_recomputed": compare_reported(
                pooled_view, pooled_reported.get(condition), f"pooled/{condition}"
            ),
        }

    raw_net_records = {
        str(seed): {
            str(index): records_map[str(seed)]["near_b"][index]
            for index in bucket_rows[str(seed)]["near_b"]["net_contact_episode_indices"]
        }
        for seed in SEEDS
    }

    exp009_protocol = manifests["EXP-009_formal"].get("protocol", {})
    exp009_declared = {
        "target_xy": exp009_protocol.get("target_xy"),
        "target_idx": -1,
    }
    exp009_probe_declaration = {
        "zero_a": None,
        "zero_b": None,
        "positive_late": exp009_protocol.get("positive_control"),
    }
    exp009_rows = {
        condition: [
            analyze_bucket(
                exp009["seeds"][str(seed)]["buckets"][condition],
                exp009_declared,
                None,
                exp009_probe_declaration.get(condition),
            )
            for seed in SEEDS
        ]
        for condition in EXP009_CONDITIONS
    }
    exp009_pooled = {}
    for condition, rows in exp009_rows.items():
        reasons: Counter = Counter()
        violations: dict[str, list[str]] = defaultdict(list)
        for index, seed in enumerate(SEEDS):
            row = rows[index]
            reasons.update(row["failure_reason_distribution"])
            for iid, hits in row["invariant_violations"].items():
                violations[iid].extend(f"seed{seed}:ep{ep}" for ep in hits)
        exp009_pooled[condition] = {
            "episodes": sum(r["denominator_all_complete_episodes"] for r in rows),
            "net_contact_count": sum(r["net_contact_count"] for r in rows),
            "per_seed_net_contact": {
                str(seed): rows[i]["net_contact_count"] for i, seed in enumerate(SEEDS)
            },
            "per_seed_episodes": {
                str(seed): rows[i]["denominator_all_complete_episodes"]
                for i, seed in enumerate(SEEDS)
            },
            "counts": {
                key: sum(r["counts"][key] for r in rows) for key in EVENT_FIELDS
            },
            "invariant_violations": dict(sorted(violations.items())),
            "half_record_findings": {
                label: [
                    f"seed{SEEDS[i]}:ep{ep}"
                    for i in range(len(SEEDS))
                    for ep in rows[i]["half_record_findings"].get(label, [])
                ]
                for label in sorted(
                    {label for row in rows for label in row["half_record_findings"]}
                )
            },
            "failure_reason_distribution": dict(reasons.most_common()),
            "net_contact_episode_indices": {
                str(seed): rows[i]["net_contact_episode_indices"]
                for i, seed in enumerate(SEEDS)
            },
            "probe_command_violating_records": sum(
                r["probe_command_audit"]["records_violating_declaration"] for r in rows
            ),
            "by_design_sentinel_counts": {
                label: sum(
                    r["by_design_sentinel_counts"].get(label, {}).get("records", 0)
                    for r in rows
                )
                for label in sorted(
                    {
                        label
                        for r in rows
                        for label in r["by_design_sentinel_counts"]
                    }
                )
            },
        }

    if layer["identical_physics_layer"]:
        cross_run_pairing = {
            str(seed): compare_pairing(
                exp009["seeds"][str(seed)]["buckets"]["zero_a"],
                r1["seeds"][str(seed)]["buckets"]["zero_a"],
                atol,
            )
            for seed in SEEDS
        }
    else:
        cross_run_pairing = {
            "available": False,
            "note": "physics input hashes differ between EXP-009 and R1; cross-run "
            "same-index event differentials are therefore not computed.",
        }

    violations_total = sum(
        len(indices)
        for seed in SEEDS
        for condition in R1_CONDITIONS
        for indices in bucket_rows[str(seed)][condition]["invariant_violations"].values()
    )
    half_total = sum(
        len(indices)
        for seed in SEEDS
        for condition in R1_CONDITIONS
        for indices in bucket_rows[str(seed)][condition]["half_record_findings"].values()
    )
    exp009_violations_total = sum(
        len(v) for condition in EXP009_CONDITIONS for v in
        exp009_pooled[condition]["invariant_violations"].values()
    )
    pairing_all_aligned = all(
        row["misaligned_pair_count"] == 0 and row["length_match"]
        for seed in SEEDS
        for row in per_seed[str(seed)]["pairing_vs_zero_a"].values()
    )
    buckets_ok = (
        len(r1["seeds"]) == len(SEEDS)
        and all(
            not r1["seeds"][str(seed)]["missing_conditions"]
            and not r1["seeds"][str(seed)]["unexpected_conditions"]
            for seed in SEEDS
        )
        and all(
            len(r1["seeds"][str(seed)]["buckets"].get(condition, []))
            == EXPECTED_EPISODES_PER_BUCKET
            for seed in SEEDS
            for condition in R1_CONDITIONS
        )
    )
    declared_total = sum(
        int(r1["seeds"][str(seed)]["manifest"].get("raw_episode_count", 0))
        for seed in SEEDS
    )
    actual_total = sum(
        len(records)
        for seed_row in r1["seeds"].values()
        for records in seed_row["buckets"].values()
    )
    expected_total = len(SEEDS) * len(R1_CONDITIONS) * EXPECTED_EPISODES_PER_BUCKET
    duplicate_full = sum(
        bucket_rows[str(seed)][condition]["duplicate_full_records"][
            "duplicate_group_count"
        ]
        for seed in SEEDS
        for condition in R1_CONDITIONS
    )
    reported_ok = all(
        bucket_rows[str(seed)][condition]["reported_vs_recomputed"][
            "all_comparable_fields_match"
        ]
        and bucket_rows[str(seed)][condition]["reported_vs_recomputed"]["available"]
        for seed in SEEDS
        for condition in R1_CONDITIONS
    ) and all(
        pooled[condition]["reported_vs_recomputed"]["all_comparable_fields_match"]
        and pooled[condition]["reported_vs_recomputed"]["available"]
        for condition in R1_CONDITIONS
    )
    probe_ok = all(
        bucket_rows[str(seed)][condition]["probe_command_audit"][
            "records_violating_declaration"
        ]
        == 0
        for seed in SEEDS
        for condition in R1_CONDITIONS
    )
    exp009_probe_ok = all(
        row["probe_command_audit"]["records_violating_declaration"] == 0
        for rows in exp009_rows.values()
        for row in rows
    )
    attribution_ok = all(
        bucket_rows[str(seed)][condition]["attribution"][
            "arithmetic_self_check_legal_plus_illegal"
        ]
        and bucket_rows[str(seed)][condition]["attribution"][
            "arithmetic_self_check_illegal_cause_split"
        ]
        for seed in SEEDS
        for condition in R1_CONDITIONS
    )

    input_hashes = {}
    for root in (r1_root, exp009_root, aggregate_dir):
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            try:
                label = str(path.relative_to(ROOT))
            except ValueError:
                # Reviewers may point the audit at a copy outside the repo.
                label = str(path)
            input_hashes[label] = sha256_file(path)

    terminal_fields = (
        "contact",
        "near_side_bounce",
        "net_cross",
        "far_side_bounce",
        "net_contact",
        "landed",
        "legal_serve",
        "success",
        "failure_reason",
        "serve_state",
        "landing_error",
        "landing_xy",
        "target_xy",
        "target_idx",
        "release_time",
        "physical_grasp",
        "post_release_hand_contacts",
        "residual_cmd_outside_authorized_max_rad",
        "residual_ctrl_minus_reference_outside_authorized_max_rad",
    )
    near_b_net_detail: dict[str, Any] = {}
    for seed in SEEDS:
        row = bucket_rows[str(seed)]["near_b"]
        records = records_map[str(seed)]["near_b"]
        near_b_net_detail[str(seed)] = [
            {
                "episode_index": index,
                "terminal_and_event_fields": {
                    key: records[index].get(key) for key in terminal_fields
                },
                "probe_signature": probe_signature(records[index]),
                "probe_matches_manifest_declaration": probe_matches_declaration(
                    probe_signature(records[index]), probe_declaration.get("near_b")
                ),
                "invariants_violated_by_this_record": sorted(
                    iid for iid, hits in row["invariant_violations"].items()
                    if index in hits
                ),
                "half_record_findings_for_this_record": sorted(
                    label
                    for label, indices in row["half_record_findings"].items()
                    if index in indices
                ),
                "paired_zero_a_same_index": (
                    {
                        "available": True,
                        "terminal_and_event_fields": {
                            key: records_map[str(seed)]["zero_a"][index].get(key)
                            for key in terminal_fields
                        },
                        "probe_signature": probe_signature(
                            records_map[str(seed)]["zero_a"][index]
                        ),
                    }
                    if index < len(records_map[str(seed)]["zero_a"])
                    else {
                        "available": False,
                        "note": "no zero_a record at this index; the arms are not "
                        "index-aligned",
                    }
                ),
            }
            for index in row["net_contact_episode_indices"]
        ]

    verdict_criteria = {
        "V1_coverage_12_buckets_x_100_records": buckets_ok,
        "V2_denominators_declared_equal_actual": declared_total == actual_total == expected_total,
        "V3_no_event_chain_invariant_violation": violations_total == 0,
        "V4_no_half_record_findings": half_total == 0,
        "V5_release_state_pairing_aligned_for_every_arm": pairing_all_aligned,
        "V6_no_duplicate_full_records_within_bucket": duplicate_full == 0,
        "V7_recomputed_counts_match_reported_metrics": reported_ok,
        "V8_physics_hash_layer_identical_across_compared_runs": layer[
            "identical_physics_layer"
        ],
        "V9_net_contact_attribution_arithmetic_consistent": attribution_ok,
    }
    supplementary = {
        "S1_commanded_residual_matches_manifest_probe": probe_ok,
        "S2_no_cross_seed_duplicate_records": all(
            v["cross_seed_duplicate_group_count"] == 0
            for v in cross_seed_duplicates(r1, R1_CONDITIONS).values()
        ),
        "S3_exp009_reference_run_chain_consistent": exp009_violations_total == 0,
        "S4_exp009_commanded_residual_matches_declaration": exp009_probe_ok,
    }

    near_b = pooled["near_b"]["view"]
    zero_a = pooled["zero_a"]["view"]
    return {
        "meta": {
            "audit": "WP0-B EXP-20261118-009-R1 near_b per-episode event-chain audit",
            "contract_under_audit": r1_manifest.get("contract"),
            "run_id_under_audit": r1_manifest.get("run_id"),
            "generated_at_utc": dt.datetime.now(dt.timezone.utc)
            .replace(microsecond=0)
            .isoformat(),
            "script": str(Path(__file__).resolve().relative_to(ROOT)),
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "python": sys.version.split()[0],
            "new_simulator_episodes": 0,
            "git_available_recorded_by_run_manifests": {
                run: manifest.get("git_available") for run, manifest in manifests.items()
            },
            "data_disposition": (
                "EXP-20261118-009-R1 is judged protocol_invalid and its data are not carried "
                "forward; this audit is an instrument check on that discarded dataset and "
                "does not change the protocol_invalid judgement."
            ),
            "inputs": {
                "r1_formal_root": str(r1_root),
                "r1_aggregate": str(aggregate_dir),
                "exp009_formal_root": str(exp009_root),
            },
            "input_sha256": input_hashes,
            "records_read": {
                "r1": actual_total,
                "exp009": sum(
                    len(records)
                    for seed_row in exp009["seeds"].values()
                    for records in seed_row["buckets"].values()
                ),
            },
            "protocol_declaration_from_manifest": {
                "conditions": protocol.get("conditions"),
                "episodes_per_condition": protocol.get("episodes_per_condition"),
                "declared_episode_total": protocol.get("declared_episode_total"),
                "pair_atol": protocol.get("pair_atol"),
                "safety_gates": protocol.get("safety_gates"),
                "gate11_min_coverage": protocol.get("gate11_min_coverage"),
                "residual_scale": protocol.get("residual_scale"),
                "swing_speed_ff_gain": protocol.get("swing_speed_ff_gain"),
                "release_speed_ff_gain": protocol.get("release_speed_ff_gain"),
                "target_xy": protocol.get("target_xy"),
                "probes": probes,
            },
            "definitions": {
                "denominator": (
                    "all complete episode records in the bucket; rates never drop missed, "
                    "unlanded or net-touching episodes"
                ),
                "net_contact_count": "raw record field net_contact is True",
                "pair": (
                    "index i of an arm against index i of zero_a in the same seed directory "
                    "(R1 rolled the quad in one process per seed)"
                ),
                "aligned": (
                    "release_time, release_position and release_velocity equal within "
                    f"pair_atol={atol}"
                ),
                "half_record": (
                    "a field required by the recorded chain is null/missing/non-finite/"
                    "zero-sentinel, or failure_reason/serve_state contradicts the chain"
                ),
                "hit_at_k": "count(landing_error < K) / all complete episodes",
                "mean_error_p90": "valid-landing subset only, reported with its coverage",
                "nan_sentinel": (
                    "landing_xy=[NaN, NaN] is the environment's by-design no-landing marker "
                    "(set at every reset, written only on the far-side bounce), and "
                    "landing_error is serialised as null for the same state; target_idx=-1 is "
                    "the frozen fixed-target value, not an unwritten field.  None of these are "
                    "counted as half records.  episodes.json writes bare NaN tokens, which are "
                    "valid Python-json but not RFC-8259; this deliverable rewrites them as the "
                    "string \"NaN\"."
                ),
                "limitation": (
                    "episodes.json stores no explicit termination flag, so 'termination "
                    "reason vs recorded fields' is audited through serve_state and "
                    "failure_reason, the only recorded terminal evidence"
                ),
            },
            "table_geometry": verify_constants(),
            "input_strict_json_parse": strict_json_probe(
                [Path(r1["seeds"][str(seed)]["episodes_path"]) for seed in SEEDS]
                + [aggregate_metrics_path]
            ),
        },
        "item1_net_contact": {
            "per_seed_counts": {
                str(seed): {
                    condition: bucket_rows[str(seed)][condition]["net_contact_count"]
                    for condition in R1_CONDITIONS
                }
                for seed in SEEDS
            },
            "per_seed_denominators": {
                str(seed): {
                    condition: bucket_rows[str(seed)][condition][
                        "denominator_all_complete_episodes"
                    ]
                    for condition in R1_CONDITIONS
                }
                for seed in SEEDS
            },
            "pooled": {
                condition: {
                    "net_contact_count": pooled[condition]["view"]["net_contact_count"],
                    "episodes": pooled[condition]["view"][
                        "denominator_all_complete_episodes"
                    ],
                    "rate_all_episodes": pooled[condition]["view"][
                        "net_contact_rate_all_episodes"
                    ],
                    "per_seed_counts": pooled[condition]["per_seed_net_contact"],
                    "per_seed_denominators": pooled[condition]["per_seed_episodes"],
                }
                for condition in R1_CONDITIONS
            },
            "net_contact_episode_indices": {
                condition: {
                    str(seed): bucket_rows[str(seed)][condition][
                        "net_contact_episode_indices"
                    ]
                    for seed in SEEDS
                }
                for condition in R1_CONDITIONS
            },
        },
        "item2_failure_reason": {
            "per_seed": {
                str(seed): {
                    condition: bucket_rows[str(seed)][condition][
                        "failure_reason_distribution"
                    ]
                    for condition in R1_CONDITIONS
                }
                for seed in SEEDS
            },
            "pooled": {
                condition: {
                    "distribution": pooled[condition]["failure_reason_distribution"],
                    "denominator_all_complete_episodes": pooled[condition]["view"][
                        "denominator_all_complete_episodes"
                    ],
                    "serve_state_distribution": {
                        str(seed): bucket_rows[str(seed)][condition][
                            "serve_state_distribution"
                        ]
                        for seed in SEEDS
                    },
                }
                for condition in R1_CONDITIONS
            },
            "event_counts": {
                str(seed): {
                    condition: bucket_rows[str(seed)][condition]["counts"]
                    for condition in R1_CONDITIONS
                }
                for seed in SEEDS
            },
        },
        "item3_event_chain_consistency": {
            "invariants": [
                {"id": iid, "statement": statement, "source": source}
                for iid, statement, source, _ in INVARIANTS
            ],
            "per_seed_bucket_matrix": {
                str(seed): {
                    condition: {
                        "matrix": bucket_rows[str(seed)][condition]["event_chain_matrix"],
                        "violations": bucket_rows[str(seed)][condition][
                            "invariant_violations"
                        ],
                    }
                    for condition in R1_CONDITIONS
                }
                for seed in SEEDS
            },
            "pooled_violations": {
                condition: pooled[condition]["invariant_violations"]
                for condition in R1_CONDITIONS
            },
            "violation_record_total_r1": violations_total,
            "violation_record_total_exp009": exp009_violations_total,
            "distinct_chain_patterns": {
                condition: sorted(
                    {
                        pattern
                        for seed in SEEDS
                        for pattern in bucket_rows[str(seed)][condition][
                            "event_chain_matrix"
                        ]
                    }
                )
                for condition in R1_CONDITIONS
            },
        },
        "item4_half_records_and_state_machine": {
            "per_seed_findings": {
                str(seed): {
                    condition: bucket_rows[str(seed)][condition]["half_record_findings"]
                    for condition in R1_CONDITIONS
                }
                for seed in SEEDS
            },
            "pooled_findings": {
                condition: pooled[condition]["half_record_findings"]
                for condition in R1_CONDITIONS
            },
            "finding_record_total": half_total,
            "by_design_sentinel_counts_pooled": {
                condition: pooled[condition]["by_design_sentinel_counts"]
                for condition in R1_CONDITIONS
            },
            "by_design_sentinel_counts_per_bucket": {
                str(seed): {
                    condition: bucket_rows[str(seed)][condition][
                        "by_design_sentinel_counts"
                    ]
                    for condition in R1_CONDITIONS
                }
                for seed in SEEDS
            },
            "near_b_net_contact_probe_and_terminal_fields": near_b_net_detail,
        },
        "item5_paired_index_alignment": {
            "per_seed": {
                str(seed): per_seed[str(seed)]["pairing_vs_zero_a"] for seed in SEEDS
            },
            "all_arms_aligned_on_release_state": pairing_all_aligned,
            "exp009_vs_r1_zero_a_cross_run": cross_run_pairing,
        },
        "item6_net_contact_attribution": {
            "per_seed": {
                str(seed): {
                    condition: bucket_rows[str(seed)][condition]["attribution"]
                    for condition in R1_CONDITIONS
                }
                for seed in SEEDS
            },
            "pooled": {
                condition: pooled[condition]["attribution"] for condition in R1_CONDITIONS
            },
            "near_b_net_contact_raw_records": raw_net_records,
            "headline": {
                "near_b_pooled_net_contact": near_b["net_contact_count"],
                "zero_a_pooled_net_contact": zero_a["net_contact_count"],
                "near_b_attribution": pooled["near_b"]["attribution"],
                "zero_a_attribution": pooled["zero_a"]["attribution"],
            },
        },
        "item7_duplicates_and_denominators": {
            "duplicate_full_records_per_bucket": {
                str(seed): {
                    condition: bucket_rows[str(seed)][condition]["duplicate_full_records"]
                    for condition in R1_CONDITIONS
                }
                for seed in SEEDS
            },
            "duplicate_event_signatures_per_bucket": {
                str(seed): {
                    condition: bucket_rows[str(seed)][condition][
                        "duplicate_event_signatures"
                    ]
                    for condition in R1_CONDITIONS
                }
                for seed in SEEDS
            },
            "duplicate_group_total_within_bucket": duplicate_full,
            "declared_vs_actual": {
                "manifest_raw_episode_count_sum": declared_total,
                "actual_record_count": actual_total,
                "expected_from_protocol": expected_total,
                "protocol_declared_episode_total": protocol.get("declared_episode_total"),
                "protocol_episodes_per_condition": protocol.get("episodes_per_condition"),
                "aggregate_metrics_declared_episode_total": aggregate_reported.get(
                    "declared_episode_total"
                ),
                "aggregate_metrics_raw_episode_count": aggregate_reported.get(
                    "raw_episode_count"
                ),
            },
            "cross_seed_identical_full_records": cross_seed_duplicates(r1, R1_CONDITIONS),
        },
        "item8_coverage": {
            "buckets_expected": len(SEEDS) * len(R1_CONDITIONS),
            "buckets_found": sum(len(r1["seeds"][str(seed)]["buckets"]) for seed in SEEDS),
            "bucket_grid": {
                str(seed): {
                    condition: len(r1["seeds"][str(seed)]["buckets"].get(condition, []))
                    for condition in R1_CONDITIONS
                }
                for seed in SEEDS
            },
            "all_buckets_exactly_100": buckets_ok,
            "condition_names_match_manifest": {
                str(seed): sorted(r1["seeds"][str(seed)]["buckets"])
                == sorted(r1["seeds"][str(seed)]["declared_conditions"])
                for seed in SEEDS
            },
        },
        "reported_vs_recomputed": {
            "per_seed": {
                str(seed): {
                    condition: bucket_rows[str(seed)][condition]["reported_vs_recomputed"]
                    for condition in R1_CONDITIONS
                }
                for seed in SEEDS
            },
            "pooled": {
                condition: pooled[condition]["reported_vs_recomputed"]
                for condition in R1_CONDITIONS
            },
        },
        "hash_layer": layer,
        "exp009_reference_baseline": {
            "note": (
                "EXP-20261118-009 is the independent 900-episode calibration run with its own "
                "condition set; the 'baseline 6' quoted in the R1 judgement is R1's own zero_a "
                "arm, recomputed here separately from EXP-009's zero-residual arms."
            ),
            "protocol": manifests["EXP-009_formal"].get("protocol"),
            "pooled": exp009_pooled,
        },
        "verdict": {
            "criteria": verdict_criteria,
            "supplementary_checks": supplementary,
            "all_criteria_pass": all(verdict_criteria.values()),
            "near_b_pooled_net_contact_rate": near_b["net_contact_rate_all_episodes"],
            "safety_gate_net_contact_le_5pct_pass": bool(
                (near_b["net_contact_rate_all_episodes"] or 0.0) <= 0.05
            ),
        },
    }


def merge_attribution(rows: list[dict]) -> dict:
    """Pooled attribution: sums for scalars, `seedN:epI` tags for index lists."""
    merged: dict[str, Any] = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        if all(isinstance(v, bool) for v in values):
            merged[key] = all(values)
        elif all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            merged[key] = sum(values)
        elif all(v is None for v in values):
            merged[key] = None
        elif isinstance(values[0], list):
            merged[key] = values
        elif isinstance(values[0], dict):
            combined: Counter = Counter()
            for value in values:
                combined.update(value)
            merged[key] = dict(combined.most_common())
        else:
            merged[key] = values
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic WP0-B event-chain audit; runs no simulation."
    )
    parser.add_argument("--r1-root", default=R1_ROOT_DEFAULT)
    parser.add_argument("--r1-aggregate", default=R1_AGGREGATE_DEFAULT)
    parser.add_argument("--exp009-root", default=EXP009_ROOT_DEFAULT)
    parser.add_argument("--out", default=OUT_DEFAULT)
    args = parser.parse_args(argv)

    out_path = ROOT / args.out
    guard_output_path(out_path)
    payload = to_strict_json(build_output(args))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    verdict = payload["verdict"]
    print(json.dumps({"out": str(out_path), "verdict": verdict}, indent=2))
    return 0 if verdict["all_criteria_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
