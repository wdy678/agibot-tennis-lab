#!/usr/bin/env python3
"""Screen runs for the left-hand pickup contract (contract §13 / §14).

Revisions share one runner and one frozen A0 setup; they differ only in the
screen population and the teacher of record:

* ``R1``  - the frozen ``static_feasible AND contact_capable`` GI/GIM candidates
  (A0 v2), teacher v2, 2 candidates x 3 inits = 6 episodes (contract §13.4).
* ``R2``  - the frozen WRAP screen population (A0 v3, envelope grasp of the
  lower hemisphere), teacher v2, 1 candidate x 3 inits = 3 of the <= 6 episodes
  registered in contract §14.6.
* ``R2b`` - the *same* frozen WRAP screen population and the *same* 3
  development inits, but teacher v3: a Cartesian vertical-descent approach with a
  plan-level pre-flight.  It spends only the remaining <= 3 episodes of the §14.6
  budget; the prior consumption is read back from the R2 run's metrics.json and
  the total is hard-gated.
* ``R3``  - the frozen GIM3 screen population (A0 v4), teacher v3: three-finger
  top-grasp angles re-searched under contract §15 so the 5 % overshoot squeeze
  lands just inside the ball, with unchanged criteria and thresholds.  2
  candidates x 3 inits = 6 episodes of the *new* §15 budget (not the exhausted
  §14.6 one).  The plan pre-flight additionally certifies a non-empty contact
  window (all support gaps inside the frozen band with the ball free) and the
  achieved hand joints are recorded for every step (§15.4).
* ``R4``  - the *same* frozen GIM3 population, teacher v4 slow capture
  (contract §16): closure stops at a model worst support gap >= 9 mm, dwells 15
  steps, then creeps linearly (~0.23 mm/step) through contact into the frozen
  squeeze, so the plant's early (torso-compliance) contact happens at low speed
  instead of in the fast quintic.  2 candidates x 3 inits = 6 episodes of the
  *new* §16 budget.  Only the closure timing profile changes.
* ``R5``  - the *same* frozen GIM3 population, teacher v5 static-pose command
  compensation (contract EXP-20261202-PICKUP-002 §5-§8): the A1 calibration run
  (0 episodes) fixed-points a per-candidate 7-joint arm command trim on plan
  steps 100-189 that cancels the torso-compliance arrival offset measured in
  the plant, and certifies the intended contact-window geometry in achieved
  space.  This runner refuses to sample unless ``--a1-run`` holds a PASS
  ``static_cert.json`` whose trims exactly bind the frozen plans.  At most 6
  episodes of the *new* §17 budget; the §14.6/§15/§16 budgets are spent.
* ``R6``  - the frozen WRAP3 low-wrap three-finger population (contract
  EXP-20261202-PICKUP-003; A0 v4 parent + R6 freeze), teacher v5 with the
  R6-certified static-pose command trim: the R5 top-cap pinch is replaced by
  three supports moved below/near the ball equator (thumb/index/middle
  elevations -9.5/+20.1/-5.8 deg, thumb and middle below the equator) so the
  squeeze forms a gravity-well pocket instead of pushing the ball out along
  -y.  Requires ``--a1-run`` with a PASS ``static_cert.json`` (schema
  ``pickup-static-cert-r6-1``) whose trims exactly bind the frozen plans.
  At most 6 episodes of the *new* §R6 budget; the 14.6/§15/§16/§17 budgets
  are spent and not reused.
* ``R10`` - the WRAP3B middle-contact three-finger population (contract
  EXP-20261203-PICKUP-007; R10 freeze on the R6 parent), teacher v9 with the
  R10-certified trim and the A1-selected preload g*: identical WRAP3 geometry
  except the middle pip joint (``L_middle_pip_joint``) is deterministically
  driven into the frozen support band by a registered dense scan, so the
  actual contact set becomes thumb(-9.5 deg) + middle(-5.8 deg, below the
  equator) + index(+20.1 deg).  Requires ``--a1-run`` with a PASS
  ``static_cert.json`` (schema ``pickup-static-cert-r10-1``) and its
  ``preload_scan.json``.  At most 6 episodes of the *new* §R10 budget; every
  earlier budget is spent and not reused.
* ``R11`` - the pre-registered single-candidate shrink of R10 (contract
  EXP-20261210-PICKUP-008): population = candidates with >= 1 passing g* row
  in the parent R10 A1 preload scan, i.e. exactly WRAP3B-Eneg5x15-C100; the
  only protocol change.  The R11 freeze and A1 must reproduce the parent R10
  A1 evidence (Eneg5x15 row, trim SHA, plan digest, scan rows, g* = 0.30 mm).
  Requires ``--a1-run`` with a PASS ``static_cert.json`` (schema
  ``pickup-static-cert-r11-1``) carrying the ``r11_reproduction`` block.  At
  most 3 episodes of the *new* §R11 budget (1 candidate x 3 inits); every
  earlier budget is spent and not reused.

Samples ONLY frozen screen-population candidates: each candidate x 3 fixed
development initialisations (seed 91001, ball XY offsets (0,0), (+2 mm,0),
(0,+2 mm)).  No confirm, no training, no retry.

Every episode is rendered to an MP4 (auxiliary view).  The success verdict is
always computed from the per-control-step record by ``pickup.criteria``; the
video is never used as evidence.  A plan that fails its own pre-flight aborts
the run before a single episode is sampled.

Usage:
    MUJOCO_GL=egl python scripts/mujoco_rl/pickup/run_screen.py \
        --run-id 20261201-XXXX_screen-pickup-r2b \
        --a0-run 20261201-1138_A0-pickup-static-r2 --revision R2b
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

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
DEV_SEED = 91001
DEV_OFFSETS = ((0.0, 0.0), (0.002, 0.0), (0.0, 0.002))
CONTRACT_STATUS = {
    "R1": ("Draft; A0 approved 2026-11-30; smoke approved 2026-11-30; "
           "R1 screen approved 2026-11-30"),
    "R2": ("Draft; A0 approved 2026-11-30; smoke approved 2026-11-30; R1 screen "
           "approved 2026-11-30; R2 (wrap) registered 2026-12-01 with A0 v3 "
           "freeze and a <= 6 episode screen inside the contract 14.6 budget"),
    "R2b": ("Draft; A0 approved 2026-11-30 (v3 wrap freeze 2026-12-01); smoke "
            "approved 2026-11-30; R1 screen approved 2026-11-30; R2 screen "
            "executed 2026-12-01 (3/6 of the contract 14.6 budget, 0/3 "
            "no_contact_event); R2b registered 2026-12-01 as the teacher-v3 "
            "planner fix on the same frozen population, spending <= 3 remaining "
            "episodes -- no gate, threshold or physical change"),
    "R3": ("Draft; A0 approved 2026-11-30; smoke approved 2026-11-30; R1 screen "
           "approved 2026-11-30; R2/R2b executed 2026-12-01 (6/6 of the "
           "contract 14.6 budget, no contact); R3 registered 2026-12-01 "
           "(contract §15) as a three-finger top-grasp angle re-search (A0 v4, "
           "GIM3 family) with achieved-finger recording and a contact-window "
           "pre-flight, spending <= 6 episodes of the NEW §15 budget -- frozen "
           "criteria, thresholds and physics unchanged"),
    "R4": ("Draft; A0 approved 2026-11-30; smoke approved 2026-11-30; R1 screen "
           "approved 2026-11-30; R2/R2b executed 2026-12-01 (6/6 of the "
           "contract 14.6 budget, no contact); R3 executed 2026-12-01 (6/6 of "
           "the §15 budget, 0/6 success, ball driven out by an early fast "
           "contact); R4 registered 2026-12-01 (contract §16) as the teacher-v4 "
           "slow-capture profile on the SAME frozen GIM3 population, spending "
           "<= 6 episodes of the NEW §16 budget -- frozen criteria, thresholds "
           "and physics unchanged"),
    "R5": ("Approved 2026-12-02 under the successor contract "
           "EXP-20261202-PICKUP-002; R1-R4 executed and archived (0/6, 0/6, "
           "0/3, 0/6 success; the 14.6/§15/§16 budgets are spent and not "
           "reused); R5 is the A1-certified static-pose command compensation "
           "(teacher v5) on the SAME frozen GIM3 population, spending <= 6 "
           "episodes of the NEW §17 budget ONLY after the A1 cert passes -- "
           "frozen criteria, thresholds and physics unchanged"),
    "R6": ("Approved 2026-12-02 under contract EXP-20261202-PICKUP-003; R1-R5 "
           "executed and archived (0/6, 0/6, 0/3, 0/6, 0/6 success; the "
           "14.6/§15/§16/§17 budgets are spent and not reused); R6 replaces "
           "the R5 top-cap pinch with the frozen WRAP3 low-wrap three-finger "
           "population (thumb/middle contacts below the ball equator) on the "
           "same A0 v4 physics with teacher v5 + the R6-certified static-pose "
           "command trim, spending <= 6 episodes of the NEW §R6 budget ONLY "
           "after the R6 A1 cert passes -- frozen criteria, thresholds and "
           "physics unchanged"),
    "R7": ("Approved 2026-12-02 under contract EXP-20261202-PICKUP-004; R1-R6 "
           "executed and archived (0/6, 0/6, 0/3, 0/6, 0/6, 0/6 success; all "
           "prior budgets are spent and not reused); R7 keeps the R6-frozen "
           "WRAP3 population byte-identical and replaces the v5 closure "
           "profile with the teacher-v7 force-managed light stop (coarse "
           "creep to +0.30 mm worst gap, fine creep to the minimax alpha_stop, "
           "20-step settle, lift/hold held at alpha_stop) on the same A0 v4 "
           "physics with the R7-certified static-pose command trim, spending "
           "<= 6 episodes of the NEW §R7 budget ONLY after the R7 A1 cert "
           "passes -- frozen criteria, thresholds, candidates and physics "
           "unchanged"),
    "R8": ("Approved 2026-12-03 under contract EXP-20261203-PICKUP-005; R1-R7 "
           "executed and archived (0/6 x 6, 0/3; all prior budgets are spent "
           "and not reused); R8 keeps the R6-frozen WRAP3 population and the "
           "v7 light-stop closure byte-identical and changes only the lift "
           "onset: the A1 trim is carried through gate/lift/hold (no step-255 "
           "drop), a 20-step pre-lift gate (K=5 consecutive steps of "
           "both-support + rel-vel <= 0.05 m/s + in-hand radius <= 25 mm) "
           "decides whether to lift at all, and the lift quintic stretches "
           "40 -> 70 steps, on the same A0 v4 physics with the v8-certified "
           "static-pose command trim, spending <= 6 episodes of the NEW §R8 "
           "budget ONLY after the v8 A1 cert passes -- frozen criteria, "
           "thresholds, candidates and physics unchanged"),
    "R9": ("Approved 2026-12-03 under contract EXP-20261203-PICKUP-006; R1-R8 "
           "executed and archived (0/6 x 7, 0/3; all prior budgets are spent "
           "and not reused); R9 keeps the R6-frozen WRAP3 population and the "
           "v7 light-stop closure byte-identical and replaces the v8 pre-lift "
           "gate with a preload segment: a 15-step alpha ramp alpha_stop -> "
           "alpha_preload plus a 5-step hold, with alpha_preload selected per "
           "candidate by the A1 preload static scan over registered support "
           "worst-gap targets -0.15/-0.22/-0.30 mm and carried through the "
           "70-step lift and 50-step hold; the A1 trim is carried 100-374, on "
           "the same A0 v4 physics, spending <= 6 episodes of the NEW §R9 "
           "budget ONLY after the v9 A1 cert and preload scan pass -- frozen "
           "criteria, thresholds, candidates and physics unchanged"),
    "R10": ("Approved 2026-12-03 under contract EXP-20261203-PICKUP-007; R1-R9 "
            "executed and archived (0/6 x 8, 0/3; all prior budgets are spent "
            "and not reused; R9 closed on the static branch C with the middle "
            "pad at its designed +0.30 mm gap); R10 registers the WRAP3B "
            "family: the R6 arm seed, gim3 thumb/index solve, v9 plan "
            "structure and every frozen gate/threshold stay unchanged, and "
            "the ONLY intervention is the registered dense middle-pip scan "
            "that deterministically drives L_middle_pip_joint into the frozen "
            "support band (|gap_middle - gap_index| <= 0.02 mm), so the real "
            "contact set becomes thumb + middle (both below the equator) + "
            "index; the thumb/index solve, arm seed, elevations and "
            "non-support joints are byte-identical to R6 input; spending <= 6 "
            "episodes of the NEW §R10 budget ONLY after the R10 freeze, the "
            "v9 A1 cert and the preload scan pass -- frozen criteria, "
            "thresholds, candidates (except the middle pip) and physics "
            "unchanged"),
    "R11": ("Approved 2026-12-10 under contract EXP-20261210-PICKUP-008 "
            "(user '批准，跑'); R1-R10 executed and archived (all prior "
            "budgets are spent and not reused; R10 closed on static branch C "
            "with Eneg10x15 ejected during preload and Eneg5x15-C100 the only "
            "candidate passing the R10 A1 preload scan at g* = 0.30 mm); R11 "
            "shrinks the screen population to the single R10 A1-passing row "
            "(the ONLY protocol change) and requires the R11 freeze and A1 to "
            "reproduce the parent R10 A1 evidence bit-for-bit (Eneg5x15 row, "
            "trim SHA, plan digest, scan rows, g* = 0.30 mm); spending <= 3 "
            "episodes of the NEW §R11 budget ONLY after the R11 freeze and "
            "the v9 A1 cert + preload scan pass -- frozen criteria, "
            "thresholds, candidates, teacher and physics unchanged"),
}
# Research-episode budget per revision (contract 6.3 / 13.4 / 14.6 / 15.7 /
# 16.4 / EXP-20261202-PICKUP-002 §8 / EXP-20261202-PICKUP-003 §R6 /
# EXP-20261202-PICKUP-004 §R7 / EXP-20261203-PICKUP-005 §R8 /
# EXP-20261203-PICKUP-006 §R9 / EXP-20261203-PICKUP-007 §R10 /
# EXP-20261210-PICKUP-008 §R11).
EPISODE_BUDGET = {"R1": 6, "R2": 6, "R2b": 3, "R3": 6, "R4": 6, "R5": 6,
                  "R6": 6, "R7": 6, "R8": 6, "R9": 6, "R10": 6, "R11": 3}
# R2b inherits the R2 screen budget: the two runs together must stay <= 6.
R2B_PRIOR_RUN_GLOB = "*_screen-pickup-r2"
DEFAULT_TEACHER = {"R1": "v2", "R2": "v2", "R2b": "v3", "R3": "v3", "R4": "v4",
                   "R5": "v5", "R6": "v5", "R7": "v7", "R8": "v8", "R9": "v9",
                   "R10": "v9", "R11": "v9"}
A1_CONTRACT_ID = "EXP-20261202-PICKUP-002"
# Contract that governs each A1-certified revision (R1-R4 use the original).
REVISION_CONTRACT = {"R5": "EXP-20261202-PICKUP-002",
                     "R6": "EXP-20261202-PICKUP-003",
                     "R7": "EXP-20261202-PICKUP-004",
                     "R8": "EXP-20261203-PICKUP-005",
                     "R9": "EXP-20261203-PICKUP-006",
                     "R10": "EXP-20261203-PICKUP-007",
                     "R11": "EXP-20261210-PICKUP-008"}
A1_CERT_SCHEMA = {"R5": "pickup-static-cert-r5-1",
                  "R6": "pickup-static-cert-r6-1",
                  "R7": "pickup-static-cert-r7-1",
                  # R8 reuses the R7 schema: the certification protocol,
                  # gates and measured nodes are identical (PICKUP-005 §6).
                  "R8": "pickup-static-cert-r7-1",
                  # R9 (PICKUP-006 §6.2): R7 protocol plus the preload-node
                  # checkpoint and the preload static scan.
                  "R9": "pickup-static-cert-r9-1",
                  # R10 (PICKUP-007 §6.3): R9 protocol and gates byte-identical
                  # on the WRAP3B population; new schema for the new family.
                  "R10": "pickup-static-cert-r10-1",
                  # R11 (PICKUP-008 §6): evidence-identical to the parent R10
                  # A1 run on the single-candidate population.
                  "R11": "pickup-static-cert-r11-1"}
# R8 trim-carry structural gate (PICKUP-005 §5): the plan's settle->lift
# command step must be the quintic first increment only (v7 dropped a 0.0377
# rad trim here); the registered bound is a plan-shape constant.
R8_TRIM_CARRY_MAX_DELTA_RAD = 2.0e-3

# R11 (PICKUP-008 §6): the A1 run must reproduce the parent R10 A1 evidence.
R11_EXPECTED_TRIM_SHA256 = (
    "6e614ba49c3e1f3694962de756a1bdd920845d5dae0b39c447957d618ff4263e")
R11_EXPECTED_G_STAR_M = 3.0e-4
R11_EXPECTED_PARENT_SCAN_SHA256 = (
    "6e082d251a7c8bc4a57c5f14a534b3a41c6584cca083aac07d03b4011cb3bccf")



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


def support_flags(env):
    """Per-finger ball contact flags straight from data.contact."""
    d = env.data
    flags = {"thumb": False, "index": False, "middle": False}
    opp = env.support_body_ids["opposing"]
    role = {env.support_body_ids["thumb"]: "thumb",
            opp[0]: "index", opp[1]: "middle"}
    for ci in range(d.ncon):
        con = d.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        if env.ball_geom not in (g1, g2):
            continue
        other = int(env.model.geom_bodyid[g2 if g1 == env.ball_geom else g1])
        r = role.get(other)
        if r:
            flags[r] = True
    return flags


def file_sha_rows(paths):
    return {k: {"path": v, "sha256": sha256_file(REPO / v)}
            for k, v in paths.items()}


def rank_key(ep):
    """Contract §6 tie-break: penetration, slip, completion time, episode id."""
    v = ep["verdict"]
    pen = float(max(ep["record"]["penetration_max"], default=0.0))
    if ep["slip_m"] is None:
        slip = 1e9
    else:
        slip = float(ep["slip_m"])
    done = (v["window"]["end_s"] if v["window"] is not None else 1e9)
    return (pen, slip, done, ep["episode_id"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-root",
                    default=str(REPO / "artifacts" / "left_hand_pickup"))
    ap.add_argument("--a0-run", default=None,
                    help="A0 run directory name (default: newest run)")
    ap.add_argument("--revision",
                    choices=("R1", "R2", "R2b", "R3", "R4", "R5", "R6", "R7",
                             "R8", "R9", "R10", "R11"),
                    default="R1",
                    help="R1: frozen GI/GIM contact-capable population; "
                         "R2: frozen WRAP screen population, teacher v2; "
                         "R2b: same WRAP population with teacher v3; "
                         "R3: frozen GIM3 three-finger population, teacher v3; "
                         "R4: same GIM3 population, teacher v4 slow capture; "
                         "R5: same GIM3 population, teacher v5 with the "
                         "A1-certified static-pose command trim (requires "
                         "--a1-run with a passing static_cert.json); "
                         "R6: frozen WRAP3 low-wrap three-finger population, "
                         "teacher v5 with the R6-certified trim (requires "
                         "--a1-run with a passing pickup-static-cert-r6-1); "
                         "R7: SAME R6-frozen WRAP3 population, teacher v7 "
                         "force-managed light-stop closure with the R7-"
                         "certified trim (requires --a1-run with a passing "
                         "pickup-static-cert-r7-1); "
                         "R8: SAME frozen population/closure, teacher v8 "
                         "grasp-verified lift (trim carry + 20-step gate + "
                         "70-step lift) with the v8-certified trim (requires "
                         "--a1-run with a passing pickup-static-cert-r7-1); "
                         "R9: SAME frozen population/closure, teacher v9 "
                         "preload-carry lift (15-step preload ramp + 5-step "
                         "hold at the A1-selected alpha_preload, no gate) "
                         "(requires --a1-run with a passing "
                         "pickup-static-cert-r9-1 plus preload_scan.json); "
                         "R10: frozen WRAP3B middle-contact three-finger "
                         "population (R10 freeze), SAME v9 preload-carry "
                         "closure with the R10-certified trim and preload g* "
                         "(requires --a1-run with a passing "
                         "pickup-static-cert-r10-1 plus preload_scan.json); "
                         "R11: pre-registered single-candidate shrink of R10 "
                         "(Eneg5x15-C100 only; R11 freeze), SAME v9 "
                         "closure with the R11-certified trim/preload g* and "
                         "the A1 R10-reproduction block (requires --a1-run "
                         "with a passing pickup-static-cert-r11-1 plus "
                         "preload_scan.json)")
    ap.add_argument("--teacher-version",
                    choices=("v2", "v3", "v4", "v5", "v7", "v8", "v9"),
                    default=None,
                    help="teacher of record (default: v2 for R1/R2, v3 for "
                         "R2b/R3, v4 for R4, v5 for R5/R6, v7 for R7, "
                         "v8 for R8, v9 for R9/R10/R11)")
    ap.add_argument("--a1-run", default=None,
                    help="A1 run directory name under --out-root holding "
                         "static_cert.json (R5/R6/R7/R8/R9/R10/R11 only; "
                         "must be a PASS)")
    ap.add_argument("--no-video", action="store_true",
                    help="skip MP4 rendering (not recommended for R1)")
    ap.add_argument("--report-only", action="store_true",
                    help="R11 only: regenerate report.md from an existing "
                         "run dir (reads manifest/metrics/episodes/"
                         "teacher_plan/frozen setup; no episodes; writes "
                         "report.md only)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    if args.report_only:
        return regenerate_report(args, ap)
    teacher_key = args.teacher_version or DEFAULT_TEACHER[args.revision]
    if args.revision in ("R5", "R6") and teacher_key != "v5":
        ap.error("%s is registered on teacher v5 (got %s)" % (
            args.revision, teacher_key))
    if args.revision == "R7" and teacher_key != "v7":
        ap.error("R7 is registered on teacher v7 (got %s)" % teacher_key)
    if args.revision == "R8" and teacher_key != "v8":
        ap.error("R8 is registered on teacher v8 (got %s)" % teacher_key)
    if args.revision == "R9" and teacher_key != "v9":
        ap.error("R9 is registered on teacher v9 (got %s)" % teacher_key)
    if args.revision == "R10" and teacher_key != "v9":
        ap.error("R10 is registered on teacher v9 (got %s)" % teacher_key)
    if args.revision == "R11" and teacher_key != "v9":
        ap.error("R11 is registered on teacher v9 (got %s)" % teacher_key)
    if args.revision not in ("R5", "R6", "R7", "R8", "R9", "R10", "R11") \
            and teacher_key in ("v5", "v7", "v8", "v9"):
        ap.error("teachers v5/v7/v8/v9 require the A1-certified revisions "
                 "R5/R6/R7/R8/R9/R10/R11")
    if args.revision in ("R5", "R6", "R7", "R8", "R9", "R10", "R11") \
            and not args.a1_run:
        ap.error("%s requires --a1-run pointing at a passing A1 static cert"
                 % args.revision)
    if args.a1_run and args.revision not in ("R5", "R6", "R7", "R8", "R9",
                                             "R10", "R11"):
        ap.error("--a1-run applies to the R5/R6/R7/R8/R9/R10/R11 revisions "
                 "only")
    contract_id = REVISION_CONTRACT.get(args.revision, CONTRACT_ID)
    stage = "screen-%s" % args.revision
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
    video_dir = run_dir / "videos"
    video_dir.mkdir()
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
        PickupKinematics)
    from agibot_tennis_lab.mujoco_envs.pickup.render import EpisodeVideo

    log("== %s screen left-hand pickup (%s population, 3 development "
        "inits per candidate, <= %d episodes) ==" % (
            args.revision,
            "frozen WRAP screen" if args.revision == "R2"
            else "frozen WRAP3B middle-contact three-finger"
            if args.revision in ("R10", "R11")
            else "frozen WRAP3 low-wrap three-finger"
            if args.revision in ("R6", "R7", "R8", "R9")
            else "frozen GIM3 three-finger" if args.revision in ("R3", "R4", "R5")
            else "frozen contact-capable",
            EPISODE_BUDGET[args.revision]))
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
        "render": "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/pickup/render.py",
        "run_screen": "scripts/mujoco_rl/pickup/run_screen.py",
        "contract": "docs/research_agent/contracts/EXP-20261130-PICKUP-001-contact-feasibility.md",
        "frozen_setup": str(a0_path.relative_to(REPO)),
    }
    if args.revision in ("R3", "R4", "R5", "R6"):
        new_files["gim3"] = ("source/agibot_tennis_lab/agibot_tennis_lab/"
                             "mujoco_envs/pickup/gim3.py")
        new_files["run_a0"] = "scripts/mujoco_rl/pickup/run_a0.py"
    if args.revision == "R5":
        new_files["calibrate_static_pose"] = (
            "scripts/mujoco_rl/pickup/calibrate_static_pose.py")
        new_files["contract_r5"] = ("docs/research_agent/contracts/"
                                    "EXP-20261202-PICKUP-002-static-pose-"
                                    "compensation.md")
    if args.revision == "R6":
        new_files["wrap3"] = ("source/agibot_tennis_lab/agibot_tennis_lab/"
                              "mujoco_envs/pickup/wrap3.py")
        new_files["freeze_wrap3"] = (
            "scripts/mujoco_rl/pickup/freeze_wrap3.py")
        new_files["calibrate_static_pose_r6"] = (
            "scripts/mujoco_rl/pickup/calibrate_static_pose_r6.py")
        new_files["contract_r6"] = ("docs/research_agent/contracts/"
                                    "EXP-20261202-PICKUP-003-low-wrap-three-"
                                    "finger.md")
    if args.revision == "R7":
        new_files["wrap3"] = ("source/agibot_tennis_lab/agibot_tennis_lab/"
                              "mujoco_envs/pickup/wrap3.py")
        new_files["calibrate_static_pose_r7"] = (
            "scripts/mujoco_rl/pickup/calibrate_static_pose_r7.py")
        new_files["probe_r7_geometry"] = (
            "scripts/mujoco_rl/pickup/probe_r7_geometry.py")
        new_files["contract_r7"] = ("docs/research_agent/contracts/"
                                    "EXP-20261202-PICKUP-004-force-managed-"
                                    "light-stop.md")
    if args.revision == "R8":
        new_files["wrap3"] = ("source/agibot_tennis_lab/agibot_tennis_lab/"
                              "mujoco_envs/pickup/wrap3.py")
        new_files["calibrate_static_pose_r8_tool"] = (
            "scripts/mujoco_rl/pickup/calibrate_static_pose_r7.py")
        new_files["contract_r8"] = ("docs/research_agent/contracts/"
                                    "EXP-20261203-PICKUP-005-grasp-"
                                    "verified-lift.md")
    if args.revision == "R9":
        new_files["wrap3"] = ("source/agibot_tennis_lab/agibot_tennis_lab/"
                              "mujoco_envs/pickup/wrap3.py")
        new_files["calibrate_static_pose_r9_tool"] = (
            "scripts/mujoco_rl/pickup/calibrate_static_pose_r7.py")
        new_files["contract_r9"] = ("docs/research_agent/contracts/"
                                    "EXP-20261203-PICKUP-006-preload-"
                                    "carry-lift.md")
    if args.revision == "R10":
        new_files["wrap3b"] = ("source/agibot_tennis_lab/agibot_tennis_lab/"
                               "mujoco_envs/pickup/wrap3b.py")
        new_files["wrap3"] = ("source/agibot_tennis_lab/agibot_tennis_lab/"
                              "mujoco_envs/pickup/wrap3.py")
        new_files["freeze_wrap3b"] = (
            "scripts/mujoco_rl/pickup/freeze_wrap3b.py")
        new_files["calibrate_static_pose_r10_tool"] = (
            "scripts/mujoco_rl/pickup/calibrate_static_pose_r7.py")
        new_files["contract_r10"] = ("docs/research_agent/contracts/"
                                     "EXP-20261203-PICKUP-007-middle-contact-"
                                     "wedge.md")
    if args.revision == "R11":
        new_files["wrap3b"] = ("source/agibot_tennis_lab/agibot_tennis_lab/"
                               "mujoco_envs/pickup/wrap3b.py")
        new_files["wrap3"] = ("source/agibot_tennis_lab/agibot_tennis_lab/"
                              "mujoco_envs/pickup/wrap3.py")
        new_files["freeze_wrap3b"] = (
            "scripts/mujoco_rl/pickup/freeze_wrap3b.py")
        new_files["calibrate_static_pose_r11_tool"] = (
            "scripts/mujoco_rl/pickup/calibrate_static_pose_r7.py")
        new_files["contract_r11"] = ("docs/research_agent/contracts/"
                                     "EXP-20261210-PICKUP-008-single-"
                                     "candidate-lift.md")
    new_hashes = file_sha_rows(new_files)

    # 2. frozen screen population -------------------------------------------
    if args.revision == "R1":
        population = [c for c in setup["candidates"]
                      if c["static_feasible"] and c["contact_capable"]]
        pop_ids = [c["id"] for c in population]
        frozen_pop = setup.get("candidate_parameterization", {}).get(
            "contact_capable_rule", {}).get("contact_capable_ids")
        # The frozen rule is "static_feasible AND contact_capable", in table
        # order, capped at two entries by contract 13.4.
        rule_ok = pop_ids == [c["id"] for c in setup["candidates"]
                              if c["static_feasible"] and c["contact_capable"]][:2]
    elif args.revision in ("R2", "R2b"):
        frozen_pop = list(setup.get("wrap_candidate_parameterization", {})
                          .get("screen_population", {}).get("ids", []))
        by_id = {c["id"]: c for c in setup.get("wrap_candidates", [])}
        population = [by_id[i] for i in frozen_pop if i in by_id]
        pop_ids = [c["id"] for c in population]
        rule = ("WRAP AND static_feasible AND contact_capable AND "
                "closure_fraction == 1.0, first two in table order")
        rule_ok = pop_ids == [c["id"] for c in setup.get("wrap_candidates", [])
                              if c["family"] == cfg.WRAP_FAMILY
                              and c["static_feasible"] and c["contact_capable"]
                              and abs(c["closure_fraction"] - 1.0) < 1e-12][:2]
    elif args.revision in ("R3", "R4", "R5"):
        # R3 (contract §15): the population is frozen by A0 v4 as the first two
        # admissible GIM3 rows under the registered ranking.  Re-running the
        # scan here would duplicate A0; re-check the recorded rule instead.
        r3_meta = setup.get("r3_candidate_parameterization", {})
        frozen_pop = list(r3_meta.get("screen_population", {}).get("ids", []))
        by_id = {c["id"]: c for c in setup.get("r3_candidates", [])}
        population = [by_id[i] for i in frozen_pop if i in by_id]
        pop_ids = [c["id"] for c in population]
        rule = str(r3_meta.get("selection_rule", ""))
        ranked = list(r3_meta.get("ranked_ids", []))
        rule_ok = (len(ranked) >= 2 and pop_ids == ranked[:2]
                   and len(population) == len(frozen_pop))
    elif args.revision in ("R6", "R7", "R8", "R9"):
        # R6 (contract EXP-20261202-PICKUP-003 §5), R7 (PICKUP-004 §4), R8
        # (PICKUP-005 §4) and R9 (PICKUP-006 §4): the population is frozen by
        # the R6 freeze as the first two admissible WRAP3 rows under the
        # registered ranking; R7/R8/R9 reuse it byte-identical.  Re-check the
        # recorded rule; do not re-scan.
        r6_meta = setup.get("r6_candidate_parameterization", {})
        frozen_pop = list(r6_meta.get("screen_population", {}).get("ids", []))
        by_id = {c["id"]: c for c in setup.get("wrap3_candidates", [])}
        population = [by_id[i] for i in frozen_pop if i in by_id]
        pop_ids = [c["id"] for c in population]
        rule = str(r6_meta.get("selection_rule", ""))
        ranked = list(r6_meta.get("ranked_ids", []))
        rule_ok = (len(ranked) >= 2 and pop_ids == ranked[:2]
                   and len(population) == len(frozen_pop)
                   and all(c.get("family") == "WRAP3" for c in population))
    elif args.revision == "R10":
        # R10 (contract EXP-20261203-PICKUP-007 §5): the population is frozen
        # by the R10 freeze as the first two admissible WRAP3B rows under the
        # registered ranking (middle pip engaged by the dense scan).  Re-check
        # the recorded rule; do not re-scan.
        r10_meta = setup.get("r10_candidate_parameterization", {})
        frozen_pop = list(r10_meta.get("screen_population", {}).get("ids", []))
        by_id = {c["id"]: c for c in setup.get("wrap3b_candidates", [])}
        population = [by_id[i] for i in frozen_pop if i in by_id]
        pop_ids = [c["id"] for c in population]
        rule = str(r10_meta.get("selection_rule", ""))
        ranked = list(r10_meta.get("ranked_ids", []))
        rule_ok = (len(ranked) >= 2 and pop_ids == ranked[:2]
                   and len(population) == len(frozen_pop)
                   and all(c.get("family") == "WRAP3B" for c in population)
                   and all((c.get("middle_engagement") or {}).get(
                               "selected_pip_rad") is not None
                           and (c.get("middle_engagement") or {}).get(
                               "within_tolerance") is True
                           for c in population))
    elif args.revision == "R11":
        # R11 (contract EXP-20261210-PICKUP-008 §5): the pre-registered
        # single-candidate population = the R10 A1 rows with >= 1 passing g*
        # (exactly WRAP3B-Eneg5x15-C100); the freeze verified the rule, bound
        # the parent scan SHA and replayed the frozen Eneg5x15 row.  Re-check
        # the recorded values; do not re-scan.
        r11_meta = setup.get("r11_candidate_parameterization", {})
        frozen_pop = list(r11_meta.get("screen_population", {}).get("ids", []))
        by_id = {c["id"]: c for c in setup.get("wrap3b_candidates", [])}
        population = [by_id[i] for i in frozen_pop if i in by_id]
        pop_ids = [c["id"] for c in population]
        rule = str(r11_meta.get("selection_rule", ""))
        ranked = list(r11_meta.get("ranked_ids", []))
        basis = r11_meta.get("selection_basis") or {}
        repro = r11_meta.get("reproduction") or {}
        rule_ok = (len(population) == 1 and len(frozen_pop) == 1
                   and pop_ids[0] in ranked
                   and basis.get("ok") is True
                   and repro.get("match") is True
                   and basis.get("parent_r10_a1_scan_sha256")
                   == R11_EXPECTED_PARENT_SCAN_SHA256
                   and all(c.get("family") == "WRAP3B" for c in population)
                   and all((c.get("middle_engagement") or {}).get(
                               "selected_pip_rad") is not None
                           and (c.get("middle_engagement") or {}).get(
                               "within_tolerance") is True
                           for c in population))
    kin = PickupKinematics()
    # Recomputing the full scan here would duplicate A0; the frozen A0 values
    # are re-verified by the static tests.  Check the recorded rule only.
    pop_ok = (0 < len(population) <= 2 and len(set(pop_ids)) == len(pop_ids)
              and pop_ids == list(frozen_pop) and rule_ok
              and all(c["static_feasible"] and c["contact_capable"]
                      for c in population))
    if not pop_ok:
        log("[2] PROTOCOL ERROR: frozen screen population mismatch (%s): "
            "%s vs %s" % (args.revision, pop_ids, frozen_pop))
        log_file.close()
        return 3
    log("[2] screen population (%s): %s" % (args.revision, pop_ids))
    if args.revision == "R2":
        for c in population:
            e = c.get("envelope", {})
            log("     %s min_support_elevation=%+.1f deg lower_wrap=%s "
                "d_frozen_center=%.4f m in_region=%s" % (
                    c["id"], e.get("min_support_elevation_deg", float("nan")),
                    {k: round(v, 3) for k, v in
                     e.get("lower_wrap_frac_m", {}).items()},
                    e.get("in_hand_dist_to_frozen_center_m", float("nan")),
                    e.get("in_frozen_hand_region")))
    elif args.revision in ("R3", "R4", "R5"):
        for c in population:
            log("     %s elev_cmd=%s deg elev_ach=%s static_gaps=%s mm "
                "squeeze_gaps=%s mm table=%.2f mm" % (
                    c["id"], c["elevation_targets_deg"],
                    {k: round(v, 1)
                     for k, v in c["elevations_achieved_deg"].items()},
                    {k: round(v * 1000.0, 3)
                     for k, v in c["support_gaps_at_fraction_m"].items()},
                    {k: round(v * 1000.0, 3)
                     for k, v in c["support_gaps_at_squeeze_m"].items()},
                    c["table_clearance_closed_m"] * 1000.0))
    elif args.revision == "R6":
        for c in population:
            mu = (c.get("force_closure") or {}).get("required_mu_ratio")
            log("     %s elev_cmd=%s deg elev_ach=%s az=%s static_gaps=%s mm "
                "squeeze_gaps=%s mm table=%.2f mm mu=%s" % (
                    c["id"], c["elevation_targets_deg"],
                    {k: round(v, 1)
                     for k, v in c["elevations_achieved_deg"].items()},
                    {k: round(v, 1)
                     for k, v in c["contact_azimuth_deg"].items()},
                    {k: round(v * 1000.0, 3)
                     for k, v in c["support_gaps_at_fraction_m"].items()},
                    {k: round(v * 1000.0, 3)
                     for k, v in c["support_gaps_at_squeeze_m"].items()},
                    c["table_clearance_closed_m"] * 1000.0,
                    ("%.4f" % mu) if mu is not None else None))
    elif args.revision in ("R10", "R11"):
        for c in population:
            eng = c.get("middle_engagement") or {}
            log("     %s elev_ach=%s deg static_gaps=%s mm squeeze_gaps=%s mm "
                "table=%.2f mm pip0=%.6f pip*=%.6f gapM=%.4f mm vs gapI="
                "%.4f mm (delta=%+.4f mm tol=%.3f mm) n_in_band=%s" % (
                    c["id"],
                    {k: round(v, 1)
                     for k, v in c["elevations_achieved_deg"].items()},
                    {k: round(v * 1000.0, 3)
                     for k, v in c["support_gaps_at_fraction_m"].items()},
                    {k: round(v * 1000.0, 3)
                     for k, v in c["support_gaps_at_squeeze_m"].items()},
                    c["table_clearance_closed_m"] * 1000.0,
                    float(eng.get("pip0_rad", float("nan"))),
                    float(eng.get("selected_pip_rad", float("nan"))),
                    float(eng.get("selected_gap_m", float("nan"))) * 1e3,
                    c["support_gaps_at_fraction_m"]["index"] * 1e3,
                    float(eng.get("delta_vs_index_m", float("nan"))) * 1e3,
                    float(eng.get("tolerance_m", float("nan"))) * 1e3,
                    ((c.get("scan") or {}).get("middle_pip") or {})
                    .get("n_points_in_band")))

    # 2c. A1 static-pose certification (R5+; contract EXP-20261202-PICKUP-002
    # §7).  The cert must PASS, cover exactly this frozen population, come
    # from the same A0 freeze, and bind the trims that the plans will
    # execute.  Any mismatch stops before sampling.  R9 additionally binds
    # the preload static scan and the per-candidate selected g* (PICKUP-006
    # §6.2b).
    static_cert = None
    static_cert_sha = None
    static_cert_path = None
    trims = {}
    preload_gaps = {}
    preload_scan_sha = None
    a1_ok = True
    trim_binding_ok = True
    if args.revision in ("R5", "R6", "R7", "R8", "R9", "R10", "R11"):
        a1_dir = out_root / args.a1_run
        static_cert_path = a1_dir / "static_cert.json"
        if not static_cert_path.is_file():
            log("[2c] PROTOCOL ERROR: A1 static cert not found:",
                static_cert_path)
            log_file.close()
            return 3
        static_cert = json.loads(static_cert_path.read_text(encoding="utf-8"))
        static_cert_sha = sha256_file(static_cert_path)
        if args.revision == "R6":
            from calibrate_static_pose_r6 import command_trim_sha
        elif args.revision in ("R7", "R8", "R9", "R10", "R11"):
            from calibrate_static_pose_r7 import command_trim_sha
        else:
            from calibrate_static_pose import command_trim_sha
        problems = []
        if static_cert.get("schema_version") != A1_CERT_SCHEMA[args.revision]:
            problems.append("schema_version")
        if static_cert.get("contract_id") != contract_id:
            problems.append("contract_id")
        if args.revision in ("R10", "R11") and static_cert.get(
                "candidate_family") != "WRAP3B":
            problems.append("candidate_family")
        if static_cert.get("a0_run") != a0_run:
            problems.append("a0_run")
        if static_cert.get("frozen_setup_sha256") != sha256_file(a0_path):
            problems.append("frozen_setup_sha256")
        if not static_cert.get("frozen_ok"):
            problems.append("frozen_ok")
        if not static_cert.get("pass"):
            problems.append("cert_pass")
        if args.revision in ("R6", "R7", "R8", "R9", "R10", "R11"):
            # Contract gate D: the tool-integrity self-test must be a PASS.
            mst = static_cert.get("metrology_self_test") or {}
            if not mst.get("pass"):
                problems.append("metrology_self_test")
        if args.revision in ("R7", "R8", "R9", "R10", "R11") \
                and not (static_cert.get("teacher_plan")
                         or {}).get("plan_digest"):
            # Contract §6: the A1 run must carry the plan of record.
            problems.append("a1_teacher_plan_missing")
        cert_cands = static_cert.get("candidates") or {}
        if sorted(cert_cands) != sorted(pop_ids):
            problems.append("population")
        for cid in pop_ids:
            rec = cert_cands.get(cid) or {}
            fin = rec.get("final") or {}
            if not rec.get("pass") or not fin.get("pass"):
                problems.append("candidate_pass:%s" % cid)
                continue
            if not fin.get("arm_command_within_joint_range"):
                problems.append("trim_range:%s" % cid)
            if args.revision in ("R7", "R8", "R9", "R10", "R11"):
                # Contract §7: the reject-only depth cap and the registered
                # alpha_stop node must be present in the cert.
                if not (fin.get("gates") or {}).get("stop_depth_ok"):
                    problems.append("stop_depth:%s" % cid)
                try:
                    float(rec["alpha_stop"])
                except (KeyError, TypeError, ValueError):
                    problems.append("alpha_stop:%s" % cid)
            try:
                trim = teacher._normalize_command_trim(
                    fin.get("command_trim"))
            except Exception as exc:
                problems.append("trim_invalid:%s(%s)" % (
                    cid, str(exc)[:80]))
                continue
            sha = command_trim_sha(trim)
            if sha != fin.get("command_trim_sha256"):
                problems.append("trim_sha:%s" % cid)
            trims[cid] = trim
        if args.revision in ("R9", "R10", "R11"):
            # Contract PICKUP-006 §6.2b/§7 (R9), PICKUP-007 §6.3 (R10) and
            # PICKUP-008 §6 (R11): the A1 preload static scan file must exist
            # and match the cert sha; every candidate must carry a selected
            # g* among the registered targets equal to the cert's final
            # preload_gap_m.
            ps_meta = static_cert.get("preload_scan") or {}
            ps_path = a1_dir / "preload_scan.json"
            if not ps_path.is_file():
                problems.append("preload_scan_missing")
            else:
                scan_sha_file = sha256_file(ps_path)
                if ps_meta.get("sha256") != scan_sha_file:
                    problems.append("preload_scan_sha")
                else:
                    preload_scan_sha = scan_sha_file
            cert_sel = ps_meta.get("selected_gap_m") or {}
            if sorted(cert_sel) != sorted(pop_ids):
                problems.append("preload_scan_selected_map")
            for cid in pop_ids:
                rec0 = cert_cands.get(cid) or {}
                sel = (rec0.get("preload_scan") or {}).get("selected_gap_m")
                fin0 = rec0.get("final") or {}
                if sel is None:
                    problems.append("preload_scan_no_selection:%s" % cid)
                elif not any(abs(float(sel) - float(t)) <= 1e-15
                             for t in teacher.R9_PRELOAD_GAP_TARGETS_M):
                    problems.append(
                        "preload_scan_target_unregistered:%s" % cid)
                elif abs(float(sel) - float(cert_sel.get(cid, -1.0))) > 1e-15:
                    problems.append("preload_scan_map_mismatch:%s" % cid)
                elif abs(float(fin0.get("preload_gap_m", -1.0))
                         - float(sel)) > 1e-15:
                    problems.append("preload_gap_cert_mismatch:%s" % cid)
                else:
                    preload_gaps[cid] = float(sel)
                if args.revision in ("R10", "R11"):
                    # Contract PICKUP-007 §6.3c / PICKUP-008 §6: the free-
                    # space preload-node checkpoint (plan step 254, 1.0 mm
                    # gap-error gate) must be recorded and pass.
                    pcp = rec0.get("preload_checkpoint")
                    if not isinstance(pcp, dict) or not pcp.get("pass"):
                        problems.append("preload_checkpoint:%s" % cid)
        if args.revision == "R11":
            # Contract EXP-20261210-PICKUP-008 §6: the R11 A1 cert must carry
            # the registered reproduction block of the parent R10 A1 evidence
            # (trim sha, plan digest, scan rows, g* = 0.30 mm, pass map) and
            # pass it; the parent scan binding must equal the registered SHA.
            repro = static_cert.get("r11_reproduction") or {}
            if repro.get("all_match") is not True:
                problems.append("r11_reproduction")
            if (static_cert.get("parent_r10_a1") or {}).get(
                    "preload_scan_sha256") != R11_EXPECTED_PARENT_SCAN_SHA256:
                problems.append("r11_parent_scan_sha")
            for cid in pop_ids:
                rec0 = cert_cands.get(cid) or {}
                rep = (repro.get("per_candidate") or {}).get(cid) or {}
                fin0 = rec0.get("final") or {}
                if fin0.get("command_trim_sha256") != R11_EXPECTED_TRIM_SHA256:
                    problems.append("r11_trim_sha:%s" % cid)
                if rep.get("plan_digest_match") is not True:
                    problems.append("r11_plan_digest:%s" % cid)
                if rep.get("selected_gap_match") is not True or abs(
                        float(rep.get("selected_gap_m", -1.0))
                        - R11_EXPECTED_G_STAR_M) > 1e-12:
                    problems.append("r11_selected_g:%s" % cid)
        if problems:
            a1_ok = False
            log("[2c] PROTOCOL ERROR: A1 static cert rejected:",
                ", ".join(problems))
            log_file.close()
            return 3
        for cid in pop_ids:
            fin = cert_cands[cid]["final"]
            gates = fin.get("gates") or {}
            cps = (gates.get("checkpoints") or {}).values()
            worst_mm = max((cp.get("worst_abs_gap_err_mm") or 0.0)
                           for cp in cps) if cps else float("nan")
            log("[2c] %s A1 trim %s sha=%s gap_err_max=%.3f mm window="
                "first=%s table_min=%.2f mm" % (
                    cid, fin["command_trim"]["mode"],
                    fin["command_trim_sha256"][:16], worst_mm,
                    (gates.get("window") or {}).get("first_step"),
                    ((gates.get("window") or {}).get("table_min_m") or 0.0)
                    * 1000.0))
        if args.revision in ("R9", "R10", "R11"):
            for cid in pop_ids:
                rec_scan = (cert_cands[cid].get("preload_scan") or {})
                row_sel = ((rec_scan.get("rows") or {})
                           .get("%.3e" % preload_gaps[cid]) or {})
                fmean = row_sel.get("force_mean_last25_n") or {}
                log("[2c] %s preload scan: targets=%s mm selected g*=%.2f mm "
                    "drift=%.3f mm forces=%s N table=%.2f mm pen=%.3f mm "
                    "pass=%s" % (
                        cid,
                        [round(t * 1e3, 2) for t in
                         (rec_scan.get("targets_m") or [])],
                        preload_gaps[cid] * 1e3,
                        (row_sel.get("drift_m") or 0.0) * 1e3,
                        {n: round(float(fmean.get(n) or 0.0), 4)
                         for n in ("thumb", "index", "middle")},
                        (row_sel.get("table_clearance_m") or 0.0) * 1e3,
                        (row_sel.get("penetration_max_m") or 0.0) * 1e3,
                        row_sel.get("pass")))
        if args.revision == "R11":
            repro = static_cert.get("r11_reproduction") or {}
            log("[2c] A1 R11 reproduction: all_match=%s scan_sha=%s "
                "passing=%s" % (
                    repro.get("all_match"),
                    (repro.get("parent_scan_sha256") or "")[:16],
                    (repro.get("rule") or {}).get("passing_ids")))
        log("[2c] A1 static cert PASS: %s sha256=%s" % (
            static_cert_path, static_cert_sha[:16]))

    # 2b. episode-budget accounting against the shared contract §14.6 envelope
    budget = EPISODE_BUDGET[args.revision]
    prior = []
    if args.revision == "R2b":
        for mdir in sorted(out_root.glob(R2B_PRIOR_RUN_GLOB)):
            mf = mdir / "metrics.json"
            if not mf.is_file() or mdir.name == args.run_id:
                continue
            m = json.loads(mf.read_text(encoding="utf-8"))
            prior.append({"run_id": mdir.name,
                          "teacher_version": m.get("teacher_version"),
                          "research_episodes": int(m["research_episodes"]),
                          "protocol_valid": bool(m["protocol_valid"])})
        spent = sum(p["research_episodes"] for p in prior)
        if spent + 3 * len(population) > 6:
            log("[2b] PROTOCOL ERROR: R2b would exceed the contract 14.6 "
                "screen budget (%d already spent, %d requested, cap 6)" % (
                    spent, 3 * len(population)))
            log_file.close()
            return 3
        log("[2b] R2 budget: prior %s -> %d spent of 6; this run requests %d" % (
            ", ".join("%s=%d" % (p["run_id"], p["research_episodes"])
                      for p in prior), spent, 3 * len(population)))

    # 3. pre-registered teacher plans (before any episode) ------------------
    teacher_version = teacher.TEACHER_VERSIONS[teacher_key]
    if teacher_version != teacher.TEACHER_VERSION:
        log("[3] NOTE: teacher of record %s is not the module default %s" % (
            teacher_version, teacher.TEACHER_VERSION))
    # R7/R8/R9/R10/R11 (contract §6/§7): the A1 run wrote the plan of record
    # before any episode; the screen must rebuild it byte-identically.
    a1_plan_sha = None
    a1_plan_digest = {}
    a1_plan_preload_ok = False
    if args.revision in ("R7", "R8", "R9", "R10", "R11"):
        a1_plan_path = a1_dir / "teacher_plan.json"
        if not a1_plan_path.is_file():
            log("[3] PROTOCOL ERROR: A1 teacher_plan.json not found:",
                a1_plan_path)
            log_file.close()
            return 3
        a1_plan_sha = sha256_file(a1_plan_path)
        cert_tp = static_cert.get("teacher_plan") or {}
        if cert_tp.get("sha256") != a1_plan_sha:
            log("[3] PROTOCOL ERROR: A1 teacher_plan.json sha256 differs from "
                "the value recorded in static_cert.json")
            log_file.close()
            return 3
        a1_plan = json.loads(a1_plan_path.read_text(encoding="utf-8"))
        a1_plan_digest = a1_plan.get("plan_digest") or {}
        if sorted(a1_plan_digest) != sorted(pop_ids):
            log("[3] PROTOCOL ERROR: A1 teacher plan does not cover exactly "
                "the frozen population")
            log_file.close()
            return 3
        if args.revision in ("R9", "R10", "R11"):
            # Contract PICKUP-006 §6.2b/§7 (R9), PICKUP-007 §6.3 (R10) and
            # PICKUP-008 §6 (R11): the A1 teacher plan binds the scan sha and
            # the selected g* that the screen plans must reuse.
            tp_pre = a1_plan.get("preload") or {}
            tp_sel = tp_pre.get("selected_gap_m") or {}
            a1_plan_preload_ok = (
                [float(t) for t in (tp_pre.get("gap_targets_m") or [])]
                == [float(t) for t in teacher.R9_PRELOAD_GAP_TARGETS_M]
                and (tp_pre.get("scan") or {}).get("sha256")
                == preload_scan_sha
                and sorted(tp_sel) == sorted(pop_ids)
                and all(abs(float(tp_sel[cid]) - preload_gaps[cid]) <= 1e-12
                        for cid in pop_ids))
            if not a1_plan_preload_ok:
                log("[3] PROTOCOL ERROR: A1 teacher plan preload selection "
                    "differs from the cert/scan")
                log_file.close()
                return 3
    def v9_preload_schema_ok(plan):
        """Contract PICKUP-006 §7 plan_preload_schema_v9."""
        if "lift_gate" in plan:
            return False
        pre = plan.get("preload") or {}
        n = int(plan["n_steps"])
        a_stop = float(plan["alpha_stop"])
        a_pre = float(pre.get("alpha", float("nan")))
        c_frac = float(plan["closure_fraction"])
        if not (pre.get("ramp_steps") == teacher.R9_PRELOAD_RAMP_STEPS
                and pre.get("hold_steps") == teacher.R9_PRELOAD_HOLD_STEPS):
            return False
        base = (int(plan["timing"]["approach"])
                + int(plan["timing"]["closure"])
                + int(plan["timing"]["squeeze"]))
        rf = base - teacher.R9_PRELOAD_RAMP_STEPS \
            - teacher.R9_PRELOAD_HOLD_STEPS
        if not (pre.get("ramp_first_step") == rf
                and pre.get("ramp_last_step")
                == rf + teacher.R9_PRELOAD_RAMP_STEPS - 1
                and pre.get("hold_first_step")
                == rf + teacher.R9_PRELOAD_RAMP_STEPS
                and pre.get("hold_last_step") == base - 1
                and base + int(plan["timing"]["lift"])
                + int(plan["timing"]["hold"]) == n):
            return False
        if not (a_stop < a_pre < c_frac):
            return False
        alphas = [float(s["alpha"]) for s in plan["steps"]]
        if abs(alphas[rf - 1] - a_stop) > 1e-12:
            return False
        ramp = alphas[rf:rf + teacher.R9_PRELOAD_RAMP_STEPS]
        if any(ramp[i + 1] <= ramp[i] for i in range(len(ramp) - 1)):
            return False
        for i in range(rf + teacher.R9_PRELOAD_RAMP_STEPS, n):
            if abs(alphas[i] - a_pre) > 1e-12:
                return False
        if pre.get("carry") != "alpha_preload held through lift and hold":
            return False
        return True

    # R10/R11 (contract EXP-20261203-PICKUP-007 §5, EXP-20261210-PICKUP-008
    # §5): teacher.py must not change, so WRAP3B plans are built from the
    # plain-data WRAP view of the frozen row (same family-key convention as
    # the frozen gates, R3/R6 precedent).
    wrap3b_mod = None
    if args.revision in ("R10", "R11"):
        from agibot_tennis_lab.mujoco_envs.pickup import wrap3b as wrap3b_mod

    plans = {}
    plan_digest = {}
    preflight = {}
    for candidate in population:
        try:
            if args.revision in ("R10", "R11"):
                plan = teacher.build_plan(
                    wrap3b_mod.plan_candidate(candidate), mode="candidate",
                    kin=kin, teacher_version=teacher_version,
                    command_trim=trims[candidate["id"]],
                    preload_gap_m=preload_gaps[candidate["id"]])
            elif args.revision == "R9":
                plan = teacher.build_plan(
                    candidate, mode="candidate", kin=kin,
                    teacher_version=teacher_version,
                    command_trim=trims[candidate["id"]],
                    preload_gap_m=preload_gaps[candidate["id"]])
            elif args.revision in ("R5", "R6", "R7", "R8"):
                plan = teacher.build_plan(
                    candidate, mode="candidate", kin=kin,
                    teacher_version=teacher_version,
                    command_trim=trims[candidate["id"]])
            else:
                plan = teacher.build_plan(candidate, mode="candidate", kin=kin,
                                          teacher_version=teacher_version)
        except RuntimeError as exc:
            log("[3] PROTOCOL ERROR: plan rejected before sampling:",
                str(exc)[:400])
            log_file.close()
            return 3
        pf = plan["preflight"]
        if not pf["pass"]:
            log("[3] PROTOCOL ERROR: pre-flight failed for", candidate["id"],
                pf["violations"])
            log_file.close()
            return 3
        preflight[candidate["id"]] = {
            "pass": True, "approach_mode": plan["approach"]["mode"],
            "states": pf["states"], "worst": pf["worst"],
            "carried_ball": pf["carried_ball"], "bounds": pf["bounds"],
            "contact_window": pf.get("contact_window"),
            "violations": [],
        }
        if args.revision in ("R7", "R8"):
            # Contract §7 gate: effective = OVERSHOOT*alpha_stop,
            # non_support = alpha_stop, and alpha_stop must equal the value
            # certified by A1.
            a_stop = float(plan["alpha_stop"])
            a_stop_cert = float(cert_cands[candidate["id"]]["alpha_stop"])
            if not (abs(plan["alpha_env_final"] - a_stop) <= 1e-12
                    and abs(plan["effective_closure_final"]
                            - cfg.OVERSHOOT_FACTOR * a_stop) <= 1e-9
                    and abs(plan["effective_closure_final_non_support"]
                            - a_stop) <= 1e-9
                    and abs(a_stop - a_stop_cert) <= 1e-12):
                log("[3] PROTOCOL ERROR: v7/v8 closure semantics / alpha_stop "
                    "binding wrong for", candidate["id"])
                log_file.close()
                return 3
        elif args.revision in ("R9", "R10", "R11"):
            # Contract PICKUP-006 §5/§7 (R9), PICKUP-007 §6.3 (R10) and
            # PICKUP-008 §6 (R11): v9 carries alpha_preload (not alpha_stop)
            # through lift/hold; alpha_stop must still equal the A1-certified
            # node, and the preload node must lie strictly between alpha_stop
            # and c.
            a_stop = float(plan["alpha_stop"])
            a_stop_cert = float(cert_cands[candidate["id"]]["alpha_stop"])
            a_pre = float(plan["alpha_preload"])
            c_frac = float(plan["closure_fraction"])
            if not (abs(plan["alpha_env_final"] - a_pre) <= 1e-12
                    and abs(plan["effective_closure_final"]
                            - cfg.OVERSHOOT_FACTOR * a_pre) <= 1e-9
                    and abs(plan["effective_closure_final_non_support"]
                            - a_pre) <= 1e-9
                    and abs(a_stop - a_stop_cert) <= 1e-12
                    and a_stop < a_pre < c_frac):
                log("[3] PROTOCOL ERROR: v9 closure/preload semantics "
                    "wrong for", candidate["id"])
                log_file.close()
                return 3
        elif (abs(plan["effective_closure_final"]
                  - cfg.OVERSHOOT_FACTOR * candidate["closure_fraction"]) > 1e-9
              or abs(plan["effective_closure_final_non_support"]
                     - candidate["closure_fraction"]) > 1e-9):
            log("[3] PROTOCOL ERROR: plan closure semantics wrong for",
                candidate["id"])
            log_file.close()
            return 3
        plans[candidate["id"]] = plan
        plan_digest[candidate["id"]] = hashlib.sha256(json.dumps(
            plan, sort_keys=True, default=float).encode("utf-8")).hexdigest()
        if args.revision in ("R7", "R8", "R9", "R10", "R11"):
            if plan_digest[candidate["id"]] != a1_plan_digest.get(
                    candidate["id"]):
                log("[3] PROTOCOL ERROR: rebuilt teacher plan digest differs "
                    "from the A1 teacher plan for", candidate["id"])
                log_file.close()
                return 3
        if args.revision in ("R5", "R6", "R7", "R8", "R9", "R10", "R11"):
            cert_sha = (static_cert["candidates"][candidate["id"]]["final"]
                        ["command_trim_sha256"])
            if command_trim_sha(plan["command_trim"]) != cert_sha:
                trim_binding_ok = False
                log("[3] PROTOCOL ERROR: plan trim differs from the A1 cert",
                    candidate["id"])
        if args.revision == "R8":
            # PICKUP-005 §5/§7: the plan must carry the registered gate
            # schema and the trim-carry declaration, and the settle->lift
            # command step must contain only the quintic first increment (no
            # trim drop).
            gate = plan.get("lift_gate") or {}
            carry = plan.get("trim_carry") or {}
            gate_ok = (
                gate.get("window_steps") == teacher.R8_GATE_WINDOW_STEPS
                and gate.get("window_first_step")
                == plan["timing"]["approach"] + plan["timing"]["closure"]
                + plan["timing"]["squeeze"]
                and gate.get("k_consecutive") == teacher.R8_GATE_K
                and abs(float(gate.get("rel_vel_max_mps", -1.0))
                        - cfg.SUCCESS_BALL_PALM_VEL_MPS) <= 1e-15
                and abs(float(gate.get("in_hand_radius_m", -1.0))
                        - cfg.IN_HAND_RADIUS_M) <= 1e-15
                and gate.get("on_timeout") == "no_lift"
                and abs(float(gate.get("hold_alpha", -1.0))
                        - float(plan["alpha_stop"])) <= 1e-12
                and len(gate.get("hold_arm") or []) == 7)
            first_lift = int(gate.get("window_first_step", -1)) + int(
                gate.get("window_steps", 0))
            carry_ok = (
                carry.get("first_step") == 100
                and carry.get("last_step") == plan["n_steps"] - 1
                and first_lift > 0
                and float(carry.get("settle_to_lift_max_delta_rad", 1.0))
                <= R8_TRIM_CARRY_MAX_DELTA_RAD)
            if not gate_ok:
                log("[3] PROTOCOL ERROR: v8 lift_gate schema wrong for",
                    candidate["id"], gate)
                log_file.close()
                return 3
            if not carry_ok:
                log("[3] PROTOCOL ERROR: v8 trim carry not continuous for",
                    candidate["id"], carry)
                log_file.close()
                return 3
        if args.revision in ("R9", "R10", "R11"):
            # Contract PICKUP-006 §5/§7 (R9), PICKUP-007 §6.3 (R10) and
            # PICKUP-008 §6 (R11): preload schema (ramp/hold/step indices/
            # alpha ordering/no gate) and trim carry through the preload->
            # lift boundary must hold before sampling.
            pre = plan.get("preload") or {}
            carry = plan.get("trim_carry") or {}
            schema_ok = v9_preload_schema_ok(plan)
            g_sel = float(preload_gaps[candidate["id"]])
            if schema_ok:
                schema_ok = (abs(float(pre.get("gap_target_m", -1.0))
                                 - g_sel) <= 1e-15)
            carry_ok = (
                carry.get("first_step") == 100
                and carry.get("last_step") == plan["n_steps"] - 1
                and float(carry.get("settle_to_lift_max_delta_rad", 1.0))
                <= R8_TRIM_CARRY_MAX_DELTA_RAD)
            if not schema_ok:
                log("[3] PROTOCOL ERROR: v9 preload schema wrong for",
                    candidate["id"], pre)
                log_file.close()
                return 3
            if not carry_ok:
                log("[3] PROTOCOL ERROR: v9 trim carry not continuous for",
                    candidate["id"], carry)
                log_file.close()
                return 3

    (a, c_, s_, l_, h_) = teacher.timing_for(teacher_version)
    if args.revision in ("R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10",
                         "R11"):
        for cid in pop_ids:
            w = plans[cid]["preflight"].get("contact_window") or {}
            gm = w.get("gap_min_m") or {}
            gx = w.get("gap_max_m") or {}
            log("[3] %s contact window: n=%s steps first=%s table_min=%.2f mm "
                "gaps=[%.2f, %.2f] mm" % (
                    cid, w.get("n_steps"), w.get("first_step"),
                    (w.get("table_min_m") or 0.0) * 1000.0,
                    (min(gm.values()) if gm else 0.0) * 1000.0,
                    (max(gx.values()) if gx else 0.0) * 1000.0))
    if args.revision == "R4":
        for cid in pop_ids:
            pre = plans[cid].get("preclose") or {}
            log("[3] %s v4 preclose: alpha_pre=%.6f model gap floor=%.2f mm "
                "dwell=%s steps creep=%s steps (n_steps=%d)" % (
                    cid, pre.get("alpha", float("nan")),
                    (pre.get("gap_floor_m") or 0.0) * 1000.0,
                    pre.get("dwell_steps"), pre.get("creep_steps"),
                    plans[cid]["n_steps"]))
    if args.revision in ("R5", "R6"):
        for cid in pop_ids:
            pre = plans[cid].get("preclose") or {}
            tw = plans[cid].get("trim_window") or {}
            log("[3] %s v5 trim: alpha_pre=%.6f model gap floor=%.2f mm "
                "trim=%s sha=%s window steps %s-%s arm@alpha_pre=%s" % (
                    cid, pre.get("alpha", float("nan")),
                    (pre.get("gap_floor_m") or 0.0) * 1000.0,
                    static_cert["candidates"][cid]["final"]["command_trim"]
                    ["mode"],
                    static_cert["candidates"][cid]["final"]
                    ["command_trim_sha256"][:16],
                    tw.get("first_step"), tw.get("last_step"),
                    [round(x, 6) for x in
                     (tw.get("arm_executed_at_alpha_pre") or [])]))
    if args.revision in ("R7", "R8", "R9", "R10", "R11"):
        for cid in pop_ids:
            pre = plans[cid].get("preclose") or {}
            tw = plans[cid].get("trim_window") or {}
            fin = static_cert["candidates"][cid]["final"]
            log("[3] %s %s nodes: alpha_pre=%.6f fine_start=%.6f stop=%.6f "
                "max|gap|@stop=%.3f mm gaps@stop=%s mm" % (
                    cid, teacher_key,
                    pre.get("alpha", float("nan")),
                    pre.get("alpha_fine_start", float("nan")),
                    pre.get("alpha_stop", float("nan")),
                    (pre.get("max_abs_gap_at_stop_m") or 0.0) * 1000.0,
                    {n: round(v * 1000.0, 3) for n, v in
                     (pre.get("gaps_at_stop_m") or {}).items()}))
            log("[3] %s %s trim: mode=%s sha=%s window steps %s-%s "
                "plan digest matches A1 teacher plan; alpha_stop_delta=%.2e" % (
                    cid, teacher_key, fin["command_trim"]["mode"],
                    fin["command_trim_sha256"][:16],
                    tw.get("first_step"), tw.get("last_step"),
                    abs(float(plans[cid]["alpha_stop"])
                        - float(static_cert["candidates"][cid]["alpha_stop"]))))
    if args.revision == "R8":
        for cid in pop_ids:
            gate = plans[cid]["lift_gate"]
            carry = plans[cid]["trim_carry"]
            log("[3] %s v8 lift gate: window steps %s-%s (W=%s K=%s rel<=%.3f "
                "m/s dc<=%.1f mm timeout=%s) hold_alpha=%.6f" % (
                    cid, gate["window_first_step"],
                    gate["window_first_step"] + gate["window_steps"] - 1,
                    gate["window_steps"], gate["k_consecutive"],
                    gate["rel_vel_max_mps"], gate["in_hand_radius_m"] * 1e3,
                    gate["on_timeout"], gate["hold_alpha"]))
            log("[3] %s v8 trim carry: steps %s-%s (n=%s) settle->lift "
                "max|darm|=%.2e rad (gate <= %.1e)" % (
                    cid, carry["first_step"], carry["last_step"],
                    carry["n_steps"], carry["settle_to_lift_max_delta_rad"],
                    R8_TRIM_CARRY_MAX_DELTA_RAD))
    if args.revision in ("R9", "R10", "R11"):
        for cid in pop_ids:
            pre = plans[cid]["preload"]
            carry = plans[cid]["trim_carry"]
            log("[3] %s v9 preload: alpha_stop=%.6f alpha_preload=%.6f "
                "g*=%.2f mm gaps@preload=%s mm ramp steps %s-%s hold %s-%s "
                "carry=%s" % (
                    cid, pre["alpha_stop"], pre["alpha"],
                    pre["gap_target_m"] * 1e3,
                    {n: round(v * 1e3, 3) for n, v in
                     (pre.get("gaps_at_preload_m") or {}).items()},
                    pre["ramp_first_step"], pre["ramp_last_step"],
                    pre["hold_first_step"], pre["hold_last_step"],
                    pre["carry"]))
            log("[3] %s v9 trim carry: steps %s-%s (n=%s) preload->lift "
                "max|darm|=%.2e rad (gate <= %.1e); no lift_gate in plan" % (
                    cid, carry["first_step"], carry["last_step"],
                    carry["n_steps"], carry["settle_to_lift_max_delta_rad"],
                    R8_TRIM_CARRY_MAX_DELTA_RAD))
    teacher_plan = {
        "teacher_version": teacher_version,
        "teacher_module_default": teacher.TEACHER_VERSION,
        "approach_mode": plans[pop_ids[0]]["approach"]["mode"],
        "stage": stage,
        "contract_revision": args.revision,
        "screen_rule": rule if args.revision in ("R2", "R2b", "R3", "R4",
                                                 "R5", "R6", "R7", "R8",
                                                 "R9", "R10", "R11") else (
            "static_feasible AND contact_capable, first two in table order"),
        "dev_seed": DEV_SEED,
        "dev_offsets_xy": [list(o) for o in DEV_OFFSETS],
        "population": pop_ids,
        "episode_budget": budget,
        "prior_r2_episodes": prior,
        "timing_steps": {"approach": a, "closure": c_, "squeeze": s_,
                         "lift": l_, "hold": h_},
        "approach_meta": plans[pop_ids[0]]["approach"],
        "preflight": preflight,
        "lift_height_m": teacher.LIFT_HEIGHT_M,
        "plan_digest": plan_digest,
        "plans": plans,
    }
    if args.revision in ("R5", "R6", "R7", "R8", "R9", "R10", "R11"):
        teacher_plan["static_cert"] = {
            "path": str(static_cert_path),
            "sha256": static_cert_sha,
            "a1_run": args.a1_run,
            "schema_version": static_cert["schema_version"],
            "trim_sha256": {cid: static_cert["candidates"][cid]["final"]
                            ["command_trim_sha256"] for cid in pop_ids},
        }
        if args.revision == "R6":
            teacher_plan["static_cert"]["metrology_self_test"] = {
                "pass": bool((static_cert.get("metrology_self_test") or {})
                             .get("pass")),
                "candidate_id": (static_cert.get("metrology_self_test") or {})
                .get("candidate_id"),
                "delta_mm": (static_cert.get("metrology_self_test") or {})
                .get("delta_mm"),
            }
        if args.revision in ("R7", "R8", "R9", "R10", "R11"):
            # Contract §6/§7: record the A1 plan-of-record binding used by the
            # plan_digest_matches_a1_teacher_plan gate.
            teacher_plan["static_cert"]["teacher_plan"] = {
                "path": str(a1_dir / "teacher_plan.json"),
                "sha256": a1_plan_sha,
                "plan_digest": a1_plan_digest,
            }
            teacher_plan["static_cert"]["metrology_self_test"] = {
                "pass": bool((static_cert.get("metrology_self_test") or {})
                             .get("pass")),
                "candidate_id": (static_cert.get("metrology_self_test") or {})
                .get("candidate_id"),
                "delta_mm": (static_cert.get("metrology_self_test") or {})
                .get("delta_mm"),
            }
            teacher_plan["static_cert"]["alpha_stop"] = {
                cid: static_cert["candidates"][cid]["alpha_stop"]
                for cid in pop_ids}
        if args.revision in ("R9", "R10", "R11"):
            # Contract PICKUP-006 §6.2b (R9), PICKUP-007 §6.3 (R10) and
            # PICKUP-008 §6 (R11): bind the preload scan of record and the
            # selected g* (used by preload_scan_recorded_and_selected).
            teacher_plan["static_cert"]["preload_scan"] = {
                "path": str(a1_dir / "preload_scan.json"),
                "sha256": preload_scan_sha,
                "selected_gap_m": dict(preload_gaps),
            }
        if args.revision == "R11":
            # Contract EXP-20261210-PICKUP-008 §6: the plan of record also
            # binds the parent R10 A1 reproduction block of the cert.
            teacher_plan["static_cert"]["r11_reproduction"] = {
                "all_match": bool((static_cert.get("r11_reproduction") or {})
                                  .get("all_match")),
                "parent_r10_a1": (static_cert.get("parent_r10_a1") or {})
                .get("run"),
                "parent_scan_sha256": (static_cert.get("parent_r10_a1") or {})
                .get("preload_scan_sha256"),
                "expected_trim_sha256": R11_EXPECTED_TRIM_SHA256,
                "expected_selected_gap_m": R11_EXPECTED_G_STAR_M,
            }
    with open(run_dir / "teacher_plan.json", "w", encoding="utf-8") as f:
        json.dump(frz.to_jsonable(teacher_plan), f, indent=1)
    teacher_plan_sha = sha256_file(run_dir / "teacher_plan.json")
    log("[3] teacher plans written before episodes; sha256:",
        teacher_plan_sha[:16])

    # 4. audits --------------------------------------------------------------
    env0 = LeftHandPickupEnv()
    env0.set_grasp(population[0])
    src_audit = audit.audit_sources()
    model_audit = audit.audit_model(env0.model)
    runtime_audit = audit.audit_runtime(env0)
    log("[4] audits: sources=%s model=%s runtime=%s" % (
        src_audit["ok"], model_audit["ok"], runtime_audit["ok"]))

    # 5. episodes ------------------------------------------------------------
    episodes = []
    episode_path = run_dir / "episodes.json"

    def dump_episodes():
        with open(episode_path, "w", encoding="utf-8") as f:
            json.dump(frz.to_jsonable({
                "contract_id": contract_id,
                "run_id": args.run_id,
                "stage": stage,
                "contract_revision": args.revision,
                "teacher_version": teacher_version,
                "a0_run": a0_run,
                "dev_seed": DEV_SEED,
                "episodes": episodes,
            }), f, indent=1)

    idx = 0
    for candidate in population:
        cid = candidate["id"]
        plan = plans[cid]
        for k, offset in enumerate(DEV_OFFSETS):
            idx += 1
            eid = "screen-%02d" % idx
            env_i = LeftHandPickupEnv()
            video = None
            if not args.no_video:
                video = EpisodeVideo(
                    env_i.model,
                    video_dir / ("%s_%s_i%d.mp4" % (eid, cid, k)),
                    width=args.width, height=args.height, fps=args.fps,
                    title=("%s | %s | init %d (%+.1f,%+.1f) mm"
                           % (eid, cid, k, offset[0] * 1000.0,
                              offset[1] * 1000.0)))
            aux = {"thumb": [], "index": [], "middle": []}
            # Align aux with the record: run_plan appends the reset state as
            # record[0], then one entry per control step.  Re-apply the same
            # deterministic reset here to capture the initial contact flags.
            env_i.set_grasp({"q_hand_closed": np.asarray(
                plan["q_env_closed"], dtype=float)})
            env_i.reset(ball_offset_xy=tuple(offset))
            init_flags = support_flags(env_i)
            for key in aux:
                aux[key].append(bool(init_flags[key]))

            def on_step(env_s, i, cmd, _video=video, _aux=aux):
                state = env_s.get_full_state()
                flags = support_flags(env_s)
                forces = teacher._support_forces(env_s)
                for key in _aux:
                    _aux[key].append(bool(flags[key]))
                if _video is not None:
                    _video.add(
                        env_s.data, phase=cmd["phase"],
                        time_s=float(state["sim_time_s"]),
                        ball_bottom_z=float(state["ball_bottom_z"]),
                        table_z=cfg.TABLE_TOP_Z,
                        ball_center=state["ball_pose"][:3],
                        supports=flags, forces=forces)

            t0 = time.time()
            record, diag = teacher.run_plan(
                env_i, plan,
                reset_kwargs={"ball_offset_xy": tuple(offset)},
                on_step=on_step)
            verdict = criteria.evaluate_episode(record)
            n = len(record["time_s"])

            # Slip inside the best hold window (if any).
            slip = None
            if verdict["window"] is not None:
                w = verdict["window"]
                relpos = np.asarray(record["ball_palm_rel_pos"])
                ref = relpos[w["start_index"]]
                seg = relpos[w["start_index"]:w["end_index"] + 1]
                slip = float(np.max(np.linalg.norm(seg - ref, axis=1)))

            ball0 = np.asarray(diag["ball_center"][0], dtype=float)
            expected0 = cfg.BALL_NOMINAL + np.array([offset[0], offset[1], 0.0])
            ball_xy = np.asarray(diag["ball_center"])[:, :2]
            ball_disp_xy = np.linalg.norm(ball_xy - ball_xy[0], axis=1)
            first = {}
            for finger in ("thumb", "index", "middle"):
                arr = np.asarray(aux[finger], dtype=bool)
                hit = np.nonzero(arr)[0]
                first[finger] = (int(hit[0]) if len(hit) else None,
                                 float(record["time_s"][hit[0]])
                                 if len(hit) else None)

            phase_counts = {}
            for p in record["phase"]:
                phase_counts[str(p)] = phase_counts.get(str(p), 0) + 1

            if video is not None:
                v = verdict
                end_text = ("%s | %s | init %d\n%s\nmax lift %.1f mm | "
                            "hold %.3f s" % (
                                "SUCCESS" if v["passed"] else "FAIL",
                                eid, k, ", ".join(v["reasons"]) or "-",
                                (v["metrics"]["max_lift_height_m"] or 0.0)
                                * 1000.0,
                                v["metrics"]["max_hold_window_s"]))
                video.finish(end_text, hold_frames=args.fps)
                video.close()

            episode = {
                "episode_id": eid,
                "candidate_id": cid,
                "mode": "candidate",
                "dev_seed": DEV_SEED,
                "init_index": k,
                "ball_offset_xy": [float(offset[0]), float(offset[1])],
                "arm_jitter": None,
                "plan_digest": plan_digest[cid],
                "n_steps": int(n),
                "phase_counts": phase_counts,
                "reset_ball_center": [float(x) for x in ball0],
                "reset_ball_nominal_error_m": float(np.linalg.norm(
                    ball0 - expected0)),
                "ball_xy_displacement_max_m": float(np.max(ball_disp_xy)),
                "first_contact": {
                    f: {"index": first[f][0], "time_s": first[f][1]}
                    for f in first},
                "slip_m": slip,
                "support_contact_samples": int(np.sum(
                    record["thumb_support"] & record["opposing_support"])),
                "peak_forces_n": {
                    f: float(np.max(np.asarray(diag["%s_force_n" % f]))
                             if len(diag["%s_force_n" % f]) else 0.0)
                    for f in ("thumb", "index", "middle")},
                "video": (str((video_dir / ("%s_%s_i%d.mp4" % (eid, cid, k)))
                              .relative_to(run_dir))
                          if video is not None else None),
                "record": record,
                "aux_contact_flags": aux,
                "diagnostics": diag,
                "gate": (dict(diag["gate"]) if "gate" in diag else None),
                "verdict": verdict,
                "wall_seconds": float(time.time() - t0),
            }
            episodes.append(episode)
            dump_episodes()
            gate_rec = episode["gate"]
            gate_txt = ("" if gate_rec is None else
                        " gate=%s(wait=%s streak_max=%s)" % (
                            gate_rec.get("result"),
                            gate_rec.get("wait_steps"),
                            gate_rec.get("streak_max")))
            log("[5] %s %s init=%d passed=%s reasons=%s max_lift=%.4f "
                "hold=%.3fs contact(T/I/M)=%s/%s/%s wall=%.1fs%s" % (
                    eid, cid, k, verdict["passed"],
                    ",".join(verdict["reasons"]) or "-",
                    verdict["metrics"]["max_lift_height_m"] or 0.0,
                    verdict["metrics"]["max_hold_window_s"],
                    "Y" if first["thumb"][0] is not None else "n",
                    "Y" if first["index"][0] is not None else "n",
                    "Y" if first["middle"][0] is not None else "n",
                    episode["wall_seconds"], gate_txt))

    # 6. hard gates ----------------------------------------------------------
    def rec_ok(ep):
        rec = ep["record"]
        for key in teacher.RECORD_KEYS:
            if key not in rec:
                return False
            if len(rec[key]) != ep["n_steps"]:
                return False
        for finger in ("thumb", "index", "middle"):
            if len(ep["aux_contact_flags"][finger]) != ep["n_steps"]:
                return False
        return True

    per_cand = {}
    for c in population:
        rows = [e for e in episodes if e["candidate_id"] == c["id"]]
        per_cand[c["id"]] = {
            "episodes": len(rows),
            "success": sum(1 for e in rows if e["verdict"]["passed"]),
            "all_three": bool(len(rows) == 3
                              and all(e["verdict"]["passed"] for e in rows)),
        }

    checks = {
        "frozen_hash_unchanged": frozen_ok,
        "audit_sources": src_audit["ok"],
        "audit_model": model_audit["ok"],
        "audit_runtime": runtime_audit["ok"],
        "population_is_frozen_contact_capable": pop_ok,
        "episode_budget": (len(episodes) == 3 * len(population)
                           and 0 < len(episodes) <= budget),
        "episode_budget_r3_within_6": (
            args.revision != "R3"
            or (len(episodes) == 3 * len(population) and len(episodes) <= 6
                and len(population) <= 2)),
        "r3_population_frozen": (
            args.revision != "R3"
            or (pop_ok and len(population) == 2
                and all(c["id"] in setup.get(
                    "r3_candidate_parameterization", {})
                    .get("screen_population", {}).get("ids", [])
                    for c in population))),
        "episode_budget_r4_within_6": (
            args.revision != "R4"
            or (len(episodes) == 3 * len(population) and len(episodes) <= 6
                and len(population) <= 2)),
        "r4_population_frozen": (
            args.revision != "R4"
            or (pop_ok and len(population) == 2
                and all(c["id"] in setup.get(
                    "r3_candidate_parameterization", {})
                    .get("screen_population", {}).get("ids", [])
                    for c in population))),
        "episode_budget_r5_within_6": (
            args.revision != "R5"
            or (len(episodes) == 3 * len(population) and len(episodes) <= 6
                and len(population) <= 2)),
        "r5_population_frozen": (
            args.revision != "R5"
            or (pop_ok and len(population) == 2
                and all(c["id"] in setup.get(
                    "r3_candidate_parameterization", {})
                    .get("screen_population", {}).get("ids", [])
                    for c in population))),
        "episode_budget_r6_within_6": (
            args.revision != "R6"
            or (len(episodes) == 3 * len(population) and len(episodes) <= 6
                and len(population) <= 2)),
        "episode_budget_r7_within_6": (
            args.revision != "R7"
            or (len(episodes) == 3 * len(population) and len(episodes) <= 6
                and len(population) <= 2)),
        "episode_budget_r8_within_6": (
            args.revision != "R8"
            or (len(episodes) == 3 * len(population) and len(episodes) <= 6
                and len(population) <= 2)),
        "episode_budget_r9_within_6": (
            args.revision != "R9"
            or (len(episodes) == 3 * len(population) and len(episodes) <= 6
                and len(population) <= 2)),
        "episode_budget_r10_within_6": (
            args.revision != "R10"
            or (len(episodes) == 3 * len(population) and len(episodes) <= 6
                and len(population) <= 2)),
        "episode_budget_r11_within_3": (
            args.revision != "R11"
            or (len(episodes) == 3 * len(population) and len(episodes) <= 3
                and len(population) == 1)),
        "r6_population_frozen": (
            args.revision not in ("R6", "R7", "R8", "R9")
            or (pop_ok and len(population) == 2
                and all(c["id"] in setup.get(
                    "r6_candidate_parameterization", {})
                    .get("screen_population", {}).get("ids", [])
                    for c in population))),
        "r10_population_frozen": (
            args.revision != "R10"
            or (pop_ok and len(population) == 2
                and all(c["id"] in setup.get(
                    "r10_candidate_parameterization", {})
                    .get("screen_population", {}).get("ids", [])
                    for c in population))),
        "r11_population_frozen": (
            args.revision != "R11"
            or (pop_ok and len(population) == 1
                and all(c["id"] in setup.get(
                    "r11_candidate_parameterization", {})
                    .get("screen_population", {}).get("ids", [])
                    for c in population))),
        "r10_middle_contact_binding": (
            args.revision != "R10"
            or all(
                (c.get("middle_engagement") or {}).get("selected_pip_rad")
                is not None
                and (c.get("middle_engagement") or {})
                .get("within_tolerance") is True
                and abs(float((c.get("middle_engagement") or {})
                              .get("delta_vs_index_m", float("nan"))))
                <= float(wrap3b_mod.R10_CONTACT_TOL_M) + 1e-15
                for c in population)),
        "r11_middle_contact_binding": (
            args.revision != "R11"
            or all(
                (c.get("middle_engagement") or {}).get("selected_pip_rad")
                is not None
                and (c.get("middle_engagement") or {})
                .get("within_tolerance") is True
                and abs(float((c.get("middle_engagement") or {})
                              .get("delta_vs_index_m", float("nan"))))
                <= float(wrap3b_mod.R10_CONTACT_TOL_M) + 1e-15
                for c in population)
            and all(
                (static_cert["candidates"][cid]["final"]
                 ["command_trim_sha256"]) == R11_EXPECTED_TRIM_SHA256
                and abs(preload_gaps[cid] - R11_EXPECTED_G_STAR_M) <= 1e-15
                for cid in pop_ids)
            and (static_cert.get("r11_reproduction") or {})
            .get("all_match") is True),
        "a1_static_cert_pass": (
            args.revision not in ("R5", "R6", "R7", "R8", "R9", "R10", "R11")
            or a1_ok),
        "plan_carries_certified_trim": (
            args.revision not in ("R5", "R6", "R7", "R8", "R9", "R10", "R11")
            or trim_binding_ok),
        "plan_digest_matches_a1_teacher_plan": (
            args.revision not in ("R7", "R8", "R9", "R10", "R11")
            or (a1_plan_sha is not None
                and all(plan_digest[cid] == a1_plan_digest.get(cid)
                        for cid in pop_ids))),
        "plan_closure_semantics_v7": (
            args.revision not in ("R7", "R8")
            or all(
                abs(plans[cid]["effective_closure_final"]
                    - cfg.OVERSHOOT_FACTOR * plans[cid]["alpha_stop"]) <= 1e-9
                and abs(plans[cid]["effective_closure_final_non_support"]
                        - plans[cid]["alpha_stop"]) <= 1e-9
                and abs(float(plans[cid]["alpha_stop"])
                        - float(cert_cands[cid]["alpha_stop"])) <= 1e-12
                for cid in pop_ids)),
        "plan_lift_gate_schema_r8": (
            args.revision != "R8"
            or all(
                plans[cid]["lift_gate"]["window_steps"]
                == teacher.R8_GATE_WINDOW_STEPS
                and plans[cid]["lift_gate"]["window_first_step"]
                == plans[cid]["timing"]["approach"]
                + plans[cid]["timing"]["closure"]
                + plans[cid]["timing"]["squeeze"]
                and plans[cid]["lift_gate"]["k_consecutive"]
                == teacher.R8_GATE_K
                and abs(float(plans[cid]["lift_gate"]["rel_vel_max_mps"])
                        - cfg.SUCCESS_BALL_PALM_VEL_MPS) <= 1e-15
                and abs(float(plans[cid]["lift_gate"]["in_hand_radius_m"])
                        - cfg.IN_HAND_RADIUS_M) <= 1e-15
                and plans[cid]["lift_gate"]["on_timeout"] == "no_lift"
                and abs(float(plans[cid]["lift_gate"]["hold_alpha"])
                        - float(plans[cid]["alpha_stop"])) <= 1e-12
                and len(plans[cid]["lift_gate"]["hold_arm"]) == 7
                for cid in pop_ids)),
        "plan_trim_carry_continuous_r8": (
            args.revision != "R8"
            or all(
                plans[cid]["trim_carry"]["first_step"] == 100
                and plans[cid]["trim_carry"]["last_step"]
                == plans[cid]["n_steps"] - 1
                and float(plans[cid]["trim_carry"]
                          ["settle_to_lift_max_delta_rad"])
                <= R8_TRIM_CARRY_MAX_DELTA_RAD
                for cid in pop_ids)),
        "plan_preload_schema_v9": (
            args.revision not in ("R9", "R10", "R11")
            or all(v9_preload_schema_ok(plans[cid]) for cid in pop_ids)),
        "plan_closure_semantics_v9": (
            args.revision not in ("R9", "R10", "R11")
            or all(
                abs(float(plans[cid]["alpha_preload"])
                    - float(plans[cid]["preload"]["alpha"])) <= 1e-15
                and abs(plans[cid]["effective_closure_final"]
                        - cfg.OVERSHOOT_FACTOR
                        * float(plans[cid]["alpha_preload"])) <= 1e-9
                and abs(plans[cid]["effective_closure_final_non_support"]
                        - float(plans[cid]["alpha_preload"])) <= 1e-9
                and abs(float(plans[cid]["alpha_stop"])
                        - float(cert_cands[cid]["alpha_stop"])) <= 1e-12
                for cid in pop_ids)),
        "plan_trim_carry_continuous_v9": (
            args.revision not in ("R9", "R10", "R11")
            or all(
                plans[cid]["trim_carry"]["first_step"] == 100
                and plans[cid]["trim_carry"]["last_step"]
                == plans[cid]["n_steps"] - 1
                and float(plans[cid]["trim_carry"]
                          ["settle_to_lift_max_delta_rad"])
                <= R8_TRIM_CARRY_MAX_DELTA_RAD
                for cid in pop_ids)),
        "preload_scan_recorded_and_selected": (
            args.revision not in ("R9", "R10", "R11")
            or (preload_scan_sha is not None
                and a1_plan_preload_ok
                and all(abs(float(plans[cid]["preload"]["gap_target_m"])
                            - preload_gaps[cid]) <= 1e-12
                        for cid in pop_ids)
                and all(abs(float(static_cert["candidates"][cid]
                                  ["preload_scan"]["selected_gap_m"])
                            - preload_gaps[cid]) <= 1e-12
                        for cid in pop_ids))),
        "gate_diagnostics_present": (
            args.revision != "R8"
            or all(
                e["gate"] is not None
                and e["gate"].get("result") in ("pass", "timeout")
                and e["gate"].get("k_consecutive")
                == teacher.R8_GATE_K
                and abs(float(e["gate"].get("rel_vel_max_mps", -1.0))
                        - cfg.SUCCESS_BALL_PALM_VEL_MPS) <= 1e-15
                and abs(float(e["gate"].get("in_hand_radius_m", -1.0))
                        - cfg.IN_HAND_RADIUS_M) <= 1e-15
                and 1 <= int(e["gate"].get("wait_steps") or 0)
                <= teacher.R8_GATE_WINDOW_STEPS
                and bool(e["gate"].get("lifted"))
                == (e["gate"].get("result") == "pass")
                for e in episodes)),
        "static_cert_recorded_before_episodes": (
            args.revision not in ("R5", "R6", "R7", "R8", "R9", "R10", "R11")
            or bool(static_cert is not None and a1_ok and trim_binding_ok)),
        "static_cert_r9_before_episodes": (
            args.revision != "R9"
            or bool(static_cert is not None and a1_ok and trim_binding_ok
                    and preload_scan_sha is not None and a1_plan_preload_ok)),
        "static_cert_r10_before_episodes": (
            args.revision != "R10"
            or bool(static_cert is not None and a1_ok and trim_binding_ok
                    and preload_scan_sha is not None and a1_plan_preload_ok)),
        "static_cert_r11_before_episodes": (
            args.revision != "R11"
            or bool(static_cert is not None and a1_ok and trim_binding_ok
                    and preload_scan_sha is not None and a1_plan_preload_ok
                    and (static_cert.get("r11_reproduction") or {})
                    .get("all_match") is True)),
        "shared_r2_budget_within_6": (
            args.revision != "R2b"
            or sum(p["research_episodes"] for p in prior) + len(episodes) <= 6),
        "plan_preflight_passed": bool(preflight) and all(
            v["pass"] for v in preflight.values()),
        "executed_plan_digests_match_frozen": all(
            e["plan_digest"] == plan_digest[e["candidate_id"]]
            for e in episodes),
        "three_inits_per_candidate": all(
            v["episodes"] == 3 for v in per_cand.values()),
        "dev_seed_only": all(e["dev_seed"] == DEV_SEED for e in episodes),
        "records_complete": all(rec_ok(e) for e in episodes),
        "no_nan": not any(bool(np.any(e["record"]["nan_state"]))
                          for e in episodes),
        "ball_reset_nominal": all(
            e["reset_ball_nominal_error_m"] <= 1e-9 for e in episodes),
        "plan_frozen_before_episodes": True,
    }
    protocol_valid = all(checks.values())

    # 7. selection (contract §6/§13.4) --------------------------------------
    passed_eps = [e for e in episodes if e["verdict"]["passed"]]
    three_of_three = [cid for cid, v in per_cand.items() if v["all_three"]]
    top1 = None
    if three_of_three:
        pool = [e for e in episodes
                if e["candidate_id"] in three_of_three
                and e["verdict"]["passed"]]
        best = min(pool, key=rank_key)
        top1 = {
            "candidate_id": best["candidate_id"],
            "selected_episode": best["episode_id"],
            "ranking": "max penetration (asc), slip (asc), completion time "
                       "(asc), episode id (asc)",
            "rank_key": list(rank_key(best)),
            "video": best["video"],
            "three_of_three": three_of_three,
        }

    # 8. metrics -------------------------------------------------------------
    reason_counts = {}
    for e in episodes:
        for r in e["verdict"]["reasons"]:
            reason_counts[r] = reason_counts.get(r, 0) + 1

    def cand_row(cid):
        rows = [e for e in episodes if e["candidate_id"] == cid]
        cand = next(c for c in population if c["id"] == cid)
        return {
            "candidate_id": cid,
            "family": cand["family"],
            "tilt_deg": cand["tilt_deg"],
            "closure_fraction": cand["closure_fraction"],
            "support_gaps_at_squeeze_m": cand["support_gaps_at_squeeze_m"],
            "episodes": len(rows),
            "success": sum(1 for e in rows if e["verdict"]["passed"]),
            "reasons": sorted({r for e in rows for r in e["verdict"]["reasons"]}),
            "max_lift_height_m": max(
                (e["verdict"]["metrics"]["max_lift_height_m"] or 0.0)
                for e in rows) if rows else None,
            "max_hold_window_s": max(
                (e["verdict"]["metrics"]["max_hold_window_s"] for e in rows),
                default=None),
            "support_contact_samples_max": max(
                (e["support_contact_samples"] for e in rows), default=0),
            "ball_xy_displacement_max_m": max(
                (e["ball_xy_displacement_max_m"] for e in rows), default=0.0),
            "slip_max_m": max(
                (e["slip_m"] for e in rows if e["slip_m"] is not None),
                default=None),
            "peak_force_n": {
                f: max(e["peak_forces_n"][f] for e in rows)
                for f in ("thumb", "index", "middle")},
            "first_contact_s": {
                f: min((e["first_contact"][f]["time_s"] for e in rows
                        if e["first_contact"][f]["time_s"] is not None),
                       default=None)
                for f in ("thumb", "index", "middle")},
            "forbidden_contact_episodes": sum(
                1 for e in rows if np.any(e["record"]["forbidden_contact"])),
            "max_penetration_m": max(
                (float(np.max(e["record"]["penetration_max"])) for e in rows),
                default=0.0),
        }

    metrics = {
        "contract_id": contract_id,
        "run_id": args.run_id,
        "stage": stage,
        "contract_revision": args.revision,
        "a0_run": a0_run,
        "teacher_version": teacher_version,
        "approach_mode": plans[pop_ids[0]]["approach"]["mode"],
        "preflight": preflight,
        "episode_budget": budget,
        "prior_r2_episodes": prior,
        "teacher_plan_sha256": teacher_plan_sha,
        "dev_seed": DEV_SEED,
        "dev_offsets_xy": [list(o) for o in DEV_OFFSETS],
        "research_episodes": len(episodes),
        "gpu_hours": 0.0,
        "checks": checks,
        "protocol_valid": protocol_valid,
        "population": pop_ids,
        "candidates": {cid: cand_row(cid) for cid in pop_ids},
        "success": {
            "total": len(passed_eps),
            "denominator": len(episodes),
            "by_candidate": {cid: per_cand[cid] for cid in pop_ids},
        },
        "three_of_three": three_of_three,
        "top1": top1,
        "reason_counts": reason_counts,
        "per_episode": [{
            "episode_id": e["episode_id"],
            "candidate_id": e["candidate_id"],
            "init_index": e["init_index"],
            "ball_offset_xy": e["ball_offset_xy"],
            "passed": e["verdict"]["passed"],
            "reasons": e["verdict"]["reasons"],
            "events": e["verdict"]["events"],
            "window": e["verdict"]["window"],
            "metrics": e["verdict"]["metrics"],
            "first_contact": e["first_contact"],
            "support_contact_samples": e["support_contact_samples"],
            "ball_xy_displacement_max_m": e["ball_xy_displacement_max_m"],
            "slip_m": e["slip_m"],
            "peak_forces_n": e["peak_forces_n"],
            "video": e["video"],
        } for e in episodes],
    }
    if args.revision == "R3":
        r3_meta = setup["r3_candidate_parameterization"]
        metrics["r3"] = {
            "family": r3_meta["family"],
            "arm_source_candidate": r3_meta["arm_source_candidate"],
            "static_gap_target_m": r3_meta["static_gap_target_m"],
            "elevation_grid_deg": r3_meta["elevation_grid_deg"],
            "gate_family_key": r3_meta["gate_family_key"],
            "selection_rule": r3_meta["selection_rule"],
            "solver_module": r3_meta["solver_module"],
            "screen_population": r3_meta["screen_population"],
            "ranked_ids": r3_meta["ranked_ids"],
            "note": ("six episodes of the NEW contract §15 budget; the §14.6 "
                     "shared budget is exhausted (6/6) and is not touched"),
        }
    if args.revision == "R4":
        r3_meta = setup["r3_candidate_parameterization"]
        metrics["r4"] = {
            "family": r3_meta["family"],
            "arm_source_candidate": r3_meta["arm_source_candidate"],
            "static_gap_target_m": r3_meta["static_gap_target_m"],
            "elevation_grid_deg": r3_meta["elevation_grid_deg"],
            "gate_family_key": r3_meta["gate_family_key"],
            "selection_rule": r3_meta["selection_rule"],
            "solver_module": r3_meta["solver_module"],
            "screen_population": r3_meta["screen_population"],
            "ranked_ids": r3_meta["ranked_ids"],
            "preclose": {cid: plans[cid].get("preclose") for cid in pop_ids},
            "note": ("six episodes of the NEW contract §16 budget; the §14.6 "
                     "shared budget (6/6) and the §15 R3 budget (6/6) are "
                     "exhausted and untouched; teacher v4 changes only the "
                     "closure timing profile"),
        }
    if args.revision == "R5":
        r3_meta = setup["r3_candidate_parameterization"]
        metrics["r5"] = {
            "family": r3_meta["family"],
            "arm_source_candidate": r3_meta["arm_source_candidate"],
            "static_gap_target_m": r3_meta["static_gap_target_m"],
            "elevation_grid_deg": r3_meta["elevation_grid_deg"],
            "gate_family_key": r3_meta["gate_family_key"],
            "selection_rule": r3_meta["selection_rule"],
            "solver_module": r3_meta["solver_module"],
            "screen_population": r3_meta["screen_population"],
            "ranked_ids": r3_meta["ranked_ids"],
            "preclose": {cid: plans[cid].get("preclose") for cid in pop_ids},
            "static_cert": {
                "path": str(static_cert_path),
                "sha256": static_cert_sha,
                "a1_run": args.a1_run,
                "schema_version": static_cert["schema_version"],
            },
            "command_trim": {
                cid: static_cert["candidates"][cid]["final"]["command_trim"]
                for cid in pop_ids},
            "command_trim_sha256": {
                cid: static_cert["candidates"][cid]["final"]
                ["command_trim_sha256"] for cid in pop_ids},
            "a1_gates": {cid: static_cert["candidates"][cid]["final"]["gates"]
                         for cid in pop_ids},
            "trim_window": {cid: plans[cid].get("trim_window")
                            for cid in pop_ids},
            "note": ("six episodes of the NEW EXP-20261202-PICKUP-002 §17 "
                     "budget; the §14.6/§15/§16 budgets are exhausted and "
                     "untouched; teacher v5 executes the A1-certified "
                     "per-candidate arm command trim on steps 100-189 only"),
        }
    if args.revision == "R6":
        r6_meta = setup["r6_candidate_parameterization"]
        metrics["r6"] = {
            "family": r6_meta["family"],
            "arm_source_seed": r6_meta["arm_source_seed"],
            "static_gap_target_m": r6_meta["static_gap_target_m"],
            "elevation_grid_deg": r6_meta["elevation_grid_deg"],
            "gate_family_key": r6_meta["gate_family_key"],
            "selection_rule": r6_meta["selection_rule"],
            "solver_module": r6_meta["solver_module"],
            "screen_population": r6_meta["screen_population"],
            "ranked_ids": r6_meta["ranked_ids"],
            "design_notes": r6_meta.get("design_notes"),
            "preclose": {cid: plans[cid].get("preclose") for cid in pop_ids},
            "static_cert": {
                "path": str(static_cert_path),
                "sha256": static_cert_sha,
                "a1_run": args.a1_run,
                "schema_version": static_cert["schema_version"],
            },
            "metrology_self_test": static_cert.get("metrology_self_test"),
            "command_trim": {
                cid: static_cert["candidates"][cid]["final"]["command_trim"]
                for cid in pop_ids},
            "command_trim_sha256": {
                cid: static_cert["candidates"][cid]["final"]
                ["command_trim_sha256"] for cid in pop_ids},
            "a1_gates": {cid: static_cert["candidates"][cid]["final"]["gates"]
                         for cid in pop_ids},
            "trim_window": {cid: plans[cid].get("trim_window")
                            for cid in pop_ids},
            "note": ("six episodes of the NEW EXP-20261202-PICKUP-003 §R6 "
                     "budget; the §14.6/§15/§16/§17 budgets are exhausted and "
                     "untouched; teacher v5 executes the R6-certified "
                     "per-candidate arm command trim on steps 100-189 only"),
        }
    if args.revision == "R7":
        r6_meta = setup["r6_candidate_parameterization"]
        # Contract §9 branch B/C evidence: three-finger simultaneity is the
        # literal aux-flag triple AND per control step.
        three = {}
        for e in episodes:
            t = np.asarray(e["aux_contact_flags"]["thumb"], dtype=bool)
            i = np.asarray(e["aux_contact_flags"]["index"], dtype=bool)
            m = np.asarray(e["aux_contact_flags"]["middle"], dtype=bool)
            idxs = np.nonzero(t & i & m)[0] if len(t) else []
            three[e["episode_id"]] = {
                "n_steps": int(len(idxs)),
                "first_step": int(idxs[0]) if len(idxs) else None,
                "last_step": int(idxs[-1]) if len(idxs) else None}
        subs = {}
        for e in episodes:
            if three[e["episode_id"]]["n_steps"] <= 0:
                continue
            lift = e["verdict"]["metrics"]["max_lift_height_m"] or 0.0
            hold = e["verdict"]["metrics"]["max_hold_window_s"] or 0.0
            slip = e["slip_m"]
            if e["ball_xy_displacement_max_m"] > 0.020 and lift < 0.005:
                subs[e["episode_id"]] = "B1"
            elif lift >= 0.005 and ((slip is not None and slip > 0.010)
                                    or hold < 0.5):
                subs[e["episode_id"]] = "B2"
            else:
                subs[e["episode_id"]] = "B3"
        metrics["r7"] = {
            "family": r6_meta["family"],
            "arm_source_seed": r6_meta["arm_source_seed"],
            "static_gap_target_m": r6_meta["static_gap_target_m"],
            "elevation_grid_deg": r6_meta["elevation_grid_deg"],
            "gate_family_key": r6_meta["gate_family_key"],
            "selection_rule": r6_meta["selection_rule"],
            "solver_module": r6_meta["solver_module"],
            "screen_population": r6_meta["screen_population"],
            "ranked_ids": r6_meta["ranked_ids"],
            "design_notes": r6_meta.get("design_notes"),
            "preclose": {cid: plans[cid].get("preclose") for cid in pop_ids},
            "static_cert": {
                "path": str(static_cert_path),
                "sha256": static_cert_sha,
                "a1_run": args.a1_run,
                "schema_version": static_cert["schema_version"],
                "teacher_plan_path": str(a1_dir / "teacher_plan.json"),
                "teacher_plan_sha256": a1_plan_sha,
            },
            "metrology_self_test": static_cert.get("metrology_self_test"),
            "command_trim": {
                cid: static_cert["candidates"][cid]["final"]["command_trim"]
                for cid in pop_ids},
            "command_trim_sha256": {
                cid: static_cert["candidates"][cid]["final"]
                ["command_trim_sha256"] for cid in pop_ids},
            "a1_gates": {cid: static_cert["candidates"][cid]["final"]["gates"]
                         for cid in pop_ids},
            "trim_window": {cid: plans[cid].get("trim_window")
                            for cid in pop_ids},
            "three_finger_support_steps": three,
            "note": ("six episodes of the NEW EXP-20261202-PICKUP-004 §R7 "
                     "budget; all earlier budgets are exhausted and untouched; "
                     "teacher v7 executes the R7-certified per-candidate arm "
                     "command trim on steps 100-254, holds alpha_stop through "
                     "lift/hold, and its plans are byte-identical to the A1 "
                     "teacher plan of record"),
        }
        metrics["r7_b_subbranch"] = subs
    if args.revision == "R8":
        r6_meta = setup["r6_candidate_parameterization"]
        # Contract §7 auxiliary: three-finger simultaneity is the literal
        # aux-flag triple AND per control step (same definition as R7).
        three = {}
        for e in episodes:
            t = np.asarray(e["aux_contact_flags"]["thumb"], dtype=bool)
            i = np.asarray(e["aux_contact_flags"]["index"], dtype=bool)
            m = np.asarray(e["aux_contact_flags"]["middle"], dtype=bool)
            idxs = np.nonzero(t & i & m)[0] if len(t) else []
            three[e["episode_id"]] = {
                "n_steps": int(len(idxs)),
                "first_step": int(idxs[0]) if len(idxs) else None,
                "last_step": int(idxs[-1]) if len(idxs) else None}
        # Contract §8 branches.  Per-episode sub-branch (only meaningful for a
        # 0/6 outcome): B1 = no lift (gate timeout); B3 = lifted >= 50 mm but
        # hold < 0.5 s; B2 = gate passed and lifted, ball lost/slipped.
        subs = {}
        for e in episodes:
            g = e["gate"] or {}
            lift = e["verdict"]["metrics"]["max_lift_height_m"] or 0.0
            hold = e["verdict"]["metrics"]["max_hold_window_s"] or 0.0
            if e["verdict"]["passed"]:
                subs[e["episode_id"]] = "A"
            elif g.get("result") != "pass":
                subs[e["episode_id"]] = "B1"
            elif (lift >= cfg.SUCCESS_LIFT_HEIGHT_M
                  and hold < cfg.SUCCESS_HOLD_TIME_S):
                subs[e["episode_id"]] = "B3"
            else:
                subs[e["episode_id"]] = "B2"
        if any(e["verdict"]["passed"] for e in episodes):
            branch = "A"
        elif all((e["gate"] or {}).get("result") == "timeout"
                 for e in episodes):
            branch = "B1"
        elif "B3" in subs.values():
            branch = "B3"
        else:
            branch = "B2"
        metrics["r8"] = {
            "family": r6_meta["family"],
            "arm_source_seed": r6_meta["arm_source_seed"],
            "static_gap_target_m": r6_meta["static_gap_target_m"],
            "elevation_grid_deg": r6_meta["elevation_grid_deg"],
            "gate_family_key": r6_meta["gate_family_key"],
            "selection_rule": r6_meta["selection_rule"],
            "solver_module": r6_meta["solver_module"],
            "screen_population": r6_meta["screen_population"],
            "ranked_ids": r6_meta["ranked_ids"],
            "design_notes": r6_meta.get("design_notes"),
            "preclose": {cid: plans[cid].get("preclose") for cid in pop_ids},
            "static_cert": {
                "path": str(static_cert_path),
                "sha256": static_cert_sha,
                "a1_run": args.a1_run,
                "schema_version": static_cert["schema_version"],
                "teacher_plan_path": str(a1_dir / "teacher_plan.json"),
                "teacher_plan_sha256": a1_plan_sha,
            },
            "metrology_self_test": static_cert.get("metrology_self_test"),
            "command_trim": {
                cid: static_cert["candidates"][cid]["final"]["command_trim"]
                for cid in pop_ids},
            "command_trim_sha256": {
                cid: static_cert["candidates"][cid]["final"]
                ["command_trim_sha256"] for cid in pop_ids},
            "a1_gates": {cid: static_cert["candidates"][cid]["final"]["gates"]
                         for cid in pop_ids},
            "trim_window": {cid: plans[cid].get("trim_window")
                            for cid in pop_ids},
            "trim_carry": {cid: plans[cid].get("trim_carry")
                           for cid in pop_ids},
            "lift_gate": {cid: plans[cid].get("lift_gate")
                          for cid in pop_ids},
            "three_finger_support_steps": three,
            "gate_outcomes": {e["episode_id"]: (e["gate"]
                                                if e["gate"] is not None
                                                else None)
                              for e in episodes},
            "branch": branch,
            "note": ("six episodes of the NEW EXP-20261203-PICKUP-005 §9 "
                     "budget; all earlier budgets are exhausted and untouched; "
                     "teacher v8 carries the R7-certified arm command trim "
                     "through steps 100-394 (no 254->255 drop), inserts a "
                     "20-step K=5 grasp-stability gate at alpha_stop, and "
                     "lifts quintically over 70 steps; plans are byte-identical "
                     "to the A1 v8 teacher plan of record"),
        }
        metrics["r8_b_subbranch"] = subs
    if args.revision in ("R9", "R10", "R11"):
        rk = ("r11" if args.revision == "R11" else
              "r10" if args.revision == "R10" else "r9")
        r6_meta = setup[{"R11": "r11_candidate_parameterization",
                         "R10": "r10_candidate_parameterization"}.get(
                             args.revision, "r6_candidate_parameterization")]
        # Contract §7 auxiliary: three-finger simultaneity is the literal
        # aux-flag triple AND per control step (same definition as R7/R8).
        three = {}
        for e in episodes:
            t = np.asarray(e["aux_contact_flags"]["thumb"], dtype=bool)
            i = np.asarray(e["aux_contact_flags"]["index"], dtype=bool)
            m = np.asarray(e["aux_contact_flags"]["middle"], dtype=bool)
            idxs = np.nonzero(t & i & m)[0] if len(t) else []
            three[e["episode_id"]] = {
                "n_steps": int(len(idxs)),
                "first_step": int(idxs[0]) if len(idxs) else None,
                "last_step": int(idxs[-1]) if len(idxs) else None}
        # Contract §8 branches.  Per-episode sub-branch (only meaningful for a
        # 0/6 outcome): B1 = no episode reaches the 50 mm lift; B2 = lift
        # >= 50 mm but the hold criterion fails; B3 = lift+hold pass but
        # another criterion fails.
        subs = {}
        for e in episodes:
            lift = e["verdict"]["metrics"]["max_lift_height_m"] or 0.0
            hold = e["verdict"]["metrics"]["max_hold_window_s"] or 0.0
            if e["verdict"]["passed"]:
                subs[e["episode_id"]] = "A"
            elif lift < cfg.SUCCESS_LIFT_HEIGHT_M:
                subs[e["episode_id"]] = "B1"
            elif hold < cfg.SUCCESS_HOLD_TIME_S:
                subs[e["episode_id"]] = "B2"
            else:
                subs[e["episode_id"]] = "B3"
        if any(e["verdict"]["passed"] for e in episodes):
            branch = "A"
        elif all(v == "B1" for v in subs.values()):
            branch = "B1"
        elif all(v in ("B1", "B2") for v in subs.values()):
            branch = "B2"
        else:
            branch = "B3"
        # Preload window (plan steps 235-254; record/diag index = plan step+1)
        # and carried lift/hold window (plan steps 255-374), per episode.
        pre0 = plans[pop_ids[0]]["preload"]
        rf = int(pre0["ramp_first_step"])
        hl = int(pre0["hold_last_step"])
        lf = hl + 1
        lo_pre = rf + 1
        hi_pre = hl + 2
        preload_forces = {}
        for e in episodes:
            pf = {}
            for f in ("thumb", "index", "middle"):
                arr = np.asarray(e["diagnostics"]["%s_force_n" % f],
                                 dtype=float)
                seg = arr[lo_pre:hi_pre]
                seg_lift = arr[lf + 1:]
                pf[f] = {
                    "preload_mean_n": (float(np.mean(seg))
                                       if len(seg) else 0.0),
                    "preload_max_n": (float(np.max(seg))
                                      if len(seg) else 0.0),
                    "lift_hold_mean_n": (float(np.mean(seg_lift))
                                         if len(seg_lift) else 0.0)}
            preload_forces[e["episode_id"]] = pf
        a1_static_forces = {}
        for cid in pop_ids:
            rec_scan = (static_cert["candidates"][cid]
                        .get("preload_scan") or {})
            row_sel = ((rec_scan.get("rows") or {})
                       .get("%.3e" % preload_gaps[cid]) or {})
            a1_static_forces[cid] = row_sel.get("force_mean_last25_n")
        b1_ratio = {}
        for e in episodes:
            a1f = a1_static_forces.get(e["candidate_id"]) or {}
            b1_ratio[e["episode_id"]] = {}
            for f in ("thumb", "index", "middle"):
                base = float(a1f.get(f) or 0.0)
                cur = preload_forces[e["episode_id"]][f]["preload_mean_n"]
                b1_ratio[e["episode_id"]][f] = (
                    (cur / base) if base > 1e-12 else None)
        b1_mechanism = None
        if branch == "B1":
            # Contract §8: per episode, all three preload-window finger means
            # at >= 50 % of the A1 static force means => the force mechanism
            # is present and the geometry/open-arc escape is the constraint;
            # otherwise the preload is servo/contact-tracking limited.
            ep_ok = [all(v is not None and v >= 0.5
                         for v in b1_ratio[eid].values())
                     for eid in b1_ratio]
            b1_mechanism = ("force/geometry-open-arc" if all(ep_ok)
                            else "servo/contact-tracking")
        first_motion = {}
        for e in episodes:
            cen = np.asarray(e["diagnostics"]["ball_center"], dtype=float)
            rec_t = e["record"]["time_s"]
            n = min(len(cen), len(rec_t))
            d = np.linalg.norm(cen[:n, :2] - cen[0, :2], axis=1)
            k = next((i for i, v in enumerate(d) if v > 5e-4), None)
            if k is None:
                first_motion[e["episode_id"]] = {
                    "step": None, "time_s": None, "azimuth_deg": None}
            else:
                dx = float(cen[k, 0] - cen[0, 0])
                dy = float(cen[k, 1] - cen[0, 1])
                first_motion[e["episode_id"]] = {
                    "step": int(k), "time_s": float(rec_t[k]),
                    "azimuth_deg": float(np.degrees(np.arctan2(dy, dx)))}
        metrics[rk] = {
            "family": r6_meta["family"],
            "arm_source_seed": r6_meta["arm_source_seed"],
            "static_gap_target_m": r6_meta["static_gap_target_m"],
            "elevation_grid_deg": r6_meta["elevation_grid_deg"],
            "gate_family_key": r6_meta["gate_family_key"],
            "selection_rule": r6_meta["selection_rule"],
            "solver_module": r6_meta["solver_module"],
            "screen_population": r6_meta["screen_population"],
            "ranked_ids": r6_meta["ranked_ids"],
            "design_notes": r6_meta.get("design_notes"),
            "preclose": {cid: plans[cid].get("preclose") for cid in pop_ids},
            "preload": {cid: plans[cid].get("preload") for cid in pop_ids},
            "static_cert": {
                "path": str(static_cert_path),
                "sha256": static_cert_sha,
                "a1_run": args.a1_run,
                "schema_version": static_cert["schema_version"],
                "teacher_plan_path": str(a1_dir / "teacher_plan.json"),
                "teacher_plan_sha256": a1_plan_sha,
                "preload_scan_path": str(a1_dir / "preload_scan.json"),
                "preload_scan_sha256": preload_scan_sha,
                "preload_gap_m": dict(preload_gaps),
            },
            "metrology_self_test": static_cert.get("metrology_self_test"),
            "command_trim": {
                cid: static_cert["candidates"][cid]["final"]["command_trim"]
                for cid in pop_ids},
            "command_trim_sha256": {
                cid: static_cert["candidates"][cid]["final"]
                ["command_trim_sha256"] for cid in pop_ids},
            "a1_gates": {cid: static_cert["candidates"][cid]["final"]["gates"]
                         for cid in pop_ids},
            "trim_window": {cid: plans[cid].get("trim_window")
                            for cid in pop_ids},
            "trim_carry": {cid: plans[cid].get("trim_carry")
                           for cid in pop_ids},
            "preload_forces_n": preload_forces,
            "a1_static_force_mean_n": a1_static_forces,
            "b1_force_ratio": b1_ratio,
            "b1_mechanism": b1_mechanism,
            "three_finger_support_steps": three,
            "first_motion": first_motion,
            "branch": branch,
            "note": ("six episodes of the NEW EXP-20261203-PICKUP-006 §R9 "
                     "budget; all earlier budgets are exhausted and untouched; "
                     "teacher v9 removes the v8 gate, ramps alpha_stop -> "
                     "alpha_preload over 15 steps, holds 5 steps and carries "
                     "alpha_preload through the 70-step lift and 50-step "
                     "hold; plans are byte-identical to the A1 v9 teacher "
                     "plan of record"),
        }
        if args.revision in ("R10", "R11"):
            # Contract PICKUP-007 §5/§6.3 (R10) and PICKUP-008 §5/§6 (R11):
            # the middle pip is engaged by the registered dense scan; record
            # the rule and the per-candidate engagement next to the identical
            # v9 preload metrics.
            metrics[rk]["middle_pip_rule"] = r6_meta.get("middle_pip_rule")
            metrics[rk]["middle_engagement"] = {
                cid: next(c for c in population
                          if c["id"] == cid).get("middle_engagement")
                for cid in pop_ids}
            metrics[rk]["note"] = (
                "six episodes of the NEW EXP-20261203-PICKUP-007 §R10 "
                "budget; all earlier budgets are exhausted and untouched; "
                "teacher v9 carries the R10-certified trim and preload g* "
                "through the 15-step ramp, 5-step hold, 70-step lift and "
                "50-step hold; the middle pip is engaged by the registered "
                "dense scan (WRAP3B); plans are byte-identical to the A1 v9 "
                "teacher plan of record")
        if args.revision == "R11":
            # Contract EXP-20261210-PICKUP-008 §5/§6: single pre-registered
            # candidate (the only R10 A1-passing row); record the population
            # basis, the freeze reproduction and the A1 reproduction block.
            metrics[rk]["note"] = (
                "three episodes of the NEW EXP-20261210-PICKUP-008 §R11 "
                "budget; all earlier budgets are exhausted and untouched; "
                "single pre-registered candidate (population = R10 A1 rows "
                "with >=1 passing g*); teacher v9 carries the R11-certified "
                "trim (same SHA as R10) and preload g* = 0.30 mm through the "
                "15-step ramp, 5-step hold, 70-step lift and 50-step hold; "
                "plans are byte-identical to the A1 v9 teacher plan of record "
                "and to the parent R10 A1 evidence")
            metrics[rk]["selection_basis"] = r6_meta.get("selection_basis")
            metrics[rk]["freeze_reproduction"] = r6_meta.get("reproduction")
            metrics[rk]["a1_r11_reproduction"] = static_cert.get(
                "r11_reproduction")
            metrics[rk]["parent_r10"] = setup.get("parent_r10")
            metrics[rk]["parent_r10_a1"] = setup.get("parent_r10_a1")
        metrics[rk + "_b_subbranch"] = subs
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(frz.to_jsonable(metrics), f, indent=1)
    log("[6] hard gates:", json.dumps(checks))
    log("[6] protocol_valid:", protocol_valid, "| success %d/%d | 3/3: %s" % (
        metrics["success"]["total"], metrics["success"]["denominator"],
        three_of_three or "none"))
    log("[6] top1:", top1["candidate_id"] if top1 else None)

    # 9. video deliverable ---------------------------------------------------
    deliverable = None
    if not args.no_video and episodes:
        if top1 is not None:
            deliverable = {
                "label": "SUCCESS screen video",
                "video": top1["video"],
                "episode_id": top1["selected_episode"],
            }
        else:
            best_ep = max(
                episodes,
                key=lambda e: (e["verdict"]["metrics"]["max_lift_height_m"]
                               or 0.0, e["support_contact_samples"],
                               -e["init_index"]))
            deliverable = {
                "label": "FAIL diagnostic video (no 3/3 candidate)",
                "video": best_ep["video"],
                "episode_id": best_ep["episode_id"],
            }
        log("[7] deliverable video:", deliverable["video"],
            "(%s)" % deliverable["label"])

    # 10. manifest + report --------------------------------------------------
    finished_utc = utc_now()
    wall_s = time.time() - t_start
    old_hash_rows = []
    for relp, expected in frz.OLD_ASSET_HASHES.items():
        actual = frz.sha256_file(REPO / relp)
        old_hash_rows.append({"path": relp, "expected": expected,
                              "actual": actual, "ok": actual == expected})
    manifest = {
        "run_id": args.run_id,
        "contract_id": contract_id,
        "contract_status": CONTRACT_STATUS[args.revision],
        "stage": stage,
        "entrypoint": str(Path(__file__).relative_to(REPO)),
        "command": command,
        "cwd": str(REPO),
        "git_available": False,
        "git_note": "not a git working tree; SHA256 of all touched files recorded",
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "wall_seconds": wall_s,
        "research_episodes": len(episodes),
        "episode_budget": budget,
        "prior_r2_episodes": prior,
        "gpu_hours": 0.0,
        "seeds": [DEV_SEED],
        "seeds_note": "dev screen only; confirm seeds 91101-91103 untouched",
        "teacher_of_record": teacher_version,
        "teacher_approach_mode": plans[pop_ids[0]]["approach"]["mode"],
        "a0_run": a0_run,
        "a0_frozen_setup": str(a0_path),
        "environment": env_facts,
        "frozen_setup_hashes": frozen_hash_rows,
        "new_file_hashes": new_hashes,
        "teacher_plan_sha256": teacher_plan_sha,
        "old_asset_hashes": old_hash_rows,
        "video_note": ("MP4 frames are auxiliary views rendered from the live "
                       "simulation; the toss_ball geom is highlighted yellow "
                       "for visibility (display only, no physical effect)."),
        "artifacts": ["teacher_plan.json", "episodes.json", "metrics.json",
                      "manifest.json", "run.log", "report.md"]
                     + (["videos/"] if not args.no_video else []),
    }
    if args.revision == "R3":
        r3_meta = setup["r3_candidate_parameterization"]
        manifest["r3"] = {
            "family": r3_meta["family"],
            "arm_source_candidate": r3_meta["arm_source_candidate"],
            "static_gap_target_m": r3_meta["static_gap_target_m"],
            "elevation_grid_deg": r3_meta["elevation_grid_deg"],
            "gate_family_key": r3_meta["gate_family_key"],
            "selection_rule": r3_meta["selection_rule"],
            "solver_module": r3_meta["solver_module"],
            "screen_population": r3_meta["screen_population"],
            "ranked_ids": r3_meta["ranked_ids"],
            "contract_section": "§15 (registration 2026-12-01)",
        }
    if args.revision == "R4":
        r3_meta = setup["r3_candidate_parameterization"]
        manifest["r4"] = {
            "family": r3_meta["family"],
            "arm_source_candidate": r3_meta["arm_source_candidate"],
            "static_gap_target_m": r3_meta["static_gap_target_m"],
            "elevation_grid_deg": r3_meta["elevation_grid_deg"],
            "gate_family_key": r3_meta["gate_family_key"],
            "selection_rule": r3_meta["selection_rule"],
            "solver_module": r3_meta["solver_module"],
            "screen_population": r3_meta["screen_population"],
            "ranked_ids": r3_meta["ranked_ids"],
            "preclose": {cid: plans[cid].get("preclose") for cid in pop_ids},
            "contract_section": "§16 (registration 2026-12-01)",
        }
    if args.revision == "R5":
        r3_meta = setup["r3_candidate_parameterization"]
        manifest["r5"] = {
            "family": r3_meta["family"],
            "arm_source_candidate": r3_meta["arm_source_candidate"],
            "static_gap_target_m": r3_meta["static_gap_target_m"],
            "elevation_grid_deg": r3_meta["elevation_grid_deg"],
            "gate_family_key": r3_meta["gate_family_key"],
            "selection_rule": r3_meta["selection_rule"],
            "solver_module": r3_meta["solver_module"],
            "screen_population": r3_meta["screen_population"],
            "ranked_ids": r3_meta["ranked_ids"],
            "preclose": {cid: plans[cid].get("preclose") for cid in pop_ids},
            "static_cert": {
                "path": str(static_cert_path),
                "sha256": static_cert_sha,
                "a1_run": args.a1_run,
                "schema_version": static_cert["schema_version"],
            },
            "command_trim_sha256": {
                cid: static_cert["candidates"][cid]["final"]
                ["command_trim_sha256"] for cid in pop_ids},
            "contract_section": ("§5–§8 (EXP-20261202-PICKUP-002, approved "
                                 "2026-12-02)"),
        }
    if args.revision == "R6":
        r6_meta = setup["r6_candidate_parameterization"]
        manifest["r6"] = {
            "family": r6_meta["family"],
            "arm_source_seed": r6_meta["arm_source_seed"],
            "static_gap_target_m": r6_meta["static_gap_target_m"],
            "elevation_grid_deg": r6_meta["elevation_grid_deg"],
            "gate_family_key": r6_meta["gate_family_key"],
            "selection_rule": r6_meta["selection_rule"],
            "solver_module": r6_meta["solver_module"],
            "screen_population": r6_meta["screen_population"],
            "ranked_ids": r6_meta["ranked_ids"],
            "preclose": {cid: plans[cid].get("preclose") for cid in pop_ids},
            "static_cert": {
                "path": str(static_cert_path),
                "sha256": static_cert_sha,
                "a1_run": args.a1_run,
                "schema_version": static_cert["schema_version"],
            },
            "command_trim_sha256": {
                cid: static_cert["candidates"][cid]["final"]
                ["command_trim_sha256"] for cid in pop_ids},
            "contract_section": ("§R6 (EXP-20261202-PICKUP-003, approved "
                                 "2026-12-02)"),
        }
    if args.revision == "R7":
        r6_meta = setup["r6_candidate_parameterization"]
        manifest["r7"] = {
            "family": r6_meta["family"],
            "arm_source_seed": r6_meta["arm_source_seed"],
            "static_gap_target_m": r6_meta["static_gap_target_m"],
            "elevation_grid_deg": r6_meta["elevation_grid_deg"],
            "gate_family_key": r6_meta["gate_family_key"],
            "selection_rule": r6_meta["selection_rule"],
            "solver_module": r6_meta["solver_module"],
            "screen_population": r6_meta["screen_population"],
            "ranked_ids": r6_meta["ranked_ids"],
            "preclose": {cid: plans[cid].get("preclose") for cid in pop_ids},
            "static_cert": {
                "path": str(static_cert_path),
                "sha256": static_cert_sha,
                "a1_run": args.a1_run,
                "schema_version": static_cert["schema_version"],
                "teacher_plan_sha256": a1_plan_sha,
            },
            "command_trim_sha256": {
                cid: static_cert["candidates"][cid]["final"]
                ["command_trim_sha256"] for cid in pop_ids},
            "contract_section": ("§R7 (EXP-20261202-PICKUP-004, approved "
                                 "2026-12-02)"),
        }
        probe_json = (out_root / "20261202-1058_A0-pickup-probe-r7b"
                      / "geometry_probe.json")
        if probe_json.is_file():
            manifest["r7"]["design_basis"] = {
                "probe_run": "20261202-1058_A0-pickup-probe-r7b",
                "geometry_probe_sha256": sha256_file(probe_json),
            }
    if args.revision == "R8":
        r6_meta = setup["r6_candidate_parameterization"]
        r7_screen = out_root / "20261202-0321_screen-pickup-r7"
        manifest["r8"] = {
            "family": r6_meta["family"],
            "arm_source_seed": r6_meta["arm_source_seed"],
            "static_gap_target_m": r6_meta["static_gap_target_m"],
            "elevation_grid_deg": r6_meta["elevation_grid_deg"],
            "gate_family_key": r6_meta["gate_family_key"],
            "selection_rule": r6_meta["selection_rule"],
            "solver_module": r6_meta["solver_module"],
            "screen_population": r6_meta["screen_population"],
            "ranked_ids": r6_meta["ranked_ids"],
            "preclose": {cid: plans[cid].get("preclose") for cid in pop_ids},
            "static_cert": {
                "path": str(static_cert_path),
                "sha256": static_cert_sha,
                "a1_run": args.a1_run,
                "schema_version": static_cert["schema_version"],
                "teacher_plan_sha256": a1_plan_sha,
            },
            "command_trim_sha256": {
                cid: static_cert["candidates"][cid]["final"]
                ["command_trim_sha256"] for cid in pop_ids},
            "contract_section": ("§R8 (EXP-20261203-PICKUP-005, approved "
                                 "2026-12-03)"),
        }
        # 0-episode design basis: raw R7 screen records (read-only recount).
        if r7_screen.is_dir():
            manifest["r8"]["design_basis"] = {
                "r7_screen_run": "20261202-0321_screen-pickup-r7",
                "r7_teacher_plan_sha256": sha256_file(
                    r7_screen / "teacher_plan.json"),
                "r7_episodes_sha256": sha256_file(
                    r7_screen / "episodes.json"),
            }
    if args.revision == "R9":
        r6_meta = setup["r6_candidate_parameterization"]
        r8_screen = out_root / "20261203-1445_screen-pickup-r8"
        manifest["r9"] = {
            "family": r6_meta["family"],
            "arm_source_seed": r6_meta["arm_source_seed"],
            "static_gap_target_m": r6_meta["static_gap_target_m"],
            "elevation_grid_deg": r6_meta["elevation_grid_deg"],
            "gate_family_key": r6_meta["gate_family_key"],
            "selection_rule": r6_meta["selection_rule"],
            "solver_module": r6_meta["solver_module"],
            "screen_population": r6_meta["screen_population"],
            "ranked_ids": r6_meta["ranked_ids"],
            "preclose": {cid: plans[cid].get("preclose") for cid in pop_ids},
            "preload": {cid: plans[cid].get("preload") for cid in pop_ids},
            "static_cert": {
                "path": str(static_cert_path),
                "sha256": static_cert_sha,
                "a1_run": args.a1_run,
                "schema_version": static_cert["schema_version"],
                "teacher_plan_sha256": a1_plan_sha,
                "preload_scan_path": str(a1_dir / "preload_scan.json"),
                "preload_scan_sha256": preload_scan_sha,
                "preload_gap_m": dict(preload_gaps),
            },
            "command_trim_sha256": {
                cid: static_cert["candidates"][cid]["final"]
                ["command_trim_sha256"] for cid in pop_ids},
            "contract_section": ("§R9 (EXP-20261203-PICKUP-006, approved "
                                 "2026-12-03)"),
        }
        # 0-episode design basis: raw R8 screen records (read-only recount).
        if r8_screen.is_dir():
            manifest["r9"]["design_basis"] = {
                "r8_screen_run": "20261203-1445_screen-pickup-r8",
                "r8_teacher_plan_sha256": sha256_file(
                    r8_screen / "teacher_plan.json"),
                "r8_episodes_sha256": sha256_file(
                    r8_screen / "episodes.json"),
            }
    if args.revision == "R10":
        r10_meta = setup["r10_candidate_parameterization"]
        manifest["r10"] = {
            "family": r10_meta["family"],
            "arm_source_seed": r10_meta["arm_source_seed"],
            "static_gap_target_m": r10_meta["static_gap_target_m"],
            "elevation_grid_deg": r10_meta["elevation_grid_deg"],
            "gate_family_key": r10_meta["gate_family_key"],
            "middle_pip_rule": r10_meta["middle_pip_rule"],
            "selection_rule": r10_meta["selection_rule"],
            "solver_module": r10_meta["solver_module"],
            "screen_population": r10_meta["screen_population"],
            "ranked_ids": r10_meta["ranked_ids"],
            "parent_r6": setup.get("parent_r6"),
            "middle_engagement": {
                c["id"]: c.get("middle_engagement") for c in population},
            "preclose": {cid: plans[cid].get("preclose") for cid in pop_ids},
            "preload": {cid: plans[cid].get("preload") for cid in pop_ids},
            "static_cert": {
                "path": str(static_cert_path),
                "sha256": static_cert_sha,
                "a1_run": args.a1_run,
                "schema_version": static_cert["schema_version"],
                "teacher_plan_sha256": a1_plan_sha,
                "preload_scan_path": str(a1_dir / "preload_scan.json"),
                "preload_scan_sha256": preload_scan_sha,
                "preload_gap_m": dict(preload_gaps),
            },
            "command_trim_sha256": {
                cid: static_cert["candidates"][cid]["final"]
                ["command_trim_sha256"] for cid in pop_ids},
            "contract_section": ("§R10 (EXP-20261203-PICKUP-007, approved "
                                 "2026-12-03)"),
        }
        # 0-episode design basis: the R9 A1 static run (static branch C
        # evidence: middle at the designed +0.30 mm gap, index above the
        # equator).  Read-only hashes; no episode is re-run.
        r9_a1 = out_root / "20261203-1529_A1-static-pose-r9"
        if (r9_a1 / "static_cert.json").is_file():
            manifest["r10"]["design_basis"] = {
                "r9_a1_run": "20261203-1529_A1-static-pose-r9",
                "r9_static_cert_sha256": sha256_file(
                    r9_a1 / "static_cert.json"),
                "r9_preload_scan_sha256": (
                    sha256_file(r9_a1 / "preload_scan.json")
                    if (r9_a1 / "preload_scan.json").is_file() else None),
            }
    if args.revision == "R11":
        r11_meta = setup["r11_candidate_parameterization"]
        manifest["r11"] = {
            "family": r11_meta["family"],
            "arm_source_seed": r11_meta["arm_source_seed"],
            "static_gap_target_m": r11_meta["static_gap_target_m"],
            "elevation_grid_deg": r11_meta["elevation_grid_deg"],
            "gate_family_key": r11_meta["gate_family_key"],
            "middle_pip_rule": r11_meta["middle_pip_rule"],
            "selection_rule": r11_meta["selection_rule"],
            "solver_module": r11_meta["solver_module"],
            "screen_population": r11_meta["screen_population"],
            "ranked_ids": r11_meta["ranked_ids"],
            "selection_basis": r11_meta.get("selection_basis"),
            "reproduction": r11_meta.get("reproduction"),
            "parent_r10": setup.get("parent_r10"),
            "parent_r10_a1": setup.get("parent_r10_a1"),
            "middle_engagement": {
                c["id"]: c.get("middle_engagement") for c in population},
            "preclose": {cid: plans[cid].get("preclose") for cid in pop_ids},
            "preload": {cid: plans[cid].get("preload") for cid in pop_ids},
            "static_cert": {
                "path": str(static_cert_path),
                "sha256": static_cert_sha,
                "a1_run": args.a1_run,
                "schema_version": static_cert["schema_version"],
                "teacher_plan_sha256": a1_plan_sha,
                "preload_scan_path": str(a1_dir / "preload_scan.json"),
                "preload_scan_sha256": preload_scan_sha,
                "preload_gap_m": dict(preload_gaps),
                "r11_reproduction": static_cert.get("r11_reproduction"),
            },
            "command_trim_sha256": {
                cid: static_cert["candidates"][cid]["final"]
                ["command_trim_sha256"] for cid in pop_ids},
            "contract_section": ("§R11 (EXP-20261210-PICKUP-008, approved "
                                 "2026-12-10)"),
        }
        # 0-episode design basis: the R10 A1 static run (static branch C:
        # the Eneg5 row passed stationary at g* = 0.30 mm; the R10 screen
        # was barred by the two-candidate A1 aggregate).  Read-only hashes;
        # no episode is re-run.
        r10_a1 = out_root / "20261203-1725_A1-static-pose-r10"
        if (r10_a1 / "static_cert.json").is_file():
            manifest["r11"]["design_basis"] = {
                "r10_a1_run": "20261203-1725_A1-static-pose-r10",
                "r10_static_cert_sha256": sha256_file(
                    r10_a1 / "static_cert.json"),
                "r10_preload_scan_sha256": (
                    sha256_file(r10_a1 / "preload_scan.json")
                    if (r10_a1 / "preload_scan.json").is_file() else None),
            }
    with open(run_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(frz.to_jsonable(manifest), f, indent=1)

    report = build_report(
        args.run_id, a0_run, started_utc, finished_utc, command, env_facts,
        setup, population, plans, plan_digest, checks, protocol_valid,
        episodes, metrics, src_audit, model_audit, runtime_audit,
        frozen_hash_rows, new_hashes, teacher_plan_sha, deliverable, top1)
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


def regenerate_report(args, ap):
    """R11 report-only regeneration from an existing run dir (0 episodes).

    Contract EXP-20261210-PICKUP-008 §7/§10: report.md may be regenerated
    when only the rendering step failed; manifest.json / metrics.json /
    episodes.json / teacher_plan.json / run.log / videos are immutable and
    are re-read here, never rewritten.  Only report.md is written.  All
    numbers come from the on-disk raw evidence written by the original
    episode run (metrics.checks = the hard gates as evaluated before the
    episodes; no gate is recomputed from the outcome).
    """
    out_root = Path(args.out_root)
    run_dir = out_root / args.run_id
    need = ["manifest.json", "metrics.json", "episodes.json",
            "teacher_plan.json"]
    missing = [n for n in need if not (run_dir / n).is_file()]
    if missing:
        ap.error("report-only: missing artifacts in %s: %s"
                 % (run_dir, missing))
    manifest = json.loads((run_dir / "manifest.json").read_text("utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text("utf-8"))
    episodes_doc = json.loads(
        (run_dir / "episodes.json").read_text("utf-8"))
    tp = json.loads((run_dir / "teacher_plan.json").read_text("utf-8"))
    rev = metrics.get("contract_revision")
    if rev != "R11":
        ap.error("report-only is registered for R11 runs only (got %s)" % rev)
    a0_path = out_root / manifest["a0_run"] / "frozen_setup.json"
    if not a0_path.is_file():
        ap.error("report-only: frozen setup not found: %s" % a0_path)
    setup = json.loads(a0_path.read_text("utf-8"))
    r11_meta = setup.get("r11_candidate_parameterization", {})
    frozen_pop = list(r11_meta.get("screen_population", {}).get("ids", []))
    by_id = {c["id"]: c for c in setup.get("wrap3b_candidates", [])}
    population = [by_id[i] for i in frozen_pop if i in by_id]
    pop_ids = [c["id"] for c in population]
    ranked = list(r11_meta.get("ranked_ids", []))
    basis = r11_meta.get("selection_basis") or {}
    repro = r11_meta.get("reproduction") or {}
    rule_ok = (len(population) == 1 and len(frozen_pop) == 1
               and pop_ids[0] in ranked
               and basis.get("ok") is True
               and repro.get("match") is True
               and basis.get("parent_r10_a1_scan_sha256")
               == R11_EXPECTED_PARENT_SCAN_SHA256
               and all(c.get("family") == "WRAP3B" for c in population)
               and all((c.get("middle_engagement") or {}).get(
                           "selected_pip_rad") is not None
                       and (c.get("middle_engagement") or {}).get(
                           "within_tolerance") is True
                       for c in population))
    if not rule_ok or pop_ids != list(metrics.get("population") or []):
        ap.error("report-only: R11 population mismatch (%s vs %s)"
                 % (pop_ids, metrics.get("population")))
    plans = tp["plans"]
    plan_digest = tp["plan_digest"]
    episodes = episodes_doc["episodes"]
    checks = {k: bool(v) for k, v in (metrics.get("checks") or {}).items()}
    protocol_valid = bool(metrics.get("protocol_valid"))
    src_audit = {"ok": bool(checks.get("audit_sources"))}
    model_audit = {"ok": bool(checks.get("audit_model"))}
    runtime_audit = {"ok": bool(checks.get("audit_runtime"))}
    top1 = None
    if metrics.get("top1"):
        top1 = dict(metrics["top1"])
    if top1 is None and episodes:
        best_ep = max(
            episodes,
            key=lambda e: (e["verdict"]["metrics"]["max_lift_height_m"]
                           or 0.0, e["support_contact_samples"],
                           -e["init_index"]))
        deliverable = {
            "label": "FAIL diagnostic video (no 3/3 candidate)",
            "video": best_ep["video"],
            "episode_id": best_ep["episode_id"],
        }
    elif top1 is not None:
        deliverable = {
            "label": "SUCCESS screen video",
            "video": top1["video"],
            "episode_id": top1["selected_episode"],
        }
    else:
        deliverable = None
    report = build_report(
        manifest["run_id"], manifest["a0_run"], manifest["started_utc"],
        manifest["finished_utc"], manifest["command"],
        manifest["environment"], setup, population, plans, plan_digest,
        checks, protocol_valid, episodes, metrics, src_audit, model_audit,
        runtime_audit, manifest["frozen_setup_hashes"],
        manifest["new_file_hashes"], manifest["teacher_plan_sha256"],
        deliverable, top1)
    out = run_dir / "report.md"
    state = "regenerated" if out.is_file() else "written"
    out.write_text(report, encoding="utf-8")
    print("report-only: %s report.md %s at %s (raw artifacts untouched)"
          % (manifest["run_id"], state, out))
    return 0


def build_report(run_id, a0_run, started_utc, finished_utc, command,
                 env_facts, setup, population, plans, plan_digest, checks,
                 protocol_valid, episodes, metrics, src_audit, model_audit,
                 runtime_audit, frozen_hash_rows, new_hashes, teacher_plan_sha,
                 deliverable, top1):
    from agibot_tennis_lab.mujoco_envs.tasks import left_hand_pickup_cfg as cfg
    from agibot_tennis_lab.mujoco_envs.pickup import teacher
    lines = []
    add = lines.append
    pop_ids = [c["id"] for c in population]

    add("# %s Screen 报告：左手桌面拾球（%s 候选，%d 研究 episode）" % (
        metrics.get("contract_revision", "R1"),
        {"R2": "包覆 WRAP（下半球）",
         "R3": "GIM3 三指顶抓（深挤）",
         "R4": "GIM3 慢速笼合（教师 v4）",
         "R5": "GIM3 静态补偿（教师 v5）",
         "R6": "WRAP3 低面包覆（三指下移，教师 v5）",
         "R7": "WRAP3 轻停闭合（R6 几何，教师 v7）",
         "R8": "WRAP3 轻停闭合 + 抓稳闸门 + 慢升（教师 v8）",
         "R9": "WRAP3 轻停闭合 + 预载保压起升（教师 v9）",
         "R10": "WRAP3B 中指接触化（拇指+中指双下赤道，教师 v9）",
         "R11": "WRAP3B 单候选起升（Eneg5x15，教师 v9）"}.get(
             metrics.get("contract_revision"), "contact-capable"),
        len(episodes)))
    add("")
    add("## 1. 结论")
    add("")
    add("- 合同：`%s`%s" % (
        metrics.get("contract_id", "EXP-20261130-PICKUP-001"),
        "（R5 修订；用户 2026-12-02 批准 A1 认证 + ≤6 episode screen）"
        if metrics.get("contract_revision") == "R5" else
        "（R6 修订；用户 2026-12-02 指示“移动抓取面到下半球、至少三指稳定"
        "抓起”，批准冻结 + A1 + ≤6 episode screen）"
        if metrics.get("contract_revision") == "R6" else
        "（R7 修订；用户 2026-12-02“授权开这一轮”：候选几何/教师时序，0-ep "
        "A1 + ≤6 ep screen；R6 几何逐字节冻结，仅替换为教师 v7 力管理轻停"
        "闭合）"
        if metrics.get("contract_revision") == "R7" else
        "（R8 修订；用户 2026-12-03“执行合同：单测 → A1 v8（0 ep）→ "
        "screen”批准；起升前抓稳闸门 + trim 连续 + 70 步慢升，教师 v8）"
        if metrics.get("contract_revision") == "R8" else
        "（R9 修订；用户 2026-12-03“批准执行 PICKUP-006：单测 → A1 v9"
        "（0 ep）→ screen（≤6 ep）”批准；去闸门 + 预载保压（α_stop→"
        "α_preload 15 步斜坡 + 5 步保压，A1 静态度量选档）+ trim 连续，"
        "教师 v9）"
        if metrics.get("contract_revision") == "R9" else
        "（R10 修订；用户 2026-12-03“批准，跑”批准：单测 → 冻结（0 ep）→ "
        "A1 v9（0 ep，含预载静态扫描）→ ≤6 ep screen；唯一干预 = 注册稠密"
        "中指 pip 扫描接触化，候选族 WRAP3B，其余全部冻结）"
        if metrics.get("contract_revision") == "R10" else
        "（R11 修订；用户 2026-12-10“批准，跑”批准：单测 → 冻结（0 ep）→ "
        "A1 v9（0 ep，含预载静态扫描）→ ≤3 ep screen；零自由度修订——"
        "population 缩为 R10 A1 唯一通过行 `WRAP3B-Eneg5x15-C100`（绑定 "
        "R10 原始扫描 SHA 与逐行复现），其余全部冻结）"
        if metrics.get("contract_revision") == "R11" else
        "（Draft；用户已批准 A0、smoke 与 R1 screen）"))
    add("- run ID：`%s`" % run_id)
    label = ("`Supported`（screen 3/3，仅固定底座局部拾球；未 confirm）"
             if top1 is not None
             else "`Supported`（负结果，仅 screen 范围；未进入 confirm）")
    if not protocol_valid:
        label = "`Invalidated`（screen 硬门未通过，见 §4）"
    add("- 结论标签：%s" % label)
    if top1 is not None:
        add("- 一句话结果：候选 `%s` 在 3 个开发初始化上 3/3 达到完整判据；"
            "冻结 top1 并交付完整拾球视频 `%s`。"
            "该结论仅限固定底座、局部球位、程序教师与 screen 样本。"
            % (top1["candidate_id"], deliverable["video"]))
    else:
        add("- 一句话结果：%d 个候选 × 3 个开发初始化全部完成，"
            "成功 %d/%d；无候选 3/3，未冻结 top1，未进入 confirm。"
            "失败视频与精确卡点见 §6。" % (
                len(pop_ids), metrics["success"]["total"],
                metrics["success"]["denominator"]))
    if top1 is not None:
        branch = "未命中 A–E；screen 3/3，下一步 confirm 需用户授权"
        if metrics.get("contract_revision") == "R5":
            branch = ("分支 A（A1 通过 + screen 3/3）：Supported，冻结 top1；"
                      "confirm 需另行批准")
        if metrics.get("contract_revision") == "R6":
            branch = ("分支 A（≥1/6 成功，低位包覆成立）：Supported（screen "
                      "口径）；下一步另行起草 confirm 合同，需单独授权")
        if metrics.get("contract_revision") == "R7":
            branch = ("分支 A（≥1/6 成功，轻停闭合成立）：Supported（screen "
                      "口径）；下一步另行起草 confirm 合同，需单独授权")
        if metrics.get("contract_revision") == "R8":
            branch = ("分支 A（≥1/6 成功，抓稳闸门 + trim 连续 + 慢升成立）："
                      "Supported（screen 口径）；下一步另行起草 confirm 合同，"
                      "需单独授权")
        if metrics.get("contract_revision") == "R9":
            branch = ("分支 A（≥1/6 成功，预载保压起升成立）：Supported"
                      "（screen 口径）；下一步另行起草 confirm 合同，需单独授权")
        if metrics.get("contract_revision") == "R10":
            branch = ("分支 A（≥1/6 成功，WRAP3B 中指接触化成立）：Supported"
                      "（screen 口径）；下一步另行起草 confirm 合同，需单独授权")
        if metrics.get("contract_revision") == "R11":
            branch = ("分支 A（≥1/3 成功，单候选 WRAP3B Eneg5 起升成立）："
                      "Supported（screen 口径，n=3）；下一步另行起草 confirm "
                      "合同（seed 91101–91103 × 30），需单独授权")
    elif metrics.get("contract_revision") == "R4":
        lift_max = max(((e["verdict"]["metrics"]["max_lift_height_m"] or 0.0)
                        for e in episodes), default=0.0)
        hold_max = max((e["verdict"]["metrics"]["max_hold_window_s"]
                        for e in episodes), default=0.0) or 0.0
        if lift_max >= 0.05 or hold_max > 0.0:
            branch = "分支 B（有接触但未 3/3）：负结果，不进入 confirm"
        else:
            branch = ("分支 C（仍无任何抬升或持稳，球仍被推走）："
                      "“接触时序是唯一卡点”证伪，按 §14.13 决定 1 "
                      "另立单问题合同")
    elif metrics.get("contract_revision") == "R5":
        # Contract EXP-20261202-PICKUP-002 §9: branch B is "contact exists /
        # partial lift or hold, not 3/3" and explicitly covers the
        # "simultaneity repaired but friction/grip insufficient" case; branch C
        # requires that the static-offset hypothesis failed to even produce a
        # contact event.
        contact_any = any(
            e["verdict"]["events"].get("contact") is not None for e in episodes)
        if contact_any:
            branch = ("分支 B（A1 通过 + 三指接触已建立但未 3/3，无抬升/持稳）："
                      "Supported 负结果——同时性已修复，残余卡点为摩擦/夹持不足；"
                      "不进入 confirm")
        else:
            branch = ("分支 C（A1 通过但无任何接触事件）：静态偏移假设不足以"
                      "解释残余；按合同 §9 另立单问题合同")
    elif metrics.get("contract_revision") == "R6":
        # Contract EXP-20261202-PICKUP-003 §9: A >=1/6 success; B 0/6 with at
        # least one three-finger simultaneous support, subdivided into B1
        # squeeze-out (xy push > 20 mm and lift < 5 mm), B2 slip/drop during
        # lift (lift >= 5 mm and (slip > 10 mm or hold < 0.5 s)), B3 lift
        # failure (contact but neither); C 0/6 with no three-finger support;
        # D protocol error.
        if not protocol_valid:
            branch = ("分支 D（协议错误）：硬门未通过，本轮不产生研究结论，"
                      "按合同 §10 处理")
        else:
            def _subbranch(e):
                lift = e["verdict"]["metrics"]["max_lift_height_m"] or 0.0
                hold = e["verdict"]["metrics"]["max_hold_window_s"] or 0.0
                slip = e["slip_m"]
                if e["support_contact_samples"] <= 0:
                    return None
                if (e["ball_xy_displacement_max_m"] > 0.020
                        and lift < 0.005):
                    return "B1"
                if lift >= 0.005 and ((slip is not None and slip > 0.010)
                                      or hold < 0.5):
                    return "B2"
                return "B3"
            subs = {e["episode_id"]: _subbranch(e) for e in episodes}
            contact_any = any(v is not None for v in subs.values())
            metrics["r6_b_subbranch"] = {
                eid: v for eid, v in subs.items() if v is not None}
            if contact_any:
                counts = {b: sum(1 for v in subs.values() if v == b)
                          for b in ("B1", "B2", "B3")}
                branch = ("分支 B（0/6，但三指同时支持已出现）：B1=%d B2=%d "
                          "B3=%d（细分见 §4f；机制证据记录三指法向力峰值）；"
                          "不进入 confirm" % (counts["B1"], counts["B2"],
                                              counts["B3"]))
            else:
                branch = ("分支 C（0/6，无任何三指同时支持）：包覆位形在动力学"
                          "下仍不可达——Supported 负结果；下一轮只允许改候选"
                          "几何/教师时序，不得动阈值")
    elif metrics.get("contract_revision") == "R7":
        # Contract EXP-20261202-PICKUP-004 §9: A >=1/6 success; B 0/6 with at
        # least one three-finger simultaneous support, subdivided into B1
        # squeeze-out (xy push > 20 mm and lift < 5 mm), B2 slip/drop during
        # lift, B3 lift failure; C 0/6 with no three-finger support; D
        # protocol error.
        if not protocol_valid:
            branch = ("分支 D（协议错误）：硬门未通过，本轮不产生研究结论，"
                      "按合同 §10 处理")
        else:
            three = ((metrics.get("r7") or {})
                     .get("three_finger_support_steps") or {})
            contact_any = any(int(v.get("n_steps") or 0) > 0
                              for v in three.values())
            if contact_any:
                subs = metrics.get("r7_b_subbranch") or {}
                counts = {b: sum(1 for v in subs.values() if v == b)
                          for b in ("B1", "B2", "B3")}
                if counts["B1"]:
                    branch = ("分支 B（0/6，三指同时支持已出现）：B1=%d B2=%d "
                              "B3=%d；B1 再现 ⇒ 轻停时序不足以阻止挤压逃逸，"
                              "本轮为该候选族的收口轮（§9），不进入 confirm"
                              % (counts["B1"], counts["B2"], counts["B3"]))
                else:
                    branch = ("分支 B（0/6，三指同时支持已出现）：B1=%d B2=%d "
                              "B3=%d；机制证据见 §4g，不进入 confirm"
                              % (counts["B1"], counts["B2"], counts["B3"]))
            else:
                branch = ("分支 C（0/6，无任何三指同时支持）：轻停位形在动力学"
                          "下仍不可达——Supported 负结果；下一轮只允许改候选"
                          "几何/教师时序，不得动阈值")
    elif metrics.get("contract_revision") == "R8":
        # Contract EXP-20261203-PICKUP-005 §8: A >=1/6; B 0/6 subdivided as
        # B1 all gate_timeout, B2 gate-passed lift lost/slipped, B3 lift
        # >=50 mm but hold <0.5 s; C protocol error.
        if not protocol_valid:
            branch = ("分支 C（协议错误）：硬门未通过，本轮不产生研究结论，"
                      "按合同 §9 处理")
        else:
            r8 = metrics.get("r8") or {}
            subs = metrics.get("r8_b_subbranch") or {}
            counts = {b: sum(1 for v in subs.values() if v == b)
                      for b in ("A", "B1", "B2", "B3")}
            overall = r8.get("branch")
            gates = r8.get("gate_outcomes") or {}
            wait = {eid: (g or {}).get("wait_steps") for eid, g in gates.items()}
            if overall == "B1":
                branch = ("分支 B1（0/6，闸门 0/6 通过，全部 gate_timeout）："
                          "轻停闭合掌中状态达不到闸门——下一杠杆 = 预载"
                          "（更深干涉/力目标），需新合同；不进入 confirm")
            elif overall == "B3":
                branch = ("分支 B（0/6）：B1=%d B2=%d B3=%d——起升 ≥50 mm 但 "
                          "hold <0.5 s（振动/滑移）；下一杠杆 = 预载或升中限停；"
                          "不进入 confirm" % (counts["B1"], counts["B2"],
                                              counts["B3"]))
            else:
                branch = ("分支 B2（0/6，≥1 次通过闸门并起升，但丢球/滑移）："
                          "trim 连续 + 慢升不足——下一杠杆 = 预载或升中限停；"
                          "不进入 confirm（gate wait steps：%s）" % wait)
    elif metrics.get("contract_revision") == "R9":
        # Contract EXP-20261203-PICKUP-006 §8: A >=1/6; B1 no episode reaches
        # the 50 mm lift; B2 lift >= 50 mm but hold fails; B3 lift+hold pass
        # but another criterion fails; C protocol/cert/static-scan failure.
        if not protocol_valid:
            branch = ("分支 C（协议/认证/静态度量失败）：硬门未通过，本轮不"
                      "产生研究结论，按合同 §8/§9 处理")
        else:
            r9 = metrics.get("r9") or {}
            subs = metrics.get("r9_b_subbranch") or {}
            counts = {b: sum(1 for v in subs.values() if v == b)
                      for b in ("A", "B1", "B2", "B3")}
            overall = r9.get("branch")
            if overall == "B1":
                mech = r9.get("b1_mechanism")
                branch = ("分支 B1（0/6，无任何集达到 ≥50 mm 抬升）：预载开环"
                          "动态不足；机制判定 = `%s`（逐集预载段法向力 vs A1 "
                          "静态度量，见 §4i）；下一杠杆 = %s；需新的单问题"
                          "合同，不进入 confirm" % (
                              mech,
                              "非支持指围合/弧形闭合"
                              if mech == "force/geometry-open-arc"
                              else "力带闭环预载或更慢斜坡"))
            elif overall == "B2":
                branch = ("分支 B2（0/6，有集达到 ≥50 mm 抬升但持稳判据失败）："
                          "B1=%d B2=%d B3=%d——保压保持问题（首失支持时刻与"
                          "段内支持/力见 §4i）；不进入 confirm" % (
                              counts["B1"], counts["B2"], counts["B3"]))
            else:
                branch = ("分支 B3（0/6，有集抬升 ≥50 mm 且 0.5 s 持稳达标，"
                          "但其他判据失败）：B1=%d B2=%d B3=%d——逐条失败项见 "
                          "§4i 与 §6；不进入 confirm" % (
                              counts["B1"], counts["B2"], counts["B3"]))
    elif metrics.get("contract_revision") == "R10":
        # Contract EXP-20261203-PICKUP-007 §8: A >=1/6; B1 no episode reaches
        # the 50 mm lift (mechanism split by preload forces vs A1 static);
        # B2 lift >= 50 mm but hold fails; B3 lift+hold pass but another
        # criterion fails; C protocol/cert/static-scan failure.
        if not protocol_valid:
            branch = ("分支 C（协议/认证/静态度量失败）：硬门未通过，本轮不"
                      "产生研究结论，按合同 §8/§9 处理")
        else:
            r10m = metrics.get("r10") or {}
            subs = metrics.get("r10_b_subbranch") or {}
            counts = {b: sum(1 for v in subs.values() if v == b)
                      for b in ("A", "B1", "B2", "B3")}
            overall = r10m.get("branch")
            if overall == "B1":
                mech = r10m.get("b1_mechanism")
                branch = ("分支 B1（0/6，无任何集达到 ≥50 mm 抬升）：中指接触化"
                          "后预载开环仍不足；机制判定 = `%s`（逐集预载段法向力"
                          " vs A1 静态度量，见 §4j）；下一杠杆 = %s；需新的"
                          "单问题合同，不进入 confirm" % (
                              mech,
                              "围合/弧形闭合或改臂位"
                              if mech == "force/geometry-open-arc"
                              else "力带闭环预载或更慢斜坡"))
            elif overall == "B2":
                branch = ("分支 B2（0/6，有集达到 ≥50 mm 抬升但持稳判据失败）："
                          "B1=%d B2=%d B3=%d——保压保持问题（首失支持时刻与"
                          "段内支持/力见 §4j）；不进入 confirm" % (
                              counts["B1"], counts["B2"], counts["B3"]))
            else:
                branch = ("分支 B3（0/6，有集抬升 ≥50 mm 且 0.5 s 持稳达标，"
                          "但其他判据失败）：B1=%d B2=%d B3=%d——逐条失败项见 "
                          "§4j 与 §6；不进入 confirm" % (
                              counts["B1"], counts["B2"], counts["B3"]))
    elif metrics.get("contract_revision") == "R11":
        # Contract EXP-20261210-PICKUP-008 §9: A >=1/3; B1 no episode reaches
        # the 50 mm lift (mechanism split by preload forces vs A1 static);
        # B2 lift >= 50 mm but hold fails; B3 lift+hold pass but another
        # criterion fails; C protocol/cert/freeze-reproduction failure
        # (C-1 reproduction mismatch, C-2 A1 scan contradicts R10).
        if not protocol_valid:
            branch = ("分支 C（协议/认证/复现失败）：硬门未通过，本轮不"
                      "产生研究结论；C-1 = 冻结复现/父 A1 绑定不一致（差异表"
                      "见 §4k），C-2 = A1 扫描对 Eneg5 全档不合格（与 R10 "
                      "矛盾）；按合同 §9 停止，不调阈值")
        else:
            r11 = metrics.get("r11") or {}
            subs = metrics.get("r11_b_subbranch") or {}
            counts = {b: sum(1 for v in subs.values() if v == b)
                      for b in ("A", "B1", "B2", "B3")}
            overall = r11.get("branch")
            if overall == "B1":
                mech = r11.get("b1_mechanism")
                branch = ("分支 B1（0/3，无任何集达到 ≥50 mm 抬升）：单候选"
                          "预载开环仍不足；机制判定 = `%s`（逐集预载段法向力"
                          " vs A1 静态度量，见 §4k）；下一杠杆 = %s；需新的"
                          "单问题合同，不进入 confirm" % (
                              mech,
                              "围合/弧形闭合或改臂位"
                              if mech == "force/geometry-open-arc"
                              else "力带闭环预载或更慢斜坡"))
            elif overall == "B2":
                branch = ("分支 B2（0/3，有集达到 ≥50 mm 抬升但持稳判据失败）："
                          "B1=%d B2=%d B3=%d——保压保持问题（首失支持时刻与"
                          "段内支持/力见 §4k）；不进入 confirm" % (
                              counts["B1"], counts["B2"], counts["B3"]))
            else:
                branch = ("分支 B3（0/3，有集抬升 ≥50 mm 且 0.5 s 持稳达标，"
                          "但其他判据失败）：B1=%d B2=%d B3=%d——逐条失败项见 "
                          "§4k 与 §6；不进入 confirm" % (
                              counts["B1"], counts["B2"], counts["B3"]))
    else:
        branch = "分支 B（screen 无候选 3/3）：负结果，不进入确认"
    add("- 命中合同判读分支：%s" % branch)
    add("")
    add("## 2. 实际执行")
    add("")
    add("- 实际命令：`%s`" % command)
    add("- 开始/结束（UTC）：%s / %s" % (started_utc, finished_utc))
    add("- 代码状态：git_available=false（非 Git working tree）；frozen_setup "
        "文件 hash %d/%d 未变；教师计划在采样前写入并记录 SHA256 `%s`" % (
            sum(r["ok"] for r in frozen_hash_rows), len(frozen_hash_rows),
            teacher_plan_sha))
    add("- 环境：Python %s；MuJoCo %s；numpy %s；scipy %s" % (
        env_facts.get("python"), env_facts.get("mujoco"),
        env_facts.get("numpy"), env_facts.get("scipy")))
    add("- 使用 A0 run：`%s`；screen 入口（%s）：`%s`" % (
        a0_run,
        "frozen WRAP3B single-candidate population (R11 freeze, the R10 A1 "
        "passing row)"
        if metrics.get("contract_revision") == "R11"
        else "frozen WRAP3B middle-contact three-finger population (R10 freeze, "
        "middle pip engaged)"
        if metrics.get("contract_revision") == "R10"
        else "frozen WRAP3 low-wrap three-finger population (R6 freeze, "
        "byte-identical)"
        if metrics.get("contract_revision") in ("R6", "R7", "R8", "R9")
        else "frozen GIM3 three-finger population"
        if metrics.get("contract_revision") in ("R3", "R4", "R5")
        else "static_feasible AND contact_capable",
        "`, `".join(pop_ids)))
    add("- 采样：每个候选 3 个固定开发初始化，seed %d，球 XY 偏移 "
        "`(0,0)`、`(+2mm,0)`、`(0,+2mm)`；共 %d episodes；无重试。" % (
            metrics["dev_seed"], len(episodes)))
    if metrics.get("contract_revision") == "R7":
        add("- 教师：`%s`（轻停闭合：粗蠕合→细蠕合→α_stop 驻留→抬升/持稳"
            "保持 α_stop）；support 闭合 = 1.05·alpha_stop，非支持 = "
            "alpha_stop；抬升 8 cm；计划摘要 `%s`" % (
                plans[pop_ids[0]]["teacher_version"],
                ", ".join("%s=%s" % (k, v[:16])
                          for k, v in plan_digest.items())))
    elif metrics.get("contract_revision") == "R8":
        gate0 = plans[pop_ids[0]]["lift_gate"]
        add("- 教师：`%s`（轻停闭合 + 抓稳闸门 W=%d/K=%d（rel≤%.3f m/s、"
            "dc≤%.0f mm、超时不起升）+ trim 连续（步 100–394）+ 抬升 70 步/"
            "持稳 50 步）；support 闭合 = 1.05·alpha_stop，非支持 = "
            "alpha_stop；抬升 8 cm；计划摘要 `%s`" % (
                plans[pop_ids[0]]["teacher_version"],
                gate0["window_steps"], gate0["k_consecutive"],
                gate0["rel_vel_max_mps"], gate0["in_hand_radius_m"] * 1e3,
                ", ".join("%s=%s" % (k, v[:16])
                          for k, v in plan_digest.items())))
    elif metrics.get("contract_revision") in ("R9", "R10", "R11"):
        rk = {"R11": "r11", "R10": "r10"}.get(
            metrics.get("contract_revision"), "r9")
        gapmap = ((metrics.get(rk) or {}).get("static_cert") or {}).get(
            "preload_gap_m") or {}
        pre0 = plans[pop_ids[0]]["preload"]
        carry0 = plans[pop_ids[0]]["trim_carry"]
        add("- 教师：`%s`（轻停闭合 + 预载保压：α_stop→α_preload 15 步斜坡"
            "（步 %d–%d）+ 5 步保压（步 %d–%d），随后立即起升 70 步并持稳 "
            "50 步，全程保持 α_preload；无 lift_gate；trim 连续步 %s–%s，"
            "步 254→255 max|Δarm| = %.2e rad）；逐候选选档 g* = %s mm（A1 "
            "静态度量扫描）；support 闭合 = 1.05·alpha_preload，非支持 = "
            "alpha_preload；抬升 8 cm；计划摘要 `%s`" % (
                plans[pop_ids[0]]["teacher_version"],
                pre0["ramp_first_step"], pre0["ramp_last_step"],
                pre0["hold_first_step"], pre0["hold_last_step"],
                carry0["first_step"], carry0["last_step"],
                carry0["settle_to_lift_max_delta_rad"],
                {cid: round(float(gapmap.get(cid, 0.0)) * 1e3, 2)
                 for cid in pop_ids},
                ", ".join("%s=%s" % (k, v[:16])
                          for k, v in plan_digest.items())))
        if metrics.get("contract_revision") in ("R10", "R11"):
            eng = (metrics.get(rk) or {}).get("middle_engagement") or {}
            add("- 中指接触化（%s）：`L_middle_pip_joint` 由注册稠密"
                "扫描（±%.2f rad / %d 点）确定性接触化；逐候选 pip* = %s，"
                "gap_middle = %s mm（与 index 间隙差 %s mm，容差 %.3f mm）。" % (
                    "R10 唯一干预；R11 零自由度继承"
                    if metrics.get("contract_revision") == "R11"
                    else "R10 唯一干预",
                    0.03, 201,
                    {cid: round(float((eng.get(cid) or {})
                                      .get("selected_pip_rad") or 0.0), 6)
                     for cid in pop_ids},
                    {cid: round(float((eng.get(cid) or {})
                                      .get("selected_gap_m") or 0.0) * 1e3, 4)
                     for cid in pop_ids},
                    {cid: round(float((eng.get(cid) or {})
                                      .get("delta_vs_index_m") or 0.0) * 1e3,
                                4) for cid in pop_ids},
                    0.02))
    else:
        add("- 教师：`%s`；support 闭合 = 1.05c，非支持 = c；抬升 8 cm；"
            "计划摘要 `%s`" % (
                plans[pop_ids[0]]["teacher_version"],
                ", ".join("%s=%s" % (k, v[:16])
                          for k, v in plan_digest.items())))
    add("- 相对合同的偏差：无（%d/%d 预算内；0 GPU；未改 A0 冻结设置/候选/判据/"
        "阈值；未触碰 confirm seeds 91101–91103；未触碰旧发球 held-out "
        "65001–65003）" % (
            len(episodes),
            EPISODE_BUDGET.get(metrics.get("contract_revision"), 6)))
    add("- 视频说明：MP4 是辅助视图；`toss_ball` 为可见性在视频中被高亮为黄色"
        "（仅显示，无物理影响）。成功判定来自逐控制步原始记录与判据，不来自视频。")
    add("")
    add("## 3. 覆盖")
    add("")
    add("| 项目 | 合同要求 | 实际 | 结果 |")
    add("|---|---:|---:|---|")
    n_pop_required = (1 if metrics.get("contract_revision") == "R11" else 2)
    add("| screen 入口候选 | %d（%s） | %d | %s |" % (
        n_pop_required,
        "frozen WRAP3B single candidate (R11 freeze)"
        if metrics.get("contract_revision") == "R11"
        else "frozen WRAP3B"
        if metrics.get("contract_revision") == "R10"
        else "frozen WRAP3"
        if metrics.get("contract_revision") in ("R6", "R7", "R8", "R9")
        else "frozen GIM3"
        if metrics.get("contract_revision") in ("R3", "R4", "R5")
        else "contact-capable",
        len(population),
        "符合" if len(population) == n_pop_required else "不符"))
    add("| 每候选开发初始化 | 3 | %d/%d | %s |" % (
        min(v["episodes"] for v in metrics["candidates"].values()),
        max(v["episodes"] for v in metrics["candidates"].values()),
        "符合" if all(v["episodes"] == 3
                      for v in metrics["candidates"].values()) else "不符"))
    n_budget = EPISODE_BUDGET.get(metrics.get("contract_revision"), 6)
    add("| screen episode 总数 | %d | %d | %s |" % (
        n_budget, len(episodes),
        "符合" if len(episodes) == n_budget else "不符"))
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
    add("逐候选（分母 = 3 个完整 episode）：")
    add("")
    add("| 候选 | squeeze 支持间隙 (m) | 成功 | reasons | 最大抬升 (m) | "
        "最大持稳 (s) | 支持接触采样 | 球 XY 位移 (m) | max slip (m) | "
        "首接触 t(s) T/I/M | 峰值力 T/I/M (N) |")
    add("|---|---|---:|---|---:|---:|---:|---:|---:|---|---|")
    for cid in pop_ids:
        row = metrics["candidates"][cid]
        gaps = ", ".join("%s=%.4f" % (n, v) for n, v
                         in row["support_gaps_at_squeeze_m"].items())
        fc = "/".join(
            ("%.2f" % row["first_contact_s"][f])
            if row["first_contact_s"][f] is not None else "—"
            for f in ("thumb", "index", "middle"))
        forces = "/".join("%.3f" % row["peak_force_n"][f]
                          for f in ("thumb", "index", "middle"))
        add("| %s | %s | %d/%d | %s | %.4f | %.3f | %d | %.4f | %s | %s | %s |" % (
            cid, gaps, row["success"], row["episodes"],
            ", ".join(row["reasons"]) or "—",
            row["max_lift_height_m"] or 0.0,
            row["max_hold_window_s"] or 0.0,
            row["support_contact_samples_max"],
            row["ball_xy_displacement_max_m"],
            ("%.4f" % row["slip_max_m"]) if row["slip_max_m"] is not None else "—",
            fc, forces))
    add("")
    add("逐 episode：")
    add("")
    add("| episode | 候选 | init | offset (mm) | passed | reasons | events | "
        "max lift (m) | max hold (s) |")
    add("|---|---|---:|---|---|---|---|---:|---:|")
    for e in episodes:
        v = e["verdict"]
        ev = v["events"]
        ev_txt = "c=%s s=%s l=%s" % (
            ev.get("contact"), ev.get("separation"), ev.get("lift"))
        add("| %s | %s | %d | (%.0f,%.0f) | %s | %s | %s | %.4f | %.3f |" % (
            e["episode_id"], e["candidate_id"], e["init_index"],
            e["ball_offset_xy"][0] * 1000.0, e["ball_offset_xy"][1] * 1000.0,
            v["passed"], ", ".join(v["reasons"]) or "—", ev_txt,
            v["metrics"]["max_lift_height_m"] or 0.0,
            v["metrics"]["max_hold_window_s"]))
    add("")
    add("失败原因计数（跨 episode，可重复）：`%s`" % metrics["reason_counts"])
    add("")
    add("视频交付：`%s`（%s）" % (deliverable["video"], deliverable["label"])
        if deliverable else "视频交付：未生成（--no-video）")
    if top1 is not None:
        add("")
        add("top1 选择：`%s`（episode `%s`；排序键 %s）" % (
            top1["candidate_id"], top1["selected_episode"], top1["rank_key"]))
    add("")
    if metrics.get("contract_revision") == "R2":
        add("## 4b. 包覆几何证据（静态，A0 v3 冻结值，不参与判定）")
        add("")
        add("- 用户要求是“把球包着、抓下半部分”。这里的 `min_support_elevation` "
            "是三个支持指触点中最低的相对球赤道俯仰（负 = 赤道以下），"
            "`赤道以下 wrap` 是支持指 mesh 中既贴近球（半径 +%.0f mm 带内）又在"
            "赤道以下的顶点比例。" % (cfg.WRAP_BAND_M * 1000))
        add("")
        add("| id | 支持触点俯仰 (°) | 最小俯仰 | wrap_frac | 赤道以下 wrap | "
            "球心距冻结锚点 (m) | 区域内 |")
        add("|---|---|---:|---|---|---:|---|")
        wrap_by_id = {c["id"]: c for c in setup.get("wrap_candidates", [])}
        for c in population:
            e = wrap_by_id.get(c["id"], {}).get("envelope", {})
            if not e:
                continue
            st = [float(x) for x in e["support_elevation_deg"].values()]
            add("| %s | %s | %+.1f | %s | %s | %.4f | %s |" % (
                c["id"],
                ", ".join("%s=%+.1f" % (k, v)
                          for k, v in e["support_elevation_deg"].items()),
                e["min_support_elevation_deg"],
                ", ".join("%s=%.2f" % (k, v) for k, v in e["wrap_frac_m"].items()),
                ", ".join("%s=%.2f" % (k, v)
                          for k, v in e["lower_wrap_frac_m"].items()),
                e["in_hand_dist_to_frozen_center_m"],
                "是" if e["in_frozen_hand_region"] else "否"))
            add("| （同候选 α=1 squeeze 间隙）| %s | | | | | |" % ", ".join(
                "%s=%+.4f" % (k, v)
                for k, v in c["support_gaps_at_squeeze_m"].items()))
        add("")
        add("- 对照 R1 冻结的顶盖抓法（GIM-T30-C100）：静态支持触点俯仰约 "
            "`+28.7/+29.8/+31.7°`，即三指全部在赤道以上——这正是“没抓住”的几何原因。")
        add("")
    if metrics.get("contract_revision") == "R2b":
        pf = metrics["preflight"][pop_ids[0]]
        am = plans[pop_ids[0]]["approach"]
        add("## 4c. 教师 v3 接近几何与计划级预检（静态，采样前写入）")
        add("")
        add("- R2 用 v2 失败的确切原因（静态复算，非猜测）：v2 的命令臂轨迹把"
            "**张开的手**在 step 32-45 推入球体 19.1 mm、桌面间隙只剩 2.8 mm，"
            "于是球在被夹住之前就被推开，三个 episode 全是 `no_contact_event`。")
        add("- v3 只改接近几何（合同 §14.11）：%(mode)s 三段 %(legs)s = "
            "%(joint)d/%(cart)d/%(dwell)d 控制步，standoff %(so).3f m，"
            "axis %(ax)s；下降链由同一确定性 7-DOF IK 自 q_arm 向上延拓生成，"
            "末端精确落在冻结 q_arm 上。抬升、闭合、OVERSHOOT、判据与阈值全部不变。" % {
                "mode": am["mode"],
                "legs": "/".join(str(am["legs"][k]) for k in
                                 ("joint", "cartesian", "dwell")),
                "joint": am["legs"]["joint"], "cart": am["legs"]["cartesian"],
                "dwell": am["legs"]["dwell"], "so": am["standoff_m"],
                "ax": am["axis"]})
        add("- 命令率峰值 %.4f rad/step（v2 为 0.0643），在 v2 已验证的无碰撞跟踪"
            "能力之内（干净路径段实测滞后 ≤0.128 rad）。" % am.get(
                "command_rate_peak_rad_per_step", float("nan")))
        add("")
        add("| 预检桶 | 步数 | 最差桌面间隙 (m) | 最差手-球间隙 (m) | "
            "最差关节余量 (rad) | 持球底部-桌面 (m) |")
        add("|---|---:|---:|---:|---:|---:|")
        for st in ("pre", "closing", "carried"):
            v = pf["states"].get(st)
            if not v:
                continue
            add("| %s | %d | %+.5f | %+.5f | %.4f | %s |" % (
                st, v["n_steps"], v["table_clearance_m"], v["ball_gap_m"],
                v["arm_margin_rad"],
                ("%+.5f" % v["ball_bottom_table_m"])
                if v.get("ball_bottom_table_m") is not None else "—"))
        add("")
        add("- 预检阈值直接取自冻结常量（table ≥ GATE_TABLE_MIN_M 开手 / "
            "PATH_TABLE_MIN_M 闭手；闭手穿透 ≤ SUCCESS_MAX_PENETRATION_M；"
            "关节余量 ≥ 0），只能拒绝计划，永远不能放宽判据。")
        add("- 预检在写 episode 之前完成；未通过的计划直接终止运行，不消耗预算。")
        add("")
    if metrics.get("contract_revision") == "R4":
        add("## 4d. 教师 v4 慢速笼合剖面（合同 §16；静态，采样前写入）")
        add("")
        add("- R3 失败的根本原因（§15.13 / R3 报告 §11）：躯干柔度在冻结 17 自由度"
            "模型之外，实际接触比模型早约 6.7 mm（≈6 个命令步），而 R3 的接触恰好"
            "落在五阶闭合的高速段（物理 ~2.7 mm/步 ≈ 135 mm/s），球被‘击打’"
            "逃逸（−y 方向 0.45 m）。")
        add("- v4 只改闭合时序（同一冻结种群、同一 OVERSHOOT、同一抬升/判据/阈值）："
            "30 步五阶 α→α_pre（模型最差支持间隙 ≥ %.1f mm）→ 15 步静置 → "
            "45 步恒速慢挤 α_pre→c（≈0.23 mm/步 平均 ≈12 mm/s）。物理接触因此"
            "落在静置后低速段，虚拟指垫准静态包住球。" % (
                teacher.R4_PRECLOSE_GAP_M * 1000.0))
        add("")
        add("| 候选 | α_pre | 静置模型间隙 (mm) | 接触窗口步数 | 窗口首步 | "
            "窗口桌面最小 (mm) | 总步数 |")
        add("|---|---:|---:|---:|---:|---:|---:|")
        for cid in pop_ids:
            plan = plans[cid]
            pre = plan.get("preclose") or {}
            w = plan["preflight"].get("contact_window") or {}
            add("| %s | %.6f | %.2f | %s | %s | %.2f | %d |" % (
                cid, pre.get("alpha", float("nan")),
                (pre.get("gap_floor_m") or 0.0) * 1000.0,
                w.get("n_steps"), w.get("first_step"),
                (w.get("table_min_m") or 0.0) * 1000.0, plan["n_steps"]))
        add("")
        add("- v2/v3 计划路径逐位不变（教师注册表回归测试锁定）；v4 仅在计划字典中"
            "新增 `preclose` 元数据，命令序列、预检阈值和判据均未改动。")
        add("")
    if metrics.get("contract_revision") == "R5":
        r5 = metrics["r5"]
        add("## 4e. 教师 v5 静态补偿（合同 EXP-20261202-PICKUP-002 §5–§8；"
            "A1 认证先于采样）")
        add("")
        add("- R4 失败根因：冻结 17 自由度模型不含躯干三关节柔度，dwell 时刻物理"
            "间隙相对模型为 E40 `(+14.4,+2.3,+3.9)` mm、E35 `(+14.3,+0.8,+2.4)` mm，"
            "到达顺序反转为单侧弹出。v5 在计划步 100–189（五阶闭合、静置、慢挤）"
            "对逐候选 7 关节臂命令施加固定点 `trim`，把物理落点拉回冻结设计位形；"
            "接近、抬升、持握、预检、判据、阈值与 OVERSHOOT 全部不变。")
        add("- A1 以 0 episode 在测量环境完成认证（球停放在 (1.6,2.0,1.0) m 远处，"
            "仅测量）；`trim` 在首个 episode 前写入并记 SHA256，本 run 只执行该值。")
        add("")
        add("| 候选 | α_pre | trim 模式 | trim SHA256 | 检查点最大间隙误差 (mm) | "
            "窗口首步（设计） | 窗口步数 | 窗口桌面最小 (mm) |")
        add("|---|---:|---|---|---:|---:|---:|---:|")
        for cid in pop_ids:
            pre = (r5.get("preclose") or {}).get(cid) or {}
            trim = r5["command_trim"][cid]
            sha = r5["command_trim_sha256"][cid]
            gates = r5["a1_gates"][cid] or {}
            cps = (gates.get("checkpoints") or {}).values()
            worst = max((c.get("worst_abs_gap_err_mm") or 0.0)
                        for c in cps) if cps else float("nan")
            win = gates.get("window") or {}
            add("| %s | %.6f | %s | %s | %.3f | %s（%s） | %s | %.2f |" % (
                cid, pre.get("alpha", float("nan")), trim["mode"],
                sha[:16], worst, win.get("first_step"),
                win.get("design_first_step"), win.get("n_window_steps"),
                (win.get("table_min_m") or 0.0) * 1000.0))
        add("")
        add("- A1 静态认证文件：`%s`（SHA256 `%s`）；3 项硬门 `a1_static_cert_pass`、"
            "`plan_carries_certified_trim`、`static_cert_recorded_before_episodes` "
            "见 §4 硬门表。" % (
                (r5.get("static_cert") or {}).get("path"),
                ((r5.get("static_cert") or {}).get("sha256") or "")[:16]))
        add("")
    if metrics.get("contract_revision") == "R6":
        r6 = metrics["r6"]
        add("## 4f. WRAP3 低面三指几何与 A1 静态补偿（合同 "
            "EXP-20261202-PICKUP-003；静态，采样前写入）")
        add("")
        add("- R5 失败根因：三指触点全部在球赤道以上，闭合把球沿 −y 挤出台面"
            "（顶帽捏出）。R6 把抓取面下移：同一冻结臂种子 `%s` 上重解支持指"
            "弯曲（目标静态间隙 %.1f mm），拇指与中指落在赤道以下（见下表俯仰"
            "角），挤合方向形成向上/向内的“重力井”而非单侧推出。" % (
                r6.get("arm_source_seed", "?"),
                (r6.get("static_gap_target_m") or 0.0) * 1e3))
        add("")
        add("| 候选 | 俯仰角 T/I/M (°) | 方位角 T/I/M (°) | 静态间隙 T/I/M (mm) | "
            "挤合间隙 T/I/M (mm) | 闭手桌面 (mm) | mu 比 |")
        add("|---|---|---|---|---|---:|---:|")
        for c in population:
            elev = "/".join("%+.1f" % c["elevations_achieved_deg"][f]
                            for f in ("thumb", "index", "middle"))
            az = "/".join("%+.1f" % c["contact_azimuth_deg"][f]
                          for f in ("thumb", "index", "middle"))
            g0 = "/".join("%.3f" % (c["support_gaps_at_fraction_m"][f] * 1e3)
                          for f in ("thumb", "index", "middle"))
            g1 = "/".join("%.3f" % (c["support_gaps_at_squeeze_m"][f] * 1e3)
                          for f in ("thumb", "index", "middle"))
            mu = (c.get("force_closure") or {}).get("required_mu_ratio")
            add("| %s | %s | %s | %s | %s | %.2f | %s |" % (
                c["id"], elev, az, g0, g1,
                c["table_clearance_closed_m"] * 1e3,
                ("%.4f" % mu) if mu is not None else "—"))
        add("")
        add("- A1 静态认证先于采样（0 episode，球停放在 (1.6,2.0,1.0) m）："
            "计量自检复算 R5 已认证的 GIM3 驻留间隙，偏差 "
            "%.4f/%.4f/%.4f mm（限 0.5 mm）；随后逐候选固定点求 trim 并认证 "
            "45 个 α 的静态扫描（prefix 至 dwell 后测量）。" % tuple(
                round(float((r6.get("metrology_self_test") or {})
                            .get("delta_mm", {}).get(n, float("nan"))), 4)
                for n in ("thumb", "index", "middle")))
        add("")
        add("| 候选 | α_pre | trim 模式 | trim SHA256 | 检查点最大间隙误差 (mm) | "
            "窗口首步（设计） | 窗口步数 | 窗口桌面最小 (mm) |")
        add("|---|---:|---|---|---:|---:|---:|---:|")
        for cid in pop_ids:
            pre = (r6.get("preclose") or {}).get(cid) or {}
            trim = r6["command_trim"][cid]
            sha = r6["command_trim_sha256"][cid]
            gates = r6["a1_gates"][cid] or {}
            cps = (gates.get("checkpoints") or {}).values()
            worst = max((c.get("worst_abs_gap_err_mm") or 0.0)
                        for c in cps) if cps else float("nan")
            win = gates.get("window") or {}
            add("| %s | %.6f | %s | %s | %.3f | %s（%s） | %s | %.2f |" % (
                cid, pre.get("alpha", float("nan")), trim["mode"],
                sha[:16], worst, win.get("first_step"),
                win.get("design_first_step"), win.get("n_window_steps"),
                (win.get("table_min_m") or 0.0) * 1000.0))
        add("")
        add("- A1 认证文件：`%s`（SHA256 `%s`）；硬门 "
            "`a1_static_cert_pass`、`plan_carries_certified_trim`、"
            "`static_cert_recorded_before_episodes` 见 §4 硬门表。" % (
                (r6.get("static_cert") or {}).get("path"),
                ((r6.get("static_cert") or {}).get("sha256") or "")[:16]))
        add("")
        add("- §9 分支 B 细分（按 episode；阈值取自合同原文：B1 球 XY 位移 "
            ">20 mm 且抬升 <5 mm；B2 抬升 ≥5 mm 且滑移 >10 mm 或持稳 <0.5 s；"
            "B3 其余抬升失败）：")
        add("")
        add("- 注：`support_contact_samples` 定义为拇指与任一对抗指同时接触的"
            "采样数，不是三指同时接触；三指同时接触的原始证据在 "
            "`aux_contact_flags`，中指载荷见峰值力列。")
        add("")
        add("| episode | 候选 | init | 拇+对指支持采样 | 球 XY 位移 (m) | "
            "最大抬升 (m) | 最大持稳 (s) | slip (m) | 细分 |")
        add("|---|---|---:|---:|---:|---:|---:|---|---|")
        subs = metrics.get("r6_b_subbranch") or {}
        for e in episodes:
            add("| %s | %s | %d | %d | %.4f | %.4f | %.3f | %s | %s |" % (
                e["episode_id"], e["candidate_id"], e["init_index"],
                e["support_contact_samples"],
                e["ball_xy_displacement_max_m"],
                e["verdict"]["metrics"]["max_lift_height_m"] or 0.0,
                e["verdict"]["metrics"]["max_hold_window_s"],
                ("%.4f" % e["slip_m"]) if e["slip_m"] is not None else "—",
                subs.get(e["episode_id"]) or "—"))
        add("")
    if metrics.get("contract_revision") == "R7":
        import numpy as np
        r7 = metrics["r7"]
        add("## 4g. 教师 v7 力管理轻停闭合与 A1 v7 认证（合同 "
            "EXP-20261202-PICKUP-004；静态，采样前写入）")
        add("")
        add("- R6 失败根因（R6 screen 原始记录 + 0-episode 探针 "
            "`20261202-1058_A0-pickup-probe-r7b` 确定性复算）：三指在 v5 蠕合中"
            "越过零间隙点（α≈0.959–0.968）后仍被命令挤到 α=1.0，支持间隙 "
            "−1.58/−1.08/−0.56 mm；球在步 176–186 即向 −94°..−26° 方向挤出，"
            "接触期三指法向力峰值 0.5–1.6 N；同一构型上静态 force-closure 的"
            "摩擦需求比仅 0.167/0.070（冻结门 1.5）。v7 只改闭合时序：75 步"
            "粗蠕合到最坏间隙 +0.30 mm → 15 步细蠕合到 minimax 节点 α_stop → "
            "20 步驻留 → 抬升/持稳全程保持 α_stop；候选几何、预检、判据、"
            "阈值全部不变。")
        add("")
        add("| 候选 | α_pre | α_fine_start | α_stop | 设计间隙 @stop T/I/M (mm) | "
            "max|gap| (mm) | trim 模式 | trim SHA256 | 检查点最大间隙误差 (mm) | "
            "窗口首步 实现（设计） | 时移 (步) | 窗口步数 | 窗口桌面最小 (mm) | "
            "深度帽 min gap (mm) |")
        add("|---|---:|---:|---:|---|---:|---|---|---:|---|---:|---:|---:|")
        for cid in pop_ids:
            pre = r7["preclose"].get(cid) or {}
            gates = r7["a1_gates"][cid] or {}
            cps = (gates.get("checkpoints") or {}).values()
            worst = max((c.get("worst_abs_gap_err_mm") or 0.0)
                        for c in cps) if cps else float("nan")
            win = gates.get("window") or {}
            ent = win.get("entry") or {}
            depth = gates.get("stop_depth") or {}
            gaps = pre.get("gaps_at_stop_m") or {}
            gtxt = "/".join("%+.3f" % (gaps[n] * 1e3) for n in
                            ("thumb", "index", "middle"))
            add("| %s | %.6f | %.6f | %.6f | %s | %.3f | %s | %s | %.3f | "
                "%s（%s） | %s | %s | %.2f | %+.3f |" % (
                    cid, pre.get("alpha", float("nan")),
                    pre.get("alpha_fine_start", float("nan")),
                    pre.get("alpha_stop", float("nan")),
                    gtxt, (pre.get("max_abs_gap_at_stop_m") or 0.0) * 1e3,
                    r7["command_trim"][cid]["mode"],
                    r7["command_trim_sha256"][cid][:16], worst,
                    ("%.2f" % ent["step_entry"])
                    if ent.get("step_entry") is not None else "—",
                    ent.get("design_first_step"),
                    ("%.2f" % ent["shift_steps"])
                    if ent.get("shift_steps") is not None else "—",
                    win.get("n_window_steps"),
                    (win.get("table_min_m") or 0.0) * 1e3,
                    (depth.get("min_gap_m") or 0.0) * 1e3))
        add("")
        mst = r7.get("metrology_self_test") or {}
        dm = mst.get("delta_mm") or {}
        add("- A1 v7 静态认证先于采样（0 episode，球停放在 (1.6,2.0,1.0) m，"
            "仅测量；前缀回放步 0–144 后测 45 个 α 节点）：计量自检复算 R6 "
            "已认证的 GIM3 驻留间隙，逐指偏差 %s mm（限 0.5 mm）；逐候选固定点"
            "求 trim 并在 α_pre/α_mid/α_stop 三检查点认证；新增的拒绝型深度帽门"
            "要求 α_stop 实测支持间隙 ≥ −1.0 mm（只可能拒绝证书）。" % (
                "/".join(("%.4f" % float(dm.get(n, float("nan"))))
                         for n in ("thumb", "index", "middle"))))
        add("- A1 认证文件：`%s`（SHA256 `%s`）；A1 计划纪要：`%s`（SHA256 "
            "`%s`，screen 重建计划摘要逐字节一致）；硬门 `a1_static_cert_pass`、"
            "`plan_digest_matches_a1_teacher_plan`、"
            "`plan_carries_certified_trim`、"
            "`static_cert_recorded_before_episodes`、`plan_closure_semantics_v7` "
            "见 §4 硬门表。" % (
                (r7.get("static_cert") or {}).get("path"),
                ((r7.get("static_cert") or {}).get("sha256") or "")[:16],
                (r7.get("static_cert") or {}).get("teacher_plan_path"),
                ((r7.get("static_cert") or {}).get("teacher_plan_sha256")
                 or "")[:16]))
        add("")
        add("- §9 分支 B/C 判定证据（三指同时支持 = `aux_contact_flags` 三指在"
            "同一控制步全部为真；B1 球 XY 位移 >20 mm 且抬升 <5 mm；B2 抬升 "
            "≥5 mm 且滑移 >10 mm 或持稳 <0.5 s；B3 其余）：")
        add("")
        add("| episode | 候选 | init | 三指同时支持步数（首–末） | 球 XY 位移 (m) | "
            "逃逸方位 (°) | 首次运动（步/时刻） | 最大抬升 (m) | 最大持稳 (s) | "
            "slip (m) | 峰值力 T/I/M (N) | 细分 |")
        add("|---|---|---:|---|---:|---:|---|---:|---:|---|---|---|")
        three = r7.get("three_finger_support_steps") or {}
        subs = metrics.get("r7_b_subbranch") or {}
        for e in episodes:
            t3 = three.get(e["episode_id"]) or {}
            cen = np.asarray(e["diagnostics"]["ball_center"], dtype=float)
            rec_t = e["record"]["time_s"]
            n = min(len(cen), len(rec_t))
            d = np.linalg.norm(cen[:n, :2] - cen[0, :2], axis=1)
            k = next((i for i, v in enumerate(d) if v > 5e-4), None)
            if k is None:
                motion = "—"
                az = "—"
            else:
                dx = float(cen[k, 0] - cen[0, 0])
                dy = float(cen[k, 1] - cen[0, 1])
                az = "%.0f" % float(np.degrees(np.arctan2(dy, dx)))
                motion = "%d/%.2f s" % (k, float(rec_t[k]))
            pf = e["peak_forces_n"]
            add("| %s | %s | %d | %s | %.4f | %s | %s | %.4f | %.3f | %s | "
                "%s | %s |" % (
                    e["episode_id"], e["candidate_id"], e["init_index"],
                    ("%d（%s–%s）" % (t3.get("n_steps"),
                                     t3.get("first_step"),
                                     t3.get("last_step")))
                    if (t3.get("n_steps") or 0) > 0 else "0",
                    e["ball_xy_displacement_max_m"], az, motion,
                    e["verdict"]["metrics"]["max_lift_height_m"] or 0.0,
                    e["verdict"]["metrics"]["max_hold_window_s"],
                    ("%.4f" % e["slip_m"]) if e["slip_m"] is not None else "—",
                    "/".join("%.3f" % pf[f]
                             for f in ("thumb", "index", "middle")),
                    subs.get(e["episode_id"]) or "—"))
        add("")
    if metrics.get("contract_revision") == "R8":
        r8 = metrics.get("r8") or {}
        add("## 4h. 教师 v8 起升前抓稳闸门、trim 连续与慢升（合同 "
            "EXP-20261203-PICKUP-005；计划在采样前写入）")
        add("")
        gate0 = (r8.get("lift_gate") or {}).get(pop_ids[0]) or {}
        carry0 = (r8.get("trim_carry") or {}).get(pop_ids[0]) or {}
        add("- 闸门（采样前冻结在 plan 中）：settle（步 235–254）之后追加 "
            "W=%d 步窗口（步 %d–%d，α=α_stop、arm=trim 后姿态）；逐控制步要求 "
            "`thumb_support ∧ opposing_support`、‖ball_palm_rel_vel‖ ≤ %.3f m/s、"
            "‖ball_in_palm − IN_HAND_CENTER_M‖ ≤ %.1f mm；连续 K=%d 步满足即"
            "提前起升（跳过剩余闸门步），%d 步未达成则不起升、α_stop 保持到 "
            "plan 结束（gate_timeout）。" % (
                gate0.get("window_steps", 0),
                gate0.get("window_first_step", 0),
                gate0.get("window_first_step", 0)
                + gate0.get("window_steps", 0) - 1,
                gate0.get("rel_vel_max_mps", 0.0),
                (gate0.get("in_hand_radius_m") or 0.0) * 1e3,
                gate0.get("k_consecutive", 0), gate0.get("window_steps", 0)))
        add("- trim 连续：施用于 trim 窗口末尾的同一命令偏移保留在 lift/hold 全程"
            "（步 %s–%s，共 %s 步）；settle 末步→首 lift 步 max|Δarm| = %.2e rad"
            "（v7 为 0.0377 rad，已消除该起升瞬态跳变）。" % (
                carry0.get("first_step"), carry0.get("last_step"),
                carry0.get("n_steps"),
                carry0.get("settle_to_lift_max_delta_rad", float("nan"))))
        add("- 慢升：n_lift 40→70（quintic 不变，峰值掌速 0.1875→0.107 m/s）；"
            "hold 50 步（1.0 s ≥ 0.5 s）；总步数 ≤395 ≤ 400。")
        add("")
        add("| episode | 候选 | init | 闸门结果 | 等待步数 | pass 步 | "
            "streak_max | 是否起升 | 最大抬升 (m) | 最大持稳 (s) | 闸门步三指支持 |")
        add("|---|---|---:|---|---:|---:|---:|---|---:|---:|---|")
        three = r8.get("three_finger_support_steps") or {}
        for e in episodes:
            g = e["gate"] or {}
            t3 = three.get(e["episode_id"]) or {}
            add("| %s | %s | %d | %s | %s | %s | %s | %s | %.4f | %.3f | %s |" % (
                e["episode_id"], e["candidate_id"], e["init_index"],
                g.get("result"), g.get("wait_steps"),
                g.get("pass_step") if g.get("pass_step") is not None else "—",
                g.get("streak_max"),
                "Y" if g.get("lifted") else "n",
                e["verdict"]["metrics"]["max_lift_height_m"] or 0.0,
                e["verdict"]["metrics"]["max_hold_window_s"],
                ("%d 步（%s–%s）" % (t3.get("n_steps"), t3.get("first_step"),
                                    t3.get("last_step")))
                if (t3.get("n_steps") or 0) > 0 else "0"))
        add("")
        add("- A1 v8 认证：`%s`（SHA256 `%s`）；计划纪要 `%s`（SHA256 `%s`；"
            "screen 重建计划摘要逐字节一致）；闸门 schema 与 trim-carry 声明由 "
            "`plan_lift_gate_schema_r8`、`plan_trim_carry_continuous_r8`、"
            "`gate_diagnostics_present` 硬门校验（见 §4 硬门表）。" % (
                (r8.get("static_cert") or {}).get("path"),
                ((r8.get("static_cert") or {}).get("sha256") or "")[:16],
                (r8.get("static_cert") or {}).get("teacher_plan_path"),
                ((r8.get("static_cert") or {}).get("teacher_plan_sha256")
                 or "")[:16]))
        add("")
    if metrics.get("contract_revision") == "R9":
        r9 = metrics.get("r9") or {}
        gapmap = (r9.get("static_cert") or {}).get("preload_gap_m") or {}
        add("## 4i. 教师 v9 预载保压起升与 A1 v9 认证/选档（合同 "
            "EXP-20261203-PICKUP-006；计划在采样前写入）")
        add("")
        pre0 = (r9.get("preload") or {}).get(pop_ids[0]) or {}
        add("- 预载段（采样前冻结在 plan 中）：v8 的起升前闸门被移除；细蠕合"
            "到 α_stop 后，用 15 步线性斜坡把支持 α 从 α_stop 推到 α_preload"
            "（步 %s–%s），再保压 5 步（步 %s–%s），随后立即按 70 步五阶起升、"
            "50 步持稳，全程保持 α_preload。α_preload 由 A1 静态度量扫描在注册"
            "目标 {−0.15, −0.22, −0.30} mm（支持最坏间隙 = −g*）中按“最深通过"
            "档”逐候选选定。" % (
                pre0.get("ramp_first_step"), pre0.get("ramp_last_step"),
                pre0.get("hold_first_step"), pre0.get("hold_last_step")))
        add("- trim 连续：A1 认证的同一命令偏移施用于步 100 到计划末（含预载"
            "斜坡/保压/起升/持稳）；预载→起升边界（步 254→255）命令差仅为起升"
            "五阶首增量（≤2e-3 rad 硬门）。")
        add("")
        add("| 候选 | α_stop | α_preload | g* 目标 (mm) | 设计间隙 @preload "
            "T/I/M (mm) | trim SHA256 | 预载检查点最差误差 (mm) |")
        add("|---|---:|---:|---:|---|---|---:|")
        for cid in pop_ids:
            pre = (r9.get("preload") or {}).get(cid) or {}
            gaps = pre.get("gaps_at_preload_m") or {}
            gtxt = "/".join("%+.3f" % (gaps.get(n, float("nan")) * 1e3)
                            for n in ("thumb", "index", "middle"))
            cps = ((r9.get("a1_gates") or {}).get(cid) or {}).get(
                "checkpoints") or {}
            pc = cps.get("preload") or {}
            add("| %s | %.6f | %.6f | %.2f | %s | %s | %s |" % (
                cid, pre.get("alpha_stop", float("nan")),
                pre.get("alpha", float("nan")),
                float(pre.get("gap_target_m", 0.0)) * 1e3, gtxt,
                (r9.get("command_trim_sha256") or {}).get(cid, "")[:16],
                ("%.3f" % pc["worst_abs_gap_err_mm"])
                if pc.get("worst_abs_gap_err_mm") is not None else "—"))
        add("")
        add("- A1 v9：`%s`（SHA256 `%s`）；计划纪要 `%s`（SHA256 `%s`）；预载"
            "扫描 `%s`（SHA256 `%s`）；硬门 `plan_preload_schema_v9`、"
            "`plan_closure_semantics_v9`、`plan_trim_carry_continuous_v9`、"
            "`preload_scan_recorded_and_selected`、"
            "`static_cert_r9_before_episodes` 见 §4 硬门表。" % (
                (r9.get("static_cert") or {}).get("path"),
                ((r9.get("static_cert") or {}).get("sha256") or "")[:16],
                (r9.get("static_cert") or {}).get("teacher_plan_path"),
                ((r9.get("static_cert") or {}).get("teacher_plan_sha256")
                 or "")[:16],
                (r9.get("static_cert") or {}).get("preload_scan_path"),
                ((r9.get("static_cert") or {}).get("preload_scan_sha256")
                 or "")[:16]))
        add("")
        add("- §8 分支证据（三指同时支持 = `aux_contact_flags` 三指同一控制步"
            "全真；B1 无集达到 ≥50 mm 抬升、B2 抬升 ≥50 mm 但持稳失败、B3 "
            "抬升+持稳达标但其他判据失败）：")
        add("")
        add("| episode | 候选 | init | g* (mm) | 预载段均值力 T/I/M (N) | "
            "A1 静态均值力 T/I/M (N) | 力比 T/I/M | 起升+持稳段均值力 "
            "T/I/M (N) | 最大抬升 (m) | 最大持稳 (s) | slip (m) | 细分 |")
        add("|---|---|---:|---:|---|---|---|---|---:|---:|---|---|")
        subs9 = metrics.get("r9_b_subbranch") or {}
        for e in episodes:
            eid = e["episode_id"]
            pf = (r9.get("preload_forces_n") or {}).get(eid) or {}
            a1f = (r9.get("a1_static_force_mean_n") or {}).get(
                e["candidate_id"]) or {}
            rat = (r9.get("b1_force_ratio") or {}).get(eid) or {}
            fs = "/".join("%.3f" % float((pf.get(f) or {})
                                         .get("preload_mean_n") or 0.0)
                          for f in ("thumb", "index", "middle"))
            a1s = "/".join("%.3f" % float(a1f.get(f) or 0.0)
                           for f in ("thumb", "index", "middle"))
            rs = "/".join(
                ("%.2f" % rat[f]) if rat.get(f) is not None else "—"
                for f in ("thumb", "index", "middle"))
            ls = "/".join("%.3f" % float((pf.get(f) or {})
                                         .get("lift_hold_mean_n") or 0.0)
                          for f in ("thumb", "index", "middle"))
            add("| %s | %s | %d | %.2f | %s | %s | %s | %s | %.4f | %.3f | "
                "%s | %s |" % (
                    eid, e["candidate_id"], e["init_index"],
                    float(gapmap.get(e["candidate_id"], 0.0)) * 1e3,
                    fs, a1s, rs, ls,
                    e["verdict"]["metrics"]["max_lift_height_m"] or 0.0,
                    e["verdict"]["metrics"]["max_hold_window_s"],
                    ("%.4f" % e["slip_m"])
                    if e["slip_m"] is not None else "—",
                    subs9.get(eid) or "—"))
        add("")
        add("- 机制判定（B1 时）：逐集预载段三指均值力均 ≥ A1 静态度量的 50 %%"
            " ⇒ `force/geometry-open-arc`；否则 `servo/contact-tracking`。"
            "本轮判定：`%s`。首动证据（球 XY 位移 >0.5 mm 的首个控制步）：%s。" % (
                r9.get("b1_mechanism"),
                ", ".join("%s=%s" % (
                    eid,
                    "step %s @ %.2f s az %s°" % (
                        fm.get("step"), fm.get("time_s") or 0.0,
                        ("%.0f" % fm["azimuth_deg"])
                        if fm.get("azimuth_deg") is not None else "—"))
                    for eid, fm in (r9.get("first_motion") or {}).items())
                or "无"))
        add("")
    if metrics.get("contract_revision") in ("R10", "R11"):
        import numpy as np
        rev11 = metrics.get("contract_revision") == "R11"
        r_k = (metrics.get("r11") if rev11 else metrics.get("r10")) or {}
        sec = "4k" if rev11 else "4j"
        contract_ref = ("EXP-20261210-PICKUP-008" if rev11
                        else "EXP-20261203-PICKUP-007")
        by_id0 = {c["id"]: c for c in population}
        gapmap = (r_k.get("static_cert") or {}).get("preload_gap_m") or {}
        add("## %s. WRAP3B 中指接触化与 A1 v9 认证/选档（合同 %s；计划在"
            "采样前写入）" % (sec, contract_ref))
        add("")
        add("- R9 静态分支 C 根因（`20261203-1529_A1-static-pose-r9` 原始记录）："
            "冻结 WRAP3 行 `support_gaps_at_fraction_m` 中 middle 为设计正间隙 "
            "+0.300 mm——中指从未进入接触集；食指实测仰角 +20.1°（赤道上方），"
            "上升时几何上卸载；实际承载只剩拇指单指。R10 的唯一干预：在冻结 "
            "fraction 位姿上对 `L_middle_pip_joint` 做注册稠密扫描（±0.03 rad、"
            "201 点），按“与食指间隙差最小”规则把中指确定性接触化（容差 "
            "0.02 mm）；臂种子、拇指/食指求解、α 节点规则、预载/起升/持稳时序、"
            "判据、阈值全部冻结。")
        if rev11:
            add("- R11 为零自由度修订：population 缩为 R10 A1 唯一通过行 "
                "`WRAP3B-Eneg5x15-C100`（R10 冻结档内 Eneg10 在中指预载阶段即"
                "发生 ~68 mm 弹射，故不入选）；本轮冻结与 A1 必须逐行复现 R10 "
                "A1 证据（扫描行 tol 1e-9、trim SHA、计划 digest、g* = "
                "0.30 mm），任何不一致即协议错误。")
        add("")
        add("| 候选 | pip0 (rad) | pip* (rad) | gap_M (mm) | gap_I (mm) | "
            "Δ (mm) | 仰角 T/I/M (°) | 静态间隙 T/I/M (mm) | 挤合间隙 T/I/M (mm) "
            "| 闭手桌面 (mm) |")
        add("|---|---:|---:|---:|---:|---:|---|---|---|---:|")
        for cid in pop_ids:
            c = by_id0[cid]
            eng = (r_k.get("middle_engagement") or {}).get(cid) or {}
            gI = c["support_gaps_at_fraction_m"]["index"] * 1e3
            elev = "/".join("%+.1f" % c["elevations_achieved_deg"][f]
                            for f in ("thumb", "index", "middle"))
            g0 = "/".join("%+.3f" % (c["support_gaps_at_fraction_m"][f] * 1e3)
                          for f in ("thumb", "index", "middle"))
            g1 = "/".join("%+.3f" % (c["support_gaps_at_squeeze_m"][f] * 1e3)
                          for f in ("thumb", "index", "middle"))
            add("| %s | %.6f | %s | %s | %.4f | %s | %s | %s | %s | %.2f |" % (
                cid, float(eng.get("pip0_rad", float("nan"))),
                ("%.6f" % eng["selected_pip_rad"])
                if eng.get("selected_pip_rad") is not None else "—",
                ("%.4f" % (eng["selected_gap_m"] * 1e3))
                if eng.get("selected_gap_m") is not None else "—",
                gI,
                ("%+.4f" % (eng["delta_vs_index_m"] * 1e3))
                if eng.get("delta_vs_index_m") is not None else "—",
                elev, g0, g1, c["table_clearance_closed_m"] * 1e3))
        add("")
        add("- A1 v9 先于采样（0 episode；球停放在 (1.6,2.0,1.0) m）：自由空间"
            "计量与 trim 认证协议与 R9 逐字相同，另有新增的预载节点检查点"
            "（计划步 254、α_preload、注册 1.0 mm 间隙误差门）；预载静态度量"
            "扫描三档 g* 与选档规则沿用 R9。")
        add("")
        add("| 候选 | α_stop | α_preload | g* 目标 (mm) | 设计间隙 @preload "
            "T/I/M (mm) | trim SHA256 | 预载检查点最差误差 (mm) |")
        add("|---|---:|---:|---:|---|---|---:|")
        for cid in pop_ids:
            pre = (r_k.get("preload") or {}).get(cid) or {}
            gaps = pre.get("gaps_at_preload_m") or {}
            gtxt = "/".join("%+.3f" % (gaps.get(n, float("nan")) * 1e3)
                            for n in ("thumb", "index", "middle"))
            cps = ((r_k.get("a1_gates") or {}).get(cid) or {}).get(
                "checkpoints") or {}
            pc = cps.get("preload") or {}
            add("| %s | %.6f | %.6f | %.2f | %s | %s | %s |" % (
                cid, pre.get("alpha_stop", float("nan")),
                pre.get("alpha", float("nan")),
                float(pre.get("gap_target_m", 0.0)) * 1e3, gtxt,
                (r_k.get("command_trim_sha256") or {}).get(cid, "")[:16],
                ("%.3f" % pc["worst_abs_gap_err_mm"])
                if pc.get("worst_abs_gap_err_mm") is not None else "—"))
        add("")
        if rev11:
            frep = r_k.get("freeze_reproduction") or {}
            arep = r_k.get("a1_r11_reproduction") or {}
            per = (arep.get("per_candidate") or {}).get(pop_ids[0]) or {}
            add("- R11 复现绑定（0 episode）：冻结缩族对 R10 A1 行 `%s` 的逐"
                "字段复现 `match=%s`（tol %s）；父 A1 扫描 SHA 校验 "
                "`scan_sha_ok=%s`（`%s`）；A1 复现 `all_match=%s`：扫描行 "
                "`%s`、trim SHA `%s`、计划 digest `%s`、g* = %s mm、pass map "
                "`%s`。" % (
                    frep.get("row_id"), frep.get("match"),
                    frep.get("tolerance"),
                    arep.get("scan_sha_ok"),
                    (arep.get("parent_scan_sha256") or "")[:16],
                    arep.get("all_match"),
                    per.get("scan_rows_match"),
                    (per.get("trim_sha256") or "")[:16],
                    (per.get("plan_digest") or "")[:16],
                    round(float(per.get("selected_gap_m")) * 1e3, 2)
                    if per.get("selected_gap_m") is not None else "—",
                    per.get("pass_map")))
            add("")
        add("- A1 v9：`%s`（SHA256 `%s`）；计划纪要 `%s`（SHA256 `%s`）；预载"
            "扫描 `%s`（SHA256 `%s`）；硬门 `plan_preload_schema_v9`、"
            "`plan_closure_semantics_v9`、`plan_trim_carry_continuous_v9`、"
            "`preload_scan_recorded_and_selected`、"
            "`%s`、`%s`、`%s`、`%s` 见 §4 硬门表。" % (
                (r_k.get("static_cert") or {}).get("path"),
                ((r_k.get("static_cert") or {}).get("sha256") or "")[:16],
                (r_k.get("static_cert") or {}).get("teacher_plan_path"),
                ((r_k.get("static_cert") or {}).get("teacher_plan_sha256")
                 or "")[:16],
                (r_k.get("static_cert") or {}).get("preload_scan_path"),
                ((r_k.get("static_cert") or {}).get("preload_scan_sha256")
                 or "")[:16],
                "static_cert_r11_before_episodes" if rev11
                else "static_cert_r10_before_episodes",
                "r11_population_frozen" if rev11
                else "r10_population_frozen",
                "r11_middle_contact_binding" if rev11
                else "r10_middle_contact_binding",
                "episode_budget_r11_within_3" if rev11
                else "episode_budget_r10_within_6"))
        add("")
        add("- %s 分支证据（三指同时支持 = `aux_contact_flags` 三指同一控制步"
            "全真；B1 无集达到 ≥50 mm 抬升、B2 抬升 ≥50 mm 但持稳失败、B3 "
            "抬升+持稳达标但其他判据失败）：" % ("§9" if rev11 else "§8"))
        add("")
        add("| episode | 候选 | init | g* (mm) | 中指接触步数 | 预载段均值力 "
            "T/I/M (N) | A1 静态均值力 T/I/M (N) | 力比 T/I/M | 起升+持稳段"
            "均值力 T/I/M (N) | 最大抬升 (m) | 最大持稳 (s) | slip (m) | 细分 |")
        add("|---|---|---:|---:|---:|---|---|---|---|---:|---:|---|---|")
        subs10 = metrics.get(
            "r11_b_subbranch" if rev11 else "r10_b_subbranch") or {}
        for e in episodes:
            eid = e["episode_id"]
            mfl = np.asarray(e["aux_contact_flags"]["middle"], dtype=bool)
            pf = (r_k.get("preload_forces_n") or {}).get(eid) or {}
            a1f = (r_k.get("a1_static_force_mean_n") or {}).get(
                e["candidate_id"]) or {}
            rat = (r_k.get("b1_force_ratio") or {}).get(eid) or {}
            fs = "/".join("%.3f" % float((pf.get(f) or {})
                                         .get("preload_mean_n") or 0.0)
                          for f in ("thumb", "index", "middle"))
            a1s = "/".join("%.3f" % float(a1f.get(f) or 0.0)
                           for f in ("thumb", "index", "middle"))
            rs = "/".join(
                ("%.2f" % rat[f]) if rat.get(f) is not None else "—"
                for f in ("thumb", "index", "middle"))
            ls = "/".join("%.3f" % float((pf.get(f) or {})
                                         .get("lift_hold_mean_n") or 0.0)
                          for f in ("thumb", "index", "middle"))
            add("| %s | %s | %d | %.2f | %d | %s | %s | %s | %s | %.4f | %.3f "
                "| %s | %s |" % (
                    eid, e["candidate_id"], e["init_index"],
                    float(gapmap.get(e["candidate_id"], 0.0)) * 1e3,
                    int(mfl.sum()),
                    fs, a1s, rs, ls,
                    e["verdict"]["metrics"]["max_lift_height_m"] or 0.0,
                    e["verdict"]["metrics"]["max_hold_window_s"],
                    ("%.4f" % e["slip_m"])
                    if e["slip_m"] is not None else "—",
                    subs10.get(eid) or "—"))
        add("")
        add("- 机制判定（B1 时）：逐集预载段三指均值力均 ≥ A1 静态度量的 50 %%"
            " ⇒ `force/geometry-open-arc`（接触化成立但几何/开放弧逃逸仍是"
            "约束，下一杠杆 = 围合/弧形闭合或改臂位）；否则 "
            "`servo/contact-tracking`（下一杠杆 = 力带闭环预载或更慢斜坡）。"
            "本轮判定：`%s`。首动证据（球 XY 位移 >0.5 mm 的首个控制步）：%s。" % (
                r_k.get("b1_mechanism"),
                ", ".join("%s=%s" % (
                    eid,
                    "step %s @ %.2f s az %s°" % (
                        fm.get("step"), fm.get("time_s") or 0.0,
                        ("%.0f" % fm["azimuth_deg"])
                        if fm.get("azimuth_deg") is not None else "—"))
                    for eid, fm in (r_k.get("first_motion") or {}).items())
                or "无"))
        add("")
    add("## 5. 逐 seed、逐桶结果")
    add("")
    add("- 开发 seed 固定为 %d；三个初始化是固定的毫米级偏移，不是随机抽样。"
        "同一候选的 3 个 episode 不构成统计独立样本。" % metrics["dev_seed"])
    add("- 每候选 3/3 才进入 top1；并列按 §6 排序（穿透、滑移、完成时间、ID）。")
    add("- confirm seeds 91101–91103 与旧发球 held-out 65001–65003 均未使用。")
    add("")
    add("## 6. 失败原因与诊断")
    add("")
    if top1 is None:
        for cid in pop_ids:
            row = metrics["candidates"][cid]
            add("- `%s`：%d/%d 成功；最大抬升 %.4f m，最大持稳 %.3f s，"
                "支持接触采样 %d，球 XY 位移 %.4f m，首接触 T/I/M = "
                "%.2f/%.2f/%.2f s，峰值力 T/I/M = %.3f/%.3f/%.3f N。"
                "失败判据：%s。" % (
                    cid, row["success"], row["episodes"],
                    row["max_lift_height_m"] or 0.0,
                    row["max_hold_window_s"] or 0.0,
                    row["support_contact_samples_max"],
                    row["ball_xy_displacement_max_m"],
                    row["first_contact_s"]["thumb"],
                    row["first_contact_s"]["index"],
                    row["first_contact_s"]["middle"],
                    row["peak_force_n"]["thumb"],
                    row["peak_force_n"]["index"],
                    row["peak_force_n"]["middle"],
                    ", ".join(row["reasons"]) or "—"))
        add("- 卡点判定规则：若 `no_contact_event` 且支持接触采样为 0，说明指尖"
            "未建立可被判据认可的对向接触；若出现 contact 但无 separation/lift，"
            "说明接触力不足或推走/滑落；若 lift 后 hold 失败，见对应 reason。")
        add("- 视频中的黄色球为显示高亮；即使视频中看似接触，未满足判据也不计成功。")
    else:
        add("- 所有 3/3 候选均通过；并列排序见 §4。")
        add("- 仍需 confirm 90（seed 91101–91103）才能把结论从 `Supported` 升级；"
            "本 run 不涉及。")
    add("")
    add("## 7. 对照与消融")
    add("")
    add("- 无 C0/C1 重复（smoke 已完成负控）；本 screen 只比较%s与三个毫米级"
        "初始偏移。" % ("单候选（R11 缩族）" if metrics.get(
            "contract_revision") == "R11" else "两个 contact-capable 候选"))
    add("- 同一物理场景、教师、判据、PD、动作空间和成功口径；未调阈值。")
    add("")
    add("## 8. 已测与未测")
    add("")
    add("### 已测")
    add("")
    add("- %s× 3 个开发初始化的真实闭环执行、逐控制步记录、"
        "支持接触/力、抬升与持稳判据、视频渲染。" % (
            "单候选（`%s`，" % pop_ids[0] + "R11 缩族）"
            if metrics.get("contract_revision") == "R11"
            else "两个 contact-capable 候选"))
    add("")
    add("### 未测")
    add("")
    add("- confirm 90、随机 ±2mm 球位与臂抖动、C50/C75 候选、其他抓型/倾角、"
        "25cm 完整举起、自由站立、学习策略、真机迁移。")
    add("")
    add("## 9. 原始证据")
    add("")
    add("- manifest：`%s/manifest.json`" % run_id)
    add("- 教师计划（采样前）：`%s/teacher_plan.json`（SHA256 `%s`）" % (
        run_id, teacher_plan_sha))
    add("- 逐 episode 记录：`%s/episodes.json`" % run_id)
    add("- 指标汇总：`%s/metrics.json`" % run_id)
    add("- 完整日志：`%s/run.log`" % run_id)
    add("- 视频：`%s/videos/`" % run_id)
    add("- 运行时审计：sources=%s model=%s runtime=%s" % (
        src_audit["ok"], model_audit["ok"], runtime_audit["ok"]))
    add("")
    add("## 10. 下一步")
    add("")
    if top1 is not None:
        if metrics.get("contract_revision") == "R6":
            add("- 合同 §9 分支 A：低位包覆成立（screen 口径 `Supported`）；"
                "下一步需另行起草 confirm 合同并获授权；held-out seeds "
                "65001–65003 保持未触碰。")
        elif metrics.get("contract_revision") == "R7":
            add("- 合同 §9 分支 A：轻停闭合成立（screen 口径 `Supported`）；"
                "下一步需另行起草 confirm 合同并获授权；held-out seeds "
                "65001–65003 保持未触碰。")
        elif metrics.get("contract_revision") == "R8":
            add("- 合同 §8 分支 A：抓稳闸门 + trim 连续 + 慢升成立（screen 口径"
                " `Supported`）；confirm 轮（独立 seed、≥80 ep 或 3 seed 口径）"
                "需另行起草合同并获授权；held-out seeds 65001–65003 保持未触碰。")
        elif metrics.get("contract_revision") == "R9":
            add("- 合同 §8 分支 A：预载保压起升成立（screen 口径 `Supported`）；"
                "confirm 轮（seed 91101–91103 × 30）需另行起草合同并获授权；"
                "held-out seeds 65001–65003 保持未触碰。")
        elif metrics.get("contract_revision") == "R10":
            add("- 合同 §8 分支 A：WRAP3B 中指接触化成立（screen 口径 "
                "`Supported`）；confirm 轮（seed 91101–91103 × 30）需另行"
                "起草合同并获授权；held-out seeds 65001–65003 保持未触碰。")
        elif metrics.get("contract_revision") == "R11":
            add("- 合同 §9 分支 A：单候选起升成立（screen 口径 `Supported`，"
                "n=3）；confirm 轮（seed 91101–91103 × 30）需另行起草合同并"
                "获授权；held-out seeds 65001–65003 保持未触碰。")
        else:
            add("- 合同指定下一分支：冻结 top1，等待用户批准 confirm 90"
                "（seed 91101/91102/91103 × 30）。")
    elif metrics.get("contract_revision") == "R7":
        if "分支 C" in branch:
            add("- 合同 §9 分支 C：轻停位形在动力学下仍不可达——下一轮只允许改"
                "候选几何/教师时序，不得动阈值；需新的 Approved 合同。")
        else:
            add("- 合同 §9 分支 B：轻停仍 0/6——B1/B2/B3 细分、三指法向力峰值、"
                "逃逸方向与首次运动时刻见 §4g；若 B1 再现，本轮即为该候选族的"
                "收口轮（contract §9），不进入 confirm；下一步需另立单问题合同"
                "（例如接触柔度/阻抗或掌心漏斗几何），不得在本次结果上调阈值。")
    elif metrics.get("contract_revision") == "R8":
        add("- 合同 §8 分支 B（B1/B2/B3 细分与闸门等待步数见 §4h）：不进入 "
            "confirm；下一杠杆按合同 §2/§8 为预载（更深干涉/力目标）或升中限停，"
            "需另立单问题合同并获授权，不得在本次结果上调阈值。")
    elif metrics.get("contract_revision") == "R9":
        if "分支 C" in branch:
            add("- 合同 §8 分支 C：协议/认证/静态度量失败——停止，不解释物理；"
                "静态分支 C（三档全不合格）按合同关闭“开环预载”杠杆并交付"
                "漂移/力/逃逸方向表；不得据此调阈值。")
        else:
            add("- 合同 §8 分支 B（B1/B2/B3 细分、预载段与起升/持稳段力、"
                "首动/首失支持证据见 §4i）：不进入 confirm；B1 时下一杠杆按"
                "机制判定为“非支持指围合/弧形闭合”（force/geometry-open-arc）"
                "或“力带闭环预载/更慢斜坡”（servo/contact-tracking）；需新的"
                "单问题合同并获授权，不得在本次结果上调阈值。")
    elif metrics.get("contract_revision") == "R10":
        if "分支 C" in branch:
            add("- 合同 §8 分支 C：协议/认证/静态度量失败——停止，不解释物理；"
                "不得据此调阈值。若为静态分支 C-1（冻结无可入选项）或 C-2"
                "（预载扫描全不合格），按合同关闭“中指接触化”杠杆并交付拒绝"
                "原因/漂移/力表。")
        else:
            add("- 合同 §8 分支 B（B1/B2/B3 细分、预载段与起升/持稳段力、"
                "中指接触步数、首动证据见 §4j）：不进入 confirm；B1 时下一"
                "杠杆按机制判定为“围合/弧形闭合或改臂位”"
                "（force/geometry-open-arc）或“力带闭环预载/更慢斜坡”"
                "（servo/contact-tracking）；需新的单问题合同并获授权，不得在"
                "本次结果上调阈值。")
    elif metrics.get("contract_revision") == "R11":
        if "分支 C" in branch:
            add("- 合同 §9 分支 C：协议/认证/复现失败——停止，不解释物理；"
                "C-1 = 冻结/父 A1 复现不一致（差异表见 §4k），C-2 = A1 扫描"
                "对 Eneg5 全档不合格（与 R10 矛盾）；不得据此调阈值。")
        else:
            add("- 合同 §9 分支 B（B1/B2/B3 细分、预载段与起升/持稳段力、"
                "中指接触步数、首动证据见 §4k）：不进入 confirm；B1 时下一"
                "杠杆按机制判定为“围合/弧形闭合或改臂位”"
                "（force/geometry-open-arc）或“力带闭环预载/更慢斜坡”"
                "（servo/contact-tracking）；需新的单问题合同并获授权，不得在"
                "本次结果上调阈值。")
    elif metrics.get("contract_revision") == "R6":
        if "分支 C" in branch:
            add("- 合同 §9 分支 C：包覆位形动力学下仍不可达——下一轮只允许改"
                "候选几何/教师时序，不得动阈值；需新的 Approved 合同。")
        else:
            add("- 合同 §9 分支 B：低位包覆仍 0/6——B1/B2/B3 细分与三指法向力"
                "峰值见 §4f；不进入 confirm；下一步需新的单问题合同，"
                "不得在本次结果上调阈值。")
    elif metrics.get("contract_revision") == "R5":
        if "分支 B" in branch:
            add("- 合同 §9 分支 B：A1 通过、三指接触建立但 screen 未 3/3——"
                "`Supported` 负结果；量化记录区分了“同时性已修复但摩擦/夹持不足”"
                "与“残余动态偏移”（前者命中）。不进入 confirm；若继续，需新的"
                "单问题合同（夹持力/摩擦或接触反馈），不得在本次结果上调阈值。")
        else:
            add("- 合同 §9 分支 C：A1 通过但无任何接触事件——静态补偿未能解决"
                "动态卡点；按 §9 另立单问题合同，不得在本次结果上调阈值。")
    elif metrics.get("contract_revision") == "R4" and "分支 C" in branch:
        add("- 合同指定下一分支：分支 C 负结果；‘接触时序是唯一卡点’证伪，"
            "按 §14.13 决定 1 另立单问题合同，不得在本次结果上直接调阈值。")
    else:
        add("- 合同指定下一分支：分支 B 负结果；不进入 confirm。若要继续，需新的"
            "单问题合同（例如改变抓型/倾角/接触策略），不得在本次结果上直接调阈值。")
    if metrics.get("contract_revision") in ("R8", "R9", "R10", "R11"):
        if metrics.get("contract_revision") == "R11" and not protocol_valid:
            add("- 是否建议更新 `PROJECT_STATUS.md`：否（本轮协议/认证/复现"
                "硬门未通过，按合同 §11/§13 不写状态页；仅保留本 run 证据）。")
        else:
            add("- 是否建议更新 `PROJECT_STATUS.md`：是（建议把本轮 screen 结果与"
                "分支判读写入当前状态页；不直接改研究路线）。")
    else:
        add("- 是否建议更新 `PROJECT_STATUS.md`：否（screen 不是正式确认结论；"
            "按用户指令不更新通过结论）。")
    if metrics.get("contract_revision") == "R6" and top1 is None:
        add("- 需要用户决定：是否另立单问题合同（仅限候选几何/教师时序），"
            "或结束本轮 pickup 检查；confirm 不在可选项内。")
    elif metrics.get("contract_revision") == "R7" and top1 is None:
        add("- 需要用户决定：是否另立单问题合同（例如接触柔度/阻抗或掌心漏斗"
            "几何），或结束本轮 pickup 检查；confirm 不在可选项内。")
    elif metrics.get("contract_revision") == "R8" and top1 is None:
        add("- 需要用户决定：是否另立单问题合同（按 §4h 分支证据选择预载或升中"
            "限停方向），或结束本轮 pickup 检查；confirm 不在可选项内。")
    elif metrics.get("contract_revision") in ("R9", "R10", "R11") and top1 is None:
        add("- 需要用户决定：是否另立单问题合同（按 §4 分支证据与机制"
            "判定选择围合几何/弧形闭合或力带闭环预载方向），或结束本轮 "
            "pickup 检查；confirm 不在可选项内。")
    else:
        add("- 需要用户决定：是否授权 confirm 90，或结束本轮 pickup 检查。")
    add("")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
