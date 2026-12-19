"""Rebuild ``hash_layer_d.json`` for EXP-20261119-010 from on-disk evidence (0 episodes).

Why this exists as a repo tool instead of a one-off snippet: the layer-D record binds every
downstream run to one code + document state, so it has to be reproducible by the verifier
without re-running anything.  It opens no simulation and reads only:

* ``s1a_test_report.json``   - measurements taken by the unit-test suite,
* ``s1b_selftest.json``      - analyzer selftest on synthetic worlds,
* ``frozen_feature_manifest.json`` - the appendix-A whitelist single source of truth,
* ``s1a_code_snapshot_pre/`` - verbatim pre-change copies of the two edited environment files,
* the live files on disk and the contract text.

The emitter refuses to overwrite an existing record: a superseded record is renamed aside by
hand first, so history stays append-only.

``EXP010_STAGE=P1`` switches it to the protocol-correction binding: the P1 evidence files
(``p1_test_report.json`` / ``p1_selftest.json``), the amendment as the operative contract
text with the parent kept alongside, the S2a artifacts, and two extra checks -- that the
environment files still equal the layer-D values frozen before the correction (the amendment
touches documentation and tools only) and that the frozen feature manifest is still the byte
the parent contract registered (the whitelist did not move with it).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from collect_release_state_observability import (  # noqa: E402
    CONTRACT_ID,
    CONTRACT_PATH,
    HASH_LAYER_D_PATH,
    PARENT_CONTRACT_PATH,
    RGATE_REFERENCE,
    RUN_ROOT,
    layer_d_hashes,
    sha256,
    write_strict_json,
)

S1A_SNAPSHOT_DIR = RUN_ROOT / "s1a_code_snapshot_pre"
S2A_RUN_DIR = RUN_ROOT / "20261119-1553_EXP-20261119-010_S2a-rgate-smoke_smoke_seed64101"

# Which evidence generation this record is binding.  The default keeps the S1b behaviour
# byte-for-byte; P1 writes a separate record and never rewrites the S1 files.
STAGE = os.environ.get("EXP010_STAGE", "S1b").upper()
EVIDENCE_FILES = {
    "S1B": {"test_report": "s1a_test_report.json", "selftest": "s1b_selftest.json"},
    "P1": {"test_report": "p1_test_report.json", "selftest": "p1_selftest.json"},
}[STAGE]

# Frozen by the pre-correction layer-D record (``hash_layer_d_pre_p1.json``).  The
# amendment is documentation plus tooling: if either environment file moved, the correction
# changed what the physics interface records and the S2a R-gate would no longer transfer.
LAYER_D_PRE_CORRECTION = {
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py":
        "93b5261a7b309d8cff59e08843edd3dc75de626557cf22c9a33be7d65d833d60",
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py":
        "9355fc4246887df065417098fc9e1a25c582095e196b1fa0ef6b9093ebdc34ca",
}
# The appendix-A whitelist as registered by the parent contract section 12.3.
FROZEN_MANIFEST_SHA256 = "6211be4cfa852539d261b7ac968df478627cedefde629f8630209dfaf86073a9"
SUPERSEDED_RECORDS = ["s1b_hash_layer_d_draft1.json", "hash_layer_d_pre_p1.json"]
AMENDMENT_ITEMS = {
    "E1": ("H-5 cross-check anchor is decision_snapshot.step_index; the parent contract's "
           "section 6.3 note named gate_rising_edge_step, which disagrees on 15/15 S2a "
           "episodes (4 or 5 against a stored 2)"),
    "E2": ("the decision snapshot is 26 keys: the parent field table omitted "
           "racket_site_linvel_sensor_raw and racket_site_angvel_sensor_raw, which are "
           "diagnostics, denylisted, and never features"),
    "E3": ("S2a supports 'engineering sub-checks passed' only; formal H-1 (3 seeds x 80) "
           "and formal H-10 (whole pool) stay untested"),
}

# Contract section 4.1, measured 2026-11-19 before any EXP-010 edit.  Layer C is what the
# historical archives were produced with; anything here that moved means the A-level
# footprint is wider than approved and the whole record is void.
LAYER_C_FROZEN = {
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py":
        "3b0a1b9697250087272d332ffb44ab5239c905e038753cf0f4f681dc193a9180",
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py":
        "eb24371a6c62a016c9303cee30245791d1ce90114d90e7b60a1a51964f0be726",
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py":
        "3b23735b679735a45080a2aeac0574ecbc8a245936717b143a4f2b362b454e47",
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/adapters.py":
        "5652917653682ef0ad04b54022977bf9893253372ae4d024e356cba30bdd4018",
    "source/agibot_tennis_lab/agibot_tennis_lab/serve_metrics.py":
        "70f3a53d4347474094eb91f6dcd275155410b1bff0190d2942dbeba20c101de2",
    "scripts/mujoco_rl/center_residual_baseline.py":
        "5f86d500c365c3da031974d8d77dd807b0b87afbb98bb81f0f41b78b92adc948",
    "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_physical_grasp_scene.xml":
        "580d6cb4b4626a2d4bcda6e00f676050e78ba3159673daf9e99e49ed2c1a23e3",
    "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_body.xml":
        "4bedbedaed21d5528b05d3672e360862acd4aedeb641160500e60a4ac5340282",
    "deploy/src/models/bin/cfg/model_omnihand/pingpong_ball_toss.xml":
        "9bee340d42eedec6dfebce8d51957c9e0f0e37b2221dd604ae0c34ce46c1e099",
    "artifacts/drop_serve/physical_grasp/"
    "center_reference_natural_arm_swingy_n00358_hitx_n00545.json":
        "17166c30ccd15af0b82543bf98cc2de80d18f4027e6dc2d9bfd7ef8dea45c246",
}
EDITABLE = (
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py",
    "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py",
)
# New tool files: created by EXP-010, absent at layer C, therefore only ever appended to.
NEW_TOOL_FILES = (
    "scripts/mujoco_rl/collect_release_state_observability.py",
    "scripts/mujoco_rl/analyze_release_state_observability.py",
    "scripts/mujoco_rl/test_decision_snapshot_interface.py",
    "scripts/mujoco_rl/freeze_exp010_layer_d.py",
)
STATUS_PAGE = ROOT / "docs/research_agent/PROJECT_STATUS.md"
CLOSEOUT_AUDIT = ROOT / "docs/research_agent/audits/R2_SCREEN_CLOSEOUT_AUDIT.md"
# Hand-recorded regression counts, measured on the day of each stage (the two test trees
# have to be collected separately, see test_totals.collection_note).
REGRESSION_TOTALS = {
    "S1B": "283 passed + 7 subtests (tests/ scripts/tests/)",
    "P1": "tests/: 282 passed + 7 subtests; scripts/tests/: 1 passed (283 passed total), "
          "re-run after the P1 tool edits",
}


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def verify_footprint(current: dict[str, str]) -> dict:
    """Return the layer-C entries that had to stay put, and fail loudly if they moved."""
    for rel in (*EDITABLE, *NEW_TOOL_FILES):
        if rel not in current:
            raise RuntimeError(f"missing tracked file {rel}")
    unchanged = {rel: h for rel, h in LAYER_C_FROZEN.items() if rel not in EDITABLE}
    drifted = {rel: (unchanged[rel], current.get(rel))
               for rel in unchanged if current.get(rel) != unchanged[rel]}
    if drifted:
        raise RuntimeError(f"layer-C files outside the two permitted ones have changed: {drifted}")
    for rel in EDITABLE:
        if current[rel] == LAYER_C_FROZEN[rel]:
            raise RuntimeError(f"{rel} is unchanged, so this record is stale")
    pre = {}
    if S1A_SNAPSHOT_DIR.is_dir():
        for name in ("drop_serve.py", "drop_serve_cfg.py"):
            rel = f"source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/{name}"
            pre[rel] = sha256(S1A_SNAPSHOT_DIR / name)
        if pre != {rel: LAYER_C_FROZEN[rel] for rel in EDITABLE}:
            raise RuntimeError(f"s1a_code_snapshot_pre does not reproduce layer C: {pre}")
    if STAGE == "P1":
        # the correction may move tools and documents, never the recorded interface
        moved = {rel: (LAYER_D_PRE_CORRECTION[rel], current.get(rel))
                 for rel in EDITABLE if current.get(rel) != LAYER_D_PRE_CORRECTION[rel]}
        if moved:
            raise RuntimeError(
                f"EXP-20261119-010-P1 must not change the environment files; drifted: {moved}")
        frozen_manifest = RUN_ROOT / "frozen_feature_manifest.json"
        if sha256(frozen_manifest) != FROZEN_MANIFEST_SHA256:
            raise RuntimeError(
                "the appendix-A whitelist artifact moved, which requires a new contract "
                "rather than a protocol correction")
        if not S2A_RUN_DIR.is_dir():
            raise RuntimeError(f"missing the S2a evidence directory {S2A_RUN_DIR}")
    return {"layer_c_unchanged_verified": unchanged, "pre_change_snapshot_verified": pre}


def build() -> dict:
    current = layer_d_hashes()
    current["scripts/mujoco_rl/freeze_exp010_layer_d.py"] = sha256(Path(__file__).resolve())
    live = {rel: sha256(ROOT / rel) for rel in LAYER_C_FROZEN}
    live.update(current)
    s1a = _read(RUN_ROOT / EVIDENCE_FILES["test_report"])
    s1b = _read(RUN_ROOT / EVIDENCE_FILES["selftest"])
    manifest_path = RUN_ROOT / "frozen_feature_manifest.json"
    manifest = _read(manifest_path)
    footprint = verify_footprint(live)
    if s1a.get("research_episodes") or s1b.get("research_episodes"):
        raise RuntimeError("an S1 evidence file reports nonzero research episodes")
    return {
        "contract": CONTRACT_ID,
        "stage": STAGE,
        "layer": "D = layer C + EXP-010 D1 (decision snapshot) + D6 (gate/late-gate step numbers)",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "generated_by": "scripts/mujoco_rl/freeze_exp010_layer_d.py",
        "git_available": False,
        "git_note": "this directory is not a git worktree, so only SHA256 is recorded; "
                    "no commit id exists",
        "pre_change_sha256": {rel: LAYER_C_FROZEN[rel] for rel in EDITABLE},
        "post_change_sha256": current,
        "allowed_change_footprint": list(EDITABLE),
        **footprint,
        "frozen_feature_manifest": {
            "path": str(manifest_path.relative_to(ROOT)),
            "sha256": sha256(manifest_path),
            "whitelist_sha256": manifest["whitelist_sha256"],
            "m4_dim": manifest["m4_dim"],
        },
        "contract_sha256": sha256(CONTRACT_PATH),
        "parent_contract_sha256": sha256(PARENT_CONTRACT_PATH),
        "contract_sections_bound": (
            ["4.1", "6.3", "6.5", "10", "12", "12.1", "12.3", "appendix A",
             "EXP-20261119-010-P1 sections 0-5"] if STAGE == "P1" else
            ["4.1", "6.3", "6.5", "10", "12", "12.1", "12.3", "appendix A"]),
        "rgate_reference_archive": str(RGATE_REFERENCE),
        "sensor_frame_resolution": s1a["sensor_frame_resolution"],
        "face_normal_sign": s1a["face_normal_sign"],
        "tt_contact_variant_bias": s1a["tt_contact_variant_bias"],
        "racket_contact_geoms": s1a["racket_contact_geoms"],
        "ball_geom": s1a["ball_geom"],
        "release_ballistic_residual": s1a["release_ballistic_residual_m"],
        "test_totals": {
            "research_episodes": s1a["research_episodes"],
            "test_step_total": s1a["test_step_total"],
            "new_suite_tests_passed": s1a["suite_test_count"],
            "existing_regression": REGRESSION_TOTALS[STAGE],
            "collection_note": "tests/test_drop_serve_env.py and scripts/mujoco_rl/test_drop_serve_env.py "
                               "share a basename, so the two trees cannot be collected in a single pytest "
                               "invocation; scripts/mujoco_rl/test_*.py other than the new suite are "
                               "__main__ scripts, not pytest tests",
        },
        "s1b_selftest": s1b["synthetic"],
        "s1b_negative_controls": s1b["negative_controls"],
        "d3_status_page_patch": {
            "authorised_by": "user approval item 3, 2026-11-19",
            "patch_source": str(CLOSEOUT_AUDIT.relative_to(ROOT)),
            "patch_section": "10 (a)(b)(c)(d)",
            "applied_to": str(STATUS_PAGE.relative_to(ROOT)),
            "status_page_sha256_after_patch": sha256(STATUS_PAGE),
            "closeout_audit_sha256": sha256(CLOSEOUT_AUDIT),
            "deviations_from_patch_text": [
                "the patch was written before approval, so its 'contract is Draft, unexecuted' "
                "wording is replaced by the actual state: A level approved and S1a/S1b executed "
                "with 0 research episodes, B/C and S2a not approved",
                "section 6's pre-existing do-not-start list is kept in full and extended, not "
                "deleted by the wholesale replacement",
                "section 2's default-compensation line now separates the code defaults from the "
                "-2.0 used by every collected arm, and records the frozen D-1a operating point",
                "a new section 3 subsection records the A-level deliverables and states that they "
                "are instrumentation only and decide none of H1-H10",
            ],
        },
        "pending_ruling": ({"id": "D-4", "see": "contract section 12.2",
                            "implemented_now": "appendix B literally", "blocks": "S2a"}
                           if STAGE == "S1B" else None),
        "d4_ruling": {
            "decision": "option (a) -- tt_contact_est stays as implemented and is named a "
                        "deterministic contact-geometry feature, never a real time-to-contact",
            "record": str((RUN_ROOT / "d4_ruling_a.json").relative_to(ROOT)),
            "record_sha256": sha256(RUN_ROOT / "d4_ruling_a.json"),
            "ruled_by": "user, 2026-11-19, together with the B-level approval",
        },
        **({
            "protocol_correction": {
                "contract": "EXP-20261119-010-P1",
                "path": str(CONTRACT_PATH.relative_to(ROOT)),
                "sha256": sha256(CONTRACT_PATH),
                "items": AMENDMENT_ITEMS,
                "changes_no_seeds_no_budget_no_whitelist_no_thresholds": True,
                "environment_files_touched": False,
                "superseded_records_kept_unchanged": SUPERSEDED_RECORDS,
                "prospective_binding": (
                    "the amendment binds sampling from S2b onwards; the S2a manifest keeps "
                    "the parent text hash because that is what was in force when its "
                    "episodes were produced"),
                "s2a_data_disposition": (
                    "valid; recomputed deterministically under E1/E2/E3, not resampled, "
                    "not rewritten"),
            },
            "s2a_evidence": {
                "run_dir": str(S2A_RUN_DIR.relative_to(ROOT)),
                "seed": 64101,
                "episodes": 15,
                "files": {name: sha256(S2A_RUN_DIR / name) for name in
                          ("manifest.json", "episodes.json", "metrics.json", "run.log",
                           "report.md", "s2a_verification.json")},
                "rgate_bit_identical": True,
                "note": "bookkeeping only; 64101 never enters a fitting or test pool",
            },
        } if STAGE == "P1" else {}),
        "not_authorised": (["S2a", "any simulation sampling", "WP3", "MPC", "PPO"]
                           if STAGE == "S1B" else
                           ["S2b", "S2c", "any simulation sampling", "WP3", "MPC", "PPO"]),
    }


def main() -> None:
    payload = build()
    write_strict_json(HASH_LAYER_D_PATH, payload)
    print(json.dumps({
        "written": str(HASH_LAYER_D_PATH),
        "stage": payload["stage"],
        "contract_sha256": payload["contract_sha256"],
        "parent_contract_sha256": payload["parent_contract_sha256"],
        "post_change_sha256": payload["post_change_sha256"],
        "research_episodes": payload["test_totals"]["research_episodes"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
