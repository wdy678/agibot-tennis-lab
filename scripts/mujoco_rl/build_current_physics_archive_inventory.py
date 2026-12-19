"""WP0-C: read-only inventory of the current-physics result archives.

Zero episodes are simulated.  The tool only walks archived run directories, re-reads their
``manifest.json`` / ``metrics.json`` / per-episode JSON, recomputes SHA256 of the physics
inputs on disk today, and emits one machine-readable table plus one human-readable view in
``artifacts/drop_serve/research_inventory/``.

Scope is fixed by docs/research_agent/EXPLICIT_FEEDBACK_MPC_ROADMAP.md section 4.2 WP0-C:

* run id / directory / contract id / contract status;
* physics fingerprint (scene XML, ``drop_serve.py``, ``drop_serve_cfg.py``, config snapshot,
  reference bank) with both the hash recorded in the manifest and the hash recomputed now, so
  any drift is reported instead of being silently reconciled;
* seeds, arms, declared versus actually counted episodes;
* evaluation口径 (target, noise, denominator) or the literal string ``unknown``;
* ``role`` in {hard_evidence_current_physics, diagnostic_only, invalidated_by_physics_change,
  screen_or_search_only};
* sampled bitwise uniqueness between same-seed buckets;
* whether decision-time (release -> first racket-ball contact) ball/racket state is stored;
* whether a per-step *commanded* residual log is stored, kept apart from delivered/tracking
  fields.

Nothing outside ``--output-dir`` is written; every input is opened read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]

SCAN_ROOTS: Tuple[str, ...] = (
    "artifacts/drop_serve/ppo_center",
    "artifacts/drop_serve/revalidation",
    "artifacts/drop_serve/physical_grasp",
    "artifacts/drop_serve/config_snapshots",
    "artifacts/drop_serve/audit",
)

CONTRACT_DIR = "docs/research_agent/contracts"
OUTPUT_DIR_REL = "artifacts/drop_serve/research_inventory"

# Files that describe a run rather than being a distinct archival object of their own.
BINDING_NAMES = {"report.md", "summary.md"}
MANIFEST_NAME = "manifest.json"
METRICS_NAME = "metrics.json"

# --- physics fingerprint targets -------------------------------------------------------

SCENE_KEY_HINT = "drop_serve"
DROP_SERVE_KEY = "mujoco_envs/tasks/drop_serve.py"
DROP_SERVE_CFG_KEY = "mujoco_envs/tasks/drop_serve_cfg.py"
BASE_ENV_KEY = "mujoco_envs/base_env.py"
REFERENCE_PREFIX = "artifacts/drop_serve/physical_grasp/"

CURRENT_INPUTS: Dict[str, str] = {
    "drop_serve_py": "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py",
    "drop_serve_cfg_py": (
        "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py"
    ),
    "base_env_py": "source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py",
    "scene_physical_grasp": (
        "deploy/src/models/bin/cfg/model_omnihand/"
        "a3_omnihand_drop_serve_physical_grasp_scene.xml"
    ),
    "scene_plain": (
        "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_scene.xml"
    ),
    "reference_center": (
        "artifacts/drop_serve/physical_grasp/"
        "center_reference_natural_arm_swingy_n00358_hitx_n00545.json"
    ),
}

# Manifest keys that hold ``{relative path: sha256}`` maps of *inputs*.
HASH_MAP_KEYS: Tuple[str, ...] = (
    "input_sha256",
    "key_file_sha256",
    "key_files_detailed",
    "source_sha256",
    "sealed_inputs",
    "layer_c_input_sha256",
    "diagnostic_input_sha256",
    "development_sha256",
    "worker_inputs",
)

# --- record classification -------------------------------------------------------------

EPISODE_MARKER_KEYS = {
    "release_position",
    "release_velocity",
    "prestrike_ball_pos",
    "landing_xy",
    "success",
    "legal_serve",
}
DECISION_MARKER_KEYS = {"selector_features", "policy_observation", "first_open_step"}

COMMANDING_RESIDUAL_FIELDS = {
    "residual_cmd_rad",
    "residual_cmd_max_abs_rad",
    "residual_cmd_outside_authorized_max_rad",
}
DELIVERED_RESIDUAL_FIELDS = {
    "delivered_minus_window_start_reference_max_abs_rad",
    "ctrl_minus_current_clamped_reference_max_abs_rad",
    "residual_delivered_outside_authorized_max_rad",
    "residual_ctrl_minus_reference_outside_authorized_max_rad",
    "ctrl_minus_reference_outside_authorized_max_rad",
}

DECLARED_EPISODE_KEYS = (
    "episodes_per_condition",
    "episodes_per_bucket",
    "episodes_per_seed",
    "episodes_requested",
    "episodes_completed",
    "episodes_simulated",
    "episodes_total",
    "declared_episode_total",
    "raw_episode_count",
    "completed_episodes",
    "eval_episodes",
    "condition_count",
    "requested_episodes",
    "episodes_recorded",
)

MODE_KEYS = ("mode", "kind", "status")
SCREEN_TOKENS = (
    "smoke",
    "screen",
    "self-check",
    "self_check",
    "protocol",
    "determinism",
    "quick",
    "dev",
    "development",
    "search",
    "oof",
    "preflight",
    "snapshot",
    "recompute",
    "audit",
)
FORMAL_TOKENS = ("formal", "validation", "confirm", "independent", "final")

RUN_NAME_RE = re.compile(r"(?:EXP-\d{8}-\d{3}|^\d{8}[-_]|^SCREEN_)")
CONTRACT_IN_NAME_RE = re.compile(r"EXP-\d{8}-\d{3}(?:-R\d+)?")


class InventoryError(RuntimeError):
    pass


def log(msg: str, sink: List[str]) -> None:
    print(msg)
    sink.append(msg)


def sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_hash(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_json(path: Path) -> Optional[Any]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


# --------------------------------------------------------------------------------------
# run-unit discovery
# --------------------------------------------------------------------------------------


def has_evidence(directory: Path, depth_limit: int = 6) -> bool:
    """True when the subtree holds at least one JSON archive."""
    if depth_limit < 0:
        return False
    try:
        entries = sorted(directory.iterdir())
    except OSError:
        return False
    for entry in entries:
        if entry.is_file() and entry.suffix == ".json":
            return True
    for entry in entries:
        if entry.is_dir() and has_evidence(entry, depth_limit - 1):
            return True
    return False


def direct_jsons(directory: Path) -> List[Path]:
    return sorted(
        p
        for p in directory.glob("*.json")
        if p.is_file() and p.name not in (MANIFEST_NAME, METRICS_NAME, "run.log")
    )


def is_binding_dir(directory: Path) -> bool:
    return any((directory / name).is_file() for name in BINDING_NAMES)


def parent_run_dir(directory: Path) -> str:
    """Nearest run-named ancestor (EXP-*/timestamp/SCREEN_), else the directory itself."""
    current = directory
    while current != REPO_ROOT and REPO_ROOT in current.parents:
        if RUN_NAME_RE.search(current.name):
            return current.name
        current = current.parent
    return directory.name


def collect_units(root: Path, units: List[Dict[str, Any]]) -> None:
    """Group every archived file under the deepest ancestor that owns a ``manifest.json``.

    A directory holding its own manifest is one execution unit, so per-seed worker directories and
    per-arm directories become separate rows; files below the last manifest-bearing directory stay
    with that owner.  Manifest-free directories are units in their own right, and a manifest-free
    directory holding several standalone JSON archives is split per file (assets, reference banks,
    audit snapshots).
    """
    grouped: Dict[Path, List[Path]] = {}

    def walk(directory: Path) -> None:
        owner = directory if (directory / MANIFEST_NAME).is_file() else None
        stack: List[Tuple[Path, Optional[Path]]] = [(directory, owner)]
        while stack:
            current, inherited = stack.pop()
            if (current / MANIFEST_NAME).is_file():
                inherited = current
            for child in sorted(current.iterdir()):
                if child.is_dir():
                    stack.append((child, inherited))
                elif child.is_file():
                    grouped.setdefault(inherited or current, []).append(child)

    walk(root)
    for directory, files in sorted(grouped.items()):
        loose = [p for p in files if p.parent == directory and p.suffix == ".json"]
        manifest_free = not (directory / MANIFEST_NAME).is_file()
        if manifest_free and len(loose) >= 2 and not is_binding_dir(directory):
            for path in loose:
                units.append({"dir": path.parent, "files": [path], "kind": "asset"})
            others = [p for p in files if p not in loose]
            if others:
                units.append({"dir": directory, "files": others, "kind": "leaf"})
            continue
        units.append({"dir": directory, "files": files, "kind": "leaf"})


def unit_files(unit: Dict[str, Any]) -> List[Path]:
    return sorted(unit["files"])


# --------------------------------------------------------------------------------------
# manifests / hashes
# --------------------------------------------------------------------------------------


def merge_manifests(files: Sequence[Path]) -> Tuple[List[Dict[str, Any]], List[Path]]:
    manifests: List[Dict[str, Any]] = []
    paths: List[Path] = []
    for path in files:
        if path.name != MANIFEST_NAME:
            continue
        payload = load_json(path)
        if isinstance(payload, Mapping):
            manifests.append(dict(payload))
            paths.append(path)
    return manifests, paths


def collect_input_hashes(manifests: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    merged: Dict[str, str] = {}
    for manifest in manifests:
        for key in HASH_MAP_KEYS:
            value = manifest.get(key)
            if not isinstance(value, Mapping):
                continue
            for rel, digest in value.items():
                if isinstance(digest, Mapping):
                    digest = digest.get("sha256") or digest.get("sha256_now")
                if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest):
                    merged.setdefault(str(rel), digest)
                elif isinstance(digest, Mapping):
                    pass
    return merged


def pick_scene(hashes: Mapping[str, str]) -> Tuple[Optional[str], Optional[str]]:
    cands = {
        rel: dg
        for rel, dg in hashes.items()
        if rel.endswith(".xml") and SCENE_KEY_HINT in os.path.basename(rel)
    }
    if not cands:
        cands = {rel: dg for rel, dg in hashes.items() if rel.endswith("_scene.xml")}
    if not cands:
        return None, None
    preferred = [rel for rel in cands if "physical_grasp" in rel]
    chosen = sorted(preferred or cands)[0]
    return chosen, cands[chosen]


def pick_reference(hashes: Mapping[str, str]) -> Tuple[Optional[str], Optional[str]]:
    cands = {
        rel: dg
        for rel, dg in hashes.items()
        if rel.startswith(REFERENCE_PREFIX) and rel.endswith(".json")
    }
    if not cands:
        return None, None
    chosen = sorted(cands)[0]
    return chosen, cands[chosen]


def first_value(manifests: Sequence[Mapping[str, Any]], key: str) -> Any:
    for manifest in manifests:
        if key in manifest and manifest[key] is not None:
            return manifest[key]
        protocol = manifest.get("protocol")
        if isinstance(protocol, Mapping) and protocol.get(key) is not None:
            return protocol[key]
        frozen = manifest.get("frozen_protocol")
        if isinstance(frozen, Mapping) and frozen.get(key) is not None:
            return frozen[key]
    return None


def deep_lookup(
    manifests: Sequence[Mapping[str, Any]], keys: Sequence[str], max_depth: int = 6
) -> Tuple[Optional[str], Any]:
    """Breadth-first search of manifest trees for the first of ``keys`` present.

    Used only for fields that archives place inside nested blocks (``evaluation``,
    ``interface_contract`` ...).  The full path is returned so the table can cite where the
    declaration actually lives instead of asserting it.
    """

    def visit(node: Any, depth: int, trail: str) -> Tuple[Optional[str], Any]:
        if depth > max_depth:
            return None, None
        if isinstance(node, Mapping):
            for key in keys:
                if key in node and node[key] is not None:
                    return f"{trail}{key}", node[key]
            for name, value in node.items():
                found = visit(value, depth + 1, f"{trail}{name}.")
                if found[0]:
                    return found
        return None, None

    for manifest in manifests:
        found = visit(manifest, 1, "")
        if found[0]:
            return found
    return None, None


# --------------------------------------------------------------------------------------
# episode records
# --------------------------------------------------------------------------------------


def is_episode_record(rec: Mapping[str, Any]) -> bool:
    if not isinstance(rec, Mapping):
        return False
    if DECISION_MARKER_KEYS & set(rec):
        return False
    return len(EPISODE_MARKER_KEYS & set(rec)) >= 3


def is_decision_record(rec: Mapping[str, Any]) -> bool:
    return isinstance(rec, Mapping) and len(DECISION_MARKER_KEYS & set(rec)) >= 1


def walk_records(node: Any, labels: Tuple[str, ...]) -> Iterable[Tuple[Tuple[str, ...], str, Dict[str, Any]]]:
    """Yield (label path, container kind, record) for every dict in a nested archive.

    A mapping yields itself first, then descends, so that ``{"zero_a": [ {...} ]}`` labels the
    inner records with the ``zero_a`` arm name while a flat list of records keeps the file stem.
    """
    if isinstance(node, Mapping):
        yield labels, "mapping", dict(node)
        for key, value in node.items():
            yield from walk_records(value, labels + (str(key),))
    elif isinstance(node, list):
        for item in node:
            yield from walk_records(item, labels)


UNIQUENESS_FIELDS: Tuple[str, ...] = (
    "release_position",
    "release_velocity",
    "release_time",
    "landing_xy",
)


def fingerprint_key(rec: Mapping[str, Any]) -> Optional[str]:
    """Bit-level trajectory key: release position/velocity/time plus landing XY.

    Returns ``None`` when the record carries none of the four fields, so a record without a
    release/landing payload is never counted as "identical" to another such record.
    """
    payload = [rec.get(name) for name in UNIQUENESS_FIELDS]
    if all(value is None for value in payload):
        return None
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def bucket_records(
    records: Sequence[Tuple[str, int, Dict[str, Any]]], key: str
) -> List[Dict[str, Any]]:
    """Select episode records whose bucket label equals, ends with, or starts with ``key``.

    Bucket labels are built as ``<file-stem>/<json-path>[/<condition>[/<seed>]]``, so the same
    condition name can appear with different prefixes; the three-way match keeps the sampling
    pair definitions readable without hard-coding the prefix.
    """
    exact = [rec for cond, _i, rec in records if cond == key]
    if exact:
        return exact
    suffixed = [rec for cond, _i, rec in records if cond.endswith("/" + key)]
    if suffixed:
        return suffixed
    prefixed = [rec for cond, _i, rec in records if cond.startswith(key + "/")]
    return prefixed


def compare_buckets(left: List[Dict[str, Any]], right: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Multiset intersection of the two buckets' trajectory keys."""
    left_keys = [k for k in (fingerprint_key(rec) for rec in left) if k]
    right_keys = [k for k in (fingerprint_key(rec) for rec in right) if k]
    shared = 0
    remaining: Dict[str, int] = {}
    for key in right_keys:
        remaining[key] = remaining.get(key, 0) + 1
    for key in left_keys:
        n = remaining.get(key, 0)
        if n:
            shared += 1
            remaining[key] = n - 1
    return {
        "left_records": len(left),
        "right_records": len(right),
        "left_comparable_keys": len(left_keys),
        "right_comparable_keys": len(right_keys),
        "bitwise_identical_keys": shared,
        "bitwise_identical_fraction_of_left": (
            round(shared / len(left_keys), 4) if left_keys else None
        ),
        "verdict": (
            "no_comparable_fields"
            if not (left_keys and right_keys)
            else "identical_trajectory_set"
            if shared == len(left_keys) == len(right_keys)
            else "disjoint_trajectory_set"
            if shared == 0
            else "partially_overlapping"
        ),
    }


def scan_archive_files(files: Sequence[Path]) -> Dict[str, Any]:
    """Count episode records, decision-time records and residual log fields."""
    episodes: Dict[str, int] = {}
    episode_records: List[Tuple[str, int, Dict[str, Any]]] = []
    decision_hits: Dict[str, Any] = {}
    residual_step_fields: Dict[str, int] = {}
    residual_episode_fields: Dict[str, int] = {}
    files_with_episodes: List[str] = []
    total_records = 0
    unique_keys: set = set()

    def note_decision(src: str, rec: Mapping[str, Any]) -> None:
        bucket = decision_hits.setdefault(
            src, {"count": 0, "fields": sorted(k for k in rec if not isinstance(rec[k], (list, dict)) or k in ("selector_features", "policy_observation"))}
        )
        bucket["count"] += 1
        merged = set(bucket["fields"]) | set(rec.keys())
        bucket["fields"] = sorted(m for m in merged if m in DECISION_MARKER_KEYS | {
            "feature_names", "feature_indices", "first_open_step", "first_open_policy_call_index",
            "per_step", "gate_window_samples", "confirmed_release_speed_mps", "strike_phase",
            "ball_rel_racket_x_m", "ball_rel_racket_y_m", "ball_rel_racket_z_m",
            "ball_velocity_racket_x_mps", "ball_velocity_racket_y_mps", "ball_velocity_racket_z_mps",
        })

    for path in files:
        if path.suffix != ".json" or path.name in {
            "manifest.json",
            "run.log",
            "interface_schema.json",
        }:
            continue
        payload = load_json(path)
        if payload is None:
            continue
        rel = path.name
        stem = path.stem
        GENERIC_TAILS = {"episodes", "records", "data", "per_seed", "gate_records"}
        local = 0
        for labels, _kind, rec in walk_records(payload, (rel,)):
            tail = "/".join(labels[1:])
            if tail in GENERIC_TAILS:
                cond = f"{stem}/{tail}"
            elif not tail:
                cond = stem
            else:
                cond = tail
            sub = rec.get("condition") or rec.get("group")
            if isinstance(sub, str) and sub:
                sub_seed = rec.get("seed")
                cond = f"{cond}/{sub}" + (f"/s{sub_seed}" if sub_seed is not None else "")
            if is_episode_record(rec):
                episodes[cond] = episodes.get(cond, 0) + 1
                episode_records.append((cond, len(episode_records), rec))
                local += 1
                key = fingerprint_key(rec)
                if key:
                    unique_keys.add(key)
                for key in rec:
                    if key.startswith("residual_") or key in DELIVERED_RESIDUAL_FIELDS:
                        residual_episode_fields[key] = residual_episode_fields.get(key, 0) + 1
                steps = rec.get("residual_authorized_steps")
                if isinstance(steps, list):
                    for entry in steps:
                        if isinstance(entry, Mapping):
                            for key in entry:
                                residual_step_fields[key] = residual_step_fields.get(key, 0) + 1
            elif is_decision_record(rec):
                note_decision(cond, rec)
        if local:
            files_with_episodes.append("/".join(path.parts[-3:]) + f"={local}")
        total_records += local
    return {
        "episodes_by_bucket": episodes,
        "episode_records": episode_records,
        "decision_hits": decision_hits,
        "residual_step_fields": residual_step_fields,
        "residual_episode_fields": residual_episode_fields,
        "files_with_episodes": files_with_episodes,
        "total_episode_records": total_records,
        "unique_trajectory_keys": len(unique_keys),
    }


def feature_names_present(files: Sequence[Path]) -> List[str]:
    names: List[str] = []
    for path in files:
        if path.suffix != ".json":
            continue
        payload = load_json(path)
        stack = [payload]
        while stack:
            node = stack.pop()
            if isinstance(node, Mapping):
                fn = node.get("feature_names")
                if isinstance(fn, list) and all(isinstance(x, str) for x in fn):
                    names.extend(fn)
                stack.extend(node.values())
            elif isinstance(node, list):
                stack.extend(node)
    return sorted(set(names))


# --------------------------------------------------------------------------------------
# contract status
# --------------------------------------------------------------------------------------


def contract_status_map(log_lines: List[str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Any] = {}
    directory = REPO_ROOT / CONTRACT_DIR
    if not directory.is_dir():
        log_lines.append(f"contract directory missing: {directory}")
        return out
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8", errors="replace")
        match = re.search(r"^status:\s*([A-Za-z_-]+)", text, re.MULTILINE)
        cid = path.name.split("-")[0:1]
        cid_match = CONTRACT_IN_NAME_RE.search(path.name)
        contract_id = cid_match.group(0) if cid_match else (cid[0] if cid else path.stem)
        out[contract_id] = {
            "status": match.group(1) if match else None,
            "path": str(path.relative_to(REPO_ROOT)),
            "note": None if match else "合同文件无 status 行",
        }
        if match is None:
            for line in text.splitlines()[:40]:
                if "status" in line.lower():
                    out[contract_id]["note"] = f"无标准 status 行；首处含 status 的行: {line.strip()[:120]}"
                    break
    return out


# --------------------------------------------------------------------------------------
# layers and roles
# --------------------------------------------------------------------------------------

LAYER_OF_HASHES = {
    # drop_serve.py prefix -> (layer, attested relationship to the current layer)
    "3b0a1b96": ("C_current", "drop_serve.py 与当前磁盘文件逐字节一致"),
    "d190cced": (
        "B_exp008",
        "EXP-009 合同 §12.2 声明 d190cced→3b0a1b96 仅改 residual step 日志字段命名与注释，"
        "不改物理/门控语义/奖励/观测（文档声明，非本次独立复算）",
    ),
    "9037123b": (
        "A_exp004_007",
        "EXP-008 合同 §12.2 声明 full_gate 路径与 EXP-005 原始 episodes.json 逐 episode "
        "max_landing_delta=0.0（仅覆盖该条件，未覆盖本合同全部条件）",
    ),
}


def physics_layer(drop_serve_now_match: bool, recorded_ds: Optional[str]) -> Tuple[str, str]:
    if recorded_ds is None:
        return "unknown", "manifest 未记录 drop_serve.py 哈希"
    prefix = recorded_ds[:8]
    if drop_serve_now_match:
        return "C_current", LAYER_OF_HASHES["3b0a1b96"][1]
    info = LAYER_OF_HASHES.get(prefix)
    if info:
        return info[0], info[1]
    return f"other_{prefix}", "无已知等价性声明"


def classify_role(
    *,
    unit_kind: str,
    layer: str,
    hash_drift: bool,
    simulated: bool,
    mode_text: str,
    formal: bool,
    count_conflicts: Sequence[str],
    superseded_note: Optional[str],
    raw_episodes: int,
    coverage_ok: bool,
) -> Tuple[str, str]:
    """Deterministic role decision; every branch returns a citable basis string."""
    if unit_kind == "asset":
        return (
            "diagnostic_only",
            "输入资产/参考库/审计快照，非 run 证据；只能作为物理指纹输入引用"
            f"（hash_drift={str(hash_drift).lower()}）",
        )
    scope_token_hit = next(
        (tok for tok in ("smoke", "screen", "self-check", "protocol", "determinism") if tok in mode_text),
        None,
    )
    if layer in ("A_exp004_007",) or layer.startswith("other_"):
        if scope_token_hit:
            return (
                "screen_or_search_only",
                f"物理层={layer} 且 mode/kind 命中 `{scope_token_hit}`：既不是当前物理哈希，"
                "也属搜索/screen 采集 → 双重不合格（AGENTS.md §5 搜索与正式分开 + §6 物理变更失效审查）",
            )
        return (
            "invalidated_by_physics_change",
            f"物理层={layer}：drop_serve.py/drop_serve_cfg.py 与当前磁盘文件字节不同，"
            "且无覆盖本 run 全部条件的位级等价性声明 → AGENTS.md §6（物理场景/资产、抓握释放语义、"
            "评测协议变更须评估下游影响）+ 路线图 §4.2 WP0-C『跨层不得混判』；"
            "该层内部结论仍可作历史证据，但不得作为当前物理硬证据",
        )
    if layer == "B_exp008":
        if scope_token_hit:
            return (
                "screen_or_search_only",
                f"EXP-008 物理层 B（drop_serve.py=d190cced≠当前 3b0a1b96）且 mode/kind 命中 `{scope_token_hit}`："
                "开发 seed 64001/64002 的 screen/self-check 采集 → AGENTS.md §5 搜索数据与正式验证分开",
            )
        return (
            "diagnostic_only",
            "EXP-008 物理层 B（drop_serve.py=d190cced≠当前 3b0a1b96）：EXP-009 合同 §12.2 声明差异仅限 "
            "residual step 日志字段命名与注释，不改物理/门控/奖励/观测，故不判为物理失效；但泄漏判据字段已改名"
            "（residual_delivered_outside_authorized_max_rad → "
            "residual_ctrl_minus_reference_outside_authorized_max_rad，PROJECT_STATUS §5 已把旧解释标为 "
            "Invalidated），且样本量为 40 ep/条件、64001/64002 为开发 seed → 仅在本层内作诊断，"
            "不得与当前层混判（路线图 §4.2 WP0-C）",
        )
    if layer == "unknown":
        if not simulated:
            return (
                "diagnostic_only",
                "无 manifest 或 manifest 未记录 drop_serve.py 哈希 → 无法绑定物理层；"
                "且本目录无原始逐 episode 记录（AGENTS.md §3 等级 3/4，§7 缺 manifest）",
            )
        return (
            "diagnostic_only",
            "无 manifest 或 manifest 未记录 drop_serve.py 哈希 → 无法绑定物理层"
            "（AGENTS.md §7 要求每个正式 run 记录代码/资产 hash）；含原始逐 episode 记录但不可定层",
        )
    if scope_token_hit:
        return (
            "screen_or_search_only",
            f"当前物理层 C（四项指纹 recorded==recomputed，hash_drift={str(hash_drift).lower()}）"
            f"，但 mode/kind/目录名命中 `{scope_token_hit}` → 属 smoke/screen/协议自检/确定性自检，"
            "为搜索或协议数据（AGENTS.md §5）",
        )
    if not simulated:
        return (
            "diagnostic_only",
            "0 episodes 的离线/派生视图（AGENTS.md §3 等级 3：由原始结果确定性生成的汇总/工具输出），"
            "不能替代原始逐 episode 证据",
        )
    if superseded_note:
        return (
            "diagnostic_only",
            f"当前物理层 C，但合同判读使数据整体不沿用：{superseded_note[:220]} → 仅保留为原始事件链诊断",
        )
    if not formal:
        return (
            "diagnostic_only",
            f"当前物理层 C，但 mode/kind={mode_text or '未声明'} 非 formal/validation/confirm，"
            "不构成正式口径归档",
        )
    if raw_episodes == 0:
        return (
            "diagnostic_only",
            "当前物理层 C 的正式范围，但本目录不含原始逐 episode 记录（派生视图）",
        )
    if count_conflicts or not coverage_ok:
        return (
            "diagnostic_only",
            "当前物理层 C 正式范围，但声明数与实际计数不一致或覆盖不可判定："
            + "；".join(count_conflicts[:4])
            + " → AGENTS.md §5（声明的 seed 数/每桶 episode 数必须与实际结果一致）；"
            "冲突解释前不得作硬证据",
        )
    return (
        "hard_evidence_current_physics",
        "场景 XML/drop_serve.py/drop_serve_cfg.py/reference 四项 recorded==recomputed（hash_drift=false）"
        f"，formal/validation/confirm 口径，含原始逐 episode 记录 {raw_episodes} 条，"
        "声明数与实际计数一致 → 可作当前物理硬证据",
    )


def _tally(values: Iterable[Any]) -> Dict[str, int]:
    """Count occurrences of hashable values into an insertion-sorted dict."""
    out: Dict[str, int] = {}
    for value in values:
        key = str(value)
        out[key] = out.get(key, 0) + 1
    return {key: out[key] for key in sorted(out)}


def _declared_text(*values: Any) -> str:
    """Render the declared-count fields actually present, without collapsing them."""
    names = ("per_condition×条件×seed_units", "manifest 总量字段", "episodes_completed/requested")
    parts = [f"{name}={int(value)}" for name, value in zip(names, values) if value is not None]
    return "、".join(parts) if parts else "unknown"


def build(output_dir: Path, run_id: str, log_lines: List[str]) -> Dict[str, Any]:
    now = datetime.now().astimezone()
    current_hashes = {
        key: sha256_file(REPO_ROOT / rel) for key, rel in CURRENT_INPUTS.items()
    }
    contracts = contract_status_map(log_lines)

    units: List[Dict[str, Any]] = []
    for rel_root in SCAN_ROOTS:
        root = REPO_ROOT / rel_root
        if not root.is_dir():
            log_lines.append(f"scan root absent (recorded, not an error): {root}")
            continue
        collect_units(root, units)
    log_lines.append(f"discovered {len(units)} archival units")

    records: List[Dict[str, Any]] = []
    record_archives: List[Dict[str, Any]] = []
    dirs_read = 0
    files_read = 0

    for unit in units:
        files = unit_files(unit)
        if not files:
            continue
        dirs_read += 1
        files_read += len(files)
        manifests, manifest_paths = merge_manifests(files)
        hashes = collect_input_hashes(manifests)

        scene_rel, scene_recorded = pick_scene(hashes)
        ds_recorded = next(
            (v for k, v in hashes.items() if k.endswith(DROP_SERVE_KEY)), None
        )
        cfg_recorded = next(
            (v for k, v in hashes.items() if k.endswith(DROP_SERVE_CFG_KEY)), None
        )
        ref_rel, ref_recorded = pick_reference(hashes)

        scene_now = sha256_file(REPO_ROOT / scene_rel) if scene_rel else None
        ds_now = current_hashes["drop_serve_py"]
        cfg_now = current_hashes["drop_serve_cfg_py"]
        ref_now = sha256_file(REPO_ROOT / ref_rel) if ref_rel else None

        drift_items: List[str] = []
        if scene_rel and scene_recorded != scene_now:
            drift_items.append(
                f"scene_xml recorded={str(scene_recorded)[:12]} now={str(scene_now)[:12]}"
            )
        if ds_recorded is not None and ds_recorded != ds_now:
            drift_items.append(f"drop_serve.py recorded={ds_recorded[:12]} now={ds_now[:12]}")
        if cfg_recorded is not None and cfg_recorded != cfg_now:
            drift_items.append(
                f"drop_serve_cfg.py recorded={cfg_recorded[:12]} now={cfg_now[:12]}"
            )
        if (
            ref_rel
            and ref_recorded is not None
            and ref_now is not None
            and ref_recorded != ref_now
        ):
            drift_items.append(
                f"reference recorded={ref_recorded[:12]} now={ref_now[:12]}"
            )

        missing: List[str] = []
        if scene_rel is None:
            missing.append("scene_xml: manifest 未记录")
        elif scene_recorded is None:
            missing.append("scene_xml: manifest 记录的是文件清单但无 sha256")
        if ds_recorded is None:
            missing.append("drop_serve.py: manifest 未记录")
        if cfg_recorded is None:
            missing.append("drop_serve_cfg.py: manifest 未记录")
        if ref_rel is None:
            missing.append("reference bank: manifest 未记录")

        cfg_snapshot = {
            "protocol": [
                m["protocol"] for m in manifests if isinstance(m.get("protocol"), Mapping)
            ],
            "frozen_protocol": [
                m["frozen_protocol"]
                for m in manifests
                if isinstance(m.get("frozen_protocol"), Mapping)
            ],
            "frozen_config": [
                m["frozen_config"]
                for m in manifests
                if isinstance(m.get("frozen_config"), Mapping)
            ],
            "frozen_constants": [
                m["frozen_constants"]
                for m in manifests
                if isinstance(m.get("frozen_constants"), Mapping)
            ],
            "model_file_sha256": sorted(
                {
                    str(m.get("model_file_sha256"))
                    for m in manifests
                    if m.get("model_file_sha256")
                }
            ),
            "selector_spec_sha256": sorted(
                {
                    str(m.get("selector_spec_sha256"))
                    for m in manifests
                    if m.get("selector_spec_sha256")
                }
            ),
        }
        cfg_snapshot_hash = (
            canonical_json_hash(cfg_snapshot) if any(cfg_snapshot.values()) else None
        )

        archive = scan_archive_files(files)
        record_archives.append(archive)
        raw_episode_count = archive["total_episode_records"]
        unique_keys = archive["unique_trajectory_keys"]
        per_seed_expected = archive["episodes_by_bucket"]

        contract_found = sorted(
            {
                str(m["contract"])
                for m in manifests
                if isinstance(m.get("contract"), str) and m.get("contract")
            }
            | {
                str(m["contract_id"])
                for m in manifests
                if isinstance(m.get("contract_id"), str) and m.get("contract_id")
            }
            | set(CONTRACT_IN_NAME_RE.findall(str(unit["dir"].relative_to(REPO_ROOT))))
        )
        contract_id: Any = contract_found[0] if len(contract_found) == 1 else (
            contract_found if contract_found else None
        )
        if isinstance(contract_id, str) and contract_id in contracts:
            contract_status: Any = contracts[contract_id]["status"]
            contract_note: Any = contracts[contract_id]["note"]
        elif isinstance(contract_id, list):
            contract_status = {c: contracts.get(c, {}).get("status") for c in contract_id}
            contract_note = {c: contracts.get(c, {}).get("note") for c in contract_id}
        else:
            contract_status = None
            contract_note = (
                "无合同 ID（manifest 未声明 contract/contract_id 且目录名不含 EXP-*）"
                if contract_id is None
                else f"合同 ID `{contract_id}` 在 {CONTRACT_DIR}/ 下无对应文件"
            )

        seeds: List[int] = []
        seed_dirs: List[int] = []
        for manifest in manifests:
            for key in ("seed", "seeds", "development_seeds", "formal_validation_seeds_used"):
                value = manifest.get(key)
                if isinstance(value, int):
                    seeds.append(value)
                elif isinstance(value, list):
                    seeds.extend(v for v in value if isinstance(v, int))
            protocol = manifest.get("protocol")
            if isinstance(protocol, Mapping):
                for key in ("dev_seed", "seed"):
                    value = protocol.get(key)
                    if isinstance(value, int):
                        seeds.append(value)
        for path in sorted({f.parent for f in files}):
            match = re.fullmatch(r"seed(\d{4,6})", path.name) or (
                re.fullmatch(r"(\d{5})", path.name)
            )
            if match:
                seed_dirs.append(int(match.group(1)))
                seeds.append(int(match.group(1)))
        seeds = sorted({int(s) for s in seeds})
        seed_unit_count = len(sorted(set(seed_dirs))) or (len(seeds) or 1)

        archive_buckets = sorted(per_seed_expected)
        manifest_conditions = first_value(manifests, "conditions")
        declared_conditions: List[str] = []
        if isinstance(manifest_conditions, Mapping):
            declared_conditions = sorted(str(k) for k in manifest_conditions)
        elif isinstance(manifest_conditions, list):
            declared_conditions = sorted(str(v) for v in manifest_conditions)
        conditions = archive_buckets or declared_conditions

        declared: Dict[str, List[Any]] = {}
        for manifest in manifests:
            for key in DECLARED_EPISODE_KEYS:
                value = manifest.get(key)
                if isinstance(value, (int, float)):
                    declared.setdefault(key, []).append(value)
            protocol = manifest.get("protocol")
            if isinstance(protocol, Mapping):
                for key in DECLARED_EPISODE_KEYS:
                    value = protocol.get(key)
                    if isinstance(value, (int, float)):
                        declared.setdefault(f"protocol.{key}", []).append(value)
        declared = {k: sorted(set(v)) for k, v in declared.items()}

        per_condition = next(
            (
                v[0]
                for k, v in declared.items()
                if k.endswith("episodes_per_condition") or k.endswith("episodes_per_bucket")
            ),
            None,
        )
        flat_buckets = [b for b in archive_buckets if "/" not in b]
        bucket_check_possible = bool(flat_buckets) and seed_unit_count <= 1
        n_conditions_for_math = (
            len(declared_conditions)
            if declared_conditions and len(declared_conditions) != len(archive_buckets)
            and not archive_buckets
            else len(archive_buckets) or len(declared_conditions)
        )
        declared_expected = (
            int(per_condition) * n_conditions_for_math * seed_unit_count
            if isinstance(per_condition, (int, float))
            and (archive_buckets or declared_conditions)
            else None
        )

        conflicts: List[str] = []
        if isinstance(per_condition, (int, float)) and bucket_check_possible:
            for bucket in archive_buckets:
                actual = per_seed_expected[bucket]
                if actual != int(per_condition):
                    conflicts.append(
                        f"bucket {bucket}: declared {int(per_condition)}/桶 vs actual {actual}"
                    )
        total_declared = next(
            (
                v[0]
                for k, v in declared.items()
                if k.endswith(("episodes_total", "declared_episode_total", "raw_episode_count"))
            ),
            None,
        )
        if isinstance(total_declared, (int, float)) and raw_episode_count:
            if int(total_declared) != raw_episode_count:
                conflicts.append(
                    f"manifest 声明总量 {int(total_declared)} vs 实际逐 episode 记录 "
                    f"{raw_episode_count}（来源：{'; '.join(archive['files_with_episodes'][:6])}）"
                )
        episodes_completed_declared = next(
            (
                v[0]
                for k, v in declared.items()
                if k.endswith(("episodes_completed", "episodes_requested"))
            ),
            None,
        )
        if (
            isinstance(declared_expected, int)
            and raw_episode_count
            and declared_expected != raw_episode_count
        ):
            conflicts.append(
                f"per_condition×条件({n_conditions_for_math})×seed_units({seed_unit_count})"
                f"={declared_expected} vs 实际记录 {raw_episode_count}"
            )
        duplicate_note = None
        if raw_episode_count and unique_keys != raw_episode_count:
            duplicate_note = (
                f"{raw_episode_count} 条记录仅 {unique_keys} 个唯一轨迹键："
                f"{raw_episode_count - unique_keys} 条在本单元内位级重复"
                "（release_position/release_velocity/release_time/landing_xy 全等）"
            )

        # A declared total with zero episode records in the same unit is recorded as a
        # conflict item, classified by what the unit actually contains.  No lenient
        # re-interpretation is applied here.
        count_gap_kind: Optional[str] = None
        declared_any = declared_expected or total_declared or episodes_completed_declared
        if not raw_episode_count and declared_any:
            decision_only = sum(
                int(info["count"]) for info in archive["decision_hits"].values()
            )
            held = sorted(
                {
                    path.name
                    for path in files
                    if path.name not in {"manifest.json", "run.log", "interface_schema.json"}
                }
            )
            descendant_files = sorted(
                str(path.relative_to(REPO_ROOT))
                for path in unit["dir"].glob("*/*/episodes*.json")
            ) + sorted(str(path.relative_to(REPO_ROOT)) for path in unit["dir"].glob("*/*/*/episodes*.json"))
            if decision_only:
                count_gap_kind = "decision_records_only"
                conflicts.append(
                    f"count_gap/decision_records_only：manifest 声明 "
                    f"{_declared_text(declared_expected, total_declared, episodes_completed_declared)} 条 episode，"
                    f"本单元 0 条 episode 判据记录、{decision_only} 条 decision/gate 记录"
                )
            elif descendant_files:
                count_gap_kind = "declared_in_parent_records_in_descendants"
                conflicts.append(
                    f"count_gap/declared_in_parent_records_in_descendants：manifest 声明 "
                    f"{_declared_text(declared_expected, total_declared, episodes_completed_declared)} 条 episode，"
                    f"本单元 0 条；逐 episode JSON 位于后代单元（例："
                    f"{descendant_files[0]}，共 {len(descendant_files)} 个文件）"
                )
            else:
                count_gap_kind = "no_episode_json_in_unit"
                conflicts.append(
                    f"count_gap/no_episode_json_in_unit：manifest 声明 "
                    f"{_declared_text(declared_expected, total_declared, episodes_completed_declared)} 条 episode，"
                    f"本单元目录内除 manifest/run.log/interface_schema 外只有 {held or '（无）'}，"
                    f"实际逐 episode 记录 0 条"
                )

        declared_simulation = [
            value
            for manifest in manifests
            for value in (
                manifest.get("simulated"),
                manifest.get("episodes_simulated"),
                manifest.get("episodes_recorded"),
            )
            if value not in (None, 0, False)
        ]
        simulated = raw_episode_count > 0 or bool(declared_simulation)

        mode_text = " ".join(
            str(m.get(key))
            for m in manifests
            for key in MODE_KEYS
            if m.get(key) is not None
        ).lower()
        dir_text = str(unit["dir"].relative_to(REPO_ROOT)).lower()
        formal = any(token in mode_text or token in dir_text for token in FORMAL_TOKENS)
        superseded_parts: List[str] = []
        for path in files:
            if path.name in {"INVALIDATED.md", "FAILED.md"}:
                body = " ".join(path.read_text(encoding="utf-8", errors="replace").split())
                superseded_parts.append(f"{path.name}: {body[:180]}")
        for key in (
            "invalidation_reason",
            "invalidated_reason",
            "abort_reason",
            "safety_abort_reason",
            "conclusion_label",
        ):
            for manifest in manifests:
                value = manifest.get(key)
                if isinstance(value, str) and value:
                    superseded_parts.append(f"{key}={value[:160]}")
        superseded_note = " || ".join(superseded_parts) or None

        layer, layer_basis = physics_layer(
            bool(ds_recorded) and ds_recorded == ds_now, ds_recorded
        )
        if ds_recorded is None:
            layer, layer_basis = physics_layer(False, None)

        decision_sources: Dict[str, Any] = {}
        for source, info in sorted(archive["decision_hits"].items()):
            if info["count"]:
                decision_sources[source] = {
                    "records": info["count"],
                    "fields": info["fields"],
                }
        per_step_gate_obs = False
        for path in files:
            if path.name != "wp0_trace.json":
                continue
            blob = json.dumps(load_json(path))
            per_step_gate_obs = "gate_window_samples" in blob or "per_step" in blob
        feature_names = feature_names_present(files)
        # Only record-level evidence sets the boolean; a selector_spec/feature-name declaration
        # states which features *would* be observable and is therefore reported separately.
        has_decision_time_state = bool(decision_sources) or per_step_gate_obs
        decision_time_evidence = (
            "gate_or_decision_record_level"
            if decision_sources
            else "wp0_trace_per_step_gate_window"
            if per_step_gate_obs
            else "feature_name_declaration_only"
            if feature_names
            else "none"
        )
        decision_fields = sorted(
            {field for info in decision_sources.values() for field in info["fields"]}
            | ({"per_step_gate_window_samples"} if per_step_gate_obs else set())
        )

        step_fields = set(archive["residual_step_fields"])
        ep_fields = set(archive["residual_episode_fields"])
        commanded_step = sorted(step_fields & COMMANDING_RESIDUAL_FIELDS)
        delivered_step = sorted(step_fields & DELIVERED_RESIDUAL_FIELDS)
        has_per_step_residual_log = bool(commanded_step)
        coverage_ok = bool(archive_buckets) and raw_episode_count > 0

        noise = first_value(manifests, "reset_noise")
        noise_path = "manifest.reset_noise" if noise is not None else None
        if noise is None:
            noise_path, noise = deep_lookup(
                manifests, ("reset_noise", "noise", "perturbation", "initial_noise")
            )
        target_xy = first_value(manifests, "target_xy")
        target_path = "manifest.target_xy" if target_xy is not None else None
        if target_xy is None:
            target_path, target_xy = deep_lookup(manifests, ("target_xy", "target"))

        denominator = None
        den_path, den_value = deep_lookup(
            manifests,
            ("hit_denominator", "denominator", "rate_denominator", "denominators"),
        )
        if den_value is not None:
            if isinstance(den_value, (list, Mapping)):
                den_value = json.dumps(den_value, ensure_ascii=False, sort_keys=True)[:150]
            denominator = f"{den_path} = {den_value}"
        if denominator is None:
            # Quote the whole declaration line from the run report so the wording is citable.
            for path in files:
                if path.suffix != ".md":
                    continue
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                    if "denominator" not in line.lower() and "分母" not in line:
                        continue
                    if not any(mark in line for mark in ("=", "为", "一律", "all", "全部")):
                        continue
                    denominator = f"{path.name}: {line.strip()[:170]}"
                    break
                if denominator:
                    break
        denominator = denominator or (
            "unknown（manifest/report 未写明分母口径；"
            + (
                "metrics 存在 hit_15cm_rate 字段但未声明分母）"
                if any("hit_15cm_rate" in json.dumps(load_json(p) or {}) for p in files if p.suffix == ".json")
                else "无 hit_15cm_rate 字段）"
            )
        )

        role, basis = classify_role(
            unit_kind=unit["kind"],
            layer=layer,
            hash_drift=bool(drift_items),
            simulated=simulated,
            mode_text=(mode_text or "") + " " + dir_text,
            formal=formal,
            count_conflicts=conflicts,
            superseded_note=superseded_note,
            raw_episodes=raw_episode_count,
            coverage_ok=coverage_ok,
        )

        rel_dir = str(unit["dir"].relative_to(REPO_ROOT))
        manifest_run_id = next(
            (str(m["run_id"]) for m in manifests if m.get("run_id")), None
        )
        if unit["kind"] == "asset":
            entry_id = manifest_run_id or f"{rel_dir}::{unit['files'][0].stem}"
            path_abs = str(unit["files"][0])
            rel_path = str(unit["files"][0].relative_to(REPO_ROOT))
        else:
            leaf = unit["dir"].name
            if manifest_run_id and manifest_run_id != leaf:
                entry_id = f"{manifest_run_id}/{leaf}"
            elif manifest_run_id:
                entry_id = f"{unit['dir'].parent.name}/{leaf}"
            else:
                entry_id = leaf
            path_abs = str(unit["dir"])
            rel_path = rel_dir

        records.append(
            {
                "run_id": entry_id,
                "path": rel_path,
                "path_abs": path_abs,
                "parent_run_dir": parent_run_dir(unit["dir"]),
                "entry_kind": "asset" if unit["kind"] == "asset" else "run",
                "files_read": len(files),
                "manifest_count": len(manifests),
                "manifest_paths": [str(p) for p in manifest_paths],
                "contract_id": contract_id,
                "contract_status": contract_status,
                "contract_status_note": contract_note,
                "physics_layer": layer,
                "physics_layer_basis": layer_basis,
                "scene_xml_path": scene_rel,
                "scene_xml_sha256_manifest": scene_recorded,
                "scene_xml_sha256_recomputed_now": scene_now,
                "drop_serve_py_sha256_manifest": ds_recorded,
                "drop_serve_py_sha256_recomputed_now": ds_now,
                "drop_serve_cfg_py_sha256_manifest": cfg_recorded,
                "drop_serve_cfg_py_sha256_recomputed_now": cfg_now,
                "base_env_py_sha256_manifest": next(
                    (v for k, v in hashes.items() if k.endswith(BASE_ENV_KEY)), None
                ),
                "reference_bank_path": ref_rel,
                "reference_bank_sha256_manifest": ref_recorded,
                "reference_bank_sha256_recomputed_now": ref_now,
                "config_snapshot_sha256": cfg_snapshot_hash,
                "config_snapshot_components": {
                    k: v for k, v in cfg_snapshot.items() if v
                },
                "hash_drift": bool(drift_items),
                "hash_drift_items": drift_items,
                "hash_missing": missing,
                "seeds": seeds,
                "seed_unit_count": seed_unit_count,
                "declared_condition_names": declared_conditions,
                "conditions": conditions,
                "condition_count": len(conditions),
                "declared_episode_fields": declared,
                "declared_episodes_per_condition": per_condition,
                "declared_expected_total": declared_expected,
                "actual_episode_records": raw_episode_count,
                "actual_unique_trajectory_keys": unique_keys,
                "actual_episodes_by_bucket": per_seed_expected,
                "episode_source_files": archive["files_with_episodes"],
                "per_bucket_check_applicable": bucket_check_possible,
                "count_gap_kind": count_gap_kind,
                "duplicate_trajectory_note": duplicate_note,
                "count_conflicts": conflicts,
                "evaluation_scope": {
                    "target_xy": target_xy,
                    "target_xy_source": target_path if target_xy is not None else None,
                    "noise": noise
                    if noise is not None
                    else "unknown（manifest 未记录 reset_noise/perturbations）",
                    "noise_source": noise_path if noise is not None else None,
                    "denominator": denominator,
                    "swing_speed_ff_gain": first_value(manifests, "swing_speed_ff_gain"),
                    "release_speed_ff_gain": first_value(manifests, "release_speed_ff_gain"),
                    "residual_gating": first_value(manifests, "residual_gating"),
                    "residual_phase_window": first_value(manifests, "residual_phase_window"),
                    "num_envs": first_value(manifests, "num_envs"),
                },
                "role": role,
                "role_basis": basis,
                "has_decision_time_state": has_decision_time_state,
                "decision_time_evidence": decision_time_evidence,
                "declared_selector_feature_names": sorted(set(feature_names)),
                "decision_time_sources": decision_sources,
                "decision_time_fields": decision_fields,
                "has_per_step_residual_log": has_per_step_residual_log,
                "residual_log_fields": {
                    "per_step_commanded": commanded_step,
                    "per_step_delivered_or_tracking": delivered_step,
                    "episode_level_scalars": sorted(ep_fields),
                },
                "invalidation_notes": superseded_note,
            }
        )

    # run_id strings come from manifests and collide across sibling archives; make the
    # identifier unique per archival unit so no table row silently merges two units.
    id_totals: Dict[str, int] = {}
    for record in records:
        id_totals[record["run_id"]] = id_totals.get(record["run_id"], 0) + 1
    seen_ids: Dict[str, int] = {}
    for record in records:
        base = record["run_id"]
        record["run_id_is_non_unique_in_manifests"] = id_totals[base] > 1
        if record["run_id_is_non_unique_in_manifests"]:
            seen_ids[base] = seen_ids.get(base, 0) + 1
            record["run_id"] = f"{base}#{seen_ids[base]}"

    by_dir = {str(r["path_abs"]): r for r in records}
    episodes_by_dir = {
        str(r["path_abs"]): a["episode_records"] for r, a in zip(records, record_archives)
    }

    pc = "artifacts/drop_serve/ppo_center"
    pair_defs: List[Tuple[str, Optional[str], str, Optional[str]]] = [
        (
            f"{REPO_ROOT}/{pc}/evaluator_calibration/20261118-1910_EXP-20261118-009_formal/seed64101",
            "zero_a",
            f"{REPO_ROOT}/{pc}/paired_sensitivity/20261118-2307_EXP-20261118-009-R1_formal/seed64101",
            "zero_a",
        ),
        (
            f"{REPO_ROOT}/{pc}/evaluator_calibration/20261118-1910_EXP-20261118-009_formal/seed64101",
            "zero_a",
            f"{REPO_ROOT}/{pc}/evaluator_calibration/20261118-1910_EXP-20261118-009_formal/seed64101",
            "zero_b",
        ),
        (
            f"{REPO_ROOT}/{pc}/paired_sensitivity/20261118-2300_EXP-20261118-009-R1_determinism/seed64101",
            "zero_a",
            f"{REPO_ROOT}/{pc}/paired_sensitivity/20261118-2307_EXP-20261118-009-R1_formal/seed64101",
            "zero_a",
        ),
        (
            f"{REPO_ROOT}/{pc}/paired_sensitivity/20261118-2307_EXP-20261118-009-R1_formal/seed64101",
            "zero_a",
            f"{REPO_ROOT}/{pc}/paired_sensitivity/20261118-2307_EXP-20261118-009-R1_formal/seed64101",
            "zero_c",
        ),
        (
            f"{REPO_ROOT}/{pc}/timing_authority/20261118-1540_EXP-20261118-008_screen/seed64001",
            "zero_a",
            f"{REPO_ROOT}/{pc}/timing_authority/20261118-1540_EXP-20261118-008_screen/seed64001",
            "zero_b",
        ),
        (
            f"{REPO_ROOT}/{pc}/timing_authority/20261118-1540_EXP-20261118-008_screen/seed64001",
            "j2_m100__late_gate",
            f"{REPO_ROOT}/{pc}/timing_authority/20261118-1655_EXP-20261118-008_confirmation_seed64003/seed64003",
            "j2_m100__late_gate",
        ),
        (
            f"{REPO_ROOT}/{pc}/multiamplitude/20261116-1500_EXP-20261116-005_multiamplitude_final",
            "zero_a",
            f"{REPO_ROOT}/{pc}/multiamplitude/20261116-1500_EXP-20261116-005_multiamplitude_final",
            "zero_b",
        ),
        (
            f"{REPO_ROOT}/{pc}/authority_scan/20261116-1353_EXP-20261116-004_authority_final",
            "zero_a",
            f"{REPO_ROOT}/{pc}/authority_scan/20261116-1353_EXP-20261116-004_authority_final",
            "zero_b",
        ),
        (
            f"{REPO_ROOT}/{pc}/frozen_selector_validation/20261116-174517_EXP-20261116-006_independent_validation_r4/formal/61006/zero",
            None,
            f"{REPO_ROOT}/{pc}/frozen_selector_validation/20261116-174517_EXP-20261116-006_independent_validation_r4/formal/61006/selector",
            None,
        ),
        (
            f"{REPO_ROOT}/artifacts/drop_serve/revalidation/p6/robustness_3x80",
            "top1_seed0",
            f"{REPO_ROOT}/artifacts/drop_serve/revalidation/p6/robustness_3x80",
            "top2_seed0",
        ),
    ]
    sample_pairs: List[Dict[str, Any]] = []
    for left_dir, left_cond, right_dir, right_cond in pair_defs:
        left_rec = by_dir.get(left_dir)
        right_rec = by_dir.get(right_dir)
        entry: Dict[str, Any] = {
            "left": left_dir,
            "left_condition": left_cond,
            "right": right_dir,
            "right_condition": right_cond,
            "key_definition": (
                "sha256([release_position, release_velocity, release_time, landing_xy]) 全等视为重复"
            ),
        }
        if left_rec is None or right_rec is None:
            entry["status"] = "not_comparable_unit_not_indexed"
            sample_pairs.append(entry)
            continue
        l_buckets = list(left_rec["actual_episodes_by_bucket"])
        r_buckets = list(right_rec["actual_episodes_by_bucket"])
        l_key = left_cond or (l_buckets[0] if l_buckets else "")
        r_key = right_cond or (r_buckets[0] if r_buckets else "")
        l_recs = episodes_by_dir.get(left_dir, [])
        r_recs = episodes_by_dir.get(right_dir, [])
        left = bucket_records(l_recs, l_key) if l_key else [rec for _c, _i, rec in l_recs]
        right = bucket_records(r_recs, r_key) if r_key else [rec for _c, _i, rec in r_recs]
        entry.update(compare_buckets(left, right))
        entry.update(
            {
                "left_condition": l_key,
                "right_condition": r_key,
                "left_layer": left_rec["physics_layer"],
                "right_layer": right_rec["physics_layer"],
                "status": "compared",
            }
        )
        sample_pairs.append(entry)

    role_counts: Dict[str, int] = {}
    layer_counts: Dict[str, int] = {}
    for record in records:
        role_counts[record["role"]] = role_counts.get(record["role"], 0) + 1
        layer_counts[record["physics_layer"]] = layer_counts.get(record["physics_layer"], 0) + 1

    runs = [r for r in records if r["entry_kind"] == "run"]
    summary = {
        "generated_at": now.isoformat(),
        "inventory_run_id": run_id,
        "generator": "scripts/mujoco_rl/build_current_physics_archive_inventory.py",
        "simulator_invocations": 0,
        "new_simulation_episodes": 0,
        "scan_roots": list(SCAN_ROOTS),
        "units_indexed": len(records),
        "run_units": len(runs),
        "asset_units": len(records) - len(runs),
        "directories_read": dirs_read,
        "files_read": files_read,
        "current_fingerprints": current_hashes,
        "role_counts": role_counts,
        "physics_layer_counts": layer_counts,
        "runs_by_role": {
            role: sorted(r["run_id"] for r in runs if r["role"] == role)
            for role in sorted({r["role"] for r in runs})
        },
        "runs_with_decision_time_state": sum(1 for r in runs if r["has_decision_time_state"]),
        "runs_with_per_step_commanded_residual_log": sum(
            1 for r in runs if r["has_per_step_residual_log"]
        ),
        "hard_evidence_run_units": sorted(
            r["run_id"] for r in runs if r["role"] == "hard_evidence_current_physics"
        ),
        "hash_drift_entries": sorted(r["run_id"] for r in records if r["hash_drift"]),
        "entries_with_missing_hashes": sorted(
            f"{r['run_id']} -> {'; '.join(r['hash_missing'])}" for r in records if r["hash_missing"]
        ),
        "count_conflict_entries": sorted(
            f"{r['run_id']} -> {'; '.join(r['count_conflicts'])}"
            for r in records
            if r["count_conflicts"]
        ),
        "duplicate_trajectory_entries": sorted(
            f"{r['run_id']} -> {r['duplicate_trajectory_note']}"
            for r in records
            if r["duplicate_trajectory_note"]
        ),
        "count_gap_kind_counts": _tally(
            r["count_gap_kind"] for r in records if r["count_gap_kind"]
        ),
        "decision_time_evidence_counts": _tally(
            r["decision_time_evidence"] for r in runs
        ),
        "residual_step_fields_seen": _tally(
            field
            for r in records
            for group in ("per_step_commanded", "per_step_delivered_or_tracking")
            for field in r["residual_log_fields"][group]
        ),
        "unknown_evaluation_scope_entries": sorted(
            r["run_id"]
            for r in records
            if str(r["evaluation_scope"]["denominator"]).startswith("unknown")
            or str(r["evaluation_scope"]["noise"]).startswith("unknown")
        ),
        "role_rules": {
            "hard_evidence_current_physics": (
                "四项物理指纹 recorded==recomputed（hash_drift=false）、formal/validation/confirm 口径、"
                "含原始逐 episode 记录、声明数与实际记录数一致、未被合同判读废止"
            ),
            "diagnostic_only": (
                "0-episode 派生视图/离线工具输出/审计快照/输入资产，或数据被合同判读为不沿用，"
                "或物理层无法确定（AGENTS.md §3 等级 3、§7）"
            ),
            "invalidated_by_physics_change": (
                "drop_serve.py / drop_serve_cfg.py 与当前磁盘字节不同，且无覆盖本 run 全部条件的"
                "位级等价性声明（AGENTS.md §6 + 路线图 §4.2『跨层不得混判』）"
            ),
            "screen_or_search_only": (
                "smoke / screen / 协议自检 / 位级确定性自检 / 开发 seed 数据，与正式验证分开（AGENTS.md §5）"
            ),
        },
        "uniqueness_sampling": {
            "method": (
                "抽样比对，非全量：仅在下列代表桶上按 release 三量 + landing_xy 全等计数；"
                "抽样规模见 pairs 中逐对 left_records/right_records"
            ),
            "pairs": sample_pairs,
        },
        "known_untested": [
            "artifacts/drop_serve/ppo_stage0、ppo_stage12、eval、p7、p8、scripted、showcase 不在 WP0-C 扫描范围内，未定层",
            "revalidation/p5 只有 .log 无 JSON 归档，未索引为单元",
            "logs/ 下 PPO checkpoint 本体（stage4_noise_floor 引用的 best.pt）未做 hash 绑定",
            "全量逐 episode 位级比对未执行：仅 10 对代表桶抽样",
            "manifest 记录的 hash 与磁盘当前文件的一致性等价性由本工具核对；"
            "历史层之间『仅改日志命名』一类声明来自合同文档，本工具未独立反证（无旧版本文件副本）",
        ],
    }
    return {"summary": summary, "records": records}


def render_markdown(payload: Mapping[str, Any], out_md: Path) -> None:
    summary = payload["summary"]
    records: Sequence[Mapping[str, Any]] = payload["records"]
    runs = [r for r in records if r["entry_kind"] != "asset"]
    assets = [r for r in records if r["entry_kind"] == "asset"]

    def cell(value: Any, width: int = 26) -> str:
        if value is None:
            return "null"
        if isinstance(value, bool):
            return "true" if value else "false"
        text = str(value).replace("|", "\\|").replace("\n", " ")
        return (text[: width - 1] + "…") if len(text) > width else text

    lines: List[str] = []
    lines.append("# 当前物理归档 hash / 角色表（WP0-C）")
    lines.append("")
    lines.append(f"- 生成时间：{summary['generated_at']}")
    lines.append(
        "- 生成脚本：`scripts/mujoco_rl/build_current_physics_archive_inventory.py`（只读输入）"
    )
    lines.append(f"- inventory run_id：`{summary['inventory_run_id']}`")
    lines.append(
        f"- 新仿真 episode：**{summary['new_simulation_episodes']}**；索引归档单元 "
        f"{summary['units_indexed']} 个，读取目录 {summary['directories_read']} 个 / 文件 "
        f"{summary['files_read']} 个"
    )
    lines.append("")
    lines.append("## 0. 当前磁盘物理指纹（本次现场重算）")
    lines.append("")
    lines.append("| 组件 | 路径 | 当前 SHA256 |")
    lines.append("|---|---|---|")
    for key in (
        "scene_physical_grasp",
        "scene_plain",
        "drop_serve_py",
        "drop_serve_cfg_py",
        "base_env_py",
        "reference_center",
    ):
        rel = CURRENT_INPUTS[key]
        digest = summary["current_fingerprints"].get(key)
        lines.append(f"| `{key}` | `{rel}` | `{digest}` |")
    lines.append("")
    lines.append("## 1. 物理哈希层分组（run 单元）")
    lines.append("")
    lines.append("| 层 | 单元数 | drop_serve.py(manifest) | drop_serve_cfg.py(manifest) | 场景 XML(manifest) | reference(manifest) |")
    lines.append("|---|---:|---|---|---|---|")
    layer_rows: Dict[str, List[Mapping[str, Any]]] = {}
    for record in runs:
        layer_rows.setdefault(str(record["physics_layer"]), []).append(record)
    for layer, group in sorted(layer_rows.items()):
        head = group[0]
        lines.append(
            f"| {layer} | {len(group)} | {cell(head['drop_serve_py_sha256_manifest'], 14)} | "
            f"{cell(head['drop_serve_cfg_py_sha256_manifest'], 14)} | "
            f"{cell(head['scene_xml_sha256_manifest'], 14)} | "
            f"{cell(head['reference_bank_sha256_manifest'], 14)} |"
        )
    lines.append("")
    lines.append("## 2. 主表（run / 散落结果 JSON）")
    lines.append("")
    lines.append(
        "| run_id | 目录 | contract | 合同状态 | 层 | seed | 条件数 | 声明 ep/条件 | 实际记录 | 唯一轨迹 | 计数冲突 | hash_drift | role | 决策态 | 逐步 commanded residual |"
    )
    lines.append("|---|---|---|---|---|---|---:|---:|---:|---:|---|---|---|---|---|")
    for record in sorted(runs, key=lambda x: (str(x["physics_layer"]), str(x["run_id"]))):
        lines.append(
            "| {rid} | {path} | {cid} | {cs} | {layer} | {seeds} | {nc} | {per} | {act} | {uniq} | {conf} | {drift} | {role} | {dts} | {res} |".format(
                rid=cell(record["run_id"], 44),
                path=cell(str(record["path"]).replace("artifacts/drop_serve/", "…/"), 38),
                cid=cell(record["contract_id"], 20),
                cs=cell(record["contract_status"], 12),
                layer=cell(record["physics_layer"], 15),
                seeds=cell(",".join(str(s) for s in record["seeds"]) or "null", 18),
                nc=record["condition_count"],
                per=cell(record["declared_episodes_per_condition"], 8),
                act=record["actual_episode_records"],
                uniq=record["actual_unique_trajectory_keys"],
                conf=cell("; ".join(record["count_conflicts"]) or "none", 30),
                drift=cell(record["hash_drift"], 7),
                role=cell(record["role"], 32),
                dts=cell(record["has_decision_time_state"], 7),
                res=cell(record["has_per_step_residual_log"], 7),
            )
        )
    lines.append("")
    lines.append("## 3. 输入资产与审计快照（非 run 证据）")
    lines.append("")
    lines.append("| 条目 | 当前 SHA256 | manifest 记录值 | hash_drift | role |")
    lines.append("|---|---|---|---|---|")
    for record in sorted(assets, key=lambda x: str(x["run_id"])):
        own = sha256_file(Path(str(record["path_abs"])))
        recorded = record["reference_bank_sha256_manifest"]
        lines.append(
            f"| {cell(record['run_id'], 92)} | `{str(own)[:16]}` | {cell(recorded, 14)} | "
            f"{record['hash_drift']} | {cell(record['role'], 30)} |"
        )
    lines.append("")

    def section(title: str, items: Iterable[str]) -> None:
        lines.append(title)
        lines.append("")
        materialised = list(items)
        if not materialised:
            lines.append("- （无）")
            lines.append("")
            return
        for item in materialised:
            lines.append(f"- {item}")
        lines.append("")

    section(
        "## 4. 可直接作硬证据（当前物理）",
        (f"`{r['run_id']}` — {cell(r['role_basis'], 300)}" for r in runs if r["role"] == "hard_evidence_current_physics"),
    )
    section(
        "## 5. 只作诊断",
        (
            f"`{r['run_id']}`（层 {r['physics_layer']}）— {cell(r['role_basis'], 300)}"
            for r in runs
            if r["role"] == "diagnostic_only"
        ),
    )
    section(
        "## 6. 已失效（物理层不一致）",
        (
            f"`{r['run_id']}`（层 {r['physics_layer']}）— {cell(r['role_basis'], 300)}"
            for r in runs
            if r["role"] == "invalidated_by_physics_change"
        ),
    )
    section(
        "## 7. 仅作 screen / 搜索数据",
        (
            f"`{r['run_id']}`（层 {r['physics_layer']}）— {cell(r['role_basis'], 300)}"
            for r in runs
            if r["role"] == "screen_or_search_only"
        ),
    )
    section(
        "## 8. 含决策时刻（确认离手后—首次拍球接触前）球/拍相对状态",
        (
            f"`{r['run_id']}` — 证据类型 {r['decision_time_evidence']}；来源桶 "
            f"{list(r['decision_time_sources'])} ；字段：{', '.join(r['decision_time_fields']) or 'unknown'}"
            for r in runs
            if r["has_decision_time_state"]
        ),
    )
    section(
        "## 8b. 仅有 feature-name 声明、无逐条决策时刻记录（不计入第 8 节）",
        (
            f"`{r['run_id']}` — 声明字段：{', '.join(r['declared_selector_feature_names'])[:240]}"
            for r in records
            if r["decision_time_evidence"] == "feature_name_declaration_only"
        ),
    )
    section(
        "## 9. 含逐 step commanded residual 日志",
        (
            "`{rid}` — commanded: {c}；同批 delivered/tracking: {d}；episode 级标量: {e}".format(
                rid=r["run_id"],
                c=", ".join(r["residual_log_fields"]["per_step_commanded"]) or "无",
                d=", ".join(r["residual_log_fields"]["per_step_delivered_or_tracking"]) or "无",
                e=", ".join(r["residual_log_fields"]["episode_level_scalars"]) or "无",
            )
            for r in runs
            if r["has_per_step_residual_log"]
        ),
    )

    lines.append("## 10. 冲突与 unknown 清单")
    lines.append("")
    lines.append("### 10.1 hash_drift（manifest 记录值 ≠ 现场重算值）")
    lines.append("")
    drift_entries = [r for r in records if r["hash_drift"]]
    if not drift_entries:
        lines.append("- （无）")
    for record in drift_entries:
        lines.append(f"- `{record['run_id']}`: " + "; ".join(record["hash_drift_items"]))
    lines.append("")
    lines.append("### 10.2 manifest 未记录指纹")
    lines.append("")
    missing_entries = [r for r in records if r["hash_missing"]]
    if not missing_entries:
        lines.append("- （无）")
    for record in missing_entries:
        lines.append(f"- `{record['run_id']}`: " + "; ".join(record["hash_missing"]))
    lines.append("")
    lines.append("### 10.3 声明数 vs 实际数")
    lines.append("")
    lines.append(
        "- 分类计数："
        + json.dumps(summary["count_gap_kind_counts"], ensure_ascii=False, sort_keys=True)
        + "（`no_episode_json_in_unit` = 单元内只有 manifest/metrics/run.log；"
        "`decision_records_only` = 只有 decision/gate 记录；"
        "`declared_in_parent_records_in_descendants` = 逐 episode JSON 在后代单元）"
    )
    conflict_entries = [r for r in records if r["count_conflicts"]]
    if not conflict_entries:
        lines.append("- （无）")
    for record in conflict_entries:
        lines.append(f"- `{record['run_id']}`: " + " || ".join(record["count_conflicts"]))
    lines.append("")
    lines.append("### 10.4 评测口径 unknown")
    lines.append("")
    unknown_entries = [
        r
        for r in records
        if str(r["evaluation_scope"]["denominator"]).startswith("unknown")
        or str(r["evaluation_scope"]["noise"]).startswith("unknown")
    ]
    if not unknown_entries:
        lines.append("- （无）")
    for record in unknown_entries:
        scope = record["evaluation_scope"]
        lines.append(
            f"- `{record['run_id']}`: denominator={cell(scope['denominator'], 70)}; "
            f"noise={cell(scope['noise'], 60)}; target={cell(scope['target_xy'], 22)}"
        )
    lines.append("")
    lines.append("## 11. 唯一性抽样（明确非全量）")
    lines.append("")
    sampling = summary["uniqueness_sampling"]
    lines.append(f"- 方法：{sampling['method']}")
    lines.append(
        "- 轨迹键：`sha256([release_position, release_velocity, release_time, landing_xy])` 全等视为重复"
    )
    lines.append("")
    lines.append("| 左桶 | 左条件 | 右桶 | 右条件 | 左 n | 右 n | 位级相同 key | 层对比 |")
    lines.append("|---|---|---|---|---:|---:|---:|---|")
    for pair in sampling["pairs"]:
        left = str(pair.get("left", "")).replace(str(REPO_ROOT) + "/", "")
        right = str(pair.get("right", "")).replace(str(REPO_ROOT) + "/", "")
        if pair.get("status") != "compared":
            lines.append(
                f"| {cell(left, 40)} | {cell(pair.get('left_condition'), 18)} | "
                f"{cell(right, 40)} | {cell(pair.get('right_condition'), 18)} | - | - | - | "
                f"{cell(pair.get('status'), 30)} |"
            )
            continue
        lines.append(
            f"| {cell(left, 40)} | {cell(pair.get('left_condition'), 18)} | "
            f"{cell(right, 40)} | {cell(pair.get('right_condition'), 18)} | "
            f"{pair['left_records']} | {pair['right_records']} | {pair['bitwise_identical_keys']} | "
            f"{pair['left_layer']}/{pair['right_layer']} |"
        )
    lines.append("")
    lines.append("## 12. 未测项 / 范围边界")
    lines.append("")
    for item in summary["known_untested"]:
        lines.append(f"- {item}")
    lines.append("")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / OUTPUT_DIR_REL),
        help="directory for the two new inventory files (default: %(default)s)",
    )
    parser.add_argument(
        "--run-id",
        default=datetime.now().strftime("%Y%m%d-%H%M_wp0c_archive_inventory"),
        help="inventory run_id recorded in the JSON summary",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow rewriting an existing inventory pair (default: refuse)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "current_physics_archive_inventory.json"
    md_path = output_dir / "current_physics_archive_inventory.md"
    if json_path.exists() and not args.overwrite:
        raise SystemExit(f"refusing to overwrite {json_path} (use --overwrite)")

    log_lines: List[str] = []
    log(f"WP0-C inventory build start run_id={args.run_id}", log_lines)
    payload = build(output_dir, args.run_id, log_lines)
    log(
        f"units={len(payload['records'])} roles={payload['summary']['role_counts']}",
        log_lines,
    )
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, sort_keys=True)
        fh.write("\n")
    render_markdown(payload, md_path)
    (output_dir / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"json: {json_path}")
    print(f"md:   {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
