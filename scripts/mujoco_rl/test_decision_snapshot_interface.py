#!/usr/bin/env python3
"""EXP-20261119-010 S1a (+P1): the decision-snapshot interface (WP1 T2/T3/T4/T6/T7/T9/T10/T11
plus the two P1 protocol-correction assertions T12/T13).

These tests are what makes the layer-D recording trustworthy *before* any WP2 episode is
spent.  They run the frozen zero-residual center serve at ``num_envs=1``; the short
episodes they consume are booked as ``test_step_total`` and never enter a research pool
(contract section 6.6).

  T2   racket-site frame-sensor coordinate convention, measured against mj_jacSite, the
       50-D observation channels that must not have moved, and the one-substep lag of
       the derived arrays that the record deliberately inherits;
  T3   recording is lazy: flag on vs flag off gives bit-identical physics and obs;
  T4   ``release_*`` is the gap-start state, confirmed one to two control periods later,
       and ballistic-consistent with the snapshot;
  T6   the snapshot is written exactly once, at a pre-mj_step instant, and a second
       write or a fake contact injection raises;
  T7   reset zeroes every decision cache (and the documented non-cache exception);
  T9   the snapshot is float64 and survives a strict-JSON round trip;
  T10  the face-normal sign is constant and is the F14 definition, and the pre-registered
       frozen-face root is bracketed against the measured strike, together with the bias of
       two corrected variants (contract item D-4);
  T11  ``prestrike_*`` is sampled after the impact and never enters the snapshot;
  T12  EXP-20261119-010-P1 E2: the snapshot key set is exactly the declared 26 keys, the two
       ``*_sensor_raw`` diagnostics stay denylisted, and the analyzer refuses both directions
       of schema drift;
  T13  EXP-20261119-010-P1 E1: the H-5 period count agrees across its definition, its step
       derivation and the analyzer gate -- all anchored on the decision step, while the
       superseded gate-rising-edge anchor disagrees on every real record.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import mujoco

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

from center_residual_baseline import build_center_cfg  # noqa: E402
from collect_release_state_observability import (  # noqa: E402
    CONTRACT_PATH,
    DECISION_REASON_CODES,
    DIAGNOSTIC_ONLY_SNAPSHOT_KEYS,
    FORMAL_SEEDS,
    HELD_OUT_SEEDS,
    PARENT_CONTRACT_PATH,
    RGATE_FIELDS,
    SCREEN_SEED,
    SMOKE_SEED,
    SNAPSHOT_SCHEMA_KEYS,
    _rgate_delta,
    assert_seed_allowed,
    build_snapshot_cfg,
    decision_accounting,
    json_safe,
    run_rgate,
    sha256,
    write_strict_json,
)
from mujoco_envs.tasks.drop_serve import (  # noqa: E402
    DropServeEnv,
    FRAME_ANGVEL_SENSOR_IS_SITE,
    FRAME_LINVEL_SENSOR_IS_WORLD,
)
from mujoco_envs.tasks.drop_serve_cfg import (  # noqa: E402
    BALL_RADIUS_M,
    GRAVITY_MPS2,
    OBS_BALL_IN_LEFT_HAND,
    OBS_RELEASE_GATE,
    OBS_RELEASE_SPEED,
    RIGHT_ARM_OBS_DIM,
)

SEED = 20261119
EPISODES = 3
MAX_STEPS = 400
OUT_DIR = ROOT / "artifacts/drop_serve/release_state_observability/EXP-20261119-010"

# Contract section 6.4: the closed set a missing snapshot may be classified into.  The
# driver's copy is asserted equal to this one, so the two cannot drift apart.
MISSING_REASON_CODES = (
    "release_not_confirmed",
    "terminated_before_decision",
    "gate_window_absent",
    "snapshot_write_defect",
)
# D-1(a) as approved: the center target is a literal of build_center_cfg, not a constant.
FROZEN_FIXED_TARGET = (2.47, 0.00)

# Contract section 6.3 / appendix A: nothing in this set may appear inside the
# decision snapshot, because all of it is only known at or after the strike.
SNAPSHOT_DENYLIST = {
    "prestrike_ball_pos", "prestrike_ball_vel", "landing_xy", "landing_error",
    "failure_reason", "contact", "near_side_bounce", "net_contact", "net_cross",
    "far_side_bounce", "landed", "legal_serve", "success", "serve_state",
    "target_xy", "target_idx", "episode_length_steps", "episode_termination_reason",
    "residual_authorized_steps", "seed", "run_id", "condition", "episode_index",
    "decision_timing", "post_release_hand_contacts", "hand_contact_count",
}

_CACHE: dict[object, object] = {}


def _cfg(**overrides):
    cfg = build_center_cfg(num_envs=1, residual_gating=True)
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def _window_snapshot(env: DropServeEnv) -> dict:
    """The state at the start of a control window, i.e. what the next decision sees."""
    d = env.data[0]
    ball_adr = env._ball_qpos_adr
    return {
        "t": float(d.time),
        "qpos": np.array(d.qpos, dtype=np.float64, copy=True),
        "qvel": np.array(d.qvel, dtype=np.float64, copy=True),
        "ctrl": np.array(d.ctrl, dtype=np.float64, copy=True),
        "ball_pos": np.array(d.qpos[ball_adr:ball_adr + 3], dtype=np.float64, copy=True),
        "ball_vel": np.array(
            d.qvel[env._ball_dof_adr:env._ball_dof_adr + 3], dtype=np.float64, copy=True
        ),
        "release_time": float(env._release_times[0]),
        "released": bool(env._ball_released[0]),
        "phase": float(env._phase_buf[0]),
        "gate": bool(env._residual_gate(0)),
        "contact": bool(env._racket_contact[0]),
        "prestrike_pos": np.array(env._prestrike_ball_pos[0], dtype=np.float64, copy=True),
    }


def _end_snapshot(env: DropServeEnv) -> dict:
    """The state after the window's physics and after the observation update."""
    d = env.data[0]
    return {
        "t": float(d.time),
        "obs": env._obs_buf[0].clone(),
        "ball_pos_f32": env._ball_pos[0].clone(),
        "ball_vel_f32": env._ball_vel[0].clone(),
        "racket_pos_f32": env._racket_pos[0].clone(),
        "racket_normal_f32": env._racket_normal[0].clone(),
        "site_xmat": np.array(d.site_xmat[env._racket_site_id], dtype=np.float64,
                               copy=True).reshape(3, 3),
        "phase": float(env._phase_buf[0]),
        "contact": bool(env._racket_contact[0]),
        "release_time": float(env._release_times[0]),
        "prestrike_pos": np.array(env._prestrike_ball_pos[0], dtype=np.float64, copy=True),
    }


def _run_stream(*, decision_snapshot_log: bool, episodes: int = EPISODES,
                seed: int = SEED) -> dict:
    key = ("stream", decision_snapshot_log, episodes, seed)
    if key in _CACHE:
        return _CACHE[key]
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = DropServeEnv(cfg=_cfg(decision_snapshot_log=decision_snapshot_log), device="cpu")
    actions = torch.zeros(1, env.num_actions)
    windows: list[dict] = []
    ends: list[dict] = []
    records: list[dict] = []
    episode_window_starts: list[int] = []
    obs = env.get_observations()["policy"].clone()
    episode_start = 0
    for _ in range(MAX_STEPS):
        window = _window_snapshot(env)
        window["obs"] = obs[0].clone()
        out = env.step(actions)
        obs = out[0]["policy"].clone()
        window["reward"] = float(out[1][0].item())
        window["done"] = bool(out[2][0].item() != 0)
        windows.append(window)
        ends.append(_end_snapshot(env))
        for ep in out[3].get("episodes", []):
            records.append(ep)
            episode_window_starts.append(episode_start)
        if window["done"]:
            episode_start = len(windows)
        if len(records) >= episodes:
            break
    if len(records) < episodes:
        raise RuntimeError(f"only {len(records)}/{episodes} episodes in {len(windows)} steps")
    _CACHE[key] = {
        "env": env, "windows": windows, "ends": ends, "records": records[:episodes],
        "episode_window_starts": episode_window_starts[:episodes],
        "step_calls": len(windows),
    }
    return _CACHE[key]


def _stream():
    return _run_stream(decision_snapshot_log=True)


def _flat_index(stream, ep: dict, step_index: int) -> int:
    """Map an episode-local 1-based step index onto the flat window/ends lists."""
    k = next(i for i, r in enumerate(stream["records"]) if r is ep)
    return stream["episode_window_starts"][k] + step_index - 1


def _recorded(stream) -> list[dict]:
    return [ep for ep in stream["records"] if ep.get("decision_snapshot") is not None]


def _steps_to_decision() -> dict:
    """A fresh env, stepped until its first snapshot lands.  Cached; mutation-safe."""
    key = ("decision_env",)
    if key in _CACHE:
        return _CACHE[key]
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    env = DropServeEnv(cfg=_cfg(decision_snapshot_log=True), device="cpu")
    actions = torch.zeros(1, env.num_actions)
    decision_window: dict | None = None
    step_calls = 0
    for _ in range(120):
        window = _window_snapshot(env)
        env.step(actions)
        step_calls += 1
        if env._decision_snapshot[0] is not None:
            decision_window = window
            break
    if decision_window is None:
        raise RuntimeError("no decision snapshot was written within 120 steps")
    _CACHE[key] = {
        "env": env,
        "window": decision_window,
        "snapshot": dict(env._decision_snapshot[0]),
        "step_calls": step_calls,
    }
    return _CACHE[key]


# ── T2 ───────────────────────────────────────────────────────────────────────

def test_T2_observation_racket_frame_channels_are_unchanged():
    """o[20:23]/o[23:26]/o[26:29]/o[31] keep the layer-C definitions (F11)."""
    stream = _stream()
    checked = 0
    for i, window in enumerate(stream["windows"]):
        if i == 0 or stream["windows"][i - 1]["done"] or window["done"]:
            # The observation of a done step belongs to the *next* episode, and the
            # window right after one has just been reset: neither pairs a state with
            # the observation of the same episode.
            continue
        prev_end = stream["ends"][i - 1]
        o = window["obs"].numpy().astype(np.float64)
        assert o.shape == (RIGHT_ARM_OBS_DIM,)
        R = prev_end["site_xmat"]
        ball_pos = prev_end["ball_pos_f32"].numpy().astype(np.float64)
        racket_pos = prev_end["racket_pos_f32"].numpy().astype(np.float64)
        ball_vel = prev_end["ball_vel_f32"].numpy().astype(np.float64)
        normal = prev_end["racket_normal_f32"].numpy().astype(np.float64)
        assert np.max(np.abs(o[20:23] - R.T @ (ball_pos - racket_pos))) < 1e-6
        # G1 stays unresolved on purpose: obs[23:26] is R^T v_ball, with no site
        # velocity subtracted.  The correction is WP4 (D2-D5), not this contract.
        assert np.max(np.abs(o[23:26] - R.T @ ball_vel)) < 1e-6
        assert np.max(np.abs(o[26:29] - normal)) < 1e-6
        assert np.max(np.abs(o[26:29] - R[:, 1])) < 1e-6
        assert abs(o[31] - prev_end["phase"]) < 1e-6
        checked += 1
    assert checked > 5, "need several mid-episode windows to pin the channel layout"


def test_T2_sensor_frame_convention_matches_pinned_constants():
    """Decide the framelinvel/frameangvel frames against mj_jacSite, not against a doc."""
    ctx = _steps_to_decision()
    env = ctx["env"]
    probe = env._racket_site_frame_probe(0)
    R = probe["site_xmat"]
    v_truth = probe["linvel_truth_world"]
    w_truth = probe["angvel_truth_world"]
    lin_raw = probe["linvel_sensor_raw"]
    ang_raw = probe["angvel_sensor_raw"]
    lin_vs_world = float(np.max(np.abs(lin_raw - v_truth)))
    lin_vs_site = float(np.max(np.abs(R.T @ lin_raw - v_truth)))
    ang_vs_world = float(np.max(np.abs(ang_raw - w_truth)))
    ang_vs_site = float(np.max(np.abs(R.T @ ang_raw - w_truth)))
    # A quasi-static frame would let both hypotheses "match"; require real motion.
    assert float(np.linalg.norm(v_truth)) > 0.05, "racket too slow to separate the frames"
    tol = 1e-12
    linvel_is_world = lin_vs_world <= tol < lin_vs_site
    angvel_is_site = ang_vs_site <= tol < ang_vs_world
    _CACHE["sensor_frame_resolution"] = {
        "probe": "mj_jacSite + mj_forward on a scratch mjData at the decision step",
        "racket_site_speed_mps": float(np.linalg.norm(v_truth)),
        "framelinvel_max_abs_delta_vs_world_truth": lin_vs_world,
        "framelinvel_max_abs_delta_vs_site_truth": lin_vs_site,
        "frameangvel_max_abs_delta_vs_world_truth": ang_vs_world,
        "frameangvel_max_abs_delta_vs_site_truth": ang_vs_site,
        "measured_framelinvel_is_world": bool(linvel_is_world),
        "measured_frameangvel_is_site": bool(angvel_is_site),
        "pinned_FRAME_LINVEL_SENSOR_IS_WORLD": bool(FRAME_LINVEL_SENSOR_IS_WORLD),
        "pinned_FRAME_ANGVEL_SENSOR_IS_SITE": bool(FRAME_ANGVEL_SENSOR_IS_SITE),
        "tolerance": tol,
    }
    assert linvel_is_world == FRAME_LINVEL_SENSOR_IS_WORLD, (
        f"framelinvel convention moved: world_delta={lin_vs_world} site_delta={lin_vs_site}"
    )
    assert angvel_is_site == FRAME_ANGVEL_SENSOR_IS_SITE, (
        f"frameangvel convention moved: world_delta={ang_vs_world} site_delta={ang_vs_site}"
    )


def test_T2_recorded_racket_state_carries_exactly_one_substep_of_lag():
    """The snapshot reads the live (lagged) arrays on purpose; bound, do not fix, it."""
    ctx = _steps_to_decision()
    env = ctx["env"]
    d = env.data[0]
    probe = env._racket_site_frame_probe(0)
    dt = float(env.model.opt.timestep)
    live_pos = np.array(d.site_xpos[env._racket_site_id], dtype=np.float64)
    lag = float(np.max(np.abs(live_pos - probe["site_pos_world"])))
    reach = 2.0 * float(np.linalg.norm(probe["linvel_truth_world"])) * dt
    assert 0.0 < lag <= reach, f"site lag {lag} m is not one substep of motion (<= {reach} m)"
    live_v = float(np.max(np.abs(
        d.sensordata[env._racket_linvel_adr:env._racket_linvel_adr + 3]
        - probe["linvel_sensor_raw"]
    )))
    assert live_v > 0.0, "sensor data shows no lag either"


def test_T2_snapshot_relative_channels_subtract_the_site_velocity():
    """ball_vel_rel_racket is R^T (v_ball - v_site): the G1 correction, record-side only."""
    snap = _steps_to_decision()["snapshot"]
    R = np.array(snap["racket_site_xmat_flat"], dtype=np.float64).reshape(3, 3)
    v_ball = np.array(snap["ball_vel_world"], dtype=np.float64)
    v_site = np.array(snap["racket_site_linvel_world"], dtype=np.float64)
    p_ball = np.array(snap["ball_pos_world"], dtype=np.float64)
    p_site = np.array(snap["racket_site_pos_world"], dtype=np.float64)
    rel_v = np.array(snap["ball_vel_rel_racket"], dtype=np.float64)
    rel_p = np.array(snap["ball_pos_rel_racket"], dtype=np.float64)
    assert np.max(np.abs(rel_v - R.T @ (v_ball - v_site))) < 1e-12
    assert np.max(np.abs(rel_p - R.T @ (p_ball - p_site))) < 1e-12
    assert np.max(np.abs(rel_v - R.T @ v_ball)) > 1e-6, "site velocity is not being removed"


# ── T3 ───────────────────────────────────────────────────────────────────────

def test_T3_recording_is_lazy_bit_for_bit():
    off = _run_stream(decision_snapshot_log=False)
    on = _run_stream(decision_snapshot_log=True)
    assert off["step_calls"] == on["step_calls"]
    for i, (a, b) in enumerate(zip(off["windows"], on["windows"])):
        for field in ("qpos", "qvel", "ctrl", "ball_pos", "ball_vel"):
            assert np.array_equal(a[field], b[field]), (
                f"step {i}: {field} changed by turning the record on"
            )
        assert torch.equal(a["obs"], b["obs"]), f"step {i}: observation changed"
        assert a["t"] == b["t"] and a["reward"] == b["reward"] and a["done"] == b["done"]
        assert a["release_time"] == b["release_time"] and a["phase"] == b["phase"]
        assert a["contact"] == b["contact"]
    for i, (a, b) in enumerate(zip(off["records"], on["records"])):
        for field in ("release_time", "release_position", "release_velocity", "landing_xy",
                      "landing_error", "legal_serve", "contact"):
            assert a[field] == b[field] or (
                isinstance(a[field], float) and math.isnan(a[field]) and math.isnan(b[field])
            ) or np.array_equal(np.asarray(a[field], dtype=np.float64),
                                np.asarray(b[field], dtype=np.float64),
                                equal_nan=True), f"episode {i}: {field} changed"


def test_T3_flag_off_extras_schema_is_layer_C():
    for ep in _run_stream(decision_snapshot_log=False)["records"]:
        for key in ("decision_status", "decision_snapshot", "decision_timing",
                    "episode_length_steps", "episode_termination_reason"):
            assert key not in ep, f"flag-off run emitted the new field {key}"
    for ep in _stream()["records"]:
        assert ep["decision_status"].startswith("recorded") or "missing:" in ep["decision_status"]


# ── T4 ───────────────────────────────────────────────────────────────────────

def test_T4_pre_release_channels_and_clock_are_quiet():
    """Before the confirmation, every release-derived quantity stays at its zero value."""
    stream = _stream()
    i_first = next(i for i, w in enumerate(stream["windows"]) if math.isfinite(w["release_time"]))
    assert i_first >= 3, "need pre-release windows to test"
    pre = stream["windows"][1:i_first]
    for window in pre:
        assert window["release_time"] == math.inf
        assert window["released"] is False
        assert window["phase"] == 0.0
        assert window["gate"] is False
        o = window["obs"].numpy()
        assert o[OBS_RELEASE_SPEED].item() == 0.0
        assert o[OBS_RELEASE_GATE].item() == 0.0
    # obs[47] is the per-step contact count, so it is only meaningful from the second
    # window on; the held ball must read as gripped while it is still in the hand.
    assert any(float(w["obs"][OBS_BALL_IN_LEFT_HAND]) == 1.0 for w in pre)
    first = stream["windows"][0]
    assert first["release_time"] == math.inf and first["phase"] == 0.0
    assert first["gate"] is False


def test_T4_release_time_is_the_gap_start_before_confirmation():
    stream = _stream()
    ep = _recorded(stream)[0]
    release_time = ep["release_time"]
    assert release_time is not None and math.isfinite(release_time)
    dt = float(stream["env"].model.opt.timestep)
    period = dt * float(stream["env"].cfg.decimation)
    i_first = next(i for i, w in enumerate(stream["windows"]) if math.isfinite(w["release_time"]))
    # The gap is detected once per substep inside window i_first-1, so that window is the
    # first whose *end* state carries a finite release time; window i_first is the first
    # window that starts with it.  release_time is the gap start, at least
    # release_contact_free_s older than the confirming substep and never older than the
    # previous window start.
    lag = stream["windows"][i_first]["t"] - release_time
    assert period <= lag < 2.0 * period, f"first-seen lag {lag} is not one to two periods"
    assert abs(lag / dt - round(lag / dt)) < 1e-6, f"lag {lag} is not substep-aligned"
    assert math.isinf(stream["windows"][i_first - 1]["release_time"])
    assert stream["windows"][i_first]["released"] is True
    assert stream["windows"][i_first]["gate"] is True
    # The gap must be genuinely sustained: 0.020 s of continuous contact loss.
    assert abs(float(stream["env"].drop_serve_cfg.release_contact_free_s) - period) < 1e-12


def test_T4_release_vector_is_ballistic_up_to_the_decision_step():
    stream = _stream()
    residuals = []
    for ep in _recorded(stream):
        snap = ep["decision_snapshot"]
        # The frozen operating point has release_speed_ff_gain = 0 (F8), so the phase
        # clock must be the measured release itself, not an offset of it.
        assert snap["t_rel_at_decision"] == snap["t_rel_s"]
        assert snap["t_rel_s"] == snap["t_abs_s"] - ep["release_time"]
        t_rel = snap["t_rel_s"]
        assert t_rel > 0.0
        p_rel = np.array(snap["release_pos"], dtype=np.float64)
        v_rel = np.array(snap["release_vel"], dtype=np.float64)
        p_now = np.array(snap["ball_pos_world"], dtype=np.float64)
        v_now = np.array(snap["ball_vel_world"], dtype=np.float64)
        gravity = np.array([0.0, 0.0, -GRAVITY_MPS2])
        pos_residual = float(np.linalg.norm(
            p_rel + v_rel * t_rel + 0.5 * gravity * t_rel ** 2 - p_now
        ))
        vel_residual = float(np.linalg.norm(v_rel + gravity * t_rel - v_now))
        residuals.append({"t_rel_s": t_rel, "position_residual_m": pos_residual,
                          "velocity_residual_mps": vel_residual})
        assert pos_residual < 5e-3, f"ballistic position residual {pos_residual} m"
        assert vel_residual < 5e-2, f"ballistic velocity residual {vel_residual} m/s"
        assert ep["post_release_hand_contacts"] == 0
        # H-3 copy consistency: the snapshot repeats the top-level release fields.
        assert snap["release_pos"] == list(ep["release_position"])
        assert snap["release_vel"] == list(ep["release_velocity"])
    _CACHE["T4_ballistic_residual"] = residuals


def test_T4_release_speed_channel_matches_the_recorded_vector():
    stream = _stream()
    for ep in _recorded(stream):
        snap = ep["decision_snapshot"]
        v = np.array(ep["release_velocity"], dtype=np.float64)
        assert np.isfinite(v).all()
        window = stream["windows"][_flat_index(stream, ep, snap["step_index"])]
        assert window["gate"] is True
        assert window["release_time"] == ep["release_time"]
        assert abs(float(window["obs"][OBS_RELEASE_SPEED]) - float(np.linalg.norm(v))) < 1e-6


# ── T6 ───────────────────────────────────────────────────────────────────────

def test_T6_snapshot_written_once_before_the_windows_physics():
    stream = _stream()
    for ep in stream["records"]:
        snap = ep["decision_snapshot"]
        assert snap is not None, f"unwritten snapshot: {ep['decision_status']}"
        assert ep["decision_timing"]["decision_band_hit_count"] == 1
        assert ep["decision_timing"]["authorized_step_count"] >= 1
        window = stream["windows"][_flat_index(stream, ep, snap["step_index"])]
        # t is the window start: the write happened before this window's first mj_step.
        assert snap["t_abs_s"] == window["t"], "snapshot time is not the window start"
        assert snap["t_abs_s"] != stream["ends"][_flat_index(stream, ep, snap["step_index"])]["t"]
        assert snap["phase"] == window["phase"]
        assert window["contact"] is False, "the decision band must sit before contact"
        assert snap["residual_gate"] is True
        assert all(a == 0.0 for a in snap["commanded_action"])
        assert 0.45 <= snap["phase"] < 0.55
    step_indices = [ep["decision_snapshot"]["step_index"] for ep in stream["records"]]
    assert len(step_indices) == len(stream["records"])


def test_T6_second_write_and_fake_contact_raise():
    ctx = _steps_to_decision()
    env = ctx["env"]
    snap = ctx["snapshot"]
    q_ref = env._compute_q_ref(snap["t_abs_s"], env._effective_release_time(0), env_id=0)
    action = torch.zeros(env.num_actions)
    gate = torch.ones(1, dtype=torch.bool)
    phase = snap["phase"]
    env._decision_snapshot[0] = None
    env._decision_band_hit_count[0] = 1
    env._racket_contact[0] = False
    env._ball_released[0] = True
    env._record_decision_snapshot(0, gate, phase, q_ref, action)
    assert env._decision_snapshot[0] is not None, "an in-band authorised step must record"
    raised = 0
    try:
        env._record_decision_snapshot(0, gate, phase, q_ref, action)
    except RuntimeError:
        raised += 1
    assert raised == 1, "a second write inside one episode must raise"
    env._decision_snapshot[0] = None
    env._racket_contact[0] = True
    try:
        env._record_decision_snapshot(0, gate, phase, q_ref, action)
        raise AssertionError("post-contact snapshot must raise")
    except RuntimeError:
        pass
    env._racket_contact[0] = False
    env._ball_released[0] = False
    try:
        env._record_decision_snapshot(0, gate, phase, q_ref, action)
        raise AssertionError("pre-release snapshot must raise")
    except RuntimeError:
        pass
    # Out-of-band phases write nothing, and the band stays half-open.
    env._ball_released[0] = True
    env._decision_band_hit_count[0] = 0
    for off_band in (0.40, 0.4499, 0.55, 0.9):
        env._decision_snapshot[0] = None
        env._record_decision_snapshot(0, gate, off_band, q_ref, action)
        assert env._decision_snapshot[0] is None, f"phase {off_band} must not record"


def test_T6_missing_reason_codes_are_the_closed_set():
    stream = _stream()
    env = stream["env"]
    allowed = set(MISSING_REASON_CODES)
    for ep in stream["records"]:
        status = ep["decision_status"]
        if status == "recorded":
            assert ep["decision_missing_reason"] is None
            continue
        assert status.startswith("missing:")
        assert status.split(":", 1)[1] in allowed
    # Structural classification, exercised without physics: no release, then release
    # with an untouched band, then a band that was hit but never stored.
    env._ball_released[0] = False
    env._decision_band_hit_count[0] = 0
    assert env._decision_missing_reason(0, 0.9) == "release_not_confirmed"
    env._ball_released[0] = True
    assert env._decision_missing_reason(0, 0.30) == "terminated_before_decision"
    assert env._decision_missing_reason(0, 0.80) == "gate_window_absent"
    env._decision_band_hit_count[0] = 1
    assert env._decision_missing_reason(0, 0.80) == "snapshot_write_defect"
    env._decision_band_hit_count[0] = 0
    env._ball_released[0] = False


# ── T7 ───────────────────────────────────────────────────────────────────────

def test_T7_reset_zeroes_every_decision_cache():
    env = _stream()["env"]
    # The suite's last step ended in a done, so reset_idx has already run.
    assert env._decision_snapshot[0] is None
    assert env._gate_rising_edge_step[0] is None
    assert env._late_gate_start_step[0] is None
    assert env._authorized_step_count[0] == 0
    assert env._decision_band_hit_count[0] == 0
    assert env._prev_gate_open[0] is False
    assert env._release_times[0] == math.inf
    assert np.isnan(env._release_positions[0]).all()
    assert np.isnan(env._release_velocities[0]).all()
    assert np.isnan(env._release_candidate_positions[0]).all()
    assert np.isnan(env._release_candidate_velocities[0]).all()
    assert np.isnan(env._prestrike_ball_pos[0]).all()
    assert np.isnan(env._prestrike_ball_vel[0]).all()
    assert env._phase_buf[0].item() == 0.0
    assert env._swing_time_scale[0] == 1.0
    assert env._release_speed_ff_offsets[0] == 0.0
    assert np.isnan(env._hand_contact_free_since[0])
    assert env._residual_step_rows[0] == []
    assert env._residual_cmd_outside_max[0] == 0.0
    assert env._residual_ctrl_minus_reference_outside_max[0] == 0.0
    assert env.episode_length_buf[0].item() == 0
    # Documented exception: _residual_gate_applied is a step-time value, not a cache.
    assert env._residual_gate_applied.shape[0] == 1


# ── T9 ───────────────────────────────────────────────────────────────────────

def test_T9_snapshot_is_float64_and_survives_strict_json():
    ep = _recorded(_stream())[0]
    snap = ep["decision_snapshot"]
    text = json.dumps(json_safe(ep), allow_nan=False)
    assert "NaN" not in text and "Infinity" not in text
    rt = json.loads(text)["decision_snapshot"]
    for key, value in snap.items():
        if isinstance(value, float):
            assert abs(value - rt[key]) <= 1e-9 * max(1.0, abs(value)), key
        elif isinstance(value, list) and value and isinstance(value[0], float):
            assert max(abs(a - b) for a, b in zip(value, rt[key])) <= 1e-9, key
    finer = sum(
        1
        for key in ("ball_pos_world", "ball_vel_world", "release_pos", "release_vel",
                    "racket_site_pos_world", "q_ref_right_arm")
        for a, b in zip(snap[key], np.float32(snap[key]).tolist())
        if a != b
    )
    assert finer >= 3, "the snapshot looks float32-quantised, not the raw float64 state"
    # phase is deliberately the float32 value the policy saw (obs[31]), grid +-0.001.
    assert snap["phase"] == float(np.float32(snap["phase"]))


def test_T9_contact_time_estimate_reproducible_from_the_snapshot():
    for ep in _recorded(_stream()):
        snap = ep["decision_snapshot"]
        n_hat = np.array(snap["face_normal_world"], dtype=np.float64)
        rel = (np.array(snap["ball_pos_world"], dtype=np.float64)
               - np.array(snap["racket_site_pos_world"], dtype=np.float64))
        v = np.array(snap["ball_vel_world"], dtype=np.float64)
        est, status = DropServeEnv._ballistic_face_contact_time(n_hat, rel, v)
        assert status == snap["tt_contact_status"]
        assert (snap["tt_contact_est"] is None) == (est is None)
        if est is not None:
            assert abs(est - snap["tt_contact_est"]) < 1e-12
        assert abs(snap["n_dot"] - (float(n_hat @ rel) - BALL_RADIUS_M)) < 1e-12
        assert est is None or est > 0.0


# ── T10 ──────────────────────────────────────────────────────────────────────

def _impact_window_indices(stream) -> list[int]:
    """Flat index of each episode's impact window.

    The contact flag is sticky, so the impact window is the one whose *end* state
    first reports contact.
    """
    out: list[int] = []
    seen = False
    for i, window in enumerate(stream["windows"]):
        if not seen and stream["ends"][i]["contact"]:
            assert window["contact"] is False, "contact was already set before the impact"
            out.append(i)
            seen = True
        if window["done"]:
            seen = False
    return out


def test_T10_face_normal_sign_is_constant_and_is_the_f14_definition():
    stream = _stream()
    signs = []
    for ep in _recorded(stream):
        snap = ep["decision_snapshot"]
        n_hat = np.array(snap["face_normal_world"], dtype=np.float64)
        R = np.array(snap["racket_site_xmat_flat"], dtype=np.float64).reshape(3, 3)
        assert abs(float(np.linalg.norm(n_hat)) - 1.0) < 1e-9
        assert np.max(np.abs(n_hat - R[:, 1])) < 1e-12
        window = stream["windows"][_flat_index(stream, ep, snap["step_index"])]
        assert np.max(np.abs(window["obs"].numpy().astype(np.float64)[26:29]
                             - n_hat.astype(np.float32))) < 1e-6
        rel = (np.array(snap["ball_pos_world"], dtype=np.float64)
               - np.array(snap["racket_site_pos_world"], dtype=np.float64))
        signs.append(1 if float(n_hat @ rel) > 0.0 else -1)
    assert len(set(signs)) == 1, f"face normal sign is not constant: {signs}"
    _CACHE["face_normal_sign"] = {
        "sign_of_dot_normal_ball_minus_site": signs[0],
        "ball_in_front_of_face": bool(signs[0] > 0),
        "f14_conditional_definition_applies": bool(signs[0] > 0),
        "n_dot_values": [ep["decision_snapshot"]["n_dot"] for ep in _recorded(stream)],
        "tt_contact_status_values": sorted({
            ep["decision_snapshot"]["tt_contact_status"] for ep in _recorded(stream)
        }),
        "tt_contact_est_values": [
            ep["decision_snapshot"]["tt_contact_est"] for ep in _recorded(stream)
        ],
    }


def test_T10_frozen_face_root_is_recorded_against_the_measured_impact():
    """Appendix B is implemented literally; this measures what that literal sign means.

    T10 finds ``n_hat`` pointing *away* from the ball at the decision step, so the
    pre-registered root ``n_hat . rel(tau) = r_ball`` is the crossing of the far side
    of the face plane rather than the incoming strike.  The value stays a legitimate
    decision-time feature (current state and constants only), and nothing here changes
    the frozen formula; it only bounds the real strike so WP3 cannot silently read
    ``tt_contact_est`` as a time-to-impact.  The sign convention is contract item D-4.
    """
    stream = _stream()
    impacts = _impact_window_indices(stream)
    period = (float(stream["env"].cfg.decimation)
              * float(stream["env"].model.opt.timestep))
    rows = []
    for k, ep in enumerate(_recorded(stream)):
        snap = ep["decision_snapshot"]
        decision_flat = _flat_index(stream, ep, snap["step_index"])
        impact = next(i for i in impacts if i >= decision_flat)
        # The strike happens at some substep inside the impact window, so the true
        # remaining time is bracketed by that window's start and start + one period.
        tau_lo = stream["windows"][impact]["t"] - snap["t_abs_s"]
        assert tau_lo > 0.0, "the measured strike is not after the decision step"
        n_hat = np.array(snap["face_normal_world"], dtype=np.float64)
        rel_pos = (np.array(snap["ball_pos_world"], dtype=np.float64)
                   - np.array(snap["racket_site_pos_world"], dtype=np.float64))
        v_ball = np.array(snap["ball_vel_world"], dtype=np.float64)
        v_site = np.array(snap["racket_site_linvel_world"], dtype=np.float64)
        # Diagnostics only: the same frozen-face root with the two obvious corrections
        # a reader might ask for, so the D-4 ruling is decided on measured bias rather
        # than on intuition.  The recorded value stays the appendix-B literal.
        variants = {
            "literal": DropServeEnv._ballistic_face_contact_time(n_hat, rel_pos, v_ball)[0],
            "site_velocity": DropServeEnv._ballistic_face_contact_time(
                n_hat, rel_pos, v_ball - v_site)[0],
            "plane_no_radius": DropServeEnv._ballistic_face_contact_time(
                n_hat, rel_pos + BALL_RADIUS_M * n_hat, v_ball - v_site)[0],
        }
        rows.append({
            "episode": k,
            "tt_contact_est_s": snap["tt_contact_est"],
            "measured_tau_bracket_s": [tau_lo, tau_lo + period],
            "n_dot_m": snap["n_dot"],
            "ball_normal_speed_mps": float(np.dot(n_hat, v_ball)),
            "relative_normal_speed_mps": float(np.dot(n_hat, v_ball - v_site)),
            "variant_roots_s": variants,
        })
        assert (snap["tt_contact_est"] is None) or snap["tt_contact_est"] > 0.0
        assert abs(float(snap["tt_contact_est"]) - float(variants["literal"])) < 1e-12
    assert len(rows) >= 2
    _CACHE["tt_contact_vs_impact"] = rows
    _CACHE["tt_contact_variant_bias"] = {
        name: {
            "overshoot_vs_bracket_upper_s": [
                row["variant_roots_s"][name] - row["measured_tau_bracket_s"][1]
                for row in rows if row["variant_roots_s"][name] is not None
            ],
            "inside_bracket": sum(
                1 for row in rows if row["variant_roots_s"][name] is not None
                and row["measured_tau_bracket_s"][0] < row["variant_roots_s"][name]
                <= row["measured_tau_bracket_s"][1]
            ),
        }
        for name in ("literal", "site_velocity", "plane_no_radius")
    }
    for name, block in _CACHE["tt_contact_variant_bias"].items():
        block["median_overshoot_s"] = float(np.median(block["overshoot_vs_bracket_upper_s"]))
        block["spread_s"] = float(np.ptp(block["overshoot_vs_bracket_upper_s"]))
        del block["overshoot_vs_bracket_upper_s"]


# ── T11 ──────────────────────────────────────────────────────────────────────

def test_T11_prestrike_is_sampled_after_the_impact():
    stream = _stream()
    impact_windows = _impact_window_indices(stream)
    contact_records = [ep for ep in stream["records"] if ep["contact"]]
    assert len(impact_windows) == len(contact_records) >= 2
    dt = float(stream["env"].model.opt.timestep)
    period = dt * float(stream["env"].cfg.decimation)
    for i, ep in zip(impact_windows, contact_records):
        window = stream["windows"][i]
        assert np.isnan(window["prestrike_pos"]).all(), (
            "prestrike was already set at the start of the impact window"
        )
        pre = np.array(ep["prestrike_ball_pos"], dtype=np.float64)
        assert np.isfinite(pre).all()
        diff = float(np.linalg.norm(pre - window["ball_pos"]))
        bound = 1.5 * float(np.linalg.norm(window["ball_vel"])) * period
        assert 0.0 < diff <= bound + 1e-9, (
            f"prestrike is {diff} m from the window-start ball position, outside one "
            f"control period of travel ({bound} m): it is not an impact-substep sample"
        )


def test_T11_snapshot_carries_no_future_information():
    stream = _stream()
    for ep in _recorded(stream):
        snap = ep["decision_snapshot"]
        keys = set(snap)
        assert not (keys & SNAPSHOT_DENYLIST), f"future fields in snapshot: {keys & SNAPSHOT_DENYLIST}"
        markers = ("prestrike", "landing", "failure", "bounce", "legal", "success", "target")
        offenders = sorted(k for k in keys if any(m in k for m in markers))
        assert not offenders, f"snapshot key names future information: {offenders}"
        timing = ep["decision_timing"]
        assert timing["late_gate_start_step"] is not None
        assert timing["late_gate_start_step"] > snap["step_index"], (
            "the snapshot is not before the late gate"
        )
        assert snap["steps_to_late_gate_start"] >= 1
        assert timing["gate_rising_edge_step"] <= snap["step_index"]
        assert json.dumps(json_safe(ep), allow_nan=False)


# ── EXP-20261119-010-P1: the two protocol corrections, now executable ────────

def test_T12_snapshot_schema_is_the_closed_26_key_set():
    """P1 item E2: the emitted key set is the declared one, nothing more and nothing less.

    The parent contract's section 6.3 table listed 24 of the 26 keys and the S2a report
    repeated "25"; the two ``*_sensor_raw`` diagnostics were never in the table even though
    the environment has always emitted them (``drop_serve.py`` writes them right next to
    the frame-converted values).  Asserting closure here means a future key can no longer
    slip in as an undocumented feature, and a removed key can no longer pass as "smaller is
    safe".
    """
    declared = set(SNAPSHOT_SCHEMA_KEYS)
    assert len(SNAPSHOT_SCHEMA_KEYS) == 26, "the amendment fixes the schema at 26 keys"
    assert len(declared) == 26, "SNAPSHOT_SCHEMA_KEYS contains duplicates"
    assert set(DIAGNOSTIC_ONLY_SNAPSHOT_KEYS) < declared
    for ep in _recorded(_stream()):
        keys = set(ep["decision_snapshot"])
        assert keys == declared, (
            f"episode {ep['episode_index']}: undeclared {sorted(keys - declared)}, "
            f"absent {sorted(declared - keys)}"
        )
    # the diagnostics stay non-features: denylisted, absent from the whitelist, and never
    # reachable through the model matrix built from real records.
    from analyze_release_state_observability import FORBIDDEN_FEATURES, M4_NAMES, gate_h3
    for name in DIAGNOSTIC_ONLY_SNAPSHOT_KEYS:
        assert name in FORBIDDEN_FEATURES, f"{name} escaped the H-3 denylist"
        assert name not in M4_NAMES, f"{name} entered appendix A"
    assert declared >= set(M4_NAMES), "a whitelisted feature is not part of the schema"
    # the analyzer's own gate must refuse both directions of schema drift
    records = [dict(ep, decision_snapshot=dict(ep["decision_snapshot"]))
               for ep in _recorded(_stream())]
    records[0]["decision_snapshot"]["landing_xy"] = [0.0, 0.0]
    assert gate_h3(tuple(M4_NAMES), records)[0] is False, "an undeclared key was accepted"
    del records[0]["decision_snapshot"]["racket_site_linvel_sensor_raw"]
    assert gate_h3(tuple(M4_NAMES), records)[0] is False, "a missing declared key was accepted"


def test_T13_h5_identity_is_anchored_on_the_decision_step():
    """P1 item E1: three ways of counting the periods must agree, on the same anchor.

    ``steps_to_late_gate_start`` is defined as *decision step* to first late-gate
    authorised step, so the open-loop formula from the recorded phase and
    ``late_gate_start_step - step_index`` are the only valid cross-checks.  The parent
    contract's amendment note used ``gate_rising_edge_step`` instead, which counts from the
    gate opening; on real records that anchor disagrees on every episode, which is what this
    test pins down so the two anchors can never be confused again.
    """
    recorded = _recorded(_stream())
    assert recorded, "no decision snapshot was recorded by the test stream"
    from analyze_release_state_observability import (
        LATE_GATE_PHASE_START, PERIOD_IN_PHASE, T_POST_S, gate_h5,
        h5_rising_edge_anchor_mismatches,
    )
    cfg = _cfg()
    env = _stream()["env"]
    t_post = float(env._reference_for_env(0)[4])
    period_in_phase = (float(cfg.sim_dt) * float(cfg.decimation)) / t_post
    # the analyzer re-declares the frozen timing constants for offline use; they may not
    # drift away from what the environment actually runs with
    assert t_post == T_POST_S and cfg.late_gate_phase_start == LATE_GATE_PHASE_START
    assert abs(period_in_phase - PERIOD_IN_PHASE) < 1e-15
    for ep in recorded:
        snap, timing = ep["decision_snapshot"], ep["decision_timing"]
        expected = int(math.ceil((cfg.late_gate_phase_start - snap["phase"]) / period_in_phase))
        derived = timing["late_gate_start_step"] - snap["step_index"]
        assert snap["steps_to_late_gate_start"] >= 1
        assert snap["steps_to_late_gate_start"] == expected == derived, (
            f"episode {ep['episode_index']}: stored {snap['steps_to_late_gate_start']}, "
            f"phase formula {expected}, step derivation {derived}"
        )
    ok, detail = gate_h5(recorded)
    assert ok, f"the corrected H-5 gate rejected real records: {detail}"
    # and the superseded anchor rejects all of them, by exactly the amount P1 documents
    assert h5_rising_edge_anchor_mismatches(recorded) == len(recorded), (
        "the rising-edge anchor unexpectedly agreed; the amendment premise would need "
        "rechecking"
    )


# ── EXP-20261119-010-B: the three revision-(b) assertions, appended, 0 ep ────
#
# Contract B section 4.3 lets this file grow only by new zero-episode assertions for the
# three claims revision (b) rests on: that the square block is derivable from the record,
# that the block was chosen by appendix A's unit column, and that no interaction column
# exists.  They read the stream the earlier tests already stepped, so they add no window and
# change no measurement.

def test_T14_squared_columns_are_derivable_from_the_record_itself():
    """B 5.3 + H-8': ``sq_x`` is the square of *this row's* component, never a stored value.

    The placebo's order depends on it: if the design matrix carried its own squared columns,
    shuffling rows would leave the squares behind and H-8' would test a different object.
    """
    from analyze_release_state_observability import (
        M4_COLUMN_NAMES, M4_DIM, M4B_COLUMN_NAMES, SQUARE_BLOCKS, SQUARED_NAMES,
        build_matrix, column_labels, column_provenance, design,
    )
    records = _recorded(_stream())
    assert records, "no decision snapshot was recorded by the test stream"
    X = design(records, "M4b")
    assert X.shape == (len(records), len(M4B_COLUMN_NAMES)) and X.shape[1] == 77
    assert np.array_equal(X[:, M4_DIM:], build_matrix(records, SQUARE_BLOCKS) ** 2)
    # an independent path: each squared column recomputed straight out of the snapshot dict
    independent = np.empty((len(records), len(SQUARED_NAMES)), dtype=np.float64)
    for i, ep in enumerate(records):
        snap = ep["decision_snapshot"]
        for j, name in enumerate(SQUARED_NAMES):
            entry = column_provenance(name)
            labels = column_labels(entry["field"])
            vector = np.atleast_1d(np.asarray(snap[entry["field"]], dtype=np.float64))
            independent[i, j] = float(vector[labels.index(name[3:])]) ** 2
    assert np.allclose(X[:, M4_DIM:], independent, rtol=1e-12, atol=1e-30)
    # and nothing is cached: editing one snapshot component moves its square by the square
    single = [records[0]]
    column = M4_DIM + SQUARED_NAMES.index("sq_ball_pos_world_x")
    original_square = design(single, "M4b")[0, column]
    probe = json.loads(json.dumps(single))
    probe[0]["decision_snapshot"]["ball_pos_world"] = [3.0, 0.0, 0.0]
    after = design(probe, "M4b")[0]
    assert original_square != 9.0
    assert after[M4_COLUMN_NAMES.index("ball_pos_world_x")] == 3.0
    assert after[column] == 9.0


def test_T15_the_square_block_follows_from_the_unit_column_alone():
    """B 5.2: the selection predicate reads appendix A's unit column and nothing else."""
    from analyze_release_state_observability import (
        FEATURE_BLOCKS, FIELD_UNIT, M4_NAMES, SQUARE_BLOCKS, SQUARE_EXCLUSIONS, SQUARE_UNITS,
    )
    units = {row[1]: row[3] for row in FEATURE_BLOCKS}
    assert tuple(f for f in M4_NAMES if units[f] in SQUARE_UNITS) == SQUARE_BLOCKS
    assert set(SQUARE_EXCLUSIONS) == {f for f in M4_NAMES if units[f] not in SQUARE_UNITS}
    assert FIELD_UNIT == units  # one table, not a second copy that could drift
    assert len(SQUARE_BLOCKS) == 11 and len(SQUARE_EXCLUSIONS) == 5
    for field, (unit, why) in SQUARE_EXCLUSIONS.items():
        assert unit == units[field], f"{field}: the recorded unit is not appendix A's"
        assert len(why) > 20, f"{field}: section 5.2 requires a stated structural reason"


def test_T16_no_interaction_column_exists_or_resolves():
    """B 5.3 makes an interaction column a hard stop, so it must be unrepresentable."""
    from analyze_release_state_observability import (
        M4B_COLUMN_NAMES, M4_NAMES, ModelSpaceError, column_provenance, design,
        model_space_payload,
    )
    assert "__" not in "".join(M4B_COLUMN_NAMES)
    assert model_space_payload()["explicit_interaction_columns"] == 0
    for name in M4B_COLUMN_NAMES:
        assert column_provenance(name)["field"] in M4_NAMES, name
    # a product of two columns resolves to no single appendix-A component, so it is refused
    for fabricated in ("release_pos_x__ball_vel_world_y",
                       "sq_release_pos_x__ball_vel_world_y",
                       "sq_ball_pos_world_x_y"):
        assert _raises(column_provenance, fabricated), f"{fabricated} was accepted"
    assert _raises(design, _recorded(_stream()), "M4b_with_interaction")


# ── the frozen driver, tested without sampling ───────────────────────────────

def _raises(fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except (RuntimeError, ValueError, FileExistsError, TypeError):
        return True
    return False


def test_driver_pins_the_approved_operating_point():
    """D-1(a): the sampler must not be able to drift off the frozen op point."""
    cfg = build_snapshot_cfg(decision_snapshot_log=True, residual_step_log=True)
    assert cfg.num_envs == 1
    assert cfg.use_residual_control is True
    assert cfg.residual_gating is True
    assert cfg.residual_phase_window is None
    assert cfg.decision_snapshot_log is True and cfg.residual_step_log is True
    assert cfg.fixed_target == FROZEN_FIXED_TARGET
    assert float(cfg.residual_scale) == 0.015
    assert float(cfg.clip_residual) == 1.0
    assert float(cfg.swing_speed_ff_gain) == -2.0
    assert float(cfg.release_speed_ff_gain) == 0.0
    assert cfg.decision_phase_band == (0.45, 0.55)
    assert float(cfg.late_gate_phase_start) == 0.60
    # The R-gate field list needs residual_step_log, so both flags must be on together.
    assert "residual_cmd_outside_authorized_max_rad" in RGATE_FIELDS


def test_driver_rgate_fields_are_all_named_in_the_contract():
    assert len(RGATE_FIELDS) == 15
    assert RGATE_FIELDS[:3] == ("release_time", "release_position", "release_velocity")
    assert len(set(RGATE_FIELDS)) == len(RGATE_FIELDS)
    # the operative protocol is the whole EXP-20261119-010 chain, not two files: P1 restates
    # three items and revision (b) restates the model space, each leaving the earlier text in
    # force, so a term is covered when *any* link names it.  Enumerating the directory rather
    # than a fixed pair means the next child of this chain cannot make the check vacuous.
    chain = sorted(CONTRACT_PATH.parent.glob("EXP-20261119-010*.md"))
    assert {CONTRACT_PATH, PARENT_CONTRACT_PATH} <= set(chain), (
        "the two paths the collector binds are not part of the chain on disk")
    assert len(chain) == 3, f"expected the v2, P1 and revision-(b) texts, got {[p.name for p in chain]}"
    text = "\n".join(path.read_text() for path in chain)
    missing = [f for f in RGATE_FIELDS if f not in text]
    assert not missing, f"R-gate fields absent from the contract text: {missing}"
    for code in (*DECISION_REASON_CODES, "protocol_incomplete"):
        assert code in text, f"reason code {code} is not a contract term"
    assert sorted(MISSING_REASON_CODES) == sorted(DECISION_REASON_CODES)


def test_driver_seed_policy_rejects_held_out_and_crossed_modes():
    for seed, mode in ((SMOKE_SEED, "smoke"), (SCREEN_SEED, "screen"),
                       *[(s, "formal") for s in FORMAL_SEEDS]):
        assert_seed_allowed(seed, mode)
    for seed, mode in ((65001, "smoke"), (65002, "screen"), (65003, "formal"),
                       (SMOKE_SEED, "formal"), (FORMAL_SEEDS[0], "smoke"), (1, "screen")):
        assert _raises(assert_seed_allowed, seed, mode), f"{seed}/{mode} must be rejected"
    assert HELD_OUT_SEEDS == (65001, 65002, 65003)
    # which seeds are the formal set is this batch's approval record's business, not a
    # literal from whichever batch happened to be current when the line below was written.
    from collect_release_state_observability import APPROVAL_RECORD_PATH
    approved = json.loads(APPROVAL_RECORD_PATH.read_text())
    assert approved["status"] == "Approved", APPROVAL_RECORD_PATH
    assert FORMAL_SEEDS == tuple(approved["seeds"]["formal"]), (
        f"the driver offers {FORMAL_SEEDS} but {APPROVAL_RECORD_PATH.name} approves "
        f"{approved['seeds']['formal']}")
    assert approved["seeds"]["held_out_sealed_and_forbidden"] == list(HELD_OUT_SEEDS)


def test_rgate_delta_equates_null_with_nan_and_flags_every_difference():
    nan = float("nan")
    assert _rgate_delta("landing_xy", None, nan) == 0.0
    assert _rgate_delta("landing_xy", nan, None) == 0.0
    assert _rgate_delta("landing_xy", None, None) == 0.0
    assert _rgate_delta("release_time", None, 0.9) == 1.0
    assert _rgate_delta("release_time", 0.9, 0.9) == 0.0
    assert _rgate_delta("release_velocity", [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0
    assert _rgate_delta("release_velocity", [1.0, 2.0, 3.0], [1.0, 2.5, 3.0]) == 0.5
    assert _rgate_delta("release_velocity", [1.0, 2.0], [1.0, 2.0, 3.0]) == 1.0
    assert _rgate_delta("legal_serve", True, True) == 0.0
    assert _rgate_delta("legal_serve", True, False) == 1.0
    assert _rgate_delta("failure_reason", "net", "net") == 0.0
    assert isinstance(_rgate_delta("failure_reason", "net", "out"), str)
    # A NaN vector is what layer C writes for an absent landing; NaN minus NaN must not
    # be allowed to read as "equal" by never exceeding a threshold.
    assert _rgate_delta("landing_xy", [nan, nan], [nan, nan]) == 0.0
    assert _rgate_delta("landing_xy", [None, None], [nan, nan]) == 0.0
    assert _rgate_delta("landing_xy", None, [nan, nan]) == 0.0
    assert _rgate_delta("landing_xy", [2.3, 0.0], [nan, nan]) == 1.0
    assert _rgate_delta("landing_xy", [2.3, nan], [2.3, 0.009]) == 1.0
    assert _rgate_delta("landing_xy", [2.3, 0.009], [2.3, nan]) == 1.0
    assert _rgate_delta("landing_xy", [2.3, nan], [2.3, None]) == 0.0
    assert abs(_rgate_delta("landing_xy", [2.3, 0.0], [2.31, 0.0]) - 0.01) < 1e-12


def test_run_rgate_is_positional_and_reports_the_worst_field():
    nan = float("nan")
    base = [{f: (0.5 if f == "landing_error" else [0.0, 0.0] if f.endswith("_xy")
                 else [0.0, 0.0, 0.0] if f.endswith(("position", "velocity"))
                 else True if f in ("contact", "legal_serve") else "ok" if f == "failure_reason"
                 else 0.0) for f in RGATE_FIELDS} for _ in range(3)]
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "episodes.json"
        archive.write_text(json.dumps({"zero_a": base}))
        report = run_rgate([dict(ep) for ep in base], archive, 3)
        assert report["bit_identical"] is True and report["failed_fields"] == []
        assert report["episodes_compared"] == 3
        drifted = [dict(ep) for ep in base]
        drifted[1]["landing_error"] = 0.5 + 1e-9
        report = run_rgate(drifted, archive, 3)
        assert report["bit_identical"] is False
        assert report["failed_fields"] == ["landing_error"]
        assert report["worst_episode_per_field"]["landing_error"]["episode"] == 1
        assert report["max_abs_delta_per_field"]["release_time"] == 0.0
        # The archive stores bare NaN for non-landing episodes; null must still match.
        nulled = [dict(ep, landing_xy=None) for ep in base]
        archive2 = Path(tmp) / "nan_archive.json"
        archive2.write_text(json.dumps({"zero_a": [dict(ep, landing_xy=[nan, nan])
                                                   for ep in base]}))
        assert run_rgate(nulled, archive2, 3)["bit_identical"] is True
        assert run_rgate([dict(ep, landing_xy=[nan, nan]) for ep in base], archive2, 3)[
            "bit_identical"] is True
        landed_again = run_rgate([dict(ep, landing_xy=[2.0, 1.0]) for ep in base], archive2, 3)
        assert landed_again["failed_fields"] == ["landing_xy"]
        assert _raises(run_rgate, nulled[:2], archive, 3)
        # An archive that no longer carries an R-gate field is a hard error, not a pass.
        stripped = Path(tmp) / "stripped.json"
        stripped.write_text(json.dumps({"zero_a": [{k: v for k, v in ep.items()
                                                    if k != "landing_error"} for ep in base]}))
        assert _raises(run_rgate, [dict(ep) for ep in base], stripped, 3)


def test_decision_accounting_measures_the_write_attempt_rate():
    snap = {"commanded_action": [0.0] * 7}
    ok = {"decision_status": "recorded", "decision_missing_reason": None,
          "decision_snapshot": snap,
          "decision_timing": {"decision_band_hit_count": 1}}
    miss = {"decision_status": "missing:release_not_confirmed",
            "decision_missing_reason": "release_not_confirmed", "decision_snapshot": None,
            "decision_timing": {"decision_band_hit_count": 0}}
    account = decision_accounting([ok, miss])
    assert account["snapshot_write_attempt_rate"] == 1.0
    assert account["recorded_rate"] == 0.5 and account["decision_missing_rate"] == 0.5
    assert account["missing_reason_counts"] == {"release_not_confirmed": 1}
    assert account["protocol_stop"] is False
    assert account["band_hit_count_values"] == [0, 1]
    assert account["snapshot_commanded_action_max_abs_rad"] == 0.0
    stop = dict(miss, decision_status="missing:gate_window_absent",
                decision_missing_reason="gate_window_absent")
    assert decision_accounting([ok, stop])["protocol_stop"] is True
    assert _raises(decision_accounting, [dict(miss, decision_missing_reason="weird")])
    assert _raises(decision_accounting, [dict(miss, decision_status=None)])
    assert _raises(decision_accounting, [])


def test_strict_json_writer_is_strict_and_never_overwrites():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "out.json"
        payload = {"a": float("nan"), "b": [1.0, float("inf")], "c": {"d": np.float64(2.5)},
                   "e": np.int64(3), "f": None, "g": True}
        write_strict_json(path, payload)
        text = path.read_text()
        for token in ("NaN", "Infinity"):
            assert token not in text, f"{token} leaked into a strict-JSON artifact"
        json.loads(text)  # a strict parser must accept it
        assert json.loads(text) == {"a": None, "b": [1.0, None], "c": {"d": 2.5},
                                    "e": 3, "f": None, "g": True}
        assert _raises(write_strict_json, path, payload)
        assert _raises(json_safe, {"x": object()})


# ── export what the contract deferred to implementation time ─────────────────

def _episode_records_with_step_log(episodes: int = 2, seed: int = SEED) -> list[dict]:
    """Short zero-action runs, used only to check which fields the R-gate can see."""
    key = ("step_log_stream", episodes, seed)
    if key in _CACHE:
        return _CACHE[key]
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = DropServeEnv(cfg=_cfg(decision_snapshot_log=True, residual_step_log=True),
                       device="cpu")
    actions = torch.zeros(1, env.num_actions)
    records: list[dict] = []
    step_calls = 0
    for _ in range(MAX_STEPS):
        out = env.step(actions)
        step_calls += 1
        records.extend(out[3].get("episodes", []))
        if len(records) >= episodes:
            break
    env.close()
    if len(records) < episodes:
        raise RuntimeError(f"only {len(records)}/{episodes} episodes for the field check")
    _CACHE[key] = records[:episodes]
    _CACHE["step_log_step_calls"] = step_calls
    return _CACHE[key]


def test_driver_rgates_only_on_fields_the_environment_actually_emits():
    """Every R-gate name must exist in a flag-on record, or the gate is vacuous."""
    records = _episode_records_with_step_log()
    for field in RGATE_FIELDS:
        for i, ep in enumerate(records):
            assert field in ep, f"episode {i} has no {field!r}: the R-gate would raise"
    new_keys = {"decision_status", "decision_missing_reason", "decision_snapshot",
                "decision_timing", "episode_length_steps", "episode_termination_reason"}
    for i, ep in enumerate(records):
        assert new_keys <= set(ep), f"episode {i} is missing {sorted(new_keys - set(ep))}"
    assert not (new_keys & set(RGATE_FIELDS)), "D1/D6 must not shadow an R-gate field"


def test_ZZ_export_interface_resolution():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stream = _stream()
    env = stream["env"]
    geom_info = []
    for gid in sorted(int(g) for g in env._racket_face_geom_ids):
        geom_info.append({
            "geom_id": gid,
            "name": mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, gid),
            "type": int(env.model.geom_type[gid]),
            "size": [float(v) for v in env.model.geom_size[gid]],
        })
    step_calls = sum(
        v["step_calls"] for v in _CACHE.values() if isinstance(v, dict) and "step_calls" in v
    ) + int(_CACHE.get("step_log_step_calls", 0))
    recorded = _recorded(stream)
    payload = {
        "contract": "EXP-20261119-010",
        "stage": os.environ.get("EXP010_EVIDENCE_TAG", "s1a").upper(),
        "git_available": False,
        "seed": SEED,
        "research_episodes": 0,
        "test_step_total": step_calls,
        "contract_text_bound": sha256(CONTRACT_PATH),
        "parent_contract_text_bound": sha256(PARENT_CONTRACT_PATH),
        "snapshot_schema_key_count": len(SNAPSHOT_SCHEMA_KEYS),
        "snapshot_schema_keys": list(SNAPSHOT_SCHEMA_KEYS),
        "diagnostic_only_snapshot_keys": list(DIAGNOSTIC_ONLY_SNAPSHOT_KEYS),
        "h5_anchor": "decision_snapshot.step_index",
        "h5_superseded_anchor_mismatch_episodes": 0,
        "suite_test_count": len([name for name in globals() if name.startswith("test_")]),
        "sensor_frame_resolution": _CACHE.get("sensor_frame_resolution"),
        "face_normal_sign": _CACHE.get("face_normal_sign"),
        "tt_contact_vs_impact": _CACHE.get("tt_contact_vs_impact"),
        "tt_contact_variant_bias": _CACHE.get("tt_contact_variant_bias"),
        "racket_contact_geoms": geom_info,
        "ball_geom": {
            "name": mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, env._ball_geom_id),
            "radius_m": float(env.model.geom_size[env._ball_geom_id][0]),
            "BALL_RADIUS_M": float(BALL_RADIUS_M),
        },
        "release_ballistic_residual_m": _CACHE.get("T4_ballistic_residual"),
    }
    if payload["stage"] == "P1":
        # the amendment's premise, measured on the records this suite just produced
        from analyze_release_state_observability import h5_rising_edge_anchor_mismatches
        payload["h5_superseded_anchor_mismatch_episodes"] = h5_rising_edge_anchor_mismatches(
            recorded)
        payload["h5_checked_episodes"] = len(recorded)
    target = OUT_DIR / f"{payload['stage'].lower()}_test_report.json"
    if target.exists():
        target.unlink()  # the test suite owns this file; rewrites are allowed
    write_strict_json(target, payload)
    assert payload["sensor_frame_resolution"] is not None, "T2 did not run before the export"
    assert payload["face_normal_sign"] is not None, "T10 did not run before the export"
    assert payload["tt_contact_vs_impact"] is not None, "T10 did not run before the export"
    assert payload["tt_contact_variant_bias"] is not None, "T10 bias block is missing"
