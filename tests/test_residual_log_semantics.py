"""EXP-20261118-009 instrument change: the residual log must state what it measures.

EXP-008 proved that ``delivered_minus_window_start_reference_max_abs_rad`` moved even
when the policy commanded nothing, so it could not certify the absence of a leak, and
its name described a quantity the code never computed (it compares against the
*current* clamped step reference, not a window-start one).  These tests lock the
corrected semantics in place:

  1. the archived EXP-008 evidence still reads as it did -- zero command, non-zero
     control-path diagnostic -- which is the reason the field had to be redefined;
  2. the live log emits the descriptive names and no longer the misleading ones;
  3. the leak gate is the per-step *commanded* residual: exactly zero outside the
     authorized window, exactly the frozen budget inside it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/mujoco_rl"))

import pytest

from screen_center_residual_timing import RESIDUAL_SCALE, build_timing_cfg, constant_policy
from center_residual_baseline import evaluate_policy

RETIRED_STEP_KEY = "delivered_minus_window_start_reference_max_abs_rad"
RETIRED_EPISODE_KEY = "residual_delivered_outside_authorized_max_rad"
STEP_DIAGNOSTIC_KEY = "ctrl_minus_current_clamped_reference_max_abs_rad"
EPISODE_DIAGNOSTIC_KEY = "residual_ctrl_minus_reference_outside_authorized_max_rad"

ARCHIVE = (
    Path("artifacts/drop_serve/ppo_center/timing_authority")
    / "20261118-1540_EXP-20261118-008_screen/seed64001/episodes.partial.json"
)

EPISODES = 2
SEED = 64991
PROBE_JOINT = 2
PROBE_ACTION = -1.00  # the frozen EXP-008 positive control: -0.015 rad on joint 2
PROBE_RAD = abs(PROBE_ACTION) * RESIDUAL_SCALE


def _rollout(window: str, policy, episodes: int = EPISODES, seed: int = SEED):
    _, records = evaluate_policy(
        build_timing_cfg(window),
        episodes,
        policy=policy,
        max_steps=max(400, episodes * 200),
        seed=seed,
        return_episodes=True,
    )
    return records


def test_archived_evidence_shows_a_zero_command_with_a_moving_diagnostic():
    """Why the old field had to go: no leak, yet the recorded delta was non-zero."""
    if not ARCHIVE.exists():
        pytest.skip(f"EXP-008 archive missing: {ARCHIVE}")
    zero_a = json.loads(ARCHIVE.read_text())["zero_a"]
    assert len(zero_a) == 40
    for episode in zero_a:
        assert episode["residual_cmd_outside_authorized_max_rad"] == 0.0
        for row in episode["residual_authorized_steps"]:
            assert row["residual_cmd_max_abs_rad"] == 0.0
            assert row[RETIRED_STEP_KEY] == 0.0
    moving = [
        episode[RETIRED_EPISODE_KEY]
        for episode in zero_a
        if episode[RETIRED_EPISODE_KEY] > 0.0
    ]
    assert len(moving) >= 30, (
        "the retired diagnostic stopped moving on zero-residual episodes; either the "
        "archive changed or the control path did, and both invalidate this test"
    )


def test_log_uses_the_descriptive_names_and_drops_the_misleading_ones():
    records = _rollout("late_gate", constant_policy(PROBE_JOINT, PROBE_ACTION))
    for episode in records:
        assert EPISODE_DIAGNOSTIC_KEY in episode
        assert RETIRED_EPISODE_KEY not in episode
        assert episode["residual_authorized_steps"], "late window authorised nothing"
        for row in episode["residual_authorized_steps"]:
            assert STEP_DIAGNOSTIC_KEY in row
            assert RETIRED_STEP_KEY not in row


def test_zero_command_is_inert_on_authorized_steps_but_still_diagnosed():
    """Authorized steps reproduce the reference exactly; the leak gate reads command."""
    for episode in _rollout("late_gate", None):
        assert episode["residual_cmd_outside_authorized_max_rad"] == 0.0
        assert episode[EPISODE_DIAGNOSTIC_KEY] >= 0.0
        for row in episode["residual_authorized_steps"]:
            assert row["residual_cmd_max_abs_rad"] == 0.0
            assert row[STEP_DIAGNOSTIC_KEY] == 0.0


def test_commanded_residual_stays_exactly_zero_outside_the_authorized_window():
    for window in ("early_gate", "late_gate"):
        lo, hi = build_timing_cfg(window).residual_phase_window
        for episode in _rollout(window, constant_policy(PROBE_JOINT, PROBE_ACTION)):
            assert episode["residual_cmd_outside_authorized_max_rad"] == 0.0
            assert episode["residual_authorized_steps"], f"{window} authorised nothing"
            for row in episode["residual_authorized_steps"]:
                assert lo <= row["phase"] < hi
                assert row["residual_cmd_max_abs_rad"] == pytest.approx(
                    PROBE_RAD, abs=1e-8
                )
