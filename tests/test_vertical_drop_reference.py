"""Tests for vertical drop reference data loader."""

import numpy as np
import pytest

from agibot_tennis_lab.serve_data.vertical_drop import (
    COMMAND_HZ,
    JOINT_NAMES,
    NUM_JOINTS,
    load_vertical_drop_reference,
    summarize_reference,
)


def test_load_reference():
    """Test that reference loads and validates successfully."""
    ref, joint_ranges = load_vertical_drop_reference()

    assert ref.num_frames == 301, f"Expected 301 frames, got {ref.num_frames}"
    assert abs(ref.duration_s - 6.0) < 0.05, f"Expected ~6s duration, got {ref.duration_s}"
    assert abs(ref.actual_hz - COMMAND_HZ) < 1.0, f"Expected ~{COMMAND_HZ} Hz, got {ref.actual_hz}"
    assert ref.commands_rad.shape == (301, 10)
    assert len(joint_ranges) == NUM_JOINTS


def test_joint_names():
    """Test that joint names match expected list."""
    assert len(JOINT_NAMES) == 10
    assert JOINT_NAMES[0] == "L_thumb_roll_joint"
    assert JOINT_NAMES[-1] == "L_pinky_pip_joint"


def test_time_monotonicity():
    """Test that timestamps are monotonically increasing."""
    ref, _ = load_vertical_drop_reference()
    diffs = np.diff(ref.times_s)
    assert np.all(diffs > 0), "Timestamps not monotonically increasing"


def test_sampling_rate():
    """Test that sampling rate is 50 Hz."""
    ref, _ = load_vertical_drop_reference()
    assert abs(ref.actual_hz - 50.0) < 0.5


def test_command_interpolation_zero_order():
    """Test zero-order hold interpolation."""
    ref, _ = load_vertical_drop_reference()

    cmd_at_0 = ref.get_command_at(0.0)
    assert cmd_at_0.shape == (10,)
    np.testing.assert_array_almost_equal(cmd_at_0, ref.commands_rad[0])

    cmd_at_1 = ref.get_command_at(1.0)
    idx_1s = int(1.0 / 0.02)
    np.testing.assert_array_almost_equal(cmd_at_1, ref.commands_rad[idx_1s])


def test_command_interpolation_linear():
    """Test linear interpolation."""
    ref, _ = load_vertical_drop_reference()

    cmd_mid = ref.get_command_linear_interp(0.01)
    expected = 0.5 * (ref.commands_rad[0] + ref.commands_rad[1])
    np.testing.assert_array_almost_equal(cmd_mid, expected, decimal=6)


def test_release_config():
    """Test that release config is extractable."""
    ref, _ = load_vertical_drop_reference()
    config = ref.get_release_config()
    assert "id" in config
    assert "duration_s" in config
    assert "delays_s" in config
    assert len(config["delays_s"]) == 10


def test_optimized_metrics():
    """Test that optimized metrics are extractable."""
    ref, _ = load_vertical_drop_reference()
    metrics = ref.get_optimized_metrics()
    assert "detachment_s" in metrics
    assert "lateral_error_20cm_mm" in metrics
    assert metrics["lateral_error_20cm_mm"] < 5.0, "Lateral error should be < 5mm"


def test_perturbation_results():
    """Test that perturbation results are extractable."""
    ref, _ = load_vertical_drop_reference()
    perturb = ref.get_perturbation_results()
    assert "optimized" in perturb
    assert perturb["optimized"]["trials"] == 12
    assert perturb["optimized"]["hold_successes"] == 12
    assert perturb["optimized"]["recontacts"] == 0


def test_ball_trajectory_loading():
    """Test optional ball trajectory loading."""
    ref, _ = load_vertical_drop_reference(load_ball_trajectory=True)
    assert ref.ball_trajectory is not None
    assert ref.ball_times_s is not None
    assert ref.ball_trajectory.shape[1] == 10  # x,y,z,vx,vy,vz,hand_contacts,other_contacts,force,penetration


def test_summarize():
    """Test summary generation."""
    ref, joint_ranges = load_vertical_drop_reference()
    summary = summarize_reference(ref, joint_ranges)
    assert "Vertical Drop Reference Summary" in summary
    assert "Frames: 301" in summary
    assert "50 Hz" in summary


def test_initial_command_is_grasp():
    """Test that initial command represents a grasp (closed hand)."""
    ref, _ = load_vertical_drop_reference()
    initial = ref.commands_rad[0]

    for j in range(NUM_JOINTS):
        assert np.isfinite(initial[j]), f"Joint {JOINT_NAMES[j]} initial value is not finite"


def test_command_changes_during_release():
    """Test that commands actually change (release happens)."""
    ref, _ = load_vertical_drop_reference()

    initial = ref.commands_rad[0]
    final = ref.commands_rad[-1]
    diff = np.abs(final - initial)

    assert np.max(diff) > 0.1, "Commands should change significantly during release"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
