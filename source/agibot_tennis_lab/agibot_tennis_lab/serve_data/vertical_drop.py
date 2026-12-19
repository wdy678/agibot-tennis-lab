"""Vertical drop reference data loader.

Loads 10 active finger joint commands at 50 Hz from the reference ZIP,
validates structure, and provides interpolation to arbitrary physics timesteps.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_DATA_DIR = Path("/data/wdy/Projects/agibot_tennis_lab/data/serve_reference/vertical_drop/extracted")

EXPECTED_COLUMNS_RAD = [
    "t_s",
    "L_thumb_roll_joint",
    "L_thumb_abad_joint",
    "L_thumb_mcp_joint",
    "L_index_abad_joint",
    "L_index_pip_joint",
    "L_middle_pip_joint",
    "L_ring_abad_joint",
    "L_ring_pip_joint",
    "L_pinky_abad_joint",
    "L_pinky_pip_joint",
]

JOINT_NAMES = EXPECTED_COLUMNS_RAD[1:]  # 10 active joints
NUM_JOINTS = len(JOINT_NAMES)
COMMAND_HZ = 50


@dataclass
class VerticalDropReference:
    """Loaded and validated vertical drop reference data."""

    times_s: np.ndarray  # (N,) command timestamps
    commands_rad: np.ndarray  # (N, 10) finger joint angles in radians
    results_summary: dict = field(default_factory=dict)
    comparison: dict = field(default_factory=dict)
    ball_trajectory: np.ndarray | None = None  # (M, 11) if loaded
    ball_times_s: np.ndarray | None = None  # (M,) if loaded

    @property
    def num_frames(self) -> int:
        return len(self.times_s)

    @property
    def duration_s(self) -> float:
        return float(self.times_s[-1] - self.times_s[0])

    @property
    def actual_hz(self) -> float:
        if len(self.times_s) < 2:
            return 0.0
        dt = np.diff(self.times_s)
        return 1.0 / float(np.mean(dt))

    def get_command_at(self, t_s: float) -> np.ndarray:
        """Interpolate finger commands at arbitrary time using zero-order hold."""
        idx = np.searchsorted(self.times_s, t_s, side="right") - 1
        idx = max(0, min(idx, self.num_frames - 1))
        return self.commands_rad[idx].copy()

    def get_command_linear_interp(self, t_s: float) -> np.ndarray:
        """Linear interpolation of finger commands at arbitrary time."""
        result = np.zeros(NUM_JOINTS, dtype=np.float64)
        for j in range(NUM_JOINTS):
            result[j] = np.interp(t_s, self.times_s, self.commands_rad[:, j])
        return result

    def get_release_config(self) -> dict:
        """Extract the optimized release configuration from results_summary."""
        comp = self.comparison or self.results_summary.get("comparison", {})
        return comp.get("config", {})

    def get_optimized_metrics(self) -> dict:
        """Get optimized clip metrics."""
        return self.results_summary.get("clips", {}).get("vertical_finer", {})

    def get_perturbation_results(self) -> dict:
        """Get 12-trial perturbation comparison."""
        comp = self.comparison or self.results_summary.get("comparison", {})
        return comp.get("perturbations", {})


def _validate_rad_csv(header: str, data_lines: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Validate and parse the rad CSV file.

    Returns:
        times_s: (N,) timestamps
        commands_rad: (N, 10) joint angles
    """
    columns = header.strip().split(",")
    if columns != EXPECTED_COLUMNS_RAD:
        raise ValueError(
            f"Column mismatch.\nExpected: {EXPECTED_COLUMNS_RAD}\nGot: {columns}"
        )

    n_frames = len(data_lines)
    times_s = np.zeros(n_frames, dtype=np.float64)
    commands_rad = np.zeros((n_frames, NUM_JOINTS), dtype=np.float64)

    for i, line in enumerate(data_lines):
        vals = line.strip().split(",")
        if len(vals) != len(columns):
            raise ValueError(f"Row {i}: expected {len(columns)} values, got {len(vals)}")
        times_s[i] = float(vals[0])
        for j in range(NUM_JOINTS):
            commands_rad[i, j] = float(vals[j + 1])

    return times_s, commands_rad


def _validate_time_monotonicity(times_s: np.ndarray) -> None:
    """Check that timestamps are strictly monotonically increasing."""
    diffs = np.diff(times_s)
    if np.any(diffs <= 0):
        bad_idx = np.where(diffs <= 0)[0]
        raise ValueError(
            f"Time not monotonically increasing at indices {bad_idx.tolist()}: "
            f"t[{bad_idx[0]}]={times_s[bad_idx[0]]}, t[{bad_idx[0]+1}]={times_s[bad_idx[0]+1]}"
        )


def _validate_sampling_rate(times_s: np.ndarray, expected_hz: float, tol: float = 0.01) -> None:
    """Check that sampling rate matches expected value."""
    actual_hz = 1.0 / np.mean(np.diff(times_s))
    if abs(actual_hz - expected_hz) > tol * expected_hz:
        raise ValueError(
            f"Sampling rate mismatch: expected {expected_hz} Hz, got {actual_hz:.2f} Hz"
        )


def _validate_joint_ranges(commands_rad: np.ndarray) -> dict[str, list[float]]:
    """Check that joint values are within reasonable ranges. Returns range dict."""
    ranges = {}
    for j, name in enumerate(JOINT_NAMES):
        col = commands_rad[:, j]
        ranges[name] = [float(np.min(col)), float(np.max(col))]
        if np.any(np.abs(col) > 3.5):
            raise ValueError(f"Joint {name} has values outside [-3.5, 3.5] rad: min={col.min()}, max={col.max()}")
    return ranges


def load_vertical_drop_reference(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    load_ball_trajectory: bool = False,
) -> VerticalDropReference:
    """Load and validate the vertical drop reference data.

    Args:
        data_dir: Directory containing extracted reference files.
        load_ball_trajectory: If True, also load vertical_finer_ball.csv.

    Returns:
        VerticalDropReference with validated data.
    """
    data_dir = Path(data_dir)

    rad_csv = data_dir / "left_vertical_rad_50hz.csv"
    if not rad_csv.exists():
        raise FileNotFoundError(f"Rad CSV not found: {rad_csv}")

    with open(rad_csv) as f:
        lines = f.readlines()

    header = lines[0]
    data_lines = lines[1:]
    times_s, commands_rad = _validate_rad_csv(header, data_lines)
    _validate_time_monotonicity(times_s)
    _validate_sampling_rate(times_s, COMMAND_HZ)
    joint_ranges = _validate_joint_ranges(commands_rad)

    results_summary = {}
    results_path = data_dir / "results_summary.json"
    if results_path.exists():
        with open(results_path) as f:
            results_summary = json.load(f)

    comparison = {}
    comparison_path = data_dir / "comparison.json"
    if comparison_path.exists():
        with open(comparison_path) as f:
            comparison = json.load(f)

    ball_trajectory = None
    ball_times_s = None
    if load_ball_trajectory:
        ball_csv = data_dir / "vertical_finer_ball.csv"
        if ball_csv.exists():
            data = np.genfromtxt(ball_csv, delimiter=",", skip_header=1)
            ball_times_s = data[:, 0]
            ball_trajectory = data[:, 1:]

    ref = VerticalDropReference(
        times_s=times_s,
        commands_rad=commands_rad,
        results_summary=results_summary,
        comparison=comparison,
        ball_trajectory=ball_trajectory,
        ball_times_s=ball_times_s,
    )

    return ref, joint_ranges


def summarize_reference(ref: VerticalDropReference, joint_ranges: dict) -> str:
    """Generate human-readable summary of the reference data."""
    lines = [
        f"=== Vertical Drop Reference Summary ===",
        f"Frames: {ref.num_frames}",
        f"Duration: {ref.duration_s:.2f} s",
        f"Actual sampling rate: {ref.actual_hz:.2f} Hz (expected {COMMAND_HZ} Hz)",
        f"Joint ranges (rad):",
    ]
    for name, (lo, hi) in joint_ranges.items():
        lines.append(f"  {name:30s} [{lo:+.4f}, {hi:+.4f}]")

    config = ref.get_release_config()
    if config:
        lines.extend([
            f"",
            f"Release config (candidate {config.get('id', '?')}):",
            f"  Duration: {config.get('duration_s', '?')} s",
            f"  Delays: {config.get('delays_s', '?')}",
        ])

    metrics = ref.get_optimized_metrics()
    if metrics:
        lines.extend([
            f"",
            f"Optimized metrics (vertical_finer, dt=0.25ms):",
            f"  Detachment: {metrics.get('detachment_s', '?')} s",
            f"  Lateral speed at release: {metrics.get('lateral_speed_m_s', '?'):.4f} m/s",
            f"  Lateral error at 20cm: {metrics.get('lateral_error_20cm_mm', '?'):.3f} mm",
            f"  Hold max drift: {metrics.get('hold_max_drift_mm', '?'):.3f} mm",
            f"  Hand recontact: {metrics.get('hand_recontact_after_release', '?')}",
        ])

    perturb = ref.get_perturbation_results()
    if perturb:
        opt = perturb.get("optimized", {})
        lines.extend([
            f"",
            f"Perturbation robustness (12 trials):",
            f"  Mean error: {opt.get('error_mean_mm', '?'):.3f} mm",
            f"  Max error: {opt.get('error_max_mm', '?'):.3f} mm",
            f"  Hold successes: {opt.get('hold_successes', '?')}/{opt.get('trials', '?')}",
            f"  Recontacts: {opt.get('recontacts', '?')}",
        ])

    return "\n".join(lines)
