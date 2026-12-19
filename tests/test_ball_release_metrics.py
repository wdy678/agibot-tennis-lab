"""Regression checks for vertical-toss scoring; these never start Isaac Sim."""

import importlib.util
import math
import unittest
from pathlib import Path

import torch


_PATH = Path(__file__).resolve().parents[1] / "source/agibot_tennis_lab/agibot_tennis_lab/tasks/ball_release/metrics.py"
_SPEC = importlib.util.spec_from_file_location("release_metrics", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


class TossMetricsTests(unittest.TestCase):
    def simulate(self, kind):
        metrics = _MODULE.ReleaseMetrics(1, "cpu")
        origin = torch.tensor([[0.0, 0.0, 1.20]])
        metrics.reset(torch.tensor([0]), origin)
        release_time = _MODULE.HOLD_TIME_S
        launch_speed = math.sqrt(2.0 * _MODULE.GRAVITY * _MODULE.TARGET_RISE_M)
        if kind == "too_low":
            launch_speed = math.sqrt(2.0 * _MODULE.GRAVITY * 0.18)
        elif kind == "too_high":
            launch_speed = math.sqrt(2.0 * _MODULE.GRAVITY * 0.95)
        elif kind == "no_toss":
            launch_speed = 0.0

        for step in range(1, 150):
            time = step * 0.01
            age = max(0.0, time - release_time)
            pos = origin.clone()
            vel = torch.zeros_like(origin)
            force = torch.tensor([0.0265 if age == 0.0 else 0.0])

            if kind == "unsupported":
                force[:] = 0.0
            if kind == "early_drop":
                age = time
                force[:] = 0.0
                pos[:, 2] -= 0.5 * _MODULE.GRAVITY * age**2
                vel[:, 2] = -_MODULE.GRAVITY * age
            elif age > 0.0:
                pos[:, 2] += launch_speed * age - 0.5 * _MODULE.GRAVITY * age**2
                vel[:, 2] = launch_speed - _MODULE.GRAVITY * age
                if kind == "sideways":
                    pos[:, 0] += 0.35 * age
                    vel[:, 0] = 0.35
                if kind == "recontact" and 0.10 <= age <= 0.12:
                    force[:] = 0.02

            metrics.update(torch.tensor([time]), pos, vel, force)
            if metrics.failed[0] or metrics.success[0]:
                break
        return metrics

    def test_moderate_vertical_toss_succeeds(self):
        result = self.simulate("ideal")
        self.assertTrue(result.success[0])
        self.assertFalse(result.failed[0])
        self.assertGreater(result.max_rise[0], _MODULE.MIN_RISE_M)
        self.assertLess(result.max_rise[0], _MODULE.MAX_RISE_M)

    def test_invalid_trials_never_count_as_success(self):
        for kind in ("early_drop", "unsupported", "no_toss", "too_low", "too_high", "sideways", "recontact"):
            with self.subTest(kind=kind):
                result = self.simulate(kind)
                self.assertFalse(result.success[0])
                self.assertTrue(result.failed[0])

    def test_decided_trial_is_frozen_for_the_rest_of_the_episode(self):
        """The episode outlives the apex, so the falling ball must not rescore it."""
        metrics = _MODULE.ReleaseMetrics(1, "cpu")
        origin = torch.tensor([[0.0, 0.0, 1.20]])
        metrics.reset(torch.tensor([0]), origin)
        release_time = _MODULE.HOLD_TIME_S
        launch_speed = math.sqrt(2.0 * _MODULE.GRAVITY * _MODULE.TARGET_RISE_M)
        total_steps = round(
            (_MODULE.HOLD_TIME_S + _MODULE.TOSS_WINDOW_S + _MODULE.POST_TOSS_SETTLE_S) / 0.01
        )
        success_step = None
        rise_at_success = None
        drift_at_success = None

        for step in range(1, total_steps + 1):
            time = step * 0.01
            age = max(0.0, time - release_time)
            pos = origin.clone()
            vel = torch.zeros_like(origin)
            force = torch.tensor([0.0265 if age == 0.0 else 0.0])
            if age > 0.0:
                pos[:, 2] += launch_speed * age - 0.5 * _MODULE.GRAVITY * age**2
                vel[:, 2] = launch_speed - _MODULE.GRAVITY * age
            if metrics.success[0]:
                # After the apex the ball falls, lands, bounces sideways and
                # touches things again.  None of this may change the result.
                pos[:, 0] += 0.9 * (time - release_time)
                pos[:, 2] = torch.clamp(pos[:, 2], min=0.02)
                force[:] = 0.5

            metrics.update(torch.tensor([time]), pos, vel, force)

            if metrics.success[0] and success_step is None:
                success_step = step
                rise_at_success = metrics.max_rise[0].clone()
                drift_at_success = metrics.max_xy_drift[0].clone()
                self.assertTrue(metrics.just_success[0])
            elif success_step is not None:
                self.assertFalse(metrics.just_success[0])
                self.assertFalse(metrics.just_failed[0])

        self.assertIsNotNone(success_step)
        self.assertTrue(metrics.success[0])
        self.assertFalse(metrics.failed[0])
        self.assertEqual(metrics.max_rise[0], rise_at_success)
        self.assertEqual(metrics.max_xy_drift[0], drift_at_success)
        self.assertEqual(metrics.toss_reward[0], 0.0)

    def test_failure_is_reported_once(self):
        result = self.simulate("too_low")
        self.assertTrue(result.failed[0])
        self.assertTrue(result.just_failed[0])
        self.assertFalse(result.just_success[0])

    def test_partial_reset_preserves_other_environment(self):
        result = _MODULE.ReleaseMetrics(2, "cpu")
        result.failed[:] = True
        result.max_rise[:] = 0.4
        result.reset(torch.tensor([1]), torch.tensor([[0.1, 0.2, 1.0]]))
        self.assertTrue(result.failed[0])
        self.assertFalse(result.failed[1])
        self.assertEqual(result.max_rise[0], 0.4)
        self.assertEqual(result.max_rise[1], 0.0)


if __name__ == "__main__":
    unittest.main()
