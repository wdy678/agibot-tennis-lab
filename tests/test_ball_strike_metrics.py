import importlib.util
from pathlib import Path

import torch


_PATH = Path(__file__).resolve().parents[1] / "source/agibot_tennis_lab/agibot_tennis_lab/tasks/ball_strike/metrics.py"
_SPEC = importlib.util.spec_from_file_location("strike_metrics", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
StrikeMetrics = _MODULE.StrikeMetrics


def test_valid_forward_contact_and_target_crossing_succeeds():
    metrics = StrikeMetrics(1, "cpu")
    racket = torch.tensor([[0.40, 0.15, 1.25]])
    plane = torch.tensor([1.60])
    target = torch.tensor([[0.15, 1.10]])
    metrics.update(racket, torch.tensor([[3.0, 0.0, 0.2]]), racket, torch.ones(1), plane, target)
    metrics.update(torch.tensor([[1.60, 0.15, 1.10]]), torch.tensor([[3.0, 0.0, -0.3]]), racket, torch.zeros(1), plane, target)
    assert metrics.valid_contact.item()
    assert metrics.success.item()


def test_non_racket_contact_does_not_count():
    metrics = StrikeMetrics(1, "cpu")
    metrics.update(
        torch.tensor([[0.0, 0.0, 0.5]]),
        torch.tensor([[3.0, 0.0, 0.0]]),
        torch.tensor([[0.4, 0.2, 1.2]]),
        torch.ones(1),
        torch.tensor([1.6]),
        torch.tensor([[0.0, 1.0]]),
    )
    assert metrics.contact.item()
    assert not metrics.valid_contact.item()
    assert not metrics.success.item()


def test_crossing_outside_target_fails():
    metrics = StrikeMetrics(1, "cpu")
    racket = torch.tensor([[0.4, 0.1, 1.2]])
    plane = torch.tensor([1.6])
    target = torch.tensor([[0.1, 1.0]])
    metrics.update(racket, torch.tensor([[3.0, 0.0, 0.0]]), racket, torch.ones(1), plane, target)
    metrics.update(torch.tensor([[1.6, 0.5, 1.0]]), torch.tensor([[3.0, 0.0, 0.0]]), racket, torch.zeros(1), plane, target)
    assert metrics.crossed_plane.item()
    assert metrics.failed.item()
    assert not metrics.success.item()
