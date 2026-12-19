"""Unit tests for multi-amplitude protocol and grouped identification helpers."""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "scripts/mujoco_rl")

from eval_center_residual_multiamplitude import (
    CONDITIONS,
    _effect_features,
    _ridge_fit,
    grouped_folds,
    predictive_gain_passes,
)


def test_protocol_has_exact_pre_registered_conditions():
    assert len(CONDITIONS) == 18
    assert len({c["label"] for c in CONDITIONS}) == 18
    by_joint = {j: [c["action"] for c in CONDITIONS if c["joint_index"] == j] for j in range(3)}
    assert sorted(by_joint[0]) == [-1.0, -0.5, -0.25, 0.25, 0.5, 1.0]
    assert sorted(by_joint[1]) == [-0.5, -0.25, 0.25, 0.5, 1.0]
    assert sorted(by_joint[2]) == [-1.0, -0.5, -0.25, 0.25, 0.5]


def test_grouped_folds_cover_each_episode_once_without_leakage():
    folds = grouped_folds(40)
    seen = []
    for split in folds:
        assert not set(split["train"]) & set(split["test"])
        assert len(split["train"]) == 32
        assert len(split["test"]) == 8
        seen.extend(split["test"].tolist())
    assert sorted(seen) == list(range(40))


def test_effect_basis_is_zero_at_zero_action_and_ridge_recovers_curve():
    states = np.array([[0.0, 0, 0, 0, 0, 0, 0], [1.0, 0, 0, 0, 0, 0, 0]])
    mean, scale = np.zeros(7), np.ones(7)
    assert np.allclose(_effect_features(states, 0.0, mean, scale), 0.0)
    actions = [-1.0, -0.5, 0.5, 1.0]
    x = np.vstack([_effect_features(states, a, mean, scale) for a in actions])
    y = np.column_stack([2.0 * x[:, 0] + 0.5 * x[:, 1], -x[:, 0]])
    coef = _ridge_fit(x, y, alpha=1.0e-10)
    assert np.max(np.abs(x @ coef - y)) < 1.0e-8


def test_predictive_gate_accepts_exact_count_boundary_despite_float_roundoff():
    cv = {
        "delta_hit15_rate": 0.575 - 0.475,
        "delta_mean_error_m": -0.02,
        "selected_metrics": {"legal_serve_rate": 0.90, "net_contact_rate": 0.05},
    }
    assert cv["delta_hit15_rate"] < 0.10
    assert predictive_gain_passes(cv)
