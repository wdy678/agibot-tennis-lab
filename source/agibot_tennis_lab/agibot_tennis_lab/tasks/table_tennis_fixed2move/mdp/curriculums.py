from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.managers import CurriculumTermCfg, ManagerTermBase

from .commands import RacketTargetCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class FixedToMoveTargetYCurriculum(ManagerTermBase):
    """Expand bilateral move-only target-Y bounds after sustained strike success."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._command_name = cfg.params["command_name"]
        self._stages = tuple(tuple(float(value) for value in stage) for stage in cfg.params["target_y_stages"])
        self._fixed_target_sample_ratio = float(cfg.params["fixed_target_sample_ratio"])
        self._promotion_success_rates = tuple(float(value) for value in cfg.params["promotion_success_rates"])
        self._evaluation_interval_steps = int(cfg.params["evaluation_interval_steps"])
        self._min_move_exact_strike_count = float(cfg.params["min_move_exact_strike_count"])
        self._required_consecutive_passing_evaluations = int(cfg.params["required_consecutive_passing_evaluations"])
        self._validate_config()
        self._stage = -1
        self._last_evaluation_step = 0
        self._consecutive_passing_evaluations = 0
        self._apply_stage(env, 0)

    def _validate_config(self) -> None:
        if len(self._stages) < 2:
            raise ValueError("target_y_stages must contain at least two stages.")
        if len(self._promotion_success_rates) != len(self._stages) - 1:
            raise ValueError("promotion_success_rates must define one threshold per stage promotion.")
        if not 0.0 <= self._fixed_target_sample_ratio <= 1.0:
            raise ValueError("fixed_target_sample_ratio must lie in [0, 1].")
        if self._evaluation_interval_steps <= 0:
            raise ValueError("evaluation_interval_steps must be positive.")
        if self._min_move_exact_strike_count <= 0.0:
            raise ValueError("min_move_exact_strike_count must be positive.")
        if self._required_consecutive_passing_evaluations <= 0:
            raise ValueError("required_consecutive_passing_evaluations must be positive.")
        if any(rate < 0.0 or rate > 1.0 for rate in self._promotion_success_rates):
            raise ValueError("promotion_success_rates must lie in [0, 1].")
        for lower, upper in self._stages:
            if not (float("-inf") < lower < float("inf") and float("-inf") < upper < float("inf")) or lower >= upper:
                raise ValueError("Each target-Y stage must be finite and satisfy lower < upper.")
        for (lower, upper), (next_lower, next_upper) in zip(self._stages, self._stages[1:]):
            if next_lower > lower or next_upper < upper:
                raise ValueError("target-Y stages must expand monotonically outward.")

    def _apply_stage(self, env: ManagerBasedRLEnv, stage: int) -> None:
        command: RacketTargetCommand = env.command_manager.get_term(self._command_name)
        command.set_target_y_sampling_stage(stage, self._stages[stage], self._fixed_target_sample_ratio)
        self._stage = stage
        self._consecutive_passing_evaluations = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        command_name: str,
        target_y_stages: tuple[tuple[float, float], ...],
        fixed_target_sample_ratio: float,
        promotion_success_rates: tuple[float, ...],
        evaluation_interval_steps: int,
        min_move_exact_strike_count: float,
        required_consecutive_passing_evaluations: int,
    ) -> dict[str, float]:
        """Promote one target-Y stage after sustained move-only exact-strike success."""
        del env_ids, command_name, target_y_stages, fixed_target_sample_ratio
        del promotion_success_rates, evaluation_interval_steps, min_move_exact_strike_count
        del required_consecutive_passing_evaluations

        command: RacketTargetCommand = env.command_manager.get_term(self._command_name)
        stats = command.move_exact_strike_success_stats()
        step = env.common_step_counter
        due = step - self._last_evaluation_step >= self._evaluation_interval_steps
        ready = stats["effective_count"] >= self._min_move_exact_strike_count
        promoted = 0.0
        if due:
            self._last_evaluation_step = step
            if self._stage < len(self._stages) - 1:
                threshold = self._promotion_success_rates[self._stage]
                if ready and stats["composite_rate"] >= threshold:
                    self._consecutive_passing_evaluations += 1
                    if self._consecutive_passing_evaluations >= self._required_consecutive_passing_evaluations:
                        self._apply_stage(env, self._stage + 1)
                        promoted = 1.0
                else:
                    self._consecutive_passing_evaluations = 0

        lower, upper = self._stages[self._stage]
        threshold = self._promotion_success_rates[min(self._stage, len(self._promotion_success_rates) - 1)]
        return {
            "stage": float(self._stage),
            "target_y_min": lower,
            "target_y_max": upper,
            "fixed_target_sample_ratio": self._fixed_target_sample_ratio,
            "effective_move_exact_strike_count": stats["effective_count"],
            "move_exact_strike_success_rate": stats["composite_rate"],
            "lower_move_exact_strike_count": stats["lower_effective_count"],
            "lower_move_exact_strike_success_rate": stats["lower_composite_rate"],
            "upper_move_exact_strike_count": stats["upper_effective_count"],
            "upper_move_exact_strike_success_rate": stats["upper_composite_rate"],
            "promotion_threshold": threshold,
            "consecutive_passing_evaluations": float(self._consecutive_passing_evaluations),
            "promoted": promoted,
        }
