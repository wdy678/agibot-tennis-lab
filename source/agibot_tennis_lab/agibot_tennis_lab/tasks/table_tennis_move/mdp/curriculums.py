from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.managers import CurriculumTermCfg, ManagerTermBase

from .commands import RacketTargetCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class BaseTargetYCurriculum(ManagerTermBase):
    """Expand derived base-target Y bounds after sustained exact-strike success."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._command_name = cfg.params["command_name"]
        self._stages = tuple(tuple(float(value) for value in stage) for stage in cfg.params["base_target_y_stages"])
        self._promotion_success_rates = tuple(float(value) for value in cfg.params["promotion_success_rates"])
        self._evaluation_interval_steps = int(cfg.params["evaluation_interval_steps"])
        self._min_exact_strike_count = float(cfg.params["min_exact_strike_count"])
        self._validate_stages()
        self._stage = -1
        self._last_evaluation_step = 0
        self._apply_stage(env, 0)

    def _validate_stages(self) -> None:
        if len(self._stages) < 2:
            raise ValueError("base_target_y_stages must contain at least two stages.")
        if len(self._promotion_success_rates) != len(self._stages) - 1:
            raise ValueError("promotion_success_rates must define one threshold per stage promotion.")
        if self._evaluation_interval_steps <= 0:
            raise ValueError("evaluation_interval_steps must be positive.")
        if self._min_exact_strike_count <= 0.0:
            raise ValueError("min_exact_strike_count must be positive.")
        if any(rate < 0.0 or rate > 1.0 for rate in self._promotion_success_rates):
            raise ValueError("promotion_success_rates must lie in [0, 1].")

        for lower, upper in self._stages:
            if not (float("-inf") < lower < float("inf") and float("-inf") < upper < float("inf")) or lower > upper:
                raise ValueError("Each base_target_y stage must be finite and ordered.")
        for (lower, upper), (next_lower, next_upper) in zip(self._stages, self._stages[1:]):
            if next_lower > lower or next_upper < upper:
                raise ValueError("base_target_y stages must expand monotonically.")

    def _apply_stage(self, env: ManagerBasedRLEnv, stage: int) -> None:
        command: RacketTargetCommand = env.command_manager.get_term(self._command_name)
        command.set_base_target_y_range(self._stages[stage])
        self._stage = stage

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        command_name: str,
        base_target_y_stages: tuple[tuple[float, float], ...],
        promotion_success_rates: tuple[float, ...],
        evaluation_interval_steps: int,
        min_exact_strike_count: float,
    ) -> dict[str, float]:
        """Promote one stage when the exact-strike success gate is satisfied."""
        del env_ids, command_name, base_target_y_stages, promotion_success_rates
        del evaluation_interval_steps, min_exact_strike_count
        command: RacketTargetCommand = env.command_manager.get_term(self._command_name)
        stats = command.exact_strike_success_stats()
        step = env.common_step_counter
        due = step - self._last_evaluation_step >= self._evaluation_interval_steps
        ready = stats["effective_count"] >= self._min_exact_strike_count
        promoted = 0.0
        if due and ready:
            self._last_evaluation_step = step
            if self._stage < len(self._stages) - 1:
                threshold = self._promotion_success_rates[self._stage]
                if stats["composite_rate"] >= threshold:
                    self._apply_stage(env, self._stage + 1)
                    promoted = 1.0

        lower, upper = self._stages[self._stage]
        return {
            "stage": float(self._stage),
            "base_target_y_min": lower,
            "base_target_y_max": upper,
            "effective_exact_strike_count": stats["effective_count"],
            "exact_strike_success_rate": stats["composite_rate"],
            "promotion_threshold": self._promotion_success_rates[min(self._stage, len(self._promotion_success_rates) - 1)],
            "promoted": promoted,
        }
