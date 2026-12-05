"""Acceptance policy owned by the decision domain."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from astrolabe.losses.base import LossEngine
    from astrolabe.stage_manager import StageState


@dataclass
class DecisionPolicy:
    use_metropolis_acceptance: bool = False
    initial_temperature: float | None = None

    @staticmethod
    def evaluate_stage_conditions(
        stage_state: StageState | None,
        score_context: dict[str, Any],
        loss_computer: LossEngine,
    ) -> tuple[bool, Any, bool]:
        """Evaluate acceptance and stopping expressions from the active typed state."""
        if stage_state is None:
            raise TypeError("Stage decisions require a resolved StageState.")
        early_stopping = stage_state.early_stopping
        acceptance_threshold = stage_state.acceptance_threshold
        acceptance_gate = stage_state.acceptance_gate
        early_stop = (
            bool(loss_computer.eval_condition(score_context, early_stopping))
            if early_stopping
            else False
        )
        soft_accepted = (
            loss_computer.weighted_score(score_context, acceptance_threshold)
            if acceptance_threshold
            else False
        )
        hard_gate_passed = (
            bool(loss_computer.eval_condition(score_context, acceptance_gate))
            if acceptance_gate
            else True
        )
        return early_stop, soft_accepted, hard_gate_passed

    @staticmethod
    def evaluate_prefix_early_stopping(
        stage_state: StageState | None,
        loss_computer: LossEngine,
        scores_detail: dict[str, Any],
        best_score_context: dict[str, Any],
    ) -> bool:
        """Evaluate prefix stopping only when enabled in the active StageState."""
        if stage_state is None or not stage_state.prefix_early_stopping:
            return False
        if loss_computer.prefix_early_stopping != stage_state.prefix_early_stopping:
            raise TypeError(
                "LossEngine prefix stopping expression is not synchronized "
                "with the active StageState."
            )
        return bool(
            loss_computer.is_prefix_early_stopping(
                scores_detail, best_score_context
            )
        )

    def temperature(self, step: int | float) -> float:
        """Return the configured Metropolis temperature for one decision step."""
        if not self.use_metropolis_acceptance:
            return 0.0
        initial_temperature = float(self.initial_temperature)
        if initial_temperature <= 0:
            return 0.0
        return float(
            initial_temperature
            * (np.exp(np.log(initial_temperature) / 100) ** step)
        )
