"""Acceptance policy owned by the decision domain."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
import math
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from astrolabe.losses.base import LossEngine
    from astrolabe.stage_manager import StageState
    from astrolabe.decision_maker import DecisionAssessment


@dataclass(frozen=True)
class RejectionPenalty:
    """Task intent; window counts completed scored mutation decisions, not steps.

    The factor exp(-decay * n) belongs to complete proposals under one observed
    parent. It is not an objective adjustment or a new acceptance rule.
    """

    enabled: bool = False
    decay: float | None = None
    window: int | None = None

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("rejection_penalty.enabled must be a boolean")
        if self.decay is not None and (
            type(self.decay) not in (int, float)
            or not math.isfinite(self.decay) or self.decay <= 0
        ):
            raise ValueError("rejection_penalty.decay must be positive and finite")
        if self.window is not None and (type(self.window) is not int or self.window < 1):
            raise ValueError("rejection_penalty.window must be a positive integer decision count")
        if self.enabled and (self.decay is None or self.window is None):
            raise ValueError(
                "rejection_penalty.enabled=true requires explicit decay and window"
            )


def validate_rejection_penalty(cfg) -> RejectionPenalty:
    """Reject unavailable supply behavior before dispatch; never silently ignore it."""
    raw = cfg.get("rejection_penalty") if cfg is not None else None
    if raw is None:
        return RejectionPenalty()
    if not isinstance(raw, Mapping):
        raise ValueError("rejection_penalty must be a mapping")
    unknown = set(raw) - {"enabled", "decay", "window"}
    if unknown:
        raise ValueError(f"rejection_penalty has unknown fields: {sorted(unknown)!r}")
    policy = RejectionPenalty(**raw)
    if policy.enabled:
        raise ValueError(
            "rejection_penalty.enabled=true is unavailable: proposal selection has no "
            "verified complete-plan weight consumer. Decision history and weight queries "
            "are available, but do not change proposal sampling or acceptance. "
            "Set rejection_penalty.enabled=false."
        )
    return policy


@dataclass(frozen=True)
class RejectionWeight:
    status: str
    factor: float | None
    count: int | None
    matched_assessments: tuple[int, ...] = ()
    window_assessments: tuple[int, ...] = ()


def sequence_plan_rejection_weight(
    assessments: list[DecisionAssessment], assessment_id: int, *, decay: float, window: int,
) -> RejectionWeight:
    """Query a retained real plan, using only decisions before that assessment.

    The last W completed, scored mutation decisions define the window. Accepted
    and stochastic decisions age it but do not increase n. Initial/stage
    assessments, infeasibility, exceptions, unknown work and technical attempts
    do not advance it. History is never pruned. A parent assessment is local to
    this Decisions history; values from different histories cannot be combined.
    Missing historical identities or reasons remain unavailable, never zero.
    """
    RejectionPenalty(enabled=True, decay=decay, window=window)
    if type(assessment_id) is not int or assessment_id < 0:
        raise ValueError("assessment_id must identify a retained decision assessment")
    matches = [item for item in assessments if item.assessment_id == assessment_id]
    if len(matches) != 1:
        raise ValueError("assessment_id must identify one retained decision assessment")
    target = matches[0]
    if target.kind != "mutation" or target.sequence_plan is None:
        return RejectionWeight("unsupported_plan", None, None)
    previous = [
        item for item in assessments
        if item.assessment_id < assessment_id and item.kind == "mutation"
        and item.weighted_score is not None and math.isfinite(item.weighted_score)
        and (item.decision_reason is None or type(item.deterministic_rejection) is bool)
    ][-window:]
    ids = tuple(item.assessment_id for item in previous)
    if any(item.decision_reason is None or item.sequence_plan is None for item in previous):
        return RejectionWeight("incomplete_history", None, None, window_assessments=ids)
    rejected = tuple(
        item.assessment_id for item in previous
        if item.deterministic_rejection is True and not item.accepted
        and item.sequence_plan == target.sequence_plan
    )
    return RejectionWeight("available", math.exp(-decay * len(rejected)), len(rejected), rejected, ids)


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
