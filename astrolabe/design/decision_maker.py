from __future__ import annotations

from astrolabe.runtime.runtime_support import atomic_text_writer
import hashlib
import logging
import csv
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

import numpy as np
try:
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    pd = None

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.design.decision_context import (
    build_decision_score_context,
    component_deltas,
    get_reference_gate_result,
    history_conflicts,
    history_definitions,
)
from astrolabe.evaluators.score_snapshot import (
    flatten_score_details,
    merge_score_details,
)
from astrolabe.evaluators.scores import Scores
from astrolabe.evaluators.evidence import (
    CandidateGroup, DerivedStructure, EvaluationRecord, InputObservation,
)
from astrolabe.losses.base import LossTerms
from astrolabe.design.stage_transition import transition_consistency_gate_assessment_context
from astrolabe.utils.log_events import (
    build_component_score_summary,
    build_weighted_score_summary,
    event_span,
)
from astrolabe.utils.logging_utils import (
    colorize_delta,
    format_metric_value,
    to_numeric,
)

if TYPE_CHECKING:
    from astrolabe.design.sequence_dedup import SequenceDeduplication
    from astrolabe.design.stage_manager import StageState


def _current_stage_state() -> StageState | None:
    stage_manager = getattr(resolve_runtime_context().components, "stage_manager", None)
    return None if stage_manager is None else stage_manager.stage_state


def _current_stage_name(default: str = "unknown") -> str:
    stage_state = _current_stage_state()
    return default if stage_state is None else stage_state.stage_name


def _include_typed_transition_assessment(
    scores_detail: dict, stage_state: StageState | None
) -> None:
    if stage_state is None:
        return
    assessment = stage_state.transition_consistency_gate_assessment
    if assessment is not None:
        scores_detail.update(transition_consistency_gate_assessment_context(assessment))


def _copy_evidence(value):
    """Detach observable values without copying backend or pose objects."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return _copy_evidence(value.tolist())
        return value.copy()
    if isinstance(value, np.generic):
        return _copy_evidence(value.item())
    if isinstance(value, dict):
        return {key: _copy_evidence(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_evidence(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_evidence(item) for item in value)
    if isinstance(value, DerivedStructure):
        # The derived artifact can carry nested coordinate/reference evidence.
        return _copy_evidence(asdict(value))
    if isinstance(value, (CandidateGroup, EvaluationRecord, InputObservation)):
        return {item.name: _copy_evidence(getattr(value, item.name))
                for item in fields(value)}
    if value is None or isinstance(value, (str, bool, int, float, Path)):
        return value
    return {"unserialized_type": f"{type(value).__module__}.{type(value).__qualname__}"}


def pending_sequences() -> dict[str, str]:
    """Read the full pending segment combination under the persisted protomer keys."""
    return {
        f"{p.type.value}{name}": p.mutated_sequence
        for name, p in resolve_runtime_context().design_state.protomers.items()
    }


def _snapshot_result(result, details):
    snapshot = {
        name: _copy_evidence(getattr(result, name, None) or default)
        for name, default in (
            ("complex_paths", {}), ("evaluation_records", ()),
            ("derived_structures", {}), ("candidate_groups", ()),
        )
    }
    definitions = history_definitions(details)
    if definitions:
        snapshot["loss_definitions"] = definitions
    return snapshot


class _HistoricalScores(dict):
    """Numeric-tree recovery restores plain dicts, not live Loss contexts."""

    def __init__(self, details, assessment):
        super().__init__(details)
        self.loss_reference_definitions = assessment.evidence_snapshot.get("loss_definitions", {})


@dataclass(frozen=True)
class DecisionAssessment:
    assessment_id: int
    kind: str
    step: int
    attempt_id: int | None
    accepted_revision: int | None
    accepted: bool
    stage: str
    weighted_score: float | None
    score_details: dict
    sequences: dict
    evaluation_result: Any
    evidence_snapshot: dict
    decision_reason: str | None = None
    # Determinism describes the decision given delivered scores, not the model.
    # None means no classified, scored decision (including old/infeasible records).
    deterministic_rejection: bool | None = None
    sequence_plan: dict | None = None


@dataclass
class Decisions:
    """Class for managing protein mutation decisions and tracking mutation history.

    Attributes:
        mutated_protomers: Maps step number to protomer state
        scores: Maps step number to score value
        evaluation_results: Maps step number to evaluation results
        scores_detail: Maps step number to detailed score metrics
        accepted_steps: List of steps where mutations were accepted
        last_accepted: Most recent accepted step number
    """

    sequences: Dict[int, Dict[str, str]]
    scores: Dict[int, float]
    evaluation_results: Dict[int, "Scores"]
    scores_detail: Dict[int, Dict[str, float]]
    accepted_steps: List[int]
    last_accepted: int
    stage_history: Dict[int, str]
    row_history: List[Dict[str, object]] = field(default_factory=list)
    assessments: List[DecisionAssessment] = field(default_factory=list, init=False)
    observation_errors: List[dict] = field(default_factory=list, init=False)
    sequence_dedup: SequenceDeduplication | None = field(default=None, init=False, repr=False, compare=False)
    _attempt_count: int = field(default=0, init=False, repr=False)
    _accepted_attempt: int | None = field(default=None, init=False, repr=False)
    _revision_known: bool = field(default=True, init=False, repr=False)
    NOISE_COMPONENT_KEYS = {
        "iteration",
        "step",
        "prefix_steps",
        "stage_entry",
        "acceptance_gate_passed",
    }
    SCORE_CONTEXT_PREFIXES = ("previous_", "delta_")
    NOISE_COMPONENT_SUFFIXES = ("_length",)
    SCORE_COMPONENT_MAX_INFO = 10
    SCORE_COMPONENT_MIN_INFO = 4
    SCORE_COMPONENT_MIN_ABS_DELTA = 1e-6

    def __post_init__(self):
        self._observe_assessment("initial", self.last_accepted, True)

    def _observation_error(self, operation: str, step: int, exc: Exception) -> None:
        try:
            message = str(exc)
        except Exception:
            message = "<unprintable exception>"
        self.observation_errors.append({
            "operation": operation, "step": int(step),
            "error_type": type(exc).__name__, "message": message,
        })
        try:
            logging.warning("Decision observation failed: %s step=%s error=%s", operation, step, message)
        except Exception:
            pass

    def _observe_assessment(self, kind: str, step: int, accepted: bool, **decision) -> None:
        try:
            self._record_assessment(kind, step, accepted, **decision)
        except Exception as exc:
            if kind == "initial" or (kind == "mutation" and accepted):
                self._revision_known = False
                self._accepted_attempt = None
            self._observation_error(kind, step, exc)

    def reject_initial_assessment(self) -> None:
        """Correct step-zero gate evidence without changing the decision state."""
        self._revision_known = False
        try:
            index = next(i for i, item in enumerate(self.assessments)
                         if item.kind == "initial")
            self.assessments[index] = replace(
                self.assessments[index], accepted=False, accepted_revision=None
            )
        except Exception as exc:
            self._observation_error("reject_initial_assessment", self.last_accepted, exc)

    def _record_assessment(
        self, kind: str, step: int, accepted: bool, *, decision_reason=None,
        deterministic_rejection=None, sequence_plan=None,
    ) -> None:
        previous = self.assessments[-1] if self.assessments else None
        revision = (previous.accepted_revision if previous else 0) if self._revision_known else None
        if kind == "mutation":
            attempt_id = self._attempt_count + 1
            if accepted and revision is not None:
                revision += 1
        elif kind == "stage_reassessment":
            attempt_id = self._accepted_attempt
        else:
            attempt_id = None
        result = self.evaluation_results.get(step)
        record = DecisionAssessment(
            assessment_id=len(self.assessments), kind=kind, step=step,
            attempt_id=attempt_id, accepted_revision=revision, accepted=accepted,
            stage=self.stage_history.get(step, ""),
            weighted_score=_copy_evidence(self.scores.get(step)),
            score_details=_copy_evidence(self.scores_detail.get(step, {}) or {}),
            sequences=dict(self.sequences.get(step, {}) or {}),
            evaluation_result=result,
            evidence_snapshot=_snapshot_result(result, self.scores_detail.get(step)),
            decision_reason=decision_reason,
            deterministic_rejection=deterministic_rejection,
            sequence_plan=_copy_evidence(sequence_plan),
        )
        self.assessments.append(record)
        if kind == "mutation":
            self._attempt_count = attempt_id
            if accepted:
                self._accepted_attempt = attempt_id

    def _sequence_plan(self, step: int) -> dict | None:
        """Bind the whole realized sequence combination before commit/rollback.

        This is a local history address and full content, not a fabricated
        native Candidate/Proposal/Sample ID. Structural/joint methods need their
        producer's genuine proposal binding and remain unsupported here.
        """
        return self.sequence_plan(self.sequences[step], stage=self.stage_history[step])

    def sequence_plan(self, sequences: dict, *, stage: str) -> dict | None:
        """Use the same full-plan binding before sampling and at decision commit."""
        from astrolabe.mutators.random_substitution import RandomSubstitutionMutator
        from astrolabe.mutators.x_mix import XMixMutator

        if not self._revision_known:
            return None
        stages = resolve_runtime_context().components.stage_manager
        mutators = () if stages is None else stages.current_mutators
        if not mutators or any(type(item) not in {RandomSubstitutionMutator, XMixMutator}
                               for item in mutators):
            return None
        parent = next((
            item for item in reversed(self.assessments)
            if item.accepted and item.step == self.last_accepted
            and item.kind in {"initial", "mutation", "stage_reassessment"}
        ), None)
        if parent is None or parent.accepted_revision is None:
            return None
        return {
            "schema": "astrolabe.decision.sequence-plan/v1",
            "parent_assessment_id": parent.assessment_id,
            "parent_revision": parent.accepted_revision,
            "stage": stage,
            "mutators": tuple(item.alias for item in mutators),
            "parent_sequences": tuple(sorted(parent.sequences.items())),
            "candidate_sequences": tuple(sorted(sequences.items())),
        }

    def rejection_weight(self, assessment_id: int, *, decay: float, window: int):
        """Read the full-plan factor without modifying search, histories or RNG."""
        from astrolabe.design.decision_policy import sequence_plan_rejection_weight

        return sequence_plan_rejection_weight(
            self.assessments, assessment_id, decay=decay, window=window,
        )

    @staticmethod
    def _merge_default_score_details(
        evaluation_result: "Scores",
        score_details: dict | None,
    ) -> dict:
        return merge_score_details(evaluation_result, score_details)

    def _build_score_row(
        self,
        *,
        step: int,
        accepted: bool,
        note: str = "",
    ) -> dict[str, object]:
        row = {
            "step": step,
            "weighted_score": self.scores.get(step),
            "accepted": accepted,
            "stage": self.stage_history.get(step, ""),
            "note": note,
        }
        row.update(flatten_score_details(self.scores_detail.get(step, {}) or {}))
        for key, value in dict(self.sequences.get(step, {}) or {}).items():
            row[f"{key}_sequence"] = value
        return row

    def _seed_row_history_from_state(self) -> None:
        if self.row_history:
            return
        for step in sorted(self.scores.keys()):
            self.row_history.append(
                self._build_score_row(
                    step=step,
                    accepted=step in self.accepted_steps,
                )
            )

    def _record_score_row(
        self,
        *,
        step: int,
        accepted: bool,
        note: str = "",
    ) -> None:
        self.row_history.append(
            self._build_score_row(step=step, accepted=accepted, note=note)
        )

    def _update_latest_step_row_note(self, *, step: int, note: str) -> None:
        self._seed_row_history_from_state()
        for row in reversed(self.row_history):
            if int(row.get("step", -1)) != step:
                continue
            row["note"] = note
            return
        self._record_score_row(
            step=step,
            accepted=step in self.accepted_steps,
            note=note,
        )

    @classmethod
    def _merge_prefix_best_metrics(
        cls, best: dict[str, Any], values: dict, *, conflicts: set[str],
    ) -> None:
        for raw_key, value in dict(values or {}).items():
            key = str(raw_key)
            if isinstance(value, dict):
                existing = best.setdefault(key, {})
                if not isinstance(existing, dict):
                    raise ValueError(
                        f"Cannot build prefix early-stopping best context: "
                        f"score key {key!r} is both scalar and nested."
                    )
                cls._merge_prefix_best_metrics(existing, value, conflicts=conflicts)
                continue

            if key in conflicts:
                continue
            numeric = to_numeric(value)
            if numeric is None:
                continue
            existing = best.get(key)
            if isinstance(existing, dict):
                raise ValueError(
                    f"Cannot build prefix early-stopping best context: "
                    f"score key {key!r} is both nested and scalar."
                )
            if existing is None or float(numeric) > float(existing):
                best[key] = float(numeric)

    @classmethod
    def _as_loss_terms(cls, values: dict[str, Any]) -> LossTerms:
        return LossTerms(
            {
                key: cls._as_loss_terms(value) if isinstance(value, dict) else value
                for key, value in values.items()
            }
        )

    def _build_prefix_best_score_context(self, *, through_step: int) -> LossTerms:
        # A stage reassessment replaces the step's live context. Its snapshot
        # is likewise the last one for that step, not the last accepted row.
        latest = {item.step: item for item in self.assessments}
        definitions = {}
        for step in self.scores_detail:
            if int(step) <= int(through_step):
                definitions[step] = history_definitions(self._history_scores(step, latest.get(step)))
        current = definitions.get(through_step, {})
        # Without a current definition, do not choose between two incompatible
        # known histories. Entirely unlabelled histories remain comparable.
        known = {}
        ambiguous = set()
        excluded = {}
        for step, terms in definitions.items():
            excluded[step] = history_conflicts(current, terms)
            if not terms.keys() <= current.keys():
                missing = {name: terms[name] for name in terms.keys() - current.keys()}
                ambiguous.update(history_conflicts(known, missing))
                known.update(missing)
        omitted = ambiguous.union(*excluded.values())
        if omitted:
            logging.warning("step=%s incompatible definitions excluded from prefix best: %s",
                            through_step, sorted(omitted))
        best: dict[str, Any] = {}
        for historical_step in sorted(definitions):
            self._merge_prefix_best_metrics(
                best,
                self.scores_detail.get(historical_step, {}) or {},
                conflicts=excluded[historical_step] | ambiguous,
            )
        return self._as_loss_terms(best)

    def _history_scores(self, step, assessment):
        details = self.scores_detail.get(step, {})
        if type(details) is dict and assessment is not None:
            return _HistoricalScores(details, assessment)
        return details

    def _evaluate_prefix_early_stop(
        self,
        *,
        step: int,
        loss_computer: "LossEngine",
        scores_detail: dict,
    ) -> bool:
        stage_state = _current_stage_state()
        expression = (
            stage_state.prefix_early_stopping
            if stage_state is not None
            else getattr(loss_computer, "prefix_early_stopping", None)
        )
        if not expression:
            return False
        best_context = self._build_prefix_best_score_context(through_step=step)
        if stage_state is not None:
            triggered = resolve_runtime_context().decision_policy.evaluate_prefix_early_stopping(
                stage_state,
                loss_computer,
                scores_detail,
                best_context,
            )
        else:
            triggered = bool(
                loss_computer.is_prefix_early_stopping(scores_detail, best_context)
            )
        scores_detail["prefix_early_stop_triggered"] = (
            1.0 if triggered else 0.0
        )
        scores_detail["prefix_early_stopping_expression"] = str(expression)
        return triggered

    @staticmethod
    def _compute_component_deltas(
        current_scores: dict, previous_scores: dict
    ) -> list[tuple[str, float | None, float | None, float | None]]:
        return component_deltas(current_scores, previous_scores)

    @staticmethod
    def _format_delta(delta: float | None) -> str:
        if delta is None:
            return "N/A"
        signed = f"{delta:+.3f}"
        return colorize_delta(delta, signed)

    def _log_score_deltas(
        self,
        step: int,
        previous_weighted: float | None,
        current_weighted: float | None,
        previous_scores: dict,
        current_scores: dict,
    ) -> None:
        weighted_delta = None
        if (
            isinstance(previous_weighted, (int, float))
            and isinstance(current_weighted, (int, float))
        ):
            weighted_delta = float(current_weighted) - float(previous_weighted)
        logging.info(
            build_weighted_score_summary(
                step=step,
                previous_weighted=previous_weighted,
                current_weighted=current_weighted,
                weighted_delta=self._format_delta(weighted_delta),
            )
        )

        component_rows = self._compute_component_deltas(
            current_scores=current_scores,
            previous_scores=previous_scores,
        )
        changed_rows = []
        availability_rows = []
        stable_rows = []
        for name, previous, current, delta in component_rows:
            if name.startswith(self.SCORE_CONTEXT_PREFIXES):
                continue
            if name in self.NOISE_COMPONENT_KEYS:
                continue
            if any(name.endswith(suffix) for suffix in self.NOISE_COMPONENT_SUFFIXES):
                continue
            if delta is None:
                if current is None and previous is None:
                    continue
                availability_rows.append((name, previous, current, delta))
                continue
            if abs(delta) < self.SCORE_COMPONENT_MIN_ABS_DELTA:
                stable_rows.append((name, previous, current, delta))
                continue
            changed_rows.append((name, previous, current, delta))
        changed_rows.sort(
            key=lambda row: abs(row[3]) if row[3] is not None else -1.0,
            reverse=True,
        )
        availability_rows.sort(
            key=lambda row: (
                abs(row[2]) if row[2] is not None else 0.0,
                abs(row[1]) if row[1] is not None else 0.0,
            ),
            reverse=True,
        )
        stable_rows.sort(
            key=lambda row: (
                abs(row[2]) if row[2] is not None else 0.0,
                abs(row[1]) if row[1] is not None else 0.0,
            ),
            reverse=True,
        )

        selected_rows: list[tuple[str, float | None, float | None, float | None]] = []
        selected_names: set[str] = set()

        def _take_rows(
            rows: list[tuple[str, float | None, float | None, float | None]],
            limit: int,
        ) -> None:
            for row in rows:
                name = row[0]
                if name in selected_names:
                    continue
                selected_rows.append(row)
                selected_names.add(name)
                if len(selected_rows) >= limit:
                    return

        _take_rows(changed_rows, self.SCORE_COMPONENT_MAX_INFO)
        _take_rows(availability_rows, self.SCORE_COMPONENT_MAX_INFO)
        min_target = min(self.SCORE_COMPONENT_MIN_INFO, self.SCORE_COMPONENT_MAX_INFO)
        if len(selected_rows) < min_target:
            _take_rows(stable_rows, min_target)

        for name, previous, current, delta in selected_rows:
            logging.info(
                build_component_score_summary(
                    step=step,
                    component=name,
                    previous=previous,
                    current=current,
                    delta=self._format_delta(delta),
                )
            )
        logging.debug(
            "Step %d score_context current=%s previous=%s shown=%d changed=%d availability=%d stable=%d",
            step,
            current_scores,
            previous_scores,
            len(selected_rows),
            len(changed_rows),
            len(availability_rows),
            len(stable_rows),
        )

    def __getitem__(self, item: str) -> any:
        """Allows attribute-style access via indexing.

        Args:
            item: Name of attribute to access

        Returns:
            Value of requested attribute
        """
        return getattr(self, item)

    @classmethod
    def create(
        cls,
        evaluation_result: "Scores",
        runtime_config: dict,
        score_func: callable,
    ) -> "Decisions":
        """Factory method to create a new Decisions instance.

        Args:
            protomer: Initial protomer state
            evaluation_result: Initial evaluation results
            score_func: Function to compute scores

        Returns:
            Initialized Decisions instance
        """
        class _InitialLossComputer:
            def compute_loss(self, eval_result, runtime):
                return score_func(eval_result, runtime)

        context = build_decision_score_context(
            eval_result=evaluation_result,
            loss_computer=_InitialLossComputer(),
            runtime_config=runtime_config,
            evaluate_decision_flags=False,
            evaluate_acceptance_gate=False,
        )
        score = context.weighted_score
        scores_detail = context.scores_detail
        sequences = {
            0: {
                f"{p.type.value}{name}": p.sequence
                for name, p in resolve_runtime_context().design_state.protomers.items()
            }
        }
        current_stage = _current_stage_name("default")
        return cls(
            sequences=sequences,
            scores={0: score},
            evaluation_results={0: evaluation_result},
            scores_detail={0: scores_detail},
            accepted_steps=[0],
            last_accepted=0,
            stage_history={0: current_stage},
            row_history=[
                {
                    "step": 0,
                    "weighted_score": score,
                    "accepted": True,
                    "stage": current_stage,
                    "note": "",
                    **flatten_score_details(scores_detail),
                    **{f"{key}_sequence": value for key, value in sequences[0].items()},
                }
            ],
        )

    def _record_evaluated_sequences(self, step: int) -> None:
        sequences = pending_sequences()
        self.sequences[step] = sequences
        if self.sequence_dedup is not None:
            self.sequence_dedup.seen_sequences.add(tuple(sorted(sequences.items())))

    def _evaluate_mutation(
        self,
        step: int,
        eval_result: "Scores",
        loss_computer: "LossEngine",
        runtime_config: dict,
    ) -> Tuple[float, dict, bool, bool]:
        """Evaluate mutation and compute scores."""
        self.evaluation_results[step] = eval_result
        context = build_decision_score_context(
            eval_result=eval_result,
            loss_computer=loss_computer,
            runtime_config=runtime_config,
            include_mutator_selector_deltas=True,
            evaluate_acceptance_gate=False,
        )
        score = context.weighted_score
        scores_detail = context.scores_detail
        self.scores[step] = context.weighted_score
        self.scores_detail[step] = context.scores_detail
        current_stage = _current_stage_name()
        _include_typed_transition_assessment(scores_detail, _current_stage_state())
        self.stage_history[step] = current_stage
        self._record_evaluated_sequences(step)
        return score, scores_detail, context.early_stop, context.soft_accepted

    def _accept_mutation(
        self, step: int, score: float, mutated_protomers: "Protomer"
    ) -> "Protomer":
        """Handle accepted mutation state updates."""
        self.accepted_steps.append(step)
        self.last_accepted = step
        return mutated_protomers

    def make_mutation_decision(
        self,
        step: int,
        eval_result: "Scores",
        loss_computer: "LossEngine",
        runtime_config: dict,
        force_accept: bool = False,
        stage_entry: float = 0.0,
    ) -> tuple[bool, Scores, bool]:
        """Makes a decision to accept or reject a mutation.

        Args:
            step: Current step number
            eval_result: Evaluation results for mutation
            loss_computer: Loss computation object
            runtime_config: Runtime configuration dict
            force_accept: If True, accept regardless of score (e.g. stage change)

        Returns:
            Tuple of (early_stop, last_accepted_eval_result, accepted)
        """
        current_stage = _current_stage_name()
        with event_span(
            component="decision_maker",
            alias=self.__class__.__name__,
            stage=current_stage,
            step=step,
            detail="make_mutation_decision",
            force_accept=force_accept,
        ) as span:
            outcome = self._make_mutation_decision(
                step=step,
                eval_result=eval_result,
                loss_computer=loss_computer,
                runtime_config=runtime_config,
                force_accept=force_accept,
                stage_entry=stage_entry,
            )
            early_stop, _accepted_eval_result, accepted = outcome
            finish_fields = {
                "result": "accept" if accepted else "reject",
                "accepted": accepted,
                "early_stop": early_stop,
                "weighted_score": float(self.scores[step]),
            }
            score_detail = self.scores_detail.get(step, {}) or {}
            if "prefix_early_stop_triggered" in score_detail:
                finish_fields["prefix_early_stop"] = bool(
                    to_numeric(score_detail.get("prefix_early_stop_triggered")) or 0.0
                )
                finish_fields["prefix_early_stopping_expression"] = score_detail.get(
                    "prefix_early_stopping_expression"
                )
            span.finish(**finish_fields)
            return outcome

    def reject_infeasible_proposal(self, step, rejection) -> None:
        """Record an attempted proposal that never reached the evaluator."""
        runtime_ctx = resolve_runtime_context()
        logging.info("step=%s decision=reject reason=%s detail=%s", step, rejection.reason, rejection)
        runtime_ctx.design_state.segment_manager.clear_mutations()
        self.stage_history[step] = _current_stage_name()
        self.scores_detail[step] = {"proposal_rejection": rejection.reason}
        self.sequences[step] = {
            f"{p.type.value}{name}": p.sequence for name, p in runtime_ctx.design_state.protomers.items()
        }
        self._record_score_row(step=step, accepted=False, note=rejection.reason)
        self._observe_assessment(
            "mutation", step, False, decision_reason=rejection.reason,
        )
        self.dump_results(runtime_ctx.runtime_resources.out_dir, incremental=True)

    def _commit_mutation_decision(
        self, *, step: int, accepted: bool, early_stop: bool,
        decision_reason: str, deterministic_rejection: bool = False,
        acceptance_log: str | None = None, log_before_last: bool = False,
    ):
        """Commit a mutation decision; stage transitions have their own boundary."""
        runtime_ctx = resolve_runtime_context()
        try:
            sequence_plan = self._sequence_plan(step)
        except Exception as error:
            # Optional history observations cannot turn a scientific decision
            # into a failure. The absent binding is unavailable to weight queries.
            self._observation_error("sequence_plan", step, error)
            sequence_plan = None
        if accepted:
            self.accepted_steps.append(step)
            if acceptance_log is not None and log_before_last:
                logging.info(acceptance_log)
            self.last_accepted = step
            if acceptance_log is not None and not log_before_last:
                logging.info(acceptance_log)
            runtime_ctx.design_state.segment_manager.apply_mutations()
        else:
            runtime_ctx.design_state.segment_manager.clear_mutations()
        self._record_score_row(step=step, accepted=accepted)
        self.dump_results(runtime_ctx.runtime_resources.out_dir, incremental=True)
        self._observe_assessment(
            "mutation", step, accepted, decision_reason=decision_reason,
            deterministic_rejection=deterministic_rejection, sequence_plan=sequence_plan,
        )
        return early_stop, self.evaluation_results[self.last_accepted], accepted

    def _make_mutation_decision(
        self,
        step: int,
        eval_result: "Scores",
        loss_computer: "LossEngine",
        runtime_config: dict,
        force_accept: bool = False,
        stage_entry: float = 0.0,
    ) -> tuple[bool, Scores, bool]:
        previous_step = self.last_accepted
        previous_weighted = self.scores.get(previous_step)
        previous_assessment = next(
            (item for item in reversed(self.assessments) if item.step == previous_step), None
        )
        previous_scores_detail = self._history_scores(previous_step, previous_assessment)
        stage_state = _current_stage_state()
        context = build_decision_score_context(
            eval_result=eval_result,
            loss_computer=loss_computer,
            runtime_config=runtime_config,
            previous_weighted=previous_weighted,
            previous_scores=previous_scores_detail,
            stage_entry=stage_entry,
            include_mutator_selector_deltas=True,
            include_previous_delta=True,
            evaluate_decision_flags=stage_state is None,
            evaluate_acceptance_gate=stage_state is None,
        )
        score = context.weighted_score
        scores_detail = context.scores_detail
        incompatible_objective = "weighted_score" in history_conflicts(
            history_definitions(scores_detail), history_definitions(previous_scores_detail)
        )
        if incompatible_objective:
            previous_weighted = None
        if stage_state is None:
            standard_early_stop = context.early_stop
            soft_accepted = context.soft_accepted
            hard_gate_passed = context.hard_gate_passed
        else:
            (
                standard_early_stop,
                soft_accepted,
                hard_gate_passed,
            ) = resolve_runtime_context().decision_policy.evaluate_stage_conditions(
                stage_state,
                scores_detail,
                loss_computer,
            )
            scores_detail["acceptance_gate_passed"] = (
                1.0 if hard_gate_passed else 0.0
            )
        self.evaluation_results[step] = eval_result
        self.scores[step] = score
        self.scores_detail[step] = scores_detail
        current_stage = _current_stage_name()
        _include_typed_transition_assessment(scores_detail, stage_state)
        self.stage_history[step] = current_stage
        self._record_evaluated_sequences(step)
        self._log_score_deltas(
            step=step,
            previous_weighted=previous_weighted,
            current_weighted=score,
            previous_scores=previous_scores_detail,
            current_scores=scores_detail,
        )
        last_score_text = format_metric_value(previous_weighted)
        current_score_text = format_metric_value(score)
        consistency_assessment = (
            None
            if stage_state is None
            else stage_state.transition_consistency_gate_assessment
        )
        consistency = (
            None if consistency_assessment is None else consistency_assessment.result
        )
        gate_active = bool(getattr(consistency, "gate_active", False))
        reference_gate = get_reference_gate_result(runtime_config)
        reference_gate_active = bool(getattr(reference_gate, "gate_active", False))

        if gate_active and force_accept:
            raise ValueError(
                "force_accept cannot bypass an active transition-consistency gate."
            )

        if reference_gate_active and force_accept:
            raise ValueError("force_accept cannot bypass an active reference gate.")

        prefix_early_stop = self._evaluate_prefix_early_stop(
            step=step,
            loss_computer=loss_computer,
            scores_detail=scores_detail,
        )
        early_stop = bool(standard_early_stop or prefix_early_stop)

        if reference_gate_active and not bool(getattr(reference_gate, "passed", False)):
            score_text = format_metric_value(getattr(reference_gate, "score", None))
            threshold_text = format_metric_value(
                getattr(reference_gate, "threshold", None)
            )
            hotspot_score_text = format_metric_value(
                getattr(reference_gate, "hotspot_score", None)
            )
            hotspot_threshold_text = format_metric_value(
                getattr(reference_gate, "hotspot_threshold", None)
            )
            logging.info(
                f"step={step} decision=reject reason=reference_gate "
                f"previous={last_score_text} current={current_score_text} "
                f"reference_tmscore={score_text} threshold={threshold_text} "
                f"hotspot_score={hotspot_score_text} "
                f"hotspot_threshold={hotspot_threshold_text} "
                f"hotspot_passed={getattr(reference_gate, 'hotspot_passed', None)}"
            )
            return self._commit_mutation_decision(
                step=step, accepted=False, early_stop=early_stop,
                decision_reason="reference_gate", deterministic_rejection=True,
            )

        if not hard_gate_passed:
            logging.info(
                f"step={step} decision=reject reason=acceptance_gate "
                f"previous={last_score_text} current={current_score_text}"
            )
            return self._commit_mutation_decision(
                step=step, accepted=False, early_stop=early_stop,
                decision_reason="acceptance_gate", deterministic_rejection=True,
            )

        if gate_active:
            passed = bool(getattr(consistency, "passed", False))
            score_text = format_metric_value(getattr(consistency, "score", None))
            threshold_text = format_metric_value(getattr(consistency, "threshold", None))
            if passed:
                return self._commit_mutation_decision(
                    step=step, accepted=True, early_stop=early_stop,
                    decision_reason="transition_consistency_gate",
                    acceptance_log=(
                        f"step={step} decision=accept reason=transition_consistency_gate "
                        f"previous={last_score_text} current={current_score_text} "
                        f"consistency={score_text} threshold={threshold_text}"
                    ),
                )

            logging.info(
                f"step={step} decision=reject reason=transition_consistency_gate "
                f"previous={last_score_text} current={current_score_text} "
                f"consistency={score_text} threshold={threshold_text}"
            )
            return self._commit_mutation_decision(
                step=step, accepted=False, early_stop=early_stop,
                decision_reason="transition_consistency_gate", deterministic_rejection=True,
            )

        if force_accept:
            return self._commit_mutation_decision(
                step=step, accepted=True, early_stop=early_stop,
                decision_reason="stage_change",
                acceptance_log=(
                    f"step={step} decision=accept reason=stage_change "
                    f"previous={last_score_text} current={current_score_text}"
                ),
                log_before_last=True,
            )
        if incompatible_objective:
            raise ValueError(
                f"Cannot compare weighted scores at steps {previous_step} and {step}: "
                "incompatible objective definitions; reassess the accepted baseline first."
            )
        delta = self.scores[self.last_accepted] - score

        ACCEPTED = True
        decision_reason = "better"
        deterministic_rejection = False
        if delta < 0:
            logging.info(
                f"step={step} decision=accept reason=better "
                f"previous={last_score_text} current={current_score_text}"
            )
        else:
            accepted_by_mh = False
            temperature = resolve_runtime_context().decision_policy.temperature(step)
            if temperature > 0:
                acceptance_probability = np.exp(-delta / temperature)
                if np.random.uniform(0, 1) < acceptance_probability:
                    logging.info(
                        f"step={step} decision=accept reason=metropolis "
                        f"previous={last_score_text} current={current_score_text}"
                    )
                    accepted_by_mh = True
                    decision_reason = "metropolis"

            if accepted_by_mh:
                pass
            elif soft_accepted:
                decision_reason = "threshold"
                logging.info(
                    f"step={step} decision=accept reason=threshold "
                    f"previous={last_score_text} current={current_score_text}"
                )
            else:
                logging.info(
                    f"step={step} decision=reject reason=worse "
                    f"previous={last_score_text} current={current_score_text}"
                )
                ACCEPTED = False
                decision_reason = "metropolis_rejected" if temperature > 0 else "worse"
                deterministic_rejection = temperature <= 0
        return self._commit_mutation_decision(
            step=step, accepted=ACCEPTED, early_stop=early_stop,
            decision_reason=decision_reason, deterministic_rejection=deterministic_rejection,
        )

    def recompute_last_score(self, loss_computer, runtime_config, eval_result=None):
        """Recalculate the last accepted score under the current stage setup."""
        step = self.last_accepted
        current_stage = _current_stage_name()
        previous_stage = self.stage_history.get(step)
        stage_changed = bool(previous_stage and previous_stage != current_stage)
        if stage_changed:
            self._update_latest_step_row_note(step=step, note="enter stage")
        if eval_result is not None:
            self.evaluation_results[step] = eval_result
        else:
            eval_result = self.evaluation_results[step]
        context = build_decision_score_context(
            eval_result=eval_result,
            loss_computer=loss_computer,
            runtime_config=runtime_config,
            evaluate_decision_flags=False,
            evaluate_acceptance_gate=False,
        )
        score = context.weighted_score
        scores_detail = context.scores_detail
        self.scores[step] = score
        self.scores_detail[step] = scores_detail
        self.stage_history[step] = current_stage
        if stage_changed:
            self._record_score_row(
                step=step,
                accepted=step in self.accepted_steps,
                note="re-evaluate due to stage change",
            )
            # Only a reassessment can generate multiple accepted rows at one
            # step. Bind its delivered AB coordinates, even if the stage reused
            # the previous evaluation. Ordinary mutations incur no file reads.
            path = eval_result.artifacts.structures.get("AB")
            if path and Path(path).is_file():
                self.row_history[-1]["reassessment_AB_sha256"] = hashlib.sha256(
                    Path(path).read_bytes()
                ).hexdigest()
        self.dump_results(resolve_runtime_context().runtime_resources.out_dir, incremental=False)
        self._observe_assessment("stage_reassessment", step, True)

    def dump_results(self, out_dir: Path, incremental: bool = True) -> None:
        """Saves results to a CSV file.

        Args:
            out_dir: Directory to save results
            incremental: Compatibility argument; the complete row history is atomically replaced.
        """
        csv_path = out_dir / "scores.csv"
        self._seed_row_history_from_state()
        rows = list(self.row_history)
        preferred = ["step", "weighted_score", "accepted", "stage", "note"]

        if pd is None:
            all_keys = set(preferred)
            for row in rows:
                all_keys.update(row.keys())
            fieldnames = preferred + sorted(
                key for key in all_keys if key not in set(preferred)
            )
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            with atomic_text_writer(csv_path, newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for row in rows:
                    writer.writerow(row)
            return

        score = pd.DataFrame(rows)
        other_cols = [col for col in score.columns if col not in preferred]
        score = score.reindex(columns=preferred + sorted(other_cols))
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_text_writer(csv_path, newline="") as handle:
            score.to_csv(handle, mode="w", header=True, index=False)
