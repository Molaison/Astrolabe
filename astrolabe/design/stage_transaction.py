from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import logging
from typing import Any, Callable, TYPE_CHECKING

from astrolabe.evaluators.scores import Scores
from astrolabe.design.stage_manager import StageManager, StageState
from astrolabe.design.stage_transition import TransitionConsistencyGateResult

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.design.decision_context import passes_stage_entry_acceptance_gate

if TYPE_CHECKING:
    from astrolabe.design.decision_maker import Decisions
    from astrolabe.losses.base import LossEngine

logger = logging.getLogger(__name__)


REFERENCE_GATE_RESULT_KEY = "reference_gate_result"
TRANSITION_GATE_RESULT_KEY = "transition_consistency_gate_result"
TRANSITION_GATE_METADATA_KEY = "transition_consistency_gate_metadata"


@dataclass(frozen=True)
class StageTransactionPlan:
    source_stage_name: str | None
    target_stage_name: str
    source_stage_state: StageState
    target_stage_state: StageState
    source_evaluator_alias: str | tuple[str, ...] | None
    target_evaluator_alias: str | tuple[str, ...] | None
    gate_evaluator_alias: str | tuple[str, ...] | None
    source_oligo: list[str]
    target_oligo: list[str]
    needs_stage_reevaluation: bool
    target_stage_has_gate: bool


@dataclass(frozen=True)
class StageEntryTransaction:
    plan: StageTransactionPlan
    previous_stage_result: Scores

    @property
    def target_stage_name(self) -> str:
        return self.plan.target_stage_name

    @property
    def target_stage_has_gate(self) -> bool:
        return self.plan.target_stage_has_gate

    def decision_runtime(self, runtime_config: dict) -> dict:
        if not self.target_stage_has_gate:
            return runtime_config
        return runtime_without_reference_gate(runtime_config)


@dataclass(frozen=True)
class ActiveTransitionGateAttempt:
    plan: StageTransactionPlan
    gate_result: TransitionConsistencyGateResult
    metadata: dict[str, object]

    @property
    def needs_target_reevaluation(self) -> bool:
        return self.plan.gate_evaluator_alias != self.plan.target_evaluator_alias


@dataclass(frozen=True)
class SeedTransitionGateAttempt:
    plan: StageTransactionPlan
    gate_seed_scores: Scores
    gate_result: TransitionConsistencyGateResult
    metadata: dict[str, object]

    @property
    def needs_target_reevaluation(self) -> bool:
        return self.plan.gate_evaluator_alias != self.plan.target_evaluator_alias


@dataclass(frozen=True)
class PreservedSeedTransitionSource:
    previous_stage_result: Scores
    artifact_root: Any


@dataclass(frozen=True)
class DirectStageEntryAttempt:
    plan: StageTransactionPlan
    evaluation_result: Scores


@dataclass(frozen=True)
class DirectStageEntryDecision:
    evaluation_result: Scores
    is_accepted: bool
    entered_stage_name: str | None = None


@dataclass(frozen=True)
class AcceptedTransitionGateCommit:
    target_stage_name: str
    needs_target_reevaluation: bool


@dataclass(frozen=True)
class ActiveTransitionGateDecision:
    evaluation_result: Scores
    is_accepted: bool
    committed_stage_name: str | None = None
    needs_target_reevaluation: bool = False
    should_dump_results: bool = False


@dataclass(frozen=True)
class SeedTransitionGateDecision:
    evaluation_result: Scores
    is_accepted: bool
    committed_stage_name: str | None = None
    needs_target_reevaluation: bool = False


def resolve_stage_evaluator_alias(stage_state: StageState) -> str | tuple[str, ...]:
    return stage_state.evaluator_alias


def resolve_stage_oligo(stage_state: StageState) -> list[str]:
    return list(stage_state.oligos)


def resolve_transition_gate_evaluator_alias(
    target_stage_state: StageState,
) -> str | tuple[str, ...] | None:
    transition_gate = target_stage_state.transition_consistency_gate
    if transition_gate is not None and getattr(transition_gate, "evaluator", None):
        return transition_gate.evaluator
    return target_stage_state.evaluator_alias


def plan_stage_transaction(
    stage_manager: Any,
    target_stage_name: str,
) -> StageTransactionPlan:
    source_stage_name = stage_manager.stage_state.stage_name
    source_stage_state = stage_manager.state_for_stage(source_stage_name)
    target_stage_state = stage_manager.state_for_stage(target_stage_name)
    source_evaluator_alias = resolve_stage_evaluator_alias(
        source_stage_state,
    )
    target_evaluator_alias = resolve_stage_evaluator_alias(
        target_stage_state,
    )
    gate_evaluator_alias = resolve_transition_gate_evaluator_alias(
        target_stage_state,
    )
    source_oligo = resolve_stage_oligo(source_stage_state)
    target_oligo = resolve_stage_oligo(target_stage_state)
    return StageTransactionPlan(
        source_stage_name=source_stage_name,
        target_stage_name=target_stage_name,
        source_stage_state=source_stage_state,
        target_stage_state=target_stage_state,
        source_evaluator_alias=source_evaluator_alias,
        target_evaluator_alias=target_evaluator_alias,
        gate_evaluator_alias=gate_evaluator_alias,
        source_oligo=source_oligo,
        target_oligo=target_oligo,
        needs_stage_reevaluation=(
            source_evaluator_alias != gate_evaluator_alias
            or source_oligo != target_oligo
        ),
        target_stage_has_gate=target_stage_state.transition_consistency_gate is not None,
    )


def find_stage_entry_target(
    stage_manager: Any,
    evaluation_result: Scores,
    loss_computer: Any,
) -> str | None:
    if not isinstance(evaluation_result, Scores):
        raise TypeError("Stage-entry decisions require typed Scores.")
    return stage_manager.find_entrance_stage(evaluation_result, loss_computer)


def begin_stage_entry_transaction(
    stage_manager: Any,
    evaluation_result: Scores,
    loss_computer: Any,
    *,
    clone_result: Callable[[Scores], Scores],
) -> StageEntryTransaction | None:
    source_stage_name = stage_manager.stage_state.stage_name
    target_stage_name = find_stage_entry_target(
        stage_manager,
        evaluation_result,
        loss_computer,
    )
    if not target_stage_name:
        return None
    if stage_manager.stage_state.stage_name != source_stage_name:
        raise RuntimeError("Typed stage-target discovery must not commit a transition.")
    return StageEntryTransaction(
        plan=plan_stage_transaction(stage_manager, target_stage_name),
        previous_stage_result=clone_result(evaluation_result),
    )


def transition_gate_runtime_metadata(
    stage_manager: Any,
    *,
    target_stage_name: str | None = None,
) -> dict[str, object]:
    assessment = stage_manager.stage_state.transition_consistency_gate_assessment
    if assessment is not None:
        return {
            "source_stage": assessment.source_stage,
            "target_stage": assessment.target_stage,
            "attempt": assessment.attempt,
        }
    gate_context = getattr(stage_manager, "transition_consistency_gate_context", None)
    return {
        "source_stage": getattr(gate_context, "source_stage", None) or "",
        "target_stage": (
            getattr(gate_context, "target_stage", None)
            or target_stage_name
            or ""
        ),
        "attempt": int(
            getattr(stage_manager, "transition_consistency_gate_attempts", 0)
        )
        + 1,
    }


def runtime_without_reference_gate(runtime_config: dict) -> dict:
    return {
        key: value
        for key, value in dict(runtime_config).items()
        if key != REFERENCE_GATE_RESULT_KEY
    }


def set_transition_gate_runtime(
    runtime_config: dict,
    stage_manager: Any,
    result: TransitionConsistencyGateResult,
    *,
    target_stage_name: str | None = None,
) -> dict[str, object]:
    assessment = stage_manager.record_transition_consistency_gate_result(result)
    # The runtime mapping remains a compatibility projection for LossEngine and
    # expression consumers. The decision owner reads the typed StageState above.
    runtime_config[TRANSITION_GATE_RESULT_KEY] = assessment.result
    runtime_config[TRANSITION_GATE_METADATA_KEY] = {
        "source_stage": assessment.source_stage,
        "target_stage": assessment.target_stage,
        "attempt": assessment.attempt,
    }
    return dict(runtime_config[TRANSITION_GATE_METADATA_KEY])


def begin_active_transition_gate_attempt(
    runtime_config: dict,
    stage_manager: Any,
    evaluation_result: Scores,
) -> ActiveTransitionGateAttempt:
    gate_context = getattr(stage_manager, "transition_consistency_gate_context", None)
    target_stage_name = getattr(gate_context, "target_stage", None)
    if target_stage_name is None:
        raise RuntimeError(
            "Active transition-consistency gate has no target stage context."
        )
    plan = plan_stage_transaction(stage_manager, target_stage_name)
    gate_result = stage_manager.evaluate_transition_consistency(evaluation_result)
    metadata = set_transition_gate_runtime(
        runtime_config,
        stage_manager,
        gate_result,
        target_stage_name=target_stage_name,
    )
    return ActiveTransitionGateAttempt(
        plan=plan,
        gate_result=gate_result,
        metadata=metadata,
    )


def begin_seed_transition_gate_attempt(
    runtime_config: dict,
    stage_manager: Any,
    plan: StageTransactionPlan,
    *,
    previous_stage_result: Scores,
    gate_seed_scores: Scores,
    artifact_root: Any,
    step: int,
) -> SeedTransitionGateAttempt:
    stage_manager.activate_transition_consistency_gate(
        target_stage=plan.target_stage_name,
        previous_stage_result=previous_stage_result,
        previous_stage_oligo=plan.source_oligo,
        gate_seed_scores=gate_seed_scores,
        artifact_root=artifact_root,
        activation_step=step,
    )
    gate_result = stage_manager.evaluate_transition_consistency(gate_seed_scores)
    metadata = set_transition_gate_runtime(
        runtime_config,
        stage_manager,
        gate_result,
        target_stage_name=plan.target_stage_name,
    )
    return SeedTransitionGateAttempt(
        plan=plan,
        gate_seed_scores=gate_seed_scores,
        gate_result=gate_result,
        metadata=metadata,
    )


def preserve_seed_transition_source(
    plan: StageTransactionPlan,
    *,
    previous_stage_result: Scores,
    out_dir: Any,
    step: int,
) -> PreservedSeedTransitionSource:
    from astrolabe.design.stage_transition import (
        build_transition_gate_artifact_root,
        snapshot_standard_scores,
    )

    artifact_root = build_transition_gate_artifact_root(
        out_dir=out_dir,
        step=step,
        source_stage=plan.source_stage_name,
        target_stage=plan.target_stage_name,
    )
    preserved_previous_stage_result = snapshot_standard_scores(
        previous_stage_result,
        output_dir=artifact_root / "source_stage",
    )
    return PreservedSeedTransitionSource(
        previous_stage_result=preserved_previous_stage_result,
        artifact_root=artifact_root,
    )


def begin_direct_stage_entry(
    stage_manager: Any,
    plan: StageTransactionPlan,
    *,
    previous_stage_result: Scores,
    evaluate_target: Callable[[], Scores],
    clone_result: Callable[[Scores], Scores],
) -> DirectStageEntryAttempt:
    if hasattr(stage_manager, "register_stage_entry_reference"):
        stage_manager.register_stage_entry_reference(
            target_stage=plan.target_stage_name,
            previous_stage_result=previous_stage_result,
            previous_stage_oligo=plan.source_oligo,
        )
    try:
        stage_manager.set_stage(plan.target_stage_name)
        if plan.needs_stage_reevaluation:
            evaluation_result = evaluate_target()
        else:
            evaluation_result = clone_result(previous_stage_result)
    except BaseException:
        rollback_direct_stage_entry(stage_manager, plan)
        raise
    return DirectStageEntryAttempt(
        plan=plan,
        evaluation_result=evaluation_result,
    )


def rollback_direct_stage_entry(stage_manager: Any, plan: StageTransactionPlan) -> None:
    if (
        plan.source_stage_name
        and getattr(stage_manager, "current_stage", None) != plan.source_stage_name
    ):
        stage_manager.set_stage(plan.source_stage_name)


def finish_direct_stage_entry_decision(
    stage_manager: Any,
    attempt: DirectStageEntryAttempt,
    *,
    previous_stage_result: Scores,
    evaluation_result: Scores,
    is_accepted: bool,
) -> DirectStageEntryDecision:
    if not is_accepted:
        rollback_direct_stage_entry(stage_manager, attempt.plan)
        return DirectStageEntryDecision(
            evaluation_result=previous_stage_result,
            is_accepted=False,
            entered_stage_name=attempt.plan.target_stage_name,
        )
    return DirectStageEntryDecision(
        evaluation_result=evaluation_result,
        is_accepted=True,
        entered_stage_name=attempt.plan.target_stage_name,
    )


def resolve_already_accepted_direct_stage_entry_decision(
    decision: DirectStageEntryDecision,
    *,
    recompute_last_score: Callable[[Scores], None],
) -> Scores:
    if decision.is_accepted:
        recompute_last_score(decision.evaluation_result)
    return decision.evaluation_result


def commit_accepted_transition_gate_attempt(
    runtime_config: dict,
    stage_manager: Any,
    attempt: ActiveTransitionGateAttempt | SeedTransitionGateAttempt,
) -> AcceptedTransitionGateCommit:
    target_stage_name = stage_manager.complete_transition_consistency_gate()
    if attempt.needs_target_reevaluation:
        clear_transition_gate_runtime(runtime_config)
    return AcceptedTransitionGateCommit(
        target_stage_name=target_stage_name,
        needs_target_reevaluation=attempt.needs_target_reevaluation,
    )


def mark_transition_gate_committed_stage(
    decisions: Any,
    step: int,
    stage_name: str,
) -> None:
    if hasattr(decisions, "stage_history"):
        decisions.stage_history[step] = stage_name
    for row in reversed(getattr(decisions, "row_history", []) or []):
        if int(row.get("step", -1)) == int(step):
            row["stage"] = stage_name
            return


def finish_active_transition_gate_decision(
    runtime_config: dict,
    stage_manager: Any,
    attempt: ActiveTransitionGateAttempt,
    *,
    step: int,
    evaluation_result: Scores,
    is_accepted: bool,
    decisions: Any,
) -> ActiveTransitionGateDecision:
    if not is_accepted:
        return ActiveTransitionGateDecision(
            evaluation_result=finish_rejected_active_transition_gate_attempt(
                runtime_config,
                stage_manager,
                evaluation_result,
            ),
            is_accepted=False,
        )

    commit = commit_accepted_transition_gate_attempt(
        runtime_config,
        stage_manager,
        attempt,
    )
    if not commit.needs_target_reevaluation:
        mark_transition_gate_committed_stage(
            decisions,
            step,
            commit.target_stage_name,
        )
    clear_transition_gate_runtime(runtime_config)
    return ActiveTransitionGateDecision(
        evaluation_result=evaluation_result,
        is_accepted=True,
        committed_stage_name=commit.target_stage_name,
        needs_target_reevaluation=commit.needs_target_reevaluation,
        should_dump_results=not commit.needs_target_reevaluation,
    )


def resolve_active_transition_gate_decision(
    decision: ActiveTransitionGateDecision,
    *,
    evaluate_target: Callable[[], Scores],
    recompute_last_score: Callable[[Scores], None],
    dump_results: Callable[[], None],
) -> Scores:
    if decision.needs_target_reevaluation:
        evaluation_result = evaluate_target()
        recompute_last_score(evaluation_result)
        return evaluation_result
    if decision.should_dump_results:
        dump_results()
    return decision.evaluation_result


def finish_seed_transition_gate_decision(
    runtime_config: dict,
    stage_manager: Any,
    attempt: SeedTransitionGateAttempt,
    *,
    evaluation_result: Scores,
    is_accepted: bool,
) -> SeedTransitionGateDecision:
    if not is_accepted:
        return SeedTransitionGateDecision(
            evaluation_result=finish_rejected_seed_transition_gate_attempt(
                runtime_config,
                stage_manager,
                evaluation_result,
            ),
            is_accepted=False,
        )

    commit = commit_accepted_transition_gate_attempt(
        runtime_config,
        stage_manager,
        attempt,
    )
    return SeedTransitionGateDecision(
        evaluation_result=evaluation_result,
        is_accepted=True,
        committed_stage_name=commit.target_stage_name,
        needs_target_reevaluation=commit.needs_target_reevaluation,
    )


def resolve_seed_transition_gate_decision(
    runtime_config: dict,
    decision: SeedTransitionGateDecision,
    *,
    evaluate_target: Callable[[], Scores],
    recompute_last_score: Callable[[Scores], None],
) -> Scores:
    if not decision.is_accepted:
        return decision.evaluation_result
    evaluation_result = decision.evaluation_result
    if decision.needs_target_reevaluation:
        evaluation_result = evaluate_target()
    recompute_last_score(evaluation_result)
    clear_transition_gate_runtime(runtime_config)
    return evaluation_result


def finish_rejected_seed_transition_gate_attempt(
    runtime_config: dict,
    stage_manager: Any,
    evaluation_result: Scores,
) -> Scores:
    clear_transition_gate_runtime(runtime_config, stage_manager)
    return stage_manager.current_transition_input_scores or evaluation_result


def finish_rejected_active_transition_gate_attempt(
    runtime_config: dict,
    stage_manager: Any,
    evaluation_result: Scores,
) -> Scores:
    if stage_manager.record_transition_consistency_gate_failure():
        evaluation_result = stage_manager.abort_transition_consistency_gate()
        clear_transition_gate_runtime(runtime_config, stage_manager)
        return evaluation_result
    evaluation_result = (
        stage_manager.current_transition_input_scores or evaluation_result
    )
    clear_transition_gate_runtime(runtime_config, stage_manager)
    return evaluation_result


def clear_transition_gate_runtime(
    runtime_config: dict,
    stage_manager: Any | None = None,
) -> None:
    runtime_config.pop(TRANSITION_GATE_RESULT_KEY, None)
    runtime_config.pop(TRANSITION_GATE_METADATA_KEY, None)
    if stage_manager is not None:
        stage_manager.clear_transition_consistency_gate_result()


@dataclass(frozen=True)
class StageEntryRequest:
    args: Any
    step: int
    scores: Scores
    decisions: Decisions
    loss_computer: LossEngine
    runtime_config: dict[str, Any]
    stage_manager: StageManager
    evaluate: Callable[..., Scores]
    journal: Any = None

    def __post_init__(self):
        if not isinstance(self.scores, Scores):
            raise TypeError("Stage entry requires canonical Scores")


@dataclass(frozen=True)
class StageEntryResult:
    scores: Scores | None
    source_stage: str | None
    committed_stage: str | None


def _clone_eval_result(eval_result):
    if hasattr(eval_result, "clone"):
        return eval_result.clone()
    return eval_result


def reevaluate_stage(
    *,
    args,
    evaluate,
    journal=None,
    stage_manager,
    stage_state: StageState,
    runtime_config: dict,
    step: int,
    oligo: list[str],
    loss_computer: LossEngine | None = None,
):
    if not isinstance(stage_state, StageState):
        raise TypeError("Stage reevaluation requires the resolved StageState")
    stage_name = stage_state.stage_name
    scope = journal.execution_stage(stage_name) if journal is not None else nullcontext()
    with scope:
        return evaluate(
            args,
            stage_manager.resolve_state_evaluator_instance(stage_state),
            runtime_config,
            step,
            oligo,
            loss_computer=loss_computer,
        )


def _handle_transition_gate_stage_entry(
    *,
    args,
    evaluate,
    journal=None,
    step: int,
    decisions: Decisions,
    loss_computer: LossEngine,
    runtime_config: dict,
    stage_manager,
    stage_entry,
):
    transition_plan = stage_entry.plan
    previous_stage_result = stage_entry.previous_stage_result
    transition_runtime = stage_entry.decision_runtime(runtime_config)
    target_stage_name = transition_plan.target_stage_name

    preserved_source = preserve_seed_transition_source(
        transition_plan,
        previous_stage_result=previous_stage_result,
        out_dir=resolve_runtime_context().runtime_resources.out_dir,
        step=step,
    )
    if transition_plan.needs_stage_reevaluation:
        scope = journal.execution_stage(target_stage_name) if journal is not None else nullcontext()
        with scope:
            evaluation_result = evaluate(
                args,
                stage_manager.resolve_transition_consistency_gate_evaluator_instance(
                    target_stage_name
                ),
                transition_runtime,
                step,
                transition_plan.target_oligo,
            )
    else:
        evaluation_result = _clone_eval_result(previous_stage_result)

    gate_attempt = begin_seed_transition_gate_attempt(
        transition_runtime,
        stage_manager,
        transition_plan,
        previous_stage_result=preserved_source.previous_stage_result,
        gate_seed_scores=evaluation_result,
        artifact_root=preserved_source.artifact_root,
        step=step,
    )
    gate_result = gate_attempt.gate_result
    metadata = gate_attempt.metadata
    if gate_result.passed:
        if passes_stage_entry_acceptance_gate(
            eval_result=evaluation_result,
            runtime_config=transition_runtime,
            loss_computer=loss_computer,
        ):
            logging.info(
                "step=%s transition_consistency_gate seed_pass score=%.5f threshold=%.5f source_stage=%s target_stage=%s",
                step,
                float(getattr(gate_result, "score", 0.0)),
                float(getattr(gate_result, "threshold", 0.0)),
                metadata["source_stage"],
                metadata["target_stage"],
            )
            seed_decision = finish_seed_transition_gate_decision(
                transition_runtime,
                stage_manager,
                gate_attempt,
                evaluation_result=evaluation_result,
                is_accepted=True,
            )
            evaluation_result = resolve_seed_transition_gate_decision(
                transition_runtime,
                seed_decision,
                evaluate_target=lambda: reevaluate_stage(
                    evaluate=evaluate, journal=journal,
                    args=args,
                    stage_manager=stage_manager,
                    stage_state=transition_plan.target_stage_state,
                    runtime_config=transition_runtime,
                    step=step,
                    oligo=transition_plan.target_oligo,
                    loss_computer=loss_computer,
                ),
                recompute_last_score=lambda target_result: decisions.recompute_last_score(
                    loss_computer,
                    transition_runtime,
                    target_result,
                ),
            )
        else:
            logging.info(
                "step=%s transition_consistency_gate seed_reject reason=acceptance_gate score=%.5f threshold=%.5f source_stage=%s target_stage=%s",
                step,
                float(getattr(gate_result, "score", 0.0)),
                float(getattr(gate_result, "threshold", 0.0)),
                metadata["source_stage"],
                metadata["target_stage"],
            )
            seed_decision = finish_seed_transition_gate_decision(
                transition_runtime,
                stage_manager,
                gate_attempt,
                evaluation_result=evaluation_result,
                is_accepted=False,
            )
            evaluation_result = seed_decision.evaluation_result
    else:
        seed_decision = finish_seed_transition_gate_decision(
            transition_runtime,
            stage_manager,
            gate_attempt,
            evaluation_result=evaluation_result,
            is_accepted=False,
        )
        evaluation_result = seed_decision.evaluation_result

    return evaluation_result


def _handle_direct_stage_entry(
    *,
    args,
    evaluate,
    journal=None,
    step: int,
    decisions: Decisions,
    loss_computer: LossEngine,
    runtime_config: dict,
    stage_manager,
    stage_entry,
    source_evaluation_result,
):
    transition_plan = stage_entry.plan
    previous_stage_result = stage_entry.previous_stage_result
    transition_runtime = stage_entry.decision_runtime(runtime_config)
    direct_attempt = begin_direct_stage_entry(
        stage_manager,
        transition_plan,
        previous_stage_result=previous_stage_result,
        evaluate_target=lambda: reevaluate_stage(
                    evaluate=evaluate, journal=journal,
            args=args,
            stage_manager=stage_manager,
            stage_state=transition_plan.target_stage_state,
            runtime_config=runtime_config,
            step=step,
            oligo=transition_plan.target_oligo,
            loss_computer=loss_computer,
        ),
        clone_result=_clone_eval_result,
    )
    evaluation_result = direct_attempt.evaluation_result
    direct_decision = finish_direct_stage_entry_decision(
        stage_manager,
        direct_attempt,
        previous_stage_result=previous_stage_result,
        evaluation_result=evaluation_result,
        is_accepted=passes_stage_entry_acceptance_gate(
            eval_result=evaluation_result,
            runtime_config=transition_runtime,
            loss_computer=loss_computer,
        ),
    )
    if not direct_decision.is_accepted:
        # The transaction cloned the source before trying the target. On
        # rollback that clone is not a new evaluation of the accepted parent.
        return source_evaluation_result
    return resolve_already_accepted_direct_stage_entry_decision(
        direct_decision,
        recompute_last_score=lambda result: decisions.recompute_last_score(
            loss_computer,
            transition_runtime,
            result,
        ),
    )


def enter_stage(request: StageEntryRequest) -> StageEntryResult:
    args, step, evaluation_result = request.args, request.step, request.scores
    decisions, loss_computer = request.decisions, request.loss_computer
    runtime_config, stage_manager = request.runtime_config, request.stage_manager
    evaluate, journal = request.evaluate, request.journal
    source_stage = getattr(stage_manager, "current_stage", None)
    transaction = None
    error_type = None
    try:
        transaction = begin_stage_entry_transaction(
            stage_manager,
            evaluation_result,
            loss_computer,
            clone_result=_clone_eval_result,
        )
        if transaction is None:
            return StageEntryResult(None, source_stage, source_stage)

        if transaction.target_stage_has_gate:
            scores = _handle_transition_gate_stage_entry(
                evaluate=evaluate, journal=journal,
                args=args,
                step=step,
                decisions=decisions,
                loss_computer=loss_computer,
                runtime_config=runtime_config,
                stage_manager=stage_manager,
                stage_entry=transaction,
            )

            return StageEntryResult(scores, source_stage, stage_manager.current_stage)

        scores = _handle_direct_stage_entry(
            evaluate=evaluate, journal=journal,
            args=args,
            step=step,
            decisions=decisions,
            loss_computer=loss_computer,
            runtime_config=runtime_config,
            stage_manager=stage_manager,
            stage_entry=transaction,
            source_evaluation_result=evaluation_result,
        )
        return StageEntryResult(scores, source_stage, stage_manager.current_stage)
    except BaseException as exc:
        error_type = type(exc).__name__
        raise
    finally:
        if journal is not None:
            try:
                assessments = getattr(decisions, "assessments", ()) or ()
                journal.transitions.append({
                    "step": int(step), "source_stage": source_stage,
                    "target_stage": getattr(transaction, "target_stage_name", None),
                    "committed_stage_after": getattr(stage_manager, "current_stage", None),
                    "gate_active_after": getattr(stage_manager, "transition_consistency_gate_context", None) is not None,
                    "accepted_step": getattr(decisions, "last_accepted", None),
                    "accepted_revision": assessments[-1].accepted_revision if assessments else None,
                    "error_type": error_type,
                })
            except Exception as exc:
                journal.record_error("stage_entry_observation", exc)
                logger.exception("Could not observe stage entry; scientific outcome is preserved")
