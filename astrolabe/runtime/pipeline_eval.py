"""Evaluation orchestration, work-item scheduling, observability, and initial loading helpers."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, fields
import json
import logging
import os
import pathlib
import sys
import time
from typing import Any, Dict
from uuid import uuid4

from astrolabe.core.folding_input import snapshot_folding_inputs
from astrolabe.core.runtime_context import (
    resolve_runtime_context,
)
from astrolabe.design.native_flow import native_phase
from astrolabe.evaluators.contract import EvaluationRequest
from astrolabe.evaluators.evidence import (
    attach_evaluation_records,
    observe_evaluation_inputs,
)
from astrolabe.evaluators.scores import Scores
from astrolabe.evaluators.structure_output import publish_source_structures
from astrolabe.evaluators.utils import ComplexPoses
from astrolabe.losses.base import LossEngine
from astrolabe.runtime.pipeline_logging import (
    _current_stage_name,
    _evaluation_journal,
    _evaluator_event_alias,
    _execution_stage_name,
    _format_oligo_names,
    _proposal_input_identity,
    _proposal_slot,
    _proposal_work_item_identities,
    _proposal_work_item_identity,
    _record_proposal_evaluation,
    timer,
)
from astrolabe.runtime.pipeline_outputs import (
    _cpu_postprocess_workers,
    _evaluation_artifact_summary,
    _evaluation_result_event_fields,
    _merge_standard_scores,
    _overlap_cpu_postprocess_enabled,
    _post_eval_hook_config,
    _should_evaluate_oligomers_incrementally as _outputs_should_evaluate_oligomers_incrementally,
    apply_post_eval_hooks,
    ensure_evaluation_complex_poses,
    evaluation_result_needs_complex_poses,
    finalize_evaluation_result,
    init_pyrosetta_runtime,
    needs_sample_loss_evidence,
)
from astrolabe.runtime.pipeline_setup import (
    _ACTIVE_PIPELINE_HOOKS,
    _context_scope,
    _hook,
    _hooks_scope,
    _resolve_hooks,
)
from astrolabe.runtime.runtime_support import ordered_cpu_overlap
from astrolabe.utils.base import (
    construct_standard_input,
    make_evaluation_runtime_config,
)
from astrolabe.utils.log_events import event_span, log_event


logger = logging.getLogger(__name__)

# Unified canonical pipeline hook ContextVar shared with pipeline_setup and pipeline_driver.
_ACTIVE_EVAL_HOOKS = _ACTIVE_PIPELINE_HOOKS


def _ensure_evaluation_complex_poses(
    args,
    evaluation_result,
    loss_computer: LossEngine | None = None,
    *,
    runtime_context=None,
    hooks=None,
):
    active_hooks = _resolve_hooks(hooks)
    init_fn = _hook(active_hooks, "_init_pyrosetta_runtime", init_pyrosetta_runtime)
    poses_cls = _hook(active_hooks, "ComplexPoses", ComplexPoses)
    needs_fn = _hook(
        active_hooks,
        "_evaluation_result_needs_complex_poses",
        evaluation_result_needs_complex_poses,
    )
    return ensure_evaluation_complex_poses(
        args,
        evaluation_result,
        loss_computer,
        init_pyrosetta_fn=None if init_fn is init_pyrosetta_runtime else init_fn,
        complex_poses_cls=poses_cls,
        needs_complex_poses_fn=(
            None if needs_fn is evaluation_result_needs_complex_poses else needs_fn
        ),
        runtime_context=runtime_context,
    )


def _finalize_evaluation_result(
    args,
    evaluation_result,
    loss_computer: LossEngine | None = None,
    *,
    runtime_context=None,
    hooks=None,
):
    with _context_scope(runtime_context), _hooks_scope(hooks):
        active_hooks = _resolve_hooks(hooks)
        ensure_fn = _hook(
            active_hooks, "_ensure_evaluation_complex_poses", _ensure_evaluation_complex_poses
        )
        return finalize_evaluation_result(
            args,
            evaluation_result,
            loss_computer,
            ensure_complex_poses_fn=ensure_fn,
            runtime_context=runtime_context,
        )


def _apply_post_eval_hooks(
    args,
    evaluation_result,
    *,
    runtime_config: Dict,
    loss_computer: LossEngine | None = None,
    evaluator=None,
    runtime_context=None,
    hooks=None,
):
    active_hooks = _resolve_hooks(hooks)
    hook_cfg_fn = _hook(active_hooks, "_post_eval_hook_config", _post_eval_hook_config)
    init_fn = _hook(active_hooks, "_init_pyrosetta_runtime", init_pyrosetta_runtime)
    return apply_post_eval_hooks(
        args,
        evaluation_result,
        runtime_config=runtime_config,
        loss_computer=loss_computer,
        evaluator=evaluator,
        post_eval_hook_config_fn=hook_cfg_fn,
        init_pyrosetta_fn=None if init_fn is init_pyrosetta_runtime else init_fn,
        runtime_context=runtime_context,
    )


def _should_evaluate_oligomers_incrementally(
    args,
    oligo_names: list[str] | None,
    loss_computer: LossEngine | None,
    *,
    hooks=None,
) -> bool:
    active_hooks = _resolve_hooks(hooks)
    hook_cfg_fn = _hook(active_hooks, "_post_eval_hook_config", _post_eval_hook_config)
    return _outputs_should_evaluate_oligomers_incrementally(
        args,
        oligo_names,
        loss_computer,
        post_eval_hook_config_fn=hook_cfg_fn,
    )


@dataclass(frozen=True)
class EvaluationWorkItem:
    """Main-loop evaluator work item with stable work/result mapping."""

    item_id: str
    step: int
    stage: str | None
    evaluator_alias: str | None
    evaluator: Any
    oligo_names: list[str] | None
    inputs: Dict
    runtime_config: Dict
    detail: str
    sample_loss: bool = False


@dataclass(frozen=True)
class EvaluationResultItem:
    work_item: EvaluationWorkItem
    evaluation_result: Any


def _evaluation_item_id(*, step: int, oligo_names: list[str] | None) -> str:
    label = _format_oligo_names(oligo_names) or "all"
    return f"step:{int(step)}:{label}"


def _build_evaluation_work_items(
    args,
    evaluator: Any,
    runtime_config: Dict,
    step: int,
    oligo_names: list[str] | None,
    loss_computer: LossEngine | None,
    *,
    sequence_overrides=None,
    stage_override=None,
    runtime_context=None,
    hooks=None,
) -> list[EvaluationWorkItem]:
    with _context_scope(runtime_context), _hooks_scope(hooks):
        active_hooks = _resolve_hooks(hooks)
        alias_fn = _hook(active_hooks, "_evaluator_event_alias", _evaluator_event_alias)
        stage_fn = _hook(active_hooks, "_current_stage_name", _current_stage_name)
        incremental_fn = _hook(
            active_hooks,
            "_should_evaluate_oligomers_incrementally",
            _should_evaluate_oligomers_incrementally,
        )
        construct_input_fn = _hook(
            active_hooks, "construct_standard_input", construct_standard_input
        )
        make_runtime_fn = _hook(
            active_hooks, "make_evaluation_runtime_config", make_evaluation_runtime_config
        )
        needs_sample_loss_fn = _hook(
            active_hooks, "_needs_sample_loss_evidence", needs_sample_loss_evidence
        )

        evaluator_alias = None if evaluator is None else alias_fn(evaluator)
        stage = stage_fn() if stage_override is None else stage_override
        if incremental_fn(args, oligo_names, loss_computer):
            work_items = []
            for oligo_name in list(oligo_names or []):
                item_oligos = [str(oligo_name)]
                inputs = construct_input_fn(
                    item_oligos, args.seed, sequence_overrides=sequence_overrides,
                )
                one_runtime = make_runtime_fn(
                    step,
                    inputs,
                    dict(runtime_config),
                )
                work_items.append(
                    EvaluationWorkItem(
                        item_id=_evaluation_item_id(step=step, oligo_names=item_oligos),
                        step=int(step),
                        stage=stage,
                        evaluator_alias=evaluator_alias,
                        evaluator=evaluator,
                        oligo_names=item_oligos,
                        inputs=inputs,
                        runtime_config=one_runtime,
                        detail="incremental",
                        sample_loss=needs_sample_loss_fn(loss_computer, inputs),
                    )
                )
            return work_items

        inputs = construct_input_fn(
            oligo_names, args.seed, sequence_overrides=sequence_overrides,
        )
        work_runtime = make_runtime_fn(step, inputs, runtime_config)
        return [
            EvaluationWorkItem(
                item_id=_evaluation_item_id(step=step, oligo_names=oligo_names),
                step=int(step),
                stage=stage,
                evaluator_alias=evaluator_alias,
                evaluator=evaluator,
                oligo_names=None if oligo_names is None else list(oligo_names),
                inputs=inputs,
                runtime_config=work_runtime,
                detail="step",
                sample_loss=needs_sample_loss_fn(loss_computer, inputs),
            )
        ]


def _execute_evaluation_work_item(
    work_item: EvaluationWorkItem,
    *,
    capture=None,
    evaluate=None,
    runtime_context=None,
    hooks=None,
) -> EvaluationResultItem:
    with _context_scope(runtime_context), _hooks_scope(hooks):
        active_hooks = _resolve_hooks(hooks)
        evaluate_fn = (
            _hook(active_hooks, "_evaluate_with_observability", _evaluate_with_observability)
            if evaluate is None
            else evaluate
        )
        result = evaluate_fn(
            work_item.evaluator,
            work_item.inputs,
            work_item.runtime_config,
            step=work_item.step,
            oligo_names=work_item.oligo_names,
            detail=work_item.detail,
            sample_loss=work_item.sample_loss,
            capture=capture,
        )
        return EvaluationResultItem(work_item=work_item, evaluation_result=result)


def _finalize_evaluation_result_item(
    args,
    result_item: EvaluationResultItem,
    loss_computer: LossEngine | None,
    *,
    runtime_context=None,
    hooks=None,
) -> EvaluationResultItem:
    with _context_scope(runtime_context), _hooks_scope(hooks):
        active_hooks = _resolve_hooks(hooks)
        apply_hooks_fn = _hook(
            active_hooks, "_apply_post_eval_hooks", _apply_post_eval_hooks
        )
        finalize_fn = _hook(
            active_hooks, "_finalize_evaluation_result", _finalize_evaluation_result
        )
        evaluation_result = apply_hooks_fn(
            args,
            result_item.evaluation_result,
            runtime_config=result_item.work_item.runtime_config,
            loss_computer=loss_computer,
            evaluator=result_item.work_item.evaluator,
        )
        evaluation_result = finalize_fn(
            args,
            evaluation_result,
            loss_computer,
        )
        return EvaluationResultItem(
            work_item=result_item.work_item,
            evaluation_result=evaluation_result,
        )


def _merge_evaluation_result_items(
    result_items: list[EvaluationResultItem],
    *,
    hooks=None,
) -> Any:
    results = [item.evaluation_result for item in result_items]
    if len(results) == 1:
        return results[0]
    active_hooks = _resolve_hooks(hooks)
    merge_fn = _hook(active_hooks, "_merge_standard_scores", _merge_standard_scores)
    return merge_fn(results)


def _execute_evaluation_work_items(
    args,
    work_items: list[EvaluationWorkItem],
    loss_computer: LossEngine | None,
    *,
    capture=None,
    runtime_context=None,
    hooks=None,
) -> list[EvaluationResultItem]:
    if capture is not None and len(work_items) != 1:
        raise ValueError("Durable frozen prediction requires one complete evaluation request")
    with _context_scope(runtime_context), _hooks_scope(hooks):
        active_hooks = _resolve_hooks(hooks)
        execute_item_fn = _hook(
            active_hooks, "_execute_evaluation_work_item", _execute_evaluation_work_item
        )
        finalize_item_fn = _hook(
            active_hooks,
            "_finalize_evaluation_result_item",
            _finalize_evaluation_result_item,
        )
        overlap_enabled_fn = _hook(
            active_hooks,
            "_overlap_cpu_postprocess_enabled",
            _overlap_cpu_postprocess_enabled,
        )
        if not overlap_enabled_fn(args, work_items):
            return [
                finalize_item_fn(
                    args,
                    execute_item_fn(work_item, capture=capture),
                    loss_computer,
                )
                for work_item in work_items
            ]

        workers_fn = _hook(
            active_hooks, "_cpu_postprocess_workers", _cpu_postprocess_workers
        )
        overlap_fn = _hook(active_hooks, "ordered_cpu_overlap", ordered_cpu_overlap)
        return overlap_fn(
            work_items,
            execute_item_fn,
            lambda item: finalize_item_fn(args, item, loss_computer),
            max_workers=workers_fn(args, work_items),
        )


def _evaluate_with_observability(
    evaluator,
    inputs,
    runtime_config,
    *,
    runtime_context=None,
    hooks=None,
    **kwargs,
):
    with _context_scope(runtime_context), _hooks_scope(hooks):
        active_hooks = _resolve_hooks(hooks)
        source = getattr(evaluator, "candidate_source", None)
        if evaluator is None or source is not None:
            from astrolabe.design.native_core_prediction import evaluate_candidate_source

            if kwargs.get("capture") is not None or kwargs.get("sample_loss"):
                raise ValueError("A candidate source cannot supply prediction sample evidence")
            if runtime_config.get("publish_hipae_pae"):
                raise ValueError("A candidate source cannot supply HiPAE prediction evidence")
            observe_inputs_fn = _hook(
                active_hooks, "observe_evaluation_inputs", observe_evaluation_inputs
            )
            stage_fn = _hook(active_hooks, "_current_stage_name", _current_stage_name)
            record_proposal_fn = _hook(
                active_hooks, "_record_proposal_evaluation", _record_proposal_evaluation
            )
            publish_structures_fn = _hook(
                active_hooks, "publish_source_structures", publish_source_structures
            )
            slot = _proposal_slot(runtime_config)
            input_identity = None
            try:
                if slot is not None:
                    input_identity = _proposal_input_identity(
                        observe_inputs_fn(inputs),
                        inputs,
                        evaluator=evaluator,
                        stage=stage_fn(),
                        step=kwargs["step"],
                    )
                    resolve_runtime_context(runtime_context).components.proposal_supply.verify_evaluator_input(
                        slot["slot_id"], input_identity,
                    )
                if source is None:
                    scores = evaluate_candidate_source(
                        None,
                        EvaluationRequest(inputs, runtime_config),
                        step=kwargs["step"],
                    )
                else:
                    with event_span(
                        logger=logger,
                        component="structure_source",
                        alias=source.producer,
                        stage=stage_fn(),
                        step=kwargs["step"],
                        oligo=_format_oligo_names(list(inputs)),
                        detail=kwargs.get("detail"),
                    ) as span:
                        scores = evaluate_candidate_source(
                            source,
                            EvaluationRequest(inputs, runtime_config),
                            step=kwargs["step"],
                        )
                        publish_structures_fn(
                            scores,
                            resolve_runtime_context(runtime_context).runtime_resources.out_dir,
                            step=kwargs["step"],
                        )
                        span.finish(
                            artifact=_evaluation_artifact_summary(scores),
                            result="retained_structures",
                            artifact_count=len(scores.artifacts.sources),
                            sample_count=len(scores.artifacts.samples),
                        )
            except Exception as exc:
                record_proposal_fn(
                    runtime_config, status="failed", input_identity=input_identity, error=exc,
                )
                raise
            record_proposal_fn(
                runtime_config, status="evaluated", input_identity=input_identity,
            )
            return scores
        predict_fn = _hook(
            active_hooks, "_predict_with_observability", _predict_with_observability
        )
        return predict_fn(evaluator, inputs, runtime_config, **kwargs)


@native_phase("prediction")
def _predict_with_observability(*args, **kwargs):
    observe_fn = _hook(_resolve_hooks(None), "_observe_evaluation", _observe_evaluation)
    return observe_fn(*args, **kwargs)


def _observe_evaluation(
    evaluator: Any,
    inputs: Dict,
    runtime_config: Dict,
    *,
    step: int,
    oligo_names: list[str] | None,
    detail: str,
    sample_loss: bool = False,
    capture=None,
    confidence_data=None,
    native_request=None,
    proposal_group=None,
    runtime_context=None,
    hooks=None,
) -> Any:
    with _context_scope(runtime_context), _hooks_scope(hooks):
        active_hooks = _resolve_hooks(hooks)
        from astrolabe.evaluators.aggregation import EvaluatorGroup

        if isinstance(evaluator, EvaluatorGroup):
            if (
                sample_loss
                or capture is not None
                or confidence_data is not None
            ):
                raise ValueError(
                    "Multi-Evaluator execution does not support sample Loss or frozen-confidence "
                    "capture; refusing before dispatch"
                )
            from astrolabe.design.native_flow import native_group_score_capture
            from astrolabe.evaluators.aggregation import ConfirmedMemberFailure

            slot = _proposal_slot(runtime_config)
            input_identity = None
            if slot is not None:
                if not evaluator.supports_current_proposal_slot:
                    raise ValueError("Evaluator group is not qualified to consume the current proposal slot")
                input_identity = _proposal_input_identity(
                    observe_evaluation_inputs(inputs), inputs, evaluator=evaluator,
                    stage=evaluator.stage, step=step,
                )
                resolve_runtime_context(runtime_context).components.proposal_supply.verify_evaluator_input(
                    slot["slot_id"], input_identity
                )

            observe_fn = _hook(active_hooks, "_observe_evaluation", _observe_evaluation)
            try:
                group_scores = evaluator.evaluate(
                    inputs,
                    runtime_config,
                    score_capture=native_group_score_capture(),
                    dispatch=lambda member, request: observe_fn(
                        member, request.inputs, request.runtime_config,
                        step=step, oligo_names=oligo_names, detail=detail,
                        native_request=request, **({"proposal_group": evaluator} if slot is not None else {}),
                    ),
                )
            except ConfirmedMemberFailure as error:
                if slot is not None:
                    _record_proposal_evaluation(runtime_config, status="failed",
                                                input_identity=input_identity, error=error)
                raise
            from astrolabe.design.native_flow import native_bind_live_scores

            native_bind_live_scores(group_scores, group_scores.group_request_id())
            if slot is not None:
                _record_proposal_evaluation(runtime_config, status="evaluated",
                                            input_identity=input_identity,
                                            invocation_id=group_scores.group_request_id())
                journal = _hook(active_hooks, "_evaluation_journal", _evaluation_journal)()
                if journal is not None:
                    journal.record_group_slot(slot, evaluator.aliases, input_identity, group_scores)
            return group_scores
        outgoing = snapshot_folding_inputs(inputs)
        # The factory assigns the configured alias. Take it from this dispatch,
        # not from the active stage or the fallback event label.
        evaluator_alias = getattr(evaluator, "alias", None)
        committed_stage = _hook(active_hooks, "_current_stage_name", _current_stage_name)()
        execution_stage = _hook(active_hooks, "_execution_stage_name", _execution_stage_name)()
        backend_alias = _hook(
            active_hooks, "_evaluator_event_alias", _evaluator_event_alias
        )(evaluator)
        journal = _hook(active_hooks, "_evaluation_journal", _evaluation_journal)()
        observe_inputs_fn = _hook(
            active_hooks, "observe_evaluation_inputs", observe_evaluation_inputs
        )
        attach_records_fn = _hook(
            active_hooks, "attach_evaluation_records", attach_evaluation_records
        )
        record_proposal_fn = _hook(
            active_hooks, "_record_proposal_evaluation", _record_proposal_evaluation
        )
        observations = None
        invocation = None
        slot = _proposal_slot(runtime_config)
        input_identity = None
        publish_hipae_pae = bool(runtime_config.get("publish_hipae_pae"))
        if journal is not None or evaluator_alias or publish_hipae_pae or slot is not None:
            try:
                observations = observe_inputs_fn(outgoing)
                if slot is not None:
                    input_identity = _proposal_input_identity(
                        observations,
                        outgoing,
                        evaluator=proposal_group if proposal_group is not None else evaluator,
                        stage=committed_stage,
                        step=step,
                    )
                    resolve_runtime_context(runtime_context).components.proposal_supply.verify_evaluator_input(
                        slot["slot_id"], input_identity,
                    )
                if journal is not None:
                    invocation = journal.begin(
                        step=step,
                        committed_stage=committed_stage,
                        execution_stage=execution_stage,
                        backend_alias=backend_alias,
                        inputs=observations,
                        speculative=False,
                        proposal_slot_id=None if slot is None else slot["slot_id"],
                        proposal_input_identity=input_identity,
                        **({"group_request_id": native_request.request_id} if proposal_group is not None else {}),
                    )
            except Exception as exc:
                if journal is not None:
                    journal.record_error("begin_evaluation_observation", exc)
                if slot is not None or native_request is not None:
                    record_proposal_fn(
                        runtime_config,
                        status="failed",
                        input_identity=input_identity,
                        error=exc,
                    )
                    raise
                logger.exception("Could not observe evaluator input; evaluation continues")
        with event_span(
            logger=logger,
            component="evaluator",
            alias=backend_alias,
            stage=committed_stage,
            step=step,
            oligo=_format_oligo_names(oligo_names),
            detail=detail,
        ) as span:
            try:
                if capture is not None:
                    if publish_hipae_pae:
                        raise ValueError(
                            "Durable frozen prediction cannot supply live HiPAE matrices"
                        )
                    evaluation_result = capture(evaluator, outgoing, runtime_config)
                elif confidence_data is not None and not (sample_loss or publish_hipae_pae):
                    from astrolabe.design.default_confidence import (
                        capture_trajectory_confidence,
                    )

                    evaluation_result = capture_trajectory_confidence(
                        evaluator,
                        outgoing,
                        runtime_config,
                        request_id=(
                            invocation.invocation_id if invocation is not None else uuid4().hex
                        ),
                        data=confidence_data,
                    )
                else:
                    from astrolabe.design.native_core_prediction import evaluate_live_core

                    request = native_request or EvaluationRequest(
                        outgoing,
                        runtime_config,
                        request_id=(
                            invocation.invocation_id if invocation is not None else uuid4().hex
                        ),
                    )
                    if native_request is None:
                        core = evaluate_live_core(evaluator, request, sample_loss=sample_loss)
                    else:
                        from astrolabe.evaluators.aggregation import member_failure_boundary

                        with member_failure_boundary(evaluator, request):
                            core = evaluate_live_core(evaluator, request, sample_loss=sample_loss)
                    # Consume the receipt before projecting its canonical Scores.
                    log_event(
                        logger=logger,
                        level=logging.INFO,
                        event="core_evaluation",
                        component="evaluator",
                        alias=backend_alias,
                        stage=committed_stage,
                        step=step,
                        request_id=core.request_id,
                        result_type=type(core).__name__,
                        score_type=type(core.scores).__name__,
                        condition_receipts=json.dumps([
                            {
                                "state": receipt.state,
                                "index": receipt.index,
                                "feature": receipt.feature.value,
                                "status": receipt.status,
                                "detail": receipt.detail,
                            }
                            for receipt in core.condition_receipts
                        ]),
                        dispatch_receipts=json.dumps(
                            [
                                {
                                    field.name: getattr(receipt, field.name)
                                    for field in fields(receipt)
                                }
                                for receipt in core.dispatch_receipts
                            ],
                            default=str,
                        ),
                        samples=json.dumps([
                            {
                                "state": prediction.state,
                                "selected": (
                                    str(prediction.selected)
                                    if prediction.selected is not None
                                    else None
                                ),
                                "native_keys": [
                                    str(sample.key) for sample in prediction.samples
                                ],
                            }
                            for prediction in core.predictions
                        ]),
                    )
                    evaluation_result = core.scores
            except BaseException as exc:
                if invocation is not None:
                    journal.finish(invocation, error=exc)
                if proposal_group is None:
                    record_proposal_fn(
                        runtime_config, status="failed", input_identity=input_identity,
                        invocation_id=None if invocation is None else invocation.invocation_id, error=exc,
                    )
                raise
            if isinstance(evaluation_result, Scores) and observations is not None:
                try:
                    af3_module = (
                        sys.modules.get("astrolabe.evaluators.alphafold3")
                        if publish_hipae_pae
                        else None
                    )
                    af3_evaluator = getattr(af3_module, "AlphaFold3Evaluator", ())
                    af3_output_dir = (
                        pathlib.Path(evaluator.output_dir)
                        if isinstance(evaluator, af3_evaluator)
                        else None
                    )
                    attach_records_fn(
                        evaluation_result,
                        observations,
                        invocation_id=(
                            invocation.invocation_id if invocation is not None
                            else native_request.request_id if native_request is not None else uuid4().hex
                        ),
                        step=step,
                        committed_stage=committed_stage,
                        execution_stage=execution_stage,
                        backend_alias=backend_alias,
                        evaluator_alias=evaluator_alias,
                        publish_hipae_pae=publish_hipae_pae,
                        af3_output_dir=af3_output_dir,
                    )
                except Exception as exc:
                    if journal is not None:
                        journal.record_error("attach_evaluation_records", exc, invocation)
                    if native_request is not None:
                        if invocation is not None:
                            journal.finish(invocation, error=exc)
                        raise
                    logger.exception(
                        "Could not attach evaluator evidence; returning scientific result"
                    )
            if invocation is not None:
                journal.finish(invocation, result=evaluation_result)
            if proposal_group is None:
                record_proposal_fn(
                    runtime_config, status="evaluated", input_identity=input_identity,
                    invocation_id=None if invocation is None else invocation.invocation_id,
                )
            span.finish(
                artifact=_evaluation_artifact_summary(evaluation_result),
                **_evaluation_result_event_fields(evaluation_result),
            )
            return evaluation_result


@timer("evaluation")
def perform_evaluation(
    args,
    evaluator,
    runtime_config: Dict,
    step: int,
    oligo_names: list[str] = None,
    loss_computer: LossEngine | None = None,
    *,
    capture=None,
    runtime_context=None,
    hooks=None,
) -> Any:
    """Perform evaluation for a given step."""
    with _context_scope(runtime_context), _hooks_scope(hooks):
        active_hooks = _resolve_hooks(hooks)
        build_fn = _hook(
            active_hooks, "_build_evaluation_work_items", _build_evaluation_work_items
        )
        execute_fn = _hook(
            active_hooks, "_execute_evaluation_work_items", _execute_evaluation_work_items
        )
        merge_fn = _hook(
            active_hooks, "_merge_evaluation_result_items", _merge_evaluation_result_items
        )
        work_items = build_fn(
            args,
            evaluator,
            runtime_config,
            step,
            oligo_names,
            loss_computer,
        )
        from .evaluator_journal import local_evaluation
        with local_evaluation(getattr(args, "out_dir", None), step):
            result_items = execute_fn(args, work_items, loss_computer, capture=capture)
        return merge_fn(result_items)


def _evaluate_trajectory_proposal(
    args,
    supply,
    stage_manager,
    runtime_config,
    step,
    loss_computer,
    *,
    runtime_context=None,
    hooks=None,
):
    with _context_scope(runtime_context), _hooks_scope(hooks):
        active_hooks = _resolve_hooks(hooks)
        from astrolabe.config.mutator_config import ProposalBatchConfig

        build_fn = _hook(
            active_hooks, "_build_evaluation_work_items", _build_evaluation_work_items
        )
        execute_fn = _hook(
            active_hooks, "_execute_evaluation_work_items", _execute_evaluation_work_items
        )
        merge_fn = _hook(
            active_hooks, "_merge_evaluation_result_items", _merge_evaluation_result_items
        )

        settings = ProposalBatchConfig.parse(args.mutator.proposal_batch)
        evaluator = stage_manager.current_evaluator
        oligos = stage_manager.current_oligo
        if (
            settings.dispatch_count > 1
            and evaluator is not None
            and not evaluator.supports_candidate_input_preparation
        ):
            raise ValueError(
                "Current Evaluator does not support mutator.proposal_batch.dispatch_count > 1"
            )
        slot = _proposal_slot(runtime_config)
        if slot is None:
            raise RuntimeError("Trajectory Evaluator has no bound proposal supply slot")
        prepared = supply.evaluations.pop(step, None)
        if prepared is not None and prepared["slot_id"] == slot["slot_id"]:
            work_items = prepared["work_items"]
            if prepared["input_identity"] != _proposal_work_item_identity(work_items):
                raise RuntimeError(
                    f"Prepared Evaluator slot changed before dispatch: {slot['slot_id']}"
                )
        else:
            if prepared is not None:
                raise RuntimeError(
                    f"Prepared Evaluator slot does not match current proposal: {slot['slot_id']}"
                )
            work_items = build_fn(
                args, evaluator, runtime_config, step, oligos, loss_computer,
            )
        input_identity = _proposal_work_item_identity(work_items)
        input_identities = _proposal_work_item_identities(work_items)
        supply.bind_evaluator_input(
            slot["slot_id"],
            input_identity=input_identity,
            input_identities=input_identities,
            stage=stage_manager.current_stage,
            evaluator=stage_manager.execution_setting.evaluator,
            step=step,
        )

        # dispatch_count bounds ready proposal/evaluator input slots, not calls to
        # the Evaluator. Only the current Trial step is evaluated here.
        pending = min(settings.dispatch_count - 1, args.steps - step - 1, supply.ready_draws)
        capacity = 1 + pending
        ready_siblings = sum(
            step < sibling_step <= step + pending
            for sibling_step in supply.evaluations
        )
        supply.record_evaluator_handoff(
            step,
            ready_slots=1 + ready_siblings,
            dispatch_capacity=capacity,
            configured_dispatch_count=settings.dispatch_count,
        )

        preparation_intervals = []

        def build_sibling(offset, sibling_step):
            preparation_started_ns = time.monotonic_ns()
            sibling_slot = None
            try:
                sibling_runtime = dict(runtime_config)
                sibling_draw = supply.next_draw + offset
                rejected, candidate, sibling_slot = supply._prepare_draw(
                    stage_manager, sibling_runtime, sibling_step, sibling_draw,
                )
                if rejected is not None:
                    return None
                sibling_items = build_fn(
                    args,
                    evaluator,
                    sibling_runtime,
                    sibling_step,
                    oligos,
                    loss_computer,
                    sequence_overrides=candidate["sequences"],
                    stage_override=stage_manager.current_stage,
                )
                sibling_identity = _proposal_work_item_identity(sibling_items)
                sibling_input_identities = _proposal_work_item_identities(sibling_items)
                supply.bind_evaluator_input(
                    sibling_slot["slot_id"],
                    input_identity=sibling_identity,
                    input_identities=sibling_input_identities,
                    stage=stage_manager.current_stage,
                    evaluator=stage_manager.execution_setting.evaluator,
                    step=sibling_step,
                )
                return {
                    "slot_id": sibling_slot["slot_id"],
                    "input_identity": sibling_identity,
                    "work_items": sibling_items,
                }
            except Exception as exc:
                if sibling_slot is not None:
                    try:
                        supply.record_evaluation(
                            sibling_slot["slot_id"], status="failed", error=exc,
                        )
                    except BaseException as record_error:
                        exc.add_note(
                            f"Could not record failed proposal slot: {record_error!r}"
                        )
                try:
                    supply.record_preparation_failure(
                        step=sibling_step,
                        slot_id=None if sibling_slot is None else sibling_slot["slot_id"],
                        error=exc,
                    )
                except BaseException as record_error:
                    exc.add_note(
                        f"Could not record proposal preparation failure: {record_error!r}"
                    )
                raise
            finally:
                preparation_intervals.append((preparation_started_ns, time.monotonic_ns()))

        def prepare_siblings():
            for offset in range(pending):
                if not supply.inputs_current():
                    break
                sibling_step = step + offset + 1
                if sibling_step in supply.evaluations:
                    continue
                if not supply.prepare_sibling_if_space(sibling_step, lambda: build_sibling(offset, sibling_step)):
                    break  # The live step prepares this input on demand; no draw is replaced.

        started_ns = time.monotonic_ns()
        preparation_future = None
        executor = None
        if pending:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="proposal-inputs")
            preparation_future = executor.submit(copy_context().run, prepare_siblings)
        evaluator_finished_ns = started_ns
        evaluation_error = None
        try:
            result_items = execute_fn(args, work_items, loss_computer)
            return merge_fn(result_items)
        except BaseException as exc:
            evaluation_error = exc
            raise
        finally:
            evaluator_finished_ns = time.monotonic_ns()
            deferred_error = None
            if preparation_future is not None:
                barrier_wait_started_ns = time.monotonic_ns()
                try:
                    preparation_future.result()
                except BaseException as prep_error:
                    if evaluation_error is None:
                        deferred_error = prep_error
                    else:
                        evaluation_error.add_note(
                            f"Lookahead input preparation failed: {prep_error!r}"
                        )
                try:
                    executor.shutdown(wait=True)
                except BaseException as shutdown_error:
                    target_error = evaluation_error or deferred_error
                    if target_error is None:
                        deferred_error = shutdown_error
                    else:
                        target_error.add_note(
                            f"Could not join proposal-input preparation: {shutdown_error!r}"
                        )
                try:
                    supply.record_preparation_barrier_wait(
                        time.monotonic_ns() - barrier_wait_started_ns
                    )
                except BaseException as metric_error:
                    target_error = evaluation_error or deferred_error
                    if target_error is None:
                        deferred_error = metric_error
                    else:
                        target_error.add_note(
                            f"Could not publish preparation barrier timing: {metric_error!r}"
                        )
            try:
                supply.record_evaluator_window(
                    step, started_ns, evaluator_finished_ns, preparation_intervals,
                )
            except BaseException as metric_error:
                target_error = evaluation_error or deferred_error
                if target_error is None:
                    deferred_error = metric_error
                else:
                    target_error.add_note(
                        f"Could not publish proposal readiness timing: {metric_error!r}"
                    )
            if evaluation_error is None and deferred_error is not None:
                raise deferred_error


def load_or_evaluate_initial(
    args,
    evaluator,
    inputs: Dict,
    runtime_config: Dict,
    task_name: str,
    loss_computer: LossEngine | None = None,
    *,
    capture=None,
    runtime_context=None,
    hooks=None,
):
    """Reuse only proven stateless raw results; hooks/finalization run normally."""
    with _context_scope(runtime_context), _hooks_scope(hooks):
        active_hooks = _resolve_hooks(hooks)
        needs_sample_loss_fn = _hook(
            active_hooks, "_needs_sample_loss_evidence", needs_sample_loss_evidence
        )
        alias_fn = _hook(active_hooks, "_evaluator_event_alias", _evaluator_event_alias)
        stage_fn = _hook(active_hooks, "_current_stage_name", _current_stage_name)
        journal_fn = _hook(active_hooks, "_evaluation_journal", _evaluation_journal)
        evaluate_fn = _hook(
            active_hooks, "_evaluate_with_observability", _evaluate_with_observability
        )
        apply_hooks_fn = _hook(
            active_hooks, "_apply_post_eval_hooks", _apply_post_eval_hooks
        )
        finalize_fn = _hook(
            active_hooks, "_finalize_evaluation_result", _finalize_evaluation_result
        )

        cache = None
        sample_loss = needs_sample_loss_fn(loss_computer, inputs)
        if capture is not None and sample_loss:
            raise ValueError("explicit_core does not support live sample-level Loss")
        if (
            evaluator is not None
            and getattr(evaluator, "candidate_source", None) is None
            and capture is None
            and os.getenv("DEBUG") == "1"
            and not sample_loss
            and not runtime_config.get("publish_hipae_pae")
        ):
            from astrolabe.evaluators.debug_cache import InitialDebugCache

            cache = InitialDebugCache.prepare(task_name, evaluator, args, inputs, runtime_config)
        evaluation_result = cache.load() if cache is not None else None
        if evaluation_result is not None:
            eval_file = str(cache.path)
            logging.info(f"Loading validated debug evaluation results from {eval_file}")
            log_event(
                logger=logger,
                level=logging.INFO,
                event="span_end",
                component="evaluator",
                alias=alias_fn(evaluator),
                stage=stage_fn(),
                step=0,
                status="cache_hit",
                artifact=eval_file,
                detail_level="summary",
                detail="initial_cache",
            )
            journal = journal_fn()
            if journal is not None:
                try:
                    journal.cache_reuses.append({
                        "kind": "debug_initial_evaluation_cache",
                        "step": 0,
                        "artifact": str(pathlib.Path(eval_file).resolve()),
                        "backend_alias": alias_fn(evaluator),
                        "origin_invocation_ids": list(dict.fromkeys(
                            record.invocation_id
                            for record in (
                                getattr(evaluation_result, "evaluation_records", None) or ()
                            )
                        )),
                        "executed_backend": False,
                    })
                except Exception as exc:
                    journal.record_error("cache_origin_observation", exc)
                    logger.exception("Could not observe cached evaluation origin")
        else:
            # Perform evaluation
            logging.info("Performing initial evaluation")
            evaluation_result = evaluate_fn(
                evaluator,
                inputs,
                runtime_config,
                step=0,
                oligo_names=list(inputs.keys()) if isinstance(inputs, dict) else None,
                detail="initial",
                sample_loss=sample_loss,
                capture=capture,
            )
            if cache is not None:
                cache.publish(evaluation_result)
        evaluation_result = apply_hooks_fn(
            args,
            evaluation_result,
            runtime_config=runtime_config,
            loss_computer=loss_computer,
            evaluator=evaluator,
        )
        return finalize_fn(args, evaluation_result, loss_computer)
