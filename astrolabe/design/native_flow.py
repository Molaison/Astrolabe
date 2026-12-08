"""The default native scientific composition, driven by the common coordinator.

The existing scientific owners retain their stage, constraint and acceptance
semantics. Live native state has process lifetime: it is never pickled, silently
dropped, or advertised as a restartable checkpoint. Portable compositions use
the same coordinator with the durable native operation adapters instead.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
import hashlib
import inspect
import json
import logging
import math
from pathlib import Path
from typing import Any, Callable

from astrolabe.evaluators.contract import CoreProjectionRejected

from . import coordinator
from .legacy import translate_legacy_state
from .operations import Components, operation
from .owner import SCIENTIFIC_OWNER
from .reference_codecs import LEGACY_REFERENCE_CODECS
from .runtime import ContractConflict, Runtime
from .store import DataStore
from .types import (
    Assessment, Blob, Continuation, Dependency, Scored, TrialOutcome, key_for, manifest,
)

from astrolabe.evaluators.scores import Scores
from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.design.decision_maker import Decisions
from astrolabe.losses.base import LossEngine
from astrolabe.design.stage_manager import StageManager
from astrolabe.core.reference_selection import select_reference_candidate
from astrolabe.design.stage_transaction import (
    StageEntryRequest, enter_stage, reevaluate_stage,
    begin_active_transition_gate_attempt, clear_transition_gate_runtime,
    finish_active_transition_gate_decision, resolve_active_transition_gate_decision,
)
from astrolabe.utils.log_events import build_step_start_message, build_step_outcome_message


_ACTIVE = ContextVar("astrolabe_native_scientific_composition", default=None)
_BOUNDARIES = {
    "initial": "",
    "prediction": "native_prediction",
    "mutation": "native_proposal",
    "prepare": "",
    "decision": "",
    "stage": "",
}


def native_call(phase, function, *args, **kwargs):
    """Record a bounded native scientific operation in the active composition."""
    owner = _ACTIVE.get()
    if owner is None:
        return function(*args, **kwargs)
    return owner.call(phase, function, args, kwargs)


def native_group_score_capture():
    """Return the active initial Candidate owner only when explicitly requested."""
    owner = _ACTIVE.get()
    return None if owner is None else owner.group_score_capture()


def native_decision_candidate_context():
    owner = _ACTIVE.get()
    return None if owner is None else owner.decision_candidate_context()


def native_loss_binding(scores):
    owner = _ACTIVE.get()
    return None if owner is None else owner.loss_binding(scores)


def native_bind_live_scores(scores, request_id):
    """Bind a checked live reply while the issuing scientific owner is active."""
    owner = _ACTIVE.get()
    if owner is not None:
        context = owner.decision_candidate_context()
        if any(scope.native for scope in scores.scopes.values()):
            scores.bind_candidate(context.candidate.identity.digest, request_id=request_id)
        owner.admit_scores(scores, context, request_id=request_id)


def native_proposal_refill(function, *, parent, scores, step):
    """Only the durable Trial journals actual refills of the ordinary supply."""
    refill = getattr(_ACTIVE.get(), "proposal_refill", None)
    return function() if refill is None else refill(function, parent, scores, step)


def native_predocker(processor, scores, *, input_role):
    transform = getattr(_ACTIVE.get(), "predocker", None)
    if transform is None:
        return processor.transform_scores(scores, input_role=input_role)
    return transform(processor, scores, input_role)


def native_generated_proposal(result, segment_sequences, *, seed, attempt, index_path):
    bind = getattr(_ACTIVE.get(), "bind_generated_proposal", None)
    if bind is not None:
        bind(result, segment_sequences, seed=seed, attempt=attempt, index_path=index_path)


def native_generated_publication(result, destination, *, attempt):
    from .generated_structure import publish_generated_structure

    publication = getattr(_ACTIVE.get(), "generated_publication", None)
    if publication is not None:
        return publication(result, attempt=attempt)
    return publish_generated_structure(result, destination, attempt=attempt)


def native_phase(phase):
    """Keep standalone owner functions callable outside a design run."""
    if phase not in _BOUNDARIES:
        raise ValueError(f"Unknown scientific phase {phase!r}")
    def decorate(function):
        @wraps(function)
        def invoke(*args, **kwargs):
            return native_call(phase, function, *args, **kwargs)
        return invoke
    return decorate


@dataclass(frozen=True)
class NativeInvocation:
    arguments: Blob
    revision: int


@dataclass(frozen=True)
class NativeReceipt:
    result: Blob
    revision: int


def _translate(stage_manager, data):
    return translate_legacy_state(assemblies=stage_manager.all_oligos, data=data)


def _project(scores: Scores, translation, data, decisions, stage_manager, history, *,
             process_resource=None, checkpoint=None):
    candidate = translation.candidate
    evidence = scores.to_evidence(translation.system, candidate, data,
        state=translation.state, process_resource=process_resource)
    # Decisions already computed this value under the active objective. A
    # projection must not call the loss or draw acceptance RNG a second time.
    value = float(decisions.scores[decisions.last_accepted])
    if not math.isfinite(value):
        raise ValueError(
            "the optimized weighted objective must be finite; missing auxiliary "
            "measurements cannot mask a non-finite decision score"
        )
    stage_state = stage_manager.stage_state
    stage = stage_state.stage_name
    losses = stage_manager.loss_computer.objective_configuration()
    effective = {
        "current_weighted_score_expression": stage_state.weighted_score_expression,
        "current_acceptance_gate": stage_state.acceptance_gate,
        "current_acceptance_threshold": stage_state.acceptance_threshold,
        "current_early_stopping": stage_state.early_stopping,
        "current_prefix_early_stopping": stage_state.prefix_early_stopping,
        "current_ignored_complexes": list(stage_state.ignored_complexes),
        "current_negative_design_complexes": list(
            stage_state.negative_design_complexes
        ),
        "current_transition_consistency_gate": stage_state.transition_consistency_gate,
    }
    objective = key_for(("native-stage-objective/v3", stage, effective, losses))
    inputs = manifest((
        Dependency("evidence", evidence.identity),
        Dependency("objective", objective),
        Dependency("history", history.revision),
        *((Dependency("trajectory-state", checkpoint.identity),) if checkpoint else ()),
    ))
    return Scored(candidate, evidence, Assessment(evidence.identity, objective, history.revision,
                                                 (value,), (), inputs))


class NativeFlow:
    """One scientific session driven by coordinator, with fixed typed entry points.

    The old run-owned initialize/advance callback route is retired. Callers use
    NativeInitializationRequest/NativeStepRequest; run.py helpers translate only.
    ProcessResources remain transport for backend calls, never a science owner.
    """

    fail_fast = True

    def __init__(self, args, loss_computer, stage_manager, runtime_config, *,
                 initial_evaluation_result, initial_loader, evaluate, evaluate_proposal, data):
        from .process_resources import ProcessResources
        from .native_mutation import execute_mutation_continuation
        from .native_core_prediction import evaluate_live_core
        self.args, self.loss = args, loss_computer
        self.stages, self.config = stage_manager, runtime_config
        self.initial_result, self.initial_loader = initial_evaluation_result, initial_loader
        self.scientific_context = NativeScientificContext(args, loss_computer, stage_manager,
            runtime_config, self._owned_evaluation(evaluate), self._owned_evaluation(evaluate_proposal))
        self.data = data
        self.resources = ProcessResources(data)
        self.revision = 0
        self._delivered = set()
        self._counts = {}
        self.runtime = None
        self.decisions = self.current = None
        self.score_capture = None
        self._root_candidate_context = None
        sources = []
        for function in (initialize_optimization, advance_optimization, decide_evaluated,
                         execute_mutation_continuation, enter_stage, evaluate_live_core,
                         evaluate, evaluate_proposal, type(loss_computer), type(stage_manager)):
            source = inspect.getsourcefile(function)
            if source is not None and Path(source).is_file():
                sources.append((str(Path(source).resolve()),
                                hashlib.sha256(Path(source).read_bytes()).hexdigest()))
        self.identity = key_for(("native-flow/process-lifetime/v1", self.resources.nonce,
            int(args.steps), int(getattr(args, "seed", 0)), tuple(sources)))
        self.operations = {
            phase: operation(phase, NativeInvocation, NativeReceipt, self._invoke,
                version="native-flow/v1", model_identity=self.identity,
                paid_boundary=boundary, reference_codecs=(self.resources.codec,),
                terminal_errors=(CoreProjectionRejected,) if phase == "prediction" else (),
                on_result=self._on_result)
            for phase, boundary in _BOUNDARIES.items()
        }
        self.parts = Components(self.operations)
        self.requirements = self.parts.requirements(tuple(_BOUNDARIES))
        context = getattr(self.stages, "runtime_context", None)
        mutators = getattr(context, "mutators", {}) or {}
        for mutator in mutators.values():
            declare = getattr(mutator, "declare_variable_topology", None)
            if callable(declare):
                declare()
        self.translation = _translate(self.stages, data)
        self.system, self.initial = self.translation.system, self.translation.candidate
        if any(domain.length_bounds is not None for domain in self.system.domains):
            if len(mutators) != 1:
                raise ValueError("variable length does not support mixed mutators")
            if runtime_config.get("mutator_stack_pre_update") or runtime_config.get("updated_sites"):
                raise ValueError("variable length does not support pre-update mutation stacks")
            search = getattr(args, "search", None) or {}
            if search.get("resume", False):
                raise ValueError("variable length does not support recovery")

    def _invoke(self, request):
        if request.revision != self.revision:
            raise ContractConflict("Native scientific state changed before its operation")
        function, args, kwargs = self.resources.resolve(request.arguments)
        self.resources.expire_scores()
        result = function(*args, **kwargs)
        self.revision += 1
        reference = self.resources.retain(result, label="operation-result", revision=self.revision)
        return NativeReceipt(reference, self.revision)

    def _on_result(self, receipt):
        # Restoring RNG cannot restore a live stage/pose graph. This profile
        # deliberately rejects replay, including within the same process.
        if receipt.revision != self.revision or receipt.result in self._delivered:
            raise ContractConflict("Process-lifetime scientific operations cannot be replayed")
        self.resources.resolve(receipt.result, revision=receipt.revision)
        self._delivered.add(receipt.result)

    def call(self, phase, function, args, kwargs):
        if self.runtime is None or phase not in self.operations:
            raise RuntimeError("Native scientific operation has no active run owner")
        work = self.runtime._work
        slot = (work, phase)
        ordinal = self._counts.get(slot, 0)
        self._counts[slot] = ordinal + 1
        arguments = self.resources.retain((function, args, kwargs), label="operation-arguments",
                                           revision=self.revision)
        receipt = self.runtime.call(f"{phase}/{ordinal}", self.operations[phase],
                                    NativeInvocation(arguments, self.revision))
        return self.resources.resolve(receipt.result, revision=receipt.revision)

    @contextmanager
    def active(self, runtime):
        if runtime.root is not None or runtime.data is not self.data:
            raise ValueError("The native compatibility composition requires its memory-only runtime")
        previous = self.runtime
        self.runtime = runtime
        token = _ACTIVE.set(self)
        try:
            yield
        finally:
            _ACTIVE.reset(token)
            self.runtime = previous

    def decision_candidate_context(self):
        from astrolabe.design.decision_context import DecisionCandidateContext

        translated = _translate(self.stages, self.data)
        if translated.system != self.system:
            raise ContractConflict("Loss input changed the declared molecular topology")
        # The translation describes the accepted store. Ordinary point edits
        # remain queued until Decision commits, but evaluation and Loss consume
        # the pending sequence. Apply those assignments to the same System.
        assignments = {row.variable: row.value for row in translated.candidate.assignments}
        pending = []
        segments = resolve_runtime_context().design_state.segments
        for variable in translated.variables:
            value = assignments[variable.identity]
            if value.kind == "chemical":
                continue
            segment = segments[variable.segment_name]
            tokens = tuple(segment.mutated_sequence)
            if tokens != value.tokens:
                from .types import Assignment

                pending.append(Assignment(variable.identity, replace(value, tokens=tokens)))
        candidate = self.system.edit(translated.candidate, tuple(pending), data=self.data)
        context = DecisionCandidateContext(self.system, candidate)
        if self._root_candidate_context is not None and context != self._root_candidate_context:
            raise ContractConflict("Native root Loss input differs from its admitted Candidate")
        return context

    def admit_scores(self, scores, context, *, request_id=None):
        if self.decision_candidate_context() != context:
            raise ContractConflict("Candidate changed during its evaluation")
        binding = getattr(scores, "loss_input_binding", None)
        # A precomputed input or composite evaluation owns a distinct scoring
        # request. It does not acquire any evaluator's request/sample identity.
        if request_id is None:
            request_id = (binding["request_id"] if binding is not None else
                          "loss-input/" + key_for((self.identity, self.revision,
                                                 context.candidate.identity)).digest)
        scores.bind_loss_input(candidate_id=context.candidate.identity.digest,
                               system_id=context.system.identity.digest, request_id=request_id)
        return scores

    def loss_binding(self, scores):
        binding = getattr(scores, "loss_input_binding", None)
        if binding is None:
            raise ContractConflict("Ordinary Loss input has no admitted Candidate/request binding")
        context = self.decision_candidate_context()
        if (binding.get("candidate_id") != context.candidate.identity.digest
                or binding.get("system_id") != context.system.identity.digest):
            raise ContractConflict("Ordinary Loss input belongs to another Candidate/System")
        return dict(binding)

    def _owned_evaluation(self, evaluate):
        @wraps(evaluate)
        def invoke(*args, **kwargs):
            context = self.decision_candidate_context()
            return self.admit_scores(evaluate(*args, **kwargs), context)
        return invoke

    def group_score_capture(self):
        if not getattr(self.args, "native_scores_capture", False):
            return None
        if self.score_capture is not None or self.current is not None:
            raise ValueError("native_scores_capture supports one initial Group request")
        from .native_score_capture import NativeGroupScoreCapture

        translation = _translate(self.stages, self.data)
        if translation.system != self.system or translation.candidate != self.initial:
            raise ContractConflict("Initial capture differs from the formally issued Candidate")
        self.score_capture = NativeGroupScoreCapture(
            self.data, translation.system, translation.candidate,
            output=Path(self.args.out_dir) / "native_scores",
            protocol={"task_name": self.args.task_name, "seed": int(self.args.seed),
                      "native_flow": self.identity.digest,
                      "config_yaml": (Path(self.args.out_dir) / "config.yaml").read_text()},
        )
        return self.score_capture

    def scored(self, runtime):
        translated = _translate(self.stages, self.data)
        if translated.system != self.system:
            raise ContractConflict("A native operation changed the declared molecular topology")
        resource = self.resources.retain(
            self.current, label="native-scores", candidate=translated.candidate.identity,
            revision=self.revision,
        )
        scored = _project(self.current, translated, self.data, self.decisions,
                          self.stages, runtime.history, process_resource=resource)
        if getattr(self.args, "native_scores_capture", False):
            if self.score_capture is None:
                raise ValueError("native_scores_capture requires a real initial EvaluatorGroup reply")
            self.score_capture.publish(scored.candidate, scored.assessment)
        return scored

    def root(self, candidate, runtime):
        from astrolabe.design.decision_context import DecisionCandidateContext

        if candidate != self.initial:
            raise ContractConflict("Native root differs from the coordinator's initial Candidate")
        if self._root_candidate_context is not None:
            raise ContractConflict("Native root already has a decision candidate context")
        with self.active(runtime):
            self._root_candidate_context = DecisionCandidateContext(self.system, candidate)
            try:
                if self.initial_result is None:
                    if self.initial_loader is None:
                        raise ValueError("A native composition requires initial evidence or its loader")
                    self.initial_result = native_call("initial", self.initial_loader)
                self.admit_scores(self.initial_result, self._root_candidate_context)
                initialized = native_call("prepare", initialize_optimization,
                    NativeInitializationRequest(self.scientific_context, self.initial_result))
                self.decisions, self.current = initialized.decisions, initialized.scores
                return self.scored(runtime)
            finally:
                self._root_candidate_context = None

    def perform(self, work, runtime):
        if work.stage != "advance" or len(work.parents) != 1:
            raise ValueError("Native continuation work requires one accepted predecessor")
        current = work.parents[0]
        actual = _translate(self.stages, self.data)
        if actual.system != self.system or current.candidate != actual.candidate:
            raise ContractConflict("Native work predecessor differs from the committed scientific state")
        with self.active(runtime):
            result = advance_optimization(NativeStepRequest(
                self.scientific_context, self.current, self.decisions, int(work.sample.index)))
            self.current, stopped = result.scores, result.stopped
            successor = self.scored(runtime)
        return TrialOutcome(work.identity, "completed", (), (successor,), (),
                            Continuation(successor, "scientific_early_stop" if stopped else None))

    def close(self):
        self.resources.close()


def run_native_optimization(args, loss_computer, stage_manager, runtime_config, *,
                            initial_evaluation_result=None, initial_loader=None,
                            evaluate, evaluate_proposal, initialize=None, advance=None):
    """Default native tasks share the same runner as all typed compositions.

    The former run.py scientific callback route is retired. Existing recorded
    evidence remains readable through the native score/state codecs; this does
    not authorize automatic replay or conversion of an old paid journal.
    """
    if initialize is not None or advance is not None:
        raise ValueError(
            "Legacy initialize/advance callbacks are retired; use NativeInitializationRequest/"
            "NativeStepRequest at native_flow.initialize_optimization/advance_optimization. "
            "For CLI execution use astrolabe run with a fresh out_dir; resume historical "
            "paid journals only with their pinned code/environment."
        )
    from .successor_search import AcceptedSuccessorPolicy
    data = DataStore()
    for codec in LEGACY_REFERENCE_CODECS:
        data.register(codec)
    with SCIENTIFIC_OWNER:
        flow = NativeFlow(args, loss_computer, stage_manager, runtime_config,
            initial_evaluation_result=initial_evaluation_result, initial_loader=initial_loader,
            evaluate=evaluate, evaluate_proposal=evaluate_proposal, data=data)
        try:
            with Runtime(flow.parts, data=data) as runtime:
                state = "failed"
                try:
                    coordinator.run(flow.system, flow.initial, flow,
                        AcceptedSuccessorPolicy(rounds=max(0, int(args.steps) - 1),
                                                seed=int(getattr(args, "seed", 0))), runtime)
                    state = "completed"
                finally:
                    try:
                        _write_execution_summary(args, runtime, state=state)
                    except Exception:
                        logging.exception("Could not write the native execution summary")
            return flow.current
        finally:
            flow.close()


def _write_execution_summary(args, runtime, *, state, recovery="process_lifetime"):
    out_dir = getattr(args, "out_dir", None)
    if out_dir is None:
        return
    path = Path(out_dir) / "execution.json"
    attempts = []
    rows = runtime._records("attempt")
    durable = {item.identity: item for item in runtime.attempts()} if runtime.root else {}
    for identity, row in rows.items():
        attempt = {"component": row["component"], "boundary": row["boundary"],
                   "status": row["status"]}
        if identity in durable:
            item = durable[identity]
            attempt.update(id=identity, work=item.key.work_id, call=item.key.named_round, status=item.status)
        if row["status"] == "failed" and "error" in row:
            attempt["error"] = row["error"]
        if "recovery" in row:
            attempt.update(recovery=row["recovery"], result_source="explicit_reevaluation",
                           budget_charge=row["budget_charge"])
        attempts.append(attempt)
    checkpoint = runtime.load("run/state")
    history = checkpoint["history"] if checkpoint is not None else runtime.history
    payload = {"runner": "astrolabe.design.coordinator", "recovery": recovery,
               "state": state, "advances": len(history.records), "attempts": attempts}
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


@dataclass(frozen=True)
class NativeScientificContext:
    """References to existing owners; no copied accepted state or budget."""
    args: Any
    loss: LossEngine
    stages: StageManager
    runtime_config: dict[str, Any]
    evaluate: Callable[..., Scores]
    evaluate_proposal: Callable[..., Scores]


@dataclass(frozen=True)
class NativeInitializationRequest:
    context: NativeScientificContext
    scores: Scores

    def __post_init__(self):
        if not isinstance(self.scores, Scores):
            raise TypeError("Native initialization requires canonical Scores")


@dataclass(frozen=True)
class NativeInitializationResult:
    decisions: Decisions
    scores: Scores


@dataclass(frozen=True)
class NativeStepRequest:
    context: NativeScientificContext
    scores: Scores
    decisions: Decisions
    step: int
    finalize_mutations: bool = True

    def __post_init__(self):
        if not isinstance(self.scores, Scores):
            raise TypeError("Native step requires canonical Scores")
        if type(self.step) is not int or self.step < 1:
            raise ValueError("Native advance requires a positive integer step")


@dataclass(frozen=True)
class NativeStepResult:
    scores: Scores
    accepted: bool
    stopped: bool


def _evaluation_journal():
    return resolve_runtime_context().components.evaluation_journal


def _stage_entry(context, *, step, scores, decisions):
    return native_call("stage", enter_stage, StageEntryRequest(
        context.args, step, scores, decisions, context.loss, context.runtime_config,
        context.stages, context.evaluate, _evaluation_journal(),
    )).scores


@native_phase("prepare")
def _prepare_reference_selection_runtime(
    evaluation_result,
    *,
    timing: str,
    loss_computer: LossEngine,
    runtime_config: dict,
):
    runtime_config.pop("reference_gate_result", None)
    evaluation_result, result = select_reference_candidate(
        evaluation_result,
        timing=timing,
        loss_computer=loss_computer,
    )
    if result is not None:
        runtime_config["reference_gate_result"] = result
    return evaluation_result


def _make_native_decision(decisions, *args, **kwargs):
    return native_call("decision", decisions.make_mutation_decision, *args, **kwargs)


def initialize_optimization(request: NativeInitializationRequest) -> NativeInitializationResult:
    context = request.context
    args, loss_computer, stage_manager = context.args, context.loss, context.stages
    runtime_config = context.runtime_config
    initial_evaluation_result = request.scores
    """Initialize the root evaluation, decisions and step-zero stage state."""
    initial_evaluation_result = _prepare_reference_selection_runtime(
        initial_evaluation_result,
        timing="step0",
        loss_computer=loss_computer,
        runtime_config=runtime_config,
    )
    decisions = Decisions.create(
        initial_evaluation_result, runtime_config, loss_computer.compute_loss
    )
    runtime_context = resolve_runtime_context()
    runtime_context.components.decisions = decisions
    step0_reference_gate = runtime_config.get("reference_gate_result")
    if bool(getattr(step0_reference_gate, "gate_active", False)):
        if not bool(getattr(step0_reference_gate, "passed", False)):
            decisions.row_history[-1]["accepted"] = False
            decisions.row_history[-1]["note"] = "reference gate failed"
            decisions.reject_initial_assessment()
            decisions.dump_results(runtime_context.runtime_resources.out_dir, incremental=True)
            raise ValueError(
                "reference_selection step0 reference gate failed: "
                f"reference_tmscore={getattr(step0_reference_gate, 'score', None)} "
                f"threshold={getattr(step0_reference_gate, 'threshold', None)} "
                f"hotspot_score={getattr(step0_reference_gate, 'hotspot_score', None)} "
                f"hotspot_threshold={getattr(step0_reference_gate, 'hotspot_threshold', None)} "
                f"hotspot_passed={getattr(step0_reference_gate, 'hotspot_passed', None)}"
            )
        decisions.dump_results(runtime_context.runtime_resources.out_dir, incremental=True)

    evaluation_result = initial_evaluation_result
    runtime_context.current_run_state.step = 0
    initial_stage_result = _stage_entry(context, step=0, scores=evaluation_result, decisions=decisions)
    if initial_stage_result is not None:
        evaluation_result = initial_stage_result
    runtime_config.pop("reference_gate_result", None)

    if int(args.steps) <= 1:
        decisions.dump_results(resolve_runtime_context().runtime_resources.out_dir, incremental=False)

    return NativeInitializationResult(decisions, evaluation_result)


def decide_evaluated(request: NativeStepRequest) -> NativeStepResult:
    from .native_mutation import finalize_mutation_stack
    context = request.context
    args, loss_computer, stage_manager = context.args, context.loss, context.stages
    runtime_config = context.runtime_config
    evaluation_result, decisions, step = request.scores, request.decisions, request.step
    finalize_mutations = request.finalize_mutations
    """Apply native acceptance and stage entry to an already evaluated proposal."""
    is_accepted = False
    try:
        # Decision making
        gate_active = (
            getattr(stage_manager, "transition_consistency_gate_context", None)
            is not None
        )
        if gate_active:
            gate_attempt = begin_active_transition_gate_attempt(
                runtime_config,
                stage_manager,
                evaluation_result,
            )
            is_early_stop, evaluation_result, is_accepted = (
                _make_native_decision(
                    decisions,
                    step,
                    evaluation_result,
                    loss_computer,
                    runtime_config,
                )
            )
            active_decision = finish_active_transition_gate_decision(
                runtime_config,
                stage_manager,
                gate_attempt,
                step=step,
                evaluation_result=evaluation_result,
                is_accepted=is_accepted,
                decisions=decisions,
            )
            evaluation_result = resolve_active_transition_gate_decision(
                active_decision,
                evaluate_target=lambda: reevaluate_stage(
                    evaluate=context.evaluate, journal=_evaluation_journal(),
                    args=args,
                    stage_manager=stage_manager,
                    stage_state=gate_attempt.plan.target_stage_state,
                    runtime_config=runtime_config,
                    step=step,
                    oligo=gate_attempt.plan.target_oligo,
                    loss_computer=loss_computer,
                ),
                recompute_last_score=lambda target_result: decisions.recompute_last_score(
                    loss_computer,
                    runtime_config,
                    target_result,
                ),
                dump_results=lambda: decisions.dump_results(
                    resolve_runtime_context().runtime_resources.out_dir,
                    incremental=False,
                ),
            )
        else:
            is_early_stop, evaluation_result, is_accepted = (
                _make_native_decision(
                    decisions,
                    step,
                    evaluation_result,
                    loss_computer,
                    runtime_config,
                )
            )
            prefix_early_stop = bool(
                (getattr(decisions, "scores_detail", {}) or {})
                .get(step, {})
                .get("prefix_early_stop_triggered", 0.0)
            )
            stage_entry_result = _stage_entry(context, step=step, scores=evaluation_result, decisions=decisions)
            if stage_entry_result is not None:
                evaluation_result = stage_entry_result
                if (
                    getattr(stage_manager, "transition_consistency_gate_context", None)
                    is not None
                ):
                    is_early_stop = prefix_early_stop
                else:
                    scores_detail = getattr(decisions, "scores_detail", {})
                    latest_detail = scores_detail.get(
                        getattr(decisions, "last_accepted", None),
                        {},
                    )
                    is_early_stop = bool(
                        prefix_early_stop
                        or getattr(
                            loss_computer,
                            "is_early_stopping",
                            lambda _detail: False,
                        )(
                            latest_detail
                        )
                    )
        return NativeStepResult(evaluation_result, is_accepted, is_early_stop)
    finally:
        if finalize_mutations:
            finalize_mutation_stack(runtime_config, accepted=is_accepted)


def advance_optimization(request: NativeStepRequest) -> NativeStepResult:
    from .native_mutation import MutationStepRequest, execute_mutation, finalize_mutation_stack
    context = request.context
    args, loss_computer, stage_manager = context.args, context.loss, context.stages
    runtime_config = context.runtime_config
    evaluation_result, decisions, step = request.scores, request.decisions, request.step
    """Advance one mutation, evaluation, decision and stage-entry step."""
    clear_transition_gate_runtime(runtime_config)
    runtime_config.pop("reference_gate_result", None)
    logging.info(
        build_step_start_message(
            step=step,
            total_steps=args.steps,
            stage_name=getattr(stage_manager, "current_stage", None),
        )
    )
    resolve_runtime_context().current_run_state.step = step
    mutation_input_scores = (
        stage_manager.current_transition_input_scores
        if getattr(stage_manager, "transition_consistency_gate_context", None)
        is not None
        and getattr(stage_manager, "current_transition_input_scores", None) is not None
        else evaluation_result
    )
    # Input preparation precedes native mutation: each proposal boundary
    # verifies the configured Predocker deliveries before building features.
    # Sequential composition repeats preparation for the current branch;
    # original evaluator evidence remains the Decision's accepted baseline.
    # Mutation phase
    is_accepted = False
    supply = None
    preceding_stage = stage_manager.current_stage
    try:
        if getattr(getattr(args, "mutator", None), "proposal_batch", None) is not None:
            supply = resolve_runtime_context().components.proposal_supply
            runtime_config["generated_structure_records"] = {}
            runtime_config["mutator_selector_score_contexts"] = []
            runtime_config.pop("vdm_pair_roles", None)
            runtime_config.pop("vdm_pair_preview", None)
            rejection = supply.stage_next(
                args, stage_manager, mutation_input_scores, runtime_config,
                step=step, accepted_revision=decisions.last_accepted,
            )
        else:
            ordinary_proposals = resolve_runtime_context().components.ordinary_mutation_proposals
            rejection = execute_mutation(MutationStepRequest(
                stage_manager.current_mutators, mutation_input_scores, runtime_config, step,
                cooperative=False, record_rejection=True, ordinary_proposals=ordinary_proposals,
                accepted_revision=decisions.last_accepted,
            )).rejection
        if rejection is not None:
            finalize_mutation_stack(runtime_config, accepted=False)
            native_call("decision", decisions.reject_infeasible_proposal, step, rejection)
            early_stop = False
            if stage_manager.transition_consistency_gate_context is None:
                stage_result = _stage_entry(context, step=step, scores=evaluation_result, decisions=decisions)
                if stage_result is not None:
                    evaluation_result = stage_result
                    early_stop = bool(loss_computer.is_early_stopping(
                        decisions.scores_detail.get(decisions.last_accepted, {})
                    ))
            logging.info(build_step_outcome_message(
                step=step, accepted=False, early_stop=early_stop,
                stage_name=stage_manager.current_stage,
            ))
            if supply is not None and preceding_stage != stage_manager.current_stage:
                supply.invalidate("stage_changed")
            return NativeStepResult(evaluation_result, False, early_stop)

        # Evaluation phase
        if supply is None:
            evaluation_result = context.evaluate(
                args, stage_manager.current_evaluator, runtime_config, step,
                stage_manager.current_oligo, loss_computer=loss_computer,
            )
        else:
            evaluation_result = context.evaluate_proposal(
                args, supply, stage_manager, runtime_config, step, loss_computer,
            )
        evaluation_result = _prepare_reference_selection_runtime(
            evaluation_result,
            timing="pre_accept",
            loss_computer=loss_computer,
            runtime_config=runtime_config,
        )

    except BaseException:
        if supply is not None:
            resolve_runtime_context().design_state.segment_manager.clear_mutations()
            supply.invalidate()
        finalize_mutation_stack(runtime_config, accepted=False)
        raise

    # Decision owns finalization once it can accept the mutation. A later
    # stage-entry failure must not undo that already committed acceptance.
    try:
        result = decide_evaluated(NativeStepRequest(context, evaluation_result, decisions, step))
        evaluation_result, is_accepted, is_early_stop = result.scores, result.accepted, result.stopped
    except BaseException:
        if supply is not None:
            # A committed Decision already moved the accepted sequence and
            # removed its queue; clearing here cannot undo that commit.
            resolve_runtime_context().design_state.segment_manager.clear_mutations()
            supply.invalidate()
        raise
    if supply is not None:
        assessments = getattr(decisions, "assessments", ()) or ()
        assessment_id = getattr(assessments[-1], "assessment_id", None) if assessments else None
        supply.consume_current(
            supply.active_slot_id, step=step, accepted=is_accepted,
            assessment_id=assessment_id,
        )
        if is_accepted:
            supply.invalidate("accepted")
        elif preceding_stage != stage_manager.current_stage:
            supply.invalidate("stage_changed")
        elif supply.prefetch is not None and mutation_input_scores is not evaluation_result:
            supply.invalidate("evidence_changed")

    if is_early_stop:
        logging.info("Metrics have converged. Early stopping triggered.")
        logging.info(
            build_step_outcome_message(
                step=step,
                accepted=is_accepted,
                early_stop=is_early_stop,
                stage_name=getattr(stage_manager, "current_stage", None),
            )
        )
    else:
        logging.info(
            build_step_outcome_message(
                step=step,
                accepted=is_accepted,
                early_stop=is_early_stop,
                stage_name=getattr(stage_manager, "current_stage", None),
            )
        )
    return NativeStepResult(evaluation_result, is_accepted, is_early_stop)
