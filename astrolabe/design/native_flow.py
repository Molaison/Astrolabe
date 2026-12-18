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
import os
from pathlib import Path
import sys
import threading
from typing import Any, Callable, Literal

from astrolabe.evaluators.aggregation import ConfirmedMemberFailure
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
from astrolabe.config.mutator_config import (
    ProposalBatchConfig, SequenceDedupPolicy, requested_proposal_buffer_size, trajectory_buffer_capacity,
)
from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.design.decision_maker import Decisions
from astrolabe.design.sequence_dedup import SequenceDeduplication
from astrolabe.evaluators.async_io import flush_default_writer
from astrolabe.losses.base import LossEngine
from astrolabe.design.stage_manager import StageManager
from astrolabe.core.reference_selection import select_reference_candidate
from astrolabe.mutators.proposal_supply_buffer import AsyncProposalPrefetcher
from astrolabe.profiling.stages import stage_span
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


# The registry below is process-wide only as a *default*. Each trajectory
# captures its own reference-counted owner (``NativeScientificContext``) so a
# later ``configure_proposal_buffer``/``shutdown_proposal_buffer`` cannot close
# a buffer that a live trajectory is still consuming.
_PROPOSAL_BUFFER = None
_PROPOSAL_BUFFER_LOCK = threading.RLock()


class _ProposalBufferState:
    """Reference-counted owner for one configured proposal buffer."""

    def __init__(self, buffer, applier):
        self.buffer = buffer
        self.applier = applier
        self._lock = threading.Lock()
        self._references = 1  # the registry holds one reference
        self._closed = False
        self.gate_active = False
        self.gate_fallback = False
        self.evidence_identity = None

    def acquire(self) -> "_ProposalBufferState":
        with self._lock:
            if self._closed:
                raise RuntimeError("Proposal buffer is closed")
            self._references += 1
        return self

    def release(self, *, wait: bool = True) -> bool:
        with self._lock:
            self._references -= 1
            if self._references > 0 or self._closed:
                return False
            self._closed = True
        self.buffer.close(wait=wait)
        return True

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed


def _capture_proposal_buffer() -> _ProposalBufferState | None:
    """Acquire the configured default for one trajectory, if any."""
    with _PROPOSAL_BUFFER_LOCK:
        state = _PROPOSAL_BUFFER
        return None if state is None else state.acquire()


def _release_proposal_buffer(state: _ProposalBufferState | None) -> None:
    if state is not None:
        state.release(wait=True)


def _proposal_evidence_identity(scores) -> tuple:
    binding = getattr(scores, "loss_input_binding", None)
    if isinstance(binding, dict):
        return (
            binding.get("candidate_id"),
            binding.get("system_id"),
            binding.get("request_id"),
        )
    # A snapshot without an admitted binding still identifies its object for
    # this process; the buffer is process-local and never resumed.
    return ("object", id(scores))


def _proposal_input_state(stage_manager, evaluation_result) -> dict[str, Any]:
    gate_active = getattr(stage_manager, "transition_consistency_gate_context", None) is not None
    transition_scores = (
        getattr(stage_manager, "current_transition_input_scores", None)
        if gate_active else None
    )
    fallback = bool(gate_active and transition_scores is None)
    input_scores = transition_scores if transition_scores is not None else evaluation_result
    stage_state = stage_manager.stage_state
    return {
        "scores": input_scores,
        "gate_active": gate_active,
        "fallback": fallback,
        "evidence_identity": _proposal_evidence_identity(input_scores),
        "evaluator": (
            stage_state.evaluator_alias,
            stage_state.execution_stage_name,
        ),
        "mutation_num": stage_state.mutation_num,
    }


def _proposal_parent_key(last_accepted, stage, input_state) -> tuple:
    """Full effective proposal-input identity for queueing and seed derivation."""
    return (
        int(last_accepted),
        stage,
        bool(input_state["gate_active"]),
        bool(input_state["fallback"]),
        input_state["evaluator"],
        input_state["mutation_num"],
        input_state["evidence_identity"],
    )


def _invalidate_proposal_input_if_changed(
    state: _ProposalBufferState, *, gate_active, fallback, evidence_identity,
) -> None:
    """Drop queued proposals as soon as their effective input identity changes."""
    changed = (
        state.gate_active != gate_active
        or state.gate_fallback != fallback
        or state.evidence_identity != evidence_identity
    )
    # The first observation only records the baseline; ``next_proposal`` keys
    # the initial fill, so an unconditional invalidation here would throw away
    # every freshly prefetched batch.
    if changed and (
        gate_active or fallback or state.evidence_identity is not None
    ):
        state.buffer.invalidate("proposal_input_changed")
    state.gate_active = gate_active
    state.gate_fallback = fallback
    state.evidence_identity = evidence_identity


def _flush_exit_barrier() -> None:
    """Flush archival writes without masking an exception already unwinding."""
    primary = sys.exc_info()[1]
    try:
        flush_default_writer()
    except BaseException as flush_error:
        if primary is None:
            raise
        note = f"flush_default_writer failed while handling {primary!r}: {flush_error!r}"
        add_note = getattr(primary, "add_note", None)
        if callable(add_note):
            add_note(note)
        logging.getLogger(__name__).error(note, exc_info=flush_error)



def _validate_proposal_buffer_request(*, buffer_state, batch_configured, batch=None, recoverable=False):
    if buffer_state is not None:
        if batch_configured or recoverable:
            raise ValueError("A process-local proposal buffer callback cannot be combined "
                             "with proposal_batch or trajectory recovery")
        capacity = requested_proposal_buffer_size()
        if capacity is not None and capacity != buffer_state.buffer.max_buffer_size:
            raise ValueError("ASTROLABE_PROPOSAL_BUFFER_SIZE differs from the callback capacity")
    elif requested_proposal_buffer_size() is not None:
        settings = None if batch is None else ProposalBatchConfig.parse(batch)
        capacity = trajectory_buffer_capacity({}, settings)
        if capacity is not None:
            owner = resolve_runtime_context().components.proposal_supply
            if getattr(owner, "buffer_capacity", None) != capacity:
                raise ValueError("Requested proposal buffer capacity has no matching trajectory supply")


def _trajectory_callback_buffer(args, *, recoverable=False):
    """Bind a process-only callback or verify the canonical same-parent supply."""
    batch = getattr(getattr(args, "mutator", None), "proposal_batch", None)
    with _PROPOSAL_BUFFER_LOCK:
        if _PROPOSAL_BUFFER is not None and SequenceDedupPolicy.from_mutator(getattr(args, "mutator", None)).enabled:
            raise ValueError("mutator.deduplicate_proposals cannot resample a proposal buffer")
        _validate_proposal_buffer_request(buffer_state=_PROPOSAL_BUFFER, batch_configured=batch is not None,
                                          batch=batch, recoverable=recoverable)
        return _capture_proposal_buffer()


def proposal_buffer_requested(args=None) -> bool:
    """Scheduling intent only; prefetch compatibility is not an isolation proof."""
    batch = getattr(getattr(args, "mutator", None), "proposal_batch", None)
    if batch is not None and (batch.get("prefetch") or batch.get("dispatch_count", 1) > 1):
        return True
    if os.environ.get("ASTROLABE_PROPOSAL_PREFETCH_ALL", "").strip().lower() in {"1", "true", "yes", "on"}:
        return True
    return (requested_proposal_buffer_size() or 1) > 1


def configure_proposal_buffer(
    producer: Callable[[Any, int], Any],
    applier: Callable[[Any, dict[str, Any]], Any],
    *,
    batch_size: int = 4,
    max_buffer_size: int | None = None,
    base_seed: int = 0,
    enabled: bool = True,
) -> AsyncProposalPrefetcher | None:
    """Install an async FIFO same-parent proposal buffer for ordinary proposals.

    ``producer(parent_key, seed)`` must be a pure, deterministic proposal
    generator (no scientific state mutation). ``applier(proposal,
    runtime_config)`` stages one consumed proposal and returns a rejection or
    ``None``. Passing ``enabled=False`` or ``producer=None`` tears the buffer
    down, restoring the serial ``execute_mutation`` path exactly.
    """
    global _PROPOSAL_BUFFER
    if not enabled or producer is None:
        shutdown_proposal_buffer()
        return None

    def profiled_producer(parent_key, seed):
        with stage_span("mutator", "propose", alias="proposal_buffer"):
            return producer(parent_key, seed)

    capacity = requested_proposal_buffer_size()
    if capacity is not None:
        if max_buffer_size is not None and max_buffer_size != capacity:
            raise ValueError("ASTROLABE_PROPOSAL_BUFFER_SIZE conflicts with callback max_buffer_size")
        max_buffer_size = capacity

    buffer = AsyncProposalPrefetcher(
        producer=profiled_producer,
        batch_size=batch_size,
        max_buffer_size=max_buffer_size,
        prefetch_workers=1,
        base_seed=int(base_seed),
    )
    state = _ProposalBufferState(buffer, applier)
    with _PROPOSAL_BUFFER_LOCK:
        previous = _PROPOSAL_BUFFER
        _PROPOSAL_BUFFER = state
    # A previous configuration is only closed once no trajectory still owns it.
    if previous is not None:
        previous.release(wait=True)
    return buffer


def proposal_buffer_telemetry() -> dict[str, Any] | None:
    """Snapshot the active same-parent proposal buffer telemetry, if any."""
    with _PROPOSAL_BUFFER_LOCK:
        state = _PROPOSAL_BUFFER
    return None if state is None else state.buffer.telemetry().to_dict()


def shutdown_proposal_buffer() -> None:
    """Release the default buffer; a live trajectory keeps its own reference."""
    global _PROPOSAL_BUFFER
    with _PROPOSAL_BUFFER_LOCK:
        state = _PROPOSAL_BUFFER
        _PROPOSAL_BUFFER = None
    _release_proposal_buffer(state)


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


class NativeDecisionBindings:
    """Admit only Scores for this owner's actual pending Candidate and System."""

    _root_candidate_context = None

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


class NativeFlow(NativeDecisionBindings):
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
                terminal_errors=(CoreProjectionRejected, ConfirmedMemberFailure) if phase == "prediction" else (),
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
        # Acquire trajectory ownership last so a construction error cannot leak
        # the reference-counted proposal buffer.
        proposal_buffer = _trajectory_callback_buffer(args)
        self.scientific_context = NativeScientificContext(
            args, loss_computer, stage_manager, runtime_config,
            self._owned_evaluation(evaluate), self._owned_evaluation(evaluate_proposal),
            proposal_buffer=proposal_buffer,
        )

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
            self.current = result.scores
            successor = self.scored(runtime)
        return TrialOutcome(work.identity, "completed", (), (), (),
                            Continuation(successor, result.stop_reason))

    def close(self):
        try:
            self.resources.close()
        finally:
            _release_proposal_buffer(self.scientific_context.proposal_buffer)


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
                    # Flush pending archival writes *before* recording
                    # completion. A background failure therefore follows the
                    # normal failure path instead of a completed run.
                    flush_default_writer()
                    state = "completed"
                finally:
                    try:
                        with stage_span(
                            "controller", "checkpoint", alias="execution_summary",
                        ):
                            _write_execution_summary(args, runtime, state=state, decisions=flow.decisions)
                    except Exception:
                        logging.exception("Could not write the native execution summary")
                    finally:
                        # Exit barrier: surface a flush error only when no
                        # primary exception is already unwinding.
                        _flush_exit_barrier()
            return flow.current
        finally:
            shutdown_proposal_buffer()
            flow.close()


def _write_execution_summary(args, runtime, *, state, recovery="process_lifetime", decisions=None):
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
        if issue := row.get("native_issue"):
            attempt["native_issue"] = {key: issue[key] for key in (
                "binding", "input", "identity", "generation", "request", "pid", "host",
            )}
            if row.get("terminal_evidence"):
                attempt["owner_terminal_evidence"] = row["terminal_evidence"]
        if row["status"] == "failed" and "error" in row:
            attempt["error"] = row["error"]
        if "recovery" in row:
            source = ("explicit_failed_retry" if row["recovery"].get("policy") == "recovery.retry_failed_attempt"
                      else "explicit_reevaluation")
            attempt.update(recovery=row["recovery"], result_source=source,
                           budget_charge=row["budget_charge"])
        attempts.append(attempt)
    checkpoint = runtime.load("run/state")
    if checkpoint is not None and "history_count" in checkpoint:
        advances = int(checkpoint["history_count"])
    else:
        history = checkpoint["history"] if checkpoint is not None else runtime.history
        advances = len(history.records)
    payload = {"runner": "astrolabe.design.coordinator", "recovery": recovery,
               "state": state, "advances": advances, "attempts": attempts}
    if decisions is not None and decisions.sequence_dedup is not None:
        payload["sequence_dedup"] = decisions.sequence_dedup.totals()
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
    # Per-trajectory owned proposal buffer state (``_ProposalBufferState``).
    proposal_buffer: Any = None

    @property
    def dedup_policy(self) -> SequenceDedupPolicy:
        return SequenceDedupPolicy.from_mutator(getattr(self.args, "mutator", None))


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
    duplicate_action: Literal["skip", "stop"] | None = None

    @property
    def duplicate_exhausted(self) -> bool:
        return self.duplicate_action is not None

    @property
    def stop_reason(self) -> str | None:
        if not self.stopped:
            return None
        return "duplicate_exhausted" if self.duplicate_action == "stop" else "scientific_early_stop"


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


def dump_results_checkpoint(decisions, out_dir, *, step, incremental):
    """Persist a decisions checkpoint and synchronously flush archival writes."""
    with stage_span("controller", "checkpoint", step=step, alias="decisions"):
        result = decisions.dump_results(out_dir, incremental=incremental)
    flush_default_writer()
    return result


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
    if context.dedup_policy.enabled:
        decisions.sequence_dedup = SequenceDeduplication.from_decisions(decisions)
    runtime_context = resolve_runtime_context()
    runtime_context.components.decisions = decisions
    step0_reference_gate = runtime_config.get("reference_gate_result")
    if bool(getattr(step0_reference_gate, "gate_active", False)):
        if not bool(getattr(step0_reference_gate, "passed", False)):
            decisions.row_history[-1]["accepted"] = False
            decisions.row_history[-1]["note"] = "reference gate failed"
            decisions.reject_initial_assessment()
            dump_results_checkpoint(
                decisions, runtime_context.runtime_resources.out_dir, step=0, incremental=True,
            )
            raise ValueError(
                "reference_selection step0 reference gate failed: "
                f"reference_tmscore={getattr(step0_reference_gate, 'score', None)} "
                f"threshold={getattr(step0_reference_gate, 'threshold', None)} "
                f"hotspot_score={getattr(step0_reference_gate, 'hotspot_score', None)} "
                f"hotspot_threshold={getattr(step0_reference_gate, 'hotspot_threshold', None)} "
                f"hotspot_passed={getattr(step0_reference_gate, 'hotspot_passed', None)}"
            )
        dump_results_checkpoint(
            decisions, runtime_context.runtime_resources.out_dir, step=0, incremental=True,
        )

    evaluation_result = initial_evaluation_result
    runtime_context.current_run_state.step = 0
    initial_stage_result = _stage_entry(context, step=0, scores=evaluation_result, decisions=decisions)
    if initial_stage_result is not None:
        evaluation_result = initial_stage_result
    runtime_config.pop("reference_gate_result", None)

    if int(args.steps) <= 1:
        dump_results_checkpoint(
            decisions, resolve_runtime_context().runtime_resources.out_dir, step=0, incremental=False,
        )

    supply = runtime_context.components.proposal_supply
    if supply is not None and hasattr(supply, "warm_accepted"):
        supply.warm_accepted(args, stage_manager, evaluation_result, runtime_config,
                             step=1, accepted_revision=decisions.last_accepted)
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
    """One controller step, timed as a single shallow ``controller.step`` span."""
    if _ACTIVE.get() is None and request.context.proposal_buffer is None:
        # Direct bridge calls have no enclosing trajectory lifetime.
        state = _trajectory_callback_buffer(request.context.args)
        try:
            return _advance_optimization_impl(replace(
                request, context=replace(request.context, proposal_buffer=state),
            ))
        finally:
            _release_proposal_buffer(state)
    return _advance_optimization_impl(request)


def _advance_optimization_impl(request: NativeStepRequest) -> NativeStepResult:
    from .native_mutation import MutationStepRequest, execute_mutation, finalize_mutation_stack
    step = int(request.step)
    with stage_span("controller", "step", step=step, alias="native_flow"):
        return _advance_optimization_body(
            request, MutationStepRequest, execute_mutation, finalize_mutation_stack,
        )


def _advance_optimization_body(
    request: NativeStepRequest,
    MutationStepRequest,
    execute_mutation,
    finalize_mutation_stack,
) -> NativeStepResult:
    """Advance one mutation, evaluation, decision and stage-entry step."""
    context = request.context
    args, loss_computer, stage_manager = context.args, context.loss, context.stages
    runtime_config = context.runtime_config
    evaluation_result, decisions, step = request.scores, request.decisions, request.step
    batch_configured = getattr(getattr(args, "mutator", None), "proposal_batch", None) is not None
    buffer_state = context.proposal_buffer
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
    proposal_input = _proposal_input_state(stage_manager, evaluation_result)
    mutation_input_scores = proposal_input["scores"]
    # Input preparation precedes native mutation: each proposal boundary
    # verifies the configured Predocker deliveries before building features.
    # Sequential composition repeats preparation for the current branch;
    # original evaluator evidence remains the Decision's accepted baseline.
    # Mutation phase
    is_accepted = False
    supply = None
    buffered = buffer_state is not None and not batch_configured
    if buffered:
        _invalidate_proposal_input_if_changed(
            buffer_state,
            gate_active=proposal_input["gate_active"],
            fallback=proposal_input["fallback"],
            evidence_identity=proposal_input["evidence_identity"],
        )
        parent_key = _proposal_parent_key(
            decisions.last_accepted, stage_manager.current_stage, proposal_input,
        )
    else:
        parent_key = None
    preceding_stage = stage_manager.current_stage
    policy = context.dedup_policy
    dedup = None
    duplicate_action = None
    try:
        if buffered:
            # Same-parent FIFO consumption: a reject streak reuses prefetched
            # proposals with near-zero wait, and an accepted/state change
            # invalidates every stale draw inside the buffer.
            with stage_span("mutator", "wait", step=step, alias="proposal_buffer"):
                proposal = buffer_state.buffer.next_proposal(parent_key)
            rejection = buffer_state.applier(proposal, runtime_config)
        elif batch_configured:
            supply = resolve_runtime_context().components.proposal_supply
            runtime_config["generated_structure_records"] = {}
            runtime_config["mutator_selector_score_contexts"] = []
            runtime_config.pop("vdm_pair_roles", None)
            runtime_config.pop("vdm_pair_preview", None)
            with stage_span("mutator", "propose", step=step, alias="proposal_batch"):
                rejection = supply.stage_next(
                    args, stage_manager, mutation_input_scores, runtime_config,
                    step=step, accepted_revision=decisions.last_accepted,
                )
        else:
            ordinary_proposals = resolve_runtime_context().components.ordinary_mutation_proposals
            with stage_span("mutator", "propose", step=step, alias="ordinary_mutation"):
                mutation = MutationStepRequest(
                    stage_manager.current_mutators, mutation_input_scores, runtime_config, step,
                    cooperative=False, record_rejection=True, ordinary_proposals=ordinary_proposals,
                    accepted_revision=decisions.last_accepted,
                )
                if policy.enabled:
                    if decisions.sequence_dedup is None:
                        decisions.sequence_dedup = SequenceDeduplication.from_decisions(decisions)
                    dedup = decisions.sequence_dedup
                    proposal = dedup.propose(mutation, policy, int(getattr(args, "seed", 0)))
                    if proposal is None:
                        duplicate_action = policy.on_exhausted
                else:
                    proposal = execute_mutation(mutation)
                rejection = proposal.rejection if proposal is not None else None
        if duplicate_action is not None:
            # No Decision will write the initial row if every draw is a duplicate.
            dump_results_checkpoint(
                decisions, resolve_runtime_context().runtime_resources.out_dir,
                step=step, incremental=True,
            )
            if duplicate_action == "stop":
                return NativeStepResult(evaluation_result, False, True, duplicate_action)
        elif rejection is not None:
            finalize_mutation_stack(runtime_config, accepted=False)
            if buffered:
                # The stack was finalized and this path returns before a
                # Decision; queued prefetched draws are no longer valid.
                buffer_state.buffer.invalidate("infeasible_proposal")
            native_call("decision", decisions.reject_infeasible_proposal, step, rejection)
        if duplicate_action is not None or rejection is not None:
            # Stage entry belongs to the step, even without a candidate to evaluate.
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
            return NativeStepResult(evaluation_result, False, early_stop, duplicate_action)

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
        if dedup is not None or supply is not None:
            resolve_runtime_context().design_state.segment_manager.clear_mutations()
        if supply is not None:
            supply.invalidate()
        if buffered:
            buffer_state.buffer.invalidate("proposal_error")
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
        if buffered:
            buffer_state.buffer.invalidate("decision_error")
        raise
    if buffered:
        if is_accepted:
            # ACCEPT changes the parent: every prefetched draw is stale.
            buffer_state.buffer.on_accept(None)
        else:
            buffer_state.buffer.on_reject(parent_key)
        runtime_config["proposal_buffer_telemetry"] = buffer_state.buffer.telemetry().to_dict()
    if supply is not None:
        assessments = getattr(decisions, "assessments", ()) or ()
        assessment_id = getattr(assessments[-1], "assessment_id", None) if assessments else None
        supply.consume_current(
            supply.active_slot_id, step=step, accepted=is_accepted,
            assessment_id=assessment_id,
        )
        if is_accepted:
            supply.invalidate("accepted")
            if not is_early_stop and hasattr(supply, "warm_accepted"):
                supply.warm_accepted(args, stage_manager, evaluation_result, runtime_config,
                                     step=step + 1, accepted_revision=decisions.last_accepted)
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
