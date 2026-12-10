"""Shared ``Decisions`` adapter for the static portable-native profile.

The adapter consumes typed requests at the shared native scientific owner.
The retired run.py scientific callback route is not used for execution.
It restores only explicit
typed mutation artifacts and never reconstructs pending mutations by comparing
candidate sequences.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import inspect
from pathlib import Path
from types import ModuleType
from typing import Any

from astrolabe.core.runtime_context import resolve_runtime_context

from .native_mutation_state import (
    NATIVE_MUTATION_CONTEXT_SCHEMA,
    MutationContextPolicy,
    NativeMutationResultState,
    replay_pending_mutations,
    restore_native_score_contributions,
    restore_native_selector_contexts,
    validate_native_mutation_receipts,
    validate_native_mutation_topology as _validate_native_mutation_topology,
)
from .native_registry import NativeOperationHooks
from .portable_native_flow import PortableNativeMath
from .portable_native_state import (
    NATIVE_STEP_STATE_SCHEMA,
    DecisionRequest,
    DecisionResult,
    NativeStepState,
    snapshot_decision_state,
    store_numeric_tree,
)
from .runtime import ContractConflict
from .store import DataStore
from .types import Blob, Candidate, Key, key_for


PORTABLE_NATIVE_MATH_SCHEMA = "astrolabe.portable-native.shared-decisions/v1"
PORTABLE_NATIVE_HOOKS_SCHEMA = "astrolabe.portable-native.default-hooks/v1"
PORTABLE_NATIVE_MUTATION_CONTEXT_POLICY = MutationContextPolicy(
    "astrolabe.portable-native.mutation-context/v1",
    NATIVE_MUTATION_CONTEXT_SCHEMA,
)


class UnsupportedPortableNativeMath(ValueError):
    """The selected native proposal lacks exact durable decision state."""


@dataclass(frozen=True)
class PortableNativeHookContext:
    """Frozen inputs for the shared evaluator and mutator hook callbacks."""

    args: Any
    pipeline: Any
    loss_computer: Any
    stage_manager: Any
    evaluator_alias: str
    mutator_alias: str
    config_identity: Key
    source_identity: Key

    def __post_init__(self) -> None:
        if self.pipeline is not None and not isinstance(self.pipeline, ModuleType):
            raise TypeError("pipeline must be a module or None")
        for name in ("evaluator_alias", "mutator_alias"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        for name in ("config_identity", "source_identity"):
            value = getattr(self, name)
            if not isinstance(value, Key):
                raise TypeError(f"{name} must be a content Key")


def _callable_source(value: Any) -> str:
    try:
        return inspect.getsource(value)
    except (OSError, TypeError):
        return (
            f"{getattr(value, '__module__', type(value).__module__)}."
            f"{getattr(value, '__qualname__', type(value).__qualname__)}"
        )


def validate_native_mutation_topology(
    *,
    system: Any | None = None,
    candidate: Candidate | None = None,
) -> tuple[tuple[str, Any], ...]:
    """Model-free preflight for exact legacy polymer-segment coverage."""

    return _validate_native_mutation_topology(
        system=system,
        candidate=candidate,
        unsupported_error=UnsupportedPortableNativeMath,
        conflict_error=ContractConflict,
    )


def validate_mutation_context_artifacts(
    proposal: Any,
    *,
    before: NativeStepState,
    sample: Any | None,
    step: int,
    policy: MutationContextPolicy | None,
    data: DataStore,
    system: Any,
    contract_seed: int,
) -> tuple[NativeMutationResultState, ...]:
    """Validate complete plural coverage without mutating legacy owner state."""

    return validate_native_mutation_receipts(
        proposal,
        before_candidate=before.candidate,
        sample=sample,
        step=step,
        policy=policy,
        data=data,
        system=system,
        contract_seed=contract_seed,
        unsupported_error=UnsupportedPortableNativeMath,
        conflict_error=ContractConflict,
    )


def _measured_scores_blob(state: Any) -> Blob:
    """Return the exact score snapshot captured after shared math extensions."""

    matches = tuple(
        item.value
        for item in state.evaluation_scores
        if item.step == state.last_accepted
    )
    if len(matches) != 1:
        raise ContractConflict(
            "portable native decision state does not have exactly one "
            "evaluation snapshot for its last accepted step"
        )
    return matches[0]


def _apply_pending_mutations(
    states: tuple[NativeMutationResultState, ...],
    *,
    runtime_config: dict[str, Any],
    data: DataStore,
    system: Any,
    candidate: Candidate,
) -> None:
    expected_segments = validate_native_mutation_topology(
        system=system,
        candidate=candidate,
    )
    expected_names = tuple(name for name, _segment in expected_segments)
    state_names = tuple(state.variable for state in states)
    if state_names != expected_names:
        raise UnsupportedPortableNativeMath(
            "mutation-context state does not cover native polymer segments in "
            f"stable order: expected {expected_names!r}, got {state_names!r}"
        )

    first = states[0]
    selectors = restore_native_selector_contexts(
        data,
        first.selector_contexts,
        error_cls=ContractConflict,
    )
    contributions = restore_native_score_contributions(
        data,
        first.score_contributions,
        error_cls=ContractConflict,
    )

    # Validate every segment and every pending tuple before touching the
    # legacy owner. A malformed later artifact must not leave earlier segments
    # partially mutated.
    prepared = []
    for state, (name, segment) in zip(states, expected_segments, strict=True):
        if state.variable != name:
            raise ContractConflict(
                f"mutation-context variable {state.variable!r} differs from {name!r}"
            )
        if segment.sequence != state.sequence_before_pending:
            raise ContractConflict(
                f"active legacy segment {name!r} differs from its accepted sequence"
            )
        if segment.mutations not in (None, []):
            raise ContractConflict(
                f"active legacy segment {name!r} contains unrepresented mutations"
            )
        replay_pending_mutations(
            state.sequence_before_pending,
            state.pending_mutations,
            state.working_sequence,
            error_cls=ContractConflict,
            type_error_cls=TypeError,
            variable=name,
        )
        prepared.append((state, segment, getattr(segment, "mutations", None)))

    try:
        for state, segment, _original in prepared:
            for mutation in state.pending_mutations:
                segment.add_mutations(
                    (
                        mutation.position,
                        mutation.from_token,
                        mutation.to_token,
                        mutation.entropy,
                        mutation.score,
                    )
                )
        for state, segment, _original in prepared:
            if segment.mutated_sequence != state.working_sequence:
                raise ContractConflict(
                    f"legacy segment {state.variable!r} did not reproduce its "
                    "mutation-context working sequence"
                )
    except Exception:
        for _state, segment, original in prepared:
            segment.mutations = None if original is None else list(original)
        raise

    runtime_config["mutator_selector_score_contexts"] = selectors
    runtime_config["score_contributions"] = contributions


def _set_decisions(decisions: Any) -> None:
    resolve_runtime_context().components.decisions = decisions


def _set_global_step(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("portable native step must be a non-negative integer")
    resolve_runtime_context().current_run_state.step = value
    return value


def _apply_single_mutator_stage(stage_manager: Any, mutator: Any) -> None:
    apply_mutation_num = getattr(stage_manager, "_apply_mutation_num", None)
    if not callable(apply_mutation_num):
        raise UnsupportedPortableNativeMath(
            "portable native stage manager cannot resolve mutation_num"
        )
    apply_mutation_num()
    # The portable profile admits exactly one selected mutator, so the legacy
    # StageManager normalization for one alias is necessarily 1.0.
    mutator.mutation_weight = 1.0


def _hook_identity(
    context: PortableNativeHookContext,
    *,
    role: str,
    configure: Any,
    invoke: Any,
) -> tuple[str, str]:
    common = (
        PORTABLE_NATIVE_HOOKS_SCHEMA,
        role,
        getattr(context, f"{role}_alias"),
        context.config_identity,
        context.source_identity,
    )
    identity = key_for(
        common + (_callable_source(configure), _callable_source(invoke))
    ).digest
    invoke_identity = key_for(
        (
            "astrolabe.portable-native.operation-invoker/v1",
            identity,
            _callable_source(invoke),
        )
    ).digest
    return identity, invoke_identity


def build_portable_native_operation_hooks(
    context: PortableNativeHookContext,
) -> Mapping[str, NativeOperationHooks]:
    """Build the frozen production hooks without constructing native models."""

    if not isinstance(context, PortableNativeHookContext):
        raise TypeError("context must be PortableNativeHookContext")
    pipeline = context.pipeline
    if pipeline is None:
        from astrolabe.design.native_mutation import MutationStepRequest, execute_mutation as _exec_mut
        from astrolabe.runtime.pipeline_eval import _finalize_evaluation_result as finalize_evaluation
        execute_mutation = lambda m, s, r, step: _exec_mut(MutationStepRequest(m, s, r, step, False)).rejection
    else:
        finalize_evaluation = getattr(pipeline, "_finalize_evaluation_result", None)
        execute_mutation = getattr(pipeline, "execute_mutation_step", None)
    if not callable(finalize_evaluation) or not callable(execute_mutation):
        raise UnsupportedPortableNativeMath(
            "portable native default hooks require the shared run evaluation "
            "finalizer and mutation-step executor"
        )

    def configure_evaluator(evaluator: Any, request: Any):
        del evaluator
        sample = request.samples[0]
        if not sample.index.isdecimal():
            raise UnsupportedPortableNativeMath(
                "portable native evaluator requires a numeric Sample.index"
            )
        _set_global_step(int(sample.index))
        return None

    def invoke_evaluator(
        evaluator: Any,
        inputs: Mapping[str, Any],
        runtime_config: Mapping[str, Any],
    ):
        step = _set_global_step(int(runtime_config.get("step", -1)))
        if step < 0:
            raise UnsupportedPortableNativeMath(
                "portable native evaluator runtime_config lacks a valid step"
            )
        raw_scores = evaluator.evaluate(inputs, runtime_config)
        return finalize_evaluation(
            context.args,
            raw_scores,
            context.loss_computer,
        )

    def configure_mutator(
        mutator: Any,
        runtime_config: Mapping[str, Any],
        *,
        request: Any,
        sample: Any,
        step: int,
        work_root: Path,
    ):
        del request, sample, work_root
        _set_global_step(step)
        _apply_single_mutator_stage(context.stage_manager, mutator)
        if not isinstance(runtime_config, Mapping):
            raise TypeError("native mutator runtime config must be a mapping")
        return None

    def invoke_mutator(
        mutator: Any,
        protomers: Mapping[str, Any],
        scores: Any,
        runtime_config: Mapping[str, Any],
    ) -> None:
        del protomers
        step = _set_global_step(int(runtime_config.get("step", -1)))
        _apply_single_mutator_stage(context.stage_manager, mutator)
        execute_mutation(
            [mutator],
            scores,
            runtime_config,
            step,
        )

    evaluator_identity, evaluator_invoke_identity = _hook_identity(
        context,
        role="evaluator",
        configure=configure_evaluator,
        invoke=invoke_evaluator,
    )
    mutator_identity, mutator_invoke_identity = _hook_identity(
        context,
        role="mutator",
        configure=configure_mutator,
        invoke=invoke_mutator,
    )
    return {
        context.evaluator_alias: NativeOperationHooks(
            configure=configure_evaluator,
            identity=evaluator_identity,
            invoke=invoke_evaluator,
            invoke_identity=evaluator_invoke_identity,
        ),
        context.mutator_alias: NativeOperationHooks(
            configure=configure_mutator,
            identity=mutator_identity,
            mutation_context=PORTABLE_NATIVE_MUTATION_CONTEXT_POLICY,
            invoke=invoke_mutator,
            invoke_identity=mutator_invoke_identity,
        ),
    }


def build_portable_native_math(
    context: Any,
    *,
    pipeline: Any | None = None,
) -> PortableNativeMath:
    """Construct the shared root/step decision adapter from frozen context."""

    from .portable_native_builder import PortableNativeMathContext

    if not isinstance(context, PortableNativeMathContext):
        raise TypeError("context must be PortableNativeMathContext")
    if pipeline is not None and pipeline is not context.pipeline:
        raise ContractConflict(
            "portable math pipeline must be the same object selected by "
            "the recipe builder; importing a second runner is unsupported"
        )
    policy = context.mutation_context
    if not isinstance(policy, MutationContextPolicy):
        raise UnsupportedPortableNativeMath(
            "portable native decisions require an explicit MutationContextPolicy"
        )
    from astrolabe.runtime import pipeline_eval
    from .native_flow import (
        NativeScientificContext, NativeInitializationRequest, NativeStepRequest,
        initialize_optimization, decide_evaluated,
    )
    active = pipeline_eval if (context.pipeline if pipeline is None else pipeline) is None else (context.pipeline if pipeline is None else pipeline)

    def scientific_context(runtime_config):
        return NativeScientificContext(
            context.args, context.loss_computer, context.stage_manager,
            runtime_config, active.perform_evaluation, active._evaluate_trajectory_proposal,
        )

    data = context.bindings.data
    if not isinstance(data, DataStore):
        raise TypeError("portable math context bindings.data must be a DataStore")
    root_runtime_config = dict(context.root_runtime_config)
    if bool(root_runtime_config.get("mutator_stack_pre_update", False)):
        raise UnsupportedPortableNativeMath(
            "portable native does not support mutator stack pre-update"
        )

    def finalize_root(request, scores, callback_data, destination):
        if callback_data is not data:
            raise ContractConflict("portable root math received another DataStore")
        runtime_config = dict(root_runtime_config)
        runtime_config["step"] = 0
        initialized = initialize_optimization(NativeInitializationRequest(
            scientific_context(runtime_config), scores,
        ))
        decisions, accepted_scores = initialized.decisions, initialized.scores
        if accepted_scores is not scores:
            raise UnsupportedPortableNativeMath(
                "root stage entry changed the accepted evaluation before portable "
                "state capture"
            )
        state = snapshot_decision_state(decisions, callback_data)
        if state.last_accepted != 0 or tuple(
            score.step for score in state.scores
        ) != (0,):
            raise UnsupportedPortableNativeMath(
                "shared root decision math did not produce one accepted step-zero state"
            )
        return NativeStepState(
            schema=NATIVE_STEP_STATE_SCHEMA,
            candidate=request.candidate,
            current_scores=_measured_scores_blob(state),
            decision_state=state,
            static_stage=context.contract.static_stage,
            runtime_context=request.runtime_context,
            next_step=1,
        )

    def decide_step(
        request: DecisionRequest,
        scores,
        callback_data: DataStore,
        destination: Path,
    ) -> DecisionResult:
        if callback_data is not data:
            raise ContractConflict("portable step math received another DataStore")
        if request.before.runtime_context != context.runtime_context:
            raise ContractConflict(
                "portable decision predecessor references another runtime context"
            )
        if request.proposal_context != request.before.runtime_context:
            raise ContractConflict(
                "portable Proposal context differs from the accepted predecessor"
            )
        if request.before.static_stage != context.contract.static_stage:
            raise ContractConflict("portable decision predecessor changed static stage")

        mutation_states = validate_mutation_context_artifacts(
            request.proposal,
            before=request.before,
            sample=None,
            step=request.step,
            policy=policy,
            data=callback_data,
            system=context.bindings.translation.system,
            contract_seed=context.contract.seed,
        )

        from .portable_native_state import restore_decision_state

        decisions = restore_decision_state(
            request.before.decision_state,
            callback_data,
            Path(destination) / "restored-decisions",
        )
        _set_decisions(decisions)
        runtime_config = dict(root_runtime_config)
        runtime_config["step"] = request.step
        _apply_pending_mutations(
            mutation_states,
            runtime_config=runtime_config,
            data=callback_data,
            system=context.bindings.translation.system,
            candidate=request.before.candidate,
        )

        result = decide_evaluated(NativeStepRequest(
            scientific_context(runtime_config), scores, decisions, request.step,
        ))
        accepted_scores, accepted, early_stop = result.scores, result.accepted, result.stopped
        if accepted_scores is not decisions.evaluation_results[
            decisions.last_accepted
        ]:
            raise ContractConflict(
                "shared decision math returned another accepted evaluation"
            )
        decision_state = snapshot_decision_state(decisions, callback_data)
        after = NativeStepState(
            schema=NATIVE_STEP_STATE_SCHEMA,
            candidate=(
                request.proposal.candidate if accepted else request.before.candidate
            ),
            current_scores=(
                _measured_scores_blob(decision_state)
                if accepted
                else request.before.current_scores
            ),
            decision_state=decision_state,
            static_stage=context.contract.static_stage,
            runtime_context=request.before.runtime_context,
            next_step=request.step + 1,
        )
        details = store_numeric_tree(
            callback_data,
            {
                "accepted": bool(accepted),
                "early_stop": bool(early_stop),
                "last_accepted": int(decisions.last_accepted),
                "step": int(request.step),
            },
        )
        return DecisionResult(
            after=after,
            accepted=bool(accepted),
            stop_reason="scientific_early_stop" if early_stop else None,
            decision_details=details,
        )

    helper_source = (
        _callable_source(initialize_optimization),
        _callable_source(decide_evaluated),
    )
    return PortableNativeMath(
        identity=key_for(
            (
                PORTABLE_NATIVE_MATH_SCHEMA,
                context.contract.config_identity,
                context.contract.source_identity,
                policy.descriptor(),
                helper_source,
            )
        ),
        finalize_root=finalize_root,
        decide_step=decide_step,
        requires_mutation_context=True,
        mutation_context_policy=policy,
    )


__all__ = [
    "PORTABLE_NATIVE_HOOKS_SCHEMA",
    "PORTABLE_NATIVE_MATH_SCHEMA",
    "PORTABLE_NATIVE_MUTATION_CONTEXT_POLICY",
    "PortableNativeHookContext",
    "UnsupportedPortableNativeMath",
    "build_portable_native_math",
    "build_portable_native_operation_hooks",
    "validate_mutation_context_artifacts",
    "validate_native_mutation_topology",
]
