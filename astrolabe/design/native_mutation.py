"""Typed mutation operations backed by existing native mutator owners.

The native mutator remains responsible for preparing scientific features,
sampling residues, and retaining its model.  This adapter supplies the
canonical boundary: request validation, serialized native inputs, restoration
of existing ``Scores``, temporary legacy-state activation, and a
complete assignment proposal.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
import logging
import inspect
from pathlib import Path
import threading
from typing import Any, Callable, TYPE_CHECKING

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.profiling import span
from astrolabe.mutators.rfd4_types import GenerationResult

# Shared scientific stack owner for ordinary Trial and typed refinement.
if TYPE_CHECKING:
    from astrolabe.mutators.base import Mutator
    from .proposal_rejection import ProposalInfeasible
    from .continuation import TransportWait
    from astrolabe.mutators.proposal_batch import OrdinaryMutationProposals
from astrolabe.evaluators.scores import Scores
from astrolabe.mutators.utils import build_mutator_runtime_config
from astrolabe.utils.base import (
    extract_secondary_structure_by_proto, log_mutator_sequence_changes,
    snapshot_segment_mutation_site_metrics, summarize_sequence_changes,
)
from astrolabe.utils.log_events import event_span

from .generated_structure import (
    GENERATED_STRUCTURE_REFERENCE_CODECS,
    bind_generated_structure,
)

from .legacy import capture_legacy_candidate
from .native_sequence import finalize_pending_mutations
from .reference_codecs import LEGACY_REFERENCE_CODECS
from .native_mutation_state import (
    NATIVE_MUTATION_REFERENCE_CODECS,
    MutationContextPolicy,
    NativeMutationContextDraft,
    NativeMutationResultState,
    NativePendingMutation,
    NativeScoreContribution,
    UnsupportedMutationContext,
    bind_native_mutation_context,
    bind_native_mutation_result,
    capture_native_mutation_context,
    capture_native_mutation_contexts,
    native_mutation_segments,
    restore_native_mutation_context,
)
from .native_scores import NATIVE_SCORES_REFERENCE_CODECS
from .native_support import LazyNativeOwner, numeric_step
from .operations import FunctionOperation, _describe_operation
from .store import DataStore, JSONCodec, design_codec
from .types import (
    Blob,
    Candidate,
    Dependency,
    EvidenceUse,
    Key,
    Proposals,
    ProposeRequest,
    SamplingPolicy,
    System,
    _Prepared,
    key_for,
    manifest,
)


logger = logging.getLogger(__name__)

_RUNTIME_CONFIG_CODEC = JSONCodec()
_SCOPES = frozenset({"mutable", "all"})


class UnsupportedNativeMutation(ValueError):
    """The request cannot be handed to an existing native mutator safely."""


def _unique_codecs(*groups: Sequence[Any]) -> tuple[Any, ...]:
    result = []
    seen: set[str] = set()
    for group in groups:
        for codec in group:
            if codec.identity not in seen:
                seen.add(codec.identity)
                result.append(codec)
    return tuple(result)


def _callable_identity(value: Callable[..., Any] | None) -> Any:
    if value is None:
        return None
    try:
        return inspect.getsource(value)
    except (OSError, TypeError):
        return f"{value.__module__}.{value.__qualname__}"


def _deduplicate_blobs(blobs: Sequence[Blob]) -> tuple[Blob, ...]:
    result = []
    seen: set[tuple[str, str]] = set()
    for blob in blobs:
        if not isinstance(blob, Blob):
            raise TypeError("operation references must be Blob values")
        identity = (blob.codec, blob.identity.digest)
        if identity not in seen:
            seen.add(identity)
            result.append(blob)
    return tuple(result)


def _prepared(
    request: ProposeRequest,
    inputs,
    references: tuple[Blob, ...],
) -> _Prepared[ProposeRequest]:
    return _Prepared(
        request=request,
        inputs=inputs,
        requirements=(),
        paid_boundary="mutate",
        references=references,
    )


def _role_blob(
    prepared: _Prepared[ProposeRequest],
    role: str,
    codec: str,
) -> Blob:
    matches = tuple(
        dependency
        for dependency in prepared.inputs.dependencies
        if dependency.role == role
    )
    if len(matches) != 1:
        raise ValueError(
            f"prepared native mutation requires exactly one {role!r} dependency"
        )
    return Blob(matches[0].identity, codec)


class NativeMutationOperation(FunctionOperation[ProposeRequest, Proposals]):
    """A cold ``ProposeRequest`` operation around a native mutator owner."""

    def __init__(
        self,
        descriptor,
        *,
        factory: Callable[[], Any],
        bindings: Any,
        sampling_policy: SamplingPolicy,
        options: Mapping[str, Any],
        configure: Callable[..., Mapping[str, Any] | None] | None,
        runtime_config_factory: Callable[[ProposeRequest], Mapping[str, Any] | None]
        | None,
        owner_identity: Key,
        native_invoke: Callable[..., Any] | None = None,
        native_invoke_identity: str | None = None,
        mutation_context: MutationContextPolicy | None = None,
        prepare_native: bool = False,
    ) -> None:
        self.factory = factory
        self.bindings = bindings
        self.sampling_policy = sampling_policy
        self.options = dict(options)
        self.configure = configure
        self.runtime_config_factory = runtime_config_factory
        self.native_invoke = native_invoke
        self.native_invoke_identity = native_invoke_identity
        self.mutation_context = mutation_context
        self.prepare_native = prepare_native
        self._execution_lock = threading.RLock()
        self.owner = LazyNativeOwner(
            factory,
            bindings.data,
            owner_identity,
            alias=descriptor.alias,
        )
        super().__init__(
            descriptor,
            lambda request: None,
            prepare=self._prepare,
            paid_boundary="mutate",
            reference_codecs=_unique_codecs(
                LEGACY_REFERENCE_CODECS,
                NATIVE_SCORES_REFERENCE_CODECS,
                GENERATED_STRUCTURE_REFERENCE_CODECS,
                (
                    NATIVE_MUTATION_REFERENCE_CODECS
                    if self.mutation_context is not None
                    else ()
                ),
            ),
        )
        self.initialization = self.owner.initialization
        self.initialization_request = self.owner.initialization_request

    @property
    def protomer_scope(self) -> str:
        return str(self.options["protomer_scope"])

    def _validate_request(self, request: ProposeRequest) -> None:
        if not isinstance(request, ProposeRequest):
            raise TypeError("native mutation requires a ProposeRequest")
        if request.system is None or not isinstance(request.system, System):
            raise TypeError("ProposeRequest.system must be a System")
        if request.sampling != self.sampling_policy:
            raise UnsupportedNativeMutation(
                "request sampling identity/options do not match the declared native policy"
            )
        if request.selection:
            raise UnsupportedNativeMutation(
                "native mutation does not yet support typed residue Selection"
            )
        if request.packed is not None:
            raise UnsupportedNativeMutation(
                "native mutation does not support packed multistate scores"
            )
        if len(request.evidence) != 1:
            raise UnsupportedNativeMutation(
                "native mutation requires exactly one EvidenceUse; one Evidence "
                "may cover multiple assemblies"
            )
        use = request.evidence[0]
        if not isinstance(use, EvidenceUse):
            raise TypeError("request.evidence must contain EvidenceUse values")
        if not request.parents:
            raise UnsupportedNativeMutation(
                "native mutation requires at least one parent Candidate"
            )
        numeric_step(request.sample)

        bindings = self.bindings
        if not callable(getattr(bindings, "validate", None)):
            raise TypeError("bindings must provide validate(system, candidate)")
        for candidate in request.parents:
            bindings.validate(request.system, candidate)
        bindings.validate(request.system, request.working)

    def _validate_context_representability(self) -> None:
        if self.mutation_context is None:
            return
        try:
            segments = native_mutation_segments()
            if any(getattr(segment, "length_bounds", None) is not None
                   or getattr(segment, "pending_sequence", None) is not None
                   for _, segment in segments):
                raise UnsupportedMutationContext(
                    "complete variable-length proposals cannot be reconstructed by the substitution-only mutation context codec"
                )
            manager = resolve_runtime_context().design_state.segment_manager
            if getattr(manager, "_pre_update_snapshot", None) is not None:
                raise UnsupportedMutationContext(
                    "typed mutation context requires disabled pre-update stack"
                )
        except UnsupportedMutationContext as error:
            raise UnsupportedNativeMutation(
                f"native mutation context is not representable: {error}"
            ) from error
        if not segments:
            raise UnsupportedNativeMutation(
                "native mutation context requires at least one polymer segment"
            )

    def _runtime_config(self, request: ProposeRequest) -> Mapping[str, Any]:
        if self.runtime_config_factory is None:
            config = {}
        else:
            config = self.runtime_config_factory(request)
            if config is None:
                config = {}
        if not isinstance(config, Mapping):
            raise TypeError(
                "runtime_config_factory must return a mapping or None"
            )
        config = dict(config)
        # Sample.index is a job identity. A scientific schedule can declare a
        # different step in the frozen owner runtime configuration.
        config.setdefault("step", numeric_step(request.sample))
        if type(config["step"]) is not int or config["step"] < 0:
            raise ValueError("Native mutator runtime step must be a non-negative integer")
        return config

    @staticmethod
    def _references_for(
        request: ProposeRequest,
        runtime_blob: Blob,
    ) -> tuple[Blob, ...]:
        references: list[Blob] = [
            request.system.topology,
            request.sampling.options,
            runtime_blob,
        ]
        references.extend(
            occurrence.index_map for occurrence in request.system.occurrences
        )
        for candidate in (request.working, *request.parents):
            for assignment in candidate.assignments:
                graph = getattr(assignment.value, "graph", None)
                if isinstance(graph, Blob):
                    references.append(graph)
        for use in request.evidence:
            evidence = use.evidence
            references.extend(
                artifact.content for artifact in evidence.artifacts
            )
            for measurement in evidence.measurements:
                if measurement.values is not None:
                    references.append(measurement.values)
                if measurement.valid_mask is not None:
                    references.append(measurement.valid_mask)
                references.extend(axis.index_map for axis in measurement.axes)
        return _deduplicate_blobs(references)

    def _prepare(self, request: ProposeRequest) -> _Prepared[ProposeRequest]:
        self._validate_request(request)
        self._validate_context_representability()
        if not self.owner.ready:
            raise UnsupportedNativeMutation(
                "native mutator initialization must complete before proposal preparation"
            )
        data = self.bindings.data
        if not isinstance(data, DataStore):
            raise TypeError("bindings.data must be a design DataStore")

        runtime_config = self._runtime_config(request)
        runtime_blob = data.put(runtime_config, _RUNTIME_CONFIG_CODEC)
        request_encoded = design_codec.encode(request)
        dependencies = (
            Dependency(
                "request",
                key_for((design_codec.identity, request_encoded.hex())),
            ),
            Dependency("system", request.system.identity),
            Dependency("bindings", self.bindings.translation.system.identity),
            Dependency("parents", key_for(tuple(item.identity for item in request.parents))),
            Dependency("working", request.working.identity),
            Dependency(
                "evidence",
                key_for(tuple(use.evidence.identity for use in request.evidence)),
            ),
            Dependency("sample", key_for(request.sample)),
            Dependency(
                "sampling-policy",
                key_for(
                    (
                        "native-mutation-sampling/v1",
                        request.sampling.identity,
                        request.sampling.options.identity,
                    )
                ),
            ),
            Dependency("runtime-config", runtime_blob.identity),
            *(
                (
                    Dependency(
                        "invoke",
                        key_for(
                            (
                                "native-mutation-invoke/v1",
                                self.native_invoke_identity,
                            )
                        ),
                    ),
                )
                if self.native_invoke is not None
                else ()
            ),
            Dependency(
                "model",
                key_for(
                    (
                        "native-mutation-model-input/v1",
                        self.owner.identity,
                        self.options,
                    )
                ),
            ),
        )
        references = self._references_for(request, runtime_blob)
        owner = self.owner.get() if self.prepare_native else None
        prepare_native = getattr(owner, "prepare_native_mutation", None)
        if self.prepare_native and not callable(prepare_native):
            raise TypeError("prepared native owner must provide prepare_native_mutation()")
        if callable(prepare_native):
            # The stored request supplies a fresh working copy for legacy
            # callbacks, including nested config values.
            runtime_config = data.get(runtime_blob, _RUNTIME_CONFIG_CODEC)
            runtime_config.setdefault("seed", request.sample.seed)
            if self.native_invoke is not None:
                raise UnsupportedNativeMutation(
                    "prepared native mutation cannot use an independent custom invoker"
                )
            with self._execution_lock, self.bindings.activate(request.working):
                scores = self.bindings.scores_for(request.evidence[0].evidence)
                if self.configure is not None:
                    configured = self.configure(
                        owner, runtime_config, request=request, sample=request.sample,
                        step=runtime_config["step"], work_root=Path(self.bindings.work_root),
                    )
                    if configured is not None:
                        if not isinstance(configured, Mapping):
                            raise TypeError("configure callback must return a mapping or None")
                        runtime_config = dict(configured)
                prepared_native = prepare_native(self._scope_mapping(), scores, runtime_config)
            owner_blob = data.put(prepared_native, _RUNTIME_CONFIG_CODEC)
            runtime_blob = data.put(runtime_config, _RUNTIME_CONFIG_CODEC)
            dependencies = tuple(
                Dependency("runtime-config", runtime_blob.identity)
                if dependency.role == "runtime-config" else dependency
                for dependency in dependencies
            ) + (Dependency("native-prepared", owner_blob.identity),)
            references = self._references_for(request, runtime_blob) + (owner_blob,)
        return _prepared(
            request,
            manifest(dependencies),
            references,
        )

    def _scope_mapping(self) -> Mapping[str, Any]:
        design_state = resolve_runtime_context().design_state
        if self.protomer_scope == "all":
            protomers = design_state.protomers
        else:
            protomers = design_state.mutable_protomers
        if not isinstance(protomers, Mapping) or not protomers:
            raise UnsupportedNativeMutation(
                f"legacy {self.protomer_scope} protomer scope is unavailable or empty"
            )
        return protomers

    @staticmethod
    def _replacements(
        working: Candidate,
        captured: Candidate,
    ) -> tuple[Any, ...]:
        from .types import Assignment

        if captured.system != working.system:
            raise UnsupportedNativeMutation(
                "native mutation changed the molecular System topology"
            )
        working_values = {
            assignment.variable: assignment.value
            for assignment in working.assignments
        }
        replacements = tuple(
            Assignment(assignment.variable, assignment.value)
            for assignment in captured.assignments
            if working_values.get(assignment.variable) != assignment.value
        )
        return replacements

    @staticmethod
    def _validate_nonpolymer_assignments_unchanged(
        base: Candidate,
        proposed: Candidate,
    ) -> None:
        from .types import SequenceEntity

        def nonpolymer(candidate: Candidate) -> dict[str, Any]:
            return {
                assignment.variable: assignment.value
                for assignment in candidate.assignments
                if not isinstance(assignment.value, SequenceEntity)
            }

        if nonpolymer(base) != nonpolymer(proposed):
            raise UnsupportedNativeMutation(
                "durable mutation context cannot preserve changed "
                "non-polymer assignments"
            )

    def _run_native(
        self,
        request: ProposeRequest,
        prepared: _Prepared[ProposeRequest],
    ) -> tuple[Candidate, tuple[NativeMutationContextDraft, ...], GenerationResult | None]:
        data = self.bindings.data
        runtime_blob = _role_blob(
            prepared,
            "runtime-config",
            _RUNTIME_CONFIG_CODEC.identity,
        )
        runtime_config = data.get(runtime_blob, _RUNTIME_CONFIG_CODEC)
        if not isinstance(runtime_config, dict):
            raise TypeError("persisted native runtime config must decode to a mapping")

        use = request.evidence[0]
        scores = self.bindings.scores_for(use.evidence)
        mutator = self.owner.get()
        if not self.prepare_native and callable(getattr(mutator, "prepare_native_mutation", None)):
            raise UnsupportedNativeMutation(
                "this native owner requires prepare_native=True to bind assets before Runtime lookup"
            )
        if self.native_invoke is None and not callable(
            getattr(mutator, "mutate", None)
        ):
            raise TypeError("native mutator factory must return an object with mutate()")

        step = runtime_config["step"]
        has_native_prepared = any(
            dependency.role == "native-prepared" for dependency in prepared.inputs.dependencies
        )
        if self.configure is not None and not has_native_prepared:
            configured = self.configure(
                mutator,
                runtime_config,
                request=request,
                sample=request.sample,
                step=step,
                work_root=Path(getattr(self.bindings, "work_root")),
            )
            if configured is not None:
                if not isinstance(configured, Mapping):
                    raise TypeError(
                        "configure callback must mutate its config or return a mapping"
                    )
                runtime_config = dict(configured)

        selected_protomers = self._scope_mapping()
        response = None
        with span("mutate.propose", backend=type(mutator).__name__):
            if has_native_prepared:
                owner_blob = _role_blob(prepared, "native-prepared", _RUNTIME_CONFIG_CODEC.identity)
                response = mutator.mutate_prepared(
                    data.get(owner_blob, _RUNTIME_CONFIG_CODEC),
                    selected_protomers, scores, runtime_config,
                )
            elif self.native_invoke is None:
                response = mutator.mutate(
                    selected_protomers,
                    scores,
                    runtime_config,
                )
            else:
                response = self.native_invoke(
                    mutator,
                    selected_protomers,
                    scores,
                    runtime_config,
                )
                if response is not None and not isinstance(response, GenerationResult):
                    raise TypeError("native mutator invoker must return None")
        drafts: tuple[NativeMutationContextDraft, ...] = ()
        if self.mutation_context is not None:
            try:
                drafts = capture_native_mutation_contexts(
                    data,
                    policy=self.mutation_context,
                    runtime_config=runtime_config,
                )
            except UnsupportedMutationContext as error:
                raise UnsupportedNativeMutation(
                    f"native mutation context capture failed: {error}"
                ) from error
        # Every segment must be captured successfully before any pending
        # mutation is finalized into the working legacy sequence.
        finalize_pending_mutations()

        captured = capture_legacy_candidate(
            assemblies=tuple(
                assembly.identity
                for assembly in self.bindings.translation.assemblies
            ),
            state=self.bindings.translation.state,
            data=data,
        )
        if self.mutation_context is not None:
            self._validate_nonpolymer_assignments_unchanged(
                request.working,
                captured.candidate,
            )
        replacements = self._replacements(
            request.working,
            captured.candidate,
        )
        candidate = request.system.edit(
            request.working,
            replacements,
            data=data,
        )
        return candidate, drafts, response if isinstance(response, GenerationResult) else None

    def invoke(self, prepared: _Prepared[ProposeRequest]) -> Proposals:
        if not isinstance(prepared, _Prepared):
            raise TypeError("native mutation invoke requires _Prepared input")
        request = prepared.request
        self._validate_request(request)
        data = self.bindings.data
        if not isinstance(data, DataStore):
            raise TypeError("bindings.data must be a design DataStore")

        with self._execution_lock:
            activation = self.bindings.activate(request.working)
            if not hasattr(activation, "__enter__") or not hasattr(
                activation, "__exit__"
            ):
                raise TypeError(
                    "bindings.activate(candidate) must return a context manager"
                )
            with activation:
                candidate, drafts, generation = self._run_native(request, prepared)

        artifacts = tuple(
            bind_native_mutation_context(
                draft,
                data=data,
                system=request.system,
                base=request.working,
                proposed=candidate,
                sample=request.sample,
            )[1]
            for draft in drafts
        )
        if generation is not None:
            artifacts += (bind_generated_structure(
                generation, data=data, system=request.system, base=request.working,
                proposed=candidate, sample=request.sample, inputs=prepared.inputs,
            ),)
        return Proposals((bind_native_mutation_result(
            request, candidate, artifacts,
            component=self.descriptor.identity, inputs=prepared.inputs,
        ),))

    def validate_result(
        self, prepared: _Prepared[ProposeRequest], result: Proposals,
    ) -> None:
        """Check the same proposal binding on delivery and Runtime replay."""
        if not isinstance(result, Proposals) or len(result.items) != 1:
            raise ValueError("native mutation must deliver one proposal")
        proposal, = result.items
        expected = bind_native_mutation_result(
            prepared.request, proposal.candidate, proposal.artifacts,
            component=self.descriptor.identity, inputs=prepared.inputs,
        )
        if proposal != expected:
            raise ValueError("native mutation result differs from the issued proposal request")

    def shutdown(self) -> None:
        with self._execution_lock:
            self.owner.shutdown()


def _mutation_schema(
    schema: Mapping[str, Any] | None,
) -> dict[str, Any]:
    result = (
        {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }
        if schema is None
        else dict(schema)
    )
    if result.get("type") != "object":
        raise ValueError("native mutation options schema must describe an object")
    properties = result.get("properties")
    if properties is None:
        properties = {}
    elif not isinstance(properties, Mapping):
        raise ValueError("native mutation schema properties must be a mapping")
    else:
        properties = dict(properties)
    properties["protomer_scope"] = {
        "type": "string",
        "enum": ["mutable", "all"],
    }
    result["properties"] = properties
    return result


def make_mutator_operation(
    alias: str,
    factory: Callable[[], Any],
    bindings: Any,
    *,
    sampling_policy: SamplingPolicy,
    version: str,
    model_identity: Key,
    options: Mapping[str, Any] | None = None,
    schema: Mapping[str, Any] | None = None,
    configure: Callable[..., Mapping[str, Any] | None] | None = None,
    configure_identity: str | None = None,
    runtime_config_factory: Callable[[ProposeRequest], Mapping[str, Any] | None]
    | None = None,
    invoke: Callable[..., Any] | None = None,
    invoke_identity: str | None = None,
    mutation_context: MutationContextPolicy | None = None,
    prepare_native: bool = False,
) -> FunctionOperation[ProposeRequest, Proposals]:
    """Build a cold native mutation operation.

    ``factory`` is never called while constructing the operation. The shared
    ``LazyNativeOwner`` constructs it in the explicit initialization operation
    and can reconstruct it after restart before a new inference.
    ``configure(mutator, runtime_config, *, request, sample, step, work_root)``
    runs after model construction and immediately before ``mutate``.
    ``runtime_config_factory(request)`` is evaluated during preparation so its
    exact JSON value is journaled and available to a cold rebuild.
    ``prepare_native=True`` opts an owner into pre-cache preparation through
    ``prepare_native_mutation`` and invocation through ``mutate_prepared``.
    Ordinary native owners remain lazy during journal replay.
    """

    if not isinstance(alias, str) or not alias.strip():
        raise ValueError("alias must be a non-empty string")
    if not callable(factory):
        raise TypeError("factory must be callable")
    if not isinstance(sampling_policy, SamplingPolicy):
        raise TypeError("sampling_policy must be a SamplingPolicy")
    if not isinstance(version, str) or not version:
        raise ValueError("version must be a non-empty string")
    if not isinstance(model_identity, Key):
        raise TypeError("model_identity must be a content Key")
    if (configure is None) != (configure_identity is None):
        raise ValueError(
            "configure and configure_identity must be supplied together"
        )
    if configure_identity is not None and (
        not isinstance(configure_identity, str) or not configure_identity.strip()
    ):
        raise ValueError("configure_identity must be a non-empty string")
    if runtime_config_factory is not None and not callable(runtime_config_factory):
        raise TypeError("runtime_config_factory must be callable")
    if (invoke is None) != (invoke_identity is None):
        raise ValueError("invoke and invoke_identity must be supplied together")
    if invoke is not None and not callable(invoke):
        raise TypeError("invoke must be callable")
    if invoke_identity is not None and (
        not isinstance(invoke_identity, str) or not invoke_identity.strip()
    ):
        raise ValueError("invoke_identity must be a non-empty string")
    if mutation_context is not None and not isinstance(
        mutation_context, MutationContextPolicy
    ):
        raise TypeError("mutation_context must be a MutationContextPolicy or None")
    if type(prepare_native) is not bool:
        raise TypeError("prepare_native must be boolean")

    selected_options = {"protomer_scope": "mutable"}
    selected_options.update(dict(options or {}))
    scope = selected_options.get("protomer_scope")
    if scope not in _SCOPES:
        raise ValueError("protomer_scope must be 'mutable' or 'all'")

    effective_schema = _mutation_schema(schema)
    owner_identity = key_for(
        (
            "native-mutator-owner/v1",
            *(("prepared-owner/v1",) if prepare_native else ()),
            model_identity,
            selected_options,
            sampling_policy,
            configure_identity,
            _callable_identity(factory),
            _callable_identity(configure),
            _callable_identity(runtime_config_factory),
            invoke_identity,
            _callable_identity(invoke),
            effective_schema,
            bindings.translation.system.identity,
            bindings.translation.candidate.identity,
            (
                None
                if mutation_context is None
                else (
                    mutation_context.descriptor(),
                )
            ),
        )
    )

    implementations = [
        NativeMutationOperation,
        bind_native_mutation_result,
        LazyNativeOwner,
        factory,
    ]
    if configure is not None:
        implementations.append(configure)
    if runtime_config_factory is not None:
        implementations.append(runtime_config_factory)
    if invoke is not None:
        implementations.append(invoke)
    if mutation_context is not None:
        implementations.extend(
            (
                mutation_context.__class__,
                NativeMutationContextDraft,
                NativeMutationResultState,
                NativePendingMutation,
                NativeScoreContribution,
                capture_native_mutation_contexts,
                capture_native_mutation_context,
                native_mutation_segments,
                bind_native_mutation_context,
                restore_native_mutation_context,
            )
        )

    descriptor = _describe_operation(
        alias,
        ProposeRequest,
        Proposals,
        implementation=tuple(implementations),
        version=version,
        request_codec=design_codec,
        result_codec=design_codec,
        options=selected_options,
        schema=effective_schema,
        model_identity=owner_identity,
        prepare=NativeMutationOperation._prepare,
        paid_boundary="mutate",
        reference_codecs=_unique_codecs(
            LEGACY_REFERENCE_CODECS,
            NATIVE_SCORES_REFERENCE_CODECS,
            GENERATED_STRUCTURE_REFERENCE_CODECS,
            (
                NATIVE_MUTATION_REFERENCE_CODECS
                if mutation_context is not None
                else ()
            ),
        ),
    )
    return NativeMutationOperation(
        descriptor,
        factory=factory,
        bindings=bindings,
        sampling_policy=sampling_policy,
        options=selected_options,
        configure=configure,
        runtime_config_factory=runtime_config_factory,
        owner_identity=owner_identity,
        native_invoke=invoke,
        native_invoke_identity=invoke_identity,
        mutation_context=mutation_context,
        prepare_native=prepare_native,
    )


__all__ = [
    "NativeMutationOperation",
    "UnsupportedNativeMutation",
    "make_mutator_operation",
]


@dataclass(frozen=True)
class MutationStepRequest:
    mutators: Sequence[Mutator]
    scores: Scores
    runtime_config: dict[str, Any]
    step: int
    cooperative: bool = True
    record_rejection: bool = False
    ordinary_proposals: OrdinaryMutationProposals | None = None
    accepted_revision: int | None = None

    def __post_init__(self):
        if not isinstance(self.scores, Scores):
            raise TypeError("Mutation requires canonical Scores")
        if type(self.step) is not int or self.step < 0:
            raise ValueError("Mutation step must be a nonnegative integer")


@dataclass(frozen=True)
class MutationStepResult:
    rejection: ProposalInfeasible | None = None


def execute_mutation(request: MutationStepRequest) -> MutationStepResult:
    from .continuation import complete
    return complete(execute_mutation_continuation(request))


def execute_mutation_continuation(request: MutationStepRequest) -> Generator[TransportWait, object, MutationStepResult]:
    from .native_flow import native_call
    mutators, evaluation_result = request.mutators, request.scores
    runtime_config, step = request.runtime_config, request.step
    cooperative, record_rejection = request.cooperative, request.record_rejection
    ordinary_proposals, accepted_revision = request.ordinary_proposals, request.accepted_revision
    """Execute mutation for all mutators."""
    from astrolabe.profiling import event as profile_event
    from astrolabe.mutators.ligandmpnn import LigandMPNNMutator
    from astrolabe.mutators.native_daemons import NativeSequenceRunner
    from astrolabe.design.proposal_rejection import ProposalInfeasible
    from astrolabe.design.runtime import outcome_is_unknown
    from astrolabe.mutators.utils import EmptyMutationSelection
    from astrolabe.core.mutation_budget import exceeded_stack_reference_budget, stack_reference_constraints
    from astrolabe.core.mutation_budget import current_mutation_count, proposal_allocation
    from astrolabe.mutators.proposal_contract import MutationSequenceProvenance, mutation_sequence_view

    def invoke(mutator, slot):
        try:
            runtime_context = resolve_runtime_context()
            if ordinary_proposals is not None:
                return ordinary_proposals.mutate(
                    mutator, runtime_context.design_state.mutable_protomers, evaluation_result, runtime_config,
                    slot=slot, stage=getattr(runtime_context.components.stage_manager, 'current_stage', None), accepted_revision=accepted_revision,
                )
            return mutator.mutate(runtime_context.design_state.mutable_protomers, evaluation_result, runtime_config)
        except EmptyMutationSelection as skipped:
            runtime_config["mutator_skip_reason"] = skipped.reason
            return None
        except ProposalInfeasible as error:
            if outcome_is_unknown(error):
                raise
            return error

    eligible = (
        cooperative and ordinary_proposals is None and len(mutators) == 1
        and type(mutators[0]) is LigandMPNNMutator
        and type(mutators[0].runner) is NativeSequenceRunner
        and mutators[0].runner.supports_cooperative_transport
        and not runtime_config.get("mutator_stack_pre_update", False)
        and mutators[0].predocker is None
    )
    if cooperative:
        profile_event("proposal.staged" if eligible else "proposal.synchronous_fallback",
                      mutators=[type(item).__name__ for item in mutators],
                      staged_count=int(eligible), synchronous_fallback_count=int(not eligible),
                      step=step, reason=None if eligible else "unsupported_mutation_stack_or_remote_runner")
    # Never carry a prior proposal forward, including sequence-identical proposals.
    runtime_config["generated_structure_records"] = {}
    runtime_config.pop("vdm_pair_roles", None)
    runtime_config.pop("vdm_pair_preview", None)
    if len(mutators) > 1 and any(
        getattr(mutator, "requires_exclusive_mutation", False) for mutator in mutators
    ):
        raise ValueError("The selected joint mutator cannot run in a mutation stack")
    pre_update = bool(runtime_config.get("mutator_stack_pre_update", False))
    if len(mutators) > 1 and not pre_update and any(
        getattr(mutator, "requires_pre_update_stack", False)
        and mutator.see_previous_mutations is not True for mutator in mutators
    ):
        raise ValueError("Proton-PottsMPNN mutation stacks require explicit pre-update.")
    secondary_structure_by_proto = extract_secondary_structure_by_proto(evaluation_result)
    runtime_config["mutator_selector_score_contexts"] = []
    runtime_config.pop("mutator_stack_source_sequences", None)
    design_state = resolve_runtime_context().design_state
    manager = design_state.segment_manager
    parent_segments = {manager.primary_names[key]: str(segment.sequence)
                       for key, segment in manager.unique_segments.items()}
    parent_sequences = {name: str(proto.sequence)
                        for name, proto in design_state.protomers.items()}
    sequence_provenance = MutationSequenceProvenance(manager)
    total_budget = current_mutation_count()
    alias_budgets = {mutator.alias: current_mutation_count(alias=mutator.alias,
                      weight=getattr(mutator, "mutation_weight", 1.0)) for mutator in mutators}
    if pre_update or any(index and mutator.see_previous_mutations is True
                         for index, mutator in enumerate(mutators)):
        runtime_config["mutator_stack_source_sequences"] = parent_sequences
        manager.begin_pre_update_step()
    sequence_constraints = []
    rejection = None
    empty_selections = 0
    max_entropy = runtime_config.get("mutator_stack_pre_update_max_entropy")
    max_entropy = None if max_entropy in (None, "null", "None") else float(max_entropy)
    for index, mutator in enumerate(mutators):
        visibility = mutator.see_previous_mutations
        show_previous = pre_update if visibility is None else visibility
        if visibility is True and index:
            runtime_config["mutator_stack_source_sequences"] = parent_sequences
            sequence_provenance.apply(manager, pre_update=True, max_entropy=max_entropy)
        # Occupancy belongs to composition, independently of whether this alias
        # reads the parent or materialized upstream sequences. Exclude occupied
        # sites before sampling, even with the ordinary visibility defaults.
        protect_stack = (len(mutators) > 1 or visibility is not None
                         or pre_update or manager._pre_update_snapshot is not None)
        occupied = {(manager.primary_names[key], position)
                    for key, segment in manager.unique_segments.items()
                    for position, (before, after) in enumerate(zip(
                        parent_segments[manager.primary_names[key]], segment.mutated_sequence))
                    if before != after} if protect_stack else set()
        runtime_config = build_mutator_runtime_config(
            step=step,
            outprefix="test",
            former_config=runtime_config,
        )
        runtime_config["current_mutator_alias"] = (
            getattr(mutator, "alias", None)
            or getattr(mutator, "name", None)
            or type(mutator).__name__
        )
        runtime_config["mutator_stack_pre_update"] = pre_update or manager._pre_update_snapshot is not None
        runtime_config.pop("mutator_skip_reason", None)
        if max_entropy is not None:
            runtime_config["mutator_sampling_probabilities"] = {}
        runtime_context = resolve_runtime_context()
        before_sequences = {
            name: protomer.mutated_sequence
            for name, protomer in runtime_context.design_state.protomers.items()
        }
        with event_span(
            logger=logger,
            component="mutator",
            alias=getattr(mutator, "alias", getattr(mutator, "name", mutator.__class__.__name__)),
            stage=getattr(runtime_context.components.stage_manager, 'current_stage', None),
            step=step,
            detail=getattr(mutator, "name", mutator.__class__.__name__),
        ) as span:
            view = (mutation_sequence_view(manager, parent_sequences=None if show_previous else parent_segments,
                                           occupied=occupied) if protect_stack else nullcontext())
            budget = (proposal_allocation(mutator.alias, min(alias_budgets[mutator.alias],
                       max(0, total_budget - len(occupied)))) if protect_stack else nullcontext())
            with view as input_sequences, budget:
                runtime_config["proposal_selector_protomers"] = runtime_context.design_state.protomers
                runtime_config["mutator_visible_upstream_sequences"] = (
                    input_sequences if show_previous and input_sequences != parent_sequences else None
                )
                runtime_config["mutator_visible_upstream_binding"] = (
                    sequence_provenance.binding(occupied)
                    if runtime_config["mutator_visible_upstream_sequences"] is not None else None
                )
                if eligible:
                    mutation_result = yield from mutator.mutate_continuation(
                        runtime_context.design_state.mutable_protomers, evaluation_result, runtime_config,
                    )
                elif ordinary_proposals is not None:
                    # The prepared request is the native call. Its result is
                    # applied to the request-local queue after terminal delivery.
                    mutation_result = invoke(mutator, index)
                else:
                    mutation_result = native_call("mutation", invoke, mutator, index)
            runtime_config.pop("mutator_visible_upstream_sequences", None)
            runtime_config.pop("mutator_visible_upstream_binding", None)
            runtime_config.pop("proposal_selector_protomers", None)
            skip_reason = runtime_config.pop("mutator_skip_reason", None)
            if skip_reason is not None:
                empty_selections += 1
                span.finish(result="skipped", reason=skip_reason)
                continue
            if isinstance(mutation_result, ProposalInfeasible):
                rejection = mutation_result
                span.finish(result="infeasible", reason=rejection.reason)
                break
            if protect_stack:
                sequence_provenance.record_pending(
                    manager, f"{step}:{index}:{mutator.alias}",
                    sampling_probabilities=runtime_config.pop("mutator_sampling_probabilities", None),
                )
            sequence_constraints.extend(stack_reference_constraints(mutator))
            if exceeded_stack_reference_budget(
                sequence_constraints, lambda binder: str(resolve_runtime_context().design_state.protomers[binder].mutated_sequence),
            ) is not None:
                raise ValueError("Mutation stack exceeds the original-parent reference mutation budget.")
            from astrolabe.design.native_flow import native_generated_publication
            from astrolabe.mutators.rfd4_types import GenerationResult

            attempt = f"{step}:{runtime_config['current_mutator_alias']}"
            generated_index = None
            if isinstance(mutation_result, GenerationResult):
                generated_index = native_generated_publication(
                    mutation_result, Path(resolve_runtime_context().runtime_resources.out_dir) / "generated_structures",
                    attempt=attempt,
                )
            if generated_index is not None:
                runtime_config["generated_structure_records"][mutation_result.assembly] = {
                    "step": int(step),
                    "attempt": attempt,
                    "index_path": str(generated_index.resolve()),
                    "request_digest": mutation_result.generated.request_digest,
                    "structure_digest": mutation_result.generated.structure_digest,
                }
            after_sequences = {
                name: protomer.mutated_sequence
                for name, protomer in resolve_runtime_context().design_state.protomers.items()
            }
            mutation_summary = summarize_sequence_changes(
                before_sequences,
                after_sequences,
            )
            span.finish(
                result=(
                    "changed"
                    if mutation_summary["changed_positions"] > 0
                    else "unchanged"
                ),
                **mutation_summary,
            )
        site_metrics_snapshot = snapshot_segment_mutation_site_metrics()
        telemetry = getattr(mutator, "last_mutation_telemetry", None)
        if telemetry is None or not isinstance(telemetry, dict):
            telemetry = {"metrics": {}}
        else:
            telemetry = dict(telemetry)
            telemetry["metrics"] = dict(telemetry.get("metrics", {}) or {})
        if site_metrics_snapshot:
            telemetry["site_metrics_by_proto"] = site_metrics_snapshot
        if secondary_structure_by_proto:
            telemetry["metrics"]["secondary_structure"] = "computed"
            telemetry["secondary_structure_by_proto"] = secondary_structure_by_proto
        else:
            telemetry["metrics"].setdefault("secondary_structure", "N/A")
        log_mutator_sequence_changes(
            mutator.name,
            before_sequences,
            after_sequences,
            telemetry=telemetry,
        )
        if pre_update and index < len(mutators) - 1:
            sequence_provenance.apply(manager, pre_update=True, max_entropy=max_entropy)
            if getattr(mutator, "requires_pre_update_stack", False):
                mutator._validate_input_contract(resolve_runtime_context().design_state.mutable_protomers)

    if mutators and empty_selections == len(mutators):
        logger.warning("All Mutators at step %s have empty Position Selectors; no mutation was proposed.", step)
    if rejection is not None and not record_rejection:
        raise rejection
    return MutationStepResult(rejection)


def finalize_mutation_stack(runtime_config: dict, accepted: bool) -> None:
    resolve_runtime_context().design_state.segment_manager.finish_pre_update_step(accepted=bool(accepted))
    if accepted:
        records = runtime_config.get("generated_structure_records") or {}
        if records:
            runtime_config["accepted_generated_structures"] = dict(records)
        else:
            runtime_config.pop("accepted_generated_structures", None)
    runtime_config.pop("mutator_stack_source_sequences", None)
