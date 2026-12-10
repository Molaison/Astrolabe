"""Exact, restart-safe context for native mutation decisions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
import operator
from types import MappingProxyType
from typing import Any

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.evaluators.score_contributions import (
    ScoreContribution,
    normalize_score_contributions,
)

from .store import ArrayCodec, DataStore, DataclassCodec, JSONCodec
from .types import (
    Artifact,
    Blob,
    Candidate,
    Dependency,
    InputManifest,
    Key,
    Proposal,
    ProposeRequest,
    SequenceEntity,
    Sample,
    System,
    key_for,
    make_candidate,
    manifest,
)


NATIVE_MUTATION_CONTEXT_SCHEMA = {
    "type": "object",
    "properties": {
        "schema": {"type": "string"},
        "base_candidate": {"type": "string"},
        "proposed_candidate": {"type": "string"},
        "variable": {"type": "string"},
        "sequence_before_pending": {"type": "string"},
        "working_sequence": {"type": "string"},
        "pending_mutations": {"type": "array"},
        "selector_contexts": {"type": "object"},
        "score_contributions": {"type": "array"},
        "pre_update_snapshot": {"type": "null"},
    },
    "required": [
        "schema",
        "base_candidate",
        "proposed_candidate",
        "variable",
        "sequence_before_pending",
        "working_sequence",
        "pending_mutations",
        "selector_contexts",
        "score_contributions",
        "pre_update_snapshot",
    ],
    "additionalProperties": False,
}


class UnsupportedMutationContext(ValueError):
    """Mutation context cannot be represented without losing scientific state."""


def bind_native_mutation_result(
    request: ProposeRequest,
    candidate: Candidate,
    artifacts: tuple[Artifact, ...],
    *,
    component: Key,
    inputs: InputManifest,
) -> Proposal:
    """Bind the proposed assignments and artifacts to the issued request."""
    if make_candidate(request.system, candidate.assignments) != candidate:
        raise UnsupportedMutationContext("proposal candidate differs from its assignments or system")
    if any(
        artifact.candidate != candidate.identity
        or artifact.sample != request.sample
        or request.working.identity not in artifact.derived_from
        for artifact in artifacts
    ):
        raise UnsupportedMutationContext("proposal artifacts differ from the issued candidate, base, or sample")
    parents = tuple(parent.identity for parent in request.parents)
    evidence = tuple(use.evidence.identity for use in request.evidence)
    identity = (
        "proposal/native-mutation/v1",
        component,
        inputs,
        parents,
        request.working.identity,
        candidate.identity,
        evidence,
        request.sampling.identity,
    )
    if artifacts:
        identity += (artifacts,)
    return Proposal(
        identity=key_for(identity),
        parents=parents,
        base=request.working.identity,
        candidate=candidate,
        used_evidence=evidence,
        protocol=request.sampling.identity,
        artifacts=artifacts,
    )


def _canonical_json(value: Any, *, path: str = "$") -> Any:
    if value is None or type(value) in {bool, int, str}:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise UnsupportedMutationContext(
                f"non-finite mutation context value at {path}"
            )
        return value
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise UnsupportedMutationContext(
                    f"mutation context object key at {path} is not a string"
                )
            result[key] = _canonical_json(item, path=f"{path}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [
            _canonical_json(item, path=f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return _canonical_json(value.item(), path=path)
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise UnsupportedMutationContext(
                    f"object-dtype mutation context array at {path}"
                )
            return _canonical_json(value.tolist(), path=path)
    except ImportError:
        pass
    raise UnsupportedMutationContext(
        f"unsupported mutation context value at {path}: "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: _freeze_json(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    return value


def _pending_position(value: Any) -> int:
    try:
        import numpy as np
    except ImportError:
        np = None
    if isinstance(value, bool) or (
        np is not None and isinstance(value, np.bool_)
    ):
        raise UnsupportedMutationContext("pending mutation position is invalid")
    try:
        position = operator.index(value)
    except TypeError as error:
        raise UnsupportedMutationContext(
            "pending mutation position is invalid"
        ) from error
    if position < 0:
        raise UnsupportedMutationContext("pending mutation position is invalid")
    return position


def _segment_type_name(segment: Any) -> str:
    type_name = getattr(getattr(segment, "type", None), "name", None)
    if not isinstance(type_name, str) or not type_name:
        raise UnsupportedMutationContext(
            "mutation segment does not expose a known segment type"
        )
    return type_name


def _has_pending_mutations(segment: Any) -> bool:
    pending = getattr(segment, "mutations", None)
    try:
        return pending is not None and len(pending) > 0
    except TypeError as error:
        raise UnsupportedMutationContext(
            "segment pending mutations are not a finite sequence"
        ) from error


def native_mutation_segments(
    manager: Any | None = None,
) -> tuple[tuple[str, Any], ...]:
    """Return unique polymer segments in stable manager insertion order.

    Shared aliases collapse to one segment because ``unique_segments`` is
    keyed by object identity. Immutable chemicals with no pending mutation are
    explicitly skipped; mutable or pending chemicals and unknown segment types
    fail closed before a native mutator can run.
    """

    selected_manager = (
        resolve_runtime_context().design_state.segment_manager
        if manager is None
        else manager
    )
    try:
        unique = selected_manager.unique_segments
        segments = selected_manager.segments
        primary_names = selected_manager.primary_names
    except AttributeError as error:
        raise UnsupportedMutationContext(
            "legacy segment manager lacks unique segment identity maps"
        ) from error
    if not isinstance(unique, Mapping) or not unique:
        raise UnsupportedMutationContext(
            "mutation context requires at least one unique legacy segment"
        )
    if not isinstance(segments, Mapping) or not isinstance(
        primary_names,
        Mapping,
    ):
        raise UnsupportedMutationContext(
            "legacy segment manager maps are malformed"
        )
    if set(primary_names) != set(unique):
        raise UnsupportedMutationContext(
            "legacy segment manager primary-name map is incomplete or stale"
        )

    known_ids = set(unique)
    dangling = sorted(
        str(name)
        for name, segment in segments.items()
        if id(segment) not in known_ids
    )
    if dangling:
        raise UnsupportedMutationContext(
            "legacy segment aliases reference segments outside manager order: "
            f"{dangling}"
        )

    result: list[tuple[str, Any]] = []
    seen_primary: set[str] = set()
    for segment_id, segment in unique.items():
        if type(segment_id) is not int or segment_id != id(segment):
            raise UnsupportedMutationContext(
                "legacy unique segment key differs from object identity"
            )
        primary = primary_names.get(segment_id)
        if not isinstance(primary, str) or not primary:
            raise UnsupportedMutationContext(
                "legacy segment manager has an invalid primary name"
            )
        if primary in seen_primary:
            raise UnsupportedMutationContext(
                f"duplicate primary segment name {primary!r}"
            )
        seen_primary.add(primary)
        if segments.get(primary) is not segment:
            raise UnsupportedMutationContext(
                f"primary segment name {primary!r} does not identify its segment"
            )
        aliases = tuple(
            name
            for name, candidate in segments.items()
            if candidate is segment
        )
        if not all(isinstance(name, str) and name for name in aliases):
            raise UnsupportedMutationContext(
                f"segment {primary!r} has an invalid exact alias"
            )

        kind = _segment_type_name(segment)
        if kind in {"PROTEIN", "RNA", "DNA"}:
            result.append((primary, segment))
            continue
        if kind in {"SMILES", "CCD"}:
            if getattr(segment, "is_fixed", False) is not True:
                raise UnsupportedMutationContext(
                    f"mutable chemical segment {primary!r} is unsupported"
                )
            if _has_pending_mutations(segment):
                raise UnsupportedMutationContext(
                    f"pending mutations on chemical segment {primary!r} "
                    "are unsupported"
                )
            continue
        raise UnsupportedMutationContext(
            f"unsupported mutation segment kind {kind!r} for {primary!r}"
        )

    if not result:
        raise UnsupportedMutationContext(
            "mutation context requires at least one unique polymer segment"
        )
    return tuple(result)


@dataclass(frozen=True)
class MutationContextPolicy:
    """Immutable declaration that a mutator opts into exact context capture."""

    identity: str
    schema: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.identity, str) or not self.identity.strip():
            raise ValueError("mutation context identity must be non-empty")
        if not isinstance(self.schema, Mapping):
            raise TypeError("mutation context schema must be a mapping")
        normalized = _canonical_json(self.schema, path="policy.schema")
        if not isinstance(normalized, dict):
            raise TypeError("mutation context schema must normalize to an object")
        object.__setattr__(self, "schema", _freeze_json(normalized))

    def descriptor(self) -> dict[str, Any]:
        return {
            "identity": self.identity,
            "schema": _canonical_json(self.schema, path="policy.schema"),
        }


@dataclass(frozen=True)
class NativePendingMutation:
    position: int
    from_token: str
    to_token: str
    entropy: float
    score: float


@dataclass(frozen=True)
class NativeScoreContribution:
    source: str
    metric_name: str
    value: Blob
    scope: str
    entity: str | None
    shape: str
    aggregation: str
    flatten_as: str | None
    provenance: str | None
    enabled: bool


@dataclass(frozen=True)
class NativeMutationResultState:
    schema: str
    base_candidate: Key
    proposed_candidate: Key
    variable: str
    sequence_before_pending: str
    working_sequence: str
    pending_mutations: tuple[NativePendingMutation, ...]
    selector_contexts: Blob
    score_contributions: tuple[NativeScoreContribution, ...]
    pre_update_snapshot: None = None


@dataclass(frozen=True)
class NativeMutationContextDraft:
    policy: MutationContextPolicy
    variable: str
    sequence_before_pending: str
    working_sequence: str
    pending_mutations: tuple[NativePendingMutation, ...]
    selector_contexts: Blob
    score_contributions: tuple[NativeScoreContribution, ...]


_SELECTOR_CONTEXT_CODEC = JSONCodec(
    "astrolabe.design.native-mutation.selector-contexts/v1"
)
_CONTRIBUTION_JSON_CODEC = JSONCodec(
    "astrolabe.design.native-mutation.score-contribution-json/v1"
)
_ARRAYS = ArrayCodec()
NATIVE_MUTATION_CONTEXT_CODEC = DataclassCodec(
    NativeMutationResultState,
    "astrolabe.design.native-mutation.context/v1",
    nested_types=(
        NativePendingMutation,
        NativeScoreContribution,
        Blob,
        Key,
    ),
)
NATIVE_MUTATION_REFERENCE_CODECS = (
    NATIVE_MUTATION_CONTEXT_CODEC,
    _SELECTOR_CONTEXT_CODEC,
    _CONTRIBUTION_JSON_CODEC,
    _ARRAYS,
)


def _store_contribution_value(data: DataStore, value: Any) -> Blob:
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            array = np.asarray(value)
            if array.dtype.hasobject:
                raise UnsupportedMutationContext(
                    "object-dtype score contribution arrays are unsupported"
                )
            return data.put(array, _ARRAYS)
        if isinstance(value, np.generic):
            value = value.item()
        if (
            isinstance(value, (list, tuple))
            and value
            and all(isinstance(item, (int, float, bool, np.number)) for item in value)
        ):
            return data.put(np.asarray(value), _ARRAYS)
    except ImportError:
        pass
    return data.put(
        _canonical_json(value, path="score_contribution.value"),
        _CONTRIBUTION_JSON_CODEC,
    )


def _contribution_records(
    data: DataStore,
    raw: Any,
) -> tuple[NativeScoreContribution, ...]:
    records = []
    for contribution in normalize_score_contributions(raw):
        if not isinstance(contribution, ScoreContribution):
            raise TypeError("normalized score contributions must be ScoreContribution")
        records.append(
            NativeScoreContribution(
                source=contribution.source,
                metric_name=contribution.metric_name,
                value=_store_contribution_value(data, contribution.value),
                scope=contribution.scope,
                entity=contribution.entity,
                shape=contribution.shape,
                aggregation=contribution.aggregation,
                flatten_as=contribution.flatten_as,
                provenance=contribution.provenance,
                enabled=bool(contribution.enabled),
            )
        )
    return tuple(records)


def _pending_mutations(
    segment: Any,
) -> tuple[NativePendingMutation, ...]:
    pending = []
    seen_positions: set[int] = set()
    for raw in tuple(getattr(segment, "mutations", None) or ()):
        if not isinstance(raw, (list, tuple)) or len(raw) != 5:
            raise UnsupportedMutationContext(
                "pending mutations must be complete five-tuples"
            )
        position, from_token, to_token, entropy, score = raw
        position = _pending_position(position)
        if position in seen_positions:
            raise UnsupportedMutationContext(
                f"duplicate pending mutation position {position}"
            )
        seen_positions.add(position)
        if not isinstance(from_token, str) or not isinstance(to_token, str):
            raise UnsupportedMutationContext(
                "pending mutation tokens must be strings"
            )
        try:
            entropy_value = float(entropy)
            score_value = float(score)
        except (TypeError, ValueError) as error:
            raise UnsupportedMutationContext(
                "pending mutation entropy and score must be finite numbers"
            ) from error
        if not math.isfinite(entropy_value) or not math.isfinite(score_value):
            raise UnsupportedMutationContext(
                "pending mutation entropy and score must be finite"
            )
        pending.append(
            NativePendingMutation(
                position=position,
                from_token=from_token,
                to_token=to_token,
                entropy=entropy_value,
                score=score_value,
            )
        )
    return tuple(pending)


def _capture_segment_context(
    *,
    policy: MutationContextPolicy,
    segment_name: str,
    segment: Any,
    selector_contexts: Blob,
    score_contributions: tuple[NativeScoreContribution, ...],
) -> NativeMutationContextDraft:
    sequence = getattr(segment, "sequence", None)
    if not isinstance(sequence, str):
        raise UnsupportedMutationContext(
            f"segment {segment_name!r} base sequence must be a string"
        )
    pending = _pending_mutations(segment)
    for mutation in pending:
        if mutation.position >= len(sequence):
            raise UnsupportedMutationContext(
                f"pending mutation position {mutation.position} is outside "
                f"segment {segment_name!r}"
            )
        if sequence[mutation.position] != mutation.from_token:
            raise UnsupportedMutationContext(
                f"pending mutation source token differs for segment "
                f"{segment_name!r}"
            )
    working_sequence = getattr(segment, "mutated_sequence", None)
    if not isinstance(working_sequence, str):
        raise UnsupportedMutationContext(
            f"segment {segment_name!r} working sequence must be a string"
        )
    if len(sequence) != len(working_sequence):
        raise UnsupportedMutationContext(
            f"segment {segment_name!r} changed sequence length"
        )
    for mutation in pending:
        if working_sequence[mutation.position] != mutation.to_token:
            raise UnsupportedMutationContext(
                f"pending mutation target token differs for segment "
                f"{segment_name!r}"
            )
    return NativeMutationContextDraft(
        policy=policy,
        variable=segment_name,
        sequence_before_pending=sequence,
        working_sequence=working_sequence,
        pending_mutations=pending,
        selector_contexts=selector_contexts,
        score_contributions=score_contributions,
    )


def capture_native_mutation_contexts(
    data: DataStore,
    *,
    policy: MutationContextPolicy,
    runtime_config: Mapping[str, Any],
) -> tuple[NativeMutationContextDraft, ...]:
    """Capture every unique polymer segment after mutate and before apply."""

    if not isinstance(policy, MutationContextPolicy):
        raise TypeError("policy must be MutationContextPolicy")
    if not isinstance(runtime_config, Mapping):
        raise TypeError("runtime_config must be a mapping")
    manager = resolve_runtime_context().design_state.segment_manager
    if getattr(manager, "_pre_update_snapshot", None) is not None:
        raise UnsupportedMutationContext(
            "typed mutation context requires disabled pre-update stack; "
            "manager snapshot is not None"
        )
    segments = native_mutation_segments(manager)

    selector_contexts = _canonical_json(
        runtime_config.get("mutator_selector_score_contexts") or (),
        path="runtime_config.mutator_selector_score_contexts",
    )
    selector_blob = data.put(selector_contexts, _SELECTOR_CONTEXT_CODEC)
    contributions = _contribution_records(
        data,
        runtime_config.get("score_contributions"),
    )
    drafts = tuple(
        _capture_segment_context(
            policy=policy,
            segment_name=segment_name,
            segment=segment,
            selector_contexts=selector_blob,
            score_contributions=contributions,
        )
        for segment_name, segment in segments
    )
    if not drafts:
        raise UnsupportedMutationContext(
            "mutation context captured no polymer segments"
        )
    return drafts


def capture_native_mutation_context(
    data: DataStore,
    *,
    policy: MutationContextPolicy,
    runtime_config: Mapping[str, Any],
) -> NativeMutationContextDraft:
    """Capture one polymer segment as a strict plural-capture convenience."""

    drafts = capture_native_mutation_contexts(
        data,
        policy=policy,
        runtime_config=runtime_config,
    )
    if len(drafts) != 1:
        raise UnsupportedMutationContext(
            "singular mutation context requires exactly one unique polymer "
            f"segment; found {len(drafts)}"
        )
    return drafts[0]


def _assignment_sequence(
    candidate: Candidate,
    variable: str,
    *,
    error_cls: type[Exception] = UnsupportedMutationContext,
) -> str:
    matches = [
        assignment.value
        for assignment in candidate.assignments
        if assignment.variable == variable
    ]
    if len(matches) != 1 or not isinstance(matches[0], SequenceEntity):
        raise error_cls(
            f"candidate does not contain one polymer variable {variable!r}"
        )
    return "".join(matches[0].tokens)


def replay_pending_mutations(
    sequence_before_pending: str,
    pending_mutations: tuple[NativePendingMutation, ...],
    working_sequence: str,
    *,
    error_cls: type[Exception] = UnsupportedMutationContext,
    type_error_cls: type[Exception] = TypeError,
    variable: str | None = None,
) -> str:
    """Validate and deterministically replay ordered 5-tuple pending mutations."""

    label = f" for segment {variable!r}" if variable else ""
    if not isinstance(sequence_before_pending, str) or not isinstance(
        working_sequence, str
    ):
        raise error_cls("native mutation context sequences must be strings")
    if len(sequence_before_pending) != len(working_sequence):
        raise error_cls(f"native mutation context changed sequence length{label}")
    if not isinstance(pending_mutations, tuple):
        raise error_cls(
            f"mutation-context pending mutations must be an ordered tuple{label}"
        )
    working = list(sequence_before_pending)
    seen_positions: set[int] = set()
    for mutation in pending_mutations:
        if not isinstance(mutation, NativePendingMutation):
            raise type_error_cls("pending mutation has an unexpected type")
        if (
            type(mutation.position) is not int
            or mutation.position < 0
            or mutation.position >= len(working)
        ):
            raise error_cls(
                f"mutation-context pending position is outside the sequence{label}"
            )
        if mutation.position in seen_positions:
            raise error_cls(
                f"duplicate pending mutation position {mutation.position}{label}"
            )
        seen_positions.add(mutation.position)
        if working[mutation.position] != mutation.from_token:
            raise error_cls(
                f"pending mutation source token differs from the base sequence{label}"
            )
        if working_sequence[mutation.position] != mutation.to_token:
            raise error_cls(f"pending mutation target token differs from the working sequence{label}")
        working[mutation.position] = mutation.to_token
    replayed = "".join(working)
    if replayed != working_sequence:
        raise error_cls(
            f"mutation-context pending tuple order does not produce its working sequence{label}"
        )
    return replayed


def validate_native_mutation_topology(
    *,
    system: Any | None = None,
    candidate: Candidate | None = None,
    unsupported_error: type[Exception] = UnsupportedMutationContext,
    conflict_error: type[Exception] | None = None,
) -> tuple[tuple[str, Any], ...]:
    """Validate exact, shared-alias-deduplicated polymer-segment coverage."""

    conflict_cls = conflict_error or unsupported_error
    segments = tuple(native_mutation_segments())
    if not segments:
        raise unsupported_error(
            "native mutation topology contains no polymer segments"
        )
    names: list[str] = []
    object_ids: list[int] = []
    for item in segments:
        if not isinstance(item, tuple) or len(item) != 2:
            raise TypeError(
                "native_mutation_segments must return (primary_name, segment) tuples"
            )
        name, segment = item
        if not isinstance(name, str) or not name:
            raise conflict_cls(
                "native mutation topology contains an invalid primary name"
            )
        names.append(name)
        object_ids.append(id(segment))
    if len(names) != len(set(names)) or len(object_ids) != len(set(object_ids)):
        raise conflict_cls(
            "native mutation topology contains duplicate segment coverage"
        )
    if system is not None:
        all_occurrence_names = tuple(
            dict.fromkeys(
                occurrence.variable for occurrence in system.occurrences
            )
        )
        if candidate is None:
            polymer_occurrence_names = all_occurrence_names
        else:
            assignment_kinds = {
                assignment.variable: assignment.value
                for assignment in candidate.assignments
            }
            polymer_occurrence_names = tuple(
                name
                for name in all_occurrence_names
                if isinstance(assignment_kinds.get(name), SequenceEntity)
            )
        if not polymer_occurrence_names:
            raise unsupported_error(
                "selected molecular System has no polymer occurrences"
            )
        segment_names = tuple(name for name, _segment in segments)
        missing_segments = tuple(
            name for name in polymer_occurrence_names if name not in segment_names
        )
        unmatched_segments = tuple(
            name for name in segment_names if name not in polymer_occurrence_names
        )
        if missing_segments:
            raise unsupported_error(
                "selected polymer occurrences lack native mutation contexts: "
                f"{missing_segments!r}"
            )
        if unmatched_segments:
            raise unsupported_error(
                "native polymer segments lack selected physical polymer "
                f"occurrences: {unmatched_segments!r}"
            )
    return segments


def restore_native_score_contributions(
    data: DataStore,
    records: tuple[NativeScoreContribution, ...],
    *,
    error_cls: type[Exception] = UnsupportedMutationContext,
) -> list[ScoreContribution]:
    """Decode durable ScoreContribution payloads from the shared DataStore."""

    restored: list[ScoreContribution] = []
    for record in records:
        if not isinstance(record, NativeScoreContribution):
            raise TypeError("score contribution has an unexpected type")
        if record.value.codec == _ARRAYS.identity:
            value = data.get(record.value, _ARRAYS)
        elif record.value.codec == _CONTRIBUTION_JSON_CODEC.identity:
            value = data.get(record.value, _CONTRIBUTION_JSON_CODEC)
        else:
            raise error_cls(
                "mutation-context score contribution uses an unsupported value codec"
            )
        restored.append(
            ScoreContribution(
                source=record.source,
                metric_name=record.metric_name,
                value=value,
                scope=record.scope,
                entity=record.entity,
                shape=record.shape,
                aggregation=record.aggregation,
                flatten_as=record.flatten_as,
                provenance=record.provenance,
                enabled=record.enabled,
            )
        )
    return restored


def restore_native_selector_contexts(
    data: DataStore,
    blob: Blob,
    *,
    error_cls: type[Exception] = UnsupportedMutationContext,
) -> Any:
    """Decode durable mutator selector contexts from the shared DataStore."""

    if blob.codec != _SELECTOR_CONTEXT_CODEC.identity:
        raise error_cls(
            "mutation-context selector payload uses an unsupported codec"
        )
    return data.get(blob, _SELECTOR_CONTEXT_CODEC)


def _validate_nonpolymer_assignments_unchanged(
    base_candidate: Candidate,
    proposed_candidate: Candidate,
    *,
    error_cls: type[Exception],
) -> None:
    base_values = {
        assignment.variable: assignment.value
        for assignment in base_candidate.assignments
    }
    proposed_values = {
        assignment.variable: assignment.value
        for assignment in proposed_candidate.assignments
    }
    if set(base_values) != set(proposed_values):
        raise error_cls(
            "mutation proposal changed non-polymer assignment coverage"
        )
    for variable, value in base_values.items():
        if isinstance(value, SequenceEntity):
            continue
        if proposed_values[variable] != value:
            raise error_cls(
                f"mutation proposal changed non-polymer assignment {variable!r}"
            )


def _validate_context_state(state: NativeMutationResultState) -> None:
    if not isinstance(state, NativeMutationResultState):
        raise TypeError("native mutation context has the wrong state type")
    if not isinstance(state.schema, str) or not state.schema.strip():
        raise UnsupportedMutationContext("native mutation context schema is empty")
    if not isinstance(state.variable, str) or not state.variable:
        raise UnsupportedMutationContext("native mutation context variable is empty")
    replay_pending_mutations(
        state.sequence_before_pending,
        state.pending_mutations,
        state.working_sequence,
        error_cls=UnsupportedMutationContext,
        type_error_cls=UnsupportedMutationContext,
        variable=state.variable,
    )
    if state.pre_update_snapshot is not None:
        raise UnsupportedMutationContext(
            "native mutation context cannot omit a non-None pre-update snapshot"
        )


def bind_native_mutation_context(
    draft: NativeMutationContextDraft,
    *,
    data: DataStore,
    system: System,
    base: Candidate,
    proposed: Candidate,
    sample: Sample,
) -> tuple[Blob, Artifact]:
    """Bind a pre-apply capture to strict base and proposed candidates."""

    if base.system != system.identity or proposed.system != system.identity:
        raise UnsupportedMutationContext(
            "mutation context candidates belong to another System"
        )
    if _assignment_sequence(base, draft.variable) != draft.sequence_before_pending:
        raise UnsupportedMutationContext(
            "base candidate sequence differs from the captured pre-pending sequence"
        )
    if _assignment_sequence(proposed, draft.variable) != draft.working_sequence:
        raise UnsupportedMutationContext(
            "proposed candidate sequence differs from the captured working sequence"
        )
    for mutation in draft.pending_mutations:
        if mutation.position >= len(draft.sequence_before_pending):
            raise UnsupportedMutationContext(
                "pending mutation position is outside the captured sequence"
            )
        if draft.sequence_before_pending[mutation.position] != mutation.from_token:
            raise UnsupportedMutationContext(
                "pending mutation source token differs from the captured sequence"
            )
        if draft.working_sequence[mutation.position] != mutation.to_token:
            raise UnsupportedMutationContext(
                "pending mutation target token differs from the working sequence"
            )

    state = NativeMutationResultState(
        schema=draft.policy.identity,
        base_candidate=base.identity,
        proposed_candidate=proposed.identity,
        variable=draft.variable,
        sequence_before_pending=draft.sequence_before_pending,
        working_sequence=draft.working_sequence,
        pending_mutations=draft.pending_mutations,
        selector_contexts=draft.selector_contexts,
        score_contributions=draft.score_contributions,
        pre_update_snapshot=None,
    )
    _validate_context_state(state)
    content = data.put(state, NATIVE_MUTATION_CONTEXT_CODEC)
    occurrences = tuple(
        occurrence
        for occurrence in system.occurrences
        if occurrence.variable == draft.variable
    )
    if not occurrences:
        raise UnsupportedMutationContext(
            f"no physical occurrences bind mutation context variable {draft.variable!r}"
        )
    artifact = _mutation_artifact(
        draft.policy, state, system, base, proposed, sample, content, occurrences
    )
    return content, artifact


def _mutation_artifact(policy, state, system, base, proposed, sample, content, occurrences):
    policy_identity = key_for(
        (
            "native-mutation-context-policy/v1",
            policy.identity,
            policy.descriptor()["schema"],
        )
    )
    dependencies = [
        Dependency("system", system.identity),
        Dependency("base-candidate", base.identity),
        Dependency("proposed-candidate", proposed.identity),
        Dependency("sample", key_for(sample)),
        Dependency("context-content", content.identity),
        Dependency("selector-contexts", state.selector_contexts.identity),
        Dependency("context-policy", policy_identity),
    ]
    dependencies.extend(
        Dependency("score-contribution-value", item.value.identity)
        for item in state.score_contributions
    )
    inputs = manifest(tuple(dependencies))
    return Artifact(
        identity=key_for(
            (
                "artifact/native-mutation-context/v1",
                base.identity,
                proposed.identity,
                occurrences,
                sample,
                content,
                inputs,
            )
        ),
        candidate=proposed.identity,
        occurrences=occurrences,
        sample=sample,
        content=content,
        derived_from=(base.identity, proposed.identity),
        inputs=inputs,
    )



def restore_native_mutation_context(
    artifact: Artifact,
    data: DataStore,
) -> NativeMutationResultState:
    if not isinstance(artifact, Artifact):
        raise TypeError("artifact must be Artifact")
    if artifact.content.codec != NATIVE_MUTATION_CONTEXT_CODEC.identity:
        raise UnsupportedMutationContext(
            "artifact does not contain a native mutation context"
        )
    state = data.get(artifact.content, NATIVE_MUTATION_CONTEXT_CODEC)
    _validate_context_state(state)
    if state.proposed_candidate != artifact.candidate:
        raise UnsupportedMutationContext(
            "mutation context proposed candidate differs from its Artifact"
        )
    if set(artifact.derived_from) != {
        state.base_candidate,
        state.proposed_candidate,
    }:
        raise UnsupportedMutationContext(
            "mutation context base/proposed candidates differ from its Artifact"
        )
    if not artifact.occurrences or any(
        occurrence.variable != state.variable
        for occurrence in artifact.occurrences
    ):
        raise UnsupportedMutationContext(
            "mutation context variable differs from its physical occurrences"
        )
    dependencies = {
        (dependency.role, dependency.identity)
        for dependency in artifact.inputs.dependencies
    }
    required = {
        ("base-candidate", state.base_candidate),
        ("proposed-candidate", state.proposed_candidate),
        ("context-content", artifact.content.identity),
    }
    if not required.issubset(dependencies):
        raise UnsupportedMutationContext(
            "mutation context Artifact inputs do not bind its exact state"
        )
    return state


def validate_native_mutation_receipts(
    proposal: Any,
    *,
    before_candidate: Candidate,
    sample: Any | None,
    step: int,
    policy: MutationContextPolicy | None,
    data: DataStore,
    system: Any,
    contract_seed: int,
    unsupported_error: type[Exception] = UnsupportedMutationContext,
    conflict_error: type[Exception] | None = None,
) -> tuple[NativeMutationResultState, ...]:
    """Validate complete plural mutation receipts without mutating live Segments."""

    conflict_cls = conflict_error or unsupported_error
    if proposal.base != before_candidate.identity or proposal.base not in proposal.parents:
        raise conflict_cls("mutation Proposal does not bind its accepted predecessor")
    if before_candidate.system != system.identity or proposal.candidate.system != system.identity:
        raise conflict_cls("mutation Proposal belongs to another System")
    _validate_nonpolymer_assignments_unchanged(
        before_candidate,
        proposal.candidate,
        error_cls=conflict_cls,
    )
    artifacts = tuple(
        artifact
        for artifact in proposal.artifacts
        if artifact.content.codec == NATIVE_MUTATION_CONTEXT_CODEC.identity
    )
    if not artifacts:
        raise unsupported_error(
            "portable native decisions require typed mutation-context Proposal "
            "artifacts; sequence differences are not a recovery source"
        )
    identities = tuple(artifact.identity.digest for artifact in artifacts)
    if len(identities) != len(set(identities)):
        raise conflict_cls(
            "Proposal contains duplicate mutation-context artifacts"
        )

    expected_segments = validate_native_mutation_topology(
        system=system,
        candidate=before_candidate,
        unsupported_error=unsupported_error,
        conflict_error=conflict_cls,
    )
    expected_names = tuple(name for name, _segment in expected_segments)
    states_by_name: dict[str, NativeMutationResultState] = {}
    actual_names: list[str] = []
    for artifact in artifacts:
        state = restore_native_mutation_context(artifact, data)
        if state.variable in states_by_name:
            raise conflict_cls(
                f"duplicate mutation-context coverage for segment {state.variable!r}"
            )
        if policy is not None and state.schema != policy.identity:
            raise conflict_cls(
                "mutation-context artifact policy differs from the selected mutator"
            )
        if state.pre_update_snapshot is not None:
            raise unsupported_error(
                "typed mutation decisions reject mutator stack pre-update snapshots"
            )
        if state.base_candidate != before_candidate.identity:
            raise conflict_cls(
                "mutation-context artifact base differs from the accepted predecessor"
            )
        if state.proposed_candidate != proposal.candidate.identity:
            raise conflict_cls(
                "mutation-context artifact proposal differs from the typed Proposal"
            )
        if artifact.derived_from != (
            before_candidate.identity,
            proposal.candidate.identity,
        ):
            raise conflict_cls(
                "mutation-context artifact derived_from does not bind both candidates"
            )
        if artifact.candidate != proposal.candidate.identity:
            raise conflict_cls(
                "mutation-context artifact belongs to another proposed candidate"
            )
        if sample is not None and artifact.sample != sample:
            raise conflict_cls(
                "mutation-context artifact sample differs from the proposal Work"
            )
        if artifact.sample.seed != contract_seed:
            raise conflict_cls(
                "mutation-context artifact sample seed differs from the contract"
            )
        if (
            not artifact.sample.index.isdecimal()
            or int(artifact.sample.index) != step
        ):
            raise conflict_cls(
                "mutation-context artifact sample index differs from the decision step"
            )
        if _assignment_sequence(
            before_candidate, state.variable, error_cls=conflict_cls
        ) != state.sequence_before_pending:
            raise conflict_cls(
                "accepted predecessor sequence differs from mutation-context input"
            )
        if _assignment_sequence(
            proposal.candidate, state.variable, error_cls=conflict_cls
        ) != state.working_sequence:
            raise conflict_cls(
                "proposed candidate sequence differs from mutation-context working sequence"
            )
        expected_occurrences = tuple(
            occurrence
            for occurrence in system.occurrences
            if occurrence.variable == state.variable
        )
        if artifact.occurrences != expected_occurrences:
            raise conflict_cls(
                "mutation-context artifact occurrences differ from the molecular System"
            )
        if policy is not None and artifact != _mutation_artifact(
            policy, state, system, before_candidate, proposal.candidate,
            artifact.sample, artifact.content, expected_occurrences,
        ):
            raise conflict_cls("mutation receipt does not bind the exact selected policy and inputs")
        if artifact.sample != artifacts[0].sample:
            raise conflict_cls("mutation receipts belong to different samples")
        states_by_name[state.variable] = state
        actual_names.append(state.variable)

    if tuple(actual_names) != expected_names:
        raise conflict_cls(
            "mutation-context artifact order/coverage differs from native polymer "
            f"segments: expected {expected_names!r}, got {tuple(actual_names)!r}"
        )

    states = tuple(states_by_name[name] for name in expected_names)
    if len({state.schema for state in states}) != 1:
        raise conflict_cls(
            "mutation-context artifacts use different context policies"
        )
    selector_contexts = states[0].selector_contexts
    score_contributions = states[0].score_contributions
    if any(
        state.selector_contexts != selector_contexts for state in states[1:]
    ):
        raise conflict_cls(
            "mutation-context artifacts disagree on global selector records"
        )
    if any(
        state.score_contributions != score_contributions
        for state in states[1:]
    ):
        raise conflict_cls(
            "mutation-context artifacts disagree on global score contributions"
        )
    restore_native_selector_contexts(data, selector_contexts, error_cls=conflict_cls)
    restore_native_score_contributions(data, score_contributions, error_cls=conflict_cls)
    return states


__all__ = [
    "MutationContextPolicy",
    "NATIVE_MUTATION_CONTEXT_CODEC",
    "NATIVE_MUTATION_CONTEXT_SCHEMA",
    "NATIVE_MUTATION_REFERENCE_CODECS",
    "NativeMutationContextDraft",
    "NativeMutationResultState",
    "NativePendingMutation",
    "NativeScoreContribution",
    "UnsupportedMutationContext",
    "bind_native_mutation_context",
    "capture_native_mutation_context",
    "capture_native_mutation_contexts",
    "native_mutation_segments",
    "replay_pending_mutations",
    "restore_native_mutation_context",
    "restore_native_score_contributions",
    "restore_native_selector_contexts",
    "validate_native_mutation_receipts",
    "validate_native_mutation_topology",
]
