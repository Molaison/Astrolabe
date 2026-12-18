from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
import logging
from pathlib import Path
from typing import Any, Iterable

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.evaluators.scores import Scores
from astrolabe.mutators.proposal_contract import VisibleSequenceBinding
from astrolabe.selectors.preparation import coordinate_request_identity
from astrolabe.structure_processors.base import run_nested_predocker_on_scores
from astrolabe.structure_processors.delivery import verify_score_structure_inputs


_PREPARED_INPUT = ContextVar("mutator_prepared_structure_input", default=None)


def _input_bindings(scores, names):
    return {
        name: ((scores.complex_paths or {}).get(name), coordinate_request_identity(scores, name))
        for name in names
    }


@dataclass(frozen=True)
class _PreparedInput:
    scores: Scores
    original_binding: dict
    prepared_binding: dict

    def require_request(self, offered):
        selected = set(offered.names)
        if not selected <= self.prepared_binding.keys() or not selected <= set(self.scores.names):
            raise ValueError("Mutator requested Predocker coordinates for an unprepared assembly")
        requested = _input_bindings(offered, selected)
        if not any(all(binding.get(name) == value for name, value in requested.items())
                   for binding in (self.original_binding, self.prepared_binding)):
            raise ValueError("Mutator requested Predocker coordinates for an unprepared input or another request")
        current = requested if offered is self.scores else _input_bindings(self.scores, selected)
        if any(self.prepared_binding[name] != value for name, value in current.items()):
            raise ValueError("Prepared Predocker coordinate source or request changed during consumption")


def prepared_predocker_input(aliases, scores, input_role):
    """Resolve an adapter's request only within its active preparation boundary."""
    active = _PREPARED_INPUT.get()
    if active is None:
        return None
    expected, inputs = active
    names = (aliases,) if isinstance(aliases, str) else tuple(aliases or ())
    if names != expected or input_role not in inputs:
        raise ValueError("Mutator attempted to bypass its declared Predocker input preparation")
    entry = inputs[input_role]
    entry.require_request(scores)
    prepared = entry.scores
    selected = list(scores.names)
    resolved = prepared if selected == list(prepared.names) else prepared.filter_by_oligomer(selected)
    verify_score_structure_inputs(resolved, input_role=input_role)
    return resolved


@contextmanager
def mutation_structure_input(mutator, scores, runtime=None, *, working_sequences: Mapping[str, str] | None = None,
                             sequence_binding: VisibleSequenceBinding | None = None,
                             allow_initial_structure_reference: bool = True):
    """Prepare coordinates; synchronize only explicitly bound visible sequences.

    Existing adapters may ask for their Predocker again; that request resolves
    to this verified delivery rather than advancing a native candidate bank.
    The scope is per invocation, never a reusable cross-parent cache.
    Explicit working_sequences must match the effective protomers supplied to
    Selector/model preparation through proposal_selector_protomers. Coordinates
    are synchronized after verified Predocker delivery, without a new prediction.
    Omitting working_sequences preserves the existing input preparation and
    downstream sequence/coordinate mismatch errors; runtime state alone never
    authorizes sequence synchronization.
    Sequence differences additionally require the composition owner's explicit
    parent constraints and materialized edit provenance in sequence_binding.
    """
    owner = getattr(mutator, "proposal_input_owner", mutator)
    from astrolabe.core.structure_chemistry import verify_declared_source_consumer

    seed = getattr(owner, "initial_structure_reference", None)
    if allow_initial_structure_reference and seed is not None and (runtime or {}).get("step") == 1:
        reference = resolve_runtime_context().initializer_state.structure_references.resolve(seed)
        active = owner.structure_input_assemblies(scores, runtime)
        if active != [reference.oligo]:
            raise ValueError(f"initial_structure_reference {seed!r} requires one active assembly "
                             f"{reference.oligo!r}, got {active}")
        # Never attach predicted confidence or poses to the reference coordinates.
        scores = reference.scores().clone()
        logging.info("MPNN %s step=1 initial_structure_reference=%s assembly=%s path=%s",
                     getattr(owner, "alias", owner.name), seed, reference.oligo,
                     scores.artifacts.structures[reference.oligo])

    verify_declared_source_consumer(
        scores, owner, (runtime or {}).get("proposal_selector_protomers", resolve_runtime_context().design_state.protomers),
    )
    aliases = getattr(owner, "predocker", None)
    if working_sequences is None and not aliases:
        yield scores
        return
    names = (aliases,) if isinstance(aliases, str) else tuple(aliases or ())
    selected = owner.structure_input_assemblies(scores, runtime)
    if not selected:
        yield scores
        return

    if working_sequences is not None:
        if not isinstance(working_sequences, Mapping):
            raise ValueError("Mutator working_sequences must map protomer names to visible sequences")
        protomers = (runtime or {}).get("proposal_selector_protomers", resolve_runtime_context().design_state.protomers)
        working_sequences = dict(working_sequences)
        required = {name for assembly in selected for name in assembly}
        if required - working_sequences.keys() or working_sequences.keys() - protomers.keys():
            raise ValueError("Mutator working_sequences do not cover the selected protomer identities")
        if any(not isinstance(working_sequences[name], str) or working_sequences[name] != protomers[name].sequence
               for name in required):
            raise ValueError("Mutator working_sequences disagree with the visible Selector protomers")
        if sequence_binding is not None:
            if not isinstance(sequence_binding, VisibleSequenceBinding):
                raise ValueError("Mutator sequence_binding must be a VisibleSequenceBinding")
            sequence_binding.validate(protomers, working_sequences)

    def prepare(original, role):
        active = original if selected == list(original.names) else original.filter_by_oligomer(selected)
        delivered = run_nested_predocker_on_scores(names, active, input_role=role) if names else active
        if active is original:
            return delivered
        combined = original.clone()
        combined.complex_paths = {**(original.complex_paths or {}), **(delivered.complex_paths or {})}
        # A partial pose mapping is also unsafe: legacy selectors treat any
        # nonempty mapping as the complete coordinate view. Rebuild on demand.
        combined.complex_poses = None
        combined.derived_structures = {**(original.derived_structures or {}), **(delivered.derived_structures or {})}
        return combined

    inputs = {}
    primary = prepare(scores, "primary")
    inputs["primary"] = scores, primary
    for source in normalize_supplemental_structures(getattr(owner, "supplemental_structures", None)):
        original = _resolve_supplemental_structure_scores(scores, source, mutator.name)
        role_assemblies = [name for name in selected if name in original.names]
        if not role_assemblies:
            continue
        inputs[source] = original, prepare(original, source)
    for role, (original, prepared) in inputs.items():
        if not names:
            continue
        role_assemblies = [name for name in selected if name in original.names]
        paths = {name: (original.complex_paths or {}).get(name) for name in role_assemblies}
        if any(path is None for path in paths.values()) or not set(paths) <= set(prepared.complex_paths or {}):
            raise ValueError("Predocker must deliver every selected Mutator structure before mutation")
        for assembly, path in paths.items():
            records = (prepared.derived_structures or {}).get(assembly, ())
            if len(records) < len(names):
                raise ValueError(f"{assembly}: missing required Predocker delivery before mutation")
            chain = records[-len(names):]
            previous = Path(path).absolute()
            for alias, record in zip(names, chain, strict=True):
                if record.operation != alias or Path(record.source_path).absolute() != previous:
                    raise ValueError(f"{assembly}: Predocker delivery order/input mismatch")
                record.verify_delivery(assembly, record.output_path, input_role=role)
                record.input_coordinate.verify(record.source_path)
                for reference in record.references:
                    reference.verify(reference.path)
                previous = Path(record.output_path).absolute()
            if previous != Path(prepared.complex_paths[assembly]).absolute():
                raise ValueError(f"{assembly}: Mutator coordinates bypass the last Predocker")
    if working_sequences is not None:
        from astrolabe.mutators.structure_sync import synchronize_working_structure_scores

        for role, (original, prepared) in inputs.items():
            inputs[role] = original, synchronize_working_structure_scores(
                prepared, protomers, [name for name in selected if name in prepared.names],
                working_sequences=working_sequences, sequence_binding=sequence_binding,
                input_role=role, runtime=runtime,
            )
    primary = inputs["primary"][1]
    bindings = {
        role: _PreparedInput(prepared, _input_bindings(original, original.names),
                             _input_bindings(prepared, prepared.names))
        for role, (original, prepared) in inputs.items()
    }
    token = _PREPARED_INPUT.set((names, bindings))
    try:
        yield primary
    finally:
        _PREPARED_INPUT.reset(token)


@dataclass(frozen=True)
class SupplementalStructureScores:
    source: str
    scores: Scores


@dataclass(frozen=True)
class StructureInputScores:
    primary: Scores
    supplemental: tuple[SupplementalStructureScores, ...] = ()
    skipped: tuple[dict, ...] = ()


def normalize_supplemental_structures(value: Any) -> tuple[str, ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        items: Iterable[Any] = [value]
    elif isinstance(value, Iterable):
        items = value
    else:
        raise ValueError(
            "supplemental_structures must be a string or a list of strings."
        )

    normalized: list[str] = []
    for item in items:
        source = str(item).strip()
        if not source:
            continue
        if source == "structure_start_reference":
            raise ValueError("structure_start_reference must be migrated to explicit structure reference names")
        if source not in normalized:
            normalized.append(source)
    return tuple(normalized)


def prepare_structure_input_scores(
    evaluation_scores: Scores,
    *,
    supplemental_structures: Any = None,
    predocker: Any = None,
    mutator_name: str = "mutator",
    predocker_runner: Any | None = None,
) -> StructureInputScores:
    primary = _maybe_predock(
        predocker,
        evaluation_scores,
        input_role="primary",
        predocker_runner=predocker_runner,
    )
    supplemental, skipped = [], []
    for source in normalize_supplemental_structures(supplemental_structures):
        reference = resolve_runtime_context().initializer_state.structure_references.resolve(source)
        if not reference.oligo:
            raise ValueError(f"{mutator_name}: structure reference {source!r} needs an oligo")
        if reference.oligo not in evaluation_scores.names:
            skipped.append({"source": source, "status": "skipped", "reason": "oligomer_not_in_request"})
            continue
        scores = _resolve_supplemental_structure_scores(evaluation_scores, source, mutator_name)
        supplemental.append(SupplementalStructureScores(source, _maybe_predock(
            predocker, scores, input_role=source, predocker_runner=predocker_runner,
        )))
    return StructureInputScores(primary, tuple(supplemental), tuple(skipped))


def _maybe_predock(
    predocker: Any,
    scores: Scores,
    *,
    input_role: str,
    predocker_runner: Any | None = None,
) -> Scores:
    if predocker is None:
        prepared = scores
    elif predocker_runner is None or predocker_runner is run_nested_predocker_on_scores:
        prepared = run_nested_predocker_on_scores(predocker, scores, input_role=input_role)
    else:
        prepared = predocker_runner(predocker, scores)
    verify_score_structure_inputs(prepared, input_role=input_role)
    return prepared


def _resolve_supplemental_structure_scores(
    evaluation_scores: Scores,
    source: str,
    mutator_name: str,
) -> Scores:
    active = _PREPARED_INPUT.get()
    if active is not None and source in active[1]:
        inputs = active[1]
        inputs["primary"].require_request(evaluation_scores)
        supplemental = inputs[source]
        supplemental.require_request(supplemental.scores)
        return supplemental.scores
    references = resolve_runtime_context().initializer_state.structure_references
    reference = references.resolve(source)
    scores = reference.scores()
    selected = [name for name in evaluation_scores.names if name in scores.names]
    return scores.filter_by_oligomer(selected)
