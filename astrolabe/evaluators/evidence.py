"""Immutable observations of evaluator dispatch and derived artifacts.

These records do not own candidate state or assert an unknown sample identity.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from pathlib import Path
from shutil import copyfile
from types import MappingProxyType
from typing import TYPE_CHECKING, Iterable, Mapping

from astrolabe.evaluation_metric_reference import (
    EvaluatorMetricReference,
    EvaluatorMetricReferenceError,
    SCALAR_METRICS,
)

if TYPE_CHECKING:
    from tempfile import TemporaryDirectory
    from astrolabe.core.folding_input import Input
    from astrolabe.evaluators.contract import CoreEvaluation, SampleKey, StatePrediction
    from astrolabe.evaluators.utils import StandardScores
    from astrolabe.selectors.selection import Site


@dataclass(frozen=True)
class DerivedStructure:
    source_path: Path
    output_path: Path
    operation: str


@dataclass(frozen=True)
class InputObservation:
    oligomer: str
    # Physical chain order and IDs are retained; ligands have no sequence.
    chains: tuple[tuple[str, str, str | None], ...]
    rng_seeds: tuple[int, ...]


@dataclass(frozen=True)
class SampleLossEvidence:
    """Live request/state evidence, not a durable native score envelope."""

    request_id: str
    input: InputObservation
    prediction: StatePrediction
    # Clones and filtered results keep the same owner alive through scoring.
    _coordinates: TemporaryDirectory | None = field(default=None, repr=False, compare=False)
    ligand_atom_ids: Mapping[SampleKey, Mapping[Site, str]] = field(default_factory=dict)


@dataclass(frozen=True)
class SampleLigandAtomIds:
    """User-supplied local Site → canonical atom ID map for exactly one sample."""

    request_id: str
    state: str
    sample: SampleKey
    structure: Path
    atom_ids: Mapping[Site, str]


def attach_sample_ligand_atom_ids(
    scores: StandardScores, mappings: Iterable[SampleLigandAtomIds],
) -> StandardScores:
    """Attach explicit atom identity to a live or replayed sample Loss input.

    This does not establish any metric-axis association. The Loss verifies
    the supplied sites in the same original coordinates and requires a native
    atom label on each axis that will score those sites.
    """
    from astrolabe.selectors.selection import AtomName, Site

    updated = dict(getattr(scores, "sample_loss_evidence", {}))
    for mapping in mappings:
        prefix = f"Ligand atom IDs for {mapping.state!r} {mapping.sample} (request {mapping.request_id})"
        evidence = updated.get(mapping.state)
        if evidence is None or evidence.request_id != mapping.request_id:
            raise ValueError(f"{prefix}: wrong request or state")
        sample = next((sample for sample in evidence.prediction.samples if sample.key == mapping.sample), None)
        if sample is None:
            raise ValueError(f"{prefix}: unknown sample")
        if sample.structure is None or Path(sample.structure).resolve() != Path(mapping.structure).resolve():
            raise ValueError(f"{prefix}: coordinates do not belong to this sample")
        if sample.key in evidence.ligand_atom_ids:
            raise ValueError(f"{prefix}: duplicate mapping")
        atom_ids = dict(mapping.atom_ids)
        if not atom_ids:
            raise ValueError(f"{prefix}: empty mapping")
        ligand_chains = {chain for chain, kind, _ in evidence.input.chains if kind == "Ligand"}
        for site, atom_id in atom_ids.items():
            if (not isinstance(site, Site) or site.complex != mapping.state or site.chain not in ligand_chains
                    or not isinstance(site.position, AtomName) or not isinstance(atom_id, str) or not atom_id.strip()):
                raise ValueError(f"{prefix}: invalid ligand atom mapping {site!r} -> {atom_id!r}")
        updated[mapping.state] = replace(
            evidence, ligand_atom_ids=MappingProxyType({
                **evidence.ligand_atom_ids, sample.key: MappingProxyType(atom_ids),
            }),
        )
    if updated:
        scores.sample_loss_evidence = updated
    return scores


def bind_sample_loss_evidence(
    core: CoreEvaluation,
    observations: tuple[InputObservation, ...],
    *,
    coordinates: TemporaryDirectory | None = None,
) -> StandardScores:
    """Bind a Core result to the dispatched inputs; never pair legacy arrays to paths.

    Live calls snapshot the original coordinates before hooks or later invocations
    can replace the evaluator's public path. Replay callers supply an immutable
    archive and are responsible for keeping it available during scoring.
    """
    by_state = {item.oligomer: item for item in observations}
    if len(by_state) != len(observations) or set(by_state) != set(core.scores.names):
        raise ValueError("Sample loss evidence does not match the dispatched states")
    if not core.request_id:
        raise ValueError("Sample loss evidence requires a request ID")
    root = Path(coordinates.name).resolve() if coordinates is not None else None
    source_paths = set()
    evidence = {}
    for state_index, prediction in enumerate(core.predictions):
        state = prediction.state
        if state not in by_state or state in evidence:
            raise ValueError(f"Unexpected or duplicate sample evidence for {state!r}")
        samples = []
        for sample_index, sample in enumerate(prediction.samples):
            path = sample.structure
            if path is not None:
                source = Path(path).resolve()
                if source in source_paths:
                    raise ValueError(f"{state!r} {sample.key}: sample coordinate path is not unique")
                source_paths.add(source)
                if root is not None and not source.is_relative_to(root):
                    target = root / f"state-{state_index}-sample-{sample_index}{source.suffix}"
                    copyfile(source, target)
                    sample = replace(sample, structure=target)
            samples.append(sample)
        evidence[state] = SampleLossEvidence(
            core.request_id, by_state[state], replace(prediction, samples=tuple(samples)), coordinates,
        )
    core.scores.sample_loss_evidence = evidence
    return core.scores


@dataclass(frozen=True)
class EvaluationRecord:
    invocation_id: int | str
    step: int
    committed_stage: str | None
    execution_stage: str | None
    backend_alias: str
    input: InputObservation
    # Canonical evaluator output for this oligomer, before any post-eval hook.
    original_complex_path: Path | None
    # rng_seeds are the dispatched Input values, not verified backend usage.
    seed_semantics: str = "dispatched_input_rng_seeds"
    sample_identity: None = None
    # Only set from the configured dispatch alias, never its event/display fallback.
    evaluator_alias: str | None = None
    # Legacy report scalars from this result before merging or post-eval processing.
    scalar_scores: tuple[tuple[str, float], ...] = ()


def _published_scalars(result: StandardScores, oligomer: str) -> tuple[tuple[str, float], ...]:
    from astrolabe.evaluators.score_snapshot import safe_metric_mean

    if oligomer not in result.names:
        return ()
    scores = []
    for metric in SCALAR_METRICS:
        values = getattr(result, metric, None)
        if not isinstance(values, Mapping):
            continue
        value = safe_metric_mean(values.get(oligomer))
        if value is not None and math.isfinite(value):
            scores.append((metric, value))
    return tuple(scores)


def resolve_evaluation_scalar(
    records: tuple[EvaluationRecord, ...], oligomer: str, alias: str, metric: str,
) -> float:
    """Read one publication in the supplied evaluation, never ambient state."""
    reference = EvaluatorMetricReference(oligomer, alias, metric)
    if metric not in SCALAR_METRICS:
        raise EvaluatorMetricReferenceError(
            f"{reference}: unsupported scalar metric; available: {', '.join(SCALAR_METRICS)}"
        )
    matches = [
        record for record in records
        if getattr(record, "evaluator_alias", None) == alias and record.input.oligomer == oligomer
    ]
    if not matches:
        raise EvaluatorMetricReferenceError(
            f"{reference}: no dispatch for evaluator alias {alias!r} and oligomer "
            f"{oligomer!r} in the bound evaluation"
        )
    if len(matches) != 1:
        ids = ", ".join(str(record.invocation_id) for record in matches)
        raise EvaluatorMetricReferenceError(
            f"{reference}: ambiguous dispatches ({ids}) in the bound evaluation"
        )
    record = matches[0]
    for name, value in record.scalar_scores:
        if name == metric and type(value) is float and math.isfinite(value):
            return value
    raise EvaluatorMetricReferenceError(
        f"{reference}: invocation {record.invocation_id} did not publish a finite {metric} score"
    )


@dataclass(frozen=True)
class CandidateGroup:
    # Ordered path snapshots within one result; no cross-group correspondence.
    candidate_paths: tuple[tuple[tuple[str, Path], ...], ...]
    invocation_ids: tuple[int | str, ...]
    alignment: str = "unknown"
    # Identifies the dispatch that created this group, never a sample.
    origin_id: int | str | None = None


def observe_evaluation_inputs(inputs: Mapping[str, Input]) -> tuple[InputObservation, ...]:
    """Capture dispatch inputs before the evaluator can mutate them."""
    return tuple(
        InputObservation(
            oligomer=oligo,
            chains=tuple((chain.id, type(chain).__name__, getattr(chain, "sequence", None))
                         for chain in value.chains),
            rng_seeds=tuple(value.rng_seeds),
        )
        for oligo, value in inputs.items()
    )


def attach_evaluation_records(
    result: StandardScores,
    observations: tuple[InputObservation, ...],
    *,
    invocation_id: int | str,
    step: int,
    committed_stage: str | None,
    execution_stage: str | None,
    backend_alias: str,
    evaluator_alias: str | None = None,
) -> StandardScores:
    """Attach invocation context, including to candidates, before post-eval work.

    Candidate context refers to the invocation's canonical output path; it does
    not claim that path identifies the candidate or any particular sample.
    """
    paths = result.complex_paths or {}
    records = tuple(
        EvaluationRecord(
            invocation_id=invocation_id, step=step,
            committed_stage=committed_stage, execution_stage=execution_stage,
            backend_alias=backend_alias, input=observation,
            original_complex_path=(Path(paths[observation.oligomer])
                                   if paths.get(observation.oligomer) is not None else None),
            evaluator_alias=evaluator_alias,
            scalar_scores=_published_scalars(result, observation.oligomer) if evaluator_alias else (),
        )
        for observation in observations
    )
    candidates = tuple(result.candidate_scores or ())
    group = None
    if candidates:
        # Construct the complete snapshot and every pending assignment before
        # publishing any metadata. A malformed later candidate must not leave
        # earlier ones or the canonical result partially annotated.
        group = CandidateGroup(
            candidate_paths=tuple(
                tuple((name, Path(path)) for name, path in candidate.complex_paths.items())
                for candidate in candidates
            ),
            invocation_ids=(invocation_id,),
            origin_id=invocation_id,
        )
    result_groups = result.candidate_groups
    if group is not None:
        result_groups = _merge_candidate_groups((*(result_groups or ()), group))
    updates = [(result, (result.evaluation_records or ()) + records, result_groups)]
    seen = {id(result)}
    for candidate in candidates:
        if id(candidate) in seen:
            continue
        seen.add(id(candidate))
        allowed = set(candidate.names)
        context = tuple(
            replace(record, scalar_scores=_published_scalars(candidate, record.input.oligomer))
            if evaluator_alias else record
            for record in records if record.input.oligomer in allowed
        )
        candidate_groups = _merge_candidate_groups((*(candidate.candidate_groups or ()), group))
        updates.append((candidate, (candidate.evaluation_records or ()) + context, candidate_groups))

    # StandardScores fields are ordinary attributes. Keep prior values for a
    # rollback if a custom subclass rejects a metadata assignment.
    old = [(obj, obj.evaluation_records, obj.candidate_groups) for obj, _, _ in updates]
    try:
        for obj, new_records, new_groups in updates:
            obj.evaluation_records = new_records
            obj.candidate_groups = new_groups
    except BaseException:
        for obj, old_records, old_groups in old:
            object.__setattr__(obj, "evaluation_records", old_records)
            object.__setattr__(obj, "candidate_groups", old_groups)
        raise
    return result


def _filter_group(group: CandidateGroup, allowed: set[str]) -> CandidateGroup | None:
    paths = tuple(tuple((key, path) for key, path in candidate if key in allowed)
                  for candidate in group.candidate_paths)
    if not any(paths):
        return None
    return CandidateGroup(paths, group.invocation_ids, group.alignment, group.origin_id)


def filter_candidate_groups(groups: tuple[CandidateGroup, ...], allowed: set[str]) -> tuple[CandidateGroup, ...]:
    return tuple(filtered for group in groups if (filtered := _filter_group(group, allowed)) is not None)


def _merge_candidate_groups(groups: tuple[CandidateGroup, ...]) -> tuple[CandidateGroup, ...]:
    """Coalesce filtered views of one known origin, keeping request order."""
    combined: list[CandidateGroup] = []
    positions: dict[int | str, int] = {}
    for group in groups:
        origin = group.origin_id
        if origin is None or origin not in positions:
            if origin is not None:
                positions[origin] = len(combined)
            combined.append(group)
            continue
        index = positions[origin]
        previous = combined[index]
        if (len(previous.candidate_paths) != len(group.candidate_paths)
                or previous.invocation_ids != group.invocation_ids
                or previous.alignment != group.alignment):
            raise ValueError("Inconsistent candidate group for the same origin")
        merged_paths = []
        for before, after in zip(previous.candidate_paths, group.candidate_paths):
            paths = dict(before)
            for name, path in after:
                if name in paths and paths[name] != path:
                    raise ValueError("Conflicting candidate path for the same origin")
                paths[name] = path
            merged_paths.append(tuple(paths.items()))
        combined[index] = CandidateGroup(tuple(merged_paths), previous.invocation_ids,
                                         previous.alignment, origin)
    return tuple(combined)


def merge_evidence_metadata(
    merged: StandardScores, results: list[StandardScores], *, strict: bool = False
) -> StandardScores:
    """Attach evidence to an existing score merge, preserving its candidate policy.

    Records and candidate groups follow result/request order. Candidate groups
    are observations only and are never promoted to canonical candidate_scores.
    """
    reports = {}
    derived = {}
    records = []
    groups = []
    residue_axes = {}
    sample_evidence = {}
    for result in results:
        reports.update(result.post_eval_hook_reports or {})
        for oligo, artifacts in (result.derived_structures or {}).items():
            derived.setdefault(oligo, []).extend(artifacts)
        records.extend(result.evaluation_records or ())
        for assembly in result.names:
            # A later producer owns the state; do not carry an earlier request
            # across a replacement, including one with no sample evidence.
            sample_evidence.pop(assembly, None)
        sample_evidence.update(getattr(result, "sample_loss_evidence", {}))
        order = getattr(result, "residue_order", {})
        for metric in ("plddt", "pae", "pde"):
            for assembly in getattr(result, metric, None) or {}:
                # Legacy numerical fields use the last supplied value per metric
                # and assembly. Never carry a previous producer's axis over it.
                residue_axes.setdefault(assembly, {})[metric] = order.get(assembly)
        if result.candidate_groups:
            groups.extend(result.candidate_groups)
        elif result.candidate_scores:
            ids = tuple(dict.fromkeys(record.invocation_id for record in result.evaluation_records or ()))
            groups.append(CandidateGroup(
                candidate_paths=tuple(tuple((name, Path(path)) for name, path in
                                            candidate.complex_paths.items())
                                      for candidate in result.candidate_scores),
                invocation_ids=ids,
            ))
    groups = _merge_candidate_groups(tuple(groups))
    if strict and len(groups) > 1:
        raise ValueError("Cannot align multiple candidate groups without candidate identity")
    # Leave merged.candidate_scores untouched: the caller owns canonical selection.
    merged.post_eval_hook_reports = reports or None
    merged.derived_structures = derived or None
    merged.evaluation_records = tuple(records) or None
    merged.candidate_groups = groups or None
    verified_order = {}
    for assembly, axes in residue_axes.items():
        first = next(iter(axes.values()))
        if first is not None and all(axis == first for axis in axes.values()):
            verified_order[assembly] = first
    if verified_order:
        merged.residue_order = verified_order
    if sample_evidence:
        merged.sample_loss_evidence = sample_evidence
    return merged
