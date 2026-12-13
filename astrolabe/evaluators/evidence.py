"""Immutable observations of evaluator dispatch and derived artifacts.

These records do not own candidate state or assert an unknown sample identity.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import file_digest, sha256
import math
from pathlib import Path
from shutil import copyfile
from types import MappingProxyType
from typing import TYPE_CHECKING, Iterable, Literal, Mapping

from astrolabe.evaluators.evaluation_metric_reference import (
    EvaluatorMetricReference,
    EvaluatorMetricReferenceError,
    SCALAR_METRICS,
)

if TYPE_CHECKING:
    from tempfile import TemporaryDirectory

    import numpy as np

    from astrolabe.core.folding_input import CoreInput
    from astrolabe.evaluators.contract import CoreEvaluation, SampleKey, StatePrediction
    from astrolabe.evaluators.scores import Scores
    from astrolabe.selectors.selection import Site


@dataclass(frozen=True)
class StructureCoordinate:
    path: Path
    sha256: str

    @classmethod
    def read(cls, path: Path) -> StructureCoordinate:
        from astrolabe.mutators.state_protocol import file_reference

        reference = file_reference(path)
        return cls(Path(reference["path"]), reference["sha256"])

    def verify(self, path: Path) -> None:
        if self.path != Path(path).absolute() or self != self.read(path):
            raise ValueError(f"Derived structure coordinate changed or was replaced: {path}")


PredockerStatus = Literal["success", "skipped", "fallback", "error", "unknown"]
ConsumablePredockerStatus = Literal["success", "skipped", "fallback"]


@dataclass(frozen=True)
class DerivedStructure:
    source_path: Path
    output_path: Path | None
    operation: str
    # The original three-field post-evaluation records have no delivery status.
    assembly: str | None = field(default=None, kw_only=True)
    input_role: str | None = field(default=None, kw_only=True)
    status: PredockerStatus | None = field(default=None, kw_only=True)
    input_coordinate: StructureCoordinate | None = field(default=None, kw_only=True)
    output_coordinate: StructureCoordinate | None = field(default=None, kw_only=True)
    references: tuple[StructureCoordinate, ...] = field(default=(), kw_only=True)
    receipt: Path | None = field(default=None, kw_only=True)
    native_receipt: Path | None = field(default=None, kw_only=True)

    def verify_delivery(self, assembly: str, path: Path, *, input_role: str) -> None:
        if (self.status not in {"success", "skipped", "fallback"}
                or self.assembly != assembly or self.input_role != input_role
                or self.input_coordinate is None or self.output_coordinate is None
                or self.input_coordinate.path != Path(self.source_path).absolute()
                or self.output_path is None or Path(self.output_path).absolute() != Path(path).absolute()):
            raise ValueError(f"{self.operation}/{assembly}: no derived coordinate bound to {input_role!r}")
        self.output_coordinate.verify(path)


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
    scores: Scores, mappings: Iterable[SampleLigandAtomIds],
) -> Scores:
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
) -> Scores:
    """Bind a Core result to the dispatched inputs; never pair legacy arrays to paths.

    Live calls snapshot the original coordinates before hooks or later invocations
    can replace the evaluator's public path. Replay callers supply an immutable
    archive and are responsible for keeping it available during scoring.
    """
    from astrolabe.evaluators.contract import SampleKey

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
        origin = core.scores.origins.get(state)
        if prediction.samples and origin is not None and origin.request_id not in (None, core.request_id):
            raise ValueError(f"{state!r}: sample evidence belongs to another score request")
        selected = core.scores.artifacts.selected_predictions.get(state)
        if selected is not None and selected[1:] != (core.request_id, prediction.selected):
            raise ValueError(f"{state!r}: sample evidence conflicts with the published selection")
        samples = []
        for sample_index, sample in enumerate(prediction.samples):
            if (not isinstance(sample.key, SampleKey)
                    or not isinstance(sample.key.native_id, str) or not sample.key.native_id
                    or (sample.key.seed is not None and type(sample.key.seed) is not int)):
                raise ValueError(f"{state!r}: invalid native sample identity")
            path = sample.structure
            if path is not None:
                source = Path(path).resolve()
                if source in source_paths:
                    raise ValueError(f"{state!r} {sample.key}: sample coordinate path is not unique")
                source_paths.add(source)
                if root is not None and not source.is_relative_to(root):
                    # Indices allocate paths within this snapshot. The sample
                    # retains its backend-provided key through the copy.
                    target = root / f"state-{state_index}-sample-{sample_index}{source.suffix}"
                    copyfile(source, target)
                    sample = replace(sample, structure=target)
            samples.append(sample)
        evidence[state] = SampleLossEvidence(
            core.request_id, by_state[state], replace(prediction, samples=tuple(samples)), coordinates,
        )
    producers = {origin.producer for origin in core.scores.origins.values()}
    core.scores.bind_predictions(
        tuple(item.prediction for item in evidence.values()),
        producer=next(iter(producers)) if len(producers) == 1 else None,
        request_id=core.request_id,
    )
    core.scores.sample_loss_evidence = evidence
    return core.scores


@dataclass(frozen=True)
class PublishedPAEFile:
    """One version of a local file named by a PAE publication."""

    path: Path
    content_digest: str

    @classmethod
    def read(cls, path: Path) -> PublishedPAEFile:
        path = path.resolve(strict=True)
        with path.open("rb") as stream:
            return cls(path, file_digest(stream, "sha256").hexdigest())

    @classmethod
    def from_bytes(cls, path: Path, contents: bytes) -> PublishedPAEFile:
        return cls(path.resolve(strict=True), sha256(contents).hexdigest())

    def verified_bytes(self) -> bytes:
        contents = self.path.read_bytes()
        if sha256(contents).hexdigest() != self.content_digest:
            raise ValueError(f"Published file changed at {self.path}")
        return contents


@dataclass(frozen=True)
class PublishedResiduePAE:
    scope: tuple[int | str, str]
    coordinates: PublishedPAEFile
    residue_order: tuple[tuple[str, int], ...]
    source_matrix: object = field(repr=False, compare=False)
    values: np.ndarray = field(repr=False, compare=False)


@dataclass(frozen=True)
class PublishedAF3PAE:
    scope: tuple[int | str, str]
    coordinates: PublishedPAEFile
    native_coordinates: PublishedPAEFile
    confidence: PublishedPAEFile


@dataclass(frozen=True)
class ScopedScalar:
    """One producer-defined scalar with its native scope and numeric basis."""

    name: str
    value: float
    unit: str
    statistic: str
    reference_state: str | None = None
    replicate: int | None = None
    reduction: str | None = None
    seed: int | None = None
    denominators: tuple[tuple[str, int], ...] = ()
    reference_states: tuple[str, ...] = ()

    def __post_init__(self):
        if type(self.value) is not float or not math.isfinite(self.value):
            raise ValueError(f"{self.name}: a scoped scalar must be one finite float")

    def matches(self, reference: EvaluatorMetricReference) -> bool:
        if self.name != reference.metric or self.reference_state != reference.reference_state:
            return False
        if reference.replicate is not None:
            return reference.reduction is None and self.replicate == reference.replicate
        if reference.reduction is not None:
            return self.reduction == reference.reduction
        return self.replicate is None and self.reduction is None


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
    # Optional live PAE published alongside the original coordinates.
    pae_publication: PublishedResiduePAE | PublishedAF3PAE | None = field(default=None, kw_only=True)
    scoped_scalars: tuple[ScopedScalar, ...] = field(default=(), kw_only=True)


def _dispatch_source(result: Scores, oligomer: str, alias: str, origin) -> bool:
    """Invocation IDs are observational; compare against the actual score publication."""
    from astrolabe.evaluators.scores import ScoreOrigin, same_score_publication

    current = result.origins.get(oligomer, ScoreOrigin())
    return (current.producer in (None, alias) and origin is not None
            and origin.producer in (None, alias)
            and (origin == current or same_score_publication(origin, current)))


def _published_scalars(result: Scores, oligomer: str, alias: str) -> tuple[tuple[str, float], ...]:
    from astrolabe.evaluators.score_snapshot import safe_metric_mean

    if oligomer not in result.names:
        return ()
    scores = []
    for metric in SCALAR_METRICS:
        observation = result.confidence.read(metric, oligomer)
        if not _dispatch_source(result, oligomer, alias, result.metric_origin(observation.scope, metric, oligomer)):
            continue
        value = (safe_metric_mean(result.confidence.values(metric, oligomer))
                 if observation.status == "present" else None)
        if value is not None and math.isfinite(value):
            scores.append((metric, value))
    return tuple(scores)


def _published_scoped_scalars(result: Scores, oligomer: str, alias: str) -> tuple[ScopedScalar, ...]:
    if oligomer not in result.names or not _dispatch_source(result, oligomer, alias, result.origins.get(oligomer)):
        return ()
    return getattr(result, "scoped_scalar_publications", {}).get(oligomer, ())


def _published_pae(
    result: Scores, invocation_id: int | str, oligomer: str, path: Path | None,
    *, af3_output_dir: Path | None,
) -> PublishedResiduePAE | PublishedAF3PAE | None:
    """Capture the result's own axis before any merge or coordinate change."""
    if path is None:
        return None
    from astrolabe.evaluators.scores import same_score_publication

    publication = result.confidence.read("pae", oligomer)
    if publication.observations or ("pae", oligomer) in result.availability:
        if publication.status != "present" or not same_score_publication(
            result.metric_origin(publication.scope, "pae", oligomer), result.artifacts.origins[oligomer]
        ):
            return None
    scope = (invocation_id, oligomer)
    try:
        order = (getattr(result, "residue_order", None) or {}).get(oligomer)
        if order is not None:
            if publication.scope != "residue_pair" or len(publication.observations) != 1:
                return None
            matrix = publication.observations[0].metric
            if matrix.unit != "angstrom":
                return None
            # This receipt has only one order. Do not relabel a matrix whose
            # two declared axes cannot both be represented by that order.
            from astrolabe.evaluators.contract import CoordinateLabel

            labels = tuple(CoordinateLabel(chain, position) for chain, position in order)
            if any(axis.labels != labels for axis in matrix.axes):
                return None
            plddt = result.per_residue.values("plddt", oligomer)
            if plddt is None:
                plddt = result.overall.values("plddt", oligomer)
            if len(plddt or ()) > 1:
                return None
            import numpy as np

            values = np.array(matrix.values, dtype=float, copy=True)
            values.setflags(write=False)
            return PublishedResiduePAE(
                scope, PublishedPAEFile.read(path), tuple(tuple(key) for key in order), matrix.values, values,
            )
        if path.name.endswith("_model.cif"):
            from astrolabe.evaluators.confidence_sidecar import resolve_af3_confidence_path

            origin = path
            if af3_output_dir is not None:
                job = path.name.removesuffix("_model.cif")
                origin = af3_output_dir / job / path.name
            confidence = resolve_af3_confidence_path(origin, oligo_name=oligomer)
            if confidence is not None:
                native = confidence.with_name(
                    confidence.name.removesuffix("_confidences.json") + "_model.cif",
                )
                coordinates = PublishedPAEFile.read(path)
                return PublishedAF3PAE(
                    scope, coordinates,
                    coordinates if native.resolve() == coordinates.path else PublishedPAEFile.read(native),
                    PublishedPAEFile.read(confidence),
                )
    except (AttributeError, OSError, TypeError, ValueError):
        # Optional evidence must not prevent attaching the invocation itself.
        return None
    return None


def resolve_evaluation_scalar(
    records: tuple[EvaluationRecord, ...], oligomer: str, alias: str, metric: str,
    reference_state: str | None = None, replicate: int | None = None, reduction: str | None = None,
) -> float:
    """Read one publication in the supplied evaluation, never ambient state."""
    reference = EvaluatorMetricReference(oligomer, alias, metric, reference_state, replicate, reduction)
    if metric in SCALAR_METRICS and reference.scope != (None, None, None):
        raise EvaluatorMetricReferenceError(
            f"{reference}: {metric} is a legacy report scalar and takes no qualifiers"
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
    if metric in SCALAR_METRICS:
        values = [value for name, value in record.scalar_scores if name == metric]
        if len(values) > 1:
            raise EvaluatorMetricReferenceError(
                f"{reference}: invocation {record.invocation_id}: ambiguous scalar publications"
            )
        if values and type(values[0]) is float and math.isfinite(values[0]):
            return values[0]
        raise EvaluatorMetricReferenceError(
            f"{reference}: invocation {record.invocation_id} did not publish a finite {metric} score"
        )
    published = [row for row in record.scoped_scalars if row.name == metric]
    scoped = [row for row in published if row.matches(reference)]
    if len(scoped) == 1:
        return scoped[0].value
    if scoped:
        reason = "ambiguous scalar publications at this scope"
    elif published:
        reason = "no scalar at this scope; specify a published reference_state, replicate or reduction"
    else:
        reason = "unsupported scalar metric or unavailable observation; a finite published scalar is required"
    raise EvaluatorMetricReferenceError(f"{reference}: invocation {record.invocation_id}: {reason}")


@dataclass(frozen=True)
class CandidateGroup:
    # Ordered path snapshots within one result; no cross-group correspondence.
    candidate_paths: tuple[tuple[tuple[str, Path], ...], ...]
    invocation_ids: tuple[int | str, ...]
    alignment: str = "unknown"
    # Identifies the dispatch that created this group, never a sample.
    origin_id: int | str | None = None


def observe_evaluation_inputs(inputs: Mapping[str, CoreInput]) -> tuple[InputObservation, ...]:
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
    result: Scores,
    observations: tuple[InputObservation, ...],
    *,
    invocation_id: int | str,
    step: int,
    committed_stage: str | None,
    execution_stage: str | None,
    backend_alias: str,
    evaluator_alias: str | None = None,
    publish_hipae_pae: bool = False,
    af3_output_dir: Path | None = None,
) -> Scores:
    """Attach invocation context, including to candidates, before post-eval work.

    Candidate context refers to the invocation's canonical output path; it does
    not claim that path identifies the candidate or any particular sample.
    HiPAE consumers opt in to capturing the native PAE axis and its provenance.
    """
    paths = result.artifacts.structures or {}
    records = []
    for observation in observations:
        oligo = observation.oligomer
        source_path = paths.get(oligo)
        if not _dispatch_source(result, oligo, evaluator_alias or backend_alias, result.artifacts.origins.get(oligo)):
            source_path = None
        path = Path(source_path) if source_path is not None else None
        records.append(EvaluationRecord(
            invocation_id=invocation_id, step=step,
            committed_stage=committed_stage, execution_stage=execution_stage,
            backend_alias=backend_alias, input=observation,
            original_complex_path=path,
            evaluator_alias=evaluator_alias,
            scalar_scores=_published_scalars(result, oligo, evaluator_alias) if evaluator_alias else (),
            scoped_scalars=_published_scoped_scalars(result, oligo, evaluator_alias) if evaluator_alias else (),
            pae_publication=(
                _published_pae(result, invocation_id, oligo, path, af3_output_dir=af3_output_dir)
                if publish_hipae_pae else None
            ),
        ))
    records = tuple(records)
    candidates = tuple(result.candidate_scores or ())
    group = None
    if candidates:
        # Construct the complete snapshot and every pending assignment before
        # publishing any metadata. A malformed later candidate must not leave
        # earlier ones or the canonical result partially annotated.
        group = CandidateGroup(
            candidate_paths=tuple(
                tuple((name, Path(path)) for name, path in candidate.artifacts.structures.items())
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
            replace(
                record, pae_publication=None,
                scalar_scores=_published_scalars(candidate, record.input.oligomer, evaluator_alias) if evaluator_alias else (),
                scoped_scalars=_published_scoped_scalars(candidate, record.input.oligomer, evaluator_alias) if evaluator_alias else (),
            )
            if evaluator_alias or record.pae_publication is not None else record
            for record in records if record.input.oligomer in allowed
        )
        candidate_groups = _merge_candidate_groups((*(candidate.candidate_groups or ()), group))
        updates.append((candidate, (candidate.evaluation_records or ()) + context, candidate_groups))

    # Scores fields are ordinary attributes. Keep prior values for a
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
    for obj, _, _ in updates:
        # Direct evaluate() overrides may not pass through the base publisher.
        # Dispatch supplies the actual producer; do not replace an existing
        # Core request identity with this observational invocation ID.
        producer = evaluator_alias or backend_alias
        if all(origin.producer in {None, producer} and origin.request_id is None for origin in obj.origins.values()):
            obj.bind_producer(producer, str(invocation_id))
            continue
        for name in obj.names:
            origin = obj.origins.get(name)
            if origin is None or origin.producer is None:
                from astrolabe.evaluators.scores import ScoreOrigin

                previous = origin or ScoreOrigin()
                request_id = previous.request_id
                if request_id is None:
                    request_id = str(invocation_id)
                obj.origins[name] = replace(previous, producer=producer, request_id=request_id)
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
    merged: Scores, results: list[Scores], *, strict: bool = False
) -> Scores:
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
    confidence_raws = {}
    for result in results:
        reports.update(result.post_eval_hook_reports or {})
        for oligo, artifacts in (result.derived_structures or {}).items():
            derived.setdefault(oligo, []).extend(artifacts)
        records.extend(result.evaluation_records or ())
        for assembly in result.names:
            # A later producer owns the state; do not carry an earlier request
            # across a replacement, including one with no sample evidence.
            sample_evidence.pop(assembly, None)
            confidence_raws.pop(assembly, None)
        sample_evidence.update(getattr(result, "sample_loss_evidence", {}))
        confidence_raws.update(getattr(result, "default_confidence_raws", {}))
        order = getattr(result, "residue_order", {})
        for metric, detailed_scope in (("plddt", result.per_residue),
                                       ("pae", result.residue_pair),
                                       ("pde", result.residue_pair)):
            for scope in (result.overall, detailed_scope):
                for assembly in scope.metrics.get(metric) or {}:
                    # Keep residue order with the publication that supplied
                    # the evaluation-view metric for this assembly.
                    residue_axes.setdefault(assembly, {})[metric] = order.get(assembly)
        if result.candidate_groups:
            groups.extend(result.candidate_groups)
        elif result.candidate_scores:
            ids = tuple(dict.fromkeys(record.invocation_id for record in result.evaluation_records or ()))
            groups.append(CandidateGroup(
                candidate_paths=tuple(tuple((name, Path(path)) for name, path in
                                            candidate.artifacts.structures.items())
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
    if confidence_raws:
        merged.default_confidence_raws = confidence_raws
    return merged
