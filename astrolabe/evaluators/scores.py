"""Canonical score storage and the translation boundary for old field names.

Numerical values live in exactly one of three scopes. Coordinates live in
``artifacts``. An evaluation view is not a native sample: native confidence is
addressed by an explicit SampleKey and retains its producer's axes and units.
"""
from __future__ import annotations

from copy import copy
import dataclasses
import typing
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, ClassVar
from uuid import uuid4

import numpy as np

from astrolabe.evaluators.contract import Axis, CoordinateLabel, Metric, SampleKey
from astrolabe.score_contributions import normalize_score_contributions

SITE_AXIS_KINDS = frozenset({"residue", "token", "atom", "unmapped_position", "unmapped_protomer_position"})
CONFIDENCE_ALIASES = {
    "plddt": frozenset({"plddt", "residue_plddt", "token_plddt", "atom_plddt", "complex_plddt", "plddt_mean"}),
    "ptm": frozenset({"ptm"}), "iptm": frozenset({"iptm"}),
    "pae": frozenset({"pae", "full_pae", "token_pair_pae"}),
    "pde": frozenset({"pde", "full_pde", "token_pair_pde", "complex_pde", "gpde", "predicted_distance_error"}),
}


def confidence_scale(metric: str, unit: str) -> float:
    """Convert declared confidence units for consumers, retaining raw provenance.

    Producers that already publish fractions must declare fraction/unitless;
    magnitude is never evidence for a second conversion at this boundary.
    """
    scales = ({"fraction": 1.0, "unitless": 1.0, "percent": 0.01} if metric == "plddt" else
              {"fraction": 1.0, "unitless": 1.0} if metric in {"ptm", "iptm"} else
              {"angstrom": 1.0})
    if unit not in scales:
        raise ValueError(f"{metric}: unsupported confidence unit {unit!r}")
    return scales[unit]


@dataclass(frozen=True)
class ScoreOrigin:
    producer: str | None = None
    request_id: str | None = None
    definition: str = "evaluation view; native sample correspondence unavailable"
    # One Scores publication, not a native sample, request or residue identity.
    # Old snapshots leave this unknown rather than acquiring a fresh identity.
    publication_id: str | None = None


def same_score_publication(left: ScoreOrigin, right: ScoreOrigin) -> bool:
    if ((left.producer is not None and right.producer is not None and left.producer != right.producer)
            or (left.request_id is not None and right.request_id is not None and left.request_id != right.request_id)):
        return False
    if left.publication_id is not None and right.publication_id is not None:
        return left.publication_id == right.publication_id
    return (left.request_id is not None and left.request_id == right.request_id
            and left.producer is not None and left.producer == right.producer)


def _convert_plddt_series(values, source_unit, target_unit):
    scale = confidence_scale("plddt", source_unit) / confidence_scale("plddt", target_unit)
    return values if scale == 1 else [None if value is None else np.asarray(value) * scale for value in values]


@dataclass(frozen=True)
class ScoreObservation:
    metric: Metric
    subject: str
    subject_kind: str
    producer: str | None = None
    request_id: str | None = None
    sample: SampleKey | None = None
    definition: str = "native observation"
    artifact: ScoreArtifact | None = None


@dataclass(frozen=True)
class ScoreArtifact:
    assembly: str
    path: Path
    producer: str | None
    request_id: str
    sample: SampleKey


@dataclass
class ScoreArtifacts:
    structures: dict[str, Path] = field(default_factory=dict)
    poses: Any = None
    # Original prediction paths stay separate from mutable/derived delivery paths.
    samples: tuple[ScoreArtifact, ...] = ()
    # Original native selection, never a claim about a later derived delivery.
    selected_predictions: dict[str, tuple[str | None, str, SampleKey]] = field(default_factory=dict)
    origins: dict[str, ScoreOrigin] = field(default_factory=dict)


@dataclass
class ScoreScope:
    """Evaluation-view series and explicitly identified native observations.

    ``None`` (unsupported/unpublished field), an empty mapping, a missing subject,
    and numerical zero survive independently. Lists in metrics are *not* sample
    identities. The native records are a separate observation, not a zip with
    these possibly reduced series.
    """

    metrics: dict[str, dict[str, list[Any]] | None] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    axes: dict[str, dict[str, tuple[Axis, ...]]] = field(default_factory=dict)
    origins: dict[str, dict[str, ScoreOrigin]] = field(default_factory=dict)
    native: tuple[ScoreObservation, ...] = ()
    scope: ClassVar[str]

    def values(self, metric: str, subject: str) -> list[Any] | None:
        return (self.metrics.get(metric) or {}).get(subject)

    def publish(self, metric: str, subject: str, values: list[Any], *, unit: str,
                axes: tuple[Axis, ...] = (), origin: ScoreOrigin | None = None) -> None:
        if not isinstance(values, list):
            raise TypeError("Evaluation score series must be lists; they do not imply sample identity")
        for value in values:
            if value is not None:
                observed = Metric(metric, value, unit, axes)
                _check_scope(self.scope, observed)
        existing = self.units.get(metric)
        if existing is not None and existing != unit:
            raise ValueError(f"{metric}: conflicting units {existing!r} and {unit!r}")
        self.metrics.setdefault(metric, {})
        if self.metrics[metric] is None:
            self.metrics[metric] = {}
        self.metrics[metric][subject] = values
        self.units[metric] = unit
        self.axes.setdefault(metric, {})[subject] = axes
        if origin is not None:
            self.origins.setdefault(metric, {})[subject] = origin
        else:
            self.origins.get(metric, {}).pop(subject, None)


@dataclass
class OverallScores(ScoreScope):
    # Chain-pair summaries describe a complex/chain pair, not residue pairs.
    chain_pair_metrics: dict[str, dict[str, list[Any]]] | None = None
    contributions: Any = None
    scope: ClassVar[str] = "overall"

    def chain_observations(self, metric: str, assembly: str) -> tuple[ScoreObservation, ...]:
        values = (self.chain_pair_metrics or {}).get(assembly, {}).get(metric, ())
        origin = self.origins.get(metric, {}).get(assembly, ScoreOrigin())
        unit = self.units.get(metric, "angstrom" if metric.endswith(("pae", "pae_min", "pde", "pde_min", "gpde", "gpde_min")) else
                              "fraction" if any(token in metric for token in ("ptm", "plddt", "lis", "ipsae")) else "unknown")
        return tuple(ScoreObservation(
            Metric(metric, value, unit, tuple(Axis("chain") for _ in range(np.ndim(value)))),
            assembly, "assembly", origin.producer, origin.request_id, None,
            "chain summary; physical chain labels unavailable",
        ) for value in values)


@dataclass
class PerResidueScores(ScoreScope):
    # Legacy protomer projections lack physical occurrence/sample attribution.
    protomer_plddt: dict[str, list[Any]] | None = None
    protomer_metrics: dict[str, dict[str, list[Any]]] | None = None
    protomer_origins: dict[str, ScoreOrigin] = field(default_factory=dict)
    protomer_metric_origins: dict[str, dict[str, ScoreOrigin]] = field(default_factory=dict)
    scope: ClassVar[str] = "per_residue"

    def protomer_observations(self, metric: str, protomer: str, *, named: bool = False) -> tuple[ScoreObservation, ...]:
        values = ((self.protomer_metrics or {}).get(protomer, {}).get(metric, ()) if named else
                  (self.protomer_plddt or {}).get(protomer, ()) if metric == "plddt" else ())
        origin = (self.protomer_metric_origins.get(protomer, {}).get(metric, ScoreOrigin()) if named else
                  self.protomer_origins.get(protomer, ScoreOrigin()))
        return tuple(ScoreObservation(
            Metric(metric, value, self.units.get(metric, "fraction" if metric == "plddt" else "unknown"), (Axis("unmapped_protomer_position"),)),
            protomer, "protomer", origin.producer, origin.request_id, None,
            "protomer projection; assembly, physical occurrence and native sample unavailable",
        ) for value in values)


@dataclass
class ResiduePairScores(ScoreScope):
    scope: ClassVar[str] = "residue_pair"


def _check_scope(scope: str, metric: Metric) -> None:
    rank = len(metric.axes)
    site_axes = sum(axis.kind in SITE_AXIS_KINDS for axis in metric.axes)
    # Distribution bins/other explicitly named auxiliary axes do not become
    # residue axes. RhoFold's distance_bin × residue × residue stays a pair
    # distribution with all three native axes, rather than losing its bins.
    if ((scope == "per_residue" and site_axes != 1)
            or (scope == "residue_pair" and site_axes != 2)
            or (scope == "overall" and site_axes != 0)):
        raise ValueError(f"{metric.name}: axes {metric.axes!r} do not belong in {scope}")
    expected = {"ptm": "overall", "iptm": "overall"}
    if metric.name in expected and expected[metric.name] != scope:
        raise ValueError(f"{metric.name} belongs in {expected[metric.name]}, not {scope}")
    if metric.name in expected and rank:
        raise ValueError(f"{metric.name}: use a separately named chain metric for chain-level values")
    if metric.name in CONFIDENCE_ALIASES["plddt"] and scope == "residue_pair":
        raise ValueError("pLDDT cannot be a residue-pair score")
    pair_confidence = metric.name in CONFIDENCE_ALIASES["pae"] | CONFIDENCE_ALIASES["pde"]
    if pair_confidence and scope == "per_residue":
        raise ValueError(f"{metric.name}: a matrix belongs to residue_pair; its scalar summary belongs to overall")
    if pair_confidence and scope == "residue_pair" and rank != 2:
        raise ValueError(f"{metric.name}: confidence matrices need exactly two site axes")
    if metric.name in CONFIDENCE_ALIASES["plddt"] and scope == "per_residue" and rank != 1:
        raise ValueError("pLDDT needs exactly one site axis")
    if scope != "overall" and any(axis.kind == "chain" for axis in metric.axes):
        raise ValueError(f"{metric.name}: chain summaries belong to overall, not {scope}")


@dataclass(frozen=True)
class ConfidenceResult:
    metric: str
    subject: str
    scope: str
    status: str
    observations: tuple[ScoreObservation, ...]

    def require(self) -> tuple[ScoreObservation, ...]:
        if self.status != "present":
            raise ValueError(f"{self.metric} for {self.subject!r}: {self.status} confidence in {self.scope}")
        return self.observations


class Confidence:
    """Common confidence access, with explicit evaluation/native-sample views."""

    names = frozenset({"plddt", "ptm", "iptm", "pae", "pde"})
    native_names = CONFIDENCE_ALIASES

    def __init__(self, scores: Scores):
        self.scores = scores

    def read(self, metric: str, subject: str, *, sample: SampleKey | None = None,
             scope: str | None = None, producer: str | None = None,
             request_id: str | None = None) -> ConfidenceResult:
        if metric not in self.names:
            raise ValueError(f"Unknown unified confidence metric {metric!r}")
        scopes = self.scores.scopes
        if scope is not None and scope not in scopes:
            raise ValueError(f"Unknown score scope {scope!r}")
        candidates = (scopes[scope],) if scope else tuple(scopes.values())
        found = []
        for owner in candidates:
            records = self.scores.observations(
                owner.scope, metric, subject, sample=sample,
                producer=producer, request_id=request_id,
            )
            if records:
                found.append((owner.scope, records))
        if len(found) > 1:
            preferred = "per_residue" if metric == "plddt" else "residue_pair"
            # Prefer the resolved observations to a model-level summary, while
            # keeping the latter independently addressable by scope='overall'.
            found = [item for item in found if item[0] == preferred]
            if len(found) != 1:
                raise ValueError(f"{metric} for {subject!r}: choose an explicit score scope")
        if not found:
            expected = scope or {"plddt": "per_residue", "ptm": "overall", "iptm": "overall",
                                 "pae": "residue_pair", "pde": "residue_pair"}[metric]
            status = self.scores.availability.get((metric, subject), "missing")
            return ConfidenceResult(metric, subject, expected, status, ())
        actual_scope, records = found[0]
        contexts = {(record.producer, record.request_id) for record in records}
        if sample is not None and len(contexts) > 1:
            raise ValueError(f"{metric}/{subject}/{sample}: choose an explicit producer and request_id")
        present = sum(record.metric.values is not None for record in records)
        complete = sum(record.metric.values is not None and np.asarray(record.metric.values).size > 0
                       and bool(np.all(np.isfinite(record.metric.values))) for record in records)
        status = "present" if complete == len(records) else "partial" if present else "missing"
        return ConfidenceResult(metric, subject, actual_scope, status, records)

    def values(self, metric: str, subject: str, *, scope: str | None = None) -> list[Any]:
        """Require the evaluation view; never substitute a native sample."""
        values = []
        for record in self.read(metric, subject, scope=scope).require():
            values.append(np.asarray(record.metric.values) * confidence_scale(metric, record.metric.unit))
        return values

    def mean(self, metric: str, subject: str) -> float:
        values = self.values(metric, subject)
        if not values or any(np.asarray(value).size == 0 for value in values):
            raise ValueError(f"{metric} for {subject!r}: empty confidence values")
        return float(np.mean([np.mean(value) for value in values]))


# Fixed historical wire layout. This is not the canonical storage schema.
LEGACY_SCORE_FIELDS = (
    "names", "plddt", "complex_paths", "per_proto_scores", "per_proto_score_terms",
    "ptm", "pae", "pde", "iptm", "chain_pair_scores", "complex_poses", "score_contributions",
    "candidate_scores", "post_eval_hook_reports", "derived_structures", "evaluation_records", "candidate_groups",
)
LEGACY_NUMERICAL_FIELDS = frozenset(LEGACY_SCORE_FIELDS[:12])


@dataclass(init=False, eq=False)
class Scores:
    names: list[str]
    overall: OverallScores
    per_residue: PerResidueScores
    residue_pair: ResiduePairScores
    artifacts: ScoreArtifacts
    origins: dict[str, ScoreOrigin]
    availability: dict[tuple[str, str], str]
    candidate_scores: list[Scores] | None = field(default=None, repr=False)
    post_eval_hook_reports: Any = field(default=None, repr=False)
    derived_structures: Any = field(default=None, repr=False)
    evaluation_records: Any = field(default=None, repr=False)
    candidate_groups: Any = field(default=None, repr=False)

    def __init__(self, names, plddt=None, complex_paths=None, per_proto_scores=None,
                 per_proto_score_terms=None, ptm=None, pae=None, pde=None, iptm=None,
                 chain_pair_scores=None, complex_poses=None, score_contributions=None,
                 *, overall=None, per_residue=None, residue_pair=None, artifacts=None,
                 origins=None, availability=None, producer=None, candidate_scores=None,
                 post_eval_hook_reports=None, derived_structures=None,
                 evaluation_records=None, candidate_groups=None, _normalized=False):
        self.names = list(names)
        self.overall = overall if overall is not None else OverallScores()
        self.per_residue = per_residue if per_residue is not None else PerResidueScores()
        self.residue_pair = residue_pair if residue_pair is not None else ResiduePairScores()
        self.artifacts = artifacts if artifacts is not None else ScoreArtifacts()
        if isinstance(self.artifacts, ScoreArtifacts) and not hasattr(self.artifacts, "origins"):
            self.artifacts = copy(self.artifacts)
            self.artifacts.origins = {}
        publication_id = uuid4().hex if origins is None and not _normalized else None
        self.origins = (dict(origins) if origins is not None else
                        {name: ScoreOrigin(publication_id=publication_id) for name in self.names})
        self.availability = dict(availability or {})
        if score_contributions is not None or overall is None:
            self.score_contributions = score_contributions
        self.candidate_scores = candidate_scores
        self.post_eval_hook_reports = post_eval_hook_reports
        self.derived_structures = derived_structures
        self.evaluation_records = evaluation_records
        self.candidate_groups = candidate_groups
        canonical = any(value is not None for value in (overall, per_residue, residue_pair, artifacts))
        legacy = (plddt, complex_paths, per_proto_scores, per_proto_score_terms, ptm, pae, pde,
                  iptm, chain_pair_scores, complex_poses)
        if canonical and any(value is not None for value in legacy):
            raise ValueError("Do not mix scoped Scores construction with legacy field arguments")
        if not canonical:
            self.plddt = plddt or {}
            self.complex_paths = complex_paths or {}
            self.per_proto_scores = per_proto_scores
            self.per_proto_score_terms = per_proto_score_terms
            self.ptm, self.iptm, self.pae, self.pde = ptm, iptm, pae, pde
            self.chain_pair_scores = chain_pair_scores
            self.complex_poses = complex_poses
            if not _normalized:
                self._normalize_legacy()
        if publication_id is not None:
            for assembly in self.artifacts.structures:
                self.artifacts.origins.setdefault(assembly, self.origins.get(assembly, ScoreOrigin()))
        self.validate()
        if producer:
            self.bind_producer(producer)

    def metric_origin(self, scope: str, metric: str, subject: str) -> ScoreOrigin:
        return self.scopes[scope].origins.get(metric, {}).get(subject, self.origins.get(subject, ScoreOrigin()))

    def protomer_origin(self, metric: str, protomer: str, assembly: str, *, named: bool = False) -> ScoreOrigin:
        origins = (self.per_residue.protomer_metric_origins.get(protomer, {}) if named else
                   self.per_residue.protomer_origins)
        return origins.get(metric if named else protomer, self.origins.get(assembly, ScoreOrigin()))

    @property
    def scopes(self) -> dict[str, ScoreScope]:
        return {"overall": self.overall, "per_residue": self.per_residue, "residue_pair": self.residue_pair}

    @property
    def confidence(self) -> Confidence:
        return Confidence(self)

    def validate(self) -> None:
        if (not isinstance(self.overall, OverallScores)
                or not isinstance(self.per_residue, PerResidueScores)
                or not isinstance(self.residue_pair, ResiduePairScores)
                or not isinstance(self.artifacts, ScoreArtifacts)):
            raise TypeError("Scores requires the three typed scopes and ScoreArtifacts")
        for owner in self.scopes.values():
            for metric, mapping in owner.metrics.items():
                for subject in mapping or {}:
                    for record in self.observations(owner.scope, metric, subject):
                        if record.metric.values is not None:
                            _check_scope(owner.scope, record.metric)
            for record in owner.native:
                _check_scope(owner.scope, record.metric)
        for assembly, metrics in (self.overall.chain_pair_metrics or {}).items():
            for metric in metrics:
                for record in self.overall.chain_observations(metric, assembly):
                    _check_scope("overall", record.metric)
        for proto in self.per_residue.protomer_plddt or {}:
            for record in self.per_residue.protomer_observations("plddt", proto):
                _check_scope("per_residue", record.metric)
        for proto, metrics in (self.per_residue.protomer_metrics or {}).items():
            for metric in metrics:
                for record in self.per_residue.protomer_observations(metric, proto, named=True):
                    _check_scope("per_residue", record.metric)
        for (metric, subject), status in self.availability.items():
            if metric not in Confidence.names or subject not in self.names or status not in {"missing", "unsupported", "partial"}:
                raise ValueError(f"Invalid confidence availability {metric}/{subject}: {status}")

    def observations(self, scope: str, metric: str, subject: str, *, sample=None,
                     producer=None, request_id=None) -> tuple[ScoreObservation, ...]:
        owner = self.scopes[scope]
        if sample is not None:
            records = tuple(record for record in owner.native
                            if record.metric.name in Confidence.native_names.get(metric, {metric})
                            and record.subject == subject and record.sample == sample
                            and (producer is None or record.producer == producer)
                            and (request_id is None or record.request_id == request_id))
            for record in records:
                Metric(record.metric.name, record.metric.values, record.metric.unit, record.metric.axes)
                _check_scope(scope, record.metric)
            return records
        origin = owner.origins.get(metric, {}).get(subject, self.origins.get(subject, ScoreOrigin()))
        if ((producer is not None and origin.producer != producer)
                or (request_id is not None and origin.request_id != request_id)):
            return ()
        values = owner.values(metric, subject)
        if values is None:
            return ()
        records = []
        for value in values:
            rank = np.ndim(value) if value is not None else 0
            axes = owner.axes.get(metric, {}).get(subject)
            if axes is None:
                order = (getattr(self, "residue_order", None) or {}).get(subject)
                if order is not None and scope in {"per_residue", "residue_pair"}:
                    axes = (Axis("residue", tuple(CoordinateLabel(chain, position) for chain, position in order)),) * rank
                else:
                    kind = "summary_component" if scope == "overall" else "unmapped_position"
                    axes = tuple(Axis(kind) for _ in range(rank))
            unit = owner.units.get(metric, "angstrom" if metric in {"pae", "pde"} else
                                   "fraction" if metric == "plddt" else
                                   "unitless" if metric in {"ptm", "iptm"} else "unknown")
            observed = Metric(metric, value, unit, axes)
            if value is not None:
                _check_scope(scope, observed)
            records.append(ScoreObservation(observed, subject, "assembly",
                                            origin.producer, origin.request_id, None, origin.definition))
        return tuple(records)

    def bind_producer(self, producer: str, request_id: str | None = None) -> None:
        def retain_declared(previous, context):
            if previous is None:
                return context
            if previous.producer not in {None, producer}:
                return previous
            if previous.request_id is not None and previous.request_id != context.request_id:
                return previous
            return dataclasses.replace(previous, producer=producer,
                                       request_id=previous.request_id or context.request_id)

        for name in self.names:
            previous = self.origins.get(name)
            origin = ScoreOrigin(producer, request_id)
            if previous is not None and previous.producer not in {None, producer}:
                raise ValueError(f"{name}: cannot overwrite score producer {previous.producer!r}")
            if previous is not None and previous.request_id is not None:
                if request_id is not None and previous.request_id != request_id:
                    raise ValueError(f"{name}: cannot overwrite score request identity")
                origin = dataclasses.replace(previous, producer=producer)
            elif previous is not None:
                origin = dataclasses.replace(previous, producer=producer, request_id=request_id)
            self.origins[name] = origin
            # Binding an evaluation view does not attest coordinate provenance.
            # In particular, old snapshots must retain missing/unknown artifact
            # origins; a later invocation cannot make their sidecars current.
            for owner in self.scopes.values():
                for metric, mapping in owner.metrics.items():
                    if mapping is not None and name in mapping:
                        mapping_origins = owner.origins.setdefault(metric, {})
                        mapping_origins[name] = retain_declared(mapping_origins.get(name), origin)
            for metric in (self.overall.chain_pair_metrics or {}).get(name, {}):
                mapping_origins = self.overall.origins.setdefault(metric, {})
                mapping_origins[name] = retain_declared(mapping_origins.get(name), origin)
        requests = {context.request_id for context in self.origins.values()}
        publications = {context.publication_id for context in self.origins.values()}
        origin = ScoreOrigin(producer, request_id if request_id is not None else
                             next(iter(requests)) if len(requests) == 1 else None,
                             publication_id=next(iter(publications)) if len(publications) == 1 else None)
        for proto in self.per_residue.protomer_plddt or {}:
            self.per_residue.protomer_origins[proto] = retain_declared(self.per_residue.protomer_origins.get(proto), origin)
        for proto, metrics in (self.per_residue.protomer_metrics or {}).items():
            for metric in metrics:
                mapping_origins = self.per_residue.protomer_metric_origins.setdefault(proto, {})
                mapping_origins[metric] = retain_declared(mapping_origins.get(metric), origin)

    def bind_predictions(self, predictions, *, producer: str | None, request_id: str) -> None:
        pending = {scope: [] for scope in self.scopes}
        artifacts = []
        selections = {}
        for prediction in predictions:
            if prediction.selected is not None:
                selections[prediction.state] = (producer, request_id, prediction.selected)
            for sample in prediction.samples:
                artifact = None
                if sample.structure is not None:
                    artifact = ScoreArtifact(prediction.state, Path(sample.structure), producer, request_id, sample.key)
                    artifacts.append(artifact)
                for metric in sample.metrics:
                    site_axes = sum(axis.kind in SITE_AXIS_KINDS for axis in metric.axes)
                    scope = ("overall" if site_axes == 0 else "per_residue" if site_axes == 1 else "residue_pair")
                    _check_scope(scope, metric)
                    pending[scope].append(ScoreObservation(metric, prediction.state, "assembly", producer,
                                                           request_id, sample.key, artifact=artifact))
        for scope, records in pending.items():
            self.scopes[scope].native = tuple(records)
        self.artifacts.samples = tuple(artifacts)
        self.artifacts.selected_predictions = selections

    def legacy_fields(self) -> dict[str, Any]:
        """Translate to the historical wire schema; never owns score state."""
        return {name: getattr(self, name) for name in LEGACY_SCORE_FIELDS}

    def clone(self) -> Scores:
        """Copy storage containers, preserving the existing shallow array sharing."""
        scopes = {name: dataclasses.replace(owner, metrics={metric: None if mapping is None else
                                                          {subject: list(values) for subject, values in mapping.items()}
                                                          for metric, mapping in owner.metrics.items()},
                                            units=dict(owner.units), axes={metric: dict(mapping) for metric, mapping in owner.axes.items()},
                                            origins={metric: dict(mapping) for metric, mapping in owner.origins.items()})
                  for name, owner in self.scopes.items()}
        result = dataclasses.replace(self, **scopes, artifacts=copy(self.artifacts))
        result.artifacts.structures = dict(self.artifacts.structures)
        result.artifacts.selected_predictions = dict(self.artifacts.selected_predictions)
        result.artifacts.origins = dict(self.artifacts.origins)
        result.per_residue.protomer_origins = dict(self.per_residue.protomer_origins)
        result.per_residue.protomer_metric_origins = {proto: dict(mapping) for proto, mapping in self.per_residue.protomer_metric_origins.items()}
        declared = {member.name for member in fields(self)}
        for name, value in vars(self).items():
            if name not in declared:
                setattr(result, name, value)
        return result

    def __copy__(self):
        # Core replay uses copy.copy before rebinding coordinates/evidence.
        # Its scope containers must not retarget the original CoreEvaluation.
        return self.clone()

    def __setstate__(self, state):
        """Translate old pickle state once; new pickles contain canonical fields."""
        if not isinstance(state, dict):
            raise TypeError("Score pickle state must be a mapping")
        declared = {member.name for member in fields(Scores)}
        if "overall" in state:
            restored = Scores(**{name: value for name, value in state.items() if name in declared})
            known = declared
        else:
            restored = Scores(**{name: value for name, value in state.items() if name in LEGACY_SCORE_FIELDS}, _normalized=True)
            known = set(LEGACY_SCORE_FIELDS)
        self.__dict__.update(vars(restored))
        self.__dict__.update({name: value for name, value in state.items() if name not in known})
        self.validate()

    def filter_by_oligomer(self, oligomers: list[str]) -> Scores:
        from astrolabe.evaluators.evidence import filter_candidate_groups
        from astrolabe.score_contributions import filter_score_contributions

        allowed = set(oligomers)
        result = self.clone()
        result.names = [name for name in self.names if name in allowed]
        protomers = set("".join(result.names))
        for owner in result.scopes.values():
            owner.metrics = {metric: None if mapping is None else
                             {name: values for name, values in mapping.items() if name in allowed}
                             for metric, mapping in owner.metrics.items()}
            owner.axes = {metric: {name: axes for name, axes in mapping.items() if name in allowed}
                          for metric, mapping in owner.axes.items()}
            owner.origins = {metric: {name: origin for name, origin in mapping.items()
                                     if name in allowed or name in {"protomer:" + proto for proto in protomers}}
                             for metric, mapping in owner.origins.items()}
            owner.native = tuple(record for record in owner.native if record.subject in allowed)
        if result.overall.chain_pair_metrics is not None:
            result.overall.chain_pair_metrics = {name: value for name, value in self.overall.chain_pair_metrics.items() if name in allowed}
        for field_name in ("protomer_plddt", "protomer_metrics"):
            mapping = getattr(self.per_residue, field_name)
            if mapping is not None:
                setattr(result.per_residue, field_name, {name: value for name, value in mapping.items() if name in protomers})
        result.per_residue.protomer_origins = {name: value for name, value in self.per_residue.protomer_origins.items() if name in protomers}
        result.per_residue.protomer_metric_origins = {name: value for name, value in self.per_residue.protomer_metric_origins.items() if name in protomers}
        result.artifacts.structures = {name: path for name, path in self.artifacts.structures.items() if name in allowed}
        result.artifacts.origins = {name: origin for name, origin in self.artifacts.origins.items() if name in allowed}
        result.artifacts.samples = tuple(item for item in self.artifacts.samples if item.assembly in allowed)
        result.artifacts.selected_predictions = {name: value for name, value in self.artifacts.selected_predictions.items() if name in allowed}
        poses = self.artifacts.poses
        if poses is not None:
            if hasattr(poses, "poses"):
                result.artifacts.poses = dataclasses.replace(poses, poses={name: pose for name, pose in poses.poses.items() if name in allowed})
            elif isinstance(poses, dict):
                result.artifacts.poses = {name: pose for name, pose in poses.items() if name in allowed}
        result.origins = {name: origin for name, origin in self.origins.items() if name in allowed}
        result.availability = {key: status for key, status in self.availability.items() if key[1] in allowed}
        result.score_contributions = filter_score_contributions(
            self.score_contributions, allowed_oligos=allowed, allowed_protomers=protomers,
        ) if self.score_contributions is not None else None
        if self.candidate_scores is not None:
            result.candidate_scores = [item.filter_by_oligomer(result.names) for item in self.candidate_scores]
        for name in ("post_eval_hook_reports", "derived_structures", "residue_order", "sample_loss_evidence",
                     "scoped_scalar_publications", "default_confidence_raws"):
            mapping = getattr(self, name, None)
            if mapping is not None:
                setattr(result, name, {name: value for name, value in mapping.items() if name in allowed})
        if self.evaluation_records is not None:
            result.evaluation_records = tuple(record for record in self.evaluation_records if record.input.oligomer in allowed)
        if self.candidate_groups is not None:
            result.candidate_groups = filter_candidate_groups(self.candidate_groups, allowed)
        return result

    @classmethod
    def merge(cls, results: list[Scores]) -> Scores:
        """Replace each (assembly, metric) evaluation view as one publication.

        All scopes in the later item replace all scopes from earlier items for
        that key. A summary and detailed view from the same publication may
        coexist. Native observations retain their explicit historical identities.
        """
        from astrolabe.evaluators.evidence import merge_evidence_metadata

        if not results:
            raise ValueError("Cannot merge empty evaluation results")
        if len(results) == 1:
            return results[0]
        result = cls(names=[])
        protomer_plddt, protomer_metrics, chain_pairs = {}, {}, {}
        protomer_units, protomer_metric_units = {}, {}
        contributions = []
        poses = {}
        for item in results:
            result.names.extend(name for name in item.names if name not in result.names)
            published = {(metric, subject) for owner in item.scopes.values()
                         for metric, mapping in owner.metrics.items() for subject in mapping or {}}
            # Availability is also a publication: unsupported/missing must not
            # revive a previously computed value from another scope/producer.
            for metric, subject in published | item.availability.keys():
                for target in result.scopes.values():
                    mapping = target.metrics.get(metric)
                    if mapping is not None:
                        mapping.pop(subject, None)
                    target.axes.get(metric, {}).pop(subject, None)
                    target.origins.get(metric, {}).pop(subject, None)
                    if not mapping:
                        target.units.pop(metric, None)
                result.availability.pop((metric, subject), None)
            for scope, owner in item.scopes.items():
                target = result.scopes[scope]
                for metric, mapping in owner.origins.items():
                    target.origins.setdefault(metric, {}).update(mapping)
                for metric, mapping in owner.metrics.items():
                    if mapping is None:
                        target.metrics.setdefault(metric, None)
                    else:
                        if target.metrics.get(metric) is None:
                            target.metrics[metric] = {}
                        target.metrics[metric].update(mapping)
                        for subject in mapping:
                            # Freeze this publication's effective axes before
                            # evidence metadata from other results is merged.
                            records = item.observations(scope, metric, subject)
                            observed = next((record.metric for record in records if record.metric.values is not None),
                                            records[0].metric if records else None)
                            if observed is not None:
                                target.axes.setdefault(metric, {})[subject] = observed.axes
                            target.origins.setdefault(metric, {})[subject] = owner.origins.get(metric, {}).get(
                                subject, item.origins.get(subject, ScoreOrigin()),
                            )
                for metric, unit in owner.units.items():
                    if metric in target.units and target.units[metric] != unit:
                        raise ValueError(f"{metric}: cannot merge different units")
                    target.units[metric] = unit
                for metric, mapping in owner.axes.items():
                    target.axes.setdefault(metric, {}).update(mapping)
                target.native += owner.native
            for proto, values in (item.per_residue.protomer_plddt or {}).items():
                if proto not in protomer_plddt:
                    protomer_plddt[proto] = values
                    assembly = next((name for name in item.names if proto in name), "")
                    result.per_residue.protomer_origins[proto] = item.protomer_origin("plddt", proto, assembly)
                    protomer_units[proto] = item.per_residue.units.get("plddt", "fraction")
            for proto, metrics in (item.per_residue.protomer_metrics or {}).items():
                protomer_metrics.setdefault(proto, {}).update(metrics)
                for metric in metrics:
                    assembly = next((name for name in item.names if proto in name), "")
                    result.per_residue.protomer_metric_origins.setdefault(proto, {})[metric] = item.protomer_origin(metric, proto, assembly, named=True)
                    if metric == "plddt":
                        protomer_metric_units[proto] = item.per_residue.units.get(metric, "fraction")
            chain_pairs.update(item.overall.chain_pair_metrics or {})
            contributions.extend(normalize_score_contributions(item.score_contributions))
            result.artifacts.structures.update(item.artifacts.structures)
            for assembly in item.artifacts.structures:
                result.artifacts.origins[assembly] = item.artifacts.origins.get(assembly, ScoreOrigin())
            result.artifacts.samples += item.artifacts.samples
            result.artifacts.selected_predictions.update(item.artifacts.selected_predictions)
            item_poses = item.artifacts.poses
            if item_poses is not None:
                poses.update(item_poses.poses if hasattr(item_poses, "poses") else item_poses)
            result.origins.update(item.origins)
            result.availability.update(item.availability)
        # Retained projections can outlive their assembly summary. Convert from
        # each source's declared unit to the destination scope's effective unit.
        unit = result.per_residue.units.get("plddt", "fraction")
        if protomer_plddt or protomer_metric_units:
            result.per_residue.units["plddt"] = unit
        result.per_residue.protomer_plddt = {
            proto: _convert_plddt_series(values, protomer_units[proto], unit)
            for proto, values in protomer_plddt.items()
        } or None
        for proto, source_unit in protomer_metric_units.items():
            protomer_metrics[proto] = dict(protomer_metrics[proto])
            protomer_metrics[proto]["plddt"] = _convert_plddt_series(protomer_metrics[proto]["plddt"], source_unit, unit)
        result.per_residue.protomer_metrics = protomer_metrics or None
        result.overall.chain_pair_metrics = chain_pairs or None
        result.score_contributions = contributions or None
        if poses:
            from astrolabe.evaluators.utils import ComplexPoses

            result.artifacts.poses = ComplexPoses(poses)
        result.validate()
        return merge_evidence_metadata(result, results)

    @classmethod
    def score_field_names(cls) -> set[str]:
        """Deprecated field-merge vocabulary; canonical merges use scoped owners."""
        return set(LEGACY_NUMERICAL_FIELDS)

    def __getitem__(self, item):
        return getattr(self, item)

    def to_evidence(self, system, candidate, data, **provenance):
        from astrolabe.design.legacy import scores_to_evidence

        return scores_to_evidence(self, system, candidate, data, **provenance)

    @property
    def complex_paths(self):
        return self.artifacts.structures

    @complex_paths.setter
    def complex_paths(self, value):
        self.artifacts.structures = value
        self.artifacts.origins = {name: self.origins.get(name, ScoreOrigin()) for name in value or {}}

    @property
    def complex_poses(self):
        return self.artifacts.poses

    @complex_poses.setter
    def complex_poses(self, value):
        self.artifacts.poses = value

    @property
    def per_proto_scores(self):
        return self.per_residue.protomer_plddt

    @per_proto_scores.setter
    def per_proto_scores(self, value):
        self.per_residue.protomer_plddt = value

    @property
    def per_proto_score_terms(self):
        return self.per_residue.protomer_metrics

    @per_proto_score_terms.setter
    def per_proto_score_terms(self, value):
        self.per_residue.protomer_metrics = value

    @property
    def chain_pair_scores(self):
        return self.overall.chain_pair_metrics

    @chain_pair_scores.setter
    def chain_pair_scores(self, value):
        self.overall.chain_pair_metrics = value

    @property
    def score_contributions(self):
        return self.overall.contributions

    @score_contributions.setter
    def score_contributions(self, value):
        self.overall.contributions = value


    @staticmethod
    def _wrap_dict_values_in_list(
        data: dict[str, typing.Any] | None,
    ) -> dict[str, list[typing.Any]] | None:
        if data is None:
            return None
        return {k: (v if isinstance(v, list) else [v]) for k, v in data.items()}

    @staticmethod
    def _wrap_nested_dict_values_in_list(
        data: dict[str, dict[str, typing.Any]] | dict[str, typing.Any] | None,
        *,
        list_metric_key: str,
    ) -> dict[str, dict[str, list[typing.Any]]] | None:
        if data is None:
            return None
        out: dict[str, dict[str, list[typing.Any]]] = {}
        for outer_key, outer_val in data.items():
            if outer_val is None:
                continue
            if isinstance(outer_val, dict):
                out[outer_key] = {
                    k: (v if isinstance(v, list) else [v])
                    for k, v in outer_val.items()
                }
                continue
            if isinstance(outer_val, list):
                out[outer_key] = {list_metric_key: outer_val}
                continue
            out[outer_key] = {list_metric_key: [outer_val]}
        return out

    @staticmethod
    def _maybe_scale_unit_interval_list(
        values: list[typing.Any],
        *,
        scale_factor: float = 100.0,
        max_unscaled_threshold: float = 2.0,
    ) -> list[typing.Any]:
        """Best-effort normalize [0,100]-style scores to [0,1].

        Many backends report pLDDT as either [0,1] or [0,100]. Downstream losses
        assume [0,1], so we normalise values that look like percentages.
        """
        if not values:
            return values

        scaled: list[typing.Any] = []
        for v in values:
            if v is None:
                scaled.append(v)
                continue

            try:
                if isinstance(v, np.ndarray):
                    max_val = float(np.nanmax(v))
                else:
                    max_val = float(np.nanmax(np.asarray(v, dtype=float)))
            except Exception:
                scaled.append(v)
                continue

            if max_val <= max_unscaled_threshold:
                scaled.append(v)
                continue

            if isinstance(v, np.ndarray):
                scaled.append(np.asarray(v, dtype=float) / float(scale_factor))
            elif isinstance(v, (int, float, np.number)):
                scaled.append(float(v) / float(scale_factor))
            else:
                scaled.append(np.asarray(v, dtype=float) / float(scale_factor))
        return scaled

    def _normalize_legacy(self) -> None:
        # Normalise common fields so downstream code can treat them as list-valued.
        self.plddt = typing.cast(
            dict[str, list[np.ndarray] | list[float]],
            self._wrap_dict_values_in_list(self.plddt),
        )
        self.plddt = typing.cast(
            dict[str, list[np.ndarray] | list[float]],
            {
                k: self._maybe_scale_unit_interval_list(v)
                for k, v in (self.plddt or {}).items()
            },
        )
        self.ptm = typing.cast(
            dict[str, list[float]] | None,
            self._wrap_dict_values_in_list(self.ptm),
        )
        self.iptm = typing.cast(
            dict[str, list[float]] | None,
            self._wrap_dict_values_in_list(self.iptm),
        )
        self.pae = typing.cast(
            dict[str, list[np.ndarray]] | None,
            self._wrap_dict_values_in_list(self.pae),
        )
        self.pde = typing.cast(
            dict[str, list[np.ndarray]] | None,
            self._wrap_dict_values_in_list(self.pde),
        )
        self.per_proto_scores = typing.cast(
            dict[str, list[np.ndarray]] | None,
            self._wrap_dict_values_in_list(self.per_proto_scores),
        )
        if self.per_proto_scores is not None:
            self.per_proto_scores = typing.cast(
                dict[str, list[np.ndarray]],
                {
                    k: self._maybe_scale_unit_interval_list(v)
                    for k, v in (self.per_proto_scores or {}).items()
                },
            )
        self.per_proto_score_terms = typing.cast(
            dict[str, dict[str, list[np.ndarray]]] | None,
            self._wrap_nested_dict_values_in_list(
                self.per_proto_score_terms,
                list_metric_key="score",
            ),
        )
        if self.per_proto_score_terms is not None:
            normalized_terms: dict[str, dict[str, list[np.ndarray]]] = {}
            for proto, metric_map in self.per_proto_score_terms.items():
                normalized_terms[proto] = {}
                for metric_name, values in metric_map.items():
                    if str(metric_name) == "plddt":
                        values = self._maybe_scale_unit_interval_list(values)
                    normalized_terms[proto][metric_name] = values
            self.per_proto_score_terms = normalized_terms
        self.chain_pair_scores = typing.cast(
            dict[str, dict[str, list[np.ndarray]]] | None,
            self._wrap_nested_dict_values_in_list(
                self.chain_pair_scores,
                list_metric_key="chain_pair_iptm",
            ),
        )
        if self.score_contributions is not None:
            self.score_contributions = normalize_score_contributions(
                self.score_contributions
            )



def _metric_property(scope: str, metric: str):
    def read(scores):
        return scores.scopes[scope].metrics.get(metric)

    def write(scores, value):
        owner = scores.scopes[scope]
        owner.metrics[metric] = value
        owner.axes.pop(metric, None)
        owner.origins.pop(metric, None)
        if value:
            owner.units[metric] = "fraction"
        else:
            owner.units.pop(metric, None)

    return property(read, write)


def _ranked_metric_property(metric: str, detailed_scope: str, rank: int):
    def read(scores):
        summary = scores.overall.metrics.get(metric)
        detailed = scores.scopes[detailed_scope].metrics.get(metric)
        return None if summary is None and detailed is None else {**(summary or {}), **(detailed or {})}

    def write(scores, mapping):
        summary, detailed = (None, None) if mapping is None else ({}, {})
        for subject, values in (mapping or {}).items():
            values = values if isinstance(values, list) else [values]
            ranks = {np.ndim(value) for value in values if value is not None}
            allowed_ranks = {0, rank, 1} if metric in {"pae", "pde"} else {0, rank}
            if len(ranks) > 1 or ranks - allowed_ranks:
                raise ValueError(f"{metric}[{subject}]: mixed or invalid score ranks {ranks}")
            (detailed if ranks == {rank} else summary)[subject] = values
        # A legacy replacement declares no canonical axis or unit metadata.
        # Do not attach the previous publication's labels/percent unit to it.
        for owner in (scores.overall, scores.scopes[detailed_scope]):
            if metric == "plddt" and owner is scores.per_residue:
                source_unit = owner.units.get(metric, "fraction")
                if owner.protomer_plddt is not None:
                    owner.protomer_plddt = {proto: _convert_plddt_series(values, source_unit, "fraction")
                                           for proto, values in owner.protomer_plddt.items()}
                if owner.protomer_metrics is not None:
                    owner.protomer_metrics = {
                        proto: {name: _convert_plddt_series(values, source_unit, "fraction") if name == "plddt" else values
                                for name, values in metrics.items()}
                        for proto, metrics in owner.protomer_metrics.items()
                    }
            owner.axes.pop(metric, None)
            owner.origins.pop(metric, None)
            if mapping:
                owner.units[metric] = "fraction" if metric == "plddt" else "angstrom"
            else:
                owner.units.pop(metric, None)
        scores.overall.metrics[metric] = summary
        scores.scopes[detailed_scope].metrics[metric] = detailed

    return property(read, write)


for _name, _scope in (("ptm", "overall"), ("iptm", "overall")):
    setattr(Scores, _name, _metric_property(_scope, _name))
for _name, _scope, _rank in (("plddt", "per_residue", 1), ("pae", "residue_pair", 2), ("pde", "residue_pair", 2)):
    setattr(Scores, _name, _ranked_metric_property(_name, _scope, _rank))
