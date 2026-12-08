"""Opt-in AF3 Core prediction with frozen per-sample confidence in Runtime Raw."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from astrolabe.core.folding_input import ProteinChain
from astrolabe.evaluators.contract import (
    Axis, ConditionReceipt, CoordinateLabel, CoreEvaluation, EvaluationRequest,
    SampleKey, SamplePrediction, StatePrediction,
)
from astrolabe.selectors.spec import SelectorSpec, resolve_selector_spec

from .native_core_prediction import (
    TYPED_FOLDING_INPUT_CODEC, TYPED_PREDICT_REQUEST_CODEC, CoreAttachment,
    NativeCorePredictionOperation, TypedPredictRequest, _check_receipts,
    _load_folding_inputs, make_typed_evaluator_operation,
)
from .native_prediction import FOLDING_INPUT_CODEC, _make_prepared
from .native_scores import NATIVE_STRUCTURE_BYTES_CODEC
from .operations import _describe_operation
from .owner import SCIENTIFIC_OWNER
from .store import DataStore, DataclassCodec, JSONCodec
from .types import Artifact, Blob, Dependency, Evidence, InputManifest, Key, key_for, manifest


_PLAN_VERSION = "astrolabe.design.af3-default-confidence/v1"
_JSON = JSONCodec()
# Native names and axes refer to the public AF3 Core observations.
_SOURCES = {
    "ptm": ("ptm", "fraction", ()),
    "iptm": ("iptm", "fraction", ()),
    "overall_plddt": ("residue_plddt", "fraction", ("residue",)),
    "region_plddt": ("residue_plddt", "fraction", ("residue",)),
    "chain_ptm": ("iptm_ichain", "fraction", ("chain",)),
    "chain_iptm": ("iptm_xchain", "fraction", ("chain",)),
    "chain_pair_iptm": ("chain_pair_iptm", "fraction", ("chain", "chain")),
    "pae_mean": ("full_pae", "angstrom", ("token", "token")),
    "interchain_pae": ("full_pae", "angstrom", ("token", "token")),
    "ipsae": ("full_pae", "fraction", ("token", "token")),
    "ipae": ("full_pae", "angstrom", ("token", "token")),
    "ipsae_min": ("full_pae", "fraction", ("token", "token")),
}


@dataclass(frozen=True)
class ConfidenceQuery:
    quantity: str
    chains: tuple[str, ...] = ()
    direction: str | None = None
    reduction: str | None = None
    cutoff: float | None = None


@dataclass(frozen=True)
class ConfidenceValue:
    query: ConfidenceQuery
    unit: str
    value: float | None
    count: int | None
    missing_reason: str | None = None


@dataclass(frozen=True)
class ConfidenceDomain:
    unit: str
    axes: tuple[Axis, ...]
    shape: tuple[int, ...]


@dataclass(frozen=True)
class ConfidenceSample:
    key: SampleKey
    coordinates: CoreAttachment | None
    domains: dict[str, ConfidenceDomain]
    coverage: tuple[ConfidenceValue, ...]


@dataclass(frozen=True)
class ConfidenceState:
    state: str
    selected: SampleKey
    samples: tuple[ConfidenceSample, ...]
    conditions: tuple[ConditionReceipt, ...]


@dataclass(frozen=True)
class MatrixFreePredictionRaw:
    request_id: str
    folding: Blob
    runtime_config: Blob
    plan_version: str
    plan_identity: Key
    states: tuple[ConfidenceState, ...]


MATRIX_FREE_PREDICTION_RAW_CODEC = DataclassCodec(
    MatrixFreePredictionRaw, "astrolabe.design.matrix-free-af3-prediction-raw/v1",
    nested_types=(ConfidenceState, ConfidenceSample, ConfidenceDomain, ConfidenceValue,
                  ConfidenceQuery, CoreAttachment, SampleKey, ConditionReceipt, Axis, CoordinateLabel),
)


def _default_plan(folds):
    plan = {}
    for state, fold in folds.items():
        if not fold.chains or any(
            type(chain) is not ProteinChain or chain.ptms or not chain.sequence
            for chain in fold.chains
        ):
            raise ValueError(f"{state}: matrix-free AF3 Raw v1 requires unmodified protein chains")
        chains = tuple(chain.id for chain in fold.chains)
        if len(set(chains)) != len(chains) or not all(chains):
            raise ValueError(f"{state}: matrix-free AF3 Raw v1 requires unique physical chain IDs")
        queries = [ConfidenceQuery("ptm"), ConfidenceQuery("iptm"),
                   ConfidenceQuery("overall_plddt"), ConfidenceQuery("pae_mean", reduction="mean")]
        for chain in chains:
            queries.extend(ConfidenceQuery(name, (chain,))
                           for name in ("chain_ptm", "chain_iptm", "region_plddt"))
        for pair in combinations(sorted(chains), 2):
            queries.extend((ConfidenceQuery("chain_pair_iptm", pair),
                            ConfidenceQuery("ipsae", pair, cutoff=10.0),
                            ConfidenceQuery("ipsae_min", pair, reduction="min", cutoff=10.0)))
            for ordered_pair in (pair, pair[::-1]):
                queries.extend(ConfidenceQuery("interchain_pae", ordered_pair, "row_to_column", reduction)
                               for reduction in ("mean", "min"))
                queries.extend(ConfidenceQuery(name, ordered_pair, "reference_to_scored", cutoff=10.0)
                               for name in ("ipsae", "ipae"))
        plan[state] = tuple(queries)
    return plan


def _chain_indices(axis, chain, expected):
    if axis.labels is None:
        raise ValueError(f"native {axis.kind} axis has no verified labels")
    labels = {CoordinateLabel(chain, pos) for pos in expected}
    matches = [(index, label) for index, label in enumerate(axis.labels) if label.chain_id == chain]
    if len(matches) != len(labels) or {label for _, label in matches} != labels:
        raise ValueError(f"native {axis.kind} axis does not uniquely map the requested residues of chain {chain}")
    return [index for index, _ in matches]


def _confidence_value(query, lengths, metrics):
    source, unit, kinds = _SOURCES[query.quantity]
    try:
        value, count = _measure_confidence(query, lengths, metrics, source, kinds)
        if not isfinite(value) or value < 0 or (unit == "fraction" and value > 1):
            raise ValueError(f"{source} is out of range for {unit}")
    except ValueError as exc:
        return ConfidenceValue(query, unit, None, None, str(exc))
    return ConfidenceValue(query, unit, value, count)


def _measure_confidence(query, lengths, metrics, source, kinds):
    name = query.quantity
    if name in {"iptm", "chain_iptm"} and len(lengths) == 1:
        raise ValueError("interface confidence is inapplicable to a single physical chain")
    metric = metrics.get(source)
    if metric is None:
        raise ValueError(f"AF3 Core sample did not publish {source}")
    if name in {"ipsae", "ipae", "ipsae_min"}:
        raise ValueError("AF3 Core sample did not publish a verified reference-frame validity mask")
    values = np.asarray(metric.values)
    if (tuple(axis.kind for axis in metric.axes) != kinds
            or not (np.issubdtype(values.dtype, np.integer) or np.issubdtype(values.dtype, np.floating))):
        raise ValueError(f"unsupported native domain for {source}")
    unit = metric.unit
    scale = 0.01 if source == "residue_plddt" and unit == "percent" else 1.0
    if unit != _SOURCES[name][1] and scale == 1:
        raise ValueError(f"unsupported native unit {unit!r} for {source}")

    if name == "interchain_pae":
        from astrolabe.losses.pair_pae import _block_score

        rows, columns = (
            _chain_indices(axis, chain, range(1, lengths[chain] + 1))
            for axis, chain in zip(metric.axes, query.chains, strict=True)
        )
        score = _block_score(values, {query.direction: (rows, columns)}, query.reduction, lambda **_: None)
        return score, len(rows) * len(columns)
    if source == "residue_plddt":
        indices = [index for chain in query.chains or lengths
                   for index in _chain_indices(metric.axes[0], chain, range(1, lengths[chain] + 1))]
        values = values[indices]
    elif source in {"iptm_ichain", "iptm_xchain", "chain_pair_iptm"}:
        indices = [_chain_indices(axis, chain, (None,))[0]
                   for axis, chain in zip(metric.axes, query.chains, strict=True)]
        if source == "chain_pair_iptm":
            left, right = (
                _chain_indices(axis, chain, (None,))[0]
                for axis, chain in zip(metric.axes, query.chains[::-1], strict=True)
            )
            if values[tuple(indices)] != values[left, right]:
                raise ValueError("native AF3 chain-pair ipTM is unavailable or asymmetric")
        values = np.asarray(values[tuple(indices)])
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f"{source} is empty or contains non-finite values in the requested domain")
    return float(np.mean(values, dtype=np.float64)) * scale, int(values.size)


def _freeze_states(data, folds, plan, core):
    receipts = _check_receipts(folds, core.condition_receipts)
    predictions = {prediction.state: prediction for prediction in core.predictions}
    if len(predictions) != len(core.predictions) or predictions.keys() != folds.keys():
        raise ValueError("Matrix-free AF3 Raw requires sample evidence for every issued state")
    states = []
    for state, fold in folds.items():
        prediction = predictions[state]
        lengths = {chain.id: len(chain.sequence) for chain in fold.chains}
        samples = []
        for sample in prediction.samples:
            native = {metric.name: metric for metric in sample.metrics}
            if len(native) != len(sample.metrics):
                raise ValueError(f"{state} {sample.key}: duplicate native confidence observations")
            domains = {name: ConfidenceDomain(native[name].unit, native[name].axes, np.shape(native[name].values))
                       for name, _, _ in _SOURCES.values() if name in native}
            coordinates = None
            if sample.structure is not None:
                coordinates = CoreAttachment(
                    Path(sample.structure.name),
                    data.put(sample.structure.read_bytes(), NATIVE_STRUCTURE_BYTES_CODEC),
                )
            coverage = tuple(_confidence_value(query, lengths, native) for query in plan[state])
            samples.append(ConfidenceSample(sample.key, coordinates, domains, coverage))
        states.append(ConfidenceState(state, prediction.selected, tuple(samples), receipts[state]))
    return tuple(states)


def _validate_states(data, raw, folds, plan):
    if tuple(state.state for state in raw.states) != tuple(folds):
        raise ValueError("Matrix-free AF3 Raw states do not match the issued folding inputs")
    receipts = _check_receipts(folds, tuple(receipt for state in raw.states for receipt in state.conditions))
    for state in raw.states:
        StatePrediction(state.state, tuple(SamplePrediction(sample.key) for sample in state.samples),
                        state.selected)
        if (not state.samples or state.selected is None
                or any(receipt.state != state.state for receipt in state.conditions)
                or {sample.key.seed for sample in state.samples} != set(folds[state.state].rng_seeds)):
            raise ValueError(f"{state.state}: incomplete AF3 sample, seed or condition proof")
        for sample in state.samples:
            if (not isinstance(sample.key.native_id, str) or not sample.key.native_id
                    or type(sample.key.seed) is not int):
                raise ValueError("Invalid AF3 SampleKey in matrix-free Raw")
            if sample.coordinates is not None:
                data.get(sample.coordinates.content, NATIVE_STRUCTURE_BYTES_CODEC)
            if tuple(row.query for row in sample.coverage) != plan[state.state]:
                raise ValueError(f"{state.state} {sample.key}: matrix-free confidence coverage mismatch")
            for row in sample.coverage:
                if not _valid_coverage_row(row, sample.domains):
                    raise ValueError(f"{state.state} {sample.key}: invalid confidence row for {row.query}")
    return tuple(replace(state, conditions=receipts[state.state]) for state in raw.states)


def _valid_coverage_row(row, domains):
    source, unit, kinds = _SOURCES[row.query.quantity]
    if row.unit != unit:
        return False
    if row.value is None:
        return row.count is None and isinstance(row.missing_reason, str) and bool(row.missing_reason)
    domain = domains.get(source)
    return (
        type(row.value) is float and isfinite(row.value) and row.value >= 0
        and (unit != "fraction" or row.value <= 1)
        and type(row.count) is int and row.count > 0 and row.missing_reason is None
        and domain is not None and tuple(axis.kind for axis in domain.axes) == kinds
        and len(domain.axes) == len(domain.shape)
        and all(type(size) is int and size > 0 and (axis.labels is None or len(axis.labels) == size)
                for size, axis in zip(domain.shape, domain.axes, strict=True))
    )


def _raw_artifact_identity(artifact):
    return key_for((MATRIX_FREE_PREDICTION_RAW_CODEC.identity, artifact.candidate, artifact.occurrences,
                    artifact.sample, artifact.content, artifact.derived_from, artifact.inputs))


def read_matrix_free_prediction(
    evidence: Evidence, data: DataStore, *,
    issued_inputs: InputManifest | None = None,
    required: Mapping[str, tuple[ConfidenceQuery, ...]] | None = None,
) -> MatrixFreePredictionRaw:
    """Read frozen confidence and require exact, available coverage for requested queries."""
    rows = [row for row in evidence.artifacts if row.content.codec == MATRIX_FREE_PREDICTION_RAW_CODEC.identity]
    if len(rows) != 1:
        raise ValueError("Evidence requires exactly one matrix-free AF3 Raw artifact")
    artifact, = rows
    raw = data.get(artifact.content, MATRIX_FREE_PREDICTION_RAW_CODEC)
    inputs = artifact.inputs
    dependencies = inputs.dependencies
    if (raw.request_id != inputs.identity.digest or inputs != manifest(dependencies)
            or inputs != evidence.inputs or (issued_inputs is not None and inputs != issued_inputs)
            or artifact.candidate != evidence.evaluated_candidate
            or Dependency("candidate", artifact.candidate) not in dependencies
            or Dependency("sample", key_for(artifact.sample)) not in dependencies
            or Dependency("typed-folding-input", raw.folding.identity) not in dependencies
            or Dependency("runtime-config", raw.runtime_config.identity) not in dependencies
            or artifact.identity != _raw_artifact_identity(artifact)):
        raise ValueError("Matrix-free AF3 Raw does not match the issued input proof")
    folding, = (row.identity for row in dependencies if row.role == "folding-input")
    folds = _load_folding_inputs(
        data, raw.folding, expected_folding=Blob(folding, FOLDING_INPUT_CODEC.identity),
    )
    data.get(raw.runtime_config, _JSON)
    plan = _default_plan(folds)
    if (raw.plan_version != _PLAN_VERSION or raw.plan_identity != key_for((_PLAN_VERSION, plan))
            or Dependency("confidence-plan", raw.plan_identity) not in dependencies):
        raise ValueError("Matrix-free AF3 Raw does not match the issued confidence plan")
    raw = replace(raw, states=_validate_states(data, raw, folds, plan))
    if required:
        for state, queries in required.items():
            for query in queries:
                if query not in plan.get(state, ()):
                    raise ValueError(f"{state}: matrix-free confidence coverage mismatch for {query}")
        for state in raw.states:
            for sample in state.samples:
                for row in sample.coverage:
                    if row.query in required.get(state.state, ()) and row.missing_reason is not None:
                        raise ValueError(f"{state.state} {sample.key} {row.query}: {row.missing_reason}")
    return raw


class NativeMatrixFreePredictionOperation(NativeCorePredictionOperation):
    def _prepare(self, request):
        prepared = super()._prepare(request)
        data = self.bindings.data
        folding = self._blob_for_role(prepared, "typed-folding-input", TYPED_FOLDING_INPUT_CODEC)
        plan = _default_plan(_load_folding_inputs(data, folding))
        inputs = manifest((*prepared.inputs.dependencies,
                           Dependency("confidence-plan", key_for((_PLAN_VERSION, plan)))))
        return _make_prepared(request, inputs, prepared.references, self.paid_boundary)

    def invoke(self, prepared) -> Evidence:
        from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator

        request = prepared.request
        data = self.bindings.data
        folding = self._blob_for_role(prepared, "typed-folding-input", TYPED_FOLDING_INPUT_CODEC)
        runtime = self._blob_for_role(prepared, "runtime-config", _JSON)
        request_id = prepared.inputs.identity.digest
        with (self.bindings.activate(request.candidate), self._execution_lock, SCIENTIFIC_OWNER,
              TemporaryDirectory(prefix="astrolabe-core-attachments-") as directory):
            folds = _load_folding_inputs(data, folding, Path(directory))
            plan = _default_plan(folds)
            evaluator = self.owner.get()
            if not isinstance(evaluator, AlphaFold3Evaluator):
                raise TypeError("Matrix-free prediction Raw v1 requires the AF3 Core evaluator")
            core = evaluator.evaluate_core(EvaluationRequest(folds, data.get(runtime, _JSON), request_id))
            if (not isinstance(core, CoreEvaluation) or core.request_id != request_id
                    or len(core.scores.names) != len(folds) or set(core.scores.names) != set(folds)):
                raise ValueError("AF3 Core reply does not match the issued request")
            states = _freeze_states(data, folds, plan, core)
        raw = data.put(MatrixFreePredictionRaw(request_id, folding, runtime, _PLAN_VERSION,
                                              key_for((_PLAN_VERSION, plan)), states),
                       MATRIX_FREE_PREDICTION_RAW_CODEC)
        occurrences = tuple(row for row in request.system.occurrences if row.assembly in request.assemblies)
        artifact = Artifact(key_for(()), request.candidate.identity, occurrences, request.samples[0], raw,
                            tuple(row.identity for row in request.sources), prepared.inputs)
        artifact = replace(artifact, identity=_raw_artifact_identity(artifact))
        return Evidence(key_for(()), artifact.candidate, (artifact,), (), prepared.inputs).with_measurements(())

    def validate_result(self, prepared, evidence):
        read_matrix_free_prediction(evidence, self.bindings.data, issued_inputs=prepared.inputs)
        artifact, = evidence.artifacts
        request = prepared.request
        occurrences = tuple(row for row in request.system.occurrences if row.assembly in request.assemblies)
        if (artifact.occurrences != occurrences or artifact.sample != request.samples[0]
                or artifact.derived_from != tuple(row.identity for row in request.sources)):
            raise ValueError("Matrix-free AF3 Raw does not match the issued occurrences, sample or sources")


def make_matrix_free_af3_operation(alias, factory, bindings, *, version, model_identity):
    """Build the explicit AF3 Core operation that publishes matrix-free Runtime Raw."""
    from astrolabe.losses.pair_pae import _block_score, _reduce

    base = make_typed_evaluator_operation(alias, factory, bindings, version=version, model_identity=model_identity)
    codecs = (*base.reference_codecs, MATRIX_FREE_PREDICTION_RAW_CODEC)
    descriptor = _describe_operation(
        alias, TypedPredictRequest, Evidence, version=version,
        implementation=(NativeMatrixFreePredictionOperation, _default_plan, _chain_indices,
                        _freeze_states, _confidence_value, _measure_confidence, _block_score, _reduce,
                        _validate_states, _valid_coverage_row, read_matrix_free_prediction, _raw_artifact_identity),
        model_identity=key_for((base.descriptor.identity, _PLAN_VERSION, _SOURCES)),
        request_codec=TYPED_PREDICT_REQUEST_CODEC, paid_boundary="predict", reference_codecs=codecs,
    )
    operation = NativeMatrixFreePredictionOperation(
        descriptor, factory=factory, bindings=bindings, options={},
        configure=None, configure_identity=None, native_invoke=None, native_invoke_identity=None,
        supplemental_artifacts=None, supplemental_identity=None, model_identity=base.model_identity,
        owner=base.owner,
    )
    operation.reference_codecs = codecs
    return operation


_CONTACT_PLAN_VERSION = "astrolabe.design.af3-named-ca-contact-pae/v1"
_CONTACT_PLAN_ROLE = "named-contact-pae-plan"


@dataclass(frozen=True)
class NamedContactPAE:
    state: str
    name: str
    left: SelectorSpec
    right: SelectorSpec
    direction: str
    reduction: str
    cutoff: float
    direction_reduction: str | None = None


@dataclass(frozen=True)
class NamedPAEPredictRequest(TypedPredictRequest):
    contact_pae: tuple[NamedContactPAE, ...]


@dataclass(frozen=True)
class ContactPairReduction:
    left_chain: str
    right_chain: str
    contact_count: int
    value: float
    left_to_right: float | None = None
    right_to_left: float | None = None


@dataclass(frozen=True)
class FrozenContactPAE:
    state: str
    sample: SampleKey
    name: str
    left: tuple[CoordinateLabel, ...]
    right: tuple[CoordinateLabel, ...]
    pairs: tuple[ContactPairReduction, ...]
    value: float


@dataclass(frozen=True)
class NamedContactPAERaw:
    default_raw: Blob
    plan_version: str
    plan: tuple[NamedContactPAE, ...]
    rows: tuple[FrozenContactPAE, ...]  # PAE values in angstroms.


NAMED_PAE_PREDICT_REQUEST_CODEC = DataclassCodec(
    NamedPAEPredictRequest, "astrolabe.design.named-pae-predict-request/v1",
    nested_types=(NamedContactPAE, SelectorSpec),
)
NAMED_CONTACT_PAE_RAW_CODEC = DataclassCodec(
    NamedContactPAERaw, "astrolabe.design.named-contact-pae-raw/v1",
    nested_types=(NamedContactPAE, SelectorSpec, FrozenContactPAE, SampleKey,
                  CoordinateLabel, ContactPairReduction),
)


def _normalize_contact_plan(entries, states):
    from astrolabe.config.loss_config import resolve_sample_loss_selectors
    from astrolabe.selectors.utils import extract_variables

    if not isinstance(entries, tuple):
        raise TypeError("Named contact PAE requires a tuple of plan entries")
    plan = {}
    for entry in entries:
        if (type(entry) is not NamedContactPAE or entry.state not in states
                or not isinstance(entry.name, str) or not entry.name.strip()):
            raise ValueError("Named contact PAE requires a name and an issued folding state")
        address = (entry.state, entry.name)
        if address in plan:
            raise ValueError(f"Duplicate named contact PAE entry {address!r}")
        if not isinstance(entry.left, SelectorSpec) or not isinstance(entry.right, SelectorSpec):
            raise TypeError(f"{address!r}: left and right must be SelectorSpec values")
        options = dict(left=asdict(entry.left), right=asdict(entry.right),
                       direction=entry.direction, reduction=entry.reduction, cutoff=entry.cutoff,
                       contact_method="ca", direction_reduction=entry.direction_reduction)
        if entry.cutoff is None:
            raise ValueError(f"{address!r}: named Cα contact PAE requires an explicit cutoff")
        _, specs = resolve_sample_loss_selectors("contact_pae", options)
        left, right = (resolve_selector_spec(specs[side]) for side in ("left", "right"))
        for selector in (left, right):
            if selector.identity != "complex" or extract_variables(selector.expression) != {"positions"}:
                raise ValueError(f"{address!r}: named Cα contact PAE v1 requires complex positions() Selectors")
        plan[address] = replace(entry, left=left, right=right, cutoff=float(entry.cutoff))
    return tuple(plan[address] for address in sorted(plan))


def _freeze_named_contact(entry, sample, context):
    from astrolabe.losses.pair_pae import _contact_groups, _contact_score, _direction_indices
    from astrolabe.losses.sample_confidence import (
        _native_confidence, _polymer_sites_by_label, _select_sample_sites,
    )
    from astrolabe.selectors.utils import validate_selector_occurrences

    left_spec, right_spec = asdict(entry.left), asdict(entry.right)
    for spec in (left_spec, right_spec):
        validate_selector_occurrences(spec, context)
    left = _select_sample_sites(left_spec, context, "left")
    right = _select_sample_sites(right_spec, context, "right")
    if {site.chain for site in left} & {site.chain for site in right}:
        raise ValueError("contact_pae requires disjoint physical chain groups")
    axes, values, _ = _native_confidence(sample, "pae", 2)
    indices = _direction_indices(values, axes, context, _polymer_sites_by_label(context),
                                 left, right, entry.direction)
    groups = _contact_groups(context, left, right, "ca", entry.cutoff)
    pairs = []

    def report(result, **fields):
        if result == "chain_pair":
            pairs.append(ContactPairReduction(**fields))

    value = _contact_score(values, indices, groups, entry.reduction, entry.direction_reduction, report)
    resolved = tuple(
        tuple(CoordinateLabel(site.chain, site.position) for site in sorted(
            sites, key=lambda site: (site.chain, site.position),
        ))
        for sites in (left, right)
    )
    return FrozenContactPAE(entry.state, sample.key, entry.name, *resolved, tuple(pairs), value)


def _freeze_named_contacts(plan, folds, core, protomers):
    from astrolabe.evaluators.evidence import observe_evaluation_inputs
    from astrolabe.losses.sample_confidence import _sample_context

    observations = {row.oligomer: row for row in observe_evaluation_inputs(folds)}
    rows = []
    for prediction in core.predictions:
        entries = tuple(entry for entry in plan if entry.state == prediction.state)
        if not entries:
            continue
        for sample in prediction.samples:
            try:
                if sample.structure is None or not sample.structure.is_file():
                    raise ValueError("missing original sample coordinates")
                context = _sample_context(prediction.state, sample.structure,
                                          observations[prediction.state], protomers, {})
            except (OSError, RuntimeError, ValueError) as exc:
                raise ValueError(f"{prediction.state} {sample.key}: {exc}") from exc
            for entry in entries:
                try:
                    rows.append(_freeze_named_contact(entry, sample, context))
                except (OSError, RuntimeError, ValueError) as exc:
                    raise ValueError(f"{entry.state}/{entry.name} {sample.key}: {exc}") from exc
    return tuple(rows)


def _named_contact_artifact(base, content):
    return replace(base, content=content, identity=key_for((NAMED_CONTACT_PAE_RAW_CODEC.identity,
                                                           base.identity, content)))


def _validate_named_contact_rows(rows, plan, default_raw):
    samples = {(state.state, sample.key): sample for state in default_raw.states for sample in state.samples}
    expected = {(entry.state, entry.name, key): entry for entry in plan
                for state, key in samples if state == entry.state}
    seen = set()
    for row in rows:
        address = (row.state, row.name, row.sample)
        entry = expected.get(address)
        if entry is None or address in seen:
            raise ValueError(f"Unexpected or duplicate named contact PAE row {address!r}")
        seen.add(address)
        sample = samples[row.state, row.sample]
        domain = sample.domains.get("full_pae")
        if (sample.coordinates is None or domain is None or domain.unit != "angstrom"
                or len(domain.axes) != 2 or any(axis.kind != "token" or axis.labels is None
                                              for axis in domain.axes)):
            raise ValueError(f"{address!r}: incomplete sample coordinate or PAE axis proof")
        forward = entry.direction != "right_to_left"
        reverse = entry.direction != "left_to_right"
        row_axis, column_axis = (set(axis.labels) for axis in domain.axes)
        left, right = set(row.left), set(row.right)
        if (not left or not right or len(left) != len(row.left) or len(right) != len(row.right)
                or (forward and (not left <= row_axis or not right <= column_axis))
                or (reverse and (not right <= row_axis or not left <= column_axis))):
            raise ValueError(f"{address!r}: resolved Selector does not match the PAE axes")
        left_chains = {label.chain_id for label in row.left}
        right_chains = {label.chain_id for label in row.right}
        pair_chains = {(pair.left_chain, pair.right_chain) for pair in row.pairs}
        if (left_chains & right_chains or pair_chains != {(a, b) for a in left_chains for b in right_chains}
                or len(pair_chains) != len(row.pairs) or not isfinite(row.value) or row.value < 0
                or any(type(pair.contact_count) is not int or pair.contact_count < 1
                       or (pair.left_to_right is not None) != forward
                       or (pair.right_to_left is not None) != reverse
                       or any(not isfinite(value) or value < 0 for value in
                              (pair.value, pair.left_to_right, pair.right_to_left) if value is not None)
                       for pair in row.pairs)):
            raise ValueError(f"{address!r}: invalid named contact PAE reduction")
    if seen != expected.keys():
        raise ValueError("Named contact PAE coverage is incomplete")


def read_named_contact_pae(
    evidence: Evidence, data: DataStore, *,
    issued_inputs: InputManifest | None = None,
    required: tuple[NamedContactPAE, ...] = (),
) -> NamedContactPAERaw:
    """Read the addendum and require exact plan entries without rerunning Selectors."""
    default_raw = read_matrix_free_prediction(evidence, data, issued_inputs=issued_inputs)
    base, = (row for row in evidence.artifacts if row.content.codec == MATRIX_FREE_PREDICTION_RAW_CODEC.identity)
    addons = [row for row in evidence.artifacts if row.content.codec == NAMED_CONTACT_PAE_RAW_CODEC.identity]
    if len(addons) != 1:
        raise ValueError("Evidence requires exactly one named contact PAE Raw addendum")
    artifact, = addons
    raw = data.get(artifact.content, NAMED_CONTACT_PAE_RAW_CODEC)
    states = {state.state for state in default_raw.states}
    plan = _normalize_contact_plan(raw.plan, states)
    proofs = tuple(row.identity for row in base.inputs.dependencies if row.role == _CONTACT_PLAN_ROLE)
    if (artifact != _named_contact_artifact(base, artifact.content) or raw.default_raw != base.content
            or raw.plan_version != _CONTACT_PLAN_VERSION or not plan or raw.plan != plan
            or proofs != (key_for((_CONTACT_PLAN_VERSION, plan)),)):
        raise ValueError("Named contact PAE Raw does not match the issued plan")
    for entry in _normalize_contact_plan(required, states):
        if entry not in plan:
            raise ValueError(f"{entry.state}/{entry.name}: named contact PAE coverage mismatch for {entry}")
    _validate_named_contact_rows(raw.rows, plan, default_raw)
    return raw


class NativeNamedPAEPredictionOperation(NativeMatrixFreePredictionOperation):
    def _prepare(self, request):
        base = TypedPredictRequest(request.system, request.candidate, request.assemblies,
                                   request.conditioning, request.sources, request.samples, request.core_conditions)
        prepared = super()._prepare(base)
        plan = _normalize_contact_plan(request.contact_pae, request.assemblies)
        if not plan:
            raise ValueError("Named contact PAE requires at least one plan entry")
        inputs = manifest((*prepared.inputs.dependencies,
                           Dependency(_CONTACT_PLAN_ROLE, key_for((_CONTACT_PLAN_VERSION, plan)))))
        return _make_prepared(replace(request, contact_pae=plan), inputs, prepared.references, self.paid_boundary)

    def invoke(self, prepared) -> Evidence:
        from astrolabe.core.runtime_context import resolve_runtime_context
        from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator

        request = prepared.request
        data = self.bindings.data
        folding = self._blob_for_role(prepared, "typed-folding-input", TYPED_FOLDING_INPUT_CODEC)
        runtime = self._blob_for_role(prepared, "runtime-config", _JSON)
        request_id = prepared.inputs.identity.digest
        with (self.bindings.activate(request.candidate), self._execution_lock, SCIENTIFIC_OWNER,
              TemporaryDirectory(prefix="astrolabe-core-attachments-") as directory):
            folds = _load_folding_inputs(data, folding, Path(directory))
            default_plan = _default_plan(folds)
            evaluator = self.owner.get()
            if not isinstance(evaluator, AlphaFold3Evaluator):
                raise TypeError("Named contact PAE Raw v1 requires the AF3 Core evaluator")
            core = evaluator.evaluate_core(EvaluationRequest(folds, data.get(runtime, _JSON), request_id))
            if (not isinstance(core, CoreEvaluation) or core.request_id != request_id
                    or len(core.scores.names) != len(folds) or set(core.scores.names) != set(folds)):
                raise ValueError("AF3 Core reply does not match the issued request")
            states = _freeze_states(data, folds, default_plan, core)
            rows = _freeze_named_contacts(
                request.contact_pae, folds, core, resolve_runtime_context().design_state.protomers
            )
        default = data.put(MatrixFreePredictionRaw(request_id, folding, runtime, _PLAN_VERSION,
                                                  key_for((_PLAN_VERSION, default_plan)), states),
                           MATRIX_FREE_PREDICTION_RAW_CODEC)
        named = data.put(NamedContactPAERaw(default, _CONTACT_PLAN_VERSION, request.contact_pae, rows),
                         NAMED_CONTACT_PAE_RAW_CODEC)
        occurrences = tuple(row for row in request.system.occurrences if row.assembly in request.assemblies)
        base = Artifact(key_for(()), request.candidate.identity, occurrences, request.samples[0], default,
                        tuple(row.identity for row in request.sources), prepared.inputs)
        base = replace(base, identity=_raw_artifact_identity(base))
        return Evidence(key_for(()), base.candidate, (base, _named_contact_artifact(base, named)), (),
                        prepared.inputs).with_measurements(())

    def validate_result(self, prepared, evidence):
        base, _ = evidence.artifacts
        read_named_contact_pae(evidence, self.bindings.data, issued_inputs=prepared.inputs,
                               required=prepared.request.contact_pae)
        request = prepared.request
        occurrences = tuple(row for row in request.system.occurrences if row.assembly in request.assemblies)
        if (base.occurrences != occurrences or base.sample != request.samples[0]
                or base.derived_from != tuple(row.identity for row in request.sources)):
            raise ValueError("Named contact PAE Raw does not match the issued occurrences, sample or sources")


def make_named_pae_af3_operation(alias, factory, bindings, *, version, model_identity):
    """Build the explicit AF3 Core operation adding a versioned Cα contact PAE plan."""
    from astrolabe.losses.interaction import _ca_contact_pairs
    from astrolabe.losses.pair_pae import _contact_coordinates, _contact_groups, _contact_score, _direction_indices
    from astrolabe.losses.sample_confidence import _sample_context, _select_sample_sites
    from astrolabe.selectors.leaves import positions
    from astrolabe.selectors.utils import select, validate_selector_occurrences

    base = make_matrix_free_af3_operation(alias, factory, bindings, version=version, model_identity=model_identity)
    codecs = (*base.reference_codecs, NAMED_CONTACT_PAE_RAW_CODEC)
    descriptor = _describe_operation(
        alias, NamedPAEPredictRequest, Evidence, version=version,
        implementation=(NativeNamedPAEPredictionOperation, _normalize_contact_plan, _freeze_named_contacts,
                        _freeze_named_contact, _sample_context, _select_sample_sites, positions, select,
                        validate_selector_occurrences, _contact_coordinates, _contact_groups, _contact_score,
                        _direction_indices, _ca_contact_pairs, _named_contact_artifact,
                        _validate_named_contact_rows, read_named_contact_pae),
        model_identity=key_for((base.descriptor.identity, _CONTACT_PLAN_VERSION, _CONTACT_PLAN_ROLE)),
        request_codec=NAMED_PAE_PREDICT_REQUEST_CODEC, paid_boundary="predict", reference_codecs=codecs,
    )
    operation = NativeNamedPAEPredictionOperation(
        descriptor, factory=factory, bindings=bindings, options={},
        configure=None, configure_identity=None, native_invoke=None, native_invoke_identity=None,
        supplemental_artifacts=None, supplemental_identity=None, model_identity=base.model_identity,
        owner=base.owner,
    )
    operation.reference_codecs = codecs
    return operation
