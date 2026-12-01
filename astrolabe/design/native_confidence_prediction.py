"""Opt-in AF3 Core prediction with frozen per-sample confidence in Runtime Raw."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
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
