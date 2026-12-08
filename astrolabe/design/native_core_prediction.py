"""Versioned NativePrediction protocol for explicit Core conditions."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import get_args

import numpy as np

from astrolabe.core.cyclization import CyclicRelativeOffset, CyclicRelativePatch
from astrolabe.core.evaluation_conditions import (
    AtomRef, Condition, ConditionValue, CoreFeature, ResidueRef, StructureReference,
)
from astrolabe.evaluators.contract import (
    Axis, ConditionReceipt, CoordinateLabel, CoreEvaluation, EvaluationRequest,
    Metric, SampleKey, SamplePrediction, StatePrediction,
)

from .legacy import scores_to_evidence
from .native_prediction import (
    FOLDING_INPUT_CODEC, NativePredictionOperation, _make_prepared,
    make_evaluator_operation,
)
from .native_scores import (
    NATIVE_STRUCTURE_BYTES_CODEC, restore_scores, snapshot_scores,
)
from .native_support import native_score_artifact
from .operations import _describe_operation
from .owner import SCIENTIFIC_OWNER
from .store import ArrayCodec, DataStore, DataclassCodec, JSONCodec
from .types import (
    Artifact, Blob, Dependency, Evidence, InputManifest, Key, PredictRequest, key_for, manifest,
)


@dataclass(frozen=True)
class CoreAttachment:
    relative_path: Path
    content: Blob


@dataclass(frozen=True)
class CoreConditions:
    states: dict[str, tuple[Condition, ...]]
    attachments: tuple[CoreAttachment, ...]


@dataclass(frozen=True)
class TypedPredictRequest(PredictRequest):
    core_conditions: Blob


@dataclass(frozen=True)
class TypedFoldingInputs:
    folding: Blob
    conditions: Blob


@dataclass(frozen=True)
class CoreMetricRecord:
    name: str
    unit: str
    axes: tuple[Axis, ...]
    values: Blob


@dataclass(frozen=True)
class CoreSampleRecord:
    key: SampleKey
    coordinates: CoreAttachment | None
    metrics: tuple[CoreMetricRecord, ...]


@dataclass(frozen=True)
class CoreStateRecord:
    state: str
    selected: SampleKey | None
    samples: tuple[CoreSampleRecord, ...]
    conditions: tuple[ConditionReceipt, ...]


@dataclass(frozen=True)
class TypedPredictionRaw:
    request_id: str
    folding: Blob
    runtime_config: Blob
    scores: Blob
    states: tuple[CoreStateRecord, ...]


CORE_CONDITIONS_CODEC = DataclassCodec(
    CoreConditions, "astrolabe.design.core-conditions/v1",
    nested_types=(CoreAttachment, Condition, *get_args(ConditionValue),
                  StructureReference, ResidueRef, AtomRef, CyclicRelativePatch, CyclicRelativeOffset),
)
TYPED_FOLDING_INPUT_CODEC = DataclassCodec(
    TypedFoldingInputs, "astrolabe.design.folding-input/v2",
)
TYPED_PREDICT_REQUEST_CODEC = DataclassCodec(
    TypedPredictRequest, "astrolabe.design.typed-predict-request/v1",
)
TYPED_PREDICTION_RAW_CODEC = DataclassCodec(
    TypedPredictionRaw, "astrolabe.design.typed-prediction-raw/v1",
    nested_types=(CoreStateRecord, CoreSampleRecord, CoreMetricRecord, CoreAttachment,
                  ConditionReceipt, SampleKey, Axis, CoordinateLabel),
)
_ARRAY = ArrayCodec()
_JSON = JSONCodec()


def _map_paths(value, map_path: Callable[[Path], Path]):
    if isinstance(value, Path):
        return map_path(value)
    if isinstance(value, tuple):
        return tuple(_map_paths(item, map_path) for item in value)
    if is_dataclass(value):
        return replace(value, **{
            field.name: _map_paths(getattr(value, field.name), map_path)
            for field in fields(value)
        })
    return value


def store_core_conditions(
    data: DataStore, conditions: Mapping[str, tuple[Condition, ...]],
) -> Blob:
    """Freeze explicit conditions and file contents before the prediction is issued."""
    attachments = []

    def freeze(source: Path) -> Path:
        if not source.is_file():
            raise ValueError(f"Core condition attachment is unavailable: {source}")
        relative = Path(str(len(attachments))) / source.name
        attachments.append(CoreAttachment(
            relative, data.put(source.read_bytes(), NATIVE_STRUCTURE_BYTES_CODEC),
        ))
        return relative

    states = {}
    if any(not isinstance(state, str) or not state for state in conditions):
        raise ValueError("Core conditions require non-empty state names")
    for state, values in sorted(conditions.items()):
        if not isinstance(values, tuple) or any(type(value) is not Condition for value in values):
            raise TypeError("Core conditions must be ordered tuples of Condition")
        states[state] = _map_paths(values, freeze)
    return data.put(CoreConditions(states, tuple(attachments)), CORE_CONDITIONS_CODEC)


def _load_folding_inputs(
    data: DataStore, reference: Blob, directory: Path | None = None, *,
    expected_folding: Blob | None = None,
):
    typed = data.get(reference, TYPED_FOLDING_INPUT_CODEC)
    if expected_folding is not None and typed.folding != expected_folding:
        raise ValueError("Typed folding input does not match the issued base folding input")
    folds = data.get(typed.folding, FOLDING_INPUT_CODEC)
    bundle = data.get(typed.conditions, CORE_CONDITIONS_CODEC)
    if set(bundle.states) - set(folds):
        raise ValueError("Core conditions name an unrequested folding state")
    contents = {}
    for index, attachment in enumerate(bundle.attachments):
        path = attachment.relative_path
        if path.parts != (str(index), path.name) or path.name in {"", ".", ".."}:
            raise ValueError("Invalid Core condition attachment path")
        contents[path] = data.get(attachment.content, NATIVE_STRUCTURE_BYTES_CODEC)

    def resolve(path: Path) -> Path:
        if path not in contents:
            raise ValueError("Core condition has no matching attachment")
        used.add(path)
        if directory is None:
            return path
        target = directory / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents[path])
        return target

    used: set[Path] = set()
    projected = {
        state: replace(fold, conditions=_map_paths(bundle.states.get(state, ()), resolve))
        for state, fold in folds.items()
    }
    if used != contents.keys():
        raise ValueError("Core condition attachment is not referenced by a condition")
    return projected


def read_typed_folding_inputs(data: DataStore, reference: Blob):
    """Read v2 folds with verified, relative attachment addresses."""
    return _load_folding_inputs(data, reference)


def _check_receipts(folds, receipts) -> dict[str, tuple[ConditionReceipt, ...]]:
    expected = {
        (state, index): condition for state, fold in folds.items()
        for index, condition in enumerate(fold.conditions)
    }
    by_state = {state: [] for state in folds}
    seen = set()
    for receipt in receipts:
        address = (receipt.state, receipt.index)
        condition = expected.get(address)
        if (type(receipt.index) is not int or condition is None or address in seen
                or CoreFeature(receipt.feature) != condition.feature
                or receipt.status not in ("projected", "skipped")
                or (receipt.status == "skipped" and condition.required)):
            raise ValueError("Core condition receipt does not match the issued condition")
        seen.add(address)
        by_state[receipt.state].append(replace(receipt, feature=condition.feature))
    if seen != expected.keys():
        raise ValueError("Core condition receipts are incomplete")
    return {state: tuple(sorted(rows, key=lambda row: row.index)) for state, rows in by_state.items()}


def _snapshot_predictions(data, folds, predictions, receipts):
    by_state = {row.state: row for row in predictions}
    if len(by_state) != len(predictions) or by_state.keys() - folds.keys():
        raise ValueError("Unexpected or duplicate Core prediction state")
    return tuple(
        CoreStateRecord(
            state, prediction.selected,
            tuple(
                CoreSampleRecord(
                    sample.key,
                    CoreAttachment(Path(sample.structure.name), data.put(
                        sample.structure.read_bytes(), NATIVE_STRUCTURE_BYTES_CODEC,
                    )) if sample.structure is not None else None,
                    tuple(CoreMetricRecord(metric.name, metric.unit, metric.axes,
                                           data.put(np.asarray(metric.values), _ARRAY))
                          for metric in sample.metrics),
                )
                for sample in prediction.samples
            ),
            receipts[state],
        )
        for state in folds
        for prediction in (by_state.get(state, StatePrediction(state, ())),)
    )


def read_typed_prediction(
    evidence: Evidence, data: DataStore, *, issued_inputs: InputManifest | None = None,
) -> TypedPredictionRaw:
    """Validate a Core outcome and, when supplied, its original Runtime input manifest."""
    artifacts = [row for row in evidence.artifacts if row.content.codec == TYPED_PREDICTION_RAW_CODEC.identity]
    if len(artifacts) != 1:
        raise ValueError("Evidence requires exactly one typed prediction Raw artifact")
    artifact = artifacts[0]
    raw = data.get(artifact.content, TYPED_PREDICTION_RAW_CODEC)
    dependencies = artifact.inputs.dependencies
    if (raw.request_id != artifact.inputs.identity.digest
            or artifact.candidate != evidence.evaluated_candidate
            or manifest(dependencies) != artifact.inputs
            or (issued_inputs is not None and artifact.inputs != issued_inputs)
            or not set(dependencies).issubset(evidence.inputs.dependencies)
            or Dependency("candidate", artifact.candidate) not in dependencies
            or Dependency("sample", key_for(artifact.sample)) not in dependencies
            or Dependency("typed-folding-input", raw.folding.identity) not in dependencies
            or Dependency("runtime-config", raw.runtime_config.identity) not in dependencies
            or artifact.identity != _raw_artifact_identity(artifact)):
        raise ValueError("Typed prediction Raw does not match the issued input proof")
    folding, = (row.identity for row in dependencies if row.role == "folding-input")
    folds = _load_folding_inputs(
        data, raw.folding, expected_folding=Blob(folding, FOLDING_INPUT_CODEC.identity),
    )
    data.get(raw.runtime_config, _JSON)
    legacy = native_score_artifact(evidence)
    if (legacy.content != raw.scores or legacy.inputs != artifact.inputs
            or legacy.sample != artifact.sample or legacy.candidate != artifact.candidate
            or legacy.occurrences != artifact.occurrences or legacy.derived_from != artifact.derived_from):
        raise ValueError("Typed prediction Raw has no matching native score snapshot")
    with TemporaryDirectory(prefix="astrolabe-core-score-proof-") as directory:
        scores = restore_scores(raw.scores, data, directory)
    if len(scores.names) != len(folds) or set(scores.names) != set(folds):
        raise ValueError("Typed prediction Raw score states do not match the issued input proof")
    if tuple(row.state for row in raw.states) != tuple(folds):
        raise ValueError("Typed prediction Raw states do not match the issued input proof")
    receipts = _check_receipts(folds, tuple(receipt for state in raw.states for receipt in state.conditions))
    for state in raw.states:
        if any(receipt.state != state.state for receipt in state.conditions):
            raise ValueError("Core condition receipt is bound to another state's samples")
        StatePrediction(state.state, tuple(SamplePrediction(sample.key) for sample in state.samples),
                        state.selected)
        for sample in state.samples:
            if (not isinstance(sample.key, SampleKey) or not isinstance(sample.key.native_id, str)
                    or not sample.key.native_id or
                    (sample.key.seed is not None and type(sample.key.seed) is not int)):
                raise ValueError("Invalid Core sample identity")
            if sample.coordinates is not None:
                data.get(sample.coordinates.content, NATIVE_STRUCTURE_BYTES_CODEC)
            for metric in sample.metrics:
                Metric(metric.name, data.get(metric.values, _ARRAY), metric.unit, metric.axes)
    return replace(raw, states=tuple(replace(state, conditions=receipts[state.state]) for state in raw.states))


class _SampleEvidenceReads(DataStore):
    """Reuse decoded, read-only Core metric arrays for a single sample view."""

    def __init__(self, data: DataStore):
        super().__init__()
        self._source = data
        self._arrays: dict[Blob, np.ndarray] = {}

    def get(self, reference, codec=None):
        if codec is not _ARRAY or not isinstance(reference, Blob):
            return self._source.get(reference, codec)
        if reference not in self._arrays:
            self._arrays[reference] = self._source.get(reference, codec)
        return self._arrays[reference]


def _restore_sample_predictions(states: tuple[CoreStateRecord, ...], data: DataStore, directory: Path):
    predictions = []
    for state_index, state in enumerate(states):
        samples = []
        for sample_index, sample in enumerate(state.samples):
            path = None
            if sample.coordinates is not None:
                source = sample.coordinates.relative_path
                if (not isinstance(source, Path) or source.name in {"", ".", ".."}
                        or source.parts != (source.name,)):
                    raise ValueError(f"{state.state!r} {sample.key}: invalid Core sample coordinate path")
                sample_directory = directory / f"state-{state_index}-sample-{sample_index}"
                sample_directory.mkdir()
                path = sample_directory / source.name
                path.write_bytes(data.get(sample.coordinates.content, NATIVE_STRUCTURE_BYTES_CODEC))
            metrics = tuple(Metric(row.name, data.get(row.values, _ARRAY), row.unit, row.axes)
                            for row in sample.metrics)
            samples.append(SamplePrediction(sample.key, path, metrics))
        predictions.append(StatePrediction(state.state, tuple(samples), state.selected))
    return tuple(predictions)


def bind_stored_sample_scores(scores, request_id, folds, states, data):
    """Materialize the original Core samples with the existing view lifetime."""
    from astrolabe.evaluators.evidence import bind_sample_loss_evidence, observe_evaluation_inputs

    observations = observe_evaluation_inputs(folds)
    coordinates = TemporaryDirectory(prefix="astrolabe-typed-samples-")
    try:
        predictions = _restore_sample_predictions(states, data, Path(coordinates.name))
        receipts = tuple(receipt for state in states for receipt in state.conditions)
        core = CoreEvaluation(request_id, scores, predictions, receipts)
        return bind_sample_loss_evidence(core, observations, coordinates=coordinates)
    except BaseException:
        coordinates.cleanup()
        raise


def _restore_typed_sample_scores(evidence: Evidence, data: DataStore, destination: Path):
    # Reuse the registered v1 Raw validation and its decoded arrays.
    reads = _SampleEvidenceReads(data)
    raw = read_typed_prediction(evidence, reads)
    return bind_stored_sample_scores(
        restore_scores(raw.scores, reads, destination), raw.request_id,
        read_typed_folding_inputs(reads, raw.folding), raw.states, reads,
    )


def _raw_artifact_identity(artifact: Artifact) -> Key:
    return key_for(("artifact/typed-prediction-raw/v1", artifact.candidate, artifact.occurrences,
                    artifact.sample, artifact.content, artifact.derived_from, artifact.inputs))


class NativeCorePredictionOperation(NativePredictionOperation):
    def _prepare(self, request: TypedPredictRequest):
        plain = PredictRequest(request.system, request.candidate, request.assemblies,
                               request.conditioning, request.sources, request.samples)
        prepared = super()._prepare(plain)
        data = self.bindings.data
        folding = self._blob_for_role(prepared, "folding-input", FOLDING_INPUT_CODEC)
        typed = data.put(TypedFoldingInputs(folding, request.core_conditions), TYPED_FOLDING_INPUT_CODEC)
        _load_folding_inputs(data, typed)
        inputs = manifest((*prepared.inputs.dependencies, Dependency("typed-folding-input", typed.identity)))
        return _make_prepared(request, inputs, (*prepared.references, typed), self.paid_boundary)

    def invoke(self, prepared) -> Evidence:
        request = prepared.request
        data = self.bindings.data
        folding = self._blob_for_role(prepared, "typed-folding-input", TYPED_FOLDING_INPUT_CODEC)
        runtime = self._blob_for_role(prepared, "runtime-config", _JSON)
        request_id = prepared.inputs.identity.digest
        with (self.bindings.activate(request.candidate), self._execution_lock, SCIENTIFIC_OWNER,
              TemporaryDirectory(prefix="astrolabe-core-attachments-") as directory):
            folds = _load_folding_inputs(data, folding, Path(directory))
            core = self.owner.get().evaluate_core(EvaluationRequest(folds, data.get(runtime, _JSON), request_id))
            if not isinstance(core, CoreEvaluation) or core.request_id != request_id:
                raise ValueError("Core reply does not match the issued request")
            if len(core.scores.names) != len(folds) or set(core.scores.names) != set(folds):
                raise ValueError("Core score states do not match the issued request")
            receipts = _check_receipts(folds, core.condition_receipts)
            states = _snapshot_predictions(data, folds, core.predictions, receipts)
            # Paths and arrays from live Core evidence are represented by the
            # versioned sample records above, never by mutable evaluator state.
            scores = copy(core.scores)
            vars(scores).pop("sample_loss_evidence", None)
            score_blob = snapshot_scores(scores, data)
            evidence = scores_to_evidence(
                scores, request.system, request.candidate, data,
                state=self.descriptor.alias, producer_label=self.descriptor.alias,
            )
        raw = data.put(TypedPredictionRaw(request_id, folding, runtime, score_blob, states),
                       TYPED_PREDICTION_RAW_CODEC)
        occurrences = tuple(row for row in request.system.occurrences if row.assembly in request.assemblies)
        sources = tuple(row.identity for row in request.sources)
        sample = request.samples[0]
        score_artifact = Artifact(
            key_for(("artifact/native-scores/v1", request.candidate.identity, occurrences,
                     sample, score_blob, prepared.inputs)),
            request.candidate.identity, occurrences, sample, score_blob, sources, prepared.inputs,
        )
        raw_artifact = replace(score_artifact, content=raw)
        raw_artifact = replace(raw_artifact, identity=_raw_artifact_identity(raw_artifact))
        result = Evidence(
            key_for(("evidence-pending/v1",)), request.candidate.identity,
            (*evidence.artifacts, score_artifact, raw_artifact), (),
            manifest((*evidence.inputs.dependencies, *prepared.inputs.dependencies)),
        )
        return result.with_measurements(evidence.measurements)

    def validate_result(self, prepared, evidence):
        # Runtime calls this before committing completion and again when
        # recovering the same slot. The issued proof comes from the caller.
        read_typed_prediction(evidence, self.bindings.data, issued_inputs=prepared.inputs)
        snapshot = native_score_artifact(evidence)
        request = prepared.request
        occurrences = tuple(row for row in request.system.occurrences if row.assembly in request.assemblies)
        if (snapshot.occurrences != occurrences
                or snapshot.derived_from != tuple(row.identity for row in request.sources)):
            raise ValueError("Typed prediction Raw does not match the issued occurrences or sources")


def make_typed_evaluator_operation(alias, factory, bindings, *, version, model_identity):
    """Build the public Runtime operation for explicit typed Core conditions."""
    base = make_evaluator_operation(alias, factory, bindings, version=version, model_identity=model_identity)
    codecs = (*base.reference_codecs, CORE_CONDITIONS_CODEC, TYPED_FOLDING_INPUT_CODEC,
              TYPED_PREDICTION_RAW_CODEC)
    descriptor = _describe_operation(
        alias, TypedPredictRequest, Evidence, version=version,
        implementation=(NativeCorePredictionOperation, _load_folding_inputs, _map_paths, _check_receipts,
                        _snapshot_predictions, read_typed_prediction, _raw_artifact_identity),
        model_identity=base.descriptor.identity,
        request_codec=TYPED_PREDICT_REQUEST_CODEC,
        paid_boundary="predict", reference_codecs=codecs,
    )
    operation = NativeCorePredictionOperation(
        descriptor, factory=factory, bindings=bindings, options={},
        configure=None, configure_identity=None, native_invoke=None, native_invoke_identity=None,
        supplemental_artifacts=None, supplemental_identity=None, model_identity=base.model_identity,
        owner=base.owner,
    )
    operation.reference_codecs = codecs
    return operation



def evaluate_live_core(evaluator, request: EvaluationRequest, *, sample_loss: bool = False) -> CoreEvaluation:
    """Execute one live Core request and retain native request/sample/dispatch binding.

    No sample is inferred from array order, filenames or equal sequences. The
    caller may project Scores only after consuming the complete Core receipt.
    """
    from astrolabe.evaluators.evidence import bind_sample_loss_evidence, observe_evaluation_inputs
    from astrolabe.evaluators.scores import Scores

    coordinates = TemporaryDirectory(prefix="astrolabe-sample-loss-") if sample_loss else None
    try:
        core = (evaluator.evaluate_core(request, sample_directory=Path(coordinates.name))
                if coordinates is not None else evaluator.evaluate_core(request))
        if not isinstance(core, CoreEvaluation) or core.request_id != request.request_id:
            raise ValueError("Core reply does not match the issued live request")
        if not isinstance(core.scores, Scores) or set(core.scores.names) != set(request.inputs):
            raise ValueError("Core reply states do not match the issued live request")
        _check_receipts(request.inputs, core.condition_receipts)
        from .native_flow import native_bind_live_scores

        if sample_loss:
            bind_sample_loss_evidence(core, observe_evaluation_inputs(request.inputs), coordinates=coordinates)
        native_bind_live_scores(core.scores, request.request_id)
        return core
    except BaseException:
        if coordinates is not None:
            coordinates.cleanup()
        raise


def evaluate_candidate_source(source, request: EvaluationRequest, *, step: int):
    """An empty evaluator selection is candidate evidence, not a model or sample."""
    from astrolabe.core.candidate_sources import sequence_candidate_scores
    if source is None:
        return sequence_candidate_scores(request.inputs)
    return source.read(request.inputs, request.runtime_config, step=step)
