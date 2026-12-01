"""AF3 prediction with frozen IPSAE2 direction proofs and no native archive."""

from dataclasses import dataclass, replace
from itertools import combinations
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from astrolabe.evaluators.contract import CoordinateLabel, CoreEvaluation, EvaluationRequest, SampleKey
from astrolabe.losses.ipsae2 import ProteinDirection, protein_direction

from .native_archive_free_prediction import NativeArchiveFreePredictionOperation, make_archive_free_af3_operation
from .native_confidence_prediction import (
    MATRIX_FREE_PREDICTION_RAW_CODEC, MatrixFreePredictionRaw, _JSON, _PLAN_VERSION,
    _chain_indices, _default_plan, _freeze_states, _raw_artifact_identity, read_matrix_free_prediction,
)
from .native_core_prediction import TYPED_FOLDING_INPUT_CODEC, TYPED_PREDICT_REQUEST_CODEC, TypedPredictRequest, _load_folding_inputs
from .native_prediction import _make_prepared
from .operations import _describe_operation
from .owner import SCIENTIFIC_OWNER
from .store import DataclassCodec
from .types import Artifact, Blob, Dependency, Evidence, key_for, manifest


_METHOD = "astrolabe.design.af3-standard-protein-ipsae2-0.1.13/v1"
_CUTOFF = 10.0
_MISSING_MASK = "AF3 Core sample did not publish a verified reference-frame validity mask"


@dataclass(frozen=True)
class ProteinPairConfidence:
    state: str
    sample: SampleKey
    left_chain: str
    right_chain: str
    left_to_right: ProteinDirection
    right_to_left: ProteinDirection
    ipsae: float | None
    ipsae_min: float | None


@dataclass(frozen=True)
class FrozenProteinIPSAE2:
    default_raw: Blob
    method: str
    cutoff: float
    pairs: tuple[ProteinPairConfidence, ...]


PROTEIN_IPSAE2_CODEC = DataclassCodec(
    FrozenProteinIPSAE2, "astrolabe.design.frozen-af3-protein-ipsae2/v1",
    nested_types=(ProteinPairConfidence, ProteinDirection, SampleKey, CoordinateLabel),
)


_PLAN = Dependency("protein-ipsae2-plan", key_for((_METHOD, _CUTOFF)))


def _pair_summary(forward, reverse):
    scores = [direction.score for direction in (forward, reverse) if direction.score is not None]
    return max(scores, default=None), min(scores) if len(scores) == 2 else None


def _protein_sample_pairs(state, sample, lengths):
    metrics = {metric.name: metric for metric in sample.metrics}
    chain_pairs = tuple(combinations(sorted(lengths), 2))
    if not chain_pairs:
        return

    try:
        pae = metrics.get("full_pae")
        mask = metrics.get("reference_frame_mask")
        if (pae is None or pae.unit != "angstrom" or len(pae.axes) != 2
                or any(axis.kind != "token" for axis in pae.axes)):
            raise ValueError("AF3 Core sample lacks a token PAE matrix in angstroms")
        values = np.asarray(pae.values)
        if not (np.issubdtype(values.dtype, np.floating) or np.issubdtype(values.dtype, np.integer)):
            raise ValueError("AF3 Core sample lacks numeric PAE values")
        if (mask is None or mask.unit != "boolean" or mask.axes != (pae.axes[0],)
                or np.asarray(mask.values).dtype != np.bool_):
            raise ValueError(_MISSING_MASK)
        frames = np.asarray(mask.values)
        rows_by_chain, columns_by_chain = (
            {chain: _chain_indices(axis, chain, range(1, length + 1))
             for chain, length in lengths.items()}
            for axis in pae.axes
        )
    except ValueError as error:
        missing = ProteinDirection(None, None, None, None, None, str(error))
        for left, right in chain_pairs:
            yield ProteinPairConfidence(state, sample.key, left, right, missing, missing, None, None)
        return

    labels = pae.axes[0].labels
    for left, right in chain_pairs:
        directions = []
        for reference, scored in ((left, right), (right, left)):
            rows, columns = rows_by_chain[reference], columns_by_chain[scored]
            try:
                direction = protein_direction(
                    values[np.ix_(rows, columns)], frames[rows],
                    tuple(labels[index] for index in rows), _CUTOFF,
                )
            except ValueError as error:
                direction = ProteinDirection(None, None, None, None, None, str(error))
            directions.append(direction)
        forward, reverse = directions
        yield ProteinPairConfidence(state, sample.key, left, right, forward, reverse, *_pair_summary(forward, reverse))


def _addon(base, content):
    return replace(base, content=content, identity=key_for((PROTEIN_IPSAE2_CODEC.identity, base.identity, content)))


def _valid_direction(direction, domain, reference, scored):
    if direction.score is None:
        return (
            direction.frame is direction.ipae is direction.count is direction.d0 is None
            and bool(direction.missing_reason)
        )
    if domain is None or domain.unit != "angstrom" or tuple(axis.kind for axis in domain.axes) != ("token", "token"):
        return False
    rows, columns = domain.axes
    return (
        rows.labels is not None and columns.labels is not None
        and direction.frame in rows.labels and direction.frame.chain_id == reference
        and direction.missing_reason is None
        and type(direction.count) is int
        and 0 <= direction.count <= sum(label.chain_id == scored for label in columns.labels)
        and isfinite(direction.score) and 0 <= direction.score <= 1
        and direction.d0 is not None and isfinite(direction.d0) and direction.d0 >= 2.0
        and (direction.ipae is None and direction.score == 0 if direction.count == 0
             else direction.ipae is not None and isfinite(direction.ipae) and 0 <= direction.ipae <= _CUTOFF)
    )


def read_protein_ipsae2(evidence, data, *, issued_inputs=None):
    """Read state/sample/chain-pair coverage from committed matrix-free evidence."""
    default = read_matrix_free_prediction(evidence, data, issued_inputs=issued_inputs)
    base, = (row for row in evidence.artifacts if row.content.codec == MATRIX_FREE_PREDICTION_RAW_CODEC.identity)
    addons = [row for row in evidence.artifacts if row.content.codec == PROTEIN_IPSAE2_CODEC.identity]
    if len(addons) != 1:
        raise ValueError("Evidence requires one frozen AF3 protein IPSAE2 addendum")
    artifact, = addons
    raw = data.get(artifact.content, PROTEIN_IPSAE2_CODEC)
    if (artifact != _addon(base, artifact.content) or raw.default_raw != base.content
            or raw.method != _METHOD or raw.cutoff != _CUTOFF or _PLAN not in base.inputs.dependencies):
        raise ValueError("Frozen AF3 protein IPSAE2 does not match its issued plan and Raw")
    expected = {
        (state.state, sample.key, *row.query.chains): sample.domains.get("full_pae")
        for state in default.states for sample in state.samples for row in sample.coverage
        if row.query.quantity == "ipsae_min"
    }
    for pair in raw.pairs:
        address = (pair.state, pair.sample, pair.left_chain, pair.right_chain)
        if address not in expected:
            raise ValueError(f"Unexpected or duplicate protein IPSAE2 pair {address!r}")
        domain = expected.pop(address)
        if (not _valid_direction(pair.left_to_right, domain, pair.left_chain, pair.right_chain)
                or not _valid_direction(pair.right_to_left, domain, pair.right_chain, pair.left_chain)
                or (pair.ipsae, pair.ipsae_min) != _pair_summary(pair.left_to_right, pair.right_to_left)):
            raise ValueError(f"Invalid frozen protein IPSAE2 pair {address!r}")
    if expected:
        raise ValueError("Frozen protein IPSAE2 pair coverage is incomplete")
    return raw


class NativeProteinIPSAE2Operation(NativeArchiveFreePredictionOperation):
    def _prepare(self, request):
        prepared = super()._prepare(request)
        inputs = manifest((*prepared.inputs.dependencies, _PLAN))
        return _make_prepared(request, inputs, prepared.references, self.paid_boundary)

    def invoke(self, prepared):
        from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator

        request = prepared.request
        data = self.bindings.data
        folding = self._blob_for_role(prepared, "typed-folding-input", TYPED_FOLDING_INPUT_CODEC)
        runtime = self._blob_for_role(prepared, "runtime-config", _JSON)
        request_id = prepared.inputs.identity.digest
        with (self.bindings.activate(request.candidate), self._execution_lock, SCIENTIFIC_OWNER,
              TemporaryDirectory(prefix="astrolabe-af3-protein-ipsae2-") as directory):
            input_root = Path(directory)
            folds = _load_folding_inputs(data, folding, input_root)
            plan = _default_plan(folds)
            evaluator = self.owner.get()
            if not isinstance(evaluator, AlphaFold3Evaluator):
                raise TypeError("Frozen protein IPSAE2 requires the AF3 Core evaluator")
            evaluation = EvaluationRequest(folds, data.get(runtime, _JSON), request_id)
            coordinates = input_root / "predicted-coordinates"
            coordinates.mkdir()
            core = evaluator.evaluate_core_for_frozen_confidence(evaluation, sample_directory=coordinates)
            if (not isinstance(core, CoreEvaluation) or core.request_id != request_id
                    or len(core.scores.names) != len(folds) or set(core.scores.names) != set(folds)):
                raise ValueError("AF3 Core reply does not match the issued request")
            states = _freeze_states(data, folds, plan, core)
            pairs = tuple(
                pair for state in core.predictions for sample in state.samples
                for pair in _protein_sample_pairs(
                    state.state, sample, {chain.id: len(chain.sequence) for chain in folds[state.state].chains},
                )
            )

        raw = data.put(MatrixFreePredictionRaw(
            request_id, folding, runtime, _PLAN_VERSION, key_for((_PLAN_VERSION, plan)), states,
        ), MATRIX_FREE_PREDICTION_RAW_CODEC)
        occurrences = tuple(row for row in request.system.occurrences if row.assembly in request.assemblies)
        artifact = Artifact(key_for(()), request.candidate.identity, occurrences, request.samples[0], raw,
                            tuple(row.identity for row in request.sources), prepared.inputs)
        artifact = replace(artifact, identity=_raw_artifact_identity(artifact))
        ipsae2 = data.put(FrozenProteinIPSAE2(raw, _METHOD, _CUTOFF, pairs), PROTEIN_IPSAE2_CODEC)
        return Evidence(key_for(()), artifact.candidate, (artifact, _addon(artifact, ipsae2)), (),
                        prepared.inputs).with_measurements(())

    def validate_result(self, prepared, evidence):
        read_protein_ipsae2(evidence, self.bindings.data, issued_inputs=prepared.inputs)
        default_evidence = replace(evidence, artifacts=tuple(
            row for row in evidence.artifacts if row.content.codec == MATRIX_FREE_PREDICTION_RAW_CODEC.identity
        ))
        super().validate_result(prepared, default_evidence)


def make_archive_free_protein_ipsae2_af3_operation(alias, factory, bindings, *, version, model_identity):
    """Register the explicit IPSAE2 operation for whole, unmodified protein chains."""
    base = make_archive_free_af3_operation(alias, factory, bindings, version=version, model_identity=model_identity)
    codecs = (*base.reference_codecs, PROTEIN_IPSAE2_CODEC)
    descriptor = _describe_operation(
        alias, TypedPredictRequest, Evidence, version=version,
        implementation=(NativeProteinIPSAE2Operation, _protein_sample_pairs, protein_direction,
                        _pair_summary, _addon, read_protein_ipsae2, _valid_direction),
        model_identity=key_for((base.descriptor.identity, _PLAN)),
        request_codec=TYPED_PREDICT_REQUEST_CODEC, paid_boundary="predict", reference_codecs=codecs,
    )
    operation = NativeProteinIPSAE2Operation(
        descriptor, factory=factory, bindings=bindings, options={},
        configure=None, configure_identity=None, native_invoke=None, native_invoke_identity=None,
        supplemental_artifacts=None, supplemental_identity=None, model_identity=base.model_identity,
        owner=base.owner,
    )
    operation.reference_codecs = codecs
    return operation
