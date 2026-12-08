"""Publish frozen AF3 confidence without creating the legacy native archive."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from astrolabe.evaluators.contract import CoreEvaluation, EvaluationRequest

from .native_confidence_prediction import (
    MATRIX_FREE_PREDICTION_RAW_CODEC, NAMED_CONTACT_PAE_RAW_CODEC, NAMED_PAE_PREDICT_REQUEST_CODEC,
    MatrixFreePredictionRaw, NamedContactPAERaw, NamedPAEPredictRequest,
    NativeMatrixFreePredictionOperation, NativeNamedPAEPredictionOperation,
    _CONTACT_PLAN_VERSION, _JSON, _PLAN_VERSION, _default_plan, _freeze_named_contacts,
    _freeze_states, _named_contact_artifact, _raw_artifact_identity, make_matrix_free_af3_operation,
    make_named_pae_af3_operation,
)
from .native_core_prediction import TYPED_FOLDING_INPUT_CODEC, TYPED_PREDICT_REQUEST_CODEC, TypedPredictRequest, _load_folding_inputs
from .native_prediction import _make_prepared
from .operations import _describe_operation
from .owner import SCIENTIFIC_OWNER
from .types import Artifact, Dependency, Evidence, key_for, manifest


_ARCHIVE_POLICY = "astrolabe.design.af3-coordinates-and-frozen-confidence/v1"


class NativeArchiveFreePredictionOperation(NativeMatrixFreePredictionOperation):
    def _prepare(self, request):
        prepared = super()._prepare(request)
        inputs = manifest((*prepared.inputs.dependencies,
                           Dependency("confidence-archive-policy", key_for(_ARCHIVE_POLICY))))
        return _make_prepared(request, inputs, prepared.references, self.paid_boundary)

    def invoke(self, prepared):
        from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator

        request = prepared.request
        data = self.bindings.data
        folding = self._blob_for_role(prepared, "typed-folding-input", TYPED_FOLDING_INPUT_CODEC)
        runtime = self._blob_for_role(prepared, "runtime-config", _JSON)
        request_id = prepared.inputs.identity.digest
        with (self.bindings.activate(request.candidate), self._execution_lock, SCIENTIFIC_OWNER,
              TemporaryDirectory(prefix="astrolabe-af3-frozen-confidence-") as directory):
            inputs_and_coordinates = Path(directory)
            folds = _load_folding_inputs(data, folding, inputs_and_coordinates)
            plan = _default_plan(folds)
            evaluator = self.owner.get()
            if not isinstance(evaluator, AlphaFold3Evaluator):
                raise TypeError("Archive-free prediction requires the AF3 Core evaluator")
            evaluation = EvaluationRequest(folds, data.get(runtime, _JSON), request_id)
            coordinates = inputs_and_coordinates / "predicted-coordinates"
            coordinates.mkdir()
            core = evaluator.evaluate_core_for_frozen_confidence(evaluation, sample_directory=coordinates)
            if (not isinstance(core, CoreEvaluation) or core.request_id != request_id
                    or len(core.scores.names) != len(folds) or set(core.scores.names) != set(folds)):
                raise ValueError("AF3 Core reply does not match the issued request")
            states = _freeze_states(data, folds, plan, core)

        raw = data.put(MatrixFreePredictionRaw(
            request_id, folding, runtime, _PLAN_VERSION, key_for((_PLAN_VERSION, plan)), states,
        ), MATRIX_FREE_PREDICTION_RAW_CODEC)
        occurrences = tuple(row for row in request.system.occurrences if row.assembly in request.assemblies)
        artifact = Artifact(key_for(()), request.candidate.identity, occurrences, request.samples[0], raw,
                            tuple(row.identity for row in request.sources), prepared.inputs)
        artifact = replace(artifact, identity=_raw_artifact_identity(artifact))
        return Evidence(key_for(()), artifact.candidate, (artifact,), (), prepared.inputs).with_measurements(())


def make_archive_free_af3_operation(alias, factory, bindings, *, version, model_identity):
    """Build the explicit AF3 operation for coordinates and frozen confidence only."""
    from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator

    base = make_matrix_free_af3_operation(alias, factory, bindings, version=version, model_identity=model_identity)
    descriptor = _describe_operation(
        alias, TypedPredictRequest, Evidence, version=version,
        implementation=(NativeArchiveFreePredictionOperation,
                        AlphaFold3Evaluator.evaluate_core_for_frozen_confidence),
        model_identity=key_for((base.descriptor.identity, _ARCHIVE_POLICY)),
        request_codec=TYPED_PREDICT_REQUEST_CODEC, paid_boundary="predict", reference_codecs=base.reference_codecs,
    )
    operation = NativeArchiveFreePredictionOperation(
        descriptor, factory=factory, bindings=bindings, options={},
        configure=None, configure_identity=None, native_invoke=None, native_invoke_identity=None,
        supplemental_artifacts=None, supplemental_identity=None, model_identity=base.model_identity,
        owner=base.owner,
    )
    operation.reference_codecs = base.reference_codecs
    return operation


class NativeArchiveFreeNamedPAEPredictionOperation(
    NativeNamedPAEPredictionOperation, NativeArchiveFreePredictionOperation,
):
    # Add the archive policy to the base manifest before the named prepare
    # installs the normalized plan on the issued request.
    def invoke(self, prepared) -> Evidence:
        from astrolabe.core.runtime_context import resolve_runtime_context
        from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator

        request = prepared.request
        data = self.bindings.data
        folding = self._blob_for_role(prepared, "typed-folding-input", TYPED_FOLDING_INPUT_CODEC)
        runtime = self._blob_for_role(prepared, "runtime-config", _JSON)
        request_id = prepared.inputs.identity.digest
        with (self.bindings.activate(request.candidate), self._execution_lock, SCIENTIFIC_OWNER,
              TemporaryDirectory(prefix="astrolabe-af3-frozen-confidence-") as directory):
            inputs_and_coordinates = Path(directory)
            folds = _load_folding_inputs(data, folding, inputs_and_coordinates)
            plan = _default_plan(folds)
            evaluator = self.owner.get()
            if not isinstance(evaluator, AlphaFold3Evaluator):
                raise TypeError("Archive-free named prediction requires the AF3 Core evaluator")
            evaluation = EvaluationRequest(folds, data.get(runtime, _JSON), request_id)
            coordinates = inputs_and_coordinates / "predicted-coordinates"
            coordinates.mkdir()
            core = evaluator.evaluate_core_for_frozen_confidence(evaluation, sample_directory=coordinates)
            if (not isinstance(core, CoreEvaluation) or core.request_id != request_id
                    or len(core.scores.names) != len(folds) or set(core.scores.names) != set(folds)):
                raise ValueError("AF3 Core reply does not match the issued request")
            states = _freeze_states(data, folds, plan, core)
            rows = _freeze_named_contacts(
                request.contact_pae, folds, core, resolve_runtime_context().design_state.protomers
            )

        raw = data.put(MatrixFreePredictionRaw(
            request_id, folding, runtime, _PLAN_VERSION, key_for((_PLAN_VERSION, plan)), states,
        ), MATRIX_FREE_PREDICTION_RAW_CODEC)
        named = data.put(NamedContactPAERaw(raw, _CONTACT_PLAN_VERSION, request.contact_pae, rows),
                         NAMED_CONTACT_PAE_RAW_CODEC)
        occurrences = tuple(row for row in request.system.occurrences if row.assembly in request.assemblies)
        base = Artifact(key_for(()), request.candidate.identity, occurrences, request.samples[0], raw,
                        tuple(row.identity for row in request.sources), prepared.inputs)
        base = replace(base, identity=_raw_artifact_identity(base))
        return Evidence(key_for(()), base.candidate, (base, _named_contact_artifact(base, named)), (),
                        prepared.inputs).with_measurements(())


def make_archive_free_named_pae_af3_operation(alias, factory, bindings, *, version, model_identity):
    """Build the named Cα contact PAE operation using AF3's archive-free Core collection."""
    from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator

    base = make_named_pae_af3_operation(alias, factory, bindings, version=version, model_identity=model_identity)
    descriptor = _describe_operation(
        alias, NamedPAEPredictRequest, Evidence, version=version,
        implementation=(NativeArchiveFreeNamedPAEPredictionOperation, NativeArchiveFreePredictionOperation._prepare,
                        AlphaFold3Evaluator.evaluate_core_for_frozen_confidence),
        model_identity=key_for((base.descriptor.identity, _ARCHIVE_POLICY)),
        request_codec=NAMED_PAE_PREDICT_REQUEST_CODEC, paid_boundary="predict", reference_codecs=base.reference_codecs,
    )
    operation = NativeArchiveFreeNamedPAEPredictionOperation(
        descriptor, factory=factory, bindings=bindings, options={},
        configure=None, configure_identity=None, native_invoke=None, native_invoke_identity=None,
        supplemental_artifacts=None, supplemental_identity=None, model_identity=base.model_identity,
        owner=base.owner,
    )
    operation.reference_codecs = base.reference_codecs
    return operation
