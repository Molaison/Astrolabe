"""Opt-in typed prediction for the shared refinement trial."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import fields
import inspect

from .native_core_prediction import CORE_CONDITIONS_CODEC, TypedPredictRequest
from .native_trial import RefinementTrial
from .types import AssessRequest, Blob, EvidenceUse, MeasureRequest, Scored, key_for


class TypedRefinementTrial(RefinementTrial):
    """Use a registered typed predictor with the existing refinement lifecycle.

    ``core_conditions`` comes from ``store_core_conditions``. A predictor may
    register a ``TypedPredictRequest`` subclass through its operation descriptor.
    Supply only that subclass's extra fields in ``request_fields``, for example
    ``{"contact_pae": plan}`` for the named PAE operation.
    """

    def __init__(self, system, *, predict, core_conditions: Blob,
                 request_fields: Mapping[str, object] | None = None, **trial_options):
        request_type = predict.descriptor.request_type
        if not issubclass(request_type, TypedPredictRequest):
            raise TypeError("TypedRefinementTrial requires a TypedPredictRequest operation")
        if not isinstance(core_conditions, Blob) or core_conditions.codec != CORE_CONDITIONS_CODEC.identity:
            raise TypeError("TypedRefinementTrial requires a stored CoreConditions blob")

        extra = deepcopy(dict(request_fields or {}))
        trial_fields = dict.fromkeys(field.name for field in fields(TypedPredictRequest))
        inspect.signature(request_type).bind(**trial_fields, **extra)

        super().__init__(system, predict=predict, **trial_options)
        self._request_type = request_type
        self._core_conditions = core_conditions
        self._request_fields = extra
        self.identity = key_for(("typed-refinement-trial/v1", self.identity,
            inspect.getsource(RefinementTrial), inspect.getsource(TypedRefinementTrial),
            core_conditions, extra))

    def _evaluate(self, label, candidate, sample, runtime):
        request = self._request_type(
            system=self.system, candidate=candidate, assemblies=self.assemblies,
            conditioning=(), sources=self.sources, samples=(sample,),
            core_conditions=self._core_conditions, **deepcopy(self._request_fields),
        )
        evidence = runtime.call(label + "/predict", self.predict, request)
        if self.measure is not None:
            evidence = runtime.call(label + "/measure", self.measure,
                MeasureRequest(self.system, candidate,
                    (EvidenceUse(evidence, "current", candidate.identity),), ()))
        assessment = runtime.call(label + "/assess", self.assess,
            AssessRequest(candidate, evidence, runtime.history, self.assess.descriptor.identity))
        return Scored(candidate, evidence, assessment)
