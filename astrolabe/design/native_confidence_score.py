"""Assess committed AF3 confidence without opening a native prediction archive."""

from dataclasses import dataclass
from math import fsum, isfinite

from .native_confidence_prediction import (
    MATRIX_FREE_PREDICTION_RAW_CODEC,
    ConfidenceQuery,
    read_matrix_free_prediction,
)
from .native_core_prediction import CORE_CONDITIONS_CODEC, TYPED_FOLDING_INPUT_CODEC
from .native_prediction import FOLDING_INPUT_CODEC
from .native_scores import NATIVE_STRUCTURE_BYTES_CODEC
from .operations import FunctionOperation, _describe_operation
from .store import DataStore, JSONCodec, design_codec
from .types import AssessRequest, Assessment, Dependency, key_for, manifest


@dataclass(frozen=True)
class FrozenConfidenceTerm:
    state: str
    query: ConfidenceQuery
    weight: float


def make_frozen_af3_score_operation(
    alias: str, data: DataStore, *, terms: tuple[FrozenConfidenceTerm, ...],
) -> FunctionOperation[AssessRequest, Assessment]:
    """Use a weighted sum of exact per-state, equal-sample confidence means.

    Each weight applies to the frozen value in its published unit. Every
    declared query must be available for every sample of the specified state.
    """
    if not isinstance(terms, tuple) or not terms or any(
        not isinstance(term, FrozenConfidenceTerm)
        or type(term.state) is not str or not term.state
        or not isinstance(term.query, ConfidenceQuery)
        or type(term.weight) not in (int, float) or not isfinite(term.weight)
        for term in terms
    ):
        raise ValueError("Frozen AF3 Score requires state, query and finite weight for every term")
    queries = {}
    for term in terms:
        state_queries = queries.setdefault(term.state, [])
        if term.query in state_queries:
            raise ValueError(f"{term.state}: duplicate frozen confidence query {term.query}")
        state_queries.append(term.query)
    required = {state: tuple(state_queries) for state, state_queries in queries.items()}

    def score(request: AssessRequest) -> Assessment:
        if request.objective_revision != descriptor.identity:
            raise ValueError("Frozen AF3 Score objective does not match the registered terms")
        evidence = request.evidence
        if (evidence.evaluated_candidate != request.candidate.identity
                or evidence.with_measurements(()).identity != evidence.identity):
            raise ValueError("Frozen AF3 Score requires valid evidence for the assessed candidate")
        raw = read_matrix_free_prediction(evidence, data, required=required)
        if Dependency("system", request.candidate.system) not in evidence.inputs.dependencies:
            raise ValueError("Frozen AF3 Score evidence belongs to another System")

        means = {}
        for state in raw.states:
            for query in required.get(state.state, ()):
                values = [row.value for sample in state.samples for row in sample.coverage
                          if row.query == query]
                means[state.state, query] = fsum(values) / len(values)
        value = fsum(term.weight * means[term.state, term.query] for term in terms)
        if not isfinite(value):
            raise ValueError("Frozen AF3 Score objective is not finite")
        inputs = manifest((
            Dependency("evidence", evidence.identity),
            Dependency("objective", request.objective_revision),
            Dependency("history", request.history.revision),
            Dependency("confidence-plan", raw.plan_identity),
        ))
        return Assessment(evidence.identity, request.objective_revision, request.history.revision,
                          (value,), (), inputs)

    codecs = (design_codec, JSONCodec(), FOLDING_INPUT_CODEC, CORE_CONDITIONS_CODEC,
              TYPED_FOLDING_INPUT_CODEC, MATRIX_FREE_PREDICTION_RAW_CODEC, NATIVE_STRUCTURE_BYTES_CODEC)
    descriptor = _describe_operation(
        alias, AssessRequest, Assessment,
        version="astrolabe.design.frozen-af3-score/v1",
        implementation=(score, read_matrix_free_prediction),
        model_identity=key_for(terms),
        reference_codecs=codecs,
    )
    return FunctionOperation(descriptor, score, reference_codecs=codecs)
