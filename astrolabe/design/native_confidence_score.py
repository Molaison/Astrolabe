"""Assess committed AF3 confidence without opening a native prediction archive."""

from dataclasses import dataclass
from math import fsum, isfinite

from .native_confidence_prediction import (
    MATRIX_FREE_PREDICTION_RAW_CODEC,
    NAMED_CONTACT_PAE_RAW_CODEC,
    ConfidenceQuery,
    NamedContactPAE,
    _CONTACT_PLAN_ROLE,
    read_matrix_free_prediction,
    read_named_contact_pae,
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


@dataclass(frozen=True)
class FrozenNamedContactPAETerm:
    query: NamedContactPAE
    weight: float


def make_frozen_named_af3_score_operation(
    alias: str, data: DataStore, *, named_terms: tuple[FrozenNamedContactPAETerm, ...],
    terms: tuple[FrozenConfidenceTerm, ...] = (),
) -> FunctionOperation[AssessRequest, Assessment]:
    """Score exact named PAE entries and optional default confidence queries.

    Each term applies its weight to the equal-sample mean in the frozen unit.
    """
    if not isinstance(named_terms, tuple) or not named_terms or any(
        not isinstance(term, FrozenNamedContactPAETerm)
        or type(term.query) is not NamedContactPAE
        or type(term.query.state) is not str or not term.query.state
        or type(term.query.name) is not str or not term.query.name.strip()
        for term in named_terms
    ):
        raise ValueError("Frozen named AF3 Score requires named contact PAE plan entries")
    if not isinstance(terms, tuple) or any(
        not isinstance(term, FrozenConfidenceTerm)
        or type(term.state) is not str or not term.state
        or not isinstance(term.query, ConfidenceQuery)
        for term in terms
    ):
        raise ValueError("Frozen default confidence terms require a state and query")
    if any(type(term.weight) not in (int, float) or not isfinite(term.weight)
           for term in (*terms, *named_terms)):
        raise ValueError("Frozen AF3 Score requires finite weights")

    named_queries = tuple(term.query for term in named_terms)
    if len({(query.state, query.name) for query in named_queries}) != len(named_queries):
        raise ValueError("Duplicate named contact PAE Score entry")
    queries = {}
    for term in terms:
        state_queries = queries.setdefault(term.state, [])
        if term.query in state_queries:
            raise ValueError(f"{term.state}: duplicate frozen confidence query {term.query}")
        state_queries.append(term.query)
    required = {state: tuple(state_queries) for state, state_queries in queries.items()}

    def score(request: AssessRequest) -> Assessment:
        if request.objective_revision != descriptor.identity:
            raise ValueError("Frozen named AF3 Score objective does not match the registered terms")
        evidence = request.evidence
        if (evidence.evaluated_candidate != request.candidate.identity
                or evidence.with_measurements(()).identity != evidence.identity):
            raise ValueError("Frozen named AF3 Score requires valid evidence for the assessed candidate")
        if Dependency("system", request.candidate.system) not in evidence.inputs.dependencies:
            raise ValueError("Frozen named AF3 Score evidence belongs to another System")

        named = read_named_contact_pae(evidence, data, required=named_queries)
        raw = read_matrix_free_prediction(evidence, data, required=required)
        default_means = {}
        for state in raw.states:
            for query in required.get(state.state, ()):
                values = [row.value for sample in state.samples for row in sample.coverage if row.query == query]
                default_means[state.state, query] = fsum(values) / len(values)
        weighted = [term.weight * default_means[term.state, term.query] for term in terms]
        for term in named_terms:
            values = [row.value for row in named.rows if (row.state, row.name) == (term.query.state, term.query.name)]
            weighted.append(term.weight * (fsum(values) / len(values)))
        value = fsum(weighted)
        if not isfinite(value):
            raise ValueError("Frozen named AF3 Score objective is not finite")

        named_plan = next(row for row in evidence.inputs.dependencies if row.role == _CONTACT_PLAN_ROLE)
        inputs = manifest((
            Dependency("evidence", evidence.identity),
            Dependency("objective", request.objective_revision),
            Dependency("history", request.history.revision),
            Dependency("confidence-plan", raw.plan_identity),
            named_plan,
        ))
        return Assessment(evidence.identity, request.objective_revision, request.history.revision,
                          (value,), (), inputs)

    codecs = (design_codec, JSONCodec(), FOLDING_INPUT_CODEC, CORE_CONDITIONS_CODEC,
              TYPED_FOLDING_INPUT_CODEC, MATRIX_FREE_PREDICTION_RAW_CODEC, NAMED_CONTACT_PAE_RAW_CODEC,
              NATIVE_STRUCTURE_BYTES_CODEC)
    descriptor = _describe_operation(
        alias, AssessRequest, Assessment,
        version="astrolabe.design.frozen-named-af3-score/v1",
        implementation=(score, read_named_contact_pae, read_matrix_free_prediction),
        model_identity=key_for((terms, named_terms)),
        reference_codecs=codecs,
    )
    return FunctionOperation(descriptor, score, reference_codecs=codecs)
