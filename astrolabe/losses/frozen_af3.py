"""Read exact AF3 confidence queries from verified, configured Raw evidence."""

from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Sequence
from math import fsum, isfinite

from astrolabe.design.native_confidence_prediction import ConfidenceQuery
from astrolabe.losses.base import loss_registry

_RAW = ContextVar("astrolabe_frozen_af3_score_request", default=None)


@contextmanager
def frozen_af3_score_context(raw):
    token = _RAW.set({state.state: state for state in raw.states})
    try:
        yield
    finally:
        _RAW.reset(token)


def confidence_query(quantity, chains=(), direction=None, reduction=None, cutoff=None):
    if not isinstance(quantity, str) or not quantity:
        raise ValueError("Frozen AF3 confidence needs a nonempty quantity")
    if not isinstance(chains, Sequence) or isinstance(chains, str) or not all(
        isinstance(chain, str) and chain for chain in chains
    ):
        raise ValueError("Frozen AF3 chains must be a sequence of physical chain IDs")
    if cutoff is not None and (type(cutoff) not in (int, float) or not isfinite(cutoff) or cutoff <= 0):
        raise ValueError("Frozen AF3 cutoff must be a finite positive value")
    return ConfidenceQuery(quantity, tuple(chains), direction, reduction, cutoff)


def covered_confidence(state, query):
    values = []
    for sample in state.samples:
        row = next((row for row in sample.coverage if row.query == query), None)
        if row is None:
            raise ValueError(f"{state.state}: frozen AF3 Raw does not cover {query}")
        if row.missing_reason is not None:
            raise ValueError(f"{state.state} {sample.key} {query}: {row.missing_reason}")
        values.append(row.value)
    return fsum(values) / len(values)


@loss_registry.register(
    description="Equal-sample mean of an exact frozen AF3 query in its published unit",
    required_params=["quantity"], optional_params=["chains", "direction", "reduction", "cutoff"],
    supports_oligomer_specific=True,
)
def frozen_af3_confidence(eval_result, quantity, chains=(), direction=None, reduction=None, cutoff=None):
    states = _RAW.get()
    if states is None:
        raise ValueError("frozen_af3_confidence requires scored, configured AF3 frozen Raw")
    query = confidence_query(quantity, chains, direction, reduction, cutoff)
    return {name: covered_confidence(states[name], query) for name in eval_result.names}
