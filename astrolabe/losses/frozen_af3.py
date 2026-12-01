"""Read exact AF3 confidence queries from verified, configured Raw evidence."""

from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from math import fsum, isfinite

from astrolabe.design.native_confidence_prediction import (
    ConfidenceQuery, NamedContactPAE, _normalize_contact_plan,
)
from astrolabe.loss_config import resolve_sample_loss_selectors
from astrolabe.losses.base import loss_registry
from astrolabe.selectors.spec import resolve_selector_spec

_RAW = ContextVar("astrolabe_frozen_af3_score_request", default=None)


@contextmanager
def frozen_af3_score_context(raw, contacts, ipsae2):
    token = _RAW.set(({state.state: state for state in raw.states}, contacts, ipsae2))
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


def _protein_direction_value(pair, query):
    if query.direction is None:
        return getattr(pair, query.quantity), None
    direction = (
        pair.left_to_right if query.chains[0] == pair.left_chain else pair.right_to_left
    )
    return (direction.ipae if query.quantity == "ipae" else direction.score), direction.missing_reason


def covered_confidence(state, query, ipsae2=None):
    use_ipsae2 = ipsae2 is not None and query.quantity in {"ipsae", "ipsae_min", "ipae"}
    pairs = {}
    if use_ipsae2:
        chain_pair = tuple(sorted(query.chains))
        pairs = {pair.sample: pair for pair in ipsae2.pairs if pair.state == state.state
                 and (pair.left_chain, pair.right_chain) == chain_pair}
    values = []
    for sample in state.samples:
        row = next((row for row in sample.coverage if row.query == query), None)
        if row is None:
            raise ValueError(f"{state.state}: frozen AF3 Raw does not cover {query}")
        value, reason = row.value, row.missing_reason
        if use_ipsae2 and sample.key in pairs:
            value, reason = _protein_direction_value(pairs[sample.key], query)
        if value is None:
            raise ValueError(
                f"{state.state} {sample.key} {query}: {reason or 'required IPSAE2 value is unavailable'}"
            )
        values.append(value)
    return fsum(values) / len(values)


def contact_requests(states, name, options):
    if options.get("contact_method") != "ca":
        raise ValueError(f"loss {name!r}: frozen AF3 contact_pae requires contact_method: ca")
    _, selectors = resolve_sample_loss_selectors("contact_pae", options)
    left, right = (resolve_selector_spec(selectors[side]) for side in ("left", "right"))
    cutoff = options.get("cutoff")
    return _normalize_contact_plan(tuple(
        NamedContactPAE(
            name=name, state=state, left=left, right=right, direction=options["direction"],
            reduction=options["reduction"], cutoff=8.0 if cutoff is None else cutoff,
            direction_reduction=options.get("direction_reduction"),
        )
        for state in states
    ), states)


def covered_contact_pae(contacts, entry):
    if contacts is None or entry not in contacts.plan:
        raise ValueError(f"{entry.state}/{entry.name}: frozen AF3 Raw does not cover this contact PAE request")
    values = [row.value for row in contacts.rows if (row.state, row.name) == (entry.state, entry.name)]
    return fsum(values) / len(values)


def frozen_contact_scores(names, alias, options):
    current = _RAW.get()
    if current is None:
        return None
    if not alias:
        raise ValueError("Frozen AF3 contact_pae requires a configured loss alias")
    entries = contact_requests(tuple(names), alias, options)
    return {entry.state: covered_contact_pae(current[1], entry) for entry in entries}


@loss_registry.register(
    description="Equal-sample mean of an exact frozen AF3 query in its published unit",
    required_params=["quantity"], optional_params=["chains", "direction", "reduction", "cutoff"],
    supports_oligomer_specific=True,
)
def frozen_af3_confidence(eval_result, quantity, chains=(), direction=None, reduction=None, cutoff=None):
    current = _RAW.get()
    if current is None:
        raise ValueError("frozen_af3_confidence requires scored, configured AF3 frozen Raw")
    states, _, ipsae2 = current
    query = confidence_query(quantity, chains, direction, reduction, cutoff)
    return {name: covered_confidence(states[name], query, ipsae2) for name in eval_result.names}
