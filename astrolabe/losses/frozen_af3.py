"""Read exact AF3 confidence queries from verified, configured Raw evidence.

Registered queries return one equal-sample mean per requested state. Their
quantity parameter can select a fraction or an angstrom-valued error, so the
registry unit remains unknown rather than assigning one unit to both.
"""

from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from math import fsum, isfinite

from astrolabe.design.native_confidence_prediction import (
    ConfidenceQuery, NamedContactPAE, _normalize_contact_plan,
)
from astrolabe.config.loss_config import resolve_sample_loss_selectors
from astrolabe.losses.base import loss_registry
from astrolabe.selectors.spec import resolve_selector_spec

_RAW = ContextVar("astrolabe_frozen_af3_score_request", default=None)


@contextmanager
def frozen_af3_score_context(raw, contacts, ipsae2, regions=None, mixed=None, mixed_summary=None):
    token = _RAW.set(({state.state: state for state in raw.states}, contacts, ipsae2, regions, mixed, mixed_summary))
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


def _mean_covered_values(values, *, context):
    """No covered samples is unavailable, not a zero confidence score."""
    if not values or any(value is None or not isfinite(value) for value in values):
        raise ValueError(f"{context}: frozen AF3 requires finite covered sample values")
    return fsum(values) / len(values)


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
    return _mean_covered_values(values, context=f"{state.state} {query}")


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
    return _mean_covered_values(values, context=f"{entry.state}/{entry.name} contact PAE")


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
    result_scope="object",
)
def frozen_af3_confidence(eval_result, quantity, chains=(), direction=None, reduction=None, cutoff=None):
    current = _RAW.get()
    if current is None:
        raise ValueError("frozen_af3_confidence requires scored, configured AF3 frozen Raw")
    states, _, ipsae2, *_ = current
    query = confidence_query(quantity, chains, direction, reduction, cutoff)
    return {name: covered_confidence(states[name], query, ipsae2) for name in eval_result.names}


def covered_region_ipsae2(regions, entry):
    from astrolabe.design.native_ipsae2_prediction import _pair_summary

    if regions is None or entry not in regions.plan:
        raise ValueError(f"{entry.state}/{entry.name}: frozen AF3 Raw does not cover this region IPSAE2 request")
    values = []
    for row in regions.rows:
        if (row.state, row.name) != (entry.state, entry.name):
            continue
        if entry.direction is None:
            best, minimum = _pair_summary(row.left_to_right, row.right_to_left)
            value = minimum if entry.quantity == "ipsae_min" else best
            reason = ", ".join(
                f"{name}: {direction.missing_reason}"
                for name, direction in (("left_to_right", row.left_to_right),
                                        ("right_to_left", row.right_to_left))
                if direction.score is None
            )
        else:
            direction = getattr(row, entry.direction)
            value = direction.ipae if entry.quantity == "ipae" else direction.score
            reason = direction.missing_reason or "the winning frame has zero eligible PAE entries"
        if value is None:
            raise ValueError(f"{entry.state}/{entry.name} {row.sample}: {entry.quantity} is unavailable: {reason}")
        values.append(value)
    return _mean_covered_values(values, context=f"{entry.state}/{entry.name} region IPSAE2")


@loss_registry.register(
    description="Equal-sample mean of a frozen AF3 standard-protein region IPSAE2 query",
    required_params=["quantity", "left", "right"], optional_params=["direction", "cutoff"],
    supports_oligomer_specific=True,
    result_scope="object",
)
def frozen_af3_region_ipsae2(eval_result, quantity, left, right, direction=None, cutoff=10.0, *, loss_alias):
    from astrolabe.design.native_region_ipsae2 import region_requests

    current = _RAW.get()
    if current is None:
        raise ValueError("frozen_af3_region_ipsae2 requires scored, configured AF3 frozen Raw")
    entries = region_requests(tuple(eval_result.names), loss_alias, left=left, right=right,
                              quantity=quantity, direction=direction, cutoff=cutoff)
    return {entry.state: covered_region_ipsae2(current[3], entry) for entry in entries}


def covered_mixed_ipsae2(mixed, entry):
    if mixed is None or entry not in mixed.plan:
        raise ValueError(f"{entry.state}/{entry.name}: frozen AF3 Raw does not cover this mixed IPSAE2 request")
    values = []
    for row in mixed.rows:
        if (row.state, row.name) != (entry.state, entry.name):
            continue
        result = row.result
        value = result.ipae if entry.quantity == "ipae" else result.score
        if value is None:
            reason = result.missing_reason or "the winning frame has zero eligible scored units"
            raise ValueError(f"{entry.state}/{entry.name} {row.sample}: {entry.quantity} is unavailable: {reason}")
        values.append(value)
    return _mean_covered_values(values, context=f"{entry.state}/{entry.name} mixed IPSAE2")


@loss_registry.register(
    description="Equal-sample mean of an explicit mixed AF3 IPSAE2 direction from frozen Raw",
    required_params=["quantity", "left", "right", "direction"], optional_params=["cutoff"],
    supports_oligomer_specific=True,
    result_scope="object",
)
def frozen_af3_mixed_ipsae2(eval_result, quantity, left, right, direction, cutoff=10.0, *, loss_alias):
    from astrolabe.design.native_mixed_ipsae2 import mixed_requests

    current = _RAW.get()
    if current is None:
        raise ValueError("frozen_af3_mixed_ipsae2 requires scored, configured AF3 frozen Raw")
    entries = mixed_requests(tuple(eval_result.names), loss_alias, left=left, right=right,
                             quantity=quantity, direction=direction, cutoff=cutoff)
    return {entry.state: covered_mixed_ipsae2(current[4], entry) for entry in entries}


def covered_mixed_summary(summary, entry):
    from astrolabe.design.native_mixed_ipsae2_summary import LEGACY_CONTACT_MIN, summary_source

    if summary is None or entry not in summary.plan:
        raise ValueError(f"{entry.state}/{entry.name}: frozen AF3 Raw does not cover this mixed IPSAE2 summary")
    values = []
    for row in summary.rows:
        address = row.left_to_right
        if (address.state, address.name) != (entry.state, entry.name):
            continue
        if entry.quantity == LEGACY_CONTACT_MIN:
            if row.legacy_contact_ipae_min is None:
                raise ValueError(f"{entry.state}/{entry.name} {address.sample}: no ligand heavy-atom contact within 5 Å")
            values.append(row.legacy_contact_ipae_min)
            continue
        source = summary_source(entry, row)
        if source is None:
            reason = ", ".join(
                f"{name}: {getattr(row, name).result.missing_reason}"
                for name in ("left_to_right", "right_to_left")
                if getattr(row, name).result.score is None
            )
            value = None
        else:
            result = getattr(row, source).result
            value = result.ipae if entry.quantity == "ipae" else result.score
            reason = f"{source}: {result.missing_reason or 'the winning frame has zero eligible scored units'}"
        if value is None:
            raise ValueError(f"{entry.state}/{entry.name} {address.sample}: {entry.quantity} is unavailable: {reason}")
        values.append(value)
    return _mean_covered_values(values, context=f"{entry.state}/{entry.name} mixed IPSAE2 summary")


@loss_registry.register(
    description="Equal-sample mean of a named mixed AF3 IPSAE2 pair or group from frozen Raw",
    required_params=["quantity", "left", "right"], optional_params=["direction", "cutoff"],
    supports_oligomer_specific=True,
    result_scope="object",
)
def frozen_af3_mixed_ipsae2_summary(eval_result, quantity, left, right, direction=None, cutoff=10.0, *, loss_alias):
    from astrolabe.design.native_mixed_ipsae2_summary import mixed_summary_requests

    current = _RAW.get()
    if current is None:
        raise ValueError("frozen_af3_mixed_ipsae2_summary requires scored, configured AF3 frozen Raw")
    entries = mixed_summary_requests(tuple(eval_result.names), loss_alias, left=left, right=right,
                                     quantity=quantity, direction=direction, cutoff=cutoff)
    return {entry.state: covered_mixed_summary(current[5], entry) for entry in entries}
