"""Named mixed AF3 IPSAE2 summaries backed by two frozen native directions."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

from astrolabe.evaluators.contract import CoordinateLabel, SampleKey
from astrolabe.losses.ipsae2 import ProteinDirection

from .native_mixed_ipsae2 import (
    MixedDirectionRow, MixedIPSAE2Query, MolecularSelection,
    _freeze_direction, _molecular_pair, _parse_selections, _validate_direction_row,
    normalize_mixed_plan,
)
from .store import DataclassCodec
from .types import Blob, Key, key_for


SUMMARY_IPSAE2_LOSS = "frozen_af3_mixed_ipsae2_summary"
_METHOD = "ipsae2-0.1.13-named-molecular-summaries"
_TYPE_ORDER = ("prot", "nuc", "lig", "ion")
_FORWARD, _REVERSE = "left_to_right", "right_to_left"


@dataclass(frozen=True)
class NamedMolecularSide:
    name: str
    members: tuple[MolecularSelection, ...]
    group: bool


@dataclass(frozen=True)
class MixedSummaryQuery:
    state: str
    name: str
    left: NamedMolecularSide
    right: NamedMolecularSide
    quantity: str
    direction: str | None
    cutoff: float


@dataclass(frozen=True)
class MixedSummaryRow:
    canonical_direction: str | None  # None means IPSAE uses the maximum.
    left_to_right: MixedDirectionRow
    right_to_left: MixedDirectionRow


@dataclass(frozen=True)
class FrozenMixedSummary:
    default_raw: Blob
    method: str
    plan_identity: Key
    plan: tuple[MixedSummaryQuery, ...]
    rows: tuple[MixedSummaryRow, ...]


MIXED_SUMMARY_CODEC = DataclassCodec(
    FrozenMixedSummary, "astrolabe.design.frozen-af3-mixed-ipsae2-summary/v1",
    nested_types=(MixedSummaryQuery, NamedMolecularSide, MolecularSelection, MixedSummaryRow,
                  MixedDirectionRow, ProteinDirection, SampleKey, CoordinateLabel),
)


def mixed_summary_requests(states, name, *, left, right, quantity, direction=None, cutoff=10.0):
    def parse(spec):
        if not isinstance(spec, Mapping) or "name" not in spec:
            raise ValueError(f"loss {name!r}: each summary side requires a name and a chain or members")
        grouped = set(spec) == {"name", "members"}
        points = spec["members"] if grouped else [{key: value for key, value in spec.items() if key != "name"}]
        return NamedMolecularSide(spec["name"], _parse_selections(points, name), grouped)

    left, right = parse(left), parse(right)
    return normalize_mixed_summary_plan(tuple(
        MixedSummaryQuery(state, name, left, right, quantity, direction, cutoff) for state in states
    ), states)


def _direction_request(entry, direction):
    return MixedIPSAE2Query(entry.state, entry.name, entry.left.members, entry.right.members,
                           "ipsae", direction, entry.cutoff)


def normalize_mixed_summary_plan(entries, states):
    plan, named_sides = {}, {}
    for entry in entries:
        if type(entry) is not MixedSummaryQuery:
            raise ValueError("Frozen mixed IPSAE2 summary requires a named pair")
        address = (entry.state, entry.name)
        if (entry.quantity not in ("ipsae", "ipsae_min", "ipae")
                or (entry.quantity == "ipae" and entry.direction not in (_FORWARD, _REVERSE))
                or (entry.quantity != "ipae" and entry.direction is not None)):
            raise ValueError(f"{address!r}: summary requires ipsae or ipsae_min without direction, "
                             "or ipae with an explicit direction")
        for side in (entry.left, entry.right):
            if (type(side) is not NamedMolecularSide or not isinstance(side.name, str) or not side.name.strip()
                    or type(side.group) is not bool or type(side.members) is not tuple
                    or (len(side.members) < 2 if side.group else len(side.members) != 1)):
                raise ValueError(f"{address!r}: each side needs a named object or a named group of at least two members")
        direction, = normalize_mixed_plan((_direction_request(entry, _FORWARD),), states)
        if address in plan or entry.left.name == entry.right.name:
            raise ValueError(f"{address!r}: summary requires a unique query and two distinct object names")
        left = replace(entry.left, members=direction.left)
        right = replace(entry.right, members=direction.right)
        for side in (left, right):
            if named_sides.setdefault((entry.state, side.name), side) != side:
                raise ValueError(f"{address!r}: conflicting definition of molecular object {side.name!r}")
        plan[address] = replace(entry, left=left, right=right, cutoff=direction.cutoff)
    return tuple(plan[address] for address in sorted(plan))


def _canonical_direction(entry, fold):
    left, right = _molecular_pair(entry.left.members, entry.right.members, fold)
    if entry.left.group or entry.right.group:
        return None
    # A non-group side is a single whole chain or a complete interval on one chain.
    left_type = next(iter(left.values()))[0]
    right_type = next(iter(right.values()))[0]
    if left_type == right_type:
        return None
    return _FORWARD if _TYPE_ORDER.index(left_type) < _TYPE_ORDER.index(right_type) else _REVERSE


def validate_mixed_summary_folds(plan, folds):
    for entry in plan:
        try:
            _canonical_direction(entry, folds[entry.state])
        except ValueError as error:
            raise ValueError(f"{entry.state}/{entry.name}: {error}") from error


def freeze_mixed_summary(reference, plan, folds, core):
    predictions = {state.state: state.samples for state in core.predictions}
    rows = []
    for entry in plan:
        fold = folds[entry.state]
        canonical = _canonical_direction(entry, fold)
        forward, reverse = (_direction_request(entry, direction) for direction in (_FORWARD, _REVERSE))
        for sample in predictions[entry.state]:
            try:
                rows.append(MixedSummaryRow(canonical, _freeze_direction(forward, fold, sample),
                                            _freeze_direction(reverse, fold, sample)))
            except ValueError as error:
                raise ValueError(f"{entry.state}/{entry.name} {sample.key}: {error}") from error
    return FrozenMixedSummary(reference, _METHOD, key_for((_METHOD, plan)), plan, tuple(rows))


def validate_mixed_summary(frozen, reference, base, folds):
    plan = normalize_mixed_summary_plan(frozen.plan, folds)
    if (frozen.default_raw != reference or frozen.method != _METHOD or not plan
            or frozen.plan != plan or frozen.plan_identity != key_for((_METHOD, plan))):
        raise ValueError("Frozen mixed IPSAE2 summary does not match its issued plan and AF3 Raw")
    samples = {state.state: state.samples for state in base.states}
    expected = tuple((entry, sample) for entry in plan for sample in samples[entry.state])
    if len(frozen.rows) != len(expected):
        raise ValueError("Frozen mixed IPSAE2 summary has incomplete sample coverage")
    for row, (entry, sample) in zip(frozen.rows, expected, strict=True):
        fold = folds[entry.state]
        if type(row) is not MixedSummaryRow or row.canonical_direction != _canonical_direction(entry, fold):
            raise ValueError(f"{entry.state}/{entry.name} {sample.key}: invalid mixed IPSAE2 summary rule")
        _validate_direction_row(row.left_to_right, _direction_request(entry, _FORWARD), sample, fold)
        _validate_direction_row(row.right_to_left, _direction_request(entry, _REVERSE), sample, fold)


def summary_source(entry, row):
    """Return the selected direction, or None when a max/min has no valid result."""
    if entry.quantity == "ipae":
        return entry.direction
    forward, reverse = row.left_to_right.result.score, row.right_to_left.result.score
    if entry.quantity == "ipsae_min":
        if forward is None or reverse is None:
            return None
        return _FORWARD if forward <= reverse else _REVERSE
    if row.canonical_direction is not None:
        return row.canonical_direction
    if reverse is not None and (forward is None or reverse > forward):
        return _REVERSE
    return _FORWARD if forward is not None else None
