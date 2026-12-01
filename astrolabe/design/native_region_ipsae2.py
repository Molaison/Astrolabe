"""Named standard-protein regions frozen against AF3 Core sample axes."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import isfinite

import numpy as np

from astrolabe.core.folding_input import ProteinChain
from astrolabe.evaluators.contract import CoordinateLabel, SampleKey
from astrolabe.losses.ipsae2 import ProteinDirection, protein_direction

from .store import DataclassCodec
from .types import Blob, Key, key_for


REGION_IPSAE2_LOSS = "frozen_af3_region_ipsae2"
_METHOD = "ipsae2-0.1.13-standard-protein"
_STANDARD_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
_NO_MASK = "AF3 Core sample did not publish a verified reference-frame validity mask"
_NO_FRAME = "No valid reference frame"


@dataclass(frozen=True)
class ProteinRegion:
    name: str
    chain: str
    start: int
    end: int


@dataclass(frozen=True)
class NamedProteinRegionIPSAE2:
    state: str
    name: str
    left: ProteinRegion
    right: ProteinRegion
    quantity: str
    direction: str | None = None
    cutoff: float = 10.0


@dataclass(frozen=True)
class RegionPairConfidence:
    state: str
    name: str
    sample: SampleKey
    # In native row order. None means the native mask was unavailable.
    left_frames: tuple[CoordinateLabel, ...] | None
    right_frames: tuple[CoordinateLabel, ...] | None
    left_to_right: ProteinDirection
    right_to_left: ProteinDirection


@dataclass(frozen=True)
class FrozenRegionIPSAE2:
    default_raw: Blob
    method: str
    plan_identity: Key
    plan: tuple[NamedProteinRegionIPSAE2, ...]
    rows: tuple[RegionPairConfidence, ...]


REGION_IPSAE2_CODEC = DataclassCodec(
    FrozenRegionIPSAE2, "astrolabe.design.frozen-af3-protein-region-ipsae2/v1",
    nested_types=(NamedProteinRegionIPSAE2, ProteinRegion, RegionPairConfidence,
                  ProteinDirection, SampleKey, CoordinateLabel),
)


def region_requests(states, name, *, left, right, quantity, direction=None, cutoff=10.0):
    def parse(spec):
        if not isinstance(spec, Mapping) or set(spec) != {"name", "chain", "start", "end"}:
            raise ValueError(f"loss {name!r}: each IPSAE2 region requires name, chain, start and end")
        return ProteinRegion(**spec)

    left, right = parse(left), parse(right)
    return normalize_region_plan(tuple(
        NamedProteinRegionIPSAE2(state, name, left, right, quantity, direction, cutoff)
        for state in states
    ), states)


def normalize_region_plan(entries, states):
    plan, named_regions = {}, {}
    for entry in entries:
        if (type(entry) is not NamedProteinRegionIPSAE2 or entry.state not in states
                or not isinstance(entry.name, str) or not entry.name.strip()):
            raise ValueError("Frozen region IPSAE2 requires a loss alias and an issued folding state")
        address = (entry.state, entry.name)
        if address in plan:
            raise ValueError(f"Duplicate frozen region IPSAE2 entry {address!r}")
        for region in (entry.left, entry.right):
            if (type(region) is not ProteinRegion
                    or not isinstance(region.name, str) or not region.name.strip()
                    or not isinstance(region.chain, str) or not region.chain.strip()
                    or type(region.start) is not int or type(region.end) is not int
                    or not 1 <= region.start <= region.end):
                raise ValueError(f"{address!r}: expected a named physical chain and 1-based inclusive protein bounds")
            if named_regions.setdefault((entry.state, region.name), region) != region:
                raise ValueError(f"{address!r}: inconsistent definition of region {region.name!r}")
        left, right = entry.left, entry.right
        if (left.name == right.name or (left.chain == right.chain
                and max(left.start, right.start) <= min(left.end, right.end))):
            raise ValueError(f"{address!r}: IPSAE2 requires two distinct, nonoverlapping regions")
        if (entry.quantity not in ("ipsae", "ipsae_min", "ipae")
                or entry.direction not in (None, "left_to_right", "right_to_left")
                or (entry.quantity == "ipae" and entry.direction is None)
                or (entry.quantity == "ipsae_min" and entry.direction is not None)):
            raise ValueError(f"{address!r}: invalid region IPSAE2 quantity or direction")
        if type(entry.cutoff) not in (int, float) or not isfinite(entry.cutoff) or entry.cutoff <= 0:
            raise ValueError(f"{address!r}: cutoff must be a finite positive number in angstroms")
        plan[address] = replace(entry, cutoff=float(entry.cutoff))
    return tuple(plan[address] for address in sorted(plan))


def validate_region_folds(plan, folds):
    for entry in plan:
        chains = {chain.id: chain for chain in folds[entry.state].chains}
        for region in (entry.left, entry.right):
            chain = chains.get(region.chain)
            interval = slice(region.start - 1, region.end)
            if (type(chain) is not ProteinChain or chain.ptms or region.end > len(chain.sequence)
                    or not set(chain.sequence[interval]) <= _STANDARD_AMINO_ACIDS):
                raise ValueError(
                    f"{entry.state}/{entry.name}: {region.name} must select complete standard-protein "
                    f"residues on physical chain {region.chain} within the issued folding input"
                )


def _axis_indices(axis, region):
    if axis.kind != "token" or axis.labels is None:
        raise ValueError("Region IPSAE2 requires verified native token axis labels")
    sites = set(range(region.start, region.end + 1))
    indices = tuple(index for index, label in enumerate(axis.labels)
                    if label.chain_id == region.chain and label.residue_index in sites)
    expected = {CoordinateLabel(region.chain, site) for site in sites}
    if len(indices) != len(expected) or {axis.labels[index] for index in indices} != expected:
        raise ValueError(f"Region {region.name!r} does not map uniquely to complete native protein residues")
    return indices


def _pair_axes(pae, entry):
    if pae is None or pae.unit != "angstrom" or len(pae.axes) != 2:
        raise ValueError("AF3 Core sample lacks a token PAE matrix in angstroms")
    return tuple((_axis_indices(axis, entry.left), _axis_indices(axis, entry.right)) for axis in pae.axes)


def _freeze_pair(entry, sample):
    metrics = {metric.name: metric for metric in sample.metrics}
    pae = metrics.get("full_pae")
    (left_rows, right_rows), (left_columns, right_columns) = _pair_axes(pae, entry)
    values = np.asarray(pae.values)
    if values.dtype.kind not in "iuf":
        raise ValueError("AF3 Core sample lacks numeric PAE values")
    mask = metrics.get("reference_frame_mask")
    frames = None if mask is None else np.asarray(mask.values)
    if mask is None or mask.unit != "boolean" or mask.axes != (pae.axes[0],) or frames.dtype != np.bool_:
        missing = ProteinDirection(None, None, None, None, None, _NO_MASK)
        return RegionPairConfidence(entry.state, entry.name, sample.key, None, None, missing, missing)

    def reduce_direction(rows, columns):
        labels = tuple(pae.axes[0].labels[index] for index in rows)
        selected_frames = frames[list(rows)]
        valid = tuple(label for label, keep in zip(labels, selected_frames, strict=True) if keep)
        direction = protein_direction(values[np.ix_(rows, columns)], selected_frames, labels, entry.cutoff)
        return valid, direction

    left_frames, forward = reduce_direction(left_rows, right_columns)
    right_frames, reverse = reduce_direction(right_rows, left_columns)
    return RegionPairConfidence(entry.state, entry.name, sample.key, left_frames, right_frames, forward, reverse)


def freeze_region_ipsae2(reference, plan, core):
    predictions = {state.state: state.samples for state in core.predictions}
    rows = []
    for entry in plan:
        for sample in predictions[entry.state]:
            try:
                rows.append(_freeze_pair(entry, sample))
            except ValueError as error:
                raise ValueError(f"{entry.state}/{entry.name} {sample.key}: {error}") from error
    return FrozenRegionIPSAE2(reference, _METHOD, key_for((_METHOD, plan)), plan, tuple(rows))


def _valid_direction(direction, frames, row_labels, column_count, cutoff):
    if frames is None or not frames:
        return (
            direction.frame is direction.score is direction.count is direction.ipae is direction.d0 is None
            and direction.missing_reason == (_NO_MASK if frames is None else _NO_FRAME)
        )
    valid_frames = set(frames)
    return (
        frames == tuple(label for label in row_labels if label in valid_frames)
        and direction.frame in frames and direction.missing_reason is None
        and type(direction.count) is int and 0 <= direction.count <= column_count
        and type(direction.score) is float and isfinite(direction.score) and 0 <= direction.score <= 1
        and direction.d0 is not None and isfinite(direction.d0) and direction.d0 >= 2.0
        and (direction.ipae is None and direction.score == 0 if direction.count == 0
             else direction.score > 0 and direction.ipae is not None
             and isfinite(direction.ipae) and 0 <= direction.ipae <= cutoff)
    )


def validate_region_ipsae2(frozen, reference, base, folds):
    plan = normalize_region_plan(frozen.plan, folds)
    if (frozen.default_raw != reference or frozen.method != _METHOD or not plan
            or frozen.plan != plan or frozen.plan_identity != key_for((_METHOD, plan))):
        raise ValueError("Frozen region IPSAE2 does not match its issued plan and AF3 Raw")
    validate_region_folds(plan, folds)
    samples = {state.state: state.samples for state in base.states}
    expected = tuple((entry, sample) for entry in plan for sample in samples[entry.state])
    if tuple((row.state, row.name, row.sample) for row in frozen.rows) != tuple(
        (entry.state, entry.name, sample.key) for entry, sample in expected
    ):
        raise ValueError("Frozen region IPSAE2 has missing, duplicate or misordered sample coverage")
    for row, (entry, sample) in zip(frozen.rows, expected, strict=True):
        pae = sample.domains.get("full_pae")
        (left_rows, right_rows), (left_columns, right_columns) = _pair_axes(pae, entry)
        labels = pae.axes[0].labels
        residues = sample.domains.get("residue_plddt")
        selected = {labels[index] for index in (*left_rows, *right_rows)}
        if (pae.shape != tuple(len(axis.labels) for axis in pae.axes)
                or residues is None or len(residues.axes) != 1 or residues.axes[0].kind != "residue"
                or not selected <= set(residues.axes[0].labels or ())):
            raise ValueError(f"{row.state}/{row.name} {row.sample}: regions disagree with the sample coordinates")
        if ((row.left_frames is None) != (row.right_frames is None)
                or not _valid_direction(row.left_to_right, row.left_frames,
                                        tuple(labels[index] for index in left_rows), len(right_columns), entry.cutoff)
                or not _valid_direction(row.right_to_left, row.right_frames,
                                        tuple(labels[index] for index in right_rows), len(left_columns), entry.cutoff)):
            raise ValueError(f"{row.state}/{row.name} {row.sample}: invalid frozen region direction proof")
