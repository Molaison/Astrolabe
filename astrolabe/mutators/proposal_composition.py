"""Compose selected atomic samples without breaking sequence or geometry bindings."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from astrolabe.core.protomer_config_parser import get_aa_order
from astrolabe.mutators.proposal_contract import AtomicSample, Site, StructureProposal


@dataclass
class Draw:
    edits: dict[Site, str] = field(default_factory=dict)
    sources: dict[Site, list[str]] = field(default_factory=dict)
    reconstruction: dict[str, str] = field(default_factory=dict)
    structures: dict[str, dict[str, StructureProposal]] = field(default_factory=dict)
    generated: dict[str, dict] = field(default_factory=dict)
    handoff: dict = field(default_factory=dict)
    handoff_keys: list = field(default_factory=list)
    reference_constraints: list = field(default_factory=list)
    native_samples: dict = field(default_factory=dict)


class AtomicDraws:
    """Offer every sibling once before repeating an exhausted native bank."""

    def __init__(self, rng):
        self.rng = rng
        self.orders = {}

    def next(self, result):
        size = len(result.atomic_samples)
        if size == 1:
            return result.atomic_samples[0]
        order = self.orders.setdefault(id(result), [])
        if not order:
            order.extend(self.rng.permutation(size).tolist())
        return result.atomic_samples[order.pop()]


@dataclass(frozen=True)
class _AtomicClaim:
    alias: str
    sample: AtomicSample
    edits: dict[Site, str]
    reconstruction: dict[str, str]
    locked_segments: dict[str, str]


def _atomic_claim(alias, budget, sample, base):
    edits = {}
    reconstruction = {}
    for name, sequence in sample.segment_sequences.items():
        if name not in base.segment_sequences or not isinstance(sequence, str):
            raise ValueError(f"{alias!r}: missing Segment identity or invalid atomic sequence")
        before = base.segment_sequences[name]
        if sample.budget_kind == "bounded_reconstruction" and base.segments[name].length_bounds is not None:
            lower, upper = base.segments[name].length_bounds
            if (not lower <= len(sequence) <= upper or not set(sequence) <= set("ACDEFGHIKLMNPQRSTVWY")
                    or any(site[0] == name for site in base.protected)):
                raise ValueError(f"{alias!r}: invalid or protected bounded reconstruction of {name!r}")
            reconstruction[name] = sequence
        elif len(before) == len(sequence):
            edits.update({
                (name, index): new for index, (old, new) in enumerate(zip(before, sequence)) if old != new
            })
        else:
            raise ValueError(f"{alias!r}: length-changing sample lacks a bounded Segment")
    if sample.budget_kind not in {"point_sites", "bounded_reconstruction"}:
        raise ValueError(f"{alias!r}: unknown native budget semantics {sample.budget_kind!r}")
    if sample.budget_kind == "bounded_reconstruction" and not reconstruction:
        raise ValueError(f"{alias!r}: bounded reconstruction does not identify its replaced Segment")
    if len(edits) > budget:
        raise ValueError(f"{alias!r}: atomic native sample exceeds its point mutation allocation")
    sequences = base.apply(edits, reconstruction)
    values = {**sample.segment_sequences, **reconstruction}
    locked = dict(reconstruction)
    for assembly, bound in sample.structures.items():
        if (assembly != bound.assembly or alias != bound.producer or set(bound.sequences) != set(assembly)
                or not bound.matches(sequences) or not Path(bound.path).is_file()):
            raise ValueError(f"{alias!r}: source, geometry or sequence of atomic sample disagree")
        for name in bound.sequences:
            locked.update({segment: values.get(segment, base.segment_sequences[segment])
                           for segment in base.components[name]})
    if sample.generated.keys() - sample.structures.keys():
        raise ValueError(f"{alias!r}: generated records require matching bound geometry")
    return _AtomicClaim(alias, sample, edits, reconstruction, locked)


def _row_conflicts(claim, site, value):
    segment, position = site
    if segment in claim.reconstruction:
        return True
    if segment in claim.locked_segments:
        required = claim.locked_segments[segment][position]
    elif site in claim.edits:
        required = claim.edits[site]
    else:
        return False
    if isinstance(value, str):
        return value != required
    # A row with a distinct alternative must not silently become a hard edit
    # inside another model's joint sample.
    return any(letter != required and p > 0 for letter, p in value)


def _atomic_conflict(first, second):
    if (first.locked_segments.keys() & second.locked_segments.keys()
            and any(first.locked_segments[name] != second.locked_segments[name]
                    for name in first.locked_segments.keys() & second.locked_segments.keys())):
        return True
    if any(_row_conflicts(first, site, value) for site, value in second.edits.items()):
        return True
    if any(_row_conflicts(second, site, value) for site, value in first.edits.items()):
        return True
    for assembly in first.sample.structures.keys() & second.sample.structures.keys():
        if first.sample.structures[assembly].path != second.sample.structures[assembly].path:
            return True
    return False


def combine_atomic(draw, selected_samples, point_pools, base, rng):
    """Each alias draws a priority only when atomic claims need arbitration.

    A losing atomic claim contributes nothing. Lower-priority point proposals
    lose only conflicting sites. Among remaining point aliases, the ordinary
    equal-weight per-site rule still applies.
    """
    if not selected_samples:
        return
    claims = [_atomic_claim(alias, budget, sample, base) for alias, budget, sample in selected_samples]
    competitors = {}
    for site, aliases in point_pools.items():
        alphabet = get_aa_order(base.site_kind[site])
        for alias, value in aliases.items():
            if isinstance(value, np.ndarray):
                value = tuple(zip(alphabet, value, strict=True))
            competitors[site, alias] = value
    aliases = sorted({claim.alias for claim in claims} | {alias for _, alias in competitors})
    priority = dict(zip(aliases, rng.permutation(len(aliases)), strict=True)) if len(aliases) > 1 else dict.fromkeys(aliases, 0)
    accepted = []
    for claim in sorted(claims, key=lambda item: priority[item.alias]):
        if (any(_atomic_conflict(claim, prior) for prior in accepted)
                or any(alias != claim.alias and priority[alias] < priority[claim.alias]
                       and _row_conflicts(claim, site, value)
                       for (site, alias), value in competitors.items())):
            continue
        accepted.append(claim)
        for (site, alias), value in competitors.items():
            if _row_conflicts(claim, site, value):
                point_pools[site].pop(alias, None)
        for site, value in claim.edits.items():
            draw.edits[site] = value
            draw.sources.setdefault(site, []).append(claim.alias)
        draw.reconstruction.update(claim.reconstruction)
        if claim.sample.structures:
            draw.structures[claim.alias] = claim.sample.structures
        draw.generated.update(claim.sample.generated)
        draw.handoff.update(claim.sample.handoff)
        if claim.sample.handoff:
            draw.handoff_keys.append((claim.alias, id(claim.sample)))
        draw.reference_constraints.extend(claim.sample.reference_constraints)
        if claim.sample.native_metadata:
            draw.native_samples[claim.alias] = claim.sample.native_metadata
