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
    ranking: list[dict] = field(default_factory=list)
    eligibility: list[dict] = field(default_factory=list)


class AtomicDraws:
    """Offer every sibling once; a finite placement bank must never cycle."""

    def __init__(self, rng):
        self.rng = rng
        self.orders = {}

    def next(self, result):
        size = len(result.atomic_samples)
        finite_bank = "placement_bank" in result.native_sampling
        if size == 1 and not finite_bank:
            return result.atomic_samples[0]
        if finite_bank and id(result) in self.orders and not self.orders[id(result)]:
            from astrolabe.design.proposal_rejection import CANDIDATES_EXHAUSTED, ProposalInfeasible

            error = ProposalInfeasible(CANDIDATES_EXHAUSTED, "vdM placement batch has no undrawn candidates")
            error.proposal_request = result.requests[-1]
            raise error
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
        _retain_claim(draw, claim)


def _retain_claim(draw, claim):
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


def _parent_confidence(base, scores):
    """Project the current parent's normalized pLDDT onto shared Segment sites."""
    by_site = {}
    for protomer, arrays in (scores.per_proto_scores or {}).items():
        if protomer not in base.sites or not arrays:
            continue
        sites = base.sites[protomer]
        matrix = np.asarray(arrays, dtype=float)
        if (matrix.ndim != 2 or matrix.shape[1] != len(sites)
                or not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix > 1).any()):
            raise ValueError("ranked_pool requires finite normalized parent pLDDT with mapped residue axes")
        for site, value in zip(sites, matrix.mean(axis=0), strict=True):
            by_site.setdefault(site, []).append(float(value))
    return {site: float(np.mean(values)) for site, values in by_site.items()}


def ranked_pool_draw(results, base, scores, rng, total, *, rank_by, temperature, weighted=False):
    """One stage-wide draw. Lower metric values rank first; no candidate is refolded here."""
    draw = Draw()
    if total == 0:
        return draw

    parent = _parent_confidence(base, scores) if rank_by != "entropy" else {}
    by_site = {}
    options = []

    def confidence(sites):
        if any(site not in parent for site in sites):
            if rank_by == "parent_plddt_when_available":
                return None
            raise ValueError("ranked_pool is missing parent pLDDT for an offered edit; no zero imputation")
        return float(np.mean([parent[site] for site in sites]))

    for result in results:
        if result.atomic_samples:
            for sample in result.atomic_samples:
                claim = _atomic_claim(result.alias, result.budget, sample, base)
                if claim.reconstruction:
                    raise ValueError("Ranked point-site budgets do not cover native reconstruction")
                if not claim.edits:
                    # No displacement sites to rank; report as a proposal
                    # result, but do not add a free mutation to the pool.
                    continue
                # A realized, indivisible placement has conditional entropy 0.
                # This is not an estimate of its native generator's entropy.
                options.append((0.0 if rank_by == "entropy" else confidence(claim.edits),
                                result.alias, claim, None, 1))
            continue

        concrete = {}
        for sample in result.samples:
            for site, residue in sample.items():
                concrete.setdefault(site, []).append(residue)
        for site, residue in result.committed.items():
            concrete[site] = [residue]
        for site in sorted(result.distributions.keys() | concrete.keys()):
            if site in base.protected or site not in base.before:
                raise ValueError("ranked_pool received an unknown or protected edit site")
            alphabet = list(get_aa_order(base.site_kind[site]))
            original = base.before[site]
            probabilities = result.distributions.get(site)
            if probabilities is not None:
                probabilities = np.asarray(probabilities, dtype=float)
                if (probabilities.shape != (len(alphabet),) or not np.isfinite(probabilities).all()
                        or (probabilities < 0).any() or probabilities.sum() <= 0):
                    raise ValueError("ranked_pool received invalid site probabilities")
                probabilities = probabilities / probabilities.sum()
                positive = probabilities[probabilities > 0]
                entropy = float(-np.sum(positive * np.log2(positive)))
                if result.entropy_cutoff is not None and entropy > result.entropy_cutoff and site not in concrete:
                    continue
            if site in concrete:
                frequencies = {}
                for residue in concrete[site]:
                    if residue != original:
                        frequencies[residue] = frequencies.get(residue, 0) + 1
            else:
                frequencies = {residue: float(prob) for residue, prob in zip(alphabet, probabilities, strict=True)
                               if residue != original and prob > 0}
            mass = sum(frequencies.values())
            if mass == 0:
                continue
            if probabilities is None:
                empirical = np.asarray(list(frequencies.values()), dtype=float) / mass
                entropy = float(-np.sum(empirical * np.log2(empirical)))
            metric = entropy / np.log2(len(alphabet)) if rank_by == "entropy" else confidence((site,))
            pool_size = int(mass) if site in concrete else 1
            by_site.setdefault(site, []).append((result.alias, metric,
                                                {aa: value / mass for aa, value in frequencies.items()}, pool_size))

    for site, arms in sorted(by_site.items()):
        # Legacy reduction normalizes aliases; explicit pool keeps supply mass.
        votes = {}
        for alias, value, frequencies, size in arms:
            weight = size * np.exp(max(-700.0, -value / temperature)) if weighted else 1 / len(arms)
            for residue, mass in frequencies.items():
                votes.setdefault(residue, {})[alias] = mass * weight
            if weighted:
                draw.eligibility.append({"alias": alias, "sites": [[site[0], site[1] + 1]],
                                         "metric": rank_by, "value": value, "pool_size": size,
                                         "weight": float(weight)})
        metrics = [metric for _, metric, _, _ in arms if metric is not None]
        options.append((float(np.mean(metrics)) if metrics else None, "", site, votes,
                        sum(sum(masses.values()) for masses in votes.values()) if weighted else 1))

    if weighted:
        for value, alias, claim, votes, size in options:
            if votes is None:
                draw.eligibility.append({"alias": alias,
                                         "sites": [[name, pos + 1] for name, pos in sorted(claim.edits)],
                                         "metric": rank_by, "value": value, "pool_size": size,
                                         "weight": float(size * np.exp(max(-700.0, -value / temperature)))})

    # With no comparable score, sample among the unranked options at the
    # same priority after measured options. Do not make up a pLDDT value.
    values = sorted({option[0] for option in options}, key=lambda value: (value is None, value or 0.0))
    ranks = {value: index + 1 for index, value in enumerate(values)}
    accepted = []
    used_aliases = set()
    remaining = total
    def fits(option):
        _, alias, item, votes, _ = option
        if votes is not None:
            return (remaining > 0 and item not in draw.edits
                    and any(not any(_row_conflicts(claim, item, aa) for claim in accepted) for aa in votes))
        return (alias not in used_aliases and len(item.edits) <= remaining
                and not set(item.edits) & draw.edits.keys()
                and not any(_row_conflicts(item, site, value) for site, value in draw.edits.items())
                and not any(_atomic_conflict(item, previous) for previous in accepted))

    while candidates := [option for option in options if fits(option)]:
        rank_array = np.asarray([ranks[option[0]] for option in candidates], dtype=float)
        weights = (np.asarray([option[4] * np.exp(max(-700.0, -option[0] / temperature))
                               if option[3] is None else option[4] for option in candidates])
                   if weighted else np.exp(-(rank_array - rank_array.min()) / temperature))
        if not np.isfinite(weights).all() or weights.sum() <= 0:
            raise ValueError("pool weights must have positive finite mass; increase rank_temperature")
        chosen_index = int(rng.choice(len(candidates), p=weights / weights.sum()))
        chosen = candidates[chosen_index]
        value, alias, item, votes, _ = chosen
        probability = float(weights[chosen_index] / weights.sum())
        if votes is None:
            _retain_claim(draw, item)
            accepted.append(item)
            used_aliases.add(alias)
            cost = len(item.edits)
            sources = [alias]
            sites = tuple(sorted(item.edits))
        else:
            available = {aa: masses for aa, masses in votes.items()
                         if not any(_row_conflicts(claim, item, aa) for claim in accepted)}
            letters = sorted(available)
            weights = np.asarray([sum(available[aa].values()) for aa in letters])
            residue = letters[int(rng.choice(len(letters), p=weights / weights.sum()))]
            draw.edits[item] = residue
            sources = sorted(available[residue])
            draw.sources[item] = sources
            cost = 1
            sites = (item,)
        remaining -= cost
        draw.ranking.append({"metric": rank_by, "value": value, "rank": ranks[value], "cost": cost,
                             "sites": [[name, pos + 1] for name, pos in sites], "sources": sources,
                             **({"probability": probability} if weighted else {})})
    return draw
