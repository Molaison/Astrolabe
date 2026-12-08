"""Compose selected atomic samples without breaking sequence or geometry bindings."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path

import numpy as np

from astrolabe.core.protomer_config_parser import get_aa_order
from astrolabe.mutators.proposal_contract import (
    AtomicSample, RealizedPointPlan, Site, StructureProposal, probability_entropy,
)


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
    alias_plans: list[dict] = field(default_factory=list)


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
        raise ValueError(f"{alias!r}: atomic native sample exceeds its point mutation budget")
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
    if site in claim.edits:
        return True
    if segment in claim.locked_segments:
        required = claim.locked_segments[segment][position]
    else:
        return False
    return value != required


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


def combine_atomic(draw, selected_samples, point_pools, base, rng, *, total=None):
    """Use one random alias priority to arbitrate indivisible claims.

    A losing atomic claim contributes nothing. Lower-priority point proposals
    lose only conflicting sites. Point proposals already contain realized edits.
    """
    if not selected_samples:
        return
    claims = [_atomic_claim(alias, budget, sample, base) for alias, budget, sample in selected_samples]
    competitors = {(site, alias): residue
                   for site, aliases in point_pools.items() for alias, residue in aliases.items()}
    aliases = sorted({claim.alias for claim in claims} | {alias for _, alias in competitors})
    priority = dict(zip(aliases, rng.permutation(len(aliases)), strict=True)) if len(aliases) > 1 else dict.fromkeys(aliases, 0)
    accepted = []
    for claim in sorted(claims, key=lambda item: priority[item.alias]):
        if ((total is not None and len(draw.edits.keys() | claim.edits.keys()) > total)
                or any(_atomic_conflict(claim, prior) for prior in accepted)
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


def proposal_entropy(row):
    return float(probability_entropy(row))


def _probability_row(result, base, site):
    if site not in base.before or site in base.protected:
        raise ValueError(f"{result.alias!r}: unknown or protected probability site {site!r}")
    row = np.asarray(result.distributions[site], dtype=float)
    alphabet = get_aa_order(base.site_kind[site])
    if (row.shape != (len(alphabet),) or not np.isfinite(row).all()
            or (row < 0).any() or not np.isclose(row.sum(), 1.0, rtol=1e-5, atol=1e-7)):
        raise ValueError(f"{result.alias!r}: invalid probabilities at {site!r}")
    return row / row.sum()


class _RejectionSampleChoice:
    """One frozen window for this prepared batch, one existing choice per draw."""

    def __init__(self, results, base, total):
        from astrolabe.core.runtime_context import resolve_runtime_context
        from astrolabe.design.decision_policy import rejection_supply_binding

        self.binding = rejection_supply_binding()
        self.probabilities = None
        if self.binding is None:
            return
        if len(results) != 1:
            raise ValueError("rejection_penalty requires exactly one concrete-sample producer")
        result, = results
        if (len(result.samples) < 2 or result.distributions or result.committed
                or result.atomic_samples or result.structures or result.entropy_cutoff is not None
                or len(result.requests) != 1):
            raise ValueError("rejection_penalty requires multiple complete native samples "
                             "from one request without distributions, geometry or filtering")
        self.request_id = result.requests[0].get("request_id")
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("rejection_penalty requires a real native request_id")
        components = resolve_runtime_context().components
        decisions = components.decisions
        stage = components.stage_manager.current_stage
        self.counts = []
        self.matches = []
        self.parent_plan = None
        def decision_sequences(sequences):
            # Decisions uses molecule-type-prefixed protomer names (pA/rB/...).
            return {f"{base.protomers[name].type.value}{name}": sequence
                    for name, sequence in sequences.items()}

        for sample in result.samples:
            if len(sample) > result.budget or total is None or len(sample) > total:
                raise ValueError("rejection_penalty cannot trim a complete native sample to budget")
            if any(site not in base.before or site in base.protected
                   or residue not in set(get_aa_order(base.site_kind[site])) | {"X"}
                   for site, residue in sample.items()):
                raise ValueError("rejection_penalty sample has an invalid or protected edit")
            plan = decisions.sequence_plan(decision_sequences(base.apply(sample)), stage=stage)
            if (plan is None or plan["parent_sequences"] != tuple(sorted(decision_sequences(base.sequences).items()))
                    or plan["mutators"] != (result.alias,)):
                raise ValueError("rejection_penalty lacks an authentic same-parent complete-plan binding")
            self.parent_plan = {key: value for key, value in plan.items()
                                if key != "candidate_sequences"}
            matched = [item["assessment_id"] for item in self.binding["history"]
                       if item["deterministic_rejection"] is True and not item["accepted"]
                       and item["sequence_plan"] == plan]
            self.matches.append(matched)
            self.counts.append(len(matched))
        decay = self.binding["policy"]["decay"]
        # Shift log weights before exponentiation; even very large lambda must
        # leave at least one finite nonzero weight. No plan is discarded.
        with np.errstate(over="ignore", under="ignore"):
            weights = np.exp(-decay * (np.asarray(self.counts, dtype=float) - min(self.counts)))
        self.probabilities = weights / weights.sum()

    def choose(self, result, rng, draw):
        if self.binding is None:
            return int(rng.integers(len(result.samples)))
        # Uniform weights preserve the pre-existing integer draw and RNG use.
        uniform = len(set(self.counts)) == 1
        index = (int(rng.integers(len(result.samples))) if uniform else
                 int(rng.choice(len(result.samples), p=self.probabilities)))
        draw.native_samples[result.alias] = {
            "request_id": self.request_id, "sample_index": index,
            "rejection_penalty": {
                **self.binding, "parent_plan": self.parent_plan,
                "counts": self.counts, "matched_assessments": self.matches,
                "probabilities": self.probabilities.tolist(),
                "selection": "uniform" if uniform else "weighted",
            },
        }
        return index


def realize_point_plan(result, base, rng, rows, excluded, *, sample_index, draw_index):
    """Finish this alias's original sampling rule, without any other alias."""
    sampled = {} if sample_index is None else dict(result.samples[sample_index])
    sampled.update(result.committed)
    if len(sampled) > result.budget:
        raise ValueError(f"{result.alias!r}: concrete proposal exceeds its mutation budget")
    base.apply(sampled)
    concrete_sites = set(sampled)
    sampled = {site: residue for site, residue in sampled.items() if residue != base.before[site]}
    blocked = [site for site in sorted(sampled) if excluded(site)]
    for site in blocked:
        del sampled[site]
    available = []
    for site, row in rows.items():
        if site in concrete_sites:
            continue
        alphabet = get_aa_order(base.site_kind[site])
        if not row[alphabet != base.before[site]].any():
            continue
        if excluded(site):
            blocked.append(site)
            continue
        available.append((proposal_entropy(row), float(rng.random()), site, row))
    if blocked:
        logging.getLogger(__name__).warning(
            "Mutator %r excluded independent sites: entropy exceeds %s nats at %s",
            result.alias, result.entropy_cutoff, sorted(blocked),
        )
    available.sort(key=lambda item: (item[0], item[1], item[2]))
    for _, _, site, row in available[:max(0, result.budget - len(sampled))]:
        alphabet = get_aa_order(base.site_kind[site])
        residue = str(alphabet[int(rng.choice(len(row), p=row))])
        if residue != base.before[site]:
            sampled[site] = residue
    for site, residue in sorted(sampled.items()):
        alphabet = set(get_aa_order(base.site_kind[site])) | {"X"}
        if residue not in alphabet:
            raise ValueError(f"{result.alias!r}: unexpected sampled identity {residue!r} at {site!r}")
    return RealizedPointPlan(
        result.alias, result.budget, sampled,
        {site: rows[site] for site in sampled if site in rows},
        frozenset(result.committed),
        result.requests, result.realization, draw_index, sample_index,
    )


def realized_pool_draw(results, base, rng, atomic_draws, *, total=None, draw_index=None):
    """Realize each alias independently, then arbitrate overlapping edits.

    Entropy is measured in nats from this alias's supplied sampling row.
    Missing rows never become zero-entropy evidence for a concrete sample.
    A point-site atomic sample applies the cutoff only to its realized edits.
    """
    if not results:
        # Zero budgets and skipped Selectors have no native sample to choose.
        # Preserve their empty draw without binding feedback or consuming RNG.
        return Draw()
    if not hasattr(atomic_draws, "rejection_choice"):
        atomic_draws.rejection_choice = _RejectionSampleChoice(results, base, total)
    draw = Draw()
    pools = {}
    selected_samples = []
    plans = []
    for result in sorted(results, key=lambda item: item.alias):
        cutoff = result.entropy_cutoff
        if cutoff is not None and (not np.isfinite(cutoff) or cutoff < 0):
            raise ValueError(f"{result.alias!r}: entropy_cutoff must be finite non-negative nats")
        rows = {site: _probability_row(result, base, site) for site in sorted(result.distributions)}
        if cutoff is not None and result.budget > 0 and not rows:
            raise ValueError(f"{result.alias!r}: entropy_cutoff requires real sampling probabilities; none were supplied")

        def excluded(site):
            if cutoff is None:
                return False
            if site not in rows:
                raise ValueError(f"{result.alias!r}: entropy_cutoff requires sampling probabilities at {site!r}")
            return proposal_entropy(rows[site]) > cutoff

        if result.atomic_samples:
            sample = atomic_draws.next(result)
            claim = _atomic_claim(result.alias, result.budget, sample, base)
            if cutoff is not None and claim.reconstruction:
                raise ValueError(f"{result.alias!r}: entropy_cutoff lacks mapped reconstruction probabilities")
            blocked = [site for site in sorted(claim.edits) if excluded(site)]
            if blocked:
                logging.getLogger(__name__).warning(
                    "Mutator %r rejected its whole joint sample: entropy exceeds %s nats at %s",
                    result.alias, cutoff, blocked,
                )
                continue
            selected_samples.append((result.alias, result.budget, sample))
            continue

        sample_index = None
        if result.samples:
            sample_index = atomic_draws.rejection_choice.choose(result, rng, draw)
        plans.append(realize_point_plan(
            result, base, rng, rows, excluded, sample_index=sample_index, draw_index=draw_index,
        ))

    # No probability rows cross this boundary: conflicts consume actual plans.
    for plan in plans:
        draw.alias_plans.append(plan.payload(base))
        for site, residue in sorted(plan.edits.items()):
            pools.setdefault(site, {})[plan.alias] = residue
            row = plan.probabilities.get(site)
            if row is not None:
                draw.eligibility.append({
                    "alias": plan.alias, "sites": [[site[0], site[1] + 1]],
                    "entropy_nats": proposal_entropy(row), "residue": residue,
                    "sampling_probability": float(row[list(get_aa_order(base.site_kind[site])).index(residue)])
                    if residue != "X" else None,
                })

    combine_atomic(draw, selected_samples, pools, base, rng, total=total)
    sites = sorted(site for site, by_alias in pools.items() if by_alias)
    remaining = len(sites) if total is None else max(0, total - len(draw.edits))
    if len(sites) > remaining:
        sites = [sites[int(index)] for index in rng.choice(len(sites), size=remaining, replace=False)]
    for site in sorted(sites):
        by_alias = pools[site]
        aliases = sorted(by_alias)
        alias = aliases[int(rng.integers(len(aliases)))] if len(aliases) > 1 else aliases[0]
        draw.edits[site] = by_alias[alias]
        draw.sources[site] = [alias]
    return draw
