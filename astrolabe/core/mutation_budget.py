"""Mutation budgets count independent mutable sites, resolved at proposal time."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Literal


_PROPOSAL_ALLOCATION = ContextVar("astrolabe_proposal_allocation", default=None)


@contextmanager
def proposal_allocation(alias, budget):
    """Bind legacy native preparation to this request's allocated site quota."""
    token = _PROPOSAL_ALLOCATION.set((alias, budget))
    try:
        yield
    finally:
        _PROPOSAL_ALLOCATION.reset(token)


@dataclass(frozen=True)
class MutationBudget:
    unit: Literal["count", "fraction"]
    value: int | float

    @classmethod
    def parse(cls, raw_value) -> "MutationBudget":
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float, str)):
            raise TypeError("mutation_num must be a non-negative integer, percentage string, or 'all'")
        value = raw_value.strip() if isinstance(raw_value, str) else raw_value
        if value == "all":
            return cls("fraction", 1.0)
        if isinstance(value, int):
            if value < 0:
                raise ValueError("mutation_num must be finite and non-negative")
            return cls("count", value)
        percentage = isinstance(value, str) and value.endswith("%")
        try:
            number = float(value[:-1].strip() if percentage else value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid mutation_num: {raw_value!r}") from exc
        if not math.isfinite(number) or number < 0:
            raise ValueError("mutation_num must be finite and non-negative")
        if percentage:
            if number > 100:
                raise ValueError("mutation_num percentage must be between 0% and 100%")
            return cls("fraction", number / 100)
        if not number.is_integer():
            raise ValueError("mutation_num count must be an integer")
        return cls("count", int(number))

    def resolve(self, mutable_sites: int) -> int:
        if self.unit == "count":
            return int(self.value)
        if self.value == 0 or mutable_sites == 0:
            return 0
        return max(1, round(mutable_sites * self.value))


def count_mutable_sites(protomer_pool, *, segments=None) -> int:
    """Count shared Segment positions once and exclude protected occurrences."""
    eligible = set()
    protected = set()
    for protomer in protomer_pool.values():
        kind = getattr(protomer, "type", None)
        kind = getattr(kind, "value", kind)
        if kind is not None and kind not in {"p", "r", "d", "protein", "rna", "dna"}:
            continue
        mask = getattr(protomer, "mutable_mask", None)
        if mask is None:
            length = getattr(protomer, "mutable_length", None)
            if length is None:
                length = len(protomer.sequence)
            eligible.update((id(protomer), pos) for pos in range(length))
            continue
        ptms = getattr(protomer, "ptm_dict", {}) or {}
        slices = getattr(protomer, "components_slices", ())
        components = getattr(protomer, "components", ())
        identities = getattr(protomer, "component_ids", ())
        if not slices:
            slices = (slice(0, len(mask)),)
        for index, region in enumerate(slices):
            if segments is not None and components:
                identity = id(segments[components[index]])
            elif identities:
                identity = identities[index]
            else:
                identity = (id(protomer), index)
            for pos in range(region.start, region.stop):
                key = (identity, pos - region.start)
                if mask[pos] and pos not in ptms:
                    eligible.add(key)
                else:
                    protected.add(key)
    return len(eligible - protected)


def resolve_mutation_num(raw_value, *, protomer_pool=None, segments=None) -> int | None:
    """Resolve a stage spec using the current mutable graph, without sampling."""
    if raw_value is None:
        return None
    budget = MutationBudget.parse(raw_value)
    if budget.unit == "count":
        return budget.resolve(0)
    if protomer_pool is None:
        from astrolabe.core.runtime_context import resolve_runtime_context

        context = resolve_runtime_context()
        protomer_pool = context.design_state.mutable_protomers or context.design_state.protomers
        segments = context.design_state.segments
    return budget.resolve(count_mutable_sites(protomer_pool, segments=segments))


def _allocated_count(total, weights, alias):
    fractions = {name: Fraction(str(weight)) for name, weight in weights.items()}
    weight_sum = sum(fractions.values())
    quotas = {name: total * weight / weight_sum for name, weight in fractions.items()}
    counts = {name: int(quota) for name, quota in quotas.items()}
    remaining = total - sum(counts.values())
    ranked = sorted(quotas, key=lambda name: quotas[name] - counts[name], reverse=True)
    return counts[alias] + int(alias in ranked[:remaining])


def stack_reference_constraints(mutator):
    """Read the reference budget bound to each binder by a completed mutator."""
    limit = getattr(mutator, "max_total_mutations", None)
    if limit is None:
        return
    from astrolabe.utils.mmcif_ids import int_id_to_str_id

    for name, record in mutator.last_mutation_telemetry["oligos"].items():
        chains = {int_id_to_str_id(index + 1): proto for index, proto in enumerate(name)}
        binder = record.get("binder_protomer") or chains[record["binder_chain"]]
        yield binder, mutator.reference_sequence, int(limit)


def exceeded_stack_reference_budget(constraints, sequence_for):
    for binder, reference, limit in constraints:
        sequence = sequence_for(binder)
        if len(sequence) != len(reference) or sum(a != b for a, b in zip(sequence, reference)) > limit:
            return binder, limit
    return None


def current_mutation_count(*, weight=1.0, alias=None, maximum=None, runtime=None,
                           unordered=False) -> int:
    """Read the active stage policy afresh, then apply its mutator allocation."""
    bound = _PROPOSAL_ALLOCATION.get()
    if bound is not None and alias == bound[0]:
        return bound[1] if maximum is None else min(bound[1], maximum)
    if runtime is None:
        from astrolabe.core.runtime_context import resolve_runtime_context

        context = resolve_runtime_context()
    else:
        context = (
            runtime.build_runtime_context()
            if callable(getattr(runtime, "build_runtime_context", None))
            else runtime
        )
    design_state = context.design_state
    current_run_state = context.current_run_state
    stage_manager = context.components.stage_manager
    raw_value = (
        stage_manager._resolve_stage_mutation_value()
        if stage_manager is not None
        else current_run_state.mutation_num
    )
    pool = design_state.mutable_protomers or design_state.protomers
    base_count = resolve_mutation_num(
        raw_value, protomer_pool=pool, segments=design_state.segments
    )
    if base_count is None:
        base_count = 0
    if stage_manager is not None:
        current_run_state.mutation_num = base_count
    weights = getattr(stage_manager, "current_mutator_weights", {}) if alias is not None else {}
    if alias in weights:
        if unordered:
            weights = dict(sorted(weights.items()))
        count = _allocated_count(base_count, weights, alias)
    else:
        if isinstance(weight, bool) or not math.isfinite(float(weight)) or float(weight) < 0:
            raise ValueError("mutation weight must be finite and non-negative")
        count = round(base_count * float(weight))
    if maximum is not None:
        count = min(count, maximum)
    return count
