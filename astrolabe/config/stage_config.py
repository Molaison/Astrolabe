"""Import-cheap stage configuration semantics shared with preflight."""

import math

from astrolabe.core.mutation_budget import resolve_mutation_num
from astrolabe.config.expression_typecheck import BOOLEAN, NUMBER, SCALAR, STRING

STAGE_EXPRESSIONS = frozenset({
    "weighted_score_expression", "acceptance_gate", "acceptance_threshold",
    "early_stopping", "prefix_early_stopping", "_entrance",
})
STAGE_EXPRESSION_TYPES = {
    "weighted_score_expression": SCALAR,
    "acceptance_threshold": SCALAR,
    **dict.fromkeys(("acceptance_gate", "early_stopping", "prefix_early_stopping", "_entrance"), (BOOLEAN,)),
}
DECISION_EXPRESSION_PREFIXES = ("previous_", "delta_")
DECISION_EXPRESSION_TYPES = {
    **dict.fromkeys(("stage_entry", "acceptance_gate_passed", "reference_gate_active",
                     "transition_consistency_gate_score", "transition_consistency_gate_threshold",
                     "transition_consistency_gate_passed", "transition_consistency_gate_attempt"), NUMBER),
    **dict.fromkeys(("transition_consistency_gate_source_stage", "transition_consistency_gate_target_stage"), STRING),
}


def split_stage_oligos(oligos):
    """Decode the stage's names, ignored complexes and negative designs."""
    names, ignored, negative = [], [], []
    for item in oligos:
        if item.startswith("-"):
            item = item[1:]
            negative.append(item)
        elif item.startswith("~"):
            item = item[1:]
            ignored.append(item)
        names.append(item)
    return names, ignored, negative


def active_structure_assemblies(names, ignored, negative):
    """Default structure input selection, preserving evaluator order."""
    excluded = set(ignored or ())
    excluded.update(negative or ())
    return [name for name in names if name not in excluded]


def expression_text(value):
    """Render YAML scalar constants as expressions before parsing or truth testing."""
    if value is None or isinstance(value, str):
        return value
    if not isinstance(value, (int, float)):
        raise ValueError("expected an expression string or scalar")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("expected a finite expression scalar")
    return str(value)


__all__ = ["STAGE_EXPRESSIONS", "expression_text", "resolve_mutation_num"]
