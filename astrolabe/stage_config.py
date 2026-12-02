"""Import-cheap stage configuration semantics shared with preflight."""

import math

from astrolabe.mutation_budget import resolve_mutation_num

STAGE_EXPRESSIONS = frozenset({
    "weighted_score_expression", "acceptance_gate", "acceptance_threshold",
    "early_stopping", "prefix_early_stopping", "_entrance",
})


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
