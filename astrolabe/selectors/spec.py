"""Selector syntax shared by configuration readers and execution."""

from collections.abc import Mapping
from dataclasses import dataclass


# ``chain`` retains the historical design-template synchronization view. It is
# not the physical protomer identity; new declarations should use protomer or
# segment explicitly.
IDENTITIES = frozenset({"complex", "protomer", "segment", "chain"})
EVALUATION = "evaluation"
SAMPLE = "sample"


@dataclass(frozen=True)
class SelectorSpec:
    expression: str
    identity: str
    source: str | None


def selector_expression(expression):
    if expression is None or type(expression) is bool:
        return str(expression)
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Selector expression must be a non-empty string")
    return expression.strip()


def resolve_selector_spec(spec, *, default_identity=None, mutation=False):
    """Parse the declaration without loading any geometry backend."""
    source = None
    if isinstance(spec, Mapping):
        required = {"expression", "identity"}
        if not required <= spec.keys() or spec.keys() - required - {"source"}:
            raise ValueError("Selector mappings require 'expression' and 'identity', with optional 'source'")
        if "source" in spec:
            source = spec["source"]
            if mutation:
                from astrolabe.config.mutator_config import structure_source_alias

                try:
                    structure_source_alias(source)
                except ValueError as exc:
                    raise ValueError(
                        "Mutator Selector source requires '<alias>.structure'; "
                        "omit source to follow the Mutator input coordinates"
                    ) from exc
            elif not isinstance(source, str) or source not in {EVALUATION, SAMPLE}:
                raise ValueError("Selector source must be 'evaluation' or 'sample'")
        expression, identity = spec["expression"], spec["identity"]
    else:
        expression, identity = spec, default_identity
    if not isinstance(identity, str) or identity not in IDENTITIES:
        raise ValueError("Selector requires explicit identity: complex, protomer, or segment (legacy: chain)")
    if mutation and identity == "complex":
        raise ValueError("Mutator selectors require chain or segment identity")
    return SelectorSpec(selector_expression(expression), identity, source)
