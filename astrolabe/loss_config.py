"""Lightweight loss-configuration fields shared by preflight and consumers."""

from collections.abc import Sequence


INTRINSIC_PARAMS = frozenset({"oligomer_specific"})
SAMPLE_CONFIDENCE_LOSSES = frozenset({"plddt", "pae", "pde"})


def confidence_selector_options(kind, options):
    """Return configured selector fields after checking confidence-loss intent."""
    mode = options.get("selector_mode")
    selector = options.get("selector")
    left, right = options.get("left"), options.get("right")
    if mode is None:
        if left is not None or right is not None:
            raise ValueError("left/right require selector_mode: sample")
        return ("selector",) if selector is not None else ()
    if mode != "sample":
        raise ValueError("selector_mode must be 'sample' when specified")
    if kind != "plddt" and left is not None and right is not None and selector is None:
        return ("left", "right")
    if selector is not None and left is None and right is None:
        return ("selector",)
    choices = "selector" if kind == "plddt" else "selector or both left and right (not both forms)"
    raise ValueError(f"selector_mode: sample requires {choices}")


def loss_oligomers(options):
    field = "_for" if "_for" in options else "oligomer_specific"
    if "_for" in options and "oligomer_specific" in options:
        raise ValueError("use only one of _for and oligomer_specific")
    value = options.get(field)
    if value is None:
        return None
    if isinstance(value, str):
        value = value.split(",")
    if not isinstance(value, Sequence) or not value or not all(
        isinstance(name, str) and name.strip() for name in value
    ):
        raise ValueError("expected an oligomer name, comma-separated names, or a nonempty list of names")
    return [name.strip() for name in value]


def loss_parameter_errors(options, *, path, kind, required, optional):
    required = set(required or ())
    optional = set(optional or ())
    for key in sorted(required):
        if options.get(key) is None:
            yield f"{path}.{key}: required by loss {kind!r}"
    unexpected = set(options) - {"_type", "_for"} - INTRINSIC_PARAMS - required - optional
    for key in sorted(unexpected):
        yield f"{path}.{key}: invalid parameter for loss {kind!r}"
    if kind in SAMPLE_CONFIDENCE_LOSSES and not unexpected:
        try:
            confidence_selector_options(kind, options)
        except ValueError as exc:
            yield f"{path}: {exc}"
