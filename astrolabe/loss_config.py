"""Lightweight loss-configuration fields shared by preflight and consumers."""

from collections.abc import Mapping, Sequence

from omegaconf.errors import OmegaConfBaseException

from astrolabe.selectors.spec import EVALUATION, SAMPLE, resolve_selector_spec


INTRINSIC_PARAMS = frozenset({"oligomer_specific"})
SAMPLE_CONFIDENCE_LOSSES = frozenset({"plddt", "pae", "pde"})
TMSCORE_LOSSES = frozenset({"tmscore", "binder_pair_tmscore"})


def legacy_loss_params(kind):
    return {"selector_mode"} if kind in SAMPLE_CONFIDENCE_LOSSES else set()


def resolve_confidence_selectors(kind, options):
    """Bind confidence selectors to one coordinate and score source.

    The old loss-level alias supplies a source only where the spec omits it.
    In a directed crop both axes are selected from the same bound sample.
    """
    mode = options.get("selector_mode")
    if mode is not None and mode != SAMPLE:
        raise ValueError("legacy selector_mode must be 'sample' when specified")
    specs = {}
    for field in ("selector", "left", "right"):
        spec = options.get(field)
        if spec is not None:
            specs[field] = spec
    if not specs:
        if mode is not None:
            raise ValueError("legacy selector_mode: sample requires a Selector")
        return EVALUATION, specs
    directed = specs.keys() == {"left", "right"} and kind in {"pae", "pde"}
    if not directed and specs.keys() != {"selector"}:
        choices = "selector" if kind == "plddt" else "selector or both left and right (not both forms)"
        raise ValueError(f"{kind} requires {choices}")

    sources = {}
    for field, spec in specs.items():
        try:
            parsed = resolve_selector_spec(spec)
        except ValueError as exc:
            raise ValueError(f"{field}: {exc}") from exc
        if mode == SAMPLE:
            if parsed.source == EVALUATION:
                raise ValueError(f"{field}.source: explicit 'evaluation' conflicts with legacy selector_mode: sample")
            specs[field] = {**spec, "source": SAMPLE}
        sources[field] = parsed.source or mode or EVALUATION
    if directed and sources["left"] != sources["right"]:
        raise ValueError("left/right Selector sources must match; set source: sample on both for a directed crop")
    source = next(iter(sources.values()))
    if directed and source != SAMPLE:
        raise ValueError("left/right require source: sample on both Selectors")
    return source, specs



def parse_tmscore_selector(spec, *, fixed_template):
    """TM-score always selects from the coordinates bound to one side."""
    parsed = resolve_selector_spec(spec)
    if parsed.source is not None and (fixed_template or parsed.source != EVALUATION):
        raise ValueError(
            f"source {parsed.source!r} is not supported here; "
            "use the structure bound to this side of the loss"
        )
    return parsed


def resolve_tmscore_selectors(kind, options):
    specs = {
        field: options[field]
        for field in ("query_selector", "reference_selector")
        if options.get(field) is not None
    }
    if kind == "binder_pair_tmscore":
        if options.get("binder_chain") is not None:
            if specs:
                raise ValueError("cannot combine binder_chain with query_selector or reference_selector")
        elif len(specs) != 2:
            raise ValueError("requires binder_chain or both query_selector and reference_selector")
    for field, spec in specs.items():
        side = field.removesuffix("_selector")
        if kind == "tmscore" and options.get(f"{side}_chain") is not None:
            raise ValueError(f"use either {side}_chain or {field}")
        try:
            parse_tmscore_selector(spec, fixed_template=kind == "tmscore" and side == "reference")
        except ValueError as exc:
            raise ValueError(f"{field}: {exc}") from exc
    return specs


def _may_reference_legacy_selector_mode(value):
    if isinstance(value, Mapping):
        return any(_may_reference_legacy_selector_mode(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_may_reference_legacy_selector_mode(item) for item in value)
    return isinstance(value, str) and "${" in value and "selector_mode" in value


def canonicalize_legacy_loss_selectors(raw, cfg):
    """Upgrade readable legacy aliases in a YAML view, not in the input config.

    Resolve only the migrated Selector specs in the original interpolation
    context. Leave unreadable/invalid inactive terms for their owning stage
    to validate if selected later.
    """
    loss = raw.get("loss")
    if not isinstance(loss, Mapping):
        return
    terms = loss.get("loss_terms")
    if not isinstance(terms, Mapping):
        return
    updates = {}
    for alias, saved in terms.items():
        if not isinstance(saved, dict) or "selector_mode" not in saved:
            continue
        canonical = dict(saved)
        try:
            term = cfg["loss"]["loss_terms"][alias]
            kind = term.get("_type")
            if not isinstance(kind, str) or kind not in SAMPLE_CONFIDENCE_LOSSES:
                continue
            mode = term.get("selector_mode")
            if mode is not None:
                _, specs = resolve_confidence_selectors(kind, term)
                canonical.update(specs)
        except (ValueError, OmegaConfBaseException):
            continue
        canonical.pop("selector_mode")
        updates[alias] = canonical
    if updates:
        preview = {**raw, "loss": {**loss, "loss_terms": {**terms, **updates}}}
        # Keep the read alias if another retained interpolation may depend
        # on it; removing it could silently select that interpolation's fallback.
        if not _may_reference_legacy_selector_mode(preview):
            terms.update(updates)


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
    unexpected = set(options) - {"_type", "_for"} - INTRINSIC_PARAMS - required - optional - legacy_loss_params(kind)
    for key in sorted(unexpected):
        yield f"{path}.{key}: invalid parameter for loss {kind!r}"
