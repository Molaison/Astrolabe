"""Lightweight loss-configuration fields shared by preflight and consumers."""

from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Real
from pathlib import Path

from omegaconf.errors import OmegaConfBaseException

from astrolabe.selectors.spec import EVALUATION, SAMPLE, resolve_selector_spec


INTRINSIC_PARAMS = frozenset({"oligomer_specific"})
SAMPLE_CONFIDENCE_LOSSES = frozenset({"plddt", "pae", "pde"})
PAIR_PAE_LOSSES = frozenset({"contact_pae", "interchain_pae"})
SAMPLE_SELECTOR_LOSSES = SAMPLE_CONFIDENCE_LOSSES | PAIR_PAE_LOSSES
TMSCORE_LOSSES = frozenset({"tmscore", "binder_pair_tmscore"})
DSSP_LOSSES = frozenset({
    "min_dssp_fractions", "secondary_structure_fraction", "longest_secondary_structure_run_fraction",
})
BINDCRAFT_DSSP_LOSSES = frozenset({
    "bindcraft_binder_loop_pct", "bindcraft_interface_loop_pct",
    "bindcraft_interface_plddt_norm", "bindcraft_ss_plddt_norm",
})
_PROTOMER_SCOPE_LOSSES = frozenset({
    "single_chain_rog", "single_chain_ca_rog",
    "secondary_structure_fraction", "longest_secondary_structure_run_fraction",
})
_CONTACT_SURFACE_SCOPE = frozenset({
    "protomer_a", "protomer_b", "protomer_a_residues", "protomer_b_residues", "included_protomers",
})
_PAIR_STRUCTURE_LOSSES = {
    "binder_target_min_dist": {"binder_chain", "target_chains"},
    "contact_molecular_surface": _CONTACT_SURFACE_SCOPE,
    "contact_molecular_surface_norm": _CONTACT_SURFACE_SCOPE,
    "short_range_interface_pair_energy": (),
}
STRUCTURE_SELECTOR_LOSSES = _PROTOMER_SCOPE_LOSSES | _PAIR_STRUCTURE_LOSSES.keys() | {
    "interface_backbone_rmsd", "ligand_pocket_occupancy", "ligand_protein_interface_occupancy",
    "ligand_protein_interface_cb_alpha_shape_occupancy",
    "circle_dual_cyclic", "cyclic_radius_cv", "cyclic_plane_rms_norm",
    "cyclic_edge_cv", "cyclic_symmetry_composite", "separation_std",
    "cyclic_closure_norm", "cyclic_closure_max_excess", "cyclic_all_bonds_closed",
    "cyclic_max_bond_error", "cyclic_all_bonds_within_error", "cyclic_closure_distance_score",
    "point_group_orbit_rmsd_raw", "point_group_orbit_rmsd_ratio", "point_group_rotation_raw",
    "point_group_symmetry_norm",
}


def resolve_structure_loss_selectors(kind, options):
    fields = ("selector",)
    legacy_fields = ()
    required_legacy = None
    if kind in _PROTOMER_SCOPE_LOSSES:
        legacy_fields = ("included_protomers",)
        required_legacy = "included_protomers"
    elif kind == "ligand_pocket_occupancy":
        fields = ("pocket_selector",)
        legacy_fields = ("pocket_chain", "pocket_residues", "pocket_residues_by_chain")
        required_legacy = "pocket_chain"
    elif kind in _PAIR_STRUCTURE_LOSSES:
        fields = ("left", "right")
        legacy_fields = _PAIR_STRUCTURE_LOSSES[kind]
    specs = {field: options[field] for field in fields if options.get(field) is not None}
    if not specs:
        if required_legacy is not None and options.get(required_legacy) is None:
            raise ValueError(f"requires {required_legacy} or {fields[0]}")
        return specs
    if specs.keys() != set(fields) or any(options.get(field) is not None for field in legacy_fields):
        raise ValueError(f"specify {' and '.join(fields)} together, or the legacy scope fields")
    for field, spec in specs.items():
        if resolve_selector_spec(spec).source not in (None, EVALUATION):
            raise ValueError(f"{field} requires evaluation coordinates")
    return specs


def odesign_tmscore_cache():
    return Path(__file__).resolve().parents[2] / ".cache" / "odesign_tmscore" / "TMscore"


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


def resolve_sample_loss_selectors(kind, options):
    if kind not in PAIR_PAE_LOSSES:
        return resolve_confidence_selectors(kind, options)

    specs = {}
    for side in ("left", "right"):
        spec = options.get(side)
        try:
            if spec is None or resolve_selector_spec(spec).source != SAMPLE:
                raise ValueError("requires source: sample")
        except ValueError as exc:
            raise ValueError(f"{side}: {exc}") from exc
        specs[side] = spec

    direction = options.get("direction")
    if direction not in ("left_to_right", "right_to_left", "both"):
        raise ValueError("direction must be left_to_right, right_to_left, or both")
    if options.get("reduction") not in ("mean", "min"):
        raise ValueError("reduction must be mean or min")
    if kind == "contact_pae":
        direction_reduction = options.get("direction_reduction")
        if direction == "both" and direction_reduction not in ("mean", "min", "max"):
            raise ValueError("direction: both requires direction_reduction: mean, min, or max")
        if direction != "both" and direction_reduction is not None:
            raise ValueError("direction_reduction requires direction: both")
        if options.get("contact_method", "sc") not in ("sc", "ca"):
            raise ValueError("contact_method must be sc or ca")
        cutoff = options.get("cutoff")
        if cutoff is not None and (
            isinstance(cutoff, bool) or not isinstance(cutoff, Real) or not isfinite(cutoff) or cutoff <= 0
        ):
            raise ValueError("cutoff must be a finite positive distance in angstroms")
    return SAMPLE, specs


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


def loss_needs_sample_evidence(options, states):
    kind = options.get("_type") if isinstance(options, Mapping) else None
    if not isinstance(kind, str) or kind not in SAMPLE_SELECTOR_LOSSES:
        return False
    source, _ = resolve_sample_loss_selectors(kind, options)
    if source != SAMPLE:
        return False
    scoped = loss_oligomers(options)
    return scoped is None or bool(states.intersection(scoped))


def loss_parameter_errors(options, *, path, kind, required, optional):
    required = set(required or ())
    optional = set(optional or ())
    for key in sorted(required):
        if options.get(key) is None:
            yield f"{path}.{key}: required by loss {kind!r}"
    unexpected = set(options) - {"_type", "_for"} - INTRINSIC_PARAMS - required - optional - legacy_loss_params(kind)
    for key in sorted(unexpected):
        yield f"{path}.{key}: invalid parameter for loss {kind!r}"
    if kind in STRUCTURE_SELECTOR_LOSSES:
        try:
            resolve_structure_loss_selectors(kind, options)
        except ValueError as exc:
            yield f"{path}: {exc}"
    if kind in {"ph_binding_endpoint", "proton_state_gap"}:
        has_mask = options.get("local_residues") is not None
        has_selector = options.get("selector") is not None
        if (has_mask and has_selector) or (kind == "ph_binding_endpoint" and not (has_mask or has_selector)):
            yield f"{path}: specify {'exactly one' if kind == 'ph_binding_endpoint' else 'at most one'} of local_residues and selector"
