"""Lightweight loss-configuration fields shared by preflight and consumers."""

from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Real
from pathlib import Path
import re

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
    "binding_site_allowed_min_dist": (),
    "dynamic_binding_site_allowed_min_dist": (),
    "binding_site_framework_min_dist": (),
    "com_distance": (),
    "protein_ca_centroid_distance": (),
    "contact_molecular_surface": _CONTACT_SURFACE_SCOPE,
    "contact_molecular_surface_norm": _CONTACT_SURFACE_SCOPE,
    "short_range_interface_pair_energy": (),
    "interface_hbond_count": (),
    "interface_polar_satisfaction": (),
    "interface_shape_complementarity": (),
    "interface_buried_unsatisfied_hbonds": (),
    "protomer_shape_complementarity": {"protomer_a", "protomer_b", "included_protomers"},
    "ligand_protein_hbond": (),
    "interface_holes": (),
    "bindcraft_interface_dSASA": (),
    "bindcraft_interface_delta_unsat_hbonds": (),
    "bindcraft_binder_score": (),
    "bindcraft_surface_hydrophobicity": (),
}
_HOTSPOT_SASA_LOSSES = {"hotspot_dsasa", "hotspot_buried_ratio"}
_PEPTIDE_PLUG_LOSSES = {
    "peptide_pore_occlusion", "peptide_pore_occlusion_score", "peptide_terminal_same_side",
    "peptide_terminal_mouth_score", "peptide_terminal_outward_score", "peptide_scaffoldability",
    "peptide_plug_score", "peptide_terminal_distance",
}
_PEPTIDE_OCCLUSION_LOSSES = {"peptide_pore_occlusion", "peptide_pore_occlusion_score", "peptide_plug_score"}
_BINDCRAFT_CONTACT_LOSSES = {
    "bindcraft_interface_nres", "bindcraft_interface_hydrophobicity", "clash_pairs", "clash_pairs_ca",
    *(f"bindcraft_interface_aa_count_{aa}" for aa in "ACDEFGHIKLMNPQRSTVWY"),
}
_CHAIN_ONLY_STRUCTURE_LOSSES = {
    "interface_shape_complementarity", "protomer_shape_complementarity",
    "ligand_shape_complementarity", "ligand_local_holes", "chain_holes_diff",
    "physical_interface_score", "bindcraft_interface_sc", "bindcraft_interface_dG",
    "bindcraft_interface_interface_hbonds",
} | _PEPTIDE_PLUG_LOSSES
_STRUCTURE_WHOLE_LEFT = {"bindcraft_binder_score", "bindcraft_surface_hydrophobicity"}
STRUCTURE_SELECTOR_LOSSES = _PROTOMER_SCOPE_LOSSES | _PAIR_STRUCTURE_LOSSES.keys() | {
    "interface_backbone_rmsd", "interface_motif_rmsd", "interface_motif_rmsd_norm",
    "ligand_pocket_occupancy", "ligand_protein_interface_occupancy",
    "ligand_protein_interface_cb_alpha_shape_occupancy",
    "circle_dual_cyclic", "cyclic_radius_cv", "cyclic_plane_rms_norm",
    "cyclic_edge_cv", "cyclic_symmetry_composite", "separation_std",
    "cyclic_closure_norm", "cyclic_closure_max_excess", "cyclic_all_bonds_closed",
    "cyclic_max_bond_error", "cyclic_all_bonds_within_error", "cyclic_closure_distance_score",
    "point_group_orbit_rmsd_raw", "point_group_orbit_rmsd_ratio", "point_group_rotation_raw",
    "point_group_symmetry_norm",
    "min_dssp_fractions", "ligand_delta_sasa_fraction", "ligand_buried_unsat_hbonds",
    "bindcraft_binder_loop_pct", "bindcraft_interface_loop_pct",
    "chain_buried_fraction", "buried_fraction_allala", "buried_contribution_diff",
    "ligand_protein_interface_ca90",
    "ligand_aligned_reference_pocket_box_occupancy",
    "ligand_aligned_reference_pocket_cb_alpha_shape_occupancy",
    "ananas_rmsd_raw", "ananas_rmsd_norm", "dihedral_ring_sep_cv_raw", "dihedral_pair_sep_cv_raw",
    "dihedral_pair_contact_count_raw", "dihedral_pair_contact_count_norm",
    "dihedral_pair_contact_fraction_raw", "dihedral_pair_contact_fraction_norm",
    "dihedral_pair_min_distance_raw", "dihedral_pair_min_distance_norm",
    "repeat_unit_rmsd_raw", "repeat_unit_rmsd_norm", "pseudocycle_rotation_raw",
    "pseudocycle_rotation_norm", "pseudocycle_rise_raw", "pseudocycle_rise_norm",
    "pseudocycle_closure_raw", "pseudocycle_closure_norm", "protomer_rmsd_raw", "protomer_rmsd_norm",
} | _HOTSPOT_SASA_LOSSES | _CHAIN_ONLY_STRUCTURE_LOSSES | _BINDCRAFT_CONTACT_LOSSES


def resolve_structure_loss_selectors(kind, options):
    fields = ("selector",)
    legacy_fields = ()
    required_legacy = None
    if kind in _PROTOMER_SCOPE_LOSSES:
        legacy_fields = ("included_protomers",)
        required_legacy = "included_protomers"
    elif kind in _HOTSPOT_SASA_LOSSES:
        legacy_fields = ("select_expression",)
        required_legacy = "select_expression"
    elif kind == "ligand_pocket_occupancy":
        fields = ("pocket_selector",)
        legacy_fields = ("pocket_chain", "pocket_residues", "pocket_residues_by_chain")
        required_legacy = "pocket_chain"
    elif kind in _PAIR_STRUCTURE_LOSSES:
        fields = ("left", "right")
        legacy_fields = _PAIR_STRUCTURE_LOSSES[kind]
        if kind == "protein_ca_centroid_distance":
            required_legacy = "buried_protomer"
    elif kind in _PEPTIDE_PLUG_LOSSES:
        fields = ("left", "right")
        legacy_fields = ("binder_chain", "target_chains")
    elif kind in _CHAIN_ONLY_STRUCTURE_LOSSES - {"ligand_shape_complementarity", "ligand_local_holes", "chain_holes_diff"}:
        fields = ("left", "right")
    specs = {field: options[field] for field in fields if options.get(field) is not None}
    peptide_region = {}
    if kind in _PEPTIDE_OCCLUSION_LOSSES and options.get("selector") is not None:
        selector = options["selector"]
        if resolve_selector_spec(selector).source not in (None, EVALUATION):
            raise ValueError("selector requires evaluation coordinates")
        peptide_region["selector"] = selector
    if not specs:
        if required_legacy is not None and options.get(required_legacy) is None:
            raise ValueError(f"requires {required_legacy} or {fields[0]}")
        return peptide_region
    if specs.keys() != set(fields) or any(options.get(field) is not None for field in legacy_fields):
        raise ValueError(f"specify {' and '.join(fields)} together, or the legacy scope fields")
    if kind == "protein_ca_centroid_distance":
        # Both sides must bind one coordinate/identity model. A standalone
        # physical context has no cross-assembly segment/protomer declaration.
        physical = [resolve_selector_spec(spec).identity == "complex" for spec in specs.values()]
        if physical[0] != physical[1]:
            raise ValueError("centroid left/right require both physical complex identities or both shared identities")
    for field, spec in specs.items():
        if resolve_selector_spec(spec).source not in (None, EVALUATION):
            raise ValueError(f"{field} requires evaluation coordinates")
        if kind in _CHAIN_ONLY_STRUCTURE_LOSSES or (kind in _STRUCTURE_WHOLE_LEFT and field == "left"):
            from astrolabe.selectors.measurement import whole_chain_selector

            whole_chain_selector(spec)
    return specs | peptide_region


def odesign_tmscore_cache():
    return Path(__file__).resolve().parents[3] / ".cache" / "odesign_tmscore" / "TMscore"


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
    if kind == "ligand_sample_weighted_score":
        scoped = loss_oligomers(options)
        return scoped is None or bool(states.intersection(scoped))
    if not isinstance(kind, str) or kind not in SAMPLE_SELECTOR_LOSSES:
        return False
    source, _ = resolve_sample_loss_selectors(kind, options)
    if source != SAMPLE:
        return False
    scoped = loss_oligomers(options)
    return scoped is None or bool(states.intersection(scoped))


def parse_region_position_ranges(
    positions: str,
    *,
    loss_name: str,
    max_position: int | None = None,
    protomer_name: str | None = None,
) -> tuple[tuple[int, int], ...]:
    if not isinstance(positions, str):
        raise ValueError(f"{loss_name} positions must be a string.")

    raw = positions.strip()
    if not raw:
        raise ValueError(f"{loss_name} requires at least one position.")

    target = (
        f"protomer {protomer_name!r} length {max_position}"
        if protomer_name is not None
        else f"protomer length {max_position}"
    )

    ranges: list[tuple[int, int]] = []
    for token in re.split(r"[\s,]+", raw):
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-", 1)
            if len(bounds) != 2 or not bounds[0] or not bounds[1]:
                raise ValueError(
                    f"{loss_name} received malformed position range: {token!r}"
                )
            try:
                lo = int(bounds[0])
                hi = int(bounds[1])
            except ValueError as exc:
                raise ValueError(
                    f"{loss_name} received non-integer position range: {token!r}"
                ) from exc
            if lo <= 0 or hi <= 0 or hi < lo:
                raise ValueError(
                    f"{loss_name} position ranges must be positive and increasing: {token!r}"
                )
            if max_position is not None and hi > max_position:
                raise ValueError(
                    f"{loss_name} positions outside {target}: {token!r}"
                )
            ranges.append((lo, hi))
            continue

        try:
            pos = int(token)
        except ValueError as exc:
            raise ValueError(
                f"{loss_name} received non-integer position: {token!r}"
            ) from exc
        if pos <= 0:
            raise ValueError(f"{loss_name} positions must be positive: {token!r}")
        if max_position is not None and pos > max_position:
            raise ValueError(
                f"{loss_name} positions outside {target}: {token!r}"
            )
        ranges.append((pos, pos))

    if not ranges:
        raise ValueError(f"{loss_name} requires at least one position.")
    return tuple(ranges)


def parse_region_positions(
    positions: str,
    *,
    loss_name: str,
    max_position: int | None = None,
    protomer_name: str | None = None,
) -> tuple[int, ...]:
    ranges = parse_region_position_ranges(
        positions,
        loss_name=loss_name,
        max_position=max_position,
        protomer_name=protomer_name,
    )
    parsed: set[int] = set()
    for lo, hi in ranges:
        parsed.update(range(lo, hi + 1))
    return tuple(sorted(parsed))


def validate_biotite_sasa_pair(chain_a, chain_b):
    if not all(isinstance(chain, str) and chain.strip() for chain in (chain_a, chain_b)) or chain_a == chain_b:
        raise ValueError("biotite_interface_delta_sasa needs two distinct physical chain IDs")


LIGAND_REFERENCE_POSE_DISTANCE_MODES = ("centroid", "atom_rmsd")


def normalize_ligand_reference_pose_distance_mode(distance_mode: object) -> str:
    if not isinstance(distance_mode, str):
        raise ValueError(
            "ligand_aligned_reference_pose_distance distance_mode must be a string "
            f"in {LIGAND_REFERENCE_POSE_DISTANCE_MODES!r}, got {distance_mode!r}."
        )
    normalized = distance_mode.strip().lower()
    if normalized not in LIGAND_REFERENCE_POSE_DISTANCE_MODES:
        raise ValueError(
            f"ligand_aligned_reference_pose_distance unknown distance_mode={distance_mode!r} "
            f"(expected one of {', '.join(LIGAND_REFERENCE_POSE_DISTANCE_MODES)})."
        )
    return normalized


def loss_parameter_errors(
    options, *, path, kind, required, optional, allow_unresolved=False
):
    required = set(required or ())
    optional = set(optional or ())
    for key in sorted(required):
        if options.get(key) is None:
            yield f"{path}.{key}: required by loss {kind!r}"
    unexpected = set(options) - {"_type", "_for"} - INTRINSIC_PARAMS - required - optional - legacy_loss_params(kind)
    for key in sorted(unexpected):
        yield f"{path}.{key}: invalid parameter for loss {kind!r}"
    if kind == "biotite_interface_delta_sasa":
        try:
            validate_biotite_sasa_pair(options.get("chain_a"), options.get("chain_b"))
        except ValueError as exc:
            yield f"{path}: {exc}"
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
    if kind == "ligand_aligned_reference_pose_distance" and "distance_mode" in options:
        raw_mode = options.get("distance_mode")
        if not (
            allow_unresolved
            and isinstance(raw_mode, str)
            and ("${" in raw_mode or raw_mode == "???")
        ):
            try:
                normalize_ligand_reference_pose_distance_mode(raw_mode)
            except ValueError as exc:
                yield f"{path}.distance_mode: {exc}"
