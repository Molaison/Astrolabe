"""Resolve declared Selector calls only for the components that consume them."""

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from astrolabe.component_config import merge_component_config
from astrolabe.loss_config import (
    SAMPLE_SELECTOR_LOSSES, STRUCTURE_SELECTOR_LOSSES, TMSCORE_LOSSES,
    resolve_sample_loss_selectors, resolve_structure_loss_selectors, resolve_tmscore_selectors,
)
from astrolabe.mutator_config import (
    MEMBRANE_SELECTOR_MUTATORS, MOTIFBREAKER_SELECTOR_DEFAULTS, MUTATOR_DEFAULTS,
    legacy_mutator_selectors, mutator_position_selector, normalize_membrane_label_selectors,
)
from astrolabe.runtime_usage import selected_explicit_losses, selected_mutator_terms
from astrolabe.selectors.backends import NATIVE_COORDINATES, NATIVE_DISTANCES, ROSETTA
from astrolabe.selectors.spec import SAMPLE
from astrolabe.selectors.utils import selector_backends


def selected_selector_backends(cfg, raw):
    """Use resolved stage choices, with the original config for selected values.

    Do not resolve whole components or interpolate settings for inactive
    aliases. An explicit/merged position_selector shadows the legacy alias.
    """
    mutators = selected_mutator_terms(raw)
    losses = selected_explicit_losses(raw)
    if not mutators and not losses:
        return []
    if not OmegaConf.is_config(cfg):
        cfg = OmegaConf.create(cfg)
    records = []

    def note(call, backend, consumer, source):
        record = {
            "consumer": consumer,
            "source": source,
            "selector": call,
            "backend": backend.name,
            "required_imports": list(backend.imports),
            "conditional_software": list(backend.conditional_software),
        }
        if record not in records:
            records.append(record)

    def add(spec, consumer, source, *, mutation):
        if spec is None:
            return
        try:
            if OmegaConf.is_config(spec):
                spec = OmegaConf.to_container(spec, resolve=True, throw_on_missing=True)
            for call, backend in selector_backends(
                spec, default_identity="chain" if mutation else None, mutation=mutation,
            ):
                note(call, backend, consumer, source)
        except (ValueError, TypeError, SyntaxError, OmegaConfBaseException) as exc:
            raise ValueError(f"{source}: {exc}") from exc

    legacy_aliases = None
    for alias in mutators:
        path = f"mutator.mutator_terms.{alias}"
        try:
            term = cfg.mutator.mutator_terms[alias]
            kind = str(mutators[alias]["_type"])
            kind_key = kind.strip().lower()
            defaults = MUTATOR_DEFAULTS.get(kind_key, ())
            merged = merge_component_config(cfg.mutator, defaults, term, resolve=False)
            if kind_key == "motifbreaker":
                # DSSP is required even when both motif-specific masks are disabled.
                source = f"{path}._type"
                note("_proto_secstruct_map", ROSETTA, source, source)
                for field, default in MOTIFBREAKER_SELECTOR_DEFAULTS.items():
                    spec = merged.get(field, default)
                    source = f"{path}.{field}"
                    add(spec, source, source, mutation=True)
                if not (raw.get("mutator") or {}).get("proposal_batch"):
                    continue
            override = merged.get("position_selector")
            if override is None and legacy_aliases is None:
                legacy_aliases = legacy_mutator_selectors(
                    cfg.mutator.get("selector_expression"), mutators,
                )
            spec, source = mutator_position_selector(
                alias, kind, {"position_selector": override}, legacy_aliases,
            )
        except OmegaConfBaseException as exc:
            raise ValueError(f"{path}: {exc}") from exc
        consumer = f"{path}.position_selector"
        if source and source.startswith("mutator.selectors."):
            source = "mutator.selector_expression"
        elif source and "position_selector" not in term and defaults:
            source = f"mutator.{defaults[-1]}.position_selector"
        add(spec, consumer, source, mutation=True)
        if kind_key in {"proton_pottsmpnn", "proton-pottsmpnn"} and merged.get("center_selector") is not None:
            source = f"{path}.center_selector"
            add({"identity": "complex", "expression": merged["center_selector"]}, source, source, mutation=False)

        # MPNN's label map overrides the single membrane selector; match that
        # precedence without touching a shadowed expression.
        if kind_key in MEMBRANE_SELECTOR_MUTATORS:
            try:
                labels = normalize_membrane_label_selectors(merged.get("membrane_label_selectors"))
                if labels:
                    for label, spec in labels.items():
                        source = f"{path}.membrane_label_selectors.{label}"
                        add(spec, source, source, mutation=True)
                else:
                    spec = merged.get("membrane_selector")
                    if spec not in (None, "", "None"):
                        source = f"{path}.membrane_selector"
                        add(spec, source, source, mutation=True)
            except (ValueError, OmegaConfBaseException) as exc:
                raise ValueError(f"{path}: {exc}") from exc

    for alias in losses:
        term = cfg.loss.loss_terms[alias]
        kind = term.get("_type")
        if kind in {"ph_binding_endpoint", "proton_state_gap"} and term.get("selector") is not None:
            field = f"loss.loss_terms.{alias}.selector"
            add(term["selector"], field, field, mutation=False)
        if kind not in SAMPLE_SELECTOR_LOSSES | TMSCORE_LOSSES | STRUCTURE_SELECTOR_LOSSES:
            continue
        path = f"loss.loss_terms.{alias}"
        try:
            if kind in TMSCORE_LOSSES:
                coordinate_source, specs = None, resolve_tmscore_selectors(kind, term)
            elif kind in STRUCTURE_SELECTOR_LOSSES:
                coordinate_source, specs = None, resolve_structure_loss_selectors(kind, term)
            else:
                coordinate_source, specs = resolve_sample_loss_selectors(kind, term)
        except (ValueError, OmegaConfBaseException) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        for field, spec in specs.items():
            field_path = f"{path}.{field}"
            if kind in TMSCORE_LOSSES:
                # USalign input must be cropped even for a position-only Selector.
                note("tmscore_coordinate_crop", NATIVE_COORDINATES, field_path, field_path)
            elif kind in STRUCTURE_SELECTOR_LOSSES:
                note(kind, NATIVE_COORDINATES, field_path, field_path)
            elif coordinate_source == SAMPLE:
                source_path = f"{field_path}.source"
                note("sample_coordinate_axis", NATIVE_COORDINATES, field_path, source_path)
            add(spec, field_path, field_path, mutation=False)
        if kind == "contact_pae":
            note("contact_pae_geometry", NATIVE_DISTANCES, path, path)
    return records


def selector_backend_reason(record):
    if record["selector"] == "sample_coordinate_axis":
        return f"{record['source']}: source: sample verifies native coordinate labels"
    if record["selector"] == "tmscore_coordinate_crop":
        return f"{record['source']}: USalign inputs are cropped by native coordinate labels"
    if record["selector"] == "contact_pae_geometry":
        return f"{record['source']}: contact PAE computes SC/CA residue pairs from native coordinates"
    reason = f"{record['consumer']}: {record['selector']}() uses backend {record['backend']!r}"
    if record["source"] != record["consumer"]:
        reason += f" (from {record['source']})"
    return reason


def selector_import_reasons(records):
    reasons = {}
    for record in records:
        reason = selector_backend_reason(record)
        for module in record["required_imports"]:
            reasons.setdefault(module, []).append(reason)
    return reasons


def selector_conditional_software(records):
    reasons = {
        "hole": (
            "Checked when the Selector runs. Verifying a bound scan requires a readable "
            "executable and radius file. A new scan also requires execute permission."
        ),
    }
    return [
        {
            "name": name,
            "reason": f"{selector_backend_reason(record)}. {reasons.get(name, 'Checked when the Selector runs.')}",
        }
        for record in records
        for name in record.get("conditional_software", ())
    ]
