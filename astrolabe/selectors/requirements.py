"""Resolve selected Selector sources and backends before model initialization."""

from collections.abc import Mapping

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from astrolabe.config.component_config import merge_component_config
from astrolabe.config.loss_config import (
    SAMPLE_SELECTOR_LOSSES, STRUCTURE_SELECTOR_LOSSES, TMSCORE_LOSSES,
    resolve_sample_loss_selectors, resolve_structure_loss_selectors, resolve_tmscore_selectors,
)
from astrolabe.config.mutator_config import (
    MEMBRANE_SELECTOR_MUTATORS, MOTIFBREAKER_SELECTOR_DEFAULTS, MUTATOR_DEFAULTS,
    legacy_mutator_selectors, mutator_position_selector, normalize_membrane_label_selectors,
    structure_source_alias,
)
from astrolabe.runtime.runtime_usage import selected_explicit_losses, selected_mutator_terms
from astrolabe.selectors.backends import NATIVE_COORDINATES, NATIVE_DISTANCES, ROSETTA
from astrolabe.selectors.spec import SAMPLE
from astrolabe.selectors.utils import selector_backends


def _validate_mutator_structure_source(reference, cfg, raw, alias, options):
    from astrolabe.evaluators.aggregation import evaluator_aliases

    requested = structure_source_alias(reference)
    stages = cfg.get("stages") or {}
    default = stages.get("default") or {}
    chain = options.get("predocker") or ()
    chain = [chain] if isinstance(chain, str) else chain
    evaluator = cfg.get("evaluator") or {}
    evaluator_terms = evaluator.get("evaluator_terms") or {}
    evaluator_enabled = evaluator.get("enabled_aliases")
    predocker = cfg.get("predocker") or {}
    predocker_terms = predocker.get("predocker_terms") or {}
    predocker_enabled = predocker.get("enabled_aliases")
    checked = False

    for name, stage in stages.items():
        if stage is None or (raw.get("proposal_only") and name != "default"):
            continue
        active = stage.get("mutators")
        if active is None:
            active = default.get("mutators") or ()
        active = [active] if isinstance(active, str) else active
        if alias not in active:
            continue
        checked = True
        producers = {}
        selection = stage.get("evaluator")
        if selection is None:
            selection = default.get("evaluator")
        try:
            selected_evaluators = evaluator_aliases(selection) if selection is not None else ()
        except ValueError as exc:
            raise ValueError(f"stages.{name}.evaluator: {exc}") from exc
        for producer in selected_evaluators:
            if (producer in evaluator_terms and evaluator_terms[producer] is not None
                    and (evaluator_enabled is None or producer in evaluator_enabled)):
                term = evaluator_terms[producer]
                kind = str(term.get("_type", "")).lower()
                settings = merge_component_config(evaluator, (kind,), term, resolve=False, family="evaluator")
                if kind != "sequence" and (kind != "dummy" or settings.get("write_structure", False)):
                    producers.setdefault(producer, []).append(f"evaluator.evaluator_terms.{producer}")
        for producer in chain:
            if (producer in predocker_terms and predocker_terms[producer] is not None
                    and (predocker_enabled is None or producer in predocker_enabled)):
                producers.setdefault(producer, []).append(f"predocker.predocker_terms.{producer}")
        matches = producers.get(requested, ())
        if len(matches) == 1:
            continue
        available = ", ".join(
            f"{producer}.structure" for producer, paths in sorted(producers.items()) if len(paths) == 1
        ) or "(none)"
        detail = f"ambiguous producer declarations: {', '.join(matches)}" if matches else "no bound producer"
        raise ValueError(
            f"{reference!r} for Mutator {alias!r} in stages.{name}: {detail}; "
            f"available complete structure references: {available}. "
            "Current syntax is <alias>.structure; category-qualified references and "
            "structure collections are not implemented. Use a distinct producer alias "
            "or omit source to follow this Mutator's input."
        )
    if not checked:
        raise ValueError(
            f"{reference!r} for Mutator {alias!r}: no stage-bound producer scope; "
            "available complete structure references: (none). "
            "Explicit producer sources for initialization are not implemented; "
            "omit source to follow the supplied input."
        )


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

    def add(spec, consumer, source, *, mutation, mutator_alias=None, options=None):
        if spec is None:
            return
        try:
            if OmegaConf.is_config(spec):
                spec = OmegaConf.to_container(spec, resolve=True, throw_on_missing=True)
            for call, backend in selector_backends(
                spec, default_identity="chain" if mutation else None, mutation=mutation,
            ):
                note(call, backend, consumer, source)
            if mutation and isinstance(spec, Mapping) and spec.get("source") is not None:
                _validate_mutator_structure_source(spec["source"], cfg, raw, mutator_alias, options)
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
                    add(spec, source, source, mutation=True, mutator_alias=alias, options=merged)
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
        add(spec, consumer, source, mutation=True, mutator_alias=alias, options=merged)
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
                        add(spec, source, source, mutation=True, mutator_alias=alias, options=merged)
                else:
                    spec = merged.get("membrane_selector")
                    if spec not in (None, "", "None"):
                        source = f"{path}.membrane_selector"
                        add(spec, source, source, mutation=True, mutator_alias=alias, options=merged)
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
