"""Single, model-free configuration boundary for initial construction.

Task intent selects a mechanism; backend settings stay with their existing
owners. This boundary is idempotent and runs before startup/dependency planning.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
import math
from pathlib import Path

from omegaconf import OmegaConf, open_dict

from astrolabe.core.generation import generator_capabilities


KINDS = ("sequence_sampling", "from_mutator", "generator")
SAMPLING_METHODS = ("random", "aa_set", "x_mix", "mask_mix", "pssm")
_RFD3_SAMPLE_DEFAULTS = {"n_batches": 1, "diffusion_batch_size": 1, "sample_index": 0}
# The backend catalog imports these names for discovery and generator lookup.
# Configuration acceptance is owned by normalize_initializer below.
_ALIASES = {
    "none": "random", "default": "random", "aa-set": "aa_set", "aaset": "aa_set",
    "mask-mix": "mask_mix", "maskmix": "mask_mix", "all-a": "all_a", "alla": "all_a",
    "x-mix": "x_mix", "xmix": "x_mix", "rfd-3": "rfd3",
    "start-from-structure": "structure", "start_from_structure": "structure",
    "existing-structure": "structure", "existing_structure": "structure",
}


def _retired_mode_error(mode):
    former = str(mode).strip().lower().replace("-", "_")
    if former in {"dplm", "rfd3", "rfd_3"}:
        generator = "rfd3" if former == "rfd_3" else former
        replacement = f"initializer.kind: generator with initializer.generator: {generator}"
    elif former in {"structure", "start_from_structure", "existing_structure"}:
        replacement = "initializer.kind: from_mutator with mutator and structure references"
    elif former in set(SAMPLING_METHODS) | {"none", "default", "aaset", "all_a", "alla", "xmix", "maskmix"}:
        method = {"none": "random", "default": "random", "aaset": "aa_set",
                  "all_a": "aa_set", "alla": "aa_set", "xmix": "x_mix",
                  "maskmix": "mask_mix"}.get(former, former)
        replacement = f"initializer.kind: sequence_sampling with initializer.sampling.method: {method}"
        if former in {"all_a", "alla"}:
            replacement += " and initializer.sampling.aa_set: A"
    else:
        replacement = f"initializer.kind in {KINDS} with a supported sampling method or generator"
    return ValueError(f"initializer.mode is retired; remove it and use {replacement}; retain the sampling parameters under initializer.sampling")


def _plain(value):
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=False)
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return deepcopy(value)


def _fraction(value, field):
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a number within [0, 1]")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a number within [0, 1]") from exc
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError(f"{field} must be a number within [0, 1]")


@lru_cache(maxsize=1)
def _rfd3_defaults():
    # Hydra composes these even when RFD3 is inactive. Only that unchanged
    # layer may be discarded; explicit incompatible options must not disappear.
    path = Path(__file__).resolve().parents[2] / "config/components/initializer/rfd3.yaml"
    return _plain(OmegaConf.load(path))


def normalize_initializer(raw, *, legacy_dplm=False):
    if type(legacy_dplm) is not bool:
        raise ValueError("legacy DPLM initialization flag must be boolean")
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError("initializer must be a mapping")
    raw = _plain(raw)
    raw = {key: value for key, value in raw.items() if value is not None}
    # Older saved configs always include this block, even for pure sampling.
    # Discard only default-valued fields; an explicit structure request must
    # still participate in mechanism conflict checks or legacy migration.
    structure = raw.get("structure")
    inactive_structure = {"source": None, "chain_map": {}, "allow_partial_mapping": False}
    if isinstance(structure, dict) and all(
        key in inactive_structure and type(value) is type(inactive_structure[key])
        and value == inactive_structure[key] for key, value in structure.items()
    ):
        raw.pop("structure")
    mode = raw.pop("mode", None)
    kind = raw.get("kind")
    if mode is not None:
        raise _retired_mode_error(mode)
    if legacy_dplm:
        raise ValueError("reinitialize_random_segments_with_dplm is retired; remove it and use initializer.kind: generator with initializer.generator: dplm")
    retired = set(raw) & {"aa_set", "pssm", "mask_fraction", "x_fraction", "sequence_designer"}
    if retired:
        raise ValueError(
            f"Retired initializer fields: {sorted(retired)}; move sampling parameters under "
            "initializer.sampling and use initializer.mutator instead of sequence_designer"
        )
    if kind is None:
        kind = raw["kind"] = "sequence_sampling"
    allowed = {"kind", "sampling", "mutator", "structure", "generator", "dplm", "dplm_alias", "rfd3"}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown initializer fields: {sorted(unknown)}")
    if kind not in KINDS:
        raise ValueError(f"initializer.kind must be one of {KINDS}; got {kind!r}")
    generator = raw.get("generator")
    if kind != "generator" or generator != "rfd3":
        options = raw.get("rfd3")
        if options is not None and options != {} and options != _rfd3_defaults():
            raise ValueError("initializer.rfd3 options require kind=generator and generator=rfd3")
    if kind != "generator" or generator != "dplm":
        if raw.get("dplm") is not None or raw.get("dplm_alias") is not None:
            raise ValueError("DPLM parameters require kind=generator and generator=dplm")
    if raw.get("mutator") is not None and (not isinstance(raw["mutator"], str) or not raw["mutator"].strip()):
        raise ValueError("initializer.mutator must be a non-empty alias string")
    if kind == "sequence_sampling":
        if any(raw.get(key) is not None for key in ("generator", "mutator", "structure")):
            raise ValueError("sequence_sampling cannot also select a generator, mutator or structure")
        sampling = raw.get("sampling") or {"method": "random"}
        if not isinstance(sampling, dict):
            raise ValueError("initializer.sampling must be a mapping")
        unknown = set(sampling) - {"method", "aa_set", "pssm", "mask_fraction", "x_fraction"}
        if unknown:
            raise ValueError(f"Unknown initializer.sampling fields: {sorted(unknown)}")
        method = sampling.setdefault("method", "random")
        if method not in SAMPLING_METHODS:
            raise ValueError(f"initializer.sampling.method must be one of {SAMPLING_METHODS}; use aa_set with aa_set: A instead of all_a")
        required = {"pssm": "pssm", "mask_mix": "mask_fraction"}.get(method)
        if required and sampling.get(required) is None:
            raise ValueError(f"initializer.sampling.{required} is required for {method}")
        for field in ("mask_fraction", "x_fraction"):
            if field in sampling:
                _fraction(sampling[field], f"initializer.sampling.{field}")
        if "x_fraction" in sampling and method != "x_mix":
            raise ValueError("initializer.sampling.x_fraction requires method: x_mix; replace method: aa_set with x_mix and retain aa_set and x_fraction")
        if "mask_fraction" in sampling and method != "mask_mix":
            raise ValueError("mask_fraction requires mask_mix")
        if sampling.get("pssm") is not None and method != "pssm":
            raise ValueError("pssm cannot be combined with another sampling method")
        if sampling.get("aa_set") is not None and method not in {"aa_set", "x_mix", "mask_mix"}:
            raise ValueError("aa_set requires aa_set, x_mix or mask_mix sampling")
        if method in {"aa_set", "x_mix"}:
            sampling.setdefault("aa_set", None)
        if method == "x_mix":
            sampling.setdefault("x_fraction", 0.8)
        return {"kind": kind, "sampling": sampling}
    if raw.get("sampling") is not None:
        raise ValueError(f"initializer.kind={kind} cannot also configure sampling")
    if kind == "from_mutator":
        if not raw.get("mutator"):
            raise ValueError("from_mutator requires initializer.mutator")
        if raw.get("generator") is not None:
            raise ValueError("from_mutator cannot also select a generator")
        if not raw.get("structure"):
            raise ValueError("from_mutator requires initializer.structure reference")
        if not isinstance(raw["structure"], (str, dict)):
            raise ValueError("initializer.structure must be a structure reference name")
        return {"kind": kind, "mutator": raw["mutator"], "structure": raw["structure"]}
    if raw.get("structure") is not None:
        raise ValueError("generator cannot also select initializer.structure; use named-file inputs in its specification")
    capabilities = generator_capabilities(generator, role="initializer")
    if raw.get("mutator"):
        capabilities.require_structure()
    for field in ("dplm", "rfd3"):
        if raw.get(field) is not None and not isinstance(raw[field], Mapping):
            raise ValueError(f"initializer.{field} must be a mapping")
    if raw.get("dplm_alias") is not None and (not isinstance(raw["dplm_alias"], str) or not raw["dplm_alias"].strip()):
        raise ValueError("initializer.dplm_alias must be a non-empty alias string")
    result = {"kind": kind, "generator": generator, "mutator": raw.get("mutator")}
    for key in (("dplm", "dplm_alias") if generator == "dplm" else ("rfd3",)):
        if raw.get(key) is not None:
            result[key] = raw[key]
    return result


def select_dplm_alias(section, initializer):
    if not isinstance(section, Mapping):
        raise ValueError("mutator must be a mapping")
    terms = section.get("mutator_terms") or {}
    enabled = section.get("enabled_aliases")
    alias = initializer.get("dplm_alias")
    if alias:
        term = terms.get(alias)
        if not isinstance(term, Mapping) or (enabled is not None and alias not in enabled):
            raise ValueError(f"initializer.dplm_alias is not an enabled DPLM alias: {alias!r}")
        kind = str(term.get("_type", "")).lower()
        if kind != "dplm" and "${" not in kind:
            raise ValueError(f"initializer.dplm_alias does not name a DPLM Mutator: {alias!r}")
        return alias
    aliases = [name for name, term in terms.items()
               if isinstance(term, Mapping) and str(term.get("_type", "")).lower() == "dplm"
               and (enabled is None or name in enabled)]
    if len(aliases) > 1:
        raise ValueError("Ambiguous DPLM initialization: set initializer.dplm_alias explicitly")
    return aliases[0] if aliases else None


def dplm_runner_configuration(cfg, *, resolve=False):
    """Compose only the chosen DPLM settings, using the shared config merger."""
    from astrolabe.config.component_config import merge_component_config

    initializer = cfg["initializer"]
    section = cfg.get("mutator") or {}
    terms = section.get("mutator_terms") or {}
    alias = select_dplm_alias(section, initializer)
    term = terms[alias] if alias else {}
    effective = merge_component_config(section, ("DPLM",), term, resolve=False)
    overrides = _plain(initializer.get("dplm") or {})
    with open_dict(effective):
        effective.pop("_type", None)
        for key, value in overrides.items():
            effective[key] = value
    plain = OmegaConf.to_container(effective, resolve=resolve, throw_on_missing=resolve)
    if plain.get("quality_filter_fallback_to_raw") or plain.get("quality_filter_max_rounds", 1) != 1:
        raise ValueError("DPLM initialization requires one quality-filter round and no fallback")
    if plain.get("quality_filter_attempt_num_samples", 0):
        raise ValueError("Set DPLM num_samples explicitly; quality_filter_attempt_num_samples is unsupported")
    if plain.get("daemon", True) is not True:
        raise ValueError("DPLM initialization requires daemon=true for seed-bound receipts")
    count = plain.get("num_samples", 1)
    if type(count) is not int or count < 1:
        raise ValueError("DPLM initialization num_samples must be a positive integer")
    return plain


def validate_rfd3_sample_selection(options):
    """Check the selected zero-based sample against the native request size.

    The initializer submits one specification; each native batch produces
    diffusion_batch_size samples. Actual output coverage is still checked
    after generation, since a planned sample is not proof of delivery.
    """
    counts = {}
    for field, minimum in _RFD3_SAMPLE_DEFAULTS.items():
        if field == "diffusion_batch_size" and field not in options:
            # Composed tasks declare this in initializer/rfd3.yaml. A direct
            # caller may leave it to the native engine; do not guess its default.
            continue
        value = options.get(field, minimum)
        if type(value) is not int or value < minimum:
            raise ValueError(f"initializer.rfd3.{field}: expected integer >= {minimum}; got {value!r}")
        counts[field] = value
    if "diffusion_batch_size" not in counts:
        return
    planned = counts["n_batches"] * counts["diffusion_batch_size"]
    if counts["sample_index"] >= planned:
        raise ValueError(
            f"initializer.rfd3.sample_index={counts['sample_index']} is outside the "
            f"{planned} planned native samples (n_batches={counts['n_batches']} * "
            f"diffusion_batch_size={counts['diffusion_batch_size']}); "
            f"select a zero-based index from 0 to {planned - 1}"
        )


def normalize_construction_config(cfg):
    """Publish canonical effective construction fields without model execution.

    No RNG, structures or model code is touched. Errors occur before publishing
    any change. Legacy direct paths are rejected: named_files owns file inputs.
    """
    raw = _plain(cfg)
    legacy_flag = raw.get("reinitialize_random_segments_with_dplm", False)
    if legacy_flag in (None, False, 0, "false", "False", "FALSE", "0", "no", "No", "NO"):
        legacy_flag = False
    elif legacy_flag in (True, 1, "true", "True", "TRUE", "1", "yes", "Yes", "YES"):
        legacy_flag = True
    else:
        raise ValueError("reinitialize_random_segments_with_dplm must be a boolean")
    init = normalize_initializer(raw.get("initializer"), legacy_dplm=legacy_flag)
    if init.get("generator") == "rfd3":
        # Resolve only these public controls, leaving inactive assets and model
        # settings untouched. This also validates interpolated request sizes.
        source = cfg if OmegaConf.is_config(cfg) else OmegaConf.create(cfg)
        validate_rfd3_sample_selection({
            field: OmegaConf.select(
                source, f"initializer.rfd3.{field}", default=default, throw_on_missing=True,
            )
            for field, default in _RFD3_SAMPLE_DEFAULTS.items()
            if field != "diffusion_batch_size" or field in (init.get("rfd3") or {})
        })
    if init.get("generator") == "dplm":
        alias = select_dplm_alias(raw.get("mutator") or {}, init)
        if alias:
            init["dplm_alias"] = alias
    from astrolabe.config.structure_reference_config import migrate_structure_references
    references, selection, mutator = migrate_structure_references(raw)
    if init["kind"] == "from_mutator" and isinstance(init["structure"], dict):
        old = init["structure"]
        unknown = set(old) - {"source", "chain_map", "allow_partial_mapping"}
        if unknown or old.get("allow_partial_mapping"):
            raise ValueError("Legacy partial structure initialization is unsupported; use an explicit complete structure reference")
        source = old.get("source")
        if source not in (raw.get("named_files") or {}):
            raise ValueError("initializer.structure.source must be a named_files alias; register direct paths in named_files")
        name = "initializer_reference"
        matches = [key for key, ref in references.items()
                   if ref.get("file") == source and ref.get("chain_map") == old.get("chain_map")]
        if len(matches) > 1:
            raise ValueError("Ambiguous legacy initializer reference; select a structure reference name explicitly")
        if matches:
            name = matches[0]
        else:
            if name in references:
                raise ValueError("Legacy initializer reference name collides with structure_references.initializer_reference")
            references[name] = {"file": source, "chain_map": old.get("chain_map"), "sequence_policy": "length_only"}
        init["structure"] = name
    from astrolabe.config.structure_reference_config import validate_structure_references
    validate_structure_references(references, raw.get("named_files") or {})
    if init["kind"] == "from_mutator" and init["structure"] not in references:
        raise ValueError(f"initializer.structure: unknown structure reference {init['structure']!r}")
    updates = {"initializer": init, "structure_references": references, "reference_selection": selection}
    if mutator is not None:
        updates["mutator"] = mutator
    def validate_sampling_references(value):
        if isinstance(value, dict):
            for item in value.values():
                validate_sampling_references(item)
        elif isinstance(value, list):
            for item in value:
                validate_sampling_references(item)
        elif isinstance(value, str):
            for key in ("aa_set", "pssm", "mask_fraction", "x_fraction"):
                old_reference = "${initializer." + key + "}"
                canonical_reference = "${initializer.sampling." + key + "}"
                if old_reference in value:
                    raise ValueError(f"Retired sampling reference {old_reference}; replace it with {canonical_reference}")

    validate_sampling_references(raw)
    if OmegaConf.is_config(cfg):
        with open_dict(cfg):
            for key, value in updates.items():
                cfg[key] = value
            cfg.pop("structure_start", None)
            cfg.pop("reinitialize_random_segments_with_dplm", None)
    else:
        cfg.update(updates)
        cfg.pop("structure_start", None)
        cfg.pop("reinitialize_random_segments_with_dplm", None)
    return init
