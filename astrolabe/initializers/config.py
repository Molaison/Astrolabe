"""Single, model-free migration boundary for initial construction configuration.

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


KINDS = ("sequence_sampling", "from_mutator", "generator")
_ALIASES = {
    "none": "random", "default": "random", "aa-set": "aa_set", "aaset": "aa_set",
    "mask-mix": "mask_mix", "maskmix": "mask_mix", "all-a": "all_a", "alla": "all_a",
    "x-mix": "x_mix", "xmix": "x_mix", "rfd-3": "rfd3",
    "start-from-structure": "structure", "start_from_structure": "structure",
    "existing-structure": "structure", "existing_structure": "structure",
}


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
    path = Path(__file__).resolve().parents[2] / "config/components/initializer.yaml"
    return _plain(OmegaConf.load(path).initializer.rfd3)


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
    if mode is not None and kind is not None:
        raise ValueError("Ambiguous initializer: use kind or legacy mode, never both")
    if legacy_dplm:
        if kind is not None or mode not in (None, "random", "dplm"):
            raise ValueError("Ambiguous legacy DPLM flag and initializer configuration")
        mode = "dplm"
    # Null compatibility defaults are not selections.
    if kind is None:
        mode = _ALIASES.get(str(mode or "random").lower(), str(mode or "random").lower())
        allowed_modes = {"random", "aa_set", "mask_mix", "all_a", "x_mix", "pssm", "structure", "dplm", "rfd3"}
        if mode not in allowed_modes:
            raise ValueError(f"Unknown initializer.mode={mode!r}; use initializer.kind in {KINDS}")
        canonical_fields = {"sampling", "generator", "mutator"}
        if any(raw.get(key) is not None for key in canonical_fields):
            raise ValueError("Ambiguous legacy initializer.mode with canonical sampling/generator/mutator fields")
        kind = "from_mutator" if mode == "structure" else "generator" if mode in {"dplm", "rfd3"} else "sequence_sampling"
        raw["kind"] = kind
        if kind != "sequence_sampling" and any(raw.get(key) is not None for key in ("aa_set", "pssm", "mask_fraction", "x_fraction")):
            raise ValueError("Ambiguous legacy initializer: sampling parameters with a structure/generator mode")
        if kind == "sequence_sampling" and raw.get("sequence_designer"):
            raise ValueError("Sequence sampling cannot also select a legacy sequence_designer")
        if kind == "sequence_sampling":
            sampling = {"method": "aa_set" if mode in {"all_a", "x_mix"} else mode}
            for key in ("aa_set", "pssm", "mask_fraction", "x_fraction"):
                if raw.get(key) is not None:
                    sampling[key] = raw[key]
            if mode == "all_a":
                if "x_fraction" in sampling:
                    raise ValueError("Ambiguous all_a with x_fraction; use explicit aa_set parameters")
                if sampling.get("aa_set") not in (None, "A", ["A"]):
                    raise ValueError("Ambiguous all_a with a different aa_set")
                sampling["aa_set"] = "A"
            if mode == "x_mix":
                sampling.setdefault("x_fraction", 0.8)
            raw["sampling"] = sampling
        else:
            raw["mutator"] = raw.get("sequence_designer")
            if kind == "generator":
                raw["generator"] = mode
        for key in ("aa_set", "pssm", "mask_fraction", "x_fraction", "sequence_designer"):
            raw.pop(key, None)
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
        if method not in {"random", "aa_set", "mask_mix", "pssm"}:
            raise ValueError("initializer.sampling.method must be random, aa_set, mask_mix or pssm; all_a/x_mix are aa_set parameters")
        required = {"pssm": "pssm", "mask_mix": "mask_fraction"}.get(method)
        if required and sampling.get(required) is None:
            raise ValueError(f"initializer.sampling.{required} is required for {method}")
        for field in ("mask_fraction", "x_fraction"):
            if field in sampling:
                _fraction(sampling[field], f"initializer.sampling.{field}")
        if "x_fraction" in sampling and method != "aa_set":
            raise ValueError("x_fraction parameterizes aa_set only")
        if "mask_fraction" in sampling and method != "mask_mix":
            raise ValueError("mask_fraction requires mask_mix")
        if sampling.get("pssm") is not None and method != "pssm":
            raise ValueError("pssm cannot be combined with another sampling method")
        if sampling.get("aa_set") is not None and method not in {"aa_set", "mask_mix"}:
            raise ValueError("aa_set requires aa_set or mask_mix sampling")
        if method == "aa_set":
            sampling.setdefault("aa_set", None)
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
    if generator not in {"dplm", "rfd3"}:
        raise ValueError("initializer.generator must be dplm or rfd3")
    if generator == "dplm" and raw.get("mutator"):
        raise ValueError("DPLM post-generator Mutator requires coordinates; sequence-only DPLM does not provide them")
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
    from astrolabe.component_config import merge_component_config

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


def normalize_construction_config(cfg):
    """Translate legacy config once, publishing only canonical effective fields.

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
    if init.get("generator") == "dplm":
        alias = select_dplm_alias(raw.get("mutator") or {}, init)
        if alias:
            init["dplm_alias"] = alias
    from astrolabe.structure_reference_config import migrate_structure_references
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
    from astrolabe.structure_reference_config import validate_structure_references
    validate_structure_references(references, raw.get("named_files") or {})
    if init["kind"] == "from_mutator" and init["structure"] not in references:
        raise ValueError(f"initializer.structure: unknown structure reference {init['structure']!r}")
    updates = {"initializer": init, "structure_references": references, "reference_selection": selection}
    if mutator is not None:
        updates["mutator"] = mutator
    # Saved legacy callers can reference the old sampling fields. Translate
    # those references along with their producer, without retaining aliases.
    def migrate_sampling_references(value):
        if isinstance(value, dict):
            return {key: migrate_sampling_references(item) for key, item in value.items()}
        if isinstance(value, list):
            return [migrate_sampling_references(item) for item in value]
        if isinstance(value, str):
            for key in ("aa_set", "pssm", "mask_fraction", "x_fraction"):
                old_reference = "${initializer." + key + "}"
                canonical_reference = "${initializer.sampling." + key + "}"
                value = value.replace(old_reference, canonical_reference)
        return value

    updates = migrate_sampling_references(updates)
    for key, value in raw.items():
        if key not in updates:
            translated = migrate_sampling_references(value)
            if translated != value:
                updates[key] = translated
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
