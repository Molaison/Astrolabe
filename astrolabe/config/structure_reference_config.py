"""Model-free named-file reference and reference-selection configuration."""
from __future__ import annotations
import math
import re
from dataclasses import dataclass
from typing import Any
from omegaconf import OmegaConf
from astrolabe.config.expression_typecheck import expression_source

REFERENCE_SCORE_SYMBOLS = (
    "reference_tmscore", "reference_gate_passed", "reference_tmscore_threshold",
    "reference_soft_select_candidate_count", "reference_soft_select_selected_index",
    "reference_hotspot_score", "reference_hotspot_threshold", "reference_hotspot_passed",
)

@dataclass(frozen=True)
class ReferenceTmScoreConfig:
    enabled: bool = True
    threshold: float = 0.85


@dataclass(frozen=True)
class HotspotGateConfig:
    enabled: bool = False
    expression: str = "pair_hotspot_support"
    floor: float = 0.25
    reference_fraction: float = 0.8
    tolerance: float = 0.05


@dataclass(frozen=True)
class StructureReferenceSpec:
    oligo: str
    structure_alias: str
    chain_map: dict[str, str]


@dataclass(frozen=True)
class ReferenceSelectionConfig:
    mode: str
    gate_timing: tuple[str, ...]
    aggregate: str
    references: dict[str, StructureReferenceSpec]
    reference_tmscore: ReferenceTmScoreConfig
    hotspot_gate: HotspotGateConfig
    sequence_policy: str = "strict"

    @classmethod
    def from_raw(cls, raw_value: Any, references=None) -> "ReferenceSelectionConfig | None":
        if raw_value is None:
            return None
        raw = _to_plain(raw_value)
        if raw in ({}, "null", "None"):
            return None
        if not isinstance(raw, dict):
            raise ValueError("reference_selection must be a mapping.")

        if references is not None:
            raw = dict(raw)
            if "sequence_policy" in raw:
                raise ValueError("sequence_policy belongs to each structure_references entry")
            names = raw.get("references")
            if not isinstance(names, (list, tuple)) or not names:
                raise ValueError("reference_selection.references must be a non-empty list of structure reference names")
            if len(set(names)) != len(names):
                raise ValueError("reference_selection.references contains duplicate names")
            selected = {}
            for name in names:
                if name not in references:
                    raise ValueError(f"reference_selection references unknown structure reference {name!r}")
                ref = references[name]
                oligo = ref.get("oligo")
                if not oligo:
                    raise ValueError(f"structure_references.{name}.oligo is required for reference selection")
                if oligo in selected:
                    raise ValueError(f"reference_selection has competing references for oligomer {oligo!r}")
                selected[oligo] = {"structure_alias": ref["file"], "chain_map": ref["chain_map"]}
            raw["references"] = selected
        allowed = {
            "mode",
            "gate_timing",
            "aggregate",
            "sequence_policy",
            "references",
            "reference_tmscore",
            "hotspot_gate",
        }
        unknown = sorted(set(raw.keys()) - allowed)
        if unknown:
            raise ValueError(f"reference_selection has unsupported fields: {unknown}.")

        mode = str(raw.get("mode", "repredict_gate")).strip()
        if mode not in {"repredict_gate", "soft_select"}:
            raise ValueError(
                "reference_selection.mode must be one of: repredict_gate, soft_select."
            )

        timings_raw = raw.get("gate_timing", ["step0", "pre_accept"])
        timings = _as_string_tuple(timings_raw, field="reference_selection.gate_timing")
        allowed_timings = {"step0", "pre_accept", "stage_transition"}
        bad_timings = sorted(set(timings) - allowed_timings)
        if bad_timings:
            raise ValueError(
                f"reference_selection.gate_timing has unsupported values: {bad_timings}."
            )

        aggregate = str(raw.get("aggregate", "min")).strip()
        if aggregate != "min":
            raise ValueError("reference_selection.aggregate currently supports only 'min'.")

        sequence_policy = str(raw.get("sequence_policy", "strict")).strip()
        if sequence_policy not in {"strict", "length_only"}:
            raise ValueError(
                "reference_selection.sequence_policy must be one of: strict, length_only."
            )

        references_raw = raw.get("references")
        if references_raw == "???":
            raise ValueError("reference_selection.references: mandatory value is missing")
        if not isinstance(references_raw, dict) or not references_raw:
            raise ValueError("reference_selection.references must be a non-empty mapping.")
        references: dict[str, StructureReferenceSpec] = {}
        for oligo_raw, ref_raw in references_raw.items():
            oligo = str(oligo_raw).strip()
            if not oligo:
                raise ValueError("reference_selection.references contains an empty oligo.")
            if not isinstance(ref_raw, dict):
                raise ValueError(f"reference_selection.references.{oligo} must be a mapping.")
            ref_unknown = sorted(set(ref_raw.keys()) - {"structure_alias", "chain_map"})
            if ref_unknown:
                raise ValueError(
                    f"reference_selection.references.{oligo} has unsupported fields: {ref_unknown}."
                )
            structure_alias = str(ref_raw.get("structure_alias", "")).strip()
            if not structure_alias:
                raise ValueError(
                    f"reference_selection.references.{oligo}.structure_alias is required."
                )
            chain_map_raw = ref_raw.get("chain_map")
            if not isinstance(chain_map_raw, dict) or not chain_map_raw:
                raise ValueError(
                    f"reference_selection.references.{oligo}.chain_map must be a non-empty mapping."
                )
            chain_map = {
                str(input_chain).strip(): str(proto).strip()
                for input_chain, proto in chain_map_raw.items()
            }
            if any(not k or not v for k, v in chain_map.items()):
                raise ValueError(
                    f"reference_selection.references.{oligo}.chain_map cannot contain empty keys/values."
                )
            references[oligo] = StructureReferenceSpec(
                oligo=oligo,
                structure_alias=structure_alias,
                chain_map=chain_map,
            )

        tm_raw = raw.get("reference_tmscore") or {}
        if not isinstance(tm_raw, dict):
            raise ValueError("reference_selection.reference_tmscore must be a mapping.")
        tm_unknown = sorted(set(tm_raw.keys()) - {"enabled", "threshold"})
        if tm_unknown:
            raise ValueError(
                f"reference_selection.reference_tmscore has unsupported fields: {tm_unknown}."
            )
        if type(tm_raw.get("enabled", True)) is not bool:
            raise ValueError("reference_selection.reference_tmscore.enabled must be boolean")
        tm_threshold = _float_in_unit_interval(
            tm_raw.get("threshold", 0.85),
            field="reference_selection.reference_tmscore.threshold",
        )
        reference_tmscore = ReferenceTmScoreConfig(
            enabled=bool(tm_raw.get("enabled", True)),
            threshold=tm_threshold,
        )

        hotspot_raw = raw.get("hotspot_gate") or {}
        if not isinstance(hotspot_raw, dict):
            raise ValueError("reference_selection.hotspot_gate must be a mapping.")
        hotspot_unknown = sorted(
            set(hotspot_raw.keys())
            - {"enabled", "expression", "floor", "reference_fraction", "tolerance"}
        )
        if hotspot_unknown:
            raise ValueError(
                f"reference_selection.hotspot_gate has unsupported fields: {hotspot_unknown}."
            )
        if type(hotspot_raw.get("enabled", False)) is not bool:
            raise ValueError("reference_selection.hotspot_gate.enabled must be boolean")
        hotspot_gate = HotspotGateConfig(
            enabled=bool(hotspot_raw.get("enabled", False)),
            expression=(expression_source(
                hotspot_raw.get("expression", "pair_hotspot_support"),
                path="reference_selection.hotspot_gate.expression",
            ) if hotspot_raw.get("enabled", False) else
                str(hotspot_raw.get("expression", "pair_hotspot_support")).strip() or "pair_hotspot_support"),
            floor=_float_in_unit_interval(
                hotspot_raw.get("floor", 0.25),
                field="reference_selection.hotspot_gate.floor",
            ),
            reference_fraction=_float_in_unit_interval(
                hotspot_raw.get("reference_fraction", 0.8),
                field="reference_selection.hotspot_gate.reference_fraction",
            ),
            tolerance=_float_in_unit_interval(
                hotspot_raw.get("tolerance", 0.05),
                field="reference_selection.hotspot_gate.tolerance",
            ),
        )

        return cls(
            mode=mode,
            gate_timing=timings,
            aggregate=aggregate,
            references=references,
            reference_tmscore=reference_tmscore,
            hotspot_gate=hotspot_gate,
            sequence_policy=sequence_policy,
        )



def _to_plain(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _as_string_tuple(value: Any, *, field: str) -> tuple[str, ...]:
    value = _to_plain(value)
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        raise ValueError(f"{field} must be a string or list of strings.")
    out = tuple(str(item).strip() for item in items if str(item).strip())
    if not out:
        raise ValueError(f"{field} cannot be empty.")
    return out


def _float_in_unit_interval(value: Any, *, field: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric.") from exc
    if not math.isfinite(parsed) or parsed < 0.0 or parsed > 1.0:
        raise ValueError(f"{field} must be within [0, 1].")
    return parsed


def reference_directory_name(name):
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name).strip())
    if label in {"", ".", ".."}:
        raise ValueError(f"Invalid structure reference directory identity: {name!r}")
    return label


def validate_structure_references(references, named_files):
    if not isinstance(references, dict):
        raise ValueError("structure_references must be a mapping")
    labels = set()
    for name, spec in references.items():
        if not isinstance(name, str) or not name or not isinstance(spec, dict):
            raise ValueError("structure_references entries require a name and mapping")
        label = reference_directory_name(name)
        if label in labels:
            raise ValueError(f"Ambiguous structure reference directory name: {name!r}")
        labels.add(label)
        unknown = set(spec) - {"file", "oligo", "chain_map", "sequence_policy"}
        if unknown:
            raise ValueError(f"structure_references.{name} has unsupported fields: {sorted(unknown)}")
        alias = spec.get("file")
        if not isinstance(alias, str) or alias not in named_files:
            raise ValueError(f"structure_references.{name}.file: undefined named_files alias {alias!r}")
        if name in named_files and name != alias:
            raise ValueError(f"structure reference {name!r} shadows a different named_files alias")
        mapping = spec.get("chain_map")
        if (not isinstance(mapping, dict) or not mapping
                or any(not isinstance(k, str) or not k or not isinstance(v, str) or not v for k, v in mapping.items())):
            raise ValueError(f"structure_references.{name}.chain_map must map input chains to protomers")
        if spec.get("sequence_policy", "strict") not in {"strict", "length_only"}:
            raise ValueError(f"structure_references.{name}.sequence_policy must be strict or length_only")
        oligo = spec.get("oligo")
        if oligo is not None and (not isinstance(oligo, str) or sorted(mapping.values()) != sorted(oligo)):
            raise ValueError(f"structure_references.{name}.chain_map must match its oligo exactly")


def migrate_structure_references(raw):
    """Legacy structure_start only translates; it owns no runtime state."""
    from copy import deepcopy
    references = deepcopy(raw.get("structure_references") or {})
    selection = deepcopy(raw.get("reference_selection"))
    old = raw.get("structure_start")
    if old is not None:
        if references or selection is not None:
            raise ValueError("Ambiguous structure_start with structure_references/reference_selection; use only canonical references")
        config = ReferenceSelectionConfig.from_raw(old)
        if config is not None:
            references = {
                oligo: {"file": ref.structure_alias, "oligo": oligo,
                        "chain_map": ref.chain_map, "sequence_policy": config.sequence_policy}
                for oligo, ref in config.references.items()
            }
            selection = {key: value for key, value in old.items() if key not in {"references", "sequence_policy"}}
            selection["references"] = list(references)
    validate_structure_references(references, raw.get("named_files") or {})
    ReferenceSelectionConfig.from_raw(selection, references)
    mutator = deepcopy(raw.get("mutator"))
    if isinstance(mutator, dict):
        def migrate(node):
            if not isinstance(node, dict):
                return
            for key, value in list(node.items()):
                if key == "supplemental_structures":
                    entries = [value] if isinstance(value, str) else value or []
                    if "structure_start_reference" in entries:
                        if old is None:
                            raise ValueError("structure_start_reference requires legacy structure_start; use explicit structure reference names")
                        node[key] = [name for entry in entries for name in (list(references) if entry == "structure_start_reference" else [entry])]
                elif isinstance(value, dict):
                    migrate(value)
        migrate(mutator)
    return references, selection, mutator
