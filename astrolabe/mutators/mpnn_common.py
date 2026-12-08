"""Pure shared helpers for MPNN-family mutators.

All helpers here take explicit state/context arguments rather than reading
process-global state, keeping multi-state grouping, payload naming, selector
score ledger propagation, and single-chain assembly validation testable in
isolation.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
import json
import pathlib
import re
from typing import Any

from astrolabe.core.identity import SegmentRef
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.utils.mmcif_ids import int_id_to_str_id


def strip_private_features(features: Mapping[str, object]) -> dict[str, object]:
    """Return a shallow copy excluding internal underscore-prefixed keys."""
    return {
        key: value
        for key, value in features.items()
        if not str(key).startswith("_")
    }


def primary_features(input_feat: Mapping[str, object]) -> dict[str, object]:
    """Return a shallow feature dict without supplemental structure entries."""
    features = dict(input_feat)
    features.pop("supplemental_inputs", None)
    return features


def split_residue_tokens(value: object) -> list[str]:
    """Normalize a residue token string or sequence to a list of tokens."""
    if value in (None, "", "None"):
        return []
    if isinstance(value, str):
        return [item for item in value.split() if item]
    return [str(item) for item in value]


def multi_state_compatibility_key(features: Mapping[str, object]) -> tuple[object, ...]:
    """Return the batching compatibility key for grouped multi-state MPNN runs."""
    return tuple(
        features.get(key, "")
        for key in (
            "parse_these_chains_only",
            "symmetry_residues",
            "symmetry_weights",
            "global_transmembrane_label",
        )
    )


def sync_protomer_segments(
    oligo_name: str,
    *,
    protomers: Mapping[str, Any],
    segments: Mapping[str, Any],
) -> set[SegmentRef]:
    """Collect mutable protein SegmentRef identities present in ``oligo_name``."""
    sync: set[SegmentRef] = set()
    for proto_name in str(oligo_name):
        protomer = protomers.get(proto_name)
        if protomer is None:
            continue
        if getattr(protomer, "type", None) != ProtomerTypes.PROTEIN:
            continue
        if int(getattr(protomer, "mutable_length", 0) or 0) <= 0:
            continue

        component_keys: list[SegmentRef] = []
        for component_name in getattr(protomer, "components", []) or []:
            segment = segments.get(component_name)
            if segment is None or getattr(segment, "is_fixed", False):
                continue
            if segment.identity is None:
                raise ValueError(
                    f"Unregistered Segment {component_name!r} in multistate Mutator input"
                )
            component_keys.append(segment.identity)
        if not component_keys:
            raise ValueError(
                f"Mutable design template {proto_name!r} has no declared mutable Segment"
            )
        sync.update(component_keys)
    return sync


def group_shared_protomer_features(
    feature_by_oligo: Mapping[str, Mapping[str, object]],
    *,
    protomers: Mapping[str, Any],
    segments: Mapping[str, Any],
) -> list[list[tuple[str, dict[str, object]]]]:
    """Partition oligomer feature dicts into synchronized shared-Segment groups."""
    buckets: dict[tuple[object, ...], list[tuple[str, dict[str, object]]]] = defaultdict(list)
    for oligo_name, features in feature_by_oligo.items():
        buckets[multi_state_compatibility_key(features)].append(
            (oligo_name, dict(features))
        )

    groups: list[list[tuple[str, dict[str, object]]]] = []
    for bucket_items in buckets.values():
        remaining = list(bucket_items)
        while remaining:
            group = [remaining.pop(0)]
            group_protos = sync_protomer_segments(
                group[0][0], protomers=protomers, segments=segments
            )
            changed = True
            while changed:
                changed = False
                for item in list(remaining):
                    item_protos = sync_protomer_segments(
                        item[0], protomers=protomers, segments=segments
                    )
                    if group_protos and item_protos and group_protos.intersection(item_protos):
                        remaining.remove(item)
                        group.append(item)
                        group_protos.update(item_protos)
                        changed = True
            groups.append(group)
    return groups


def safe_group_name(value: str, *, step: int) -> str:
    """Format a filesystem-safe step-prefixed identifier for a multi-state group."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "group"))
    return f"step_{int(step):03d}_{safe}"


def resolve_payload_dir(
    *,
    root: pathlib.Path,
    name: str,
    subdir: str,
    alias: str | None = None,
) -> pathlib.Path:
    """Create and return the payload directory for multi-state MPNN inputs."""
    path = pathlib.Path(root) / str(name)
    if alias is not None:
        safe_alias = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(alias))
        path = path / safe_alias
    path = path / str(subdir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_group_json(
    payload_dir: pathlib.Path,
    group_name: str,
    kind: str,
    value: Any,
) -> pathlib.Path:
    """Write a canonical sorted JSON payload file for a grouped MPNN call."""
    path = payload_dir / f"{group_name}.{kind}.json"
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    return path


def preserve_selector_score_ledger(
    runtime_config: dict[str, Any] | None,
    *,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Copy ``runtime_config`` with ``extra`` while preserving shared selector score contexts."""
    runtime = {**(runtime_config or {}), **(extra or {})}
    if runtime.get("record_mutator_selector_scores") and runtime_config is not None:
        runtime["mutator_selector_score_contexts"] = runtime_config.setdefault(
            "mutator_selector_score_contexts",
            [],
        )
    return runtime


def segment_use_counts(
    all_protomers: Mapping[str, Any],
    segments: Mapping[str, Any],
) -> Counter[int]:
    """Count how many protomer component slots reference each Segment object."""
    return Counter(
        id(segments[component])
        for protomer in all_protomers.values()
        for component in protomer.components
    )


def resolve_single_designable_protein_chain(
    assembly: str,
    *,
    all_protomers: Mapping[str, Any],
    mutable_protomers: Mapping[str, Any],
    error_message: str,
) -> tuple[str, str]:
    """Return the unique ``(chain_id, protomer_name)`` for an exclusive protein mutator."""
    proteins = [
        (int_id_to_str_id(index), name)
        for index, name in enumerate(assembly, 1)
        if all_protomers[name].type == ProtomerTypes.PROTEIN
    ]
    if len(proteins) != 1 or proteins[0][1] not in mutable_protomers:
        raise ValueError(error_message)
    return proteins[0]
