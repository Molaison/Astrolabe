"""Pure reference codecs and index-map helpers for design data blobs.

These codecs and helpers operate strictly on immutable ``DataStore`` blobs and
typed design values without touching process-global runtime state.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal

from astrolabe.core.folding_input import Template

from .store import DataStore, JSONCodec
from .types import (
    Blob,
    Candidate,
    Key,
    SegmentPlacement,
    SequenceEntity,
    key_for,
)

_CHEMICAL_CODEC = JSONCodec("astrolabe.legacy.chemical/v1")
_INDEX_MAP_CODEC = JSONCodec("astrolabe.legacy.index-map/v1")
_JSON = JSONCodec()

_TEMPLATE_FIELDS = ("mmcif", "query_to_template_map")
_TEMPLATE_REFERENCE = "$legacy_template/v1"


class UnsupportedLegacyState(ValueError):
    """Legacy state cannot be represented without losing scientific meaning."""


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _decode_json(data: bytes) -> Any:
    return json.loads(
        data.decode("utf-8"),
        parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"invalid JSON constant {value!r}")
        ),
    )


def _content_sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class LegacyTemplateCodec:
    """Explicit canonical codec for the legacy protein homology Template."""

    identity = "astrolabe.legacy.template/v1"

    def canonical_payload(self, value: Any) -> dict[str, Any]:
        if type(value) is not Template:
            raise UnsupportedLegacyState(
                "legacy template codec only accepts "
                "astrolabe.core.folding_input.Template"
            )
        observed_fields = tuple(field.name for field in fields(value))
        if observed_fields != _TEMPLATE_FIELDS:
            raise UnsupportedLegacyState(
                "legacy Template fields changed and require an explicit codec update: "
                f"{observed_fields!r}"
            )

        mmcif = value.mmcif
        if mmcif is None:
            mmcif_payload = None
        elif isinstance(mmcif, str):
            encoded = mmcif.encode("utf-8")
            mmcif_payload = {
                "content": mmcif,
                "dtype": "utf-8",
                "shape": [len(encoded)],
                "sha256": _content_sha256(encoded),
            }
        else:
            raise UnsupportedLegacyState(
                "legacy Template.mmcif must be a string or None"
            )

        mapping = value.query_to_template_map
        if not isinstance(mapping, Mapping):
            raise UnsupportedLegacyState(
                "legacy Template.query_to_template_map must be a mapping"
            )
        pairs = []
        for query, target in mapping.items():
            if (
                type(query) is not int
                or type(target) is not int
            ):
                raise UnsupportedLegacyState(
                    "legacy Template query/template indices must be integers"
                )
            pairs.append([query, target])
        pairs.sort(key=lambda item: item[0])
        return {
            "schema": self.identity,
            "template_type": (
                f"{Template.__module__}.{Template.__qualname__}"
            ),
            "fields": list(_TEMPLATE_FIELDS),
            "mmcif": mmcif_payload,
            "query_to_template_map": {
                "dtype": "python-int",
                "shape": [len(pairs), 2],
                "sha256": _content_sha256(_json_bytes(pairs)),
                "entries": pairs,
            },
        }

    def encode(self, value: Any) -> bytes:
        return _json_bytes(self.canonical_payload(value))

    def decode(self, data: bytes) -> Template:
        if not isinstance(data, bytes):
            raise TypeError("encoded legacy Template data must be bytes")
        value = _decode_json(data)
        if not isinstance(value, dict) or set(value) != {
            "schema",
            "template_type",
            "fields",
            "mmcif",
            "query_to_template_map",
        }:
            raise ValueError("invalid legacy Template payload")
        if value["schema"] != self.identity:
            raise ValueError("legacy Template schema mismatch")
        expected_type = f"{Template.__module__}.{Template.__qualname__}"
        if value["template_type"] != expected_type:
            raise ValueError("legacy Template type mismatch")
        if value["fields"] != list(_TEMPLATE_FIELDS):
            raise ValueError("legacy Template field list mismatch")

        mmcif_value = value["mmcif"]
        if mmcif_value is None:
            mmcif = None
        else:
            if not isinstance(mmcif_value, dict) or set(mmcif_value) != {
                "content",
                "dtype",
                "shape",
                "sha256",
            }:
                raise ValueError("invalid legacy Template mmCIF payload")
            mmcif = mmcif_value["content"]
            if not isinstance(mmcif, str) or mmcif_value["dtype"] != "utf-8":
                raise ValueError("invalid legacy Template mmCIF content")
            encoded = mmcif.encode("utf-8")
            if mmcif_value["shape"] != [len(encoded)]:
                raise ValueError("legacy Template mmCIF shape mismatch")
            if mmcif_value["sha256"] != _content_sha256(encoded):
                raise ValueError("legacy Template mmCIF content hash mismatch")

        mapping_value = value["query_to_template_map"]
        if not isinstance(mapping_value, dict) or set(mapping_value) != {
            "dtype",
            "shape",
            "sha256",
            "entries",
        }:
            raise ValueError("invalid legacy Template map payload")
        entries = mapping_value["entries"]
        if mapping_value["dtype"] != "python-int" or not isinstance(entries, list):
            raise ValueError("invalid legacy Template map dtype")
        if mapping_value["shape"] != [len(entries), 2]:
            raise ValueError("legacy Template map shape mismatch")
        if mapping_value["sha256"] != _content_sha256(_json_bytes(entries)):
            raise ValueError("legacy Template map content hash mismatch")
        query_to_template_map = {}
        for entry in entries:
            if (
                not isinstance(entry, list)
                or len(entry) != 2
                or type(entry[0]) is not int
                or type(entry[1]) is not int
            ):
                raise ValueError("legacy Template map entries must be integer pairs")
            if entry[0] in query_to_template_map:
                raise ValueError("legacy Template map contains duplicate query indices")
            query_to_template_map[entry[0]] = entry[1]
        return Template(
            mmcif=mmcif,
            query_to_template_map=query_to_template_map,
        )

    def references(self, value: Template) -> tuple[Blob, ...]:
        self.canonical_payload(value)
        return ()

    def compatibility_key(self) -> tuple[str, str]:
        return (type(self).__name__, self.identity)


_TEMPLATE_CODEC = LegacyTemplateCodec()


def _blob_record(blob: Blob) -> dict[str, str]:
    return {"codec": blob.codec, "digest": blob.identity.digest}


def _blob_from_record(value: Any) -> Blob:
    if not isinstance(value, Mapping) or set(value) != {"codec", "digest"}:
        raise UnsupportedLegacyState("invalid legacy Blob record")
    codec = value["codec"]
    digest = value["digest"]
    if not isinstance(codec, str) or not codec:
        raise UnsupportedLegacyState("invalid legacy Blob codec")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise UnsupportedLegacyState("invalid legacy Blob digest")
    return Blob(Key(digest), codec)


def _template_references(value: Any) -> list[Blob]:
    if isinstance(value, Mapping):
        if set(value) == {_TEMPLATE_REFERENCE}:
            reference = value[_TEMPLATE_REFERENCE]
            if not isinstance(reference, Mapping) or set(reference) != {
                "blob",
                "fields",
                "mmcif_sha256",
                "query_to_template_map_sha256",
            }:
                raise UnsupportedLegacyState("invalid legacy Template reference")
            if reference["fields"] != list(_TEMPLATE_FIELDS):
                raise UnsupportedLegacyState(
                    "legacy Template reference field list mismatch"
                )
            for name in ("mmcif_sha256", "query_to_template_map_sha256"):
                digest = reference[name]
                if name == "mmcif_sha256" and digest is None:
                    continue
                if (
                    not isinstance(digest, str)
                    or len(digest) != 64
                    or any(character not in "0123456789abcdef" for character in digest)
                ):
                    raise UnsupportedLegacyState(
                        f"invalid legacy Template {name}"
                    )
            return [_blob_from_record(reference.get("blob"))]
        result = []
        for item in value.values():
            result.extend(_template_references(item))
        return result
    if isinstance(value, list):
        result = []
        for item in value:
            result.extend(_template_references(item))
        return result
    return []


def decode_legacy_templates(value: Any, *, data: DataStore) -> Any:
    """Recursively reconstruct explicit Template references in legacy metadata."""

    if not isinstance(data, DataStore):
        raise TypeError("data must be a DataStore")
    if isinstance(value, Mapping):
        if set(value) == {_TEMPLATE_REFERENCE}:
            reference = value[_TEMPLATE_REFERENCE]
            blobs = _template_references(value)
            if len(blobs) != 1:
                raise UnsupportedLegacyState("invalid legacy Template reference")
            blob = blobs[0]
            template = data.get(blob, _TEMPLATE_CODEC)
            payload = _TEMPLATE_CODEC.canonical_payload(template)
            mmcif = payload["mmcif"]
            if reference.get("fields") != payload["fields"]:
                raise UnsupportedLegacyState("legacy Template field reference mismatch")
            if reference.get("mmcif_sha256") != (
                None if mmcif is None else mmcif["sha256"]
            ):
                raise UnsupportedLegacyState("legacy Template mmCIF reference mismatch")
            if reference.get("query_to_template_map_sha256") != payload[
                "query_to_template_map"
            ]["sha256"]:
                raise UnsupportedLegacyState(
                    "legacy Template query-map reference mismatch"
                )
            return template
        return {
            str(key): decode_legacy_templates(item, data=data)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [decode_legacy_templates(item, data=data) for item in value]
    return value


class _LegacyTopologyCodec(JSONCodec):
    """Topology JSON that closes over canonical legacy Template blobs."""

    def references(self, value: Any) -> tuple[Blob, ...]:
        super().references(value)
        return tuple(_template_references(value))

    def compatibility_key(self) -> tuple[str, str]:
        # Existing readers use JSONCodec with this same identity.
        return (JSONCodec.__name__, self.identity)


_TOPOLOGY_CODEC = _LegacyTopologyCodec("astrolabe.legacy.topology/v1")


class LegacyFileBytesCodec:
    """Owner codec for immutable bytes read from a legacy structure file."""

    identity = "astrolabe.legacy.file-bytes/v1"

    def encode(self, value: bytes) -> bytes:
        if not isinstance(value, bytes):
            raise TypeError("legacy artifact content must be bytes")
        return value

    def decode(self, data: bytes) -> bytes:
        if not isinstance(data, bytes):
            raise TypeError("encoded legacy artifact content must be bytes")
        return bytes(data)

    def references(self, value: bytes) -> tuple[Blob, ...]:
        if not isinstance(value, bytes):
            raise TypeError("legacy artifact content must be bytes")
        return ()

    def compatibility_key(self) -> tuple[str, str]:
        return (type(self).__name__, self.identity)


_FILE_BYTES_CODEC = LegacyFileBytesCodec()
LEGACY_REFERENCE_CODECS = (
    _CHEMICAL_CODEC,
    _INDEX_MAP_CODEC,
    _TOPOLOGY_CODEC,
    _TEMPLATE_CODEC,
    _FILE_BYTES_CODEC,
)


def _canonical_metadata(
    value: Any,
    *,
    path: str = "$",
    data: DataStore | None = None,
) -> Any:
    """Convert supported configuration metadata to deterministic JSON data."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise UnsupportedLegacyState(f"non-finite metadata at {path}")
        return value
    if isinstance(value, Path):
        return {"$path": value.as_posix()}
    if isinstance(value, bytes):
        import base64

        return {"$bytes": base64.b64encode(value).decode("ascii")}
    if type(value) is Template:
        if data is None:
            raise UnsupportedLegacyState(
                f"legacy Template at {path} requires a DataStore"
            )
        payload = _TEMPLATE_CODEC.canonical_payload(value)
        reference = data.put(value, _TEMPLATE_CODEC)
        mmcif = payload["mmcif"]
        mapping = payload["query_to_template_map"]
        return {
            _TEMPLATE_REFERENCE: {
                "blob": _blob_record(reference),
                "fields": payload["fields"],
                "mmcif_sha256": (
                    None if mmcif is None else mmcif["sha256"]
                ),
                "query_to_template_map_sha256": mapping["sha256"],
            }
        }

    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            return _canonical_metadata(
                OmegaConf.to_container(value, resolve=True),
                path=path,
                data=data,
            )
    except Exception:
        pass

    try:
        import numpy as np

        if isinstance(value, np.generic):
            return _canonical_metadata(value.item(), path=path, data=data)
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise UnsupportedLegacyState(
                    f"object-dtype metadata array at {path} is unsupported"
                )
            return {
                "$ndarray": {
                    "dtype": value.dtype.str,
                    "shape": list(value.shape),
                    "data": value.tolist(),
                }
            }
    except ImportError:
        pass

    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise UnsupportedLegacyState(
                    f"non-string metadata key at {path}: {type(key).__name__}"
                )
            result[key] = _canonical_metadata(
                item,
                path=f"{path}.{key}",
                data=data,
            )
        return result
    if isinstance(value, (list, tuple)):
        return [
            _canonical_metadata(item, path=f"{path}[{index}]", data=data)
            for index, item in enumerate(value)
        ]
    if isinstance(value, (set, frozenset)):
        items = [
            _canonical_metadata(
                item,
                path=f"{path}{{set}}",
                data=data,
            )
            for item in value
        ]
        return sorted(items, key=lambda item: key_for(item).digest)
    enum_value = getattr(value, "value", None)
    enum_name = getattr(type(value), "__name__", "")
    if enum_name and enum_value is not None and isinstance(
        enum_value, (str, int, bool)
    ):
        return {"$enum": f"{type(value).__module__}.{type(value).__qualname__}",
                "value": enum_value}
    raise UnsupportedLegacyState(
        f"unsupported legacy metadata at {path}: "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


def _segment_type(segment: Any) -> tuple[str, Literal["protein", "rna", "dna", "chemical"]]:
    type_name = getattr(getattr(segment, "type", None), "name", None)
    if type_name == "PROTEIN":
        return "p", "protein"
    if type_name == "RNA":
        return "r", "rna"
    if type_name == "DNA":
        return "d", "dna"
    if type_name in {"SMILES", "CCD"}:
        return str(getattr(segment.type, "value", type_name)), "chemical"
    raise UnsupportedLegacyState(
        f"unsupported legacy segment type {getattr(segment, 'type', None)!r}"
    )


def _chemical_payload(segment: Any) -> dict[str, Any]:
    type_name = getattr(getattr(segment, "type", None), "name", None)
    if type_name not in {"SMILES", "CCD"}:
        raise UnsupportedLegacyState(f"segment is not a supported chemical: {type_name!r}")
    if not isinstance(getattr(segment, "sequence", None), str):
        raise UnsupportedLegacyState(
            "legacy chemical metadata must be an explicit SMILES/CCD string; "
            f"got {type(getattr(segment, 'sequence', None)).__name__}"
        )
    if not segment.sequence:
        raise UnsupportedLegacyState("legacy chemical value cannot be empty")
    return {
        "schema": "astrolabe.legacy.chemical/v1",
        "kind": type_name.lower(),
        "value": segment.sequence,
        "is_fixed": bool(getattr(segment, "is_fixed", True)),
        "initialized_from_random": bool(getattr(segment, "initialized_from_random", False)),
    }


def _decode_chemical(data: DataStore, graph: Blob) -> dict[str, Any]:
    if graph.codec != _CHEMICAL_CODEC.identity:
        raise UnsupportedLegacyState(
            f"chemical graph codec {graph.codec!r} is not a legacy chemical graph"
        )
    value = data.get(graph, _CHEMICAL_CODEC)
    if not isinstance(value, dict) or value.get("schema") != (
        "astrolabe.legacy.chemical/v1"
    ):
        raise UnsupportedLegacyState("invalid legacy chemical graph payload")
    if value.get("kind") not in {"smiles", "ccd"}:
        raise UnsupportedLegacyState(
            f"unsupported legacy chemical kind {value.get('kind')!r}"
        )
    if not isinstance(value.get("value"), str) or not value["value"]:
        raise UnsupportedLegacyState("legacy chemical value must be a non-empty string")
    return value


def resolve_legacy_index_map(
    occurrence: SegmentPlacement,
    candidate: Candidate,
    data: DataStore,
) -> dict[str, Any]:
    """Resolve a logical occurrence against this candidate, never accepted globals."""
    payload = data.get(occurrence.index_map, _INDEX_MAP_CODEC)
    if payload.get("schema") != "astrolabe.legacy.index-map/v2":
        return payload
    assignments = {assignment.variable: assignment.value for assignment in candidate.assignments}

    def resolve(value):
        if type(value) is int:
            return value
        if not isinstance(value, dict) or set(value) != {"variables"}:
            raise ValueError("invalid logical occurrence offset")
        return sum(
            len(assignments[name].tokens) if isinstance(assignments[name], SequenceEntity) else 1
            for name in value["variables"]
        )

    resolved = dict(payload)
    for key in ("variable_range", "protomer_range", "assembly_range"):
        resolved[key] = [resolve(value) for value in payload[key]]
    return resolved


__all__ = [
    "LEGACY_REFERENCE_CODECS",
    "LegacyFileBytesCodec",
    "LegacyTemplateCodec",
    "UnsupportedLegacyState",
    "_decode_chemical",
    "decode_legacy_templates",
    "resolve_legacy_index_map",
]
