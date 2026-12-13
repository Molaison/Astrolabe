"""Wire translation for canonical ``Scores`` and historical v2 envelopes.

This is an owner-local transitional format, not a generic operation payload.
It snapshots the already-normalized native result, references numeric arrays
through ``DataStore``, and carries selected structure bytes separately from
their original path provenance.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from copy import copy
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
import json
import math
import os
from pathlib import Path, PurePath
import re
from typing import TYPE_CHECKING, Any, Literal

from astrolabe.utils.atomic_io import publish_bytes_exclusive

from .reference_codecs import (
    UnsupportedLegacyState,
    _FILE_BYTES_CODEC,
    _INDEX_MAP_CODEC,
    _JSON,
    _canonical_metadata,
)
from .store import ArrayCodec, DataStore, DataclassCodec
from .types import (
    Artifact,
    Assignment,
    Axis,
    Blob,
    Candidate,
    Dependency,
    Evidence,
    Key,
    Measurement,
    Sample,
    SegmentPlacement,
    Subject,
    System,
    key_for,
    manifest,
)

if TYPE_CHECKING:
    from astrolabe.evaluators.scores import Scores


_SCHEMA = "astrolabe.design.native-scores-envelope/v2"
_COMPACT_SCHEMA = "astrolabe.design.native-scores-envelope/v3"
_FIELDS_SCHEMA = "astrolabe.design.native-scores-fields/v2"
_SCOPED_FIELD = "scoped_score_contract"
_SCOPED_SCHEMA = "astrolabe.scores/scoped-v2"
_FROZEN_AF3_FIELD = "frozen_af3_raw"
_FROZEN_AF3_ADDENDUM_FIELD = "frozen_af3_addendum"
_FROZEN_AF3_REGION_FIELD = "frozen_af3_region_ipsae2"
_FROZEN_AF3_MIXED_FIELD = "frozen_af3_mixed_ipsae2"
_FROZEN_AF3_SUMMARY_FIELD = "frozen_af3_mixed_ipsae2_summary"
_FROZEN_AF3_TAGS = {
    _FROZEN_AF3_FIELD: "$frozen_af3_raw",
    _FROZEN_AF3_ADDENDUM_FIELD: "$frozen_af3_addendum",
    _FROZEN_AF3_REGION_FIELD: "$frozen_af3_region_ipsae2",
    _FROZEN_AF3_MIXED_FIELD: "$frozen_af3_mixed_ipsae2",
    _FROZEN_AF3_SUMMARY_FIELD: "$frozen_af3_mixed_ipsae2_summary",
}
_SAMPLE_RAW_FIELD = "configured_sample_raw"
_DEFAULT_RAW_FIELD = "default_confidence_raws"
_SCORE_REFERENCE_TAGS = {
    **_FROZEN_AF3_TAGS, _SAMPLE_RAW_FIELD: "$configured_sample_raw",
    _DEFAULT_RAW_FIELD: "$default_confidence_raw",
}
_SCORE_FIELDS_BY_TAG = {tag: name for name, tag in _SCORE_REFERENCE_TAGS.items()}


class UnsupportedNativeScoresState(ValueError):
    """Native score state cannot be persisted without an exact owner codec."""


@contextmanager
def _active_guard(value: Any, active: set[int]):
    identity = id(value)
    if identity in active:
        raise UnsupportedNativeScoresState(
            "native score extensions contain a reference cycle"
        )
    active.add(identity)
    try:
        yield
    finally:
        active.remove(identity)


def _validate_extension_name(name: Any) -> str:
    if not isinstance(name, str) or not name:
        raise UnsupportedNativeScoresState(
            "native score extension attribute names must be non-empty strings"
        )
    if not name.isidentifier():
        raise UnsupportedNativeScoresState(
            f"native score extension attribute {name!r} is not an identifier"
        )
    if name.startswith("__") and name.endswith("__"):
        raise UnsupportedNativeScoresState(
            f"native score extension attribute {name!r} is reserved"
        )
    from astrolabe.evaluators.scores import Scores

    if hasattr(Scores, name) or name in {member.name for member in fields(Scores)}:
        raise UnsupportedNativeScoresState(
            f"native score extension attribute {name!r} collides with "
            "Scores"
        )
    return name


class NativeScoresFieldCodec:
    """Canonical JSON codec for tagged field values and array references."""

    immutable_checkpoint_references = True
    identity = _FIELDS_SCHEMA

    def encode(self, value: Any) -> bytes:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")

    def decode(self, data: bytes) -> Any:
        if not isinstance(data, bytes):
            raise TypeError("encoded native score fields must be bytes")
        return json.loads(
            data.decode("utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"invalid JSON constant {value!r}")
            ),
        )

    def references(self, value: Any) -> tuple[Blob, ...]:
        if isinstance(value, dict) and set(value) == {_SCORE_REFERENCE_TAGS[_DEFAULT_RAW_FIELD]}:
            return tuple(dict.fromkeys(_decode_default_raws(value).values()))
        if isinstance(value, dict) and len(value) == 1:
            name = _SCORE_FIELDS_BY_TAG.get(next(iter(value)))
            if name is not None:
                return (_decode_score_reference(value, name),)
        result: list[Blob] = []

        def visit(item: Any) -> None:
            if isinstance(item, list):
                for child in item:
                    visit(child)
                return
            if not isinstance(item, dict):
                return
            if set(item) == {"$score_artifact"}:
                result.append(_decode_blob_record(item["$score_artifact"]["content"]))
                return
            if set(item) == {"$array"}:
                record = item["$array"]
                if not isinstance(record, dict) or set(record) != {"codec", "digest"}:
                    raise ValueError("invalid native score array reference")
                codec = record["codec"]
                digest = record["digest"]
                if not isinstance(codec, str) or not codec:
                    raise ValueError("invalid native score array codec")
                if not isinstance(digest, str) or not re.fullmatch(
                    r"[0-9a-f]{64}", digest
                ):
                    raise ValueError("invalid native score array digest")
                result.append(Blob(Key(digest), codec))
                return
            if set(item) == {"$native_scores"}:
                record = item["$native_scores"]
                if not isinstance(record, dict) or set(record) != {
                    "codec",
                    "digest",
                }:
                    raise ValueError("invalid nested native score reference")
                codec = record["codec"]
                digest = record["digest"]
                if codec != NATIVE_SCORES_ENVELOPE_CODEC.identity:
                    raise ValueError(
                        f"unexpected nested native score codec {codec!r}"
                    )
                if not isinstance(digest, str) or not re.fullmatch(
                    r"[0-9a-f]{64}", digest
                ):
                    raise ValueError("invalid nested native score digest")
                result.append(Blob(Key(digest), codec))
                return
            for child in item.values():
                visit(child)

        visit(value)
        return tuple(result)

    def compatibility_key(self) -> tuple[str, str]:
        return (type(self).__name__, self.identity)


class NativeStructureBytesCodec:
    """Owner codec for immutable selected-structure bytes."""

    immutable_checkpoint_references = True
    identity = "astrolabe.design.native-structure-bytes/v1"

    def encode(self, value: bytes) -> bytes:
        if not isinstance(value, bytes):
            raise TypeError("native structure content must be bytes")
        return value

    def decode(self, data: bytes) -> bytes:
        if not isinstance(data, bytes):
            raise TypeError("encoded native structure content must be bytes")
        return bytes(data)

    def references(self, value: bytes) -> tuple[Blob, ...]:
        if not isinstance(value, bytes):
            raise TypeError("native structure content must be bytes")
        return ()

    def compatibility_key(self) -> tuple[str, str]:
        return (type(self).__name__, self.identity)


@dataclass(frozen=True)
class NativeScoreField:
    name: str
    value: Blob


@dataclass(frozen=True)
class NativeSourceStructure:
    assembly: str
    original_path: str
    restored_name: str
    content: Blob


@dataclass(frozen=True)
class NativeScoresEnvelope:
    schema: str
    fields: tuple[NativeScoreField, ...]
    structures: tuple[NativeSourceStructure, ...]


NATIVE_SCORES_FIELD_CODEC = NativeScoresFieldCodec()
NATIVE_STRUCTURE_BYTES_CODEC = NativeStructureBytesCodec()
NATIVE_SCORES_ENVELOPE_CODEC = DataclassCodec(
    NativeScoresEnvelope,
    _SCHEMA,
    nested_types=(NativeScoreField, NativeSourceStructure),
)
NATIVE_SCORES_REFERENCE_CODECS = (
    NATIVE_SCORES_FIELD_CODEC,
    NATIVE_SCORES_ENVELOPE_CODEC,
    NATIVE_STRUCTURE_BYTES_CODEC,
)


def _blob_record(blob: Blob) -> dict[str, str]:
    return {"codec": blob.codec, "digest": blob.identity.digest}


def _decode_blob_record(record):
    if (not isinstance(record, dict) or set(record) != {"codec", "digest"}
            or not isinstance(record["codec"], str)
            or not isinstance(record["digest"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", record["digest"])):
        raise ValueError("Invalid score artifact content reference")
    return Blob(Key(record["digest"]), record["codec"])


def _decode_score_reference(value: Any, name: str, data: DataStore | None = None) -> Blob:
    tag = _SCORE_REFERENCE_TAGS[name]
    if not isinstance(value, dict) or set(value) != {tag}:
        raise UnsupportedNativeScoresState(f"{name} requires its registered Raw reference")
    record = value[tag]
    if not isinstance(record, dict) or set(record) != {"codec", "digest"}:
        raise UnsupportedNativeScoresState(f"invalid {name} reference")
    codec, digest = record["codec"], record["digest"]
    # The prediction codecs also import this envelope.
    if name == _FROZEN_AF3_FIELD:
        from .native_confidence_prediction import MATRIX_FREE_PREDICTION_RAW_CODEC

        expected_codec = MATRIX_FREE_PREDICTION_RAW_CODEC
    elif name == _FROZEN_AF3_ADDENDUM_FIELD:
        from .configured_frozen_af3 import CONFIGURED_FROZEN_AF3_ADDENDUM_CODEC

        expected_codec = CONFIGURED_FROZEN_AF3_ADDENDUM_CODEC
    elif name == _FROZEN_AF3_REGION_FIELD:
        from .native_region_ipsae2 import REGION_IPSAE2_CODEC

        expected_codec = REGION_IPSAE2_CODEC
    elif name == _FROZEN_AF3_MIXED_FIELD:
        from .native_mixed_ipsae2 import MIXED_IPSAE2_CODEC

        expected_codec = MIXED_IPSAE2_CODEC
    elif name == _FROZEN_AF3_SUMMARY_FIELD:
        from .native_mixed_ipsae2_summary import MIXED_SUMMARY_CODEC

        expected_codec = MIXED_SUMMARY_CODEC
    elif name == _DEFAULT_RAW_FIELD:
        from .default_confidence import DEFAULT_CONFIDENCE_RAW_CODEC

        expected_codec = DEFAULT_CONFIDENCE_RAW_CODEC
    else:
        from .configured_sample_confidence import CONFIGURED_SAMPLE_RAW_CODECS

        expected_codec = next((item for item in CONFIGURED_SAMPLE_RAW_CODECS if item.identity == codec), None)
    if expected_codec is None or codec != expected_codec.identity:
        raise UnsupportedNativeScoresState(f"unexpected {name} codec {codec!r}")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise UnsupportedNativeScoresState(f"invalid {name} digest")
    reference = Blob(Key(digest), codec)
    if data is not None:
        data.get(reference, expected_codec)
    return reference


def _decode_default_raws(value, data=None):
    tag = _SCORE_REFERENCE_TAGS[_DEFAULT_RAW_FIELD]
    if not isinstance(value, dict) or set(value) != {tag} or not isinstance(value[tag], dict):
        raise UnsupportedNativeScoresState("invalid default confidence Raw references")
    return {state: _decode_score_reference({tag: record}, _DEFAULT_RAW_FIELD, data)
            for state, record in value[tag].items()}


def _float_record(value: float) -> float | dict[str, str]:
    if math.isnan(value):
        return {"$nonfinite_float": "nan"}
    if math.isinf(value):
        return {"$nonfinite_float": "inf" if value > 0 else "-inf"}
    return value


def _encode_value(
    value: Any,
    data: DataStore,
    active: set[int],
    snapshot_options: Mapping[str, Any] | None = None,
) -> Any:
    if value is None:
        return {"$none": True}
    if type(value) in {bool, int, str}:
        return value
    if type(value) is float:
        return _float_record(value)
    if isinstance(value, PurePath):
        path_types = {
            "PosixPath",
            "PurePosixPath",
            "WindowsPath",
            "PureWindowsPath",
        }
        type_name = type(value).__name__
        if type_name not in path_types:
            raise UnsupportedNativeScoresState(
                f"unsupported native score path type: {type_name}"
            )
        return {
            "$path": {
                "type": type_name,
                "value": str(value),
            }
        }

    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            if type(value) is not np.ndarray or value.dtype.metadata:
                raise UnsupportedNativeScoresState(
                    "score array subclass/metadata requires an explicit native codec"
                )
            if value.dtype.hasobject:
                raise UnsupportedNativeScoresState(
                    "object-dtype score arrays have no safe native codec"
                )
            return {
                "$array": _blob_record(data.put(value, ArrayCodec())),
            }
        if isinstance(value, np.generic):
            if value.dtype.fields or value.dtype.metadata:
                raise UnsupportedNativeScoresState(
                    "structured/metadata numpy scalars require an explicit native codec"
                )
            if value.dtype.hasobject:
                raise UnsupportedNativeScoresState(
                    "object-dtype numpy scalars are unsupported"
                )
            return {
                "$numpy_scalar": {
                    "dtype": value.dtype.str,
                    "value": _encode_value(value.item(), data, active, snapshot_options),
                }
            }
    except ImportError:
        pass

    if type(value) is list:
        with _active_guard(value, active):
            return {
                "$list": [_encode_value(item, data, active, snapshot_options) for item in value],
            }
    if type(value) is tuple:
        with _active_guard(value, active):
            return {
                "$tuple": [_encode_value(item, data, active, snapshot_options) for item in value],
            }
    if type(value) is dict:
        with _active_guard(value, active):
            entries = []
            for key, item in value.items():
                if not (isinstance(key, str) or type(key) is int):
                    raise UnsupportedNativeScoresState(
                        "native score mapping keys must be strings or integers"
                    )
                entries.append([key, _encode_value(item, data, active, snapshot_options)])
            return {"$dict": entries}

    from astrolabe.evaluators.scores import ScoreArtifact, Scores, SourceStructure

    if type(value) is SourceStructure:
        value.verify()

    if type(value) is ScoreArtifact:
        content = data.put(Path(value.path).read_bytes(), NATIVE_STRUCTURE_BYTES_CODEC)
        return {"$score_artifact": {
            "assembly": value.assembly, "path": str(value.path),
            "producer": value.producer, "request_id": value.request_id,
            "sample": _encode_value(value.sample, data, active, snapshot_options), "content": _blob_record(content),
        }}

    if type(value) is Scores:
        nested_blob = snapshot_scores(value, data, _active=active, **(snapshot_options or {}))
        return {"$native_scores": _blob_record(nested_blob)}

    from astrolabe.evaluators.score_contributions import ScoreContribution

    if type(value) is ScoreContribution:
        with _active_guard(value, active):
            return {
                "$score_contribution": {
                    field.name: _encode_value(
                        getattr(value, field.name),
                        data,
                        active,
                        snapshot_options,
                    )
                    for field in fields(ScoreContribution)
                }
            }
    if is_dataclass(value):
        if type(value) in _evaluator_evidence_types().values():
            members = fields(value)
            if type(value).__name__ == "DerivedStructure" and all(
                getattr(value, member.name) == member.default
                for member in members if member.name not in _LEGACY_DERIVED_STRUCTURE_FIELDS
            ):
                members = tuple(member for member in members
                                if member.name in _LEGACY_DERIVED_STRUCTURE_FIELDS)
            with _active_guard(value, active):
                return {
                    "$evaluator_evidence": {
                        "type": type(value).__name__,
                        "fields": {
                            field.name: _encode_value(getattr(value, field.name), data, active, snapshot_options)
                            for field in members
                            if field.name != "scoped_scalars" or value.scoped_scalars
                            if type(value) is not SourceStructure or field.name != "chemistry" or value.chemistry is not None
                        },
                    }
                }
        raise UnsupportedNativeScoresState(
            f"unsupported native score dataclass: "
            f"{type(value).__module__}.{type(value).__qualname__}"
        )
    raise UnsupportedNativeScoresState(
        "unsupported native score value: "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


_LEGACY_DERIVED_STRUCTURE_FIELDS = frozenset({"source_path", "output_path", "operation"})


def _evaluator_evidence_types():
    from astrolabe.evaluators import evidence
    from astrolabe.core import structure_chemistry

    types = {name: getattr(evidence, name) for name in (
        "CandidateGroup", "DerivedStructure", "EvaluationRecord", "InputObservation", "ScopedScalar",
    )}
    for name in ("StructureCoordinate",):
        value = getattr(evidence, name, None)
        if value is not None:
            types[name] = value
    from astrolabe.evaluators import contract, scores

    for module, names in ((contract, ("Axis", "CoordinateLabel", "Metric", "SampleKey")),
                          (structure_chemistry, ("DeclaredSourceChain", "DeclaredSourceAtom", "DeclaredSourceBond", "DeclaredStructureChemistry")),
                          (scores, ("ScoreOrigin", "ScoreObservation", "OverallScores", "PerResidueScores", "ResiduePairScores", "SourceStructure"))):
        types.update({name: getattr(module, name) for name in names})
    return types


def _decode_nonfinite(value: Any) -> float:
    if value == "nan":
        return math.nan
    if value == "inf":
        return math.inf
    if value == "-inf":
        return -math.inf
    raise ValueError(f"unknown non-finite float marker {value!r}")


def _decode_path(record: Any) -> PurePath:
    if not isinstance(record, dict) or set(record) != {"type", "value"}:
        raise ValueError("invalid native score path value")
    type_name = record["type"]
    value = record["value"]
    if not isinstance(type_name, str) or not isinstance(value, str):
        raise ValueError("native score path type/value must be strings")
    from pathlib import PurePosixPath, PureWindowsPath

    factories = {
        "PosixPath": Path,
        "PurePosixPath": PurePosixPath,
        "WindowsPath": Path,
        "PureWindowsPath": PureWindowsPath,
    }
    factory = factories.get(type_name)
    if factory is None:
        raise ValueError(f"unsupported native score path type {type_name!r}")
    try:
        path = factory(value)
    except (NotImplementedError, ValueError) as exc:
        raise ValueError(
            f"cannot restore native score path type {type_name!r}"
        ) from exc
    if type(path).__name__ != type_name:
        raise ValueError(
            f"cannot preserve native score path type {type_name!r} "
            f"on this platform"
        )
    return path


def _decode_value(
    value: Any,
    data: DataStore,
    destination: Path,
    active_blobs: set[Blob],
    *,
    preserve_paths: bool = False,
    deduplicate_structures: bool = False,
    sync_files: bool = True,
) -> Any:
    restore_options = dict(preserve_paths=preserve_paths,
                           deduplicate_structures=deduplicate_structures, sync_files=sync_files)
    if value is None or type(value) in {bool, int, str, float}:
        return value
    if not isinstance(value, dict):
        raise ValueError("invalid tagged native score value")

    if set(value) == {"$none"} and value["$none"] is True:
        return None
    if set(value) == {"$nonfinite_float"}:
        return _decode_nonfinite(value["$nonfinite_float"])
    if set(value) == {"$path"}:
        return _decode_path(value["$path"])
    if set(value) == {"$score_artifact"}:
        from astrolabe.evaluators.scores import ScoreArtifact

        record = value["$score_artifact"]
        if not isinstance(record, dict) or set(record) != {"assembly", "path", "producer", "request_id", "sample", "content"}:
            raise ValueError("Invalid score artifact")
        content = _decode_blob_record(record["content"])
        if content.codec != NATIVE_STRUCTURE_BYTES_CODEC.identity:
            raise ValueError("Invalid score artifact content codec")
        filename = Path(record["path"]).name
        if filename in {"", ".", ".."}:
            raise ValueError("Invalid score artifact filename")
        raw = data.get(content, NATIVE_STRUCTURE_BYTES_CODEC)
        if preserve_paths:
            target = Path(record["path"])
            if not target.is_file() or target.read_bytes() != raw:
                raise ValueError(f"Trajectory native sample coordinates changed or are missing: {target}")
        else:
            if deduplicate_structures:
                suffix = Path(filename).suffix or ".cif"
                target = destination / "samples" / f"{content.identity.digest}{suffix}"
            else:
                target = destination / "samples" / content.identity.digest / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            _write_exact(target, raw, sync=sync_files)
        return ScoreArtifact(record["assembly"], target, record["producer"], record["request_id"],
                             _decode_value(record["sample"], data, destination, active_blobs, **restore_options))
    if set(value) == {"$array"}:
        record = value["$array"]
        if not isinstance(record, dict) or set(record) != {"codec", "digest"}:
            raise ValueError("invalid native score array reference")
        if record["codec"] != ArrayCodec().identity:
            raise ValueError(
                f"unexpected native score array codec {record['codec']!r}"
            )
        blob = Blob(Key(record["digest"]), record["codec"])
        array = data.get(blob, ArrayCodec())
        import numpy as np

        return np.array(array, copy=True)
    if set(value) == {"$numpy_scalar"}:
        record = value["$numpy_scalar"]
        if not isinstance(record, dict) or set(record) != {"dtype", "value"}:
            raise ValueError("invalid native numpy scalar")
        import numpy as np

        return np.array(
            _decode_value(
                record["value"],
                data,
                destination,
                active_blobs,
                **restore_options,
            ),
            dtype=np.dtype(record["dtype"]),
        )[()]
    if set(value) == {"$list"}:
        items = value["$list"]
        if not isinstance(items, list):
            raise ValueError("invalid native list value")
        return [
            _decode_value(item, data, destination, active_blobs, **restore_options)
            for item in items
        ]
    if set(value) == {"$tuple"}:
        items = value["$tuple"]
        if not isinstance(items, list):
            raise ValueError("invalid native tuple value")
        return tuple(
            _decode_value(item, data, destination, active_blobs, **restore_options)
            for item in items
        )
    if set(value) == {"$dict"}:
        entries = value["$dict"]
        if not isinstance(entries, list):
            raise ValueError("invalid native mapping value")
        result: dict[str | int, Any] = {}
        for entry in entries:
            if (
                not isinstance(entry, list)
                or len(entry) != 2
                or not (isinstance(entry[0], str) or type(entry[0]) is int)
                or entry[0] in result
            ):
                raise ValueError("invalid or duplicate native mapping entry")
            result[entry[0]] = _decode_value(
                entry[1], data, destination, active_blobs, **restore_options
            )
        return result
    if set(value) == {"$native_scores"}:
        record = value["$native_scores"]
        if not isinstance(record, dict) or set(record) != {"codec", "digest"}:
            raise ValueError("invalid nested native score reference")
        codec = record["codec"]
        digest = record["digest"]
        if codec != NATIVE_SCORES_ENVELOPE_CODEC.identity:
            raise ValueError(f"unexpected nested native score codec {codec!r}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid nested native score digest")
        nested_blob = Blob(Key(digest), codec)
        nested_destination = (destination if deduplicate_structures else
                              destination / "_native_scores" / digest)
        return restore_scores(
            nested_blob,
            data,
            nested_destination,
            _active_blobs=active_blobs,
            **restore_options,
        )
    if set(value) == {"$score_contribution"}:
        record = value["$score_contribution"]
        if not isinstance(record, dict):
            raise ValueError("invalid native score contribution")
        from astrolabe.evaluators.score_contributions import ScoreContribution

        expected = {field.name for field in fields(ScoreContribution)}
        if set(record) != expected:
            raise ValueError("native score contribution fields changed")
        return ScoreContribution(
            **{
                name: _decode_value(
                    item, data, destination, active_blobs, **restore_options
                )
                for name, item in record.items()
            }
        )
    if set(value) == {"$evaluator_evidence"}:
        record = value["$evaluator_evidence"]
        if not isinstance(record, dict) or set(record) != {"type", "fields"}:
            raise ValueError("invalid evaluator evidence record")
        kind = record["type"]
        members = record["fields"]
        factory = _evaluator_evidence_types().get(kind) if isinstance(kind, str) else None
        if kind == "StructureReference":
            if (not isinstance(members, dict)
                    or set(members) != {"role", "name", "coordinate"}
                    or not isinstance(members["role"], str)
                    or not isinstance(members["name"], str)):
                raise ValueError("invalid legacy structure reference evidence")
            coordinate = _decode_value(
                members["coordinate"], data, destination, active_blobs, **restore_options
            )
            from astrolabe.evaluators.evidence import StructureCoordinate

            if not isinstance(coordinate, StructureCoordinate):
                raise ValueError("legacy structure reference has no coordinate")
            return coordinate
        if factory is None:
            raise ValueError("unknown evaluator evidence type")
        expected = {field.name for field in fields(factory)}
        # Old envelopes can still restore their dispatch observations; they
        # cannot supply qualified metrics that were not captured at dispatch.
        allowed = [expected]
        if kind == "SourceStructure":
            allowed.append(expected - {"chemistry"})
        elif kind == "EvaluationRecord":
            prior = expected - {"scoped_scalars"}
            allowed.extend((prior, prior - {"evaluator_alias", "scalar_scores"}))
            # Pre-publication snapshots retain unknown PAE correspondence.
            allowed.append(prior - {"evaluator_alias", "scalar_scores", "pae_publication"})
        elif kind == "DerivedStructure":
            allowed.append(_LEGACY_DERIVED_STRUCTURE_FIELDS)
            allowed.append(expected | {"detail"})
        elif kind == "ScoreOrigin":
            allowed.append(expected - {"publication_id"})
        elif kind == "Metric":
            allowed.append(expected - {"definition"})
        elif kind == "ScoreObservation":
            allowed.append(expected - {"producer_kind", "candidate_id", "proposal_id", "reduction",
                                       "availability", "input_origins"})
        if not isinstance(members, dict) or set(members) not in allowed:
            raise ValueError("evaluator evidence fields changed")
        if kind == "DerivedStructure" and "detail" in members:
            members = {name: item for name, item in members.items() if name != "detail"}
        return factory(**{
            name: _decode_value(item, data, destination, active_blobs, **restore_options)
            for name, item in members.items()
        })
    raise ValueError("unknown tagged native score value")


def _safe_restored_name(assembly: str, original: Path) -> str:
    basename = original.name
    if not basename or basename in {".", ".."}:
        basename = "structure"
    safe_assembly = re.sub(r"[^A-Za-z0-9_.-]+", "_", assembly).strip("._")
    if not safe_assembly:
        safe_assembly = "assembly"
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", basename).strip("._")
    return f"{safe_assembly}-{safe_name or 'structure'}"


def _encode_complex_paths(
    value: Any,
    data: DataStore,
    structures: list[NativeSourceStructure],
) -> dict[str, Any]:
    if value is None:
        return {"$none": True}
    if not isinstance(value, Mapping):
        raise UnsupportedNativeScoresState(
            "complex_paths must be a mapping of assembly to structure path"
        )
    entries: list[list[Any]] = []
    restored_names: set[str] = set()
    for assembly, raw_path in value.items():
        if not isinstance(assembly, str) or not assembly:
            raise UnsupportedNativeScoresState(
                "complex_paths assembly names must be non-empty strings"
            )
        if not isinstance(raw_path, (str, os.PathLike)):
            raise UnsupportedNativeScoresState(
                f"complex path for {assembly!r} is not path-like"
            )
        source = Path(raw_path)
        if not source.is_file():
            raise UnsupportedNativeScoresState(
                f"complex path for {assembly!r} is unavailable: {source}"
            )
        restored_name = _safe_restored_name(assembly, source)
        if restored_name in restored_names:
            raise UnsupportedNativeScoresState(
                f"multiple structures map to restored name {restored_name!r}"
            )
        restored_names.add(restored_name)
        content = data.put(source.read_bytes(), NATIVE_STRUCTURE_BYTES_CODEC)
        structure_index = len(structures)
        structures.append(
            NativeSourceStructure(
                assembly=assembly,
                original_path=source.as_posix(),
                restored_name=restored_name,
                content=content,
            )
        )
        entries.append([assembly, structure_index])
    return {"$structure_paths": entries}


def _extension_items(
    scores: Any,
    declared_fields: tuple[str, ...],
) -> list[tuple[str, Any]]:
    state = vars(scores)
    missing = [name for name in declared_fields if name not in state]
    if missing:
        raise UnsupportedNativeScoresState(
            f"Scores is missing declared instance fields {missing}"
        )
    declared = set(declared_fields)
    extensions = []
    for name, value in state.items():
        if name in declared:
            continue
        _validate_extension_name(name)
        extensions.append((name, value))
    return sorted(extensions, key=lambda item: item[0])


def snapshot_scores(
    scores: Scores,
    data: DataStore,
    *,
    _active: set[int] | None = None,
    retain_legacy_projection: bool = True,
    retain_pair_matrices: bool = True,
    required_pair_metrics: Iterable[str] = (),
) -> Blob:
    """Freeze an exact score snapshot in DataStore and return its envelope.

    Persistence remains an explicit DataStore/Runtime operation.
    """

    if not isinstance(data, DataStore):
        raise TypeError("data must be a design DataStore")
    from astrolabe.evaluators.scores import LEGACY_NUMERICAL_FIELDS, Scores

    if type(scores) is not Scores:
        raise TypeError("scores must be a Scores instance")
    scores.validate()
    original_scores = scores
    required_pair_metrics = frozenset(required_pair_metrics)
    snapshot_options = {
        "retain_legacy_projection": retain_legacy_projection,
        "retain_pair_matrices": retain_pair_matrices,
        "required_pair_metrics": required_pair_metrics,
    }
    if not retain_pair_matrices:
        # Filter a private view, including native publications, before any
        # legacy projection or array encoding can put dropped bytes in storage.
        scores = copy(scores)
        scores.residue_pair = replace(
            scores.residue_pair,
            metrics={name: value for name, value in scores.residue_pair.metrics.items()
                     if name in required_pair_metrics},
            native=tuple(observation for observation in scores.residue_pair.native
                         if observation.metric.name in required_pair_metrics),
        )
    canonical_fields = tuple(member.name for member in fields(Scores))
    extensions = _extension_items(scores, canonical_fields)
    if any(name == _SCOPED_FIELD for name, _ in extensions):
        raise UnsupportedNativeScoresState(f"{_SCOPED_FIELD} is a reserved wire field")
    extensions.append((_SCOPED_FIELD, {
        "schema": _SCOPED_SCHEMA,
        "overall": scores.overall, "per_residue": scores.per_residue,
        "residue_pair": scores.residue_pair, "origins": scores.origins,
        "availability": tuple((metric, subject, status) for (metric, subject), status in scores.availability.items()),
        "sample_artifacts": scores.artifacts.samples,
        "selected_predictions": scores.artifacts.selected_predictions,
        "structure_origins": scores.artifacts.origins,
        "structure_sources": scores.artifacts.sources,
    }))
    extensions.sort(key=lambda item: item[0])
    poses = scores.artifacts.poses
    if poses is not None and not (isinstance(poses, dict) and not poses):
        raise UnsupportedNativeScoresState(
            "complex_poses contains live/arbitrary objects; a real pose codec is "
            "required before this score state can be persisted"
        )

    active = set() if _active is None else _active
    # The original object identity owns cycle detection even for filtered views.
    with _active_guard(scores if retain_pair_matrices else original_scores, active):
        structures: list[NativeSourceStructure] = []
        rows: list[NativeScoreField] = []
        # Historical fields are a translation for old persisted readers. All
        # live consumers and new restoration use the canonical scoped payload.
        for name, value in scores.legacy_fields().items():
            if (not retain_legacy_projection
                    and name in LEGACY_NUMERICAL_FIELDS - {"names", "complex_paths", "complex_poses"}):
                continue
            if name == "complex_paths":
                encoded = _encode_complex_paths(value, data, structures)
            else:
                encoded = _encode_value(value, data, active, snapshot_options)
            rows.append(
                NativeScoreField(
                    name=name,
                    value=data.put(encoded, NATIVE_SCORES_FIELD_CODEC),
                )
            )
        for name, value in extensions:
            if name == _DEFAULT_RAW_FIELD:
                from .default_confidence import DEFAULT_CONFIDENCE_CODECS

                for codec in DEFAULT_CONFIDENCE_CODECS:
                    data.register(codec)
                encoded = {_SCORE_REFERENCE_TAGS[name]: {
                    state: _blob_record(reference) for state, reference in value.items()
                }}
            elif name in _SCORE_REFERENCE_TAGS:
                if type(value) is not Blob or type(value.identity) is not Key:
                    raise UnsupportedNativeScoresState(f"{name} requires a Raw Blob")
                # The field codec validates references at put. Persistence
                # and readback resolve the contents.
                encoded = {_SCORE_REFERENCE_TAGS[name]: _blob_record(value)}
            else:
                if (not retain_pair_matrices and name == "contact_probs"
                        and name not in required_pair_metrics):
                    value = None
                encoded = _encode_value(value, data, active, snapshot_options)
            rows.append(
                NativeScoreField(
                    name=name,
                    value=data.put(encoded, NATIVE_SCORES_FIELD_CODEC),
                )
            )
        envelope = NativeScoresEnvelope(
            schema=_SCHEMA if retain_legacy_projection else _COMPACT_SCHEMA,
            fields=tuple(rows),
            structures=tuple(structures),
        )
    return data.put(envelope, NATIVE_SCORES_ENVELOPE_CODEC)


def _write_exact(path: Path, content: bytes, *, sync: bool = True) -> None:
    publish_bytes_exclusive(
        path,
        content,
        allow_identical=True,
        mode=0o600,
        sync=sync,
        sync_parent=False,
        conflict_message=f"restore destination already contains different data: {path}",
    )


def _restore_structures(
    envelope: NativeScoresEnvelope,
    data: DataStore,
    destination: Path,
    *,
    deduplicate_structures: bool = False,
    sync_files: bool = True,
) -> tuple[Path, ...]:
    if envelope.schema not in {_SCHEMA, _COMPACT_SCHEMA}:
        raise ValueError(f"unsupported native score envelope schema {envelope.schema!r}")
    destination.mkdir(parents=True, exist_ok=True)
    if not destination.is_dir():
        raise NotADirectoryError(destination)
    targets: list[Path] = []
    for structure in envelope.structures:
        content = data.get(structure.content, NATIVE_STRUCTURE_BYTES_CODEC)
        suffix = Path(structure.original_path).suffix or ".cif"
        filename = (f"{structure.content.identity.digest}{suffix}"
                    if deduplicate_structures else structure.restored_name)
        target = destination / filename
        _write_exact(target, content, sync=sync_files)
        targets.append(target)
    return tuple(targets)


def _decode_complex_paths(
    value: Any,
    structures: tuple[NativeSourceStructure, ...],
    targets: tuple[Path, ...],
) -> Any:
    if value == {"$none": True}:
        return None
    if not isinstance(value, dict) or set(value) != {"$structure_paths"}:
        raise ValueError("invalid native complex_paths field")
    entries = value["$structure_paths"]
    if not isinstance(entries, list):
        raise ValueError("invalid native complex_paths entries")
    result: dict[str, Path] = {}
    used: set[int] = set()
    for entry in entries:
        if (
            not isinstance(entry, list)
            or len(entry) != 2
            or not isinstance(entry[0], str)
            or type(entry[1]) is not int
            or entry[0] in result
            or entry[1] < 0
            or entry[1] >= len(structures)
        ):
            raise ValueError("invalid native complex_paths mapping")
        index = entry[1]
        if structures[index].assembly != entry[0]:
            raise ValueError("native complex path assembly provenance mismatch")
        used.add(index)
        result[entry[0]] = targets[index]
    if used != set(range(len(structures))):
        raise ValueError("native structure entries are not all referenced")
    return result


def _validate_field_layout(
    envelope: NativeScoresEnvelope,
    expected_fields: tuple[str, ...],
) -> tuple[NativeScoreField, ...]:
    if envelope.schema not in {_SCHEMA, _COMPACT_SCHEMA}:
        raise ValueError(f"unsupported native score envelope schema {envelope.schema!r}")
    if envelope.schema == _COMPACT_SCHEMA and not any(
        row.name == _SCOPED_FIELD for row in envelope.fields
    ):
        raise UnsupportedNativeScoresState("compact native score envelope requires scoped scores")
    names = tuple(row.name for row in envelope.fields)
    field_count = len(expected_fields)
    if names[:field_count] != expected_fields:
        raise UnsupportedNativeScoresState(
            "native score envelope field names/order do not match Scores"
        )
    extensions = envelope.fields[field_count:]
    extension_names = tuple(row.name for row in extensions)
    if len(set(names)) != len(names):
        raise UnsupportedNativeScoresState(
            "native score envelope contains colliding field names"
        )
    if extension_names != tuple(sorted(extension_names)):
        raise UnsupportedNativeScoresState(
            "native score extension fields are not sorted"
        )
    for name in extension_names:
        _validate_extension_name(name)
    return extensions


def _split_ranked_legacy_metric(
    metric: str,
    mapping: Mapping[str, Any] | None,
    detailed_rank: int,
) -> tuple[dict[str, list[Any]] | None, dict[str, list[Any]] | None]:
    if mapping is None:
        return None, None
    import numpy as np

    allowed_ranks = {0, detailed_rank, 1} if metric in {"pae", "pde"} else {0, detailed_rank}
    summary: dict[str, list[Any]] = {}
    detailed: dict[str, list[Any]] = {}
    for subject, raw in mapping.items():
        series = raw if isinstance(raw, list) else [raw]
        ranks = {np.ndim(item) for item in series if item is not None}
        if len(ranks) > 1 or ranks - allowed_ranks:
            raise ValueError(f"{metric}[{subject}]: mixed or invalid score ranks {ranks}")
        (detailed if ranks == {detailed_rank} else summary)[subject] = series
    return summary, detailed


def _restore_legacy_scores(values: Mapping[str, Any]) -> Scores:
    from astrolabe.evaluators.scores import (
        OverallScores,
        PerResidueScores,
        ResiduePairScores,
        ScoreArtifacts,
        ScoreOrigin,
        Scores,
    )

    names = list(values["names"])
    # Old snapshots leave publication identity unknown rather than acquiring a fresh ID.
    origins = {name: ScoreOrigin() for name in names}
    plddt_mapping = values["plddt"] or {}
    plddt_summary, plddt_detailed = _split_ranked_legacy_metric("plddt", plddt_mapping, 1)
    pae_summary, pae_detailed = _split_ranked_legacy_metric("pae", values["pae"], 2)
    pde_summary, pde_detailed = _split_ranked_legacy_metric("pde", values["pde"], 2)

    overall_metrics: dict[str, dict[str, list[Any]] | None] = {
        "plddt": plddt_summary,
        "ptm": values["ptm"],
        "iptm": values["iptm"],
        "pae": pae_summary,
        "pde": pde_summary,
    }
    overall_units: dict[str, str] = {}
    per_residue_units: dict[str, str] = {}
    residue_pair_units: dict[str, str] = {}
    if plddt_mapping:
        overall_units["plddt"] = "fraction"
        per_residue_units["plddt"] = "fraction"
    if values["ptm"]:
        overall_units["ptm"] = "fraction"
    if values["iptm"]:
        overall_units["iptm"] = "fraction"
    if values["pae"]:
        overall_units["pae"] = "angstrom"
        residue_pair_units["pae"] = "angstrom"
    if values["pde"]:
        overall_units["pde"] = "angstrom"
        residue_pair_units["pde"] = "angstrom"

    structures = values["complex_paths"] or {}
    artifact_origins = {name: origins.get(name, ScoreOrigin()) for name in structures}
    return Scores(
        names=names,
        overall=OverallScores(
            metrics=overall_metrics,
            units=overall_units,
            chain_pair_metrics=values["chain_pair_scores"],
            contributions=values["score_contributions"],
        ),
        per_residue=PerResidueScores(
            metrics={"plddt": plddt_detailed},
            units=per_residue_units,
            protomer_plddt=values["per_proto_scores"],
            protomer_metrics=values["per_proto_score_terms"],
        ),
        residue_pair=ResiduePairScores(
            metrics={"pae": pae_detailed, "pde": pde_detailed},
            units=residue_pair_units,
        ),
        artifacts=ScoreArtifacts(
            structures=structures,
            poses=values["complex_poses"],
            origins=artifact_origins,
        ),
        origins=origins,
        candidate_scores=values["candidate_scores"],
        post_eval_hook_reports=values["post_eval_hook_reports"],
        derived_structures=values["derived_structures"],
        evaluation_records=values["evaluation_records"],
        candidate_groups=values["candidate_groups"],
    )


def _restore_scores(
    blob: Blob,
    data: DataStore,
    destination: Path,
    active_blobs: set[Blob],
    *,
    preserve_paths: bool = False,
    deduplicate_structures: bool = False,
    sync_files: bool = True,
) -> Scores:
    envelope = data.get(blob, NATIVE_SCORES_ENVELOPE_CODEC)
    if not isinstance(envelope, NativeScoresEnvelope):
        raise TypeError("native score envelope decoded to an unexpected type")

    from astrolabe.evaluators.scores import LEGACY_NUMERICAL_FIELDS, LEGACY_SCORE_FIELDS, ScoreArtifacts, Scores

    expected_fields = LEGACY_SCORE_FIELDS
    if envelope.schema == _COMPACT_SCHEMA:
        expected_fields = tuple(name for name in expected_fields
                                if name not in LEGACY_NUMERICAL_FIELDS
                                or name in {"names", "complex_paths", "complex_poses"})
    extensions = _validate_field_layout(envelope, expected_fields)
    scoped_row = next((row for row in extensions if row.name == _SCOPED_FIELD), None)
    scoped = None
    if scoped_row is not None:
        encoded = data.get(scoped_row.value, NATIVE_SCORES_FIELD_CODEC)
        scoped = _decode_value(encoded, data, destination, active_blobs, preserve_paths=preserve_paths,
                               deduplicate_structures=deduplicate_structures, sync_files=sync_files)
        expected = {"schema", "overall", "per_residue", "residue_pair", "origins", "availability",
                    "sample_artifacts", "selected_predictions"}
        if (not isinstance(scoped, dict)
                or not expected <= set(scoped)
                or set(scoped) - expected - {"structure_origins", "structure_sources"}
                or scoped["schema"] not in {"astrolabe.scores/scoped-v1", _SCOPED_SCHEMA}):
            raise ValueError("Invalid scoped score contract wire metadata")

    if preserve_paths:
        targets = tuple(Path(item.original_path) for item in envelope.structures)
        for target, item in zip(targets, envelope.structures, strict=True):
            if not target.is_file() or target.read_bytes() != data.get(
                item.content, NATIVE_STRUCTURE_BYTES_CODEC
            ):
                raise ValueError(f"Trajectory coordinate source changed or is missing: {target}")
    else:
        targets = _restore_structures(
            envelope, data, destination,
            deduplicate_structures=deduplicate_structures, sync_files=sync_files,
        )
    values: dict[str, Any] = {}
    # A scoped envelope stores these legacy fields for older readers. Decode
    # them only when restoring an envelope without the canonical payload.
    scoped_projections = LEGACY_NUMERICAL_FIELDS - {"names", "complex_paths", "complex_poses"}
    for row in envelope.fields:
        if scoped is not None and (row is scoped_row or row.name in scoped_projections):
            continue
        encoded = data.get(row.value, NATIVE_SCORES_FIELD_CODEC)
        if row.name == "complex_paths":
            value = _decode_complex_paths(
                encoded,
                envelope.structures,
                targets,
            )
        elif row.name == _DEFAULT_RAW_FIELD:
            from .default_confidence import DEFAULT_CONFIDENCE_CODECS

            for codec in DEFAULT_CONFIDENCE_CODECS:
                data.register(codec)
            value = _decode_default_raws(encoded, data)
        elif row.name in _SCORE_REFERENCE_TAGS:
            value = _decode_score_reference(encoded, row.name, data)
        else:
            value = _decode_value(
                encoded,
                data,
                destination,
                active_blobs,
                preserve_paths=preserve_paths,
                deduplicate_structures=deduplicate_structures, sync_files=sync_files,
            )
        values[row.name] = value

    if scoped is None:
        # Legacy payloads are already normalized. Do not heuristically rescale
        # a second time, and do not invent missing producer/sample/axis labels.
        restored = _restore_legacy_scores(values)
    else:
        restored = Scores(
            names=values["names"],
            overall=scoped["overall"],
            per_residue=scoped["per_residue"],
            residue_pair=scoped["residue_pair"],
            origins=scoped["origins"],
            availability={(metric, subject): status for metric, subject, status in scoped["availability"]},
            artifacts=ScoreArtifacts(
                values["complex_paths"],
                values["complex_poses"],
                scoped["sample_artifacts"],
                scoped["selected_predictions"],
                scoped.get("structure_origins", {}),
                scoped.get("structure_sources", ()),
            ),
            candidate_scores=values["candidate_scores"],
            post_eval_hook_reports=values["post_eval_hook_reports"],
            derived_structures=values["derived_structures"],
            evaluation_records=values["evaluation_records"],
            candidate_groups=values["candidate_groups"],
        )
    for row in extensions:
        if row is not scoped_row:
            object.__setattr__(restored, row.name, values[row.name])
    restored.validate()
    return restored


def restore_scores(
    blob: Blob,
    data: DataStore,
    destination: Path | str,
    *,
    _active_blobs: set[Blob] | None = None,
    preserve_paths: bool = False,
    deduplicate_structures: bool = False,
    sync_files: bool = True,
) -> Scores:
    """Restore score fields, optionally verify and retain original coordinates."""

    if not isinstance(blob, Blob):
        raise TypeError("blob must be a Blob")
    if not isinstance(data, DataStore):
        raise TypeError("data must be a design DataStore")
    if blob.codec != NATIVE_SCORES_ENVELOPE_CODEC.identity:
        raise ValueError(
            f"blob codec {blob.codec!r} is not a native score envelope"
        )
    active_blobs = set() if _active_blobs is None else _active_blobs
    if blob in active_blobs:
        raise UnsupportedNativeScoresState(
            "native score references contain a cycle"
        )
    active_blobs.add(blob)
    try:
        return _restore_scores(
            blob, data, Path(destination), active_blobs, preserve_paths=preserve_paths,
            deduplicate_structures=deduplicate_structures, sync_files=sync_files,
        )
    finally:
        active_blobs.remove(blob)


_EVIDENCE_PROTOCOL = key_for(("astrolabe.design.legacy/v1",))


@dataclass(frozen=True)
class LegacyAssemblyDependency:
    assembly: str
    occurrences: tuple[Key, ...]
    variables: tuple[tuple[str, Key], ...]


@dataclass(frozen=True)
class LegacyEvidenceDependencies:
    evidence: Evidence
    candidate: Candidate
    assemblies: tuple[LegacyAssemblyDependency, ...]


@dataclass(frozen=True)
class LegacyAssemblyValidity:
    assembly: str
    status: Literal["current", "reference", "invalid"]
    changed_variables: tuple[str, ...]
    rebind_validated: bool


def _assignment_stamp(assignment: Assignment) -> Key:
    return key_for(("astrolabe.design.legacy.assignment/v1", assignment))


def project_assembly_dependencies(
    system: System,
    candidate: Candidate,
    *,
    assemblies: Sequence[str] | None = None,
) -> tuple[LegacyAssemblyDependency, ...]:
    if candidate.system != system.identity:
        raise ValueError("candidate belongs to a different system")
    selected = None if assemblies is None else set(str(name) for name in assemblies)
    assignment_map = {
        assignment.variable: _assignment_stamp(assignment)
        for assignment in candidate.assignments
    }
    grouped: dict[str, list[SegmentPlacement]] = {}
    for occurrence in system.occurrences:
        if selected is not None and occurrence.assembly not in selected:
            continue
        grouped.setdefault(occurrence.assembly, []).append(occurrence)
    result = []
    for assembly_name in sorted(grouped):
        occurrences = tuple(grouped[assembly_name])
        variable_names = tuple(sorted({item.variable for item in occurrences}))
        result.append(
            LegacyAssemblyDependency(
                assembly=assembly_name,
                occurrences=tuple(item.identity for item in occurrences),
                variables=tuple(
                    (variable, assignment_map[variable])
                    for variable in variable_names
                ),
            )
        )
    if selected is not None and selected != set(grouped):
        raise ValueError(
            f"unknown legacy assemblies requested: {sorted(selected - set(grouped))!r}"
        )
    return tuple(result)


def project_evidence_dependencies(
    evidence: Evidence,
    system: System,
    candidate: Candidate,
    *,
    assemblies: Sequence[str] | None = None,
) -> LegacyEvidenceDependencies:
    if evidence.evaluated_candidate != candidate.identity:
        raise ValueError(
            "Evidence subjects are tied to a different evaluated candidate; "
            "use EvidenceUse.relation='reference' instead of relabeling them"
        )
    return LegacyEvidenceDependencies(
        evidence=evidence,
        candidate=candidate,
        assemblies=project_assembly_dependencies(
            system, candidate, assemblies=assemblies
        ),
    )


def invalidate_evidence_projection(
    projection: LegacyEvidenceDependencies,
    system: System,
    edited: Candidate,
) -> tuple[LegacyAssemblyValidity, ...]:
    """Invalidate coupled assemblies; leave other assemblies as references."""

    current = {
        dependency.assembly: dependency
        for dependency in project_assembly_dependencies(
            system,
            edited,
            assemblies=tuple(
                dependency.assembly for dependency in projection.assemblies
            ),
        )
    }
    result = []
    for previous in projection.assemblies:
        before = dict(previous.variables)
        after = dict(current[previous.assembly].variables)
        changed = tuple(
            variable
            for variable, stamp in before.items()
            if after.get(variable) != stamp
        )
        if projection.candidate.identity == edited.identity:
            status: Literal["current", "reference", "invalid"] = "current"
        elif changed:
            status = "invalid"
        else:
            status = "reference"
        result.append(
            LegacyAssemblyValidity(
                assembly=previous.assembly,
                status=status,
                changed_variables=changed,
                rebind_validated=status in {"current", "reference"},
            )
        )
    return tuple(result)


def validate_evidence_rebind(
    projection: LegacyEvidenceDependencies,
    assembly: str,
    system: System,
    edited: Candidate,
) -> LegacyAssemblyValidity:
    """Validate reference reuse after an edit; never relabel raw subjects."""

    for item in invalidate_evidence_projection(projection, system, edited):
        if item.assembly == assembly:
            if not item.rebind_validated:
                raise ValueError(
                    f"assembly {assembly!r} has changed variable dependencies "
                    f"{item.changed_variables!r}; rerun evaluation"
                )
            return item
    raise ValueError(f"unknown projected assembly {assembly!r}")


def _store_evidence_value(data: DataStore, value: Any) -> Blob | None:
    if value is None:
        return None
    try:
        import numpy as np

        if isinstance(value, np.ndarray) or (
            isinstance(value, (list, tuple))
            and value
            and all(isinstance(item, (int, float, np.number)) for item in value)
        ):
            array = np.asarray(value)
            if array.dtype.hasobject:
                raise UnsupportedLegacyState(
                    "object-dtype score arrays cannot be preserved safely"
                )
            return data.put(array, ArrayCodec())
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, np.ndarray):
            return data.put(value, ArrayCodec())
    except ImportError:
        pass
    try:
        native = _canonical_metadata(value, path="score value")
    except UnsupportedLegacyState:
        raise
    return data.put(native, _JSON)


def _numeric_evidence_array(value: Any) -> Any | None:
    """Return the numeric value needing array storage, preserving scalar dtype."""

    try:
        import numpy as np
    except ImportError:
        return None

    if isinstance(value, np.ndarray):
        array = np.asarray(value)
        return array if np.issubdtype(array.dtype, np.number) else None
    if isinstance(value, np.generic):
        if np.issubdtype(value.dtype, np.number) and not bool(np.isfinite(value)):
            return np.asarray(value)
        return None
    if type(value) is float and not math.isfinite(value):
        return np.asarray(value)
    if (
        isinstance(value, (list, tuple))
        and value
        and all(isinstance(item, (int, float, np.number)) for item in value)
    ):
        return np.asarray(value)
    return None


def _measurement_inputs(
    system: System,
    candidate: Candidate,
    *,
    state: str,
    sample: Sample | None,
    artifact: Key | None,
    provenance: str,
    producer: Key,
) -> Any:
    dependencies = [
        Dependency("system", system.identity),
        Dependency("candidate", candidate.identity),
        Dependency("producer", producer),
    ]
    if sample is not None:
        dependencies.append(Dependency("sample", key_for(sample)))
    if artifact is not None:
        dependencies.append(Dependency("artifact", artifact))
    if provenance:
        dependencies.append(Dependency("legacy-provenance", key_for(provenance)))
    dependencies.append(Dependency("state", key_for(state)))
    return manifest(tuple(dependencies))


def _make_measurement(
    data: DataStore,
    *,
    system: System,
    candidate: Candidate,
    state: str,
    quantity: str,
    units: str,
    value: Any,
    subject: Subject,
    axes: tuple[Any, ...],
    provenance: str,
    missing: Literal["present", "partial", "unavailable", "failed"] = "present",
    value_codec: Any | None = None,
    producer_key: Key | None = None,
    provenance_record: str | None = None,
    definition_key: Key | None = None,
) -> Measurement:
    producer = producer_key or key_for(("astrolabe.legacy.standard-scores-producer/v1",))
    inputs = _measurement_inputs(
        system,
        candidate,
        state=state,
        sample=subject.sample,
        artifact=subject.artifact,
        provenance=provenance,
        producer=producer,
    )
    definition = definition_key or key_for(
        (
            "astrolabe.legacy.measurement-definition/v1",
            quantity,
            units,
            provenance,
        )
    )
    valid_mask = None
    if value is not None and value_codec is not None:
        values = data.put(value, value_codec)
    else:
        numeric = _numeric_evidence_array(value) if value is not None else None
        if numeric is None:
            values = _store_evidence_value(data, value)
        else:
            import numpy as np

            values = data.put(numeric, ArrayCodec())
            valid = np.asarray(np.isfinite(numeric), dtype=bool)
            if not bool(np.all(valid)):
                valid_mask = data.put(valid, ArrayCodec())
                if missing != "failed":
                    missing = "partial"
    if values is None and missing == "present":
        missing = "unavailable"
    return Measurement(
        identity=key_for(
            (
                "measurement/v1",
                quantity,
                definition,
                units,
                producer,
                (subject,),
                tuple(axes),
                values,
                missing,
                valid_mask,
                inputs,
            )
        ),
        quantity=quantity,
        definition=definition,
        units=units,
        producer=producer,
        subjects=(subject,),
        axes=tuple(axes),
        values=values,
        missing=missing,
        valid_mask=valid_mask,
        inputs=inputs,
        provenance=provenance_record,
    )


def _legacy_axes(data: DataStore, value: Any, *, label: str) -> tuple[Any, ...]:
    try:
        import numpy as np

        array = np.asarray(value)
        shape = tuple(int(size) for size in array.shape)
        if not shape:
            return ()
    except Exception:
        return ()

    axis_map = data.put(
        {
            "schema": "astrolabe.legacy.axis-map/v1",
            "label": label,
            "shape": list(shape),
            "meaning": "legacy positional indices; residue/atom identity unavailable",
        },
        _INDEX_MAP_CODEC,
    )
    return tuple(
        Axis(name=f"legacy_axis_{index}", kind="legacy_position", index_map=axis_map)
        for index in range(len(shape))
    )


def _observation_axes(data, observation):
    """Translate only the producer-declared axis, never a same-length input."""
    result = []
    for index, axis in enumerate(observation.metric.axes):
        mapping = data.put({
            "schema": "astrolabe.score.native-axis/v1",
            "kind": axis.kind,
            "labels": None if axis.labels is None else [
                {"chain": label.chain_id, "position": label.residue_index, "atom": label.atom_name}
                for label in axis.labels
            ],
            "producer": observation.producer,
            "request_id": observation.request_id,
            "native_sample": None if observation.sample is None else {
                "native_id": observation.sample.native_id, "seed": observation.sample.seed,
            },
        }, _INDEX_MAP_CODEC)
        result.append(Axis(f"{observation.metric.name}_{index}", axis.kind, mapping))
    return tuple(result)


def scores_to_evidence(
    scores: Any,
    system: System,
    candidate: Candidate,
    data: DataStore,
    *,
    samples: Sample | Sequence[Sample] | Mapping[str, Sequence[Sample]] | None = None,
    artifact_sample_by_assembly: Mapping[str, Sample] | None = None,
    state: str = "legacy",
    producer_label: str = "legacy.Scores",
    process_resource: Blob | None = None,
    native_sample_bindings: Mapping | None = None,
) -> Evidence:
    """Project scoped Scores without inventing physical or sample identity."""

    if samples is not None:
        raise ValueError("Request samples cannot bind score arrays; provide explicit native_sample_bindings instead")

    if not isinstance(data, DataStore):
        raise TypeError("data must be a design DataStore")
    if candidate.system != system.identity:
        raise ValueError("candidate belongs to a different system")
    if not isinstance(state, str) or not state:
        raise ValueError("state must be a non-empty string")

    from astrolabe.evaluators.scores import Scores
    from astrolabe.evaluators.score_contributions import normalize_score_contributions

    if not isinstance(scores, Scores):
        raise TypeError("scores must be a Scores instance")
    # Admission precedes the first Loss publication. In that interval no
    # per-observation candidate ID necessarily exists to catch a wrong owner.
    binding = getattr(scores, "loss_input_binding", None)
    if binding is not None and (
        binding["candidate_id"] != candidate.identity.digest
        or binding["system_id"] != system.identity.digest
    ):
        raise UnsupportedLegacyState("Admitted Loss input belongs to another Candidate/System")
    if getattr(scores, "score_reference_candidate_id", None) not in (None, candidate.identity.digest):
        raise UnsupportedLegacyState("Score reference input belongs to another Candidate")
    if process_resource is not None:
        from .process_resources import ProcessResourceCodec
        codec = data._codecs.get(process_resource.codec)
        if data.root is not None or not isinstance(codec, ProcessResourceCodec):
            raise UnsupportedLegacyState("Native execution resources require their memory-only session owner")
        codec.validate_scores(process_resource, scores, candidate.identity)
    if scores.complex_poses not in (None, {}) and process_resource is None:
        raise UnsupportedLegacyState(
            "Scores.complex_poses contains live pose objects; use typed "
            "Artifact conversion before producing Evidence"
        )

    occurrences_by_assembly: dict[str, tuple[SegmentPlacement, ...]] = {}
    for occurrence in system.occurrences:
        occurrences_by_assembly.setdefault(occurrence.assembly, [])
        occurrences_by_assembly[occurrence.assembly] += (occurrence,)

    names = tuple(str(name) for name in scores.names)
    unknown = [name for name in names if name not in occurrences_by_assembly]
    if unknown:
        raise UnsupportedLegacyState(
            f"score assemblies are absent from the translated System: {unknown!r}"
        )

    artifact_by_assembly: dict[str, Artifact] = {}
    artifacts: list[Artifact] = []
    selected_structure_records: dict[str, tuple[Blob, Blob, Path]] = {}
    artifact_bindings = dict(artifact_sample_by_assembly or {})
    if any(not isinstance(name, str) or not name for name in artifact_bindings):
        raise TypeError("artifact_sample_by_assembly keys must be assembly names")
    if any(not isinstance(value, Sample) for value in artifact_bindings.values()):
        raise TypeError("artifact_sample_by_assembly values must be Sample values")
    unknown_bindings = set(artifact_bindings) - set(scores.complex_paths or {})
    if unknown_bindings:
        raise ValueError(
            "artifact sample bindings reference assemblies without selected "
            f"structures: {sorted(unknown_bindings)!r}"
        )
    for assembly_name, raw_path in scores.artifacts.structures.items():
        assembly_name = str(assembly_name)
        if assembly_name not in occurrences_by_assembly:
            raise UnsupportedLegacyState(
                f"complex path belongs to unknown assembly {assembly_name!r}"
            )
        path = Path(raw_path)
        if not path.is_file():
            raise UnsupportedLegacyState(
                f"complex path for assembly {assembly_name!r} is unavailable: {path}"
            )
        content = data.put(path.read_bytes(), _FILE_BYTES_CODEC)
        path_provenance = data.put(
            {
                "schema": "astrolabe.legacy.complex-path-provenance/v1",
                "assembly": assembly_name,
                "path": path.as_posix(),
                "selection_provenance": "legacy RankingSelectedStructure",
                "producing_sample": (
                    None
                    if assembly_name not in artifact_bindings
                    else {
                        "protocol": artifact_bindings[assembly_name].protocol.digest,
                        "replicate": artifact_bindings[assembly_name].replicate,
                        "seed": artifact_bindings[assembly_name].seed,
                        "index": artifact_bindings[assembly_name].index,
                    }
                ),
            },
            _JSON,
        )
        if data.root is not None:
            data.persist((content, path_provenance))
        selected_structure_records[assembly_name] = (
            content,
            path_provenance,
            path,
        )
        sample = artifact_bindings.get(assembly_name)
        if sample is None:
            # A ranking-selected file may be one of many diffusion predictions.
            # Without an explicit producing-sample binding, an Artifact would
            # falsely attach that structure to a request sample.
            continue
        inputs = manifest(
            (
                Dependency("system", system.identity),
                Dependency("candidate", candidate.identity),
                Dependency("sample", key_for(sample)),
                Dependency("content", content.identity),
                Dependency("legacy-artifact-path", path_provenance.identity),
            )
        )
        artifact = Artifact(
            identity=key_for(
                ("artifact/v1", candidate.identity, occurrences_by_assembly[assembly_name],
                 state, sample, content, inputs)
            ),
            candidate=candidate.identity,
            occurrences=occurrences_by_assembly[assembly_name],
            sample=sample,
            content=content,
            derived_from=(),
            inputs=inputs,
        )
        artifact_by_assembly[assembly_name] = artifact
        artifacts.append(artifact)

    measurements: list[Measurement] = []

    def oligo_subject(
        assembly: str,
        sample: Sample | None,
    ) -> Subject:
        artifact = artifact_by_assembly.get(assembly)
        artifact_identity = (
            artifact.identity
            if artifact is not None
            and sample is not None
            and artifact.sample == sample
            else None
        )
        return Subject(
            candidate=candidate.identity,
            state=state,
            assembly=assembly,
            occurrences=tuple(
                occurrence.identity for occurrence in occurrences_by_assembly[assembly]
            ),
            artifact=artifact_identity,
            sample=sample,
        )

    def aggregate_subject(entity: str) -> Subject:
        return Subject(
            candidate=candidate.identity,
            state=state,
            assembly=None,
            occurrences=(),
            artifact=None,
            sample=None,
        )

    def assembly_subject_without_sample(assembly: str) -> Subject:
        return Subject(
            candidate=candidate.identity,
            state=state,
            assembly=assembly,
            occurrences=tuple(
                occurrence.identity for occurrence in occurrences_by_assembly[assembly]
            ),
            artifact=None,
            sample=None,
        )

    # Request-level samples are not evidence of native-array correspondence.
    # Native SampleKey values remain explicit in each observation and its axis
    # mapping. A design Sample can be attached only through an explicit binding.
    for scope, owner in scores.scopes.items():
        for metric_name, mapping in owner.metrics.items():
            for assembly in mapping or {}:
                for index, observation in enumerate(scores.observations(scope, metric_name, assembly)):
                    measurements.append(_make_measurement(
                        data, system=system, candidate=candidate, state=state,
                        quantity=f"{producer_label}.{scope}.{metric_name}.{assembly}.view_{index}",
                        units=observation.metric.unit, value=observation.metric.values,
                        subject=oligo_subject(assembly, None), axes=_observation_axes(data, observation),
                        provenance=f"{scope}; producer={observation.producer!r}; request={observation.request_id!r}; {observation.definition}",
                        producer_key=key_for(("score-producer/v1", observation.producer)),
                    ))
        for index, observation in enumerate(owner.native):
            if (observation.candidate_id is not None
                    and observation.candidate_id != candidate.identity.digest):
                raise UnsupportedLegacyState(
                    f"Native score candidate {observation.candidate_id!r} does not match "
                    f"the evaluated candidate {candidate.identity.digest!r}"
                )
            if observation.proposal_id is not None and observation.candidate_id is None:
                raise UnsupportedLegacyState(
                    "Native score proposal has no verified candidate binding"
                )
            if observation.subject_kind == "system":
                if observation.candidate_id is None:
                    raise UnsupportedLegacyState(
                        "Native system score has no verified candidate binding"
                    )
                if observation.subject != system.identity.digest:
                    raise UnsupportedLegacyState(
                        f"Native score system {observation.subject!r} does not match "
                        f"the evaluated system {system.identity.digest!r}"
                    )
                subject = aggregate_subject(observation.subject)
            elif observation.subject_kind in {"assembly", "complex"}:
                assembly = observation.subject
                if assembly not in occurrences_by_assembly:
                    raise UnsupportedLegacyState(f"Native score references unknown assembly {assembly!r}")
                sample = (native_sample_bindings or {}).get((assembly, observation.sample))
                if sample is not None and not isinstance(sample, Sample):
                    raise TypeError("native_sample_bindings values must be design Sample values")
                subject = oligo_subject(assembly, sample)
            else:
                raise UnsupportedLegacyState(
                    f"Native score subject kind {observation.subject_kind!r} has no typed projection"
                )
            metadata = {
                "schema": "astrolabe.score.observation-provenance/v1",
                "scope": scope, "producer": observation.producer,
                "producer_kind": observation.producer_kind,
                "candidate_id": observation.candidate_id, "proposal_id": observation.proposal_id,
                "request_id": observation.request_id, "subject": observation.subject,
                "subject_kind": observation.subject_kind, "reduction": observation.reduction,
                "sample": None if observation.sample is None else asdict(observation.sample),
                "metric": observation.metric.name, "metric_definition": observation.metric.definition,
                "unit": observation.metric.unit, "definition": observation.definition,
                "status": observation.status,
                "input_origins": [asdict(origin) for origin in observation.input_origins],
            }
            provenance = json.dumps(metadata, sort_keys=True)
            missing = (observation.status if observation.status in {"present", "partial"}
                       else "unavailable")
            value = observation.metric.values
            if value is not None:
                import numpy as np

                value = np.asarray(value)
            measurements.append(_make_measurement(
                data, system=system, candidate=candidate, state=state,
                quantity=f"{producer_label}.{scope}.{observation.metric.name}.{observation.subject}.native_{index}",
                units=observation.metric.unit, value=value, missing=missing,
                subject=subject, axes=_observation_axes(data, observation),
                provenance=provenance,
                producer_key=key_for(
                    ("score-producer/v1", observation.producer) if observation.producer_kind is None
                    else ("score-producer/v1", observation.producer_kind, observation.producer)
                ),
                provenance_record=provenance,
                definition_key=(None if observation.metric.definition is None else key_for((
                    "score-metric/v1", scope, observation.metric.name,
                    observation.metric.definition, observation.metric.unit, observation.metric.axes,
                ))),
            ))

    for assembly, metric_map in (scores.overall.chain_pair_metrics or {}).items():
        if assembly not in occurrences_by_assembly:
            raise UnsupportedLegacyState(f"Chain-pair scores reference unknown assembly {assembly!r}")
        for metric_name in metric_map:
            for index, observation in enumerate(scores.overall.chain_observations(metric_name, assembly)):
                measurements.append(_make_measurement(
                    data, system=system, candidate=candidate, state=state,
                    quantity=f"{producer_label}.overall.{metric_name}.{assembly}.view_{index}",
                    units=observation.metric.unit, value=observation.metric.values, subject=oligo_subject(assembly, None),
                    axes=_observation_axes(data, observation), provenance=observation.definition,
                    producer_key=key_for(("score-producer/v1", observation.producer)),
                ))

    for named, mapping in ((False, scores.per_residue.protomer_plddt), (True, scores.per_residue.protomer_metrics)):
        for protomer, metrics in (mapping or {}).items():
            for metric_name in metrics if named else ("plddt",):
                for index, observation in enumerate(scores.per_residue.protomer_observations(metric_name, protomer, named=named)):
                    measurements.append(_make_measurement(
                        data, system=system, candidate=candidate, state=state,
                        quantity=f"{producer_label}.per_residue.protomer.{protomer}.{metric_name}.{'named' if named else 'plddt'}.view_{index}",
                        units=observation.metric.unit, value=observation.metric.values,
                        subject=aggregate_subject(protomer), axes=_observation_axes(data, observation),
                        provenance=observation.definition,
                        producer_key=key_for(("score-producer/v1", observation.producer)),
                    ))

    for contribution in normalize_score_contributions(scores.overall.contributions):
        if not contribution.enabled:
            continue
        if contribution.scope == "oligo":
            assembly = str(contribution.entity)
            if assembly not in occurrences_by_assembly:
                raise UnsupportedLegacyState(
                    f"score contribution references unknown assembly {assembly!r}"
                )
            # ScoreContribution itself carries no sample/artifact slot.  Do not
            # infer that it belongs to the first score array by list position.
            subject = assembly_subject_without_sample(assembly)
            provenance = (
                f"ScoreContribution[{contribution.source}]: oligo {assembly}; "
                "sample and artifact unavailable"
            )
        elif contribution.scope == "protomer":
            subject = aggregate_subject(str(contribution.entity))
            provenance = (
                f"ScoreContribution[{contribution.source}]: legacy protomer "
                f"{contribution.entity}; occurrence mapping unavailable"
            )
        else:
            subject = aggregate_subject("global")
            provenance = f"ScoreContribution[{contribution.source}]: global"
        measurements.append(
            _make_measurement(
                data,
                system=system,
                candidate=candidate,
                state=state,
                quantity=(
                    f"legacy.contribution.{contribution.source}."
                    f"{contribution.metric_name}"
                ),
                units="unitless",
                value=contribution.value,
                subject=subject,
                axes=_legacy_axes(
                    data,
                    contribution.value,
                    label=f"contribution:{contribution.metric_name}",
                ),
                provenance=provenance,
            )
        )

    for assembly, (content, path_provenance, path) in selected_structure_records.items():
        if assembly in artifact_by_assembly:
            continue
        measurements.append(
            _make_measurement(
                data,
                system=system,
                candidate=candidate,
                state=state,
                quantity=f"legacy.selected_structure_bytes.{assembly}",
                units="bytes",
                value=data.get(content, _FILE_BYTES_CODEC),
                value_codec=_FILE_BYTES_CODEC,
                subject=assembly_subject_without_sample(assembly),
                axes=(),
                provenance=(
                    "Scores.complex_paths ranking selection; producing "
                    "sample, prediction index, and selected-artifact mapping are "
                    f"unavailable; path={path}; provenance={path_provenance.identity.digest}"
                ),
            )
        )

    dependencies = (
        Dependency("system", system.identity),
        Dependency("candidate", candidate.identity),
        Dependency(
            "producer",
            key_for(("legacy.Scores", producer_label)),
        ),
        Dependency("legacy-protocol", _EVIDENCE_PROTOCOL),
    )
    if process_resource is not None:
        dependencies += (Dependency("process-resource", process_resource.identity),)
        resource_inputs = manifest(dependencies)
        measurements.append(Measurement(
            identity=key_for(("native-process-resource/v1", candidate.identity, process_resource)),
            quantity="legacy.process_resource", definition=key_for("native-process-resource/v1"),
            units="process_reference", producer=key_for(producer_label),
            subjects=(Subject(candidate.identity, state, None, (), None, None),),
            axes=(), values=process_resource, missing="present", valid_mask=None,
            inputs=resource_inputs,
        ))
    evidence_inputs = manifest(dependencies)
    evidence = Evidence(
        identity=key_for(("evidence-pending/v1",)),
        evaluated_candidate=candidate.identity,
        artifacts=tuple(artifacts),
        measurements=(),
        inputs=evidence_inputs,
    )
    return evidence.with_measurements(tuple(measurements))


# Deprecated function spelling; no second score representation.
standard_scores_to_evidence = scores_to_evidence


__all__ = [
    "LegacyAssemblyDependency",
    "LegacyAssemblyValidity",
    "LegacyEvidenceDependencies",
    "NATIVE_SCORES_ENVELOPE_CODEC",
    "NATIVE_SCORES_FIELD_CODEC",
    "NATIVE_SCORES_REFERENCE_CODECS",
    "NATIVE_STRUCTURE_BYTES_CODEC",
    "NativeScoreField",
    "NativeScoresEnvelope",
    "NativeScoresFieldCodec",
    "NativeSourceStructure",
    "NativeStructureBytesCodec",
    "UnsupportedNativeScoresState",
    "invalidate_evidence_projection",
    "project_assembly_dependencies",
    "project_evidence_dependencies",
    "restore_scores",
    "scores_to_evidence",
    "snapshot_scores",
    "standard_scores_to_evidence",
    "validate_evidence_rebind",
]
