"""Wire translation for canonical ``Scores`` and historical v2 envelopes.

This is an owner-local transitional format, not a generic operation payload.
It snapshots the already-normalized native result, references numeric arrays
through ``DataStore``, and carries selected structure bytes separately from
their original path provenance.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, fields, is_dataclass, replace
import json
import math
import os
from pathlib import Path, PurePath
import re
from typing import TYPE_CHECKING, Any

from .store import ArrayCodec, DataStore, DataclassCodec
from .types import Blob, Key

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
    if path.exists():
        if not path.is_file() or path.read_bytes() != content:
            raise FileExistsError(
                f"restore destination already contains different data: {path}"
            )
        return
    descriptor = None
    created = False
    try:
        descriptor = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        created = True
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            handle.write(content)
            handle.flush()
            if sync:
                os.fsync(handle.fileno())
    except FileExistsError:
        if path.is_file() and path.read_bytes() == content:
            return
        raise
    except BaseException:
        if descriptor is not None:
            os.close(descriptor)
        if created:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        raise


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


__all__ = [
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
    "restore_scores",
    "snapshot_scores",
]
