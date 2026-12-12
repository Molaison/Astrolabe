"""Content-addressed storage for unified design data.

DataStore owns hashing and persistence. Codecs own canonical byte formats and
the typed references contained in their values.
"""

from __future__ import annotations

import base64
from collections import OrderedDict, deque
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
import tempfile
import threading
from typing import Any, Generic, TypeVar
from urllib.parse import quote, unquote

from astrolabe.profiling import event, profiled

from . import checkpoint_blobs, types as design_types
from .types import Blob, Codec, Key


T = TypeVar("T")
_EXACT_PRIMITIVE_TYPES = frozenset((int, str, bool, type(None)))


class BlobUnavailable(KeyError):
    """A known reference has no readable content in this store."""

    def __init__(self, reference: Blob, path: Path | None = None):
        self.reference, self.path = reference, path
        reason = "not in memory" if path is None else "unavailable"
        super().__init__(f"blob {reference.codec}:{reference.identity.digest} is {reason}")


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


def _validate_json_native(value: Any, *, path: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite JSON float at {path}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_native(item, path=f"{path}[{index}]")
        return
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError(f"JSON object keys at {path} must be strings")
        for key, item in value.items():
            _validate_json_native(item, path=f"{path}[{key!r}]")
        return
    raise TypeError(
        f"value at {path} is not JSON-native: {type(value).__module__}."
        f"{type(value).__qualname__}"
    )


class JSONCodec:
    """Canonical JSON codec for JSON-native dictionaries and collections."""

    def __init__(self, identity: str = "json/v1") -> None:
        if not isinstance(identity, str) or not identity:
            raise ValueError("codec identity must be a non-empty string")
        self.identity = identity

    def encode(self, value: Any) -> bytes:
        _validate_json_native(value, path="$")
        return _json_bytes(value)

    def decode(self, data: bytes) -> Any:
        if not isinstance(data, bytes):
            raise TypeError("encoded JSON data must be bytes")
        value = _decode_json(data)
        # ``json.loads`` maps an overflowing literal such as ``1e999`` to
        # ``inf`` without invoking ``parse_constant``. Validate the decoded
        # tree so reload enforces the same finite-float contract as encode.
        _validate_json_native(value, path="$")
        return value

    def references(self, value: Any) -> tuple[Blob, ...]:
        _validate_json_native(value, path="$")
        return ()

    def compatibility_key(self) -> tuple[str, str]:
        return (type(self).__name__, self.identity)


class ArrayCodec:
    """NumPy ``.npy`` codec; decoded arrays are independent and read-only."""

    def __init__(self, identity: str = "numpy/v1") -> None:
        if not isinstance(identity, str) or not identity:
            raise ValueError("codec identity must be a non-empty string")
        self.identity = identity

    def encode(self, value: Any) -> bytes:
        import numpy as np

        array = np.asarray(value)
        if array.dtype.hasobject:
            raise TypeError("object dtype arrays are not supported")
        buffer = io.BytesIO()
        np.save(buffer, array, allow_pickle=False)
        return buffer.getvalue()

    def decode(self, data: bytes) -> Any:
        import numpy as np

        if not isinstance(data, bytes):
            raise TypeError("encoded array data must be bytes")
        array = np.load(io.BytesIO(data), allow_pickle=False)
        array = np.array(array, copy=True, order="C")
        array.setflags(write=False)
        return array

    def references(self, value: Any) -> tuple[Blob, ...]:
        import numpy as np

        array = np.asarray(value)
        if array.dtype.hasobject:
            raise TypeError("object dtype arrays are not supported")
        return ()

    def compatibility_key(self) -> tuple[str, str]:
        return (type(self).__name__, self.identity)


class DataclassCodec(Generic[T]):
    """JSON-safe recursive dataclass codec with an explicit type allowlist."""

    def __init__(
        self,
        value_type: type[T] | object,
        identity: str,
        *,
        nested_types: tuple[type[Any], ...] = (),
    ) -> None:
        if not isinstance(identity, str) or not identity:
            raise ValueError("codec identity must be a non-empty string")
        if value_type is not object and not (
            isinstance(value_type, type) and is_dataclass(value_type)
        ):
            raise TypeError("value_type must be a dataclass type or object")

        self.value_type = value_type
        self.identity = identity
        self._sealed = False
        registered: dict[str, type[Any]] = {}
        decode_registered: dict[str, type[Any]] = {}
        for dataclass_type in _design_dataclass_types():
            _register_dataclass_type(registered, decode_registered, dataclass_type)
        if value_type is not object:
            _register_dataclass_type(registered, decode_registered, value_type)
        for nested_type in nested_types:
            if not isinstance(nested_type, type) or not is_dataclass(nested_type):
                raise TypeError("nested_types entries must be dataclass types")
            _register_dataclass_type(registered, decode_registered, nested_type)
        self._types = registered
        self._decode_types = decode_registered
        self._field_cache: dict[
            type[Any],
            tuple[
                str,
                tuple[tuple[str, bool], ...],
                frozenset[str],
                frozenset[str],
                tuple[str, ...],
            ],
        ] = {}

    def _type_info(
        self,
        value_type: type[Any],
    ) -> tuple[
        str,
        tuple[tuple[str, bool], ...],
        frozenset[str],
        frozenset[str],
        tuple[str, ...],
    ]:
        cached = self._field_cache.get(value_type)
        if cached is not None:
            return cached
        tag = _type_tag(value_type)
        dc_fields = fields(value_type)
        encode_fields = tuple(
            (item.name, bool(item.metadata.get("omit_none")))
            for item in dc_fields
        )
        all_names = frozenset(item.name for item in dc_fields)
        required_names = frozenset(
            item.name
            for item in dc_fields
            if not (item.metadata.get("omit_none") and item.default is None)
        )
        ref_fields = tuple(item.name for item in dc_fields)
        info = (tag, encode_fields, all_names, required_names, ref_fields)
        self._field_cache[value_type] = info
        return info

    def register_types(self, *value_types: type[Any]) -> None:
        """Register additional dataclass types before first encode/decode use."""

        if self._sealed:
            raise RuntimeError("cannot register types after codec use")
        additions: dict[str, type[Any]] = dict(self._types)
        decode_additions: dict[str, type[Any]] = dict(self._decode_types)
        for value_type in value_types:
            if not isinstance(value_type, type) or not is_dataclass(value_type):
                raise TypeError("registered types must be dataclasses")
            _register_dataclass_type(additions, decode_additions, value_type)
        self._types = additions
        self._decode_types = decode_additions

    @property
    def _used(self) -> bool:
        return self._sealed

    def encode(self, value: T) -> bytes:
        self._sealed = True
        # Object roots are validated by the encoding traversal itself. Decode
        # still needs its separate check after dataclass constructors have run.
        if self.value_type is not object:
            self._validate_root(value)
        try:
            encoded = self._encode_value_fast(value)
        except (TypeError, ValueError):
            encoded = self._encode_value(value, path="$")
        return _json_bytes(encoded)

    def _encode_with_references(self, value: T) -> tuple[bytes, tuple[Blob, ...]]:
        """Encode value and collect its Blob references in a single traversal."""
        self._sealed = True
        if self.value_type is not object:
            self._validate_root(value)
        refs: list[Blob] = []
        try:
            encoded = self._encode_value_fast(value, refs)
        except (TypeError, ValueError):
            encoded = self._encode_value(value, path="$")
            return _json_bytes(encoded), self.references(value)
        return _json_bytes(encoded), tuple(refs)

    def decode(self, data: bytes) -> T:
        self._sealed = True
        if not isinstance(data, bytes):
            raise TypeError("encoded dataclass data must be bytes")
        parsed = _decode_json(data)
        try:
            value = self._decode_value_fast(parsed)
        except (TypeError, ValueError):
            value = self._decode_value(parsed, path="$")
        self._validate_root(value)
        return value

    def _decode_references(self, data: bytes) -> tuple[Blob, ...]:
        """Decode and validate encoded bytes, returning all contained Blob references."""
        self._sealed = True
        if not isinstance(data, bytes):
            raise TypeError("encoded dataclass data must be bytes")
        parsed = _decode_json(data)
        try:
            value = self._decode_value_fast(parsed)
        except (TypeError, ValueError):
            value = self._decode_value(parsed, path="$")
        return self.references(value)

    def references(self, value: T) -> tuple[Blob, ...]:
        self._sealed = True
        if self.value_type is not object:
            self._validate_root(value)
        result: list[Blob] = []
        try:
            self._collect_references_fast(value, result)
        except (TypeError, ValueError):
            return tuple(self._collect_references(value, path="$"))
        return tuple(result)

    def compatibility_key(self) -> tuple[Any, ...]:
        root = "*" if self.value_type is object else _type_tag(self.value_type)
        return (
            type(self).__name__,
            self.identity,
            root,
            tuple(sorted((_type_tag(value_type) for value_type in self._types.values()))),
        )

    def _validate_root(self, value: Any) -> None:
        if self.value_type is object:
            try:
                self._validate_structured_value_fast(value)
            except (TypeError, ValueError):
                self._validate_structured_value(value, path="$")
            return
        if not is_dataclass(value) or isinstance(value, type):
            raise TypeError(
                f"DataclassCodec expects a {self.value_type.__name__} dataclass"
            )
        if type(value) is not self.value_type:
            raise TypeError(
                f"codec expects {self.value_type.__name__}, got "
                f"{type(value).__name__}"
            )
        tag = _type_tag(type(value))
        if tag not in self._types:
            raise TypeError(f"dataclass type {tag!r} is not registered")

    def _validate_structured_value_fast(self, value: Any) -> None:
        vtype = type(value)
        if value is None or vtype is str or vtype is int or vtype is bool or vtype is bytes:
            return
        if vtype is float:
            if not math.isfinite(value):
                raise ValueError("non-finite float")
            return
        if vtype is tuple or vtype is list:
            if not value or set(map(type, value)) <= _EXACT_PRIMITIVE_TYPES:
                return
            for item in value:
                self._validate_structured_value_fast(item)
            return
        if vtype is dict:
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError("dictionary keys must be strings")
                self._validate_structured_value_fast(item)
            return
        cached = self._field_cache.get(vtype)
        if cached is not None:
            tag, _, _, _, ref_fields = cached
            if tag not in self._types:
                raise TypeError(f"dataclass type {tag!r} is not registered")
            for name in ref_fields:
                self._validate_structured_value_fast(getattr(value, name))
            return
        if isinstance(value, (str, bool, int, bytes, Path)):
            return
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("non-finite float")
            return
        if isinstance(value, (tuple, list, set, frozenset)):
            for item in value:
                self._validate_structured_value_fast(item)
            return
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError("dictionary keys must be strings")
                self._validate_structured_value_fast(item)
            return
        if is_dataclass(value) and not isinstance(value, type):
            tag, _, _, _, ref_fields = self._type_info(vtype)
            if tag not in self._types:
                raise TypeError(f"dataclass type {tag!r} is not registered")
            for name in ref_fields:
                self._validate_structured_value_fast(getattr(value, name))
            return
        raise TypeError("unsupported structured value")

    def _encode_value_fast(self, value: Any, refs: list[Blob] | None = None) -> Any:
        vtype = type(value)
        if value is None or vtype is str or vtype is int or vtype is bool:
            return value
        if vtype is float:
            if not math.isfinite(value):
                raise ValueError("non-finite float")
            return value
        if vtype is tuple:
            if not value or set(map(type, value)) <= _EXACT_PRIMITIVE_TYPES:
                return {"$tuple": value}
            return {"$tuple": [self._encode_value_fast(item, refs) for item in value]}
        if vtype is list:
            if not value or set(map(type, value)) <= _EXACT_PRIMITIVE_TYPES:
                return {"$list": value}
            return {"$list": [self._encode_value_fast(item, refs) for item in value]}
        if vtype is dict:
            encoded_dict: dict[str, Any] = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError("dictionary keys must be strings")
                encoded_dict[key] = self._encode_value_fast(item, refs)
            return {"$dict": encoded_dict}
        if vtype is bytes:
            return {"$bytes": base64.b64encode(value).decode("ascii")}
        cached = self._field_cache.get(vtype)
        if cached is not None:
            if refs is not None and vtype is Blob:
                refs.append(value)
            tag, encode_fields, _, _, _ = cached
            if tag not in self._types:
                raise TypeError(f"nested dataclass type {tag!r} is not registered")
            encoded_fields: dict[str, Any] = {}
            for name, omit_none in encode_fields:
                field_value = getattr(value, name)
                if omit_none and field_value is None:
                    continue
                encoded_fields[name] = self._encode_value_fast(field_value, refs)
            return {"$dataclass": tag, "fields": encoded_fields}
        if isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("non-finite float")
            return value
        if isinstance(value, bytes):
            return {"$bytes": base64.b64encode(value).decode("ascii")}
        if isinstance(value, Path):
            return {"$path": value.as_posix()}
        if isinstance(value, tuple):
            return {"$tuple": [self._encode_value_fast(item, refs) for item in value]}
        if isinstance(value, list):
            return {"$list": [self._encode_value_fast(item, refs) for item in value]}
        if isinstance(value, (set, frozenset)):
            encoded_items = [self._encode_value_fast(item, refs) for item in value]
            encoded_items.sort(
                key=lambda item: json.dumps(
                    item, sort_keys=True, separators=(",", ":")
                )
            )
            return {"$set": encoded_items}
        if isinstance(value, dict):
            encoded_dict = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError("dictionary keys must be strings")
                encoded_dict[key] = self._encode_value_fast(item, refs)
            return {"$dict": encoded_dict}
        if is_dataclass(value) and not isinstance(value, type):
            if refs is not None and (vtype is Blob or isinstance(value, Blob)):
                refs.append(value)
            tag, encode_fields, _, _, _ = self._type_info(vtype)
            if tag not in self._types:
                raise TypeError(f"nested dataclass type {tag!r} is not registered")
            encoded_fields: dict[str, Any] = {}
            for name, omit_none in encode_fields:
                field_value = getattr(value, name)
                if omit_none and field_value is None:
                    continue
                encoded_fields[name] = self._encode_value_fast(field_value, refs)
            return {"$dataclass": tag, "fields": encoded_fields}
        raise TypeError("unsupported dataclass field value")

    def _decode_value_fast(self, value: Any) -> Any:
        vtype = type(value)
        if value is None or vtype is str or vtype is int or vtype is bool:
            return value
        if vtype is float:
            if not math.isfinite(value):
                raise ValueError("non-finite float")
            return value
        if vtype is not dict:
            raise ValueError("invalid encoded value")
        size = len(value)
        if size == 1:
            if "$tuple" in value:
                encoded = value["$tuple"]
                if type(encoded) is not list:
                    raise ValueError("invalid tuple value")
                if not encoded:
                    return ()
                if set(map(type, encoded)) <= _EXACT_PRIMITIVE_TYPES:
                    return tuple(encoded)
                return tuple(self._decode_value_fast(item) for item in encoded)
            if "$dict" in value:
                encoded = value["$dict"]
                if type(encoded) is not dict:
                    raise ValueError("invalid dictionary value")
                return {
                    key: self._decode_value_fast(item)
                    for key, item in encoded.items()
                }
            if "$list" in value:
                encoded = value["$list"]
                if type(encoded) is not list:
                    raise ValueError("invalid list value")
                if not encoded or set(map(type, encoded)) <= _EXACT_PRIMITIVE_TYPES:
                    return encoded
                return [self._decode_value_fast(item) for item in encoded]
            if "$bytes" in value:
                encoded = value["$bytes"]
                if type(encoded) is not str:
                    raise ValueError("invalid bytes value")
                return base64.b64decode(encoded.encode("ascii"), validate=True)
            if "$path" in value:
                encoded = value["$path"]
                if type(encoded) is not str:
                    raise ValueError("invalid path value")
                return Path(encoded)
            if "$set" in value:
                encoded = value["$set"]
                if type(encoded) is not list:
                    raise ValueError("invalid set value")
                return {self._decode_value_fast(item) for item in encoded}
            raise ValueError("unknown dataclass codec envelope")
        if size == 2 and "$dataclass" in value and "fields" in value:
            tag = value["$dataclass"]
            encoded_fields = value["fields"]
            if type(tag) is not str or type(encoded_fields) is not dict:
                raise ValueError("invalid dataclass envelope")
            value_type = self._decode_types.get(tag)
            if value_type is None:
                raise TypeError(f"unregistered dataclass type {tag!r}")
            _, _, expected_fields, required_fields, _ = self._type_info(value_type)
            keys = encoded_fields.keys()
            if not (required_fields <= keys <= expected_fields):
                raise ValueError(
                    f"dataclass fields for {tag!r} do not match the registered type"
                )
            return value_type(
                **{
                    name: self._decode_value_fast(item)
                    for name, item in encoded_fields.items()
                }
            )
        raise ValueError("unknown dataclass codec envelope")

    def _collect_references_fast(self, value: Any, out: list[Blob]) -> None:
        vtype = type(value)
        if value is None or vtype is str or vtype is int or vtype is bool or vtype is bytes:
            return
        if vtype is float:
            if self.value_type is object and not math.isfinite(value):
                raise ValueError("non-finite float")
            return
        if vtype is Blob:
            if self.value_type is object:
                self._validate_structured_value_fast(value)
            out.append(value)
            return
        if vtype is tuple or vtype is list:
            if not value or set(map(type, value)) <= _EXACT_PRIMITIVE_TYPES:
                return
            for item in value:
                self._collect_references_fast(item, out)
            return
        if vtype is dict:
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError("dictionary keys must be strings")
                self._collect_references_fast(item, out)
            return
        cached = self._field_cache.get(vtype)
        if cached is not None:
            tag, _, _, _, ref_fields = cached
            if tag not in self._types:
                raise TypeError(f"nested dataclass type {tag!r} is not registered")
            for name in ref_fields:
                self._collect_references_fast(getattr(value, name), out)
            return
        if isinstance(value, (str, bool, int, bytes, Path)):
            return
        if isinstance(value, float):
            if self.value_type is object and not math.isfinite(value):
                raise ValueError("non-finite float")
            return
        if isinstance(value, Blob):
            if self.value_type is object:
                self._validate_structured_value_fast(value)
            out.append(value)
            return
        if isinstance(value, (tuple, list, set, frozenset)):
            for item in value:
                self._collect_references_fast(item, out)
            return
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError("dictionary keys must be strings")
                self._collect_references_fast(item, out)
            return
        if is_dataclass(value) and not isinstance(value, type):
            tag, _, _, _, ref_fields = self._type_info(vtype)
            if tag not in self._types:
                raise TypeError(f"nested dataclass type {tag!r} is not registered")
            for name in ref_fields:
                self._collect_references_fast(getattr(value, name), out)
            return
        raise TypeError("unsupported referenced value")

    def _validate_structured_value(self, value: Any, *, path: str) -> None:
        if value is None or isinstance(value, (str, bool, int, bytes, Path)):
            return
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"non-finite float at {path}")
            return
        if isinstance(value, (tuple, list, set, frozenset)):
            for index, item in enumerate(value):
                self._validate_structured_value(item, path=f"{path}[{index}]")
            return
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise TypeError(f"dictionary keys at {path} must be strings")
            for key, item in value.items():
                self._validate_structured_value(item, path=f"{path}[{key!r}]")
            return
        if is_dataclass(value) and not isinstance(value, type):
            tag = _type_tag(type(value))
            if tag not in self._types:
                raise TypeError(f"dataclass type {tag!r} is not registered")
            for field in fields(value):
                self._validate_structured_value(
                    getattr(value, field.name),
                    path=f"{path}.{field.name}",
                )
            return
        raise TypeError(
            f"unsupported structured value at {path}: "
            f"{type(value).__module__}.{type(value).__qualname__}"
        )

    def _encode_value(self, value: Any, *, path: str) -> Any:
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"non-finite float at {path}")
            return value
        if isinstance(value, bytes):
            return {"$bytes": base64.b64encode(value).decode("ascii")}
        if isinstance(value, Path):
            return {"$path": value.as_posix()}
        if isinstance(value, tuple):
            return {
                "$tuple": [
                    self._encode_value(item, path=f"{path}[{index}]")
                    for index, item in enumerate(value)
                ]
            }
        if isinstance(value, list):
            return {
                "$list": [
                    self._encode_value(item, path=f"{path}[{index}]")
                    for index, item in enumerate(value)
                ]
            }
        if isinstance(value, (set, frozenset)):
            encoded_items = [
                self._encode_value(item, path=f"{path}{{set}}")
                for item in value
            ]
            encoded_items.sort(
                key=lambda item: json.dumps(
                    item, sort_keys=True, separators=(",", ":")
                )
            )
            return {"$set": encoded_items}
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise TypeError(f"dictionary keys at {path} must be strings")
            return {
                "$dict": {
                    key: self._encode_value(item, path=f"{path}[{key!r}]")
                    for key, item in value.items()
                }
            }
        if is_dataclass(value) and not isinstance(value, type):
            tag = _type_tag(type(value))
            if tag not in self._types:
                raise TypeError(
                    f"nested dataclass type {tag!r} is not registered"
                )
            return {
                "$dataclass": tag,
                "fields": {
                    field.name: self._encode_value(
                        getattr(value, field.name),
                        path=f"{path}.{field.name}",
                    )
                    for field in fields(value)
                    if not (field.metadata.get("omit_none") and getattr(value, field.name) is None)
                },
            }
        raise TypeError(
            f"unsupported dataclass field value at {path}: "
            f"{type(value).__module__}.{type(value).__qualname__}; "
            "numeric arrays must be stored as Blob references"
        )

    def _decode_value(self, value: Any, *, path: str) -> Any:
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"non-finite float at {path}")
            return value
        if not isinstance(value, dict):
            raise ValueError(f"invalid encoded value at {path}")

        if set(value) == {"$bytes"}:
            encoded = value["$bytes"]
            if not isinstance(encoded, str):
                raise ValueError(f"invalid bytes value at {path}")
            return base64.b64decode(encoded.encode("ascii"), validate=True)
        if set(value) == {"$path"}:
            encoded = value["$path"]
            if not isinstance(encoded, str):
                raise ValueError(f"invalid path value at {path}")
            return Path(encoded)
        if set(value) == {"$tuple"}:
            encoded = value["$tuple"]
            if not isinstance(encoded, list):
                raise ValueError(f"invalid tuple value at {path}")
            return tuple(
                self._decode_value(item, path=f"{path}[{index}]")
                for index, item in enumerate(encoded)
            )
        if set(value) == {"$list"}:
            encoded = value["$list"]
            if not isinstance(encoded, list):
                raise ValueError(f"invalid list value at {path}")
            return [
                self._decode_value(item, path=f"{path}[{index}]")
                for index, item in enumerate(encoded)
            ]
        if set(value) == {"$set"}:
            encoded = value["$set"]
            if not isinstance(encoded, list):
                raise ValueError(f"invalid set value at {path}")
            return {
                self._decode_value(item, path=f"{path}{{set}}")
                for item in encoded
            }
        if set(value) == {"$dict"}:
            encoded = value["$dict"]
            if not isinstance(encoded, dict):
                raise ValueError(f"invalid dictionary value at {path}")
            if any(not isinstance(key, str) for key in encoded):
                raise ValueError(f"invalid dictionary key at {path}")
            return {
                key: self._decode_value(item, path=f"{path}[{key!r}]")
                for key, item in encoded.items()
            }
        if set(value) == {"$dataclass", "fields"}:
            tag = value["$dataclass"]
            encoded_fields = value["fields"]
            if not isinstance(tag, str) or not isinstance(encoded_fields, dict):
                raise ValueError(f"invalid dataclass envelope at {path}")
            value_type = self._decode_types.get(tag)
            if value_type is None:
                raise TypeError(f"unregistered dataclass type {tag!r}")
            expected_fields = {field.name for field in fields(value_type)}
            optional_fields = {
                field.name for field in fields(value_type)
                if field.metadata.get("omit_none") and field.default is None
            }
            if not expected_fields - optional_fields <= set(encoded_fields) <= expected_fields:
                raise ValueError(
                    f"dataclass fields for {tag!r} do not match the registered type"
                )
            kwargs = {
                name: self._decode_value(item, path=f"{path}.{name}")
                for name, item in encoded_fields.items()
            }
            return value_type(**kwargs)
        raise ValueError(f"unknown dataclass codec envelope at {path}")

    def _collect_references(self, value: Any, *, path: str) -> list[Blob]:
        if value is None or isinstance(value, (str, bool, int, bytes, Path)):
            return []
        if isinstance(value, float):
            # Typed-root reference discovery historically accepts all floats.
            if self.value_type is object and not math.isfinite(value):
                raise ValueError(f"non-finite float at {path}")
            return []
        if isinstance(value, Blob):
            if self.value_type is object:
                # A Blob is a reference leaf, but its fields still need the
                # object-root structural validation (including its allowlist).
                self._validate_structured_value(value, path=path)
            return [value]
        if isinstance(value, (tuple, list, set, frozenset)):
            result: list[Blob] = []
            for index, item in enumerate(value):
                result.extend(
                    self._collect_references(item, path=f"{path}[{index}]")
                )
            return result
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise TypeError(f"dictionary keys at {path} must be strings")
            result = []
            for key, item in value.items():
                result.extend(
                    self._collect_references(item, path=f"{path}[{key!r}]")
                )
            return result
        if is_dataclass(value) and not isinstance(value, type):
            tag = _type_tag(type(value))
            if tag not in self._types:
                raise TypeError(
                    f"nested dataclass type {tag!r} is not registered"
                )
            result = []
            for field in fields(value):
                result.extend(
                    self._collect_references(
                        getattr(value, field.name),
                        path=f"{path}.{field.name}",
                    )
                )
            return result
        raise TypeError(
            f"unsupported referenced value at {path}: "
            f"{type(value).__module__}.{type(value).__qualname__}"
        )


def _type_tag(value_type: type[Any]) -> str:
    return design_types.serialized_type_tag(value_type)


def _type_aliases(value_type: type[Any]) -> tuple[str, ...]:
    return design_types.serialized_type_aliases(value_type)


def _register_dataclass_type(
    canonical_map: dict[str, type[Any]],
    decode_map: dict[str, type[Any]],
    value_type: type[Any],
) -> None:
    canonical = _type_tag(value_type)
    existing = canonical_map.get(canonical)
    if existing is not None and existing is not value_type:
        raise ValueError(f"conflicting dataclass registration for {canonical!r}")
    canonical_map[canonical] = value_type
    for alias in _type_aliases(value_type):
        existing_alias = decode_map.get(alias)
        if existing_alias is not None and existing_alias is not value_type:
            raise ValueError(f"conflicting dataclass decode alias {alias!r}")
        decode_map[alias] = value_type


def _design_dataclass_types() -> tuple[type[Any], ...]:
    from astrolabe.core.identity import ProtomerRef, ResidueIdentity, SegmentRef

    result: list[type[Any]] = []
    for name in getattr(design_types, "__all__", ()):
        value = getattr(design_types, name, None)
        if (
            isinstance(value, type)
            and is_dataclass(value)
            and value.__module__ == design_types.__name__
        ):
            result.append(value)
    return tuple(dict.fromkeys((*result, ProtomerRef, ResidueIdentity, SegmentRef)))


def _file_identity(status: os.stat_result) -> tuple[int, ...]:
    # Do not use atime: reading a blob must not invalidate its proof.
    return (status.st_dev, status.st_ino, status.st_mode, status.st_size,
            status.st_mtime_ns, status.st_ctime_ns)


@dataclass(frozen=True)
class _DurableMember:
    encoded_size: int
    encoded_digest: str
    codec: Codec[Any]
    compatibility: Any
    children: tuple[Blob, ...]
    file_identity: tuple[int, ...]
    directories: tuple[tuple[Path, tuple[int, int]], ...]


@dataclass(frozen=True)
class _CheckpointMember:
    complete_closure: bool
    codec: Codec[Any]
    compatibility: Any
    children: tuple[Blob, ...]


class _MemoryCache(OrderedDict):
    """OrderedDict byte-budget cache keeping dict compatibility for DataStore._memory."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.total_bytes = 0
        super().__init__()
        if args or kwargs:
            self.update(*args, **kwargs)

    def __setitem__(self, key: Blob, value: bytes) -> None:
        old = super().get(key)
        if old is not None:
            self.total_bytes -= len(old)
        super().__setitem__(key, value)
        self.total_bytes += len(value)

    def __delitem__(self, key: Blob) -> None:
        old = super().__getitem__(key)
        super().__delitem__(key)
        self.total_bytes -= len(old)

    def pop(self, key: Blob, *args: Any) -> Any:
        if key in self:
            old = super().__getitem__(key)
            super().__delitem__(key)
            self.total_bytes -= len(old)
            return old
        if args:
            return args[0]
        raise KeyError(key)

    def popitem(self, last: bool = True) -> tuple[Blob, bytes]:
        key, value = super().popitem(last=last)
        self.total_bytes -= len(value)
        return key, value

    def clear(self) -> None:
        super().clear()
        self.total_bytes = 0

    def setdefault(self, key: Blob, default: Any = None) -> Any:
        if key in self:
            return self[key]
        self[key] = default
        return default

    def update(self, *args: Any, **kwargs: Any) -> None:
        if len(args) > 1:
            raise TypeError(f"update expected at most 1 argument, got {len(args)}")
        if args:
            other = args[0]
            items = other.items() if hasattr(other, "items") else other
            for key, value in items:
                self[key] = value
        for key, value in kwargs.items():
            self[key] = value


def _immutable_checkpoint_codec(codec):
    # Opt-in applies only to the implementing class, never inherited by an
    # unreviewed subclass overriding decode/references.
    return (type(codec) in (JSONCodec, ArrayCodec, DataclassCodec)
            or type(codec).__dict__.get("immutable_checkpoint_references") is True)


class DataStore:
    """Content-addressed storage with memory-only and optional durable modes."""

    # Bound retained proofs, not the existing store's scientific data lifetime.
    _PROOF_LIMIT = 4096
    _DEFAULT_MEMORY_BUDGET_BYTES = 128 * 1024 * 1024

    def __init__(
        self,
        root: Path | None = None,
        *,
        reuse_durable_closures: bool = False,
        memory_budget_bytes: int | None = _DEFAULT_MEMORY_BUDGET_BYTES,
    ) -> None:
        # Freeze the absolute root at construction without dereferencing
        # symlinks, so a later ``os.chdir`` cannot move durable bytes while
        # mixed-layout detection and symlink compaction guards see the real path.
        self.root = checkpoint_blobs._logical_root(
            None if root is None else Path(os.path.abspath(root))
        )
        self._checkpoint_db = checkpoint_blobs.checkpoint_db(self.root)
        # Guards ``_memory``/``_persisted`` and the validated-children LRU. Disk
        # I/O is deliberately performed outside this lock.
        self._lock = threading.RLock()
        self._memory: _MemoryCache = _MemoryCache()
        self._persisted: set[Blob] = set()
        self._memory_budget_bytes: int | None = None
        self.memory_budget_bytes = memory_budget_bytes
        self._codecs: dict[str, Codec[Any]] = {}
        self._durable_members: OrderedDict[Blob, _DurableMember] = OrderedDict()
        self._durable_directories: OrderedDict[Path, tuple[int, ...]] = OrderedDict()
        self._checkpoint_members: OrderedDict[Blob, _CheckpointMember] = OrderedDict()
        self._put_children: OrderedDict[Blob, tuple[Codec[Any], Any, tuple[Blob, ...]]] = OrderedDict()
        self._checkpoint_proof_lock = threading.RLock()
        self._checkpoint_scope: tuple[int, Path] | None = None
        self._durable_scope: tuple[int, Path] | None = None
        self.reuse_durable_closures = reuse_durable_closures

    @property
    def storage_path(self) -> Path | None:
        """Physical storage path; root remains the logical object root."""
        return self._checkpoint_db if self._checkpoint_db is not None else self.root

    @property
    def memory_budget_bytes(self) -> int | None:
        return self._memory_budget_bytes

    @memory_budget_bytes.setter
    def memory_budget_bytes(self, value: int | None) -> None:
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError("memory_budget_bytes must be a non-negative integer or None")
        self._memory_budget_bytes = value
        self._evict_memory_if_needed()

    @property
    def memory_bytes(self) -> int:
        with self._lock:
            return self._memory.total_bytes

    def _evict_memory_if_needed(self) -> None:
        with self._lock:
            if self.root is None or self._memory_budget_bytes is None:
                return
            excess = self._memory.total_bytes - self._memory_budget_bytes
            if excess <= 0:
                return
            to_evict: list[Blob] = []
            for reference, encoded in self._memory.items():
                if reference not in self._persisted:
                    continue
                to_evict.append(reference)
                excess -= len(encoded)
                if excess <= 0:
                    break
            for reference in to_evict:
                self._memory.pop(reference, None)
                self._persisted.discard(reference)

    def _mark_persisted(self, references: Any) -> None:
        if self.root is None:
            return
        with self._lock:
            for reference in references:
                if reference in self._memory:
                    self._persisted.add(reference)
        self._evict_memory_if_needed()

    def release(self, references: Any) -> int:
        """Drop entries from an in-memory cache without touching durable bytes."""
        released = 0
        with self._lock:
            for reference in references:
                if not isinstance(reference, Blob):
                    raise TypeError("references must contain Blob values")
                if reference in self._memory:
                    self._memory.pop(reference, None)
                    self._persisted.discard(reference)
                    released += 1
        return released

    @property
    def reuse_durable_closures(self) -> bool:
        return self._reuse_durable_closures

    @reuse_durable_closures.setter
    def reuse_durable_closures(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("reuse_durable_closures must be bool")
        if enabled != getattr(self, "_reuse_durable_closures", None):
            self._clear_durable_proofs()
        self._reuse_durable_closures = enabled

    def _clear_durable_proofs(self) -> None:
        self._durable_members.clear()
        self._durable_directories.clear()
        self._checkpoint_members.clear()
        self._checkpoint_scope = None
        self._durable_scope = None

    def register(self, codec: Codec[Any]) -> Codec[Any]:
        identity = getattr(codec, "identity", None)
        if not isinstance(identity, str) or not identity:
            raise TypeError("codec must expose a non-empty string identity")
        for method in ("encode", "decode", "references"):
            if not callable(getattr(codec, method, None)):
                raise TypeError(f"codec must provide {method}()")
        existing = self._codecs.get(identity)
        if existing is not None and existing is not codec:
            existing_key = _codec_compatibility(existing)
            new_key = _codec_compatibility(codec)
            if existing_key != new_key:
                raise ValueError(
                    f"codec identity {identity!r} is already registered with "
                    "an incompatible implementation"
                )
        self._codecs.setdefault(identity, codec)
        return codec

    @profiled("datastore.put")
    def put(self, value: Any, codec: Codec[Any]) -> Blob:
        if self._codecs.get(getattr(codec, "identity", None)) is not codec:
            self.register(codec)
        if self.root is not None and getattr(codec, "persistent", True) is False:
            raise ValueError("Process-local resources cannot enter a durable DataStore")
        if type(codec) is DataclassCodec:
            # ``_encode_with_references`` is only an encoder optimization; its
            # child list is not proof that the bytes decode. Validation happens
            # on first persist via ``_children_for_verified_bytes``.
            encoded = codec.encode(value)
        else:
            encoded = codec.encode(value)
            if not isinstance(encoded, bytes):
                raise TypeError("codec.encode() must return bytes")
            references = codec.references(value)
            if not isinstance(references, tuple) or any(
                not isinstance(reference, Blob) for reference in references
            ):
                raise TypeError("codec.references() must return tuple[Blob, ...]")
        reference = Blob(
            identity=Key(hashlib.sha256(encoded).hexdigest()),
            codec=codec.identity,
        )
        with self._lock:
            existing = self._memory.get(reference)
            if existing is not None:
                if existing != encoded:
                    raise ValueError("codec produced different bytes for the same digest")
            else:
                self._memory[reference] = encoded
            if self.root is not None:
                self._memory.move_to_end(reference)
                self._evict_memory_if_needed()
        return reference

    def _children_for_verified_bytes(
        self, reference: Blob, codec: Codec[Any], encoded: bytes
    ) -> tuple[Blob, ...]:
        """Decode verified bytes and return the child closure they contain.

        The cache used here only ever holds children obtained from a successful
        ``decode``. Bytes produced by ``put`` are not trusted until the first
        persist decodes them, so a codec whose encoder emits a value its own
        decoder rejects cannot commit an unreadable checkpoint.
        """
        # Only exact built-in codecs have a byte-to-closure mapping that cannot
        # change between calls. A custom codec's ``references`` behavior may be
        # mutable, so it is re-decoded on every persist.
        cacheable = type(codec) in (DataclassCodec, JSONCodec, ArrayCodec)
        compatibility = _codec_compatibility(codec)
        if cacheable:
            with self._lock:
                cached = self._put_children.get(reference)
                if (
                    cached is not None
                    and cached[0] is codec
                    and cached[1] == compatibility
                ):
                    self._put_children.move_to_end(reference)
                    return cached[2]
        if type(codec) is DataclassCodec:
            children = codec._decode_references(encoded)
        elif type(codec) in (JSONCodec, ArrayCodec):
            codec.decode(encoded)
            children = ()
        else:
            value = codec.decode(encoded)
            children = _persistence_references(codec, value)
            if not isinstance(children, tuple) or any(
                not isinstance(item, Blob) for item in children
            ):
                raise TypeError("codec.references() must return tuple[Blob, ...]")
        if cacheable:
            with self._lock:
                self._put_children[reference] = (codec, compatibility, children)
                self._put_children.move_to_end(reference)
                while len(self._put_children) > self._PROOF_LIMIT:
                    self._put_children.popitem(last=False)
        return children

    @profiled("datastore.get")
    def get(
        self,
        reference: Blob,
        codec: Codec[T] | None = None,
    ) -> T:
        if not isinstance(reference, Blob):
            raise TypeError("reference must be a Blob")
        if codec is not None:
            self.register(codec)
            if codec.identity != reference.codec:
                raise ValueError(
                    f"reference codec {reference.codec!r} does not match "
                    f"supplied codec {codec.identity!r}"
                )
        registered = self._codecs.get(reference.codec)
        if registered is None:
            raise KeyError(f"unknown codec {reference.codec!r}")
        if codec is not None and registered is not codec:
            if _codec_compatibility(registered) != _codec_compatibility(codec):
                raise ValueError("registered codec is incompatible with supplied codec")

        encoded = self._load_bytes(reference)
        digest = hashlib.sha256(encoded).hexdigest()
        if digest != reference.identity.digest:
            raise ValueError(
                f"content digest mismatch for {reference.codec}:"
                f"{reference.identity.digest}"
            )
        value = registered.decode(encoded)
        if type(registered) not in (DataclassCodec, JSONCodec, ArrayCodec):
            references = registered.references(value)
            if not isinstance(references, tuple) or any(
                not isinstance(item, Blob) for item in references
            ):
                raise TypeError("codec.references() must return tuple[Blob, ...]")
        return value

    def import_references(
        self, source: DataStore, references: tuple[Blob, ...],
    ) -> tuple[Blob, ...]:
        """Stage an exact referenced closure from an explicit source store.

        Only registered codec references are followed. Shared objects keep
        their identities and original bytes, including historical encodings.
        All source objects are validated before destination objects are staged.
        Persistence remains explicit through persist or Runtime.save. Importing
        does not transfer source ownership or resolve a native request/attempt.
        """
        if not isinstance(source, DataStore):
            raise TypeError("source must be a design DataStore")
        if not isinstance(references, tuple) or any(
            not isinstance(reference, Blob) for reference in references
        ):
            raise TypeError("references must be tuple[Blob, ...]")

        pending = deque(references)
        staged: dict[Blob, tuple[Codec[Any], bytes]] = {}
        while pending:
            reference = pending.popleft()
            if reference in staged:
                continue
            codec = source._codecs.get(reference.codec)
            if codec is None:
                raise KeyError(f"cannot import unknown source codec {reference.codec!r}")
            if self.root is not None and getattr(codec, "persistent", True) is False:
                raise ValueError("Process-local resources cannot enter a durable DataStore")
            encoded = source._load_bytes(reference)
            if hashlib.sha256(encoded).hexdigest() != reference.identity.digest:
                raise ValueError(
                    f"content digest mismatch for imported {reference.codec}:{reference.identity.digest}"
                )
            value = codec.decode(encoded)
            children = codec.references(value)
            if not isinstance(children, tuple) or any(
                not isinstance(child, Blob) for child in children
            ):
                raise TypeError("codec.references() must return tuple[Blob, ...]")
            staged[reference] = (codec, encoded)
            pending.extend(children)

        with self._lock:
            for reference, (codec, encoded) in staged.items():
                self.register(codec)
                existing = self._memory.get(reference)
                if existing is not None and existing != encoded:
                    raise ValueError("import conflicts with destination bytes for the same reference")
            self._memory.update(
                {reference: encoded for reference, (_, encoded) in staged.items()}
            )
            if self.root is not None:
                for reference in staged:
                    self._memory.move_to_end(reference)
                self._evict_memory_if_needed()
        return references

    def collect_closure(self, references: tuple[Blob, ...]) -> set[Blob]:
        """Validate and discover all live codec dependencies without writing."""
        if not isinstance(references, tuple) or any(
            not isinstance(reference, Blob) for reference in references
        ):
            raise TypeError("references must be tuple[Blob, ...]")
        pending = deque(references)
        closure: set[Blob] = set()
        while pending:
            reference = pending.popleft()
            if reference in closure:
                continue
            codec = self._codecs.get(reference.codec)
            if codec is None:
                raise KeyError(f"cannot collect unknown codec {reference.codec!r}")
            value = self.get(reference)
            children = codec.references(value)
            if not isinstance(children, tuple) or any(
                not isinstance(child, Blob) for child in children
            ):
                raise TypeError("codec.references() must return tuple[Blob, ...]")
            closure.add(reference)
            pending.extend(children)
        return closure

    def _validate_compaction_target(self) -> None:
        checkpoint_blobs.validate_not_symlink(self.root, self._checkpoint_db)

    def compact(self, keep_references: tuple[Blob, ...]) -> dict[str, int]:
        """Remove objects outside the complete live closure.

        Discover and validate dependencies before deleting anything. Directory
        traversal follows only canonical object names and never symlinks or
        decoded codec paths. Durable closure proofs expire after collection.
        """
        self._validate_compaction_target()
        closure = self.collect_closure(tuple(keep_references))
        return self._compact_closure(closure)

    def _compact_closure(self, closure: set[Blob]) -> dict[str, int]:
        self._validate_compaction_target()
        if self.root is None:
            with self._lock:
                before = sum(len(value) for value in self._memory.values())
                removed = len(self._memory.keys() - closure)
                stats = {
                    "kept": len(closure), "removed": removed,
                    "bytes_before": before,
                    "bytes_after": sum(len(value) for reference, value in self._memory.items()
                                       if reference in closure),
                }
        elif self._checkpoint_db is not None:
            stats = checkpoint_blobs.prune(self._checkpoint_db, closure)
        else:
            objects: list[tuple[Path, Blob, int]] = []
            directories: list[Path] = []
            if self.root.is_symlink():
                raise ValueError("cannot compact a symlink object root")
            if self.root.exists():
                for codec_dir in self.root.iterdir():
                    if not stat.S_ISDIR(codec_dir.lstat().st_mode):
                        continue
                    try:
                        codec = unquote(codec_dir.name, errors="strict")
                    except UnicodeDecodeError:
                        continue
                    if not codec or quote(codec, safe="") != codec_dir.name:
                        continue
                    directories.append(codec_dir)
                    for prefix_dir in codec_dir.iterdir():
                        if (len(prefix_dir.name) != 2
                                or any(c not in "0123456789abcdef" for c in prefix_dir.name)
                                or not stat.S_ISDIR(prefix_dir.lstat().st_mode)):
                            continue
                        directories.append(prefix_dir)
                        for path in prefix_dir.iterdir():
                            digest = path.name
                            status = path.lstat()
                            if (len(digest) == 64 and digest.startswith(prefix_dir.name)
                                    and all(c in "0123456789abcdef" for c in digest)
                                    and stat.S_ISREG(status.st_mode)):
                                objects.append((path, Blob(Key(digest), codec), status.st_size))
            removed = 0
            for path, reference, _ in objects:
                if reference not in closure:
                    path.unlink()
                    removed += 1
            for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
                if not any(directory.iterdir()):
                    directory.rmdir()
            stats = {
                "kept": len(objects) - removed, "removed": removed,
                "bytes_before": sum(size for _, _, size in objects),
                "bytes_after": sum(path.stat().st_size for path, reference, _ in objects
                                   if reference in closure),
            }
        self._clear_durable_proofs()
        with self._lock:
            for reference in tuple(self._memory.keys() - closure):
                del self._memory[reference]
                self._persisted.discard(reference)
        return stats

    @profiled("datastore.persist")
    def persist(self, references: tuple[Blob, ...]) -> None:
        """Validate and durably write the complete referenced-closure."""

        if self.root is None:
            raise RuntimeError("memory-only DataStore cannot persist")
        if not isinstance(references, tuple) or any(
            not isinstance(reference, Blob) for reference in references
        ):
            raise TypeError("references must be tuple[Blob, ...]")
        if not references:
            return
        with checkpoint_blobs.publish_layout(self.root, packed=self._checkpoint_db is not None):
            self._persist_references(references)

    def _persist_references(self, references: tuple[Blob, ...]) -> None:
        if self.reuse_durable_closures:
            if self._checkpoint_db is None:
                self._persist_reusing(references)
            else:
                with self._checkpoint_proof_lock:
                    self._persist_checkpoint_reusing(references)
            return

        queue = list(references)
        seen: set[Blob] = set()
        encoded_by_reference: dict[Blob, bytes] = {}
        while queue:
            reference = queue.pop(0)
            if reference in seen:
                continue
            seen.add(reference)
            codec = self._codecs.get(reference.codec)
            if codec is None:
                raise KeyError(
                    f"cannot persist unknown codec {reference.codec!r}"
                )
            if getattr(codec, "persistent", True) is False:
                raise ValueError("Process-local resources cannot be persisted, including through another value")
            encoded = self._load_bytes(reference)
            digest = hashlib.sha256(encoded).hexdigest()
            if digest != reference.identity.digest:
                raise ValueError(
                    f"content digest mismatch for {reference.codec}:"
                    f"{reference.identity.digest}"
                )
            child_references = self._children_for_verified_bytes(
                reference, codec, encoded
            )
            encoded_by_reference[reference] = encoded
            queue.extend(child_references)

        if self._checkpoint_db is not None:
            checkpoint_blobs.persist(self._checkpoint_db, encoded_by_reference)
            self._mark_persisted(encoded_by_reference)
            return
        for reference, encoded in encoded_by_reference.items():
            self._write_reference(reference, encoded)
        # A journal may only reference names whose directory entries are also
        # durable. fsync(file) alone does not make a subsequent rename durable.
        directories = set()
        for reference in encoded_by_reference:
            directory = self._path_for(reference).parent
            while directory != self.root.parent:
                directories.add(directory)
                directory = directory.parent
        directories.add(self.root.parent)
        for directory in sorted(directories, key=lambda p: len(p.parts), reverse=True):
            descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        self._mark_persisted(encoded_by_reference)

    def _persist_checkpoint_reusing(self, references: tuple[Blob, ...]) -> None:
        scope = (os.getpid(), self._checkpoint_db.absolute())
        if scope != self._checkpoint_scope:
            self._checkpoint_members.clear()
            self._checkpoint_scope = scope
        queue = deque(references)
        seen: set[Blob] = set()
        pending: dict[Blob, tuple[bytes, Codec[Any], Any, tuple[Blob, ...]]] = {}
        unconfirmed: list[Blob] = []
        checked = served = unsupported = 0

        while queue or unconfirmed:
            if not queue:
                # Another owner can prune objects without replacing the database.
                # Compaction retains complete closures, so a surviving immutable
                # root still proves its subtree. Revisit only missing roots.
                committed = checkpoint_blobs.existing(self._checkpoint_db, unconfirmed)
                served += len(committed)
                for reference in unconfirmed:
                    if reference not in committed:
                        del self._checkpoint_members[reference]
                        seen.remove(reference)
                        queue.append(reference)
                unconfirmed.clear()
                continue
            reference = queue.popleft()
            if reference in seen:
                continue
            seen.add(reference)
            codec = self._codecs.get(reference.codec)
            if codec is None:
                self._checkpoint_members.pop(reference, None)
                raise KeyError(f"cannot persist unknown codec {reference.codec!r}")
            if getattr(codec, "persistent", True) is False:
                self._checkpoint_members.pop(reference, None)
                raise ValueError(
                    "Process-local resources cannot be persisted, including through another value"
                )
            reusable = _immutable_checkpoint_codec(codec)
            if not reusable:
                unsupported += 1
                self._checkpoint_members.pop(reference, None)
            compatibility = _codec_compatibility(codec) if reusable else None
            proof = self._checkpoint_members.get(reference)
            if proof is not None:
                checked += 1
                if codec is proof.codec and compatibility == proof.compatibility:
                    unconfirmed.append(reference)
                    self._checkpoint_members.move_to_end(reference)
                    if not proof.complete_closure:
                        queue.extend(proof.children)
                    continue
                self._checkpoint_members.pop(reference, None)

            encoded = self._load_bytes(reference)
            if hashlib.sha256(encoded).hexdigest() != reference.identity.digest:
                raise ValueError(
                    f"content digest mismatch for {reference.codec}:"
                    f"{reference.identity.digest}"
                )
            children = self._children_for_verified_bytes(reference, codec, encoded)
            pending[reference] = (encoded, codec, deepcopy(compatibility), children)
            queue.extend(children)

        existing = checkpoint_blobs.existing(self._checkpoint_db, tuple(pending))
        written = {
            reference: encoded
            for reference, (encoded, _, _, _) in pending.items()
            if reference not in existing
        }
        checkpoint_blobs.persist(self._checkpoint_db, written)
        self._mark_persisted(seen)

        # Publish proof only after the packed transaction and parent-directory
        # barrier succeed. Custom codecs remain fully revalidated every time.
        # Do not seal a path containing a custom codec: its references may
        # change even when its encoded bytes do not. Propagate this boundary
        # upwards; immutable built-in subgraphs can be skipped as a whole.
        parents = {}
        unsealed = set()
        for reference in seen:
            if reference in pending:
                _, codec, _, children = pending[reference]
                if not _immutable_checkpoint_codec(codec):
                    unsealed.add(reference)
            else:
                proof = self._checkpoint_members[reference]
                if proof.complete_closure:
                    continue
                children = proof.children
            for child in children:
                parents.setdefault(child, []).append(reference)
        boundary = list(unsealed)
        while boundary:
            for parent in parents.get(boundary.pop(), ()):
                if parent not in unsealed:
                    unsealed.add(parent)
                    boundary.append(parent)
        for reference, (_, codec, compatibility, children) in pending.items():
            if not _immutable_checkpoint_codec(codec):
                continue
            self._checkpoint_members[reference] = _CheckpointMember(
                reference not in unsealed, codec, compatibility, children,
            )
            self._checkpoint_members.move_to_end(reference)
        while len(self._checkpoint_members) > self._PROOF_LIMIT:
            self._checkpoint_members.popitem(last=False)
        event(
            "datastore.persist.reuse", layout="sqlite", checked=checked,
            served=served, miss=len(pending), existing=len(existing),
            written=len(written), unsupported=unsupported, members=len(seen),
        )

    def _persist_reusing(self, references: tuple[Blob, ...]) -> None:
        # Forks, root changes and cwd changes for relative roots start cold.
        scope = (os.getpid(), self.root.absolute())
        if scope != self._durable_scope:
            self._clear_durable_proofs()
            self._durable_scope = scope
        queue = deque(references)
        seen: set[Blob] = set()
        pending: dict[Blob, tuple[bytes, Codec[Any], Any, tuple[Blob, ...]]] = {}
        members: dict[Blob, _DurableMember] = {}
        directory_status: dict[Path, os.stat_result] = {}
        checked = served = unsupported = 0

        def directory_stat(path: Path) -> os.stat_result:
            if path not in directory_status:
                directory_status[path] = path.lstat()
            return directory_status[path]

        while queue:
            reference = queue.popleft()
            if reference in seen:
                continue
            seen.add(reference)
            codec = self._codecs.get(reference.codec)
            if codec is None:
                self._durable_members.pop(reference, None)
                raise KeyError(f"cannot persist unknown codec {reference.codec!r}")
            if getattr(codec, "persistent", True) is False:
                self._durable_members.pop(reference, None)
                raise ValueError("Process-local resources cannot be persisted, including through another value")
            # A custom codec's compatibility key need not describe mutable
            # decode/references behavior. Only these exact built-ins have the
            # known byte-to-closure contract; subclasses must also revalidate.
            reusable = type(codec) in (JSONCodec, ArrayCodec, DataclassCodec)
            if not reusable:
                unsupported += 1
                self._durable_members.pop(reference, None)
            compatibility = _codec_compatibility(codec) if reusable else None
            proof = self._durable_members.get(reference)
            if proof is not None:
                checked += 1
                with self._lock:
                    memory = self._memory.get(reference)
                valid = (
                    codec is proof.codec and compatibility == proof.compatibility
                    and (memory is None or (
                        isinstance(memory, bytes)
                        and len(memory) == proof.encoded_size
                        and hashlib.sha256(memory).hexdigest() == proof.encoded_digest
                    ))
                )
                if valid:
                    try:
                        valid = (
                            _file_identity(self._path_for(reference).lstat())
                            == proof.file_identity
                            and all(
                                (directory_stat(path).st_dev, directory_stat(path).st_ino)
                                == identity for path, identity in proof.directories
                            )
                        )
                    except FileNotFoundError:
                        valid = False
                if valid:
                    served += 1
                    self._durable_members.move_to_end(reference)
                    members[reference] = proof
                    queue.extend(proof.children)
                    continue
                self._durable_members.pop(reference, None)

            # A proof is not a fallback source of bytes: the strict path still
            # decides whether a missing file can be restored from live memory.
            encoded = self._load_bytes(reference)
            if hashlib.sha256(encoded).hexdigest() != reference.identity.digest:
                raise ValueError(
                    f"content digest mismatch for {reference.codec}:"
                    f"{reference.identity.digest}"
                )
            children = self._children_for_verified_bytes(reference, codec, encoded)
            pending[reference] = (encoded, codec, deepcopy(compatibility), children)
            queue.extend(children)

        # Finish validating the whole closure before changing any files.
        identities = {}
        for reference, (encoded, codec, _, _) in pending.items():
            identities[reference] = self._write_reference(
                reference, encoded,
                prove_durable=type(codec) in (JSONCodec, ArrayCodec, DataclassCodec),
            )
        if pending:
            # New directory entries can change ancestor timestamps. Never seal
            # a directory proof using a pre-write stat snapshot.
            directory_status.clear()
        directories = {scope[1].parent}
        for reference in seen:
            if reference in members:
                directories.update(path for path, _ in members[reference].directories)
                continue
            paths = []
            directory = self._path_for(reference).absolute().parent
            while directory != scope[1].parent:
                paths.append(directory)
                directory = directory.parent
            paths.append(directory)
            directories.update(paths)
            encoded, codec, compatibility, children = pending[reference]
            identity = identities[reference]
            if identity is not None:
                members[reference] = _DurableMember(
                    len(encoded), reference.identity.digest, codec, compatibility, children, identity,
                    tuple((path, (directory_stat(path).st_dev, directory_stat(path).st_ino))
                          for path in paths),
                )

        synced = {}
        for directory in sorted(directories, key=lambda p: len(p.parts), reverse=True):
            identity = _file_identity(directory_stat(directory))
            if self._durable_directories.get(directory) == identity:
                self._durable_directories.move_to_end(directory)
                continue
            self._durable_directories.pop(directory, None)
            descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                before = _file_identity(os.fstat(descriptor))
                os.fsync(descriptor)
                after = _file_identity(os.fstat(descriptor))
                if before == after == identity == _file_identity(directory.lstat()):
                    synced[directory] = identity
            finally:
                os.close(descriptor)

        # No proof is published until the complete file/directory barrier has
        # succeeded. Eviction only costs work; it never changes stored data.
        for reference, proof in members.items():
            if not all(
                path in synced or path in self._durable_directories
                for path, _ in proof.directories
            ):
                # Symlinks and concurrent namespace changes cannot acquire a
                # directory proof from fsync of a different underlying inode.
                self._durable_members.pop(reference, None)
                continue
            self._durable_members[reference] = proof
            self._durable_members.move_to_end(reference)
        self._durable_directories.update(synced)
        for cache in (self._durable_members, self._durable_directories):
            while len(cache) > self._PROOF_LIMIT:
                cache.popitem(last=False)
        self._mark_persisted(seen)
        event("datastore.persist.reuse", checked=checked, served=served,
              miss=len(pending), unsupported=unsupported, members=len(seen),
              directories_synced=len(synced))

    def validate_chemical_edit(self, system, variable, old, new):
        """Validate graph edits at their owner against the represented maps.

        Atom insertion/deletion or connectivity changes cannot silently retain
        a System's old occurrence and attachment maps.
        """
        if old.codec != new.codec:
            raise ValueError("Chemical edits require the same graph codec owner")
        codec = self._codecs.get(old.codec)
        validator = getattr(codec, "validate_edit", None)
        if not callable(validator):
            raise ValueError("Chemical graph owner does not validate mapped edits")
        old_value, new_value = self.get(old), self.get(new)
        topology = self.get(system.topology)
        maps = tuple(self.get(o.index_map) for o in system.occurrences if o.variable == variable)
        if validator(old_value, new_value, topology=topology, occurrence_maps=maps) is not True:
            raise ValueError("Chemical graph owner refused the represented edit")

    def validate_chemical_reference(
        self,
        reference: Blob,
        fixed_atoms: tuple[str, ...],
    ) -> Any:
        """Delegate canonical fixed-atom validation to the graph codec owner.

        The owner method must include incident bonds, bond orders, stereo,
        charge, attachments, and any changed cross-boundary bond data in the
        returned canonical records.
        """

        if not isinstance(reference, Blob):
            raise TypeError("chemical graph reference must be a Blob")
        codec = self._codecs.get(reference.codec)
        if codec is None:
            raise KeyError(f"unknown chemical graph codec {reference.codec!r}")
        validator = getattr(codec, "fixed_atom_records", None)
        if not callable(validator):
            raise ValueError(
                f"codec {reference.codec!r} does not provide canonical "
                "chemical fixed_atom_records() validation"
            )
        value = self.get(reference, codec)
        return validator(value, tuple(fixed_atoms))

    def _load_bytes(self, reference: Blob) -> bytes:
        with self._lock:
            encoded = self._memory.get(reference)
            if encoded is not None:
                if self.root is not None:
                    self._memory.move_to_end(reference)
                return encoded
        if self.root is None:
            raise BlobUnavailable(reference)
        # Read disk outside the memory-cache lock; a concurrent reader may
        # insert the same bytes first, which is harmless.
        if self._checkpoint_db is not None:
            encoded = checkpoint_blobs.load(self._checkpoint_db.absolute(), reference)
            if encoded is None:
                raise BlobUnavailable(reference)
        else:
            path = self._path_for(reference)
            if not path.is_file():
                raise BlobUnavailable(reference, path)
            encoded = path.read_bytes()
        if (
            (
                self._memory_budget_bytes is None
                or len(encoded) <= self._memory_budget_bytes
            )
            and hashlib.sha256(encoded).hexdigest() == reference.identity.digest
        ):
            with self._lock:
                self._memory[reference] = encoded
                self._memory.move_to_end(reference)
                self._persisted.add(reference)
                self._evict_memory_if_needed()
        return encoded

    def _path_for(self, reference: Blob) -> Path:
        if self.root is None:
            raise RuntimeError("memory-only DataStore has no paths")
        codec_dir = quote(reference.codec, safe="")
        digest = reference.identity.digest
        return self.root / codec_dir / digest[:2] / digest

    def _write_reference(
        self, reference: Blob, encoded: bytes, *, prove_durable: bool = False,
    ) -> tuple[int, ...] | None:
        target = self._path_for(reference)
        try:
            with target.open("rb") as handle:
                before = _file_identity(os.fstat(handle.fileno())) if prove_durable else None
                existing = handle.read()
                if existing != encoded:
                    raise ValueError(
                        f"durable content differs at {reference.codec}:"
                        f"{reference.identity.digest}"
                    )
                if prove_durable:
                    # Existing bytes are not evidence of a prior file fsync.
                    os.fsync(handle.fileno())
                    after = _file_identity(os.fstat(handle.fileno()))
                    if before == after == _file_identity(target.lstat()):
                        return after
                return None
        except FileNotFoundError:
            # Only a missing target needs directory creation. Existing closure
            # members still have their actual bytes checked on every persist.
            target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=target.parent,
        )
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
                before = os.fstat(handle.fileno()) if prove_durable else None
                os.replace(temporary_name, target)
                if prove_durable:
                    after = os.fstat(handle.fileno())
                    # Rename may change ctime, but not the synced contents.
                    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) == (
                        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns,
                    ) and _file_identity(after) == _file_identity(target.lstat()):
                        return _file_identity(after)
        finally:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass


def _persistence_references(codec: Codec[Any], value: Any) -> tuple[Blob, ...]:
    """References a checkpoint persist must walk for this decoded value.

    A codec may expose ``persistence_references`` when its producer already
    persists a heavy referenced artifact separately (for example a history
    node whose ancestors were written by earlier steps). Import closure
    expansion always uses ``references()`` so copies still include them.
    """
    method = getattr(codec, "persistence_references", None)
    return codec.references(value) if method is None else method(value)


def _codec_compatibility(codec: Codec[Any]) -> Any:
    compatibility = getattr(codec, "compatibility_key", None)
    if callable(compatibility):
        return compatibility()
    return (type(codec).__module__, type(codec).__qualname__, codec.identity)


design_codec = DataclassCodec(object, "astrolabe.design/v1")


__all__ = [
    "ArrayCodec",
    "Codec",
    "DataStore",
    "DataclassCodec",
    "JSONCodec",
    "design_codec",
]
