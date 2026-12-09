"""Cross-evaluator preparation, static-input, and same-length reuse utilities.

Provides bounded, thread-safe LRU caching, same-length sequence topology diffs,
and content-addressed static input staging (hardlink / skip-rewrite) so
structure-prediction evaluators can safely reuse invariant preparation work
across optimization steps without weakening step isolation or invalidation.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import stat
import sys
import threading
from typing import Any, TypeVar

T = TypeVar("T")

_FALSY_ENV_VALUES = frozenset({"0", "false", "no", "off", "disable", "disabled"})
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on", "enable", "enabled"})

_DEFAULT_MAX_ENTRIES = 256
_DEFAULT_MAX_BYTES = 64 * 1024 * 1024


def _parse_bool_env(raw: str | None, *, default: bool) -> bool:
    if raw is None:
        return default
    token = raw.strip().lower()
    if not token:
        return default
    if token in _FALSY_ENV_VALUES:
        return False
    if token in _TRUTHY_ENV_VALUES:
        return True
    return default


def preparation_reuse_enabled(
    env_var: str | None = None,
    *,
    default: bool = True,
) -> bool:
    """Return whether preparation reuse is enabled for the active process.

    ``ASTROLABE_PREPARATION_REUSE`` acts as the global kill-switch across all
    evaluators (``"0"``, ``"off"``, ``"false"``, ``"no"`` disable reuse).
    When an evaluator-specific ``env_var`` is also supplied (for example
    ``ASTROLABE_RF3_CONFORMER_CACHE``), it can independently disable or enable
    that feature as long as the global switch is not turned off.
    """
    if not _parse_bool_env(os.environ.get("ASTROLABE_PREPARATION_REUSE"), default=True):
        return False
    if env_var:
        return _parse_bool_env(os.environ.get(env_var), default=default)
    return default


def estimate_size_bytes(value: Any, *, _depth: int = 0, _seen: set[int] | None = None) -> int:
    """Best-effort memory footprint estimate for bounded cache accounting."""
    if value is None:
        return 16
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    if isinstance(value, str):
        return sys.getsizeof(value)
    if hasattr(value, "nbytes"):
        try:
            return int(value.nbytes)
        except (TypeError, ValueError):
            pass
    if hasattr(value, "element_size") and hasattr(value, "nelement"):
        try:
            return int(value.element_size()) * int(value.nelement())
        except Exception:
            pass
    # Biotite / AtomWorks AtomArray footprint: coord array plus per-atom annotations.
    if hasattr(value, "coord") and hasattr(value, "get_annotation_categories"):
        try:
            total = sys.getsizeof(value) + estimate_size_bytes(
                value.coord, _depth=_depth + 1, _seen=_seen
            )
            for cat in value.get_annotation_categories():
                total += estimate_size_bytes(
                    value.get_annotation(cat), _depth=_depth + 1, _seen=_seen
                )
            return total
        except Exception:
            pass
    # RDKit Mol objects do not expose nbytes; approximate from atom/conformer counts.
    if hasattr(value, "GetNumAtoms") and hasattr(value, "GetNumConformers"):
        try:
            n_atoms = int(value.GetNumAtoms())
            n_confs = max(1, int(value.GetNumConformers()))
            return 512 + n_atoms * (64 + n_confs * 24)
        except Exception:
            pass
    if _depth >= 6:
        return sys.getsizeof(value)
    obj_id = id(value)
    seen = set() if _seen is None else _seen
    if obj_id in seen:
        return 0
    if isinstance(value, Mapping):
        seen.add(obj_id)
        total = sys.getsizeof(value)
        for k, v in value.items():
            total += estimate_size_bytes(k, _depth=_depth + 1, _seen=seen)
            total += estimate_size_bytes(v, _depth=_depth + 1, _seen=seen)
        return total
    if isinstance(value, (list, tuple, set, frozenset)):
        seen.add(obj_id)
        total = sys.getsizeof(value)
        for item in value:
            total += estimate_size_bytes(item, _depth=_depth + 1, _seen=seen)
        return total
    return sys.getsizeof(value)


class PreparationCache:
    """Thread-safe bounded LRU cache with both entry-count and byte budgets."""

    def __init__(
        self,
        *,
        max_entries: int = _DEFAULT_MAX_ENTRIES,
        max_bytes: int = _DEFAULT_MAX_BYTES,
        size_fn: Callable[[Any], int] | None = None,
        copy_fn: Callable[[Any], Any] | None = None,
    ) -> None:
        if max_entries < 0:
            raise ValueError(f"max_entries must be >= 0, got {max_entries}")
        if max_bytes < 0:
            raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")
        self._max_entries = int(max_entries)
        self._max_bytes = int(max_bytes)
        self._size_fn = size_fn or estimate_size_bytes
        self._copy_fn = copy_fn
        self._lock = threading.RLock()
        self._entries: OrderedDict[Hashable, tuple[Any, int]] = OrderedDict()
        self._bytes_used = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def evictions(self) -> int:
        with self._lock:
            return self._evictions

    @property
    def bytes_used(self) -> int:
        with self._lock:
            return self._bytes_used

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __contains__(self, key: Hashable) -> bool:
        with self._lock:
            return key in self._entries

    def _clone(self, value: Any) -> Any:
        return self._copy_fn(value) if self._copy_fn is not None else value

    def get(self, key: Hashable, default: Any = None) -> Any:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return default
            self._entries.move_to_end(key)
            self._hits += 1
            return self._clone(entry[0])

    def put(
        self,
        key: Hashable,
        value: Any,
        *,
        size_bytes: int | None = None,
    ) -> bool:
        entry_bytes = max(
            0,
            int(size_bytes if size_bytes is not None else self._size_fn(value)),
        )
        with self._lock:
            if self._max_entries == 0 or self._max_bytes == 0 or entry_bytes > self._max_bytes:
                existing = self._entries.pop(key, None)
                if existing is not None:
                    self._bytes_used -= existing[1]
                return False

            existing = self._entries.pop(key, None)
            if existing is not None:
                self._bytes_used -= existing[1]

            while (
                self._entries
                and (
                    len(self._entries) >= self._max_entries
                    or self._bytes_used + entry_bytes > self._max_bytes
                )
            ):
                _, (_, evicted_bytes) = self._entries.popitem(last=False)
                self._bytes_used -= evicted_bytes
                self._evictions += 1

            self._entries[key] = (self._clone(value), entry_bytes)
            self._bytes_used += entry_bytes
            return True

    def get_or_compute(
        self,
        key: Hashable,
        compute_fn: Callable[[], T],
        *,
        size_bytes: int | None = None,
    ) -> T:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                self._hits += 1
                return self._clone(entry[0])
            self._misses += 1

        value = compute_fn()
        self.put(key, value, size_bytes=size_bytes)
        return self._clone(value)

    def invalidate(self, key: Hashable) -> bool:
        with self._lock:
            existing = self._entries.pop(key, None)
            if existing is None:
                return False
            self._bytes_used -= existing[1]
            return True

    def clear(self, *, reset_stats: bool = False) -> None:
        with self._lock:
            self._entries.clear()
            self._bytes_used = 0
            if reset_stats:
                self._hits = 0
                self._misses = 0
                self._evictions = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "max_entries": self._max_entries,
                "bytes_used": self._bytes_used,
                "max_bytes": self._max_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
            }


@dataclass(frozen=True, slots=True)
class SameLengthSequenceDiff:
    """Exact per-chain 0-based mutation diff between two same-length sequence maps."""

    chain_ids: tuple[str, ...]
    lengths: dict[str, int]
    mutated_positions: tuple[tuple[str, tuple[int, ...]], ...]

    @property
    def mutations(self) -> dict[str, tuple[int, ...]]:
        return dict(self.mutated_positions)

    @property
    def mutated_chain_ids(self) -> tuple[str, ...]:
        return tuple(chain_id for chain_id, _ in self.mutated_positions)

    @property
    def total_mutations(self) -> int:
        return sum(len(positions) for _, positions in self.mutated_positions)

    @property
    def is_identical(self) -> bool:
        return len(self.mutated_positions) == 0


def diff_same_length_sequences(
    prev_seqs: Mapping[str, str],
    curr_seqs: Mapping[str, str],
) -> SameLengthSequenceDiff | None:
    """Compare two chain-ordered sequence maps and return mutated positions.

    Returns ``None`` whenever chain IDs, chain order, or any chain's length
    changed so downstream caches invalidate strictly on topology changes.
    """
    prev_ids = tuple(str(chain_id) for chain_id in prev_seqs.keys())
    curr_ids = tuple(str(chain_id) for chain_id in curr_seqs.keys())
    if prev_ids != curr_ids:
        return None

    lengths: dict[str, int] = {}
    mutated: list[tuple[str, tuple[int, ...]]] = []
    for chain_id, prev_raw, curr_raw in zip(
        curr_ids, prev_seqs.values(), curr_seqs.values(), strict=True
    ):
        prev_seq = str(prev_raw)
        curr_seq = str(curr_raw)
        if len(prev_seq) != len(curr_seq):
            return None
        lengths[chain_id] = len(curr_seq)
        if prev_seq != curr_seq:
            positions = tuple(
                idx
                for idx, (a, b) in enumerate(zip(prev_seq, curr_seq, strict=True))
                if a != b
            )
            if positions:
                mutated.append((chain_id, positions))

    return SameLengthSequenceDiff(
        chain_ids=curr_ids,
        lengths=lengths,
        mutated_positions=tuple(mutated),
    )


def file_stat_signature(path: Path | str) -> tuple[int, int, int, int] | None:
    """Return ``(st_dev, st_ino, st_size, st_mtime_ns)`` for a regular file."""
    try:
        info = Path(path).stat()
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


class StaticFileArtifactCache:
    """Content-addressed static input staging cache for templates, conformers, and MSAs.

    Tracks SHA-256 digests and stat signatures of staged read-only input files:
    - If ``target_path`` already holds verified matching bytes, skips rewriting.
    - If an earlier step already staged identical bytes on the same filesystem
      and ``allow_hardlink=True``, creates a hardlink at ``target_path`` (preserving
      each step's exact path while avoiding redundant disk writes).
    - Falls back transparently to writing fresh bytes on cross-device link errors,
      missing source files, or when preparation reuse is disabled.
    """

    def __init__(
        self,
        *,
        max_entries: int = 512,
        env_var: str | None = None,
    ) -> None:
        self._env_var = env_var
        self._lock = threading.RLock()
        self._by_digest = PreparationCache(
            max_entries=max_entries,
            max_bytes=max(1, max_entries) * 4096,
            size_fn=lambda _: 256,
        )
        self._by_path = PreparationCache(
            max_entries=max_entries * 2,
            max_bytes=max(1, max_entries * 2) * 4096,
            size_fn=lambda _: 256,
        )
        self._skip_hits = 0
        self._hardlink_hits = 0
        self._writes = 0

    @property
    def hits(self) -> int:
        with self._lock:
            return self._skip_hits + self._hardlink_hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._writes

    @property
    def skip_hits(self) -> int:
        with self._lock:
            return self._skip_hits

    @property
    def hardlink_hits(self) -> int:
        with self._lock:
            return self._hardlink_hits

    @property
    def writes(self) -> int:
        with self._lock:
            return self._writes

    @property
    def evictions(self) -> int:
        return self._by_digest.evictions

    def _is_enabled(self, enabled: bool | None) -> bool:
        if enabled is not None:
            return bool(enabled)
        return preparation_reuse_enabled(self._env_var)

    def _target_matches_digest(self, target_key: str, target_path: Path, digest: str) -> bool:
        sig = file_stat_signature(target_path)
        if sig is None:
            return False
        recorded = self._by_path.get(target_key)
        if recorded is not None and recorded == (digest, sig):
            return True
        # Check disk content once if the target already exists with matching size?
        # Keep unrecorded existing files conservative: compute SHA-256 to verify.
        try:
            disk_digest = sha256_file(target_path)
        except OSError:
            return False
        if disk_digest == digest:
            self._by_path.put(target_key, (digest, sig))
            self._by_digest.put(digest, (target_path, sig))
            return True
        return False

    @staticmethod
    def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
        """Write bytes to a fresh inode via sibling temp file + atomic replace.

        Avoids in-place truncation of an existing inode, which would silently
        corrupt earlier steps' files when ``target_path`` was hardlinked.
        """
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_name(
            f".{target_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        try:
            tmp_path.write_bytes(data)
            os.replace(tmp_path, target_path)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _try_hardlink(self, source_path: Path, target_path: Path) -> bool:
        if source_path.resolve(strict=False) == target_path.resolve(strict=False):
            return True
        target_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source_path, target_path)
            return True
        except FileExistsError:
            tmp_link = target_path.with_name(
                f".{target_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
            )
            try:
                os.link(source_path, tmp_link)
                os.replace(tmp_link, target_path)
                return True
            except OSError:
                try:
                    tmp_link.unlink(missing_ok=True)
                except OSError:
                    pass
                return False
        except OSError:
            return False

    def stage_bytes(
        self,
        target_path: Path | str,
        data: bytes,
        *,
        allow_hardlink: bool = True,
        enabled: bool | None = None,
    ) -> Path:
        target = Path(target_path)
        if not self._is_enabled(enabled):
            self._atomic_write_bytes(target, data)
            with self._lock:
                self._writes += 1
            return target

        digest = sha256_bytes(data)
        target_key = str(target.resolve(strict=False))

        with self._lock:
            if self._target_matches_digest(target_key, target, digest):
                self._skip_hits += 1
                return target

            if allow_hardlink:
                staged = self._by_digest.get(digest)
                if staged is not None:
                    staged_path, staged_sig = staged
                    if file_stat_signature(staged_path) == staged_sig:
                        if self._try_hardlink(staged_path, target):
                            linked_sig = file_stat_signature(target)
                            if linked_sig is not None:
                                self._by_path.put(target_key, (digest, linked_sig))
                            self._hardlink_hits += 1
                            return target
                    else:
                        self._by_digest.invalidate(digest)

            self._atomic_write_bytes(target, data)
            written_sig = file_stat_signature(target)
            if written_sig is not None:
                self._by_path.put(target_key, (digest, written_sig))
                self._by_digest.put(digest, (target, written_sig))
            self._writes += 1
            return target

    def stage_text(
        self,
        target_path: Path | str,
        text: str,
        *,
        encoding: str = "utf-8",
        allow_hardlink: bool = True,
        enabled: bool | None = None,
    ) -> Path:
        return self.stage_bytes(
            target_path,
            text.encode(encoding),
            allow_hardlink=allow_hardlink,
            enabled=enabled,
        )

    def stage_file(
        self,
        source_path: Path | str,
        target_path: Path | str,
        *,
        allow_hardlink: bool = True,
        enabled: bool | None = None,
    ) -> Path:
        source = Path(source_path)
        target = Path(target_path)
        data = source.read_bytes()
        return self.stage_bytes(
            target,
            data,
            allow_hardlink=allow_hardlink,
            enabled=enabled,
        )

    def clear(self, *, reset_stats: bool = False) -> None:
        with self._lock:
            self._by_digest.clear(reset_stats=reset_stats)
            self._by_path.clear(reset_stats=reset_stats)
            if reset_stats:
                self._skip_hits = 0
                self._hardlink_hits = 0
                self._writes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._by_digest),
                "hits": self._skip_hits + self._hardlink_hits,
                "misses": self._writes,
                "skip_hits": self._skip_hits,
                "hardlink_hits": self._hardlink_hits,
                "writes": self._writes,
                "evictions": self._by_digest.evictions,
            }
