"""Thread-safe bounded LRU cache for read-only parsed structures and derived data."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
import copy
from dataclasses import dataclass
import gzip
import os
from pathlib import Path
import threading
from types import MappingProxyType
from typing import Any, TypeVar

import numpy as np

from astrolabe.evaluators.async_io import wait_for_path

T = TypeVar("T")

_DEFAULT_CACHE_SIZE = 64
_MAX_LOAD_ATTEMPTS = 3

# BioPython parsers temporarily install process-global warning filters while
# parsing. Serialize every parse so concurrent ``catch_warnings`` contexts
# cannot leak filters between threads.
_BIOPDB_PARSING_LOCK = threading.Lock()


def _immutable_array(value: Any) -> np.ndarray:
    """Return a read-only array backed by immutable bytes.

    Unlike ``ndarray.setflags(write=False)``, an array backed by ``bytes`` also
    rejects ``setflags(write=True)`` and therefore cannot be made writable by a
    cache consumer.
    """
    array = np.asarray(value)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _freeze_value(value: Any) -> Any:
    """Recursively make arrays and mappings read-only so cached values cannot be poisoned."""
    if isinstance(value, np.ndarray):
        return _immutable_array(value)
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze_value(item) for item in value)
    return value


@dataclass(frozen=True, slots=True)
class ReadOnlyAtom:
    """Immutable view of a BioPython Atom with a read-only coordinate array."""

    name: str
    element: str
    coord: np.ndarray

    def get_name(self) -> str:
        return self.name

    def get_coord(self) -> np.ndarray:
        return self.coord


@dataclass(frozen=True, slots=True)
class ReadOnlyResidue:
    """Immutable view of a BioPython Residue supporting read-only Bio.PDB protocols."""

    id: tuple[Any, ...]
    resname: str
    atoms: tuple[ReadOnlyAtom, ...]
    _atom_map: Mapping[str, ReadOnlyAtom]
    parent: ReadOnlyChain | None = None

    def get_resname(self) -> str:
        return self.resname

    def get_atoms(self) -> Iterator[ReadOnlyAtom]:
        return iter(self.atoms)

    def __iter__(self) -> Iterator[ReadOnlyAtom]:
        return iter(self.atoms)

    def __contains__(self, atom_name: object) -> bool:
        return atom_name in self._atom_map

    def __getitem__(self, atom_name: str) -> ReadOnlyAtom:
        return self._atom_map[atom_name]

    def __len__(self) -> int:
        return len(self.atoms)


@dataclass(frozen=True, slots=True)
class ReadOnlyChain:
    """Immutable view of a BioPython Chain supporting read-only Bio.PDB protocols."""

    id: str
    residues: tuple[ReadOnlyResidue, ...]

    def get_residues(self) -> Iterator[ReadOnlyResidue]:
        return iter(self.residues)

    def get_atoms(self) -> Iterator[ReadOnlyAtom]:
        for residue in self.residues:
            yield from residue.atoms

    def __iter__(self) -> Iterator[ReadOnlyResidue]:
        return iter(self.residues)

    def __len__(self) -> int:
        return len(self.residues)


@dataclass(frozen=True, slots=True)
class ReadOnlyModel:
    """Immutable view of a BioPython Model supporting read-only Bio.PDB protocols."""

    chains: tuple[ReadOnlyChain, ...]
    _chain_map: Mapping[str, ReadOnlyChain]

    def get_chains(self) -> Iterator[ReadOnlyChain]:
        return iter(self.chains)

    def get_residues(self) -> Iterator[ReadOnlyResidue]:
        for chain in self.chains:
            yield from chain.residues

    def get_atoms(self) -> Iterator[ReadOnlyAtom]:
        for chain in self.chains:
            yield from chain.get_atoms()

    def __iter__(self) -> Iterator[ReadOnlyChain]:
        return iter(self.chains)

    def __contains__(self, chain_id: object) -> bool:
        return chain_id in self._chain_map

    def __getitem__(self, chain_id: str) -> ReadOnlyChain:
        return self._chain_map[chain_id]

    def __len__(self) -> int:
        return len(self.chains)


def freeze_biopdb_model(model: Any) -> ReadOnlyModel:
    """Convert a BioPython Model into an immutable ReadOnlyModel."""
    ro_chains: list[ReadOnlyChain] = []
    chain_map: dict[str, ReadOnlyChain] = {}
    for chain in model:
        ro_residues: list[ReadOnlyResidue] = []
        for residue in chain.get_residues():
            ro_atoms: list[ReadOnlyAtom] = []
            atom_map: dict[str, ReadOnlyAtom] = {}
            for atom in residue.get_atoms():
                coord = _immutable_array(atom.get_coord())
                atom_name = str(atom.get_name())
                element = str(getattr(atom, "element", "") or "")
                ro_atom = ReadOnlyAtom(name=atom_name, element=element, coord=coord)
                ro_atoms.append(ro_atom)
                atom_map.setdefault(atom_name, ro_atom)
            ro_res = ReadOnlyResidue(
                id=tuple(residue.id),
                resname=str(residue.resname),
                atoms=tuple(ro_atoms),
                _atom_map=MappingProxyType(atom_map),
                parent=None,
            )
            ro_residues.append(ro_res)
        chain_id = str(chain.id)
        ro_chain = ReadOnlyChain(id=chain_id, residues=tuple(ro_residues))
        for ro_res in ro_chain.residues:
            object.__setattr__(ro_res, "parent", ro_chain)
        ro_chains.append(ro_chain)
        chain_map[chain_id] = ro_chain
    return ReadOnlyModel(
        chains=tuple(ro_chains),
        _chain_map=MappingProxyType(chain_map),
    )


def _stat_fingerprint(resolved: Path) -> tuple[int, int, int, int, int]:
    st = os.stat(resolved)
    return (
        int(st.st_dev),
        int(st.st_ino),
        int(st.st_size),
        int(st.st_mtime_ns),
        int(st.st_ctime_ns),
    )


def _resolve_stat_cache_key(
    path: str | os.PathLike[str],
    kind: str,
    extra_key: tuple[Any, ...] = (),
) -> tuple[Path, tuple[Any, ...]]:
    resolved = Path(path).expanduser().resolve(strict=True)
    fingerprint = _stat_fingerprint(resolved)
    base: tuple[Any, ...] = (str(resolved), *fingerprint, str(kind))
    if extra_key:
        return resolved, base + tuple(extra_key)
    return resolved, base


def _stat_cache_key(
    path: str | os.PathLike[str],
    kind: str,
    extra_key: tuple[Any, ...] = (),
) -> tuple[Path, tuple[Any, ...]]:
    wait_for_path(path)
    return _resolve_stat_cache_key(path, kind, extra_key=extra_key)


class StructureCache:
    """Thread-safe bounded LRU cache keyed by (resolved_path, dev, ino, size, mtime_ns, ctime_ns, kind)."""

    def __init__(self, maxsize: int = _DEFAULT_CACHE_SIZE) -> None:
        if int(maxsize) < 1:
            raise ValueError(f"maxsize must be >= 1, got {maxsize!r}")
        self._maxsize = int(maxsize)
        self._lock = threading.RLock()
        self._entries: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._inflight: dict[tuple[Any, ...], threading.Event] = {}
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "currsize": len(self._entries),
                "maxsize": self._maxsize,
            }

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0
            self._evictions = 0

    def get_or_load(
        self,
        path: str | os.PathLike[str],
        kind: str,
        loader: Callable[[Path], T],
        *,
        extra_key: tuple[Any, ...] = (),
        freeze: bool = True,
    ) -> T:
        """Return cached entry for ``(resolved_path, dev, ino, size, mtime_ns, ctime_ns, kind, *extra_key)``.

        Uses per-key singleflight coordination so concurrent threads requesting the
        same cold file/kind parse it once instead of duplicating parser work.
        """
        for _attempt in range(1, _MAX_LOAD_ATTEMPTS + 1):
            resolved, key = _stat_cache_key(path, kind, extra_key=extra_key)
            while True:
                with self._lock:
                    if key in self._entries:
                        self._hits += 1
                        self._entries.move_to_end(key)
                        return self._entries[key]
                    inflight = self._inflight.get(key)
                    if inflight is None:
                        event = threading.Event()
                        self._inflight[key] = event
                        self._misses += 1
                        break
                inflight.wait()
                # Re-stat in case the inflight loader observed a mid-parse mutation.
                resolved, key = _resolve_stat_cache_key(
                    path, kind, extra_key=extra_key
                )

            # Execute loader outside the cache lock so distinct files/kinds parse concurrently.
            try:
                value = loader(resolved)
                try:
                    _post_resolved, post_key = _resolve_stat_cache_key(
                        path, kind, extra_key=extra_key
                    )
                except OSError:
                    post_key = None
                if post_key == key:
                    if freeze:
                        value = _freeze_value(value)
                    with self._lock:
                        self._entries[key] = value
                        self._entries.move_to_end(key)
                        while len(self._entries) > self._maxsize:
                            self._entries.popitem(last=False)
                            self._evictions += 1
                    return value
            finally:
                with self._lock:
                    done_event = self._inflight.pop(key, None)
                if done_event is not None:
                    done_event.set()

        raise RuntimeError(
            f"Structure file {path} changed during parsing after "
            f"{_MAX_LOAD_ATTEMPTS} attempts; refusing to return potentially torn data."
        )


def _default_cache_size() -> int:
    raw = os.environ.get("ASTROLABE_STRUCTURE_CACHE_SIZE", "").strip()
    if not raw:
        return _DEFAULT_CACHE_SIZE
    value = int(raw)
    if value < 1:
        raise ValueError(f"ASTROLABE_STRUCTURE_CACHE_SIZE must be >= 1, got {raw!r}")
    return value


_DEFAULT_CACHE = StructureCache(maxsize=_default_cache_size())


def get_default_structure_cache() -> StructureCache:
    return _DEFAULT_CACHE


def clear_structure_cache() -> None:
    _DEFAULT_CACHE.clear()


def structure_cache_stats() -> dict[str, int]:
    return _DEFAULT_CACHE.stats()


def _determine_structure_format(path: str | os.PathLike[str]) -> tuple[str, bool]:
    """Resolve coordinate format and compression from the caller's path.

    The caller-visible name is authoritative: it is inspected before symlinks are
    resolved so a ``model.cif`` symlink is parsed as mmCIF even when its target
    has no extension (or a different one).
    """
    name = Path(path).name.lower()
    compressed = name.endswith(".gz")
    stem_name = name[:-3] if compressed else name
    if stem_name.endswith(".cif") or stem_name.endswith(".mmcif"):
        return "cif", compressed
    return "pdb", compressed


def _parse_biopdb_structure(
    resolved: Path, format_name: str, compressed: bool,
) -> Any:
    """Parse one file into a BioPython Structure retaining every MODEL."""
    from Bio.PDB import MMCIFParser, PDBParser

    parser = MMCIFParser(QUIET=True) if format_name == "cif" else PDBParser(QUIET=True)
    # ``get_structure`` temporarily mutates process-global warning filters; a
    # single parse lock prevents concurrent ``catch_warnings`` contexts from
    # leaking those filters between threads.
    with _BIOPDB_PARSING_LOCK:
        if compressed:
            with gzip.open(resolved, "rt", encoding="utf-8") as handle:
                return parser.get_structure("complex", handle)
        return parser.get_structure("complex", str(resolved))


class _BiopdbStructureBundle:
    """One cached parse shared by model-0, all-model, and mutable-copy callers.

    Freezing every MODEL is deferred until a caller requests an immutable view,
    and the resulting tuple is memoized so repeated reads return the same
    objects. The bundle itself is never exposed through the public API.
    """

    __slots__ = ("structure", "_frozen_models", "_freeze_lock")

    def __init__(self, structure: Any) -> None:
        self.structure = structure
        self._frozen_models: tuple[ReadOnlyModel, ...] | None = None
        self._freeze_lock = threading.Lock()

    def frozen_models(self) -> tuple[ReadOnlyModel, ...]:
        models = self._frozen_models
        if models is None:
            with self._freeze_lock:
                if self._frozen_models is None:
                    self._frozen_models = tuple(
                        freeze_biopdb_model(model) for model in self.structure
                    )
                models = self._frozen_models
        return models


def _load_biopdb_bundle(
    path: str | os.PathLike[str],
    cache: StructureCache,
    format_name: str,
    compressed: bool,
) -> _BiopdbStructureBundle:
    return cache.get_or_load(
        path,
        "biopdb_structure",
        lambda resolved: _BiopdbStructureBundle(
            _parse_biopdb_structure(resolved, format_name, compressed)
        ),
        extra_key=(format_name, compressed),
        freeze=False,
    )


def _readonly_model(
    path: str | os.PathLike[str],
    cache: StructureCache,
    format_name: str,
    compressed: bool,
) -> ReadOnlyModel:
    return _load_biopdb_bundle(path, cache, format_name, compressed).frozen_models()[0]


def _readonly_models(
    path: str | os.PathLike[str],
    cache: StructureCache,
    format_name: str,
    compressed: bool,
) -> tuple[ReadOnlyModel, ...]:
    return _load_biopdb_bundle(path, cache, format_name, compressed).frozen_models()


def load_readonly_model(
    path: str | os.PathLike[str],
    *,
    cache: StructureCache | None = None,
    all_models: bool = False,
) -> ReadOnlyModel | tuple[ReadOnlyModel, ...]:
    """Load immutable ReadOnlyModel(s) from a PDB/mmCIF file.

    The default returns model 0, matching BioPython's ``get_structure()[0]``
    convention. ``all_models=True`` preserves every MODEL for callers whose
    legacy behavior iterated the whole structure.
    """
    target_cache = _DEFAULT_CACHE if cache is None else cache
    format_name, compressed = _determine_structure_format(path)
    if all_models:
        return _readonly_models(path, target_cache, format_name, compressed)
    return _readonly_model(path, target_cache, format_name, compressed)


def load_readonly_models(
    path: str | os.PathLike[str],
    *,
    cache: StructureCache | None = None,
) -> tuple[ReadOnlyModel, ...]:
    """Load every MODEL in ``path`` as an immutable ReadOnlyModel tuple."""
    target_cache = _DEFAULT_CACHE if cache is None else cache
    format_name, compressed = _determine_structure_format(path)
    return _readonly_models(path, target_cache, format_name, compressed)


def load_biopdb_model_copy(
    path: str | os.PathLike[str],
    *,
    cache: StructureCache | None = None,
) -> Any:
    """Return an isolated mutable deep copy of cached model 0.

    Safe for callers that mutate coordinates in-place (e.g. ``Superimposer.apply``).
    """
    target_cache = _DEFAULT_CACHE if cache is None else cache
    format_name, compressed = _determine_structure_format(path)
    bundle = _load_biopdb_bundle(path, target_cache, format_name, compressed)
    return copy.deepcopy(bundle.structure[0])


def load_residue_structure(
    path: str | os.PathLike[str],
    *,
    cache: StructureCache | None = None,
) -> Mapping[str, Any]:
    """Load a read-only parsed residue structure (parse_pdb / parse_mmcif)."""
    from astrolabe.utils.file_parser import parse_mmcif, parse_pdb

    target_cache = _DEFAULT_CACHE if cache is None else cache
    format_name, compressed = _determine_structure_format(path)

    def _loader(resolved: Path) -> dict[str, Any]:
        text_path = str(resolved)
        if format_name == "pdb":
            return parse_pdb(text_path)
        return parse_mmcif(text_path)

    return target_cache.get_or_load(
        path,
        "residue_structure",
        _loader,
        extra_key=(format_name, compressed),
        freeze=True,
    )


def load_heavy_atom_coords(
    path: str | os.PathLike[str],
    *,
    cache: StructureCache | None = None,
) -> np.ndarray:
    """Return read-only (N, 3) float64 heavy-atom coordinates for all chains in ``path``."""
    target_cache = _DEFAULT_CACHE if cache is None else cache
    format_name, compressed = _determine_structure_format(path)

    def _loader(resolved: Path) -> np.ndarray:
        model = _readonly_model(resolved, target_cache, format_name, compressed)
        coords: list[list[float]] = []
        for chain in model:
            for residue in chain.get_residues():
                for atom in residue.get_atoms():
                    element = (atom.element or atom.name[:1]).strip().upper()
                    if element == "H":
                        continue
                    coord = atom.coord
                    coords.append([float(coord[0]), float(coord[1]), float(coord[2])])
        if not coords:
            return np.empty((0, 3), dtype=float)
        return np.asarray(coords, dtype=float)

    return target_cache.get_or_load(
        path,
        "all_heavy_atoms",
        _loader,
        extra_key=(format_name, compressed),
        freeze=True,
    )


def load_atom_table(
    path: str | os.PathLike[str],
    *,
    cache: StructureCache | None = None,
) -> Mapping[str, np.ndarray]:
    """Return read-only atom_coord / res_index / chain_name arrays for ``load_structure``.

    Every MODEL is retained because the legacy inline parser iterated the whole
    BioPython structure.
    """
    target_cache = _DEFAULT_CACHE if cache is None else cache
    format_name, compressed = _determine_structure_format(path)

    def _loader(resolved: Path) -> dict[str, np.ndarray]:
        models = _readonly_models(resolved, target_cache, format_name, compressed)
        res_index: list[int] = []
        atom_coord: list[np.ndarray] = []
        chain_name: list[str] = []
        for model in models:
            for chain in model:
                for residue in chain.get_residues():
                    for atom in residue.get_atoms():
                        res_index.append(residue.id[1])
                        atom_coord.append(atom.coord)
                        chain_name.append(chain.id)
        return {
            "atom_coord": np.array(atom_coord),
            "res_index": np.array(res_index),
            "chain_name": np.array(chain_name),
        }

    return target_cache.get_or_load(
        path,
        "atom_table",
        _loader,
        extra_key=(format_name, compressed),
        freeze=True,
    )


def get_or_compute(
    path: str | os.PathLike[str],
    kind: str,
    loader: Callable[[Path], T],
    *,
    extra_key: tuple[Any, ...] = (),
    freeze: bool = True,
    cache: StructureCache | None = None,
) -> T:
    """Cache an invariant structure-derived value (e.g., reference contacts) by stat key."""
    target_cache = _DEFAULT_CACHE if cache is None else cache
    return target_cache.get_or_load(
        path,
        kind,
        loader,
        extra_key=extra_key,
        freeze=freeze,
    )
