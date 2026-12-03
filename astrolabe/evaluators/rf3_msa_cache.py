"""Resident reuse at the RF3 native per-chain MSA loading boundary."""

from collections import OrderedDict
import locale
import os
from pathlib import Path
import stat

import numpy as np

from astrolabe.profiling import child_environment, event, flush, profiled, span


_MAX_MSA_BYTES = 64 * 1024 * 1024
_MAX_MSA_ENTRIES = 128


def _file_version(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _read_a3m(path):
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_MSA_BYTES:
            return None
        version = _file_version(info)
        with path.open("rb") as stream:
            if _file_version(os.fstat(stream.fileno())) != version:
                return None
            contents = stream.read(info.st_size + 1)
            if len(contents) != info.st_size or _file_version(os.fstat(stream.fileno())) != version:
                return None
        if _file_version(path.stat()) == version:
            return contents, version
    except OSError:
        return None


class _CachedMSARows:
    def __init__(self, transform, polymer_types):
        self.transform = transform
        self.polymer_types = polymer_types
        self.reuse_enabled = os.environ.get("ASTROLABE_PREPARATION_REUSE") != "off"
        self.entries = OrderedDict()
        self.size = 0

    @staticmethod
    def _copy_rows(rows):
        return {name: array.copy() for name, array in rows.items()}

    def _remember(self, key, rows):
        size = len(key[-1]) + sum(array.nbytes for array in rows.values())
        if size > _MAX_MSA_BYTES or key in self.entries:
            return
        while self.size + size > _MAX_MSA_BYTES or len(self.entries) >= _MAX_MSA_ENTRIES:
            _, (_, evicted_size) = self.entries.popitem(last=False)
            self.size -= evicted_size
        self.entries[key] = self._copy_rows(rows), size
        self.size += size

    def __call__(self, data):
        result = self._load_rows(data)
        # The resident owner can exit before a small profile fills its buffer.
        flush()
        return result

    def _native_forward(self, data, *, reason):
        with span("rf3.msa_rows.native_loader", reason=reason):
            return type(self.transform).forward(self.transform, data)

    @profiled("rf3.msa_rows")
    def _load_rows(self, data):
        from atomworks.ml.transforms.msa import msa as native_msa

        transform = self.transform
        if not transform.use_paths_in_chain_info or transform.msa_cache_dir is not None:
            return self._native_forward(data, reason="unsupported_source")

        atoms = data["atom_array"]
        chain_info = data["chain_info"]
        polymer_chains = np.unique(atoms.chain_id[np.isin(atoms.chain_type, self.polymer_types)])
        if not self.reuse_enabled:
            result = self._native_forward(data, reason="reuse_disabled")
            self._observe(polymer_chains, {}, {}, result["polymer_msas_by_chain_id"], result)
            return result

        encoding = locale.getpreferredencoding(False)
        # The resident entries follow the actual loader and parser, including
        # their encoding tables. A replaced native parser cannot reuse old rows.
        loader = (type(transform).forward, native_msa.load_msa_data_from_path)
        sources = {}
        hits = {}
        misses = {}
        for chain_id in polymer_chains:
            info = chain_info[chain_id]
            source = info.get("msa_path")
            if not source:
                continue
            path = Path(source)
            if path.suffix != ".a3m":
                continue
            if path not in sources:
                sources[path] = _read_a3m(path)
            snapshot = sources[path]
            if snapshot is None:
                continue
            contents, version = snapshot
            key = (
                loader,
                info["chain_type"],
                info["processed_entity_canonical_sequence"],
                info["processed_entity_non_canonical_sequence"],
                transform.max_msa_sequences,
                encoding,
                contents,
            )
            if key in self.entries:
                self.entries.move_to_end(key)
                hits[chain_id] = self._copy_rows(self.entries[key][0])
            else:
                misses[chain_id] = path, version, key

        if not hits:
            loaded = self._native_forward(data, reason="no_hits")["polymer_msas_by_chain_id"]
        elif len(hits) == len(polymer_chains):
            loaded = {}
        else:
            pending_atoms = atoms[~np.isin(atoms.chain_id, tuple(hits))]
            pending = self._native_forward({**data, "atom_array": pending_atoms}, reason="partial_hit")
            loaded = pending["polymer_msas_by_chain_id"]

        for chain_id, (path, version, key) in misses.items():
            if chain_id not in loaded:
                continue
            try:
                # A replacement or an in-place write while the native loader was
                # running must not associate its output with the earlier bytes.
                if _file_version(path.stat()) == version:
                    self._remember(key, loaded[chain_id])
            except OSError:
                continue

        # Native pairing uses the sorted polymer chain order and may mutate rows.
        # Only parsed rows cross requests. Pairing, mapping, geometry and RNG stay
        # in the original pipeline on the current request.
        data["polymer_msas_by_chain_id"] = {
            chain_id: hits[chain_id] if chain_id in hits else loaded[chain_id]
            for chain_id in polymer_chains
            if chain_id in hits or chain_id in loaded
        }
        self._observe(polymer_chains, hits, misses, loaded, data)
        return data

    def _observe(self, polymer_chains, hits, misses, loaded, data):
        if not child_environment():
            return
        event(
            "rf3.msa_rows.delivery",
            reuse_enabled=self.reuse_enabled,
            polymer_chains=list(map(str, polymer_chains)),
            cache_hits=list(map(str, hits)),
            cache_misses=list(map(str, misses)),
            native_chains=list(map(str, loaded)),
            row_shapes={
                str(chain): {name: list(array.shape) for name, array in rows.items()}
                for chain, rows in data["polymer_msas_by_chain_id"].items()
            },
        )


def reuse_rf3_msa_rows(pipeline):
    """Attach row reuse to the native loader without changing transform history."""
    for transform in getattr(pipeline, "transforms", ()):
        if type(transform).__module__ != "atomworks.ml.transforms.msa.msa":
            continue
        from atomworks.enums import ChainType
        from atomworks.ml.transforms.msa.msa import LoadPolymerMSAs

        if type(transform) is LoadPolymerMSAs and not isinstance(transform.forward, _CachedMSARows):
            transform.forward = _CachedMSARows(transform, ChainType.get_polymers())
