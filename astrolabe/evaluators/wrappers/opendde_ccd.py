"""Process-local text CCD index for the pinned native OpenDDE/Biotite reader.

Only the block directory is replaced: Biotite's CIFFile still deserializes and
caches the original block text. There is no serialized chemistry database.
"""
from __future__ import annotations

import codecs
from collections.abc import MutableMapping
from functools import lru_cache
import os
from pathlib import Path
import re
import sys
import time


# Biotite 1.6.0 CIFFile.deserialize uses str.splitlines() and recognizes
# only line-initial, case-sensitive 'data_'. Include its UTF-8 line endings.
_LINE_END = re.compile(rb"[\n\r\v\f\x1c-\x1e]|\xc2\x85|\xe2\x80[\xa8\xa9]")
_LINE_ENDINGS = (b"\n", b"\r", b"\v", b"\f", b"\x1c", b"\x1d", b"\x1e",
                 b"\xc2\x85", b"\xe2\x80\xa8", b"\xe2\x80\xa9")


def _identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


# No persistent data or parsed chemistry is added. Refuse an unexpectedly
# large auxiliary directory rather than silently dropping a component.
_INDEX_LIMIT = 128 << 20
_CHUNK = 4 << 20


def _header(data, pos, handle, absolute, encoding):
    end = _LINE_END.search(data, pos)
    if end is not None:
        return data[pos:end.start()].decode(encoding)
    # Rare header straddling a read boundary (including a split UTF-8 line
    # ending). pread does not disturb the main sequential scan.
    name = bytearray(data[pos:])
    while True:
        if len(name) > _INDEX_LIMIT // 4:
            raise ValueError("OpenDDE CCD block name exceeds the index budget")
        tail = os.pread(handle.fileno(), 8192, absolute + len(name))
        if not tail:
            return name.decode(encoding)
        scan_start = max(0, len(name) - 2)
        name.extend(tail)
        end = _LINE_END.search(name, scan_start)
        if end is not None:
            return name[:end.start()].decode(encoding)


def _headers(handle, encoding):
    # Match stock str.splitlines() without splitting millions of data rows.
    # Keep 3 bytes of preceding delimiter + up to 4 bytes of partial "data_".
    decoder = codecs.getincrementaldecoder(encoding)()
    tail = b""
    consumed = 0
    while raw := handle.read(_CHUNK):
        decoder.decode(raw)  # Stock rejects invalid text even in unused blocks.
        window = tail + raw
        origin = consumed - len(tail)
        for match in re.finditer(b"data_", window):
            start, stop = match.span()
            if stop <= len(tail):
                continue
            if origin + start and not window[max(0, start - 3):start].endswith(_LINE_ENDINGS):
                continue
            yield origin + start, _header(window, stop, handle, origin + stop, encoding)
        consumed += len(raw)
        tail = window[-7:]
    decoder.decode(b"", final=True)


class _BlockDirectory(MutableMapping):
    """Mapping accepted by CIFFile: an offset pair becomes text on first use."""

    def __init__(self, path):
        self.path = Path(path)
        self.entries = {}
        with self.path.open("rb") as handle:
            self.version = _identity(os.fstat(handle.fileno()))
            with self.path.open("r") as text_file:
                encoding = codecs.lookup(text_file.encoding).name
            if encoding not in ("utf-8", "ascii"):
                raise ValueError(f"Indexed OpenDDE CCD requires UTF-8 or ASCII, got {encoding}")
            self.encoding = encoding
            retained = 0
            previous = None
            for start, key in _headers(handle, encoding):
                if previous is not None:
                    retained += self._record(previous, previous_start, start)
                previous, previous_start = key, start
                if retained + sys.getsizeof(self.entries) > _INDEX_LIMIT:
                    raise ValueError("OpenDDE CCD directory exceeds its 128 MiB index budget")
            if previous is not None:
                retained += self._record(previous, previous_start, self.version[2])
            self.index_bytes = retained + sys.getsizeof(self.entries)
            if self.index_bytes > _INDEX_LIMIT:
                raise ValueError("OpenDDE CCD directory exceeds its 128 MiB index budget")
            self.check_version(os.fstat(handle.fileno()))

    def _record(self, key, start, end):
        # The native dict keeps the last duplicate, preserving insertion order.
        # Count even replaced entries conservatively against the memory limit.
        value = (start, end)
        self.entries[key] = value
        return sum(map(sys.getsizeof, (key, value, start, end)))

    def check_version(self, stat):
        if _identity(stat) != self.version:
            raise RuntimeError(f"OpenDDE CCD changed during use; restart its worker: {self.path}")

    def __getitem__(self, key):
        value = self.entries[key]  # Preserve KeyError, not an empty CIFBlock.
        if not isinstance(value, tuple):
            return value
        start, end = value
        with self.path.open("rb") as handle:
            self.check_version(os.fstat(handle.fileno()))
            handle.seek(start)
            raw = handle.read(end - start)
            self.check_version(os.fstat(handle.fileno()))
        if len(raw) != end - start:
            raise OSError(f"Short CCD read for {key!r}: {self.path}")
        # Same normalization as Biotite _create_element_dict, including EOF.
        return "\n".join(raw.decode(self.encoding).splitlines()) + "\n"

    def __contains__(self, key):
        return key in self.entries

    def __setitem__(self, key, value):
        self.entries[key] = value

    def __delitem__(self, key):
        del self.entries[key]

    def __iter__(self):
        return iter(self.entries)

    def __len__(self):
        return len(self.entries)


class WorkerCCDReader:
    """Scoped to one v2 daemon; native path changes clear the indexed loader."""

    def __init__(self):
        from biotite.structure.io.pdbx import CIFFile
        from opendde.data import utils
        from opendde.data.core import ccd

        self.ccd, self.utils = ccd, utils
        self.original = ccd.biotite_load_ccd_cif
        if utils.biotite_load_ccd_cif is not self.original:
            raise RuntimeError("OpenDDE CCD loader/structure writer have different owners")
        self.paths = None

        @lru_cache(maxsize=1)
        def load():
            cif_path, _ = ccd.get_ccd_cache_paths()
            started = time.monotonic()
            directory = _BlockDirectory(cif_path)
            ccd.logger.info(
                "Indexed CCD %s version=%s components=%d index_bytes=%d seconds=%.3f",
                cif_path, directory.version, len(directory), directory.index_bytes,
                time.monotonic() - started,
            )
            return CIFFile(directory)

        self.reader = load
        ccd.biotite_load_ccd_cif = utils.biotite_load_ccd_cif = load

    def check_sources(self, expected=None):
        # Native caches include atom arrays, codes, and the RDKit pickle. A
        # changed file at the SAME path would otherwise bypass both readers.
        paths = tuple(Path(p) for p in self.ccd.get_ccd_cache_paths())
        versions = tuple(_identity(p.stat()) for p in paths)
        if self.paths is not None and paths == self.paths and versions != self.versions:
            raise RuntimeError("OpenDDE CCD assets changed at the same paths; restart the worker")
        if expected is not None and (paths, versions) != expected:
            raise RuntimeError("OpenDDE CCD selection changed during a request; restart the worker")
        self.paths, self.versions = paths, versions
        return paths, versions

    def close(self):
        self.ccd.biotite_load_ccd_cif = self.utils.biotite_load_ccd_cif = self.original
        self.reader.cache_clear()
