"""Reuse Protenix A3M parsing and encoding before native pairing."""
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from functools import wraps
import os
from threading import Lock

from astrolabe.profiling import span


_MAX_BYTES = 64 * 1024 * 1024
_MAX_ENTRIES = 128
_ACTIVE_CACHE = ContextVar("astrolabe_protenix_msa_cache", default=None)


class ProtenixMSAEncodingCache:
    def __init__(self):
        self._enabled = os.environ.get("ASTROLABE_PREPARATION_REUSE") != "off"
        self._lock = Lock()
        self._entries = OrderedDict()
        self._bytes = 0

    def _get(self, key):
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                self._entries.move_to_end(key)
                return existing[0]
        return None

    def _remember(self, key, result, size):
        if size > _MAX_BYTES:
            return
        with self._lock:
            if key in self._entries:
                return
            while self._bytes + size > _MAX_BYTES or len(self._entries) >= _MAX_ENTRIES:
                _, (_, evicted_size) = self._entries.popitem(last=False)
                self._bytes -= evicted_size
            self._entries[key] = result, size
            self._bytes += size

    @staticmethod
    def _copy_raw_msa(raw):
        # Native RawMsa v2.0.0 holds immutable strings and two mutable lists.
        snapshot = copy(raw)
        snapshot.seqs = list(raw.seqs)
        snapshot.descs = list(raw.descs)
        return snapshot

    def parse(self, parser, cls, query, chain_type, a3m, depth_limit, dedup):
        if type(a3m) is not str or "\n>" not in a3m:
            return parser(cls, query, chain_type, a3m, depth_limit, dedup)
        # Headers, row order, query and parsing policy affect deduplication and
        # downstream species pairing. Include the full native input and parser.
        key = (parser, cls, query, chain_type, a3m, depth_limit, dedup)
        existing = self._get(key) if self._enabled else None
        status = "hit" if existing is not None else ("miss" if self._enabled else "disabled")
        with span("evaluator.protenix.msa_parse", query_length=len(query), cache=status):
            if existing is not None:
                return self._copy_raw_msa(existing)
            result = parser(cls, query, chain_type, a3m, depth_limit, dedup)
        if self._enabled:
            size = 4 * (len(a3m) + len(query)) + sum(
                64 + 4 * len(value) for value in (*result.seqs, *result.descs)
            )
            if size <= _MAX_BYTES:
                self._remember(key, self._copy_raw_msa(result), size)
        return result

    def encode(self, encoder, sequences, chain_type):
        # The v2.0.0 native encoder sizes all rows using the first sequence.
        # Retain the entire ordered alignment key, including its first row.
        if (not isinstance(sequences, (list, tuple)) or len(sequences) <= 1
                or not isinstance(chain_type, str) or not all(type(row) is str for row in sequences)):
            return encoder(sequences, chain_type)
        alignment = tuple(sequences)
        key = (encoder, chain_type, alignment)
        existing = self._get(key) if self._enabled else None
        status = "hit" if existing is not None else ("miss" if self._enabled else "disabled")
        with span("evaluator.protenix.msa_encoding", rows=len(alignment),
                  query_length=len(alignment[0]), cache=status):
            if existing is not None:
                matrix, deletions = existing
                return matrix.copy(), deletions.copy()
            matrix, deletions = encoder(sequences, chain_type)
        if self._enabled:
            size = matrix.nbytes + deletions.nbytes + sum(
                len(sequence) + 64 for sequence in alignment
            )
            if size <= _MAX_BYTES:
                self._remember(key, (matrix.copy(), deletions.copy()), size)
        return matrix, deletions

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._bytes = 0


@contextmanager
def protenix_msa_encoding_scope(cache):
    from astrolabe.evaluators.wrappers.protenix import _lazy_import_protenix

    _lazy_import_protenix()
    import protenix

    if getattr(protenix, "__version__", None) != "2.0.0":
        yield
        return

    from protenix.data.msa.msa_utils import MSACore, RawMsa

    parser = RawMsa.from_a3m.__func__
    if not getattr(parser, "_astrolabe_protenix_msa_cache", False):
        @wraps(parser)
        def from_a3m(cls, query, ctype, a3m, depth_limit=None, dedup=True):
            active = _ACTIVE_CACHE.get()
            if active is None or cls is not RawMsa:
                return parser(cls, query, ctype, a3m, depth_limit, dedup)
            return active.parse(parser, cls, query, ctype, a3m, depth_limit, dedup)

        from_a3m._astrolabe_protenix_msa_cache = True
        RawMsa.from_a3m = classmethod(from_a3m)

    native = MSACore.sequences_to_array
    if not getattr(native, "_astrolabe_protenix_msa_cache", False):
        @wraps(native)
        def sequences_to_array(sequences, chain_type):
            active = _ACTIVE_CACHE.get()
            if active is None:
                return native(sequences, chain_type)
            return active.encode(native, sequences, chain_type)

        sequences_to_array._astrolabe_protenix_msa_cache = True
        MSACore.sequences_to_array = staticmethod(sequences_to_array)

    token = _ACTIVE_CACHE.set(cache)
    try:
        yield
    finally:
        _ACTIVE_CACHE.reset(token)
