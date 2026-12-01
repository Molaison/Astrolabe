"""Reuse encoded Protenix alignments before native pairing and token mapping."""
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import Lock

from astrolabe.profiling import span


_MAX_BYTES = 64 * 1024 * 1024
_MAX_ENTRIES = 128
_ACTIVE_CACHE = ContextVar("astrolabe_protenix_msa_cache", default=None)


class ProtenixMSAEncodingCache:
    def __init__(self):
        self._lock = Lock()
        self._entries = OrderedDict()
        self._bytes = 0

    def encode(self, encoder, sequences, chain_type):
        # The v2.0.0 native encoder sizes all rows using the first sequence.
        # Retain the entire ordered alignment key, including its first row.
        if (not isinstance(sequences, (list, tuple)) or len(sequences) <= 1
                or not isinstance(chain_type, str) or not all(type(row) is str for row in sequences)):
            return encoder(sequences, chain_type)
        alignment = tuple(sequences)
        key = (encoder, chain_type, alignment)
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                self._entries.move_to_end(key)
        if existing is not None:
            matrix, deletions, _ = existing
            with span("evaluator.protenix.msa_encoding", rows=len(alignment), cache="hit"):
                return matrix.copy(), deletions.copy()

        with span("evaluator.protenix.msa_encoding", rows=len(alignment), cache="miss"):
            matrix, deletions = encoder(sequences, chain_type)
        size = matrix.nbytes + deletions.nbytes + sum(len(sequence) + 64 for sequence in alignment)
        if size <= _MAX_BYTES:
            with self._lock:
                if key not in self._entries:
                    while self._bytes + size > _MAX_BYTES or len(self._entries) >= _MAX_ENTRIES:
                        _, (_, _, evicted_size) = self._entries.popitem(last=False)
                        self._bytes -= evicted_size
                    self._entries[key] = matrix.copy(), deletions.copy(), size
                    self._bytes += size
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

    from protenix.data.msa.msa_utils import MSACore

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
