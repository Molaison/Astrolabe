"""Reuse native AF3 MSA row encodings, not assembled features or predictions."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import numpy as np


class MsaRowCache:
    """Evaluator-owned LRU, used under the AF3 featurisation lock.

    A native row depends only on its full aligned text (including lowercase
    insertions), its polymer type and the encoder. Parsing, query validation,
    row ordering, species, and all downstream MSA assembly stay native.
    """

    def __init__(self, *, max_entries=32768, max_bytes=64 * 1024 * 1024):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._rows = OrderedDict()
        self._bytes = 0

    def clear(self):
        self._rows.clear()
        self._bytes = 0

    def _remember(self, key, encoded, deletions):
        size = encoded.nbytes + deletions.nbytes + len(key[2].encode("utf-8"))
        if size > self.max_bytes:
            return
        row = encoded.copy()
        deletion_row = deletions.copy()
        row.setflags(write=False)
        deletion_row.setflags(write=False)
        self._rows[key] = (row, deletion_row, size)
        self._bytes += size
        while len(self._rows) > self.max_entries or self._bytes > self.max_bytes:
            _, (_, _, evicted_size) = self._rows.popitem(last=False)
            self._bytes -= evicted_size

    def extract(self, encoder, msa_sequences, chain_poly_type):
        # Keep single-row query validation and empty/unusual native calls on
        # their original path. The expensive call is the multi-row encoding.
        if (not isinstance(msa_sequences, (list, tuple)) or len(msa_sequences) <= 1
                or not all(isinstance(row, str) for row in msa_sequences)
                or not self.max_entries or not self.max_bytes):
            return encoder(msa_sequences, chain_poly_type)

        keys = [(encoder, chain_poly_type, row) for row in msa_sequences]
        resolved = {}
        missing = []
        for key in dict.fromkeys(keys):
            cached = self._rows.get(key)
            if cached is None:
                missing.append(key)
            else:
                self._rows.move_to_end(key)
                resolved[key] = cached[:2]

        native_batch = None
        if missing:
            if missing == keys:
                # All rows are new; return the original batch without stacking it later.
                native_batch = encoder(msa_sequences, chain_poly_type)
                encoded, deletions = native_batch
            else:
                try:
                    encoded, deletions = encoder([key[2] for key in missing], chain_poly_type)
                except ValueError:
                    # Re-run the full input so native errors name the original row and query.
                    return encoder(msa_sequences, chain_poly_type)
            if (not isinstance(encoded, np.ndarray) or not isinstance(deletions, np.ndarray)
                    or encoded.ndim != 2 or encoded.shape != deletions.shape
                    or encoded.shape[0] != len(missing)):
                if native_batch is not None:
                    return native_batch
                return encoder(msa_sequences, chain_poly_type)
            for index, key in enumerate(missing):
                resolved[key] = (encoded[index], deletions[index])

        if len({row.shape for row, _ in resolved.values()}) != 1:
            # Rows from an older width cannot bypass native alignment validation.
            return encoder(msa_sequences, chain_poly_type)
        for key in missing:
            self._remember(key, *resolved[key])
        if native_batch is not None:
            return native_batch
        return (
            np.stack([resolved[key][0] for key in keys]),
            np.stack([resolved[key][1] for key in keys]),
        )


_MSA_ROWS = ContextVar("astrolabe_msa_rows", default=None)


@contextmanager
def msa_row_cache_scope(cache):
    """Scope the existing row-cache owner to one native featurisation call."""
    if cache is not None:
        from alphafold3.data import msa_features

        original = msa_features.extract_msa_features
        if not getattr(original, "_astrolabe_msa_rows", False):

            @wraps(original)
            def extract_msa_features(msa_sequences, chain_poly_type):
                owner = _MSA_ROWS.get()
                if owner is None:
                    return original(msa_sequences, chain_poly_type)
                return owner.extract(original, msa_sequences, chain_poly_type)

            extract_msa_features._astrolabe_msa_rows = True
            msa_features.extract_msa_features = extract_msa_features

    token = _MSA_ROWS.set(cache)
    try:
        yield
    finally:
        _MSA_ROWS.reset(token)
