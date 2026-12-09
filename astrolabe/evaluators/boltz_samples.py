"""Collect token identity alongside the Boltz-1 writer's native rank files."""

from collections import OrderedDict
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import threading

import numpy as np
import torch
from boltz.data import const
from boltz.data.tokenize.boltz import BoltzTokenizer
from boltz.data.types import Input, Structure
from boltz.data.write.writer import BoltzWriter

from astrolabe.evaluators.async_io import (
    get_default_writer,
    parallel_map_ordered,
    wait_for_path,
)
from astrolabe.evaluators.contract import Axis, CoordinateLabel


_LOG = logging.getLogger(__name__)
_HASH_CACHE_MAXSIZE = 256
_HASH_CACHE_LOCK = threading.RLock()
_HASH_CACHE: OrderedDict[tuple[str, int, int], str] = OrderedDict()
_HASH_CACHE_HITS = 0
_HASH_CACHE_MISSES = 0


def clear_hash_cache() -> None:
    """Clear the stat-keyed SHA-256 digest cache."""
    global _HASH_CACHE_HITS, _HASH_CACHE_MISSES
    with _HASH_CACHE_LOCK:
        _HASH_CACHE.clear()
        _HASH_CACHE_HITS = 0
        _HASH_CACHE_MISSES = 0


def hash_cache_stats() -> dict[str, int]:
    """Return hit/miss/size statistics for the Boltz member SHA-256 cache."""
    with _HASH_CACHE_LOCK:
        return {
            "hits": _HASH_CACHE_HITS,
            "misses": _HASH_CACHE_MISSES,
            "currsize": len(_HASH_CACHE),
            "maxsize": _HASH_CACHE_MAXSIZE,
        }


def _sha256_file(path: Path) -> str:
    global _HASH_CACHE_HITS, _HASH_CACHE_MISSES
    wait_for_path(path)
    resolved = Path(path).expanduser().resolve(strict=True)
    st = os.stat(resolved)
    key = (str(resolved), int(st.st_mtime_ns), int(st.st_size))
    with _HASH_CACHE_LOCK:
        cached = _HASH_CACHE.get(key)
        if cached is not None:
            _HASH_CACHE_HITS += 1
            _HASH_CACHE.move_to_end(key)
            return cached
        _HASH_CACHE_MISSES += 1

    digest = sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    value = digest.hexdigest()

    with _HASH_CACHE_LOCK:
        _HASH_CACHE[key] = value
        _HASH_CACHE.move_to_end(key)
        while len(_HASH_CACHE) > _HASH_CACHE_MAXSIZE:
            _HASH_CACHE.popitem(last=False)
    return value


def _member_digests(path: Path) -> dict[str, str]:
    return {name: _sha256_file(member) for name, member in _native_members(path)}


def _identity_sidecar(path):
    return path.parent / ".core-identities" / f"{path.stem}.json"


def _native_members(path):
    yield "coordinates", path
    for metric in ("plddt", "pae", "pde"):
        data = path.with_name(f"{metric}_{path.stem}.npz")
        if data.is_file():
            yield metric, data


def _token_labels(structure, record, batch):
    # The native dataset tokenizes this exact processed Structure before the
    # featurizer emits residue_index, asym_id and token_index to the model.
    tokens = BoltzTokenizer().tokenize(Input(structure, {}, record)).tokens
    mask = batch["token_pad_mask"][0].detach().cpu().numpy().astype(bool)
    for feature, native in (
        ("token_index", "token_idx"), ("asym_id", "asym_id"), ("residue_index", "res_idx"),
    ):
        observed = batch[feature][0].detach().cpu().numpy()[mask]
        if not np.array_equal(observed, tokens[native]):
            raise ValueError(f"Boltz-1 processed token identity differs from the inference feature {feature}")
    if not mask.all():
        raise ValueError("Boltz-1 confidence axes contain padded tokens")
    names = {int(row["asym_id"]): str(row["name"]) for row in structure.chains[structure.mask]}
    labels = []
    for token in tokens:
        chain = names[int(token["asym_id"])]
        position = int(token["res_idx"]) + 1  # native mmCIF writer seq_id
        atom_name = None
        if token["mol_type"] == const.chain_type_ids["NONPOLYMER"]:
            if token["atom_num"] != 1:
                raise ValueError("Boltz-1 non-polymer token has no unique native atom")
            encoded = structure.atoms[int(token["atom_idx"])]["name"]
            atom_name = "".join(chr(code + 32) for code in encoded if code)
        labels.append((chain, position, atom_name))
    return labels


class Boltz1SampleWriter(BoltzWriter):
    """Observe a native batch after the normal Boltz-1 writer succeeds."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._identity_write_futures = []

    def flush_identity_writes(self):
        futures, self._identity_write_futures = self._identity_write_futures, []
        first_error = None
        for future in futures:
            try:
                future.result()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

    def write_on_batch_end(
        self, trainer, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx,
    ):
        super().write_on_batch_end(
            trainer, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx,
        )
        if prediction["exception"]:
            return
        try:
            (record,) = batch["record"]  # native V1 inference uses batch size one
            structure = Structure.load(self.data_dir / f"{record.id}.npz")
            labels = _token_labels(structure, record, batch)
            indices = torch.argsort(prediction["confidence_score"], descending=True)
            rank_paths = [
                self.output_dir / record.id / f"{record.id}_model_{rank}.cif"
                for rank, _ in enumerate(indices)
            ]
            members_list = parallel_map_ordered(
                _member_digests,
                rank_paths,
                preserve_context=False,
            )
        except (AttributeError, KeyError, OSError, ValueError) as error:
            _LOG.warning("Boltz-1 sample axes unavailable: %s", error)
            return

        writer = getattr(self, "_artifact_writer", None) or get_default_writer()
        for path, members in zip(rank_paths, members_list, strict=True):
            sidecar = _identity_sidecar(path)
            payload = json.dumps({"token_labels": labels, "members": members})
            future = writer.write_text(sidecar, payload, encoding="utf-8", mkdir=True)
            if future is not None:
                self._identity_write_futures.append(future)


def boltz1_sample_axis(path, physical_chains):
    path = Path(path)
    sidecar = _identity_sidecar(path)
    wait_for_path(sidecar)
    if not sidecar.is_file():
        return Axis("token")
    identity = json.loads(sidecar.read_text(encoding="utf-8"))
    observed = _member_digests(path)
    if observed != identity["members"]:
        raise ValueError(f"Boltz-1 rank files differ from their native writer receipt: {path}")
    labels = tuple(CoordinateLabel(physical_chains[chain], position, atom)
                   for chain, position, atom in identity["token_labels"])
    if any(chain != physical_chains[chain] for chain, _, _ in identity["token_labels"]):
        raise ValueError("Boltz-1 Core artifact requires native CIF physical chain IDs")
    return Axis("token", labels)
