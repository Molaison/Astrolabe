"""Bind Foundry confidence payloads to the native token builder and sample CIF."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import wraps
import gzip
import inspect
from io import StringIO
import logging
from pathlib import Path
from threading import RLock
from types import MappingProxyType

import numpy as np

from astrolabe.evaluators.async_io import parallel_map_ordered
from astrolabe.evaluators.contract import Axis, CoordinateLabel, Metric
from astrolabe.losses.structure_cache import get_or_compute as _cache_get_or_compute

_LOCK = RLock()
_LOG = logging.getLogger(__name__)


@contextmanager
def capture_rf3_confidence(run, enabled):
    with _LOCK:
        if not enabled:
            yield
            return
        namespace = inspect.unwrap(run).__globals__
        name = "compile_af3_style_confidence_outputs"
        compile_confidence = namespace.get(name)
        if not callable(compile_confidence):
            _LOG.warning("RF3 native confidence compiler is unavailable for sample identity")
            yield
            return
        signature = inspect.signature(compile_confidence)

        @wraps(compile_confidence)
        def record(*args, **kwargs):
            result = compile_confidence(*args, **kwargs)
            parameters = signature.bind(*args, **kwargs)
            parameters.apply_defaults()
            try:
                _record_identity(result, parameters.arguments)
            except (AttributeError, KeyError, ValueError) as error:
                _LOG.warning("RF3 native confidence identity unavailable: %s", error)
            return result

        namespace[name] = record
        try:
            yield
        finally:
            namespace[name] = compile_confidence


def _record_identity(result, arguments):
    full = result["confidences"]
    atoms = arguments["atom_array"]
    indices = np.asarray(atoms.token_id)
    count = len(full["pae"])
    if not np.array_equal(np.unique(indices), np.arange(count)):
        raise ValueError("RF3 atom token IDs do not cover the native confidence axis")
    if (list(atoms.chain_id) != full["atom_chain_ids"]
            or len(atoms) != len(full["atom_plddts"])):
        raise ValueError("RF3 confidence atom ordering does not match the native atom array")
    members = defaultdict(list)
    native_atoms = []
    for index, chain, residue, atom in zip(
        indices, atoms.chain_id, atoms.res_id, atoms.atom_name, strict=True,
    ):
        native_atoms.append([str(chain), int(residue), str(atom)])
        members[int(index)].append(native_atoms[-1])
    native_tokens = []
    for index in range(count):
        token = members[index]
        chain, residue, _ = token[0]
        if any(row[:2] != [chain, residue] for row in token):
            raise ValueError(f"RF3 token {index} crosses physical residues")
        native_tokens.append({
            "chain_id": chain, "residue_id": residue, "atom_ids": [row[2] for row in token],
        })
    full.update(
        native_atoms=native_atoms, native_tokens=native_tokens,
        atom_plddt_scale=float(arguments["confidence_loss_cfg"].plddt.max_value),
        pde=result["pde"][arguments["batch_idx"]].detach().cpu().numpy().tolist(),
    )


def _load_rf3_atom_bfactors(path):
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    path = Path(path)
    if path.suffix not in (".gz", ".cif"):
        raise ValueError("RF3 native residue/atom binding requires its CIF writer")

    def _parse(resolved):
        if resolved.suffix == ".gz":
            with gzip.open(resolved, "rt", encoding="utf-8") as handle:
                cif = MMCIF2Dict(StringIO(handle.read()))
        else:
            cif = MMCIF2Dict(str(resolved))
        by_label = {}
        for chain, residue, atom, bfactor in zip(
            cif["_atom_site.auth_asym_id"], cif["_atom_site.auth_seq_id"],
            cif["_atom_site.label_atom_id"], cif["_atom_site.B_iso_or_equiv"], strict=True,
        ):
            label = CoordinateLabel(chain, int(residue), atom)
            if label in by_label:
                raise ValueError("RF3 coordinates have duplicate atom labels")
            by_label[label] = float(bfactor)
        return MappingProxyType(by_label)

    return _cache_get_or_compute(path, "rf3_atom_bfactors", _parse, freeze=False)


def rf3_native_sample_metrics(path, full, polymer_chains):
    by_label = _load_rf3_atom_bfactors(path)
    polymer_set = frozenset(polymer_chains)
    atoms = tuple(CoordinateLabel(*row) for row in full["native_atoms"])
    native_plddt = np.asarray(full["atom_plddts"], dtype=float)
    if (native_plddt.shape != (len(atoms),) or len(atoms) != len(by_label)
            or set(atoms) != by_label.keys()
            or not np.allclose([by_label[atom] for atom in atoms], native_plddt, atol=0.051, rtol=0)):
        raise ValueError("RF3 coordinates and native atom confidence disagree")
    scale = float(full["atom_plddt_scale"])
    if scale not in (1.0, 100.0):
        raise ValueError("RF3 atom pLDDT has no supported native unit")
    plddt = native_plddt / scale

    tokens = []
    observed_members = Counter()
    for token in full["native_tokens"]:
        chain, position = token["chain_id"], token["residue_id"]
        members = token["atom_ids"]
        if not members or (chain not in polymer_set and len(members) != 1):
            raise ValueError("RF3 token has no unique physical atom/residue identity")
        observed_members.update(CoordinateLabel(chain, position, atom) for atom in members)
        tokens.append(CoordinateLabel(chain, position, None if chain in polymer_set else members[0]))
    if observed_members != Counter(atoms):
        raise ValueError("RF3 native token atoms do not partition the sample atoms")
    token_axis = Axis("token", tuple(tokens))
    result = [Metric("atom_plddt", plddt, "fraction", (Axis("atom", atoms),))]
    residues = defaultdict(list)
    for atom, value in zip(atoms, plddt, strict=True):
        if atom.chain_id in polymer_set:
            residues[CoordinateLabel(atom.chain_id, atom.residue_index)].append(value)
    if residues:
        result.append(Metric(
            "residue_plddt", np.asarray([np.mean(row) for row in residues.values()]),
            "fraction", (Axis("residue", tuple(residues)),),
        ))
    for metric in ("pae", "pde"):
        if full.get(metric) is not None:
            result.append(Metric(metric, np.asarray(full[metric], dtype=float),
                                 "angstrom", (token_axis, token_axis)))
    if "token_has_frame" in full:
        mask = np.asarray(full["token_has_frame"])
        if mask.dtype.kind == "b" and mask.shape == (len(tokens),):
            result.append(Metric("reference_frame_mask", mask, "boolean", (token_axis,)))
    return tuple(result)


def rf3_native_sample_metrics_batch(samples, polymer_chains, *, max_workers=None):
    """Compute RF3 native sample metrics concurrently while preserving input order."""
    polymer_set = frozenset(polymer_chains)
    return tuple(
        parallel_map_ordered(
            lambda item: rf3_native_sample_metrics(item[0], item[1], polymer_set),
            samples,
            max_workers=max_workers,
            preserve_context=False,
        )
    )
