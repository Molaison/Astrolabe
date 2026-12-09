"""OpenDDE's full confidence atom indices use the native CIF writer serials."""

from collections import defaultdict

import numpy as np

from astrolabe.evaluators.async_io import parallel_map_ordered
from astrolabe.evaluators.contract import Axis, CoordinateLabel, Metric


def opendde_sample_metrics(path, full, chain_order):
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    cif = MMCIF2Dict(str(path))
    if not cif.get("data_", "").endswith("_predicted_by_opendde"):
        raise ValueError("unknown OpenDDE coordinate writer")
    entities = {str(row["entity_id"]): (row["id"], row["kind"]) for row in chain_order}
    if len(entities) != len({chain for chain, _ in entities.values()}):
        raise ValueError("OpenDDE input does not identify one native entity per physical chain")
    atom_to_token = np.asarray(full["atom_to_token_idx"])
    token_asym = np.asarray(full["token_asym_id"])
    atom_plddt = np.asarray(full["atom_plddt"], dtype=float)
    if (atom_to_token.ndim != 1 or token_asym.ndim != 1 or atom_plddt.shape != atom_to_token.shape
            or atom_to_token.dtype.kind not in "iu" or token_asym.dtype.kind not in "iu"
            or not np.array_equal(np.unique(atom_to_token), np.arange(len(token_asym)))):
        raise ValueError("invalid OpenDDE atom/token membership")
    labels_by_serial = {}
    chains_by_asym = {}
    tokens = defaultdict(list)
    polymers = defaultdict(list)
    for serial, entity, chain, position, name, bfactor in zip(
        cif["_atom_site.id"], cif["_atom_site.label_entity_id"],
        cif["_atom_site.auth_asym_id"], cif["_atom_site.auth_seq_id"],
        cif["_atom_site.label_atom_id"], cif["_atom_site.B_iso_or_equiv"], strict=True,
    ):
        # The writer preserves the prepared AtomArray and Biotite emits its
        # 1-based serials. Rows in a consumer's CIF need not be in this order.
        index = int(serial) - 1
        if not 0 <= index < len(atom_to_token) or index in labels_by_serial:
            raise ValueError("missing or duplicate OpenDDE atom serial")
        physical, kind = entities[entity]
        if physical != chain:
            raise ValueError(f"OpenDDE CIF chain {chain!r} disagrees with native entity {entity}")
        if not np.isclose(atom_plddt[index] * 100, float(bfactor), atol=0.50501, rtol=0):
            raise ValueError("OpenDDE CIF B factors do not match this sample's atom confidence")
        atom = labels_by_serial[index] = CoordinateLabel(chain, int(position), name)
        token = int(atom_to_token[index])
        asym = int(token_asym[token])
        if chains_by_asym.setdefault(asym, chain) != chain:
            raise ValueError(f"OpenDDE native asym {asym} crosses physical chains")
        tokens[token].append((atom, kind))
        if kind in {"protein", "rna", "dna"}:
            polymers[CoordinateLabel(chain, int(position))].append(atom_plddt[index])
    if (len(labels_by_serial) != len(atom_to_token)
            or len(set(labels_by_serial.values())) != len(labels_by_serial)
            or len(set(chains_by_asym.values())) != len(entities)):
        raise ValueError("OpenDDE CIF does not cover the native atom and chain identities")

    token_labels = []
    for index in range(len(token_asym)):
        members = tokens[index]
        atom, kind = members[0]
        if any((other.chain_id, other.residue_index) != (atom.chain_id, atom.residue_index)
               for other, _ in members):
            raise ValueError(f"OpenDDE token {index} crosses physical residues")
        if kind in {"protein", "rna", "dna"}:
            token_labels.append(CoordinateLabel(atom.chain_id, atom.residue_index))
        elif len(members) == 1:
            token_labels.append(atom)
        else:
            raise ValueError(f"OpenDDE non-polymer token {index} has no single physical atom")
    atom_axis = Axis("atom", tuple(labels_by_serial[i] for i in range(len(atom_to_token))))
    token_axis = Axis("token", tuple(token_labels))
    chain_axis = Axis("chain", tuple(CoordinateLabel(chains_by_asym[i]) for i in np.unique(token_asym)))
    metrics = [Metric("atom_plddt", atom_plddt, "fraction", (atom_axis,))]
    if polymers:
        metrics.append(Metric(
            "residue_plddt", np.asarray([np.mean(values) for values in polymers.values()]),
            "fraction", (Axis("residue", tuple(polymers)),),
        ))
    for field in ("token_pair_pae", "token_pair_pde"):
        if full.get(field) is not None:
            metrics.append(Metric(field, np.asarray(full[field], dtype=float), "angstrom", (token_axis, token_axis)))
    if full.get("token_has_frame") is not None:
        frames = np.asarray(full["token_has_frame"])
        if frames.shape == token_asym.shape and np.isin(frames, (0, 1)).all():
            metrics.append(Metric("reference_frame_mask", frames.astype(bool), "boolean", (token_axis,)))
    return tuple(metrics), chain_axis


def opendde_sample_metrics_batch(samples, chain_order, *, max_workers=None):
    """Compute native sample metrics concurrently while preserving input order."""
    return tuple(
        parallel_map_ordered(
            lambda item: opendde_sample_metrics(item[0], item[1], chain_order),
            samples,
            max_workers=max_workers,
            preserve_context=False,
        )
    )
