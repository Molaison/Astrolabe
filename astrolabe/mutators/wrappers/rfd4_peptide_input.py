"""Restore a strained peptide plane from the registered inverse-folding backbone."""
from pathlib import Path

from astrolabe.mutators.state_protocol import reference_fields

_REFERENCE_SUFFIXES = frozenset({".pdb", ".cif", ".mmcif"})


def peptide_reference_snapshot_name(ref):
    path_str, _ = reference_fields(ref)
    suffix = Path(path_str).suffix.lower()
    if suffix not in _REFERENCE_SUFFIXES:
        raise ValueError("RFD4 peptide reference must be uncompressed PDB or CIF")
    return "peptide_reference" + suffix


def _index_backbone_atoms(array, chains, protein_chains):
    return {(str(ch), int(i), str(atom)): j for j, (ch, i, atom) in
            enumerate(zip(chains, array.res_id, array.atom_name))
            if ch in protein_chains and atom in {"N", "CA", "C", "O"}}


def needs_peptide_input_repair(arr, protein_chains):
    import numpy as np

    current = _index_backbone_atoms(arr, arr.physical_chain, protein_chains)
    for (chain, i, atom), ci in current.items():
        nk = (chain, i + 1, "N")
        if atom != "C" or nk not in current:
            continue
        if float(np.linalg.norm(arr.coord[ci] - arr.coord[current[nk]])) > 2.0:
            return True
    return False


def repair_peptide_inputs(arr, reference, protein_chains, fixed):
    """Repair only contiguous peptides with matching, locally rigid CA anchors."""
    import numpy as np

    current = _index_backbone_atoms(arr, arr.physical_chain, protein_chains)
    original = _index_backbone_atoms(reference, reference.label_asym_id, protein_chains)
    repairs = []
    for (chain, i, atom), ci in current.items():
        nk = (chain, i + 1, "N")
        if atom != "C" or nk not in current:
            continue
        ni = current[nk]
        distance = float(np.linalg.norm(arr.coord[ci] - arr.coord[ni]))
        if distance <= 2.0:
            continue
        if distance > 2.5:
            raise ValueError(f"Unrepairable peptide gap {chain}/{i}: {distance:.3f} A")
        keys = [(chain, i, "C"), (chain, i, "O"), nk]
        if any(k not in original or k not in current or fixed[current[k]] for k in keys):
            raise ValueError(f"Missing or fixed peptide-plane atom at {chain}/{i}")
        anchors = [(chain, j, "CA") for j in range(i-2, i+4)
                   if (chain, j, "CA") in original and (chain, j, "CA") in current]
        if len(anchors) < 3:
            raise ValueError(f"Insufficient CA anchors at {chain}/{i}")
        src = np.array([reference.coord[original[k]] for k in anchors], dtype=float)
        dst = np.array([arr.coord[current[k]] for k in anchors], dtype=float)
        x, y = src-src.mean(axis=0), dst-dst.mean(axis=0)
        u, singular, vt = np.linalg.svd(x.T @ y)
        if singular[1] < 1e-3:
            raise ValueError(f"Degenerate CA anchors at {chain}/{i}")
        u[:, -1] *= np.sign(np.linalg.det(u @ vt))
        rot = u @ vt
        if np.linalg.norm(x @ rot-y, axis=1).max() > 0.05:
            raise ValueError(f"Reference backbone does not match CA anchors at {chain}/{i}")
        inds = [current[k] for k in keys]
        ref_xyz = np.array([reference.coord[original[k]] for k in keys])
        fitted = (ref_xyz-src.mean(axis=0)) @ rot + dst.mean(axis=0)
        ref_bond = float(np.linalg.norm(fitted[0]-fitted[2]))
        shift = float(np.linalg.norm(fitted-arr.coord[inds],axis=1).max())
        if not 1.2 <= ref_bond <= 1.5 or shift > 1.5:
            raise ValueError(f"Unsupported reference plane at {chain}/{i}: {ref_bond=}, {shift=}")
        arr.coord[inds] = fitted
        repairs.append(dict(chain=chain, left=i, right=i+1, before=distance,
                            after=ref_bond, max_displacement=shift, atoms=["C","O","N"]))
    return repairs
