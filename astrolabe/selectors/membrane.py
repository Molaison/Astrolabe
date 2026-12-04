"""Fit a full protein chain to a declared membrane coordinate frame."""

from __future__ import annotations

import numpy as np

from astrolabe.core.repeat_symmetry import (
    apply_transform,
    kabsch_transform,
    load_structure,
    protein_residues,
)


def reference_membrane_depths(structure_path, reference_path, *, chain, reference_chain):
    """Return current residue Cα z coordinates after a full-chain reference fit."""
    current = protein_residues(load_structure(structure_path), chain)
    reference = protein_residues(load_structure(reference_path), reference_chain)
    if len(current) != len(reference) or len(current) < 3:
        raise ValueError("Membrane reference fitting requires full-length corresponding chains.")
    if any("CA" not in residue for residue in (*current, *reference)):
        raise ValueError("Membrane reference fitting requires a Cα at every position.")
    source = np.asarray([residue["CA"].coord for residue in current], dtype=float)
    target = np.asarray([residue["CA"].coord for residue in reference], dtype=float)
    if not (np.isfinite(source).all() and np.isfinite(target).all()):
        raise ValueError("Membrane reference fitting requires finite coordinates.")
    if any(np.linalg.matrix_rank(coords - coords.mean(axis=0)) < 2 for coords in (source, target)):
        raise ValueError("Membrane reference fitting requires non-collinear Cα coordinates.")
    rotation, translation = kabsch_transform(source, target)
    return apply_transform(source, rotation, translation)[:, 2]
