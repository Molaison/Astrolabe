"""IPSAE2 0.1.13 direction scoring for AF3 protein and mixed-chemistry tokens."""

from dataclasses import dataclass

import numpy as np

from astrolabe.evaluators.contract import CoordinateLabel


@dataclass(frozen=True)
class ProteinDirection:
    frame: CoordinateLabel | None
    score: float | None
    ipae: float | None
    count: int | None
    d0: float | None
    missing_reason: str | None = None


def protein_direction(pae, reference_frames, reference_labels, cutoff):
    """Use native row order to break ties and count only eligible scored residues."""
    possible = np.flatnonzero(reference_frames)
    if not possible.size:
        return ProteinDirection(None, None, None, None, None, "No valid reference frame")

    values = np.asarray(pae[possible], dtype=np.float64)
    eligible = np.isfinite(values) & (values <= cutoff)
    if np.any(values[eligible] < 0):
        raise ValueError("Protein PAE contains a negative eligible error")
    counts = np.count_nonzero(eligible, axis=1)
    scales = np.maximum(2.0, 1.24 * np.cbrt(np.maximum(counts, 1) - 15) - 1.8)
    scaled = np.where(eligible, values, 0.0) / scales[:, None]
    scores = np.where(eligible, 1.0 / (1.0 + scaled**2), 0.0)
    means = np.divide(scores.sum(axis=1), counts, where=counts > 0, out=np.zeros(len(counts)))
    best = int(np.argmax(means))
    count = int(counts[best])
    ipae = float(values[best, eligible[best]].mean()) if count else None
    return ProteinDirection(reference_labels[possible[best]], float(means[best]), ipae, count, float(scales[best]))


def mixed_d0(protein_units):
    return max(2.0, float(1.24 * np.cbrt(max(protein_units, 1) - 15) - 1.8))


def mixed_direction(pae, reference_labels, scored_units, cutoff):
    """Reduce a native block with valid reference rows and complete target units.

    Each scored unit is (is_protein, column_indices). A None cutoff means the
    scored side contains only nonpolymer atoms and all PAE entries must exist.
    """
    if not reference_labels:
        return ProteinDirection(None, None, None, None, None, "No valid reference frame"), None
    values = np.asarray(pae, dtype=np.float64)
    finite = np.isfinite(values)
    if np.any(finite & (values < 0)):
        raise ValueError("Mixed PAE contains a negative error in the requested direction")
    if cutoff is None and not finite.all():
        raise ValueError("Nonfinite PAE for the complete nonpolymer scored side")
    if cutoff is not None and all(protein and len(columns) == 1 for protein, columns in scored_units):
        direction = protein_direction(values, np.ones(len(values), dtype=bool), reference_labels, cutoff)
        return direction, direction.count

    eligible = finite if cutoff is None else finite & (values <= cutoff)
    best = None
    best_protein_count = None
    for label, row, keep in zip(reference_labels, values, eligible, strict=True):
        units = [(protein, row[indices][keep[indices]]) for protein, indices in scored_units]
        included = [(protein, unit) for protein, unit in units if unit.size]
        count = len(included)
        protein_count = sum(protein for protein, _ in included)
        d0 = mixed_d0(protein_count)
        score = float(np.mean([np.mean(1.0 / (1.0 + (unit / d0)**2))
                               for _, unit in included])) if count else 0.0
        if best is None or score > best.score:
            ipae = float(np.mean([unit.mean() for _, unit in included])) if count else None
            best = ProteinDirection(label, score, ipae, count, d0)
            best_protein_count = protein_count
    return best, best_protein_count
