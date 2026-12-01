"""IPSAE2 0.1.13 direction scoring for standard protein residue tokens."""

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
