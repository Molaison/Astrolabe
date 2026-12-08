"""Sequence generation shared by Initializer and Mutator adapters.

The caller owns eligible positions, alphabet/probability validation and RNG
state. This operation samples those positions in order; it does not select
sites, resolve budgets, synchronize Segments or accept a candidate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence


class SequenceRandom(Protocol):
    def random(self) -> float: ...

    def choice(self, values: Sequence[str]) -> str: ...


@dataclass(frozen=True, slots=True)
class SequenceSample:
    sequence: str
    masked_count: int


def sample_sequence(
    sequence: str,
    positions: Iterable[int],
    residues: Sequence[str],
    *,
    rng: SequenceRandom,
    x_fraction: float | None = None,
) -> SequenceSample:
    """Draw a Bernoulli mask, then a uniform residue for unmasked sites.

    ``None`` skips the Bernoulli draw (AA-set sampling). An explicit zero
    still draws once per site (XMix), preserving each adapter's RNG order.
    A masked site consumes no alphabet draw. Empty positions consume no RNG.
    """
    tokens = list(sequence)
    masked_count = 0
    for position in positions:
        masked = x_fraction is not None and rng.random() < x_fraction
        tokens[position] = "X" if masked else rng.choice(residues)
        masked_count += int(masked)
    return SequenceSample("".join(tokens), masked_count)
