"""Inputs and outputs at the Mutator adapter boundary."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


Site = tuple[str, int]


@dataclass(frozen=True)
class StructureProposal:
    producer: str
    assembly: str
    path: Path
    sequences: dict[str, str]
    request_id: str

    def matches(self, sequences):
        return all(sequences[name] == sequence for name, sequence in self.sequences.items())

    def payload(self):
        return {
            "producer": self.producer, "assembly": self.assembly,
            "path": str(self.path), "sequences": self.sequences,
            "request_id": self.request_id, "kind": "proposal_geometry",
        }


@dataclass(frozen=True)
class AtomicSample:
    """One realized native sample; never truncate or split its replacements."""

    segment_sequences: dict[str, str] = field(default_factory=dict)
    structures: dict[str, StructureProposal] = field(default_factory=dict)
    generated: dict[str, Any] = field(default_factory=dict)
    # Ordinary substitutions use the stage site budget; an explicitly
    # bounded native reconstruction replaces a declared variable Segment.
    budget_kind: str = "point_sites"
    handoff: dict[str, Any] = field(default_factory=dict)
    reference_constraints: tuple[tuple[str, str, int], ...] = ()
    native_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AliasProposal:
    alias: str
    budget: int
    samples: tuple[dict[Site, str], ...] = ()
    distributions: dict[Site, np.ndarray] = field(default_factory=dict)
    requests: tuple[dict, ...] = ()
    structures: dict = field(default_factory=dict)
    entropy_cutoff: float | None = None
    committed: dict[Site, str] = field(default_factory=dict)
    native_sampling: dict = field(default_factory=dict)
    atomic_samples: tuple[AtomicSample, ...] = ()


@dataclass(frozen=True)
class ProposalRequest:
    mutator: Any
    base: Any
    scores: Any
    runtime: dict
    budget: int
    count: int
    seed: int
    pool: Any
    commit_probability: float | None
    step: int
    draw_index: int
    # Prior bound geometry, separated by alias and physical assembly.
    structures: dict[str, dict[str, StructureProposal]] = field(default_factory=dict)
