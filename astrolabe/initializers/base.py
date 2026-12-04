from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, slots=True)
class InitializerResult:
    mode: str
    sequences: dict[str, str] = field(default_factory=dict)
    structure_path: Path | None = None
    manifest_path: Path | None = None

    @property
    def kind(self) -> str:
        """Canonical mechanism, retaining the serialized field for old receipts."""
        if self.mode in {"structure", "from_mutator"}:
            return "from_mutator"
        if self.mode in {"dplm", "rfd3", "generator"}:
            return "generator"
        if self.mode in {"random", "aa_set", "mask_mix", "pssm", "all_a", "x_mix", "sequence_sampling"}:
            return "sequence_sampling"
        raise ValueError(f"Unknown archived initializer mechanism: {self.mode!r}")


class Initializer(ABC):
    @abstractmethod
    def apply(self) -> InitializerResult:
        """Apply the initializer to the already parsed protomers."""
