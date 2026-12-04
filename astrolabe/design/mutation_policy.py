"""Sequence mutation exclusions owned by design policy."""
from dataclasses import dataclass, field


@dataclass
class MutationPolicy:
    excluded_amino_acids: list[str] = field(default_factory=list)
