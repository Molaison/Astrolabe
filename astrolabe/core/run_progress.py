"""Per-trajectory progress and transient condition publication."""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CurrentRunState:
    seed: int | None = None
    step: int = 0
    dynamic_binding_site: Any = None
    ignored_complexes: list[str] = field(default_factory=list)
    negative_design_complexes: list[str] = field(default_factory=list)
    mutation_num: int | None = None
    pore_bottleneck_activation_index: int | None = None
    num_tokens: dict[str, int] = field(default_factory=dict)
