"""Initializer products and structure-reference selection state."""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class InitializerState:
    named_files: dict[str, Any] = field(default_factory=dict)
    structure_references: Any = None
    reference_selection: Any = None
    result: Any = None
    parsed_file: Any = None
    dplm_execution_owner: Any = None
