"""Mutable molecular design graph owned by the design domain."""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class DesignState:
    protomers: dict[str, Any] = field(default_factory=dict)
    mutable_protomers: dict[str, Any] = field(default_factory=dict)
    segments: dict[str, Any] = field(default_factory=dict)
    segment_manager: Any = None
    predefined_statement: dict[str, Any] = field(default_factory=dict)
