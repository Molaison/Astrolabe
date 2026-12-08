"""Typed owners registered for one Astrolabe run.

``global_config`` stores references to these owners and the run identity only.
Scientific input, mutable design state, initialization, execution resources, and
component lifecycles remain with the module that consumes them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any
from uuid import uuid4

from astrolabe.design.state import DesignState
from astrolabe.design.mutation_policy import MutationPolicy
from astrolabe.initializers.runtime_state import InitializerState
from astrolabe.design.decision_policy import DecisionPolicy
from astrolabe.core.run_progress import CurrentRunState
from astrolabe.selectors.preparation import SelectorState
from astrolabe.runtime.runtime_resources import RuntimeResources

OWNER_NAMES = (
    "design_state",
    "mutation_policy",
    "input_factory",
    "nonstandard_residues",
    "initializer_state",
    "runtime_resources",
    "components",
    "decision_policy",
    "current_run_state",
    "selector_state",
)


@dataclass
class ComponentRegistry:
    stage_manager: Any = None
    loss_computer: Any = None
    predockers: dict[str, Any] = field(default_factory=dict)
    mutators: dict[str, Any] = field(default_factory=dict)
    evaluators: dict[str, Any] = field(default_factory=dict)
    decisions: Any = None
    evaluation_journal: Any = None
    resource_owner: Any = None
    proposal_supply: Any = None
    ordinary_mutation_proposals: Any = None
    pre_eval_hooks: Any = None


def create_run_owners():
    from astrolabe.core.nonstandard_residues import NonstandardResidueDefinitions

    return {
        "design_state": DesignState(),
        "mutation_policy": MutationPolicy(),
        "input_factory": _new_input_factory(),
        "nonstandard_residues": NonstandardResidueDefinitions(),
        "initializer_state": InitializerState(),
        "runtime_resources": RuntimeResources(),
        "components": ComponentRegistry(),
        "decision_policy": DecisionPolicy(),
        "current_run_state": CurrentRunState(),
        "selector_state": SelectorState(),
}


def _new_input_factory():
    from astrolabe.core.folding_input import InputFactory

    return InputFactory()


class RuntimeState:
    """References registered for one run; contexts remain bound after reset."""

    def __init__(self):
        self._run_id = uuid4().hex
        self._owners = create_run_owners()

    @property
    def owners(self):
        """Read-only view of the fixed, typed owner registry."""
        return MappingProxyType(self._owners)

    @property
    def run_id(self) -> str:
        return self._run_id

    def get_owner(self, name: str):
        try:
            return self._owners[name]
        except KeyError as error:
            raise ValueError(f"Unknown runtime owner {name!r}; expected one of {OWNER_NAMES}") from error

    def register_owner(self, name: str, owner) -> None:
        if name not in OWNER_NAMES:
            raise ValueError(f"Unknown runtime owner {name!r}; expected one of {OWNER_NAMES}")
        current = self._owners[name]
        if type(current) is not type(owner):
            raise TypeError(f"Runtime owner {name!r} must be {type(current).__name__}")
        self._owners[name] = owner
