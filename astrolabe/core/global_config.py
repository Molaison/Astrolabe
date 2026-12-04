"""Registry for the active run's typed owners and immutable identity.

Scientific configuration and mutable state live in their owning modules. This
module only keeps references to those owners and a process-local run identity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import sys
from types import MappingProxyType, ModuleType
from uuid import uuid4

from astrolabe.core.runtime_owners import create_run_owners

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


_current_state = RuntimeState()


@dataclass(frozen=True)
class RuntimeContext:
    """Explicit owner references for one run."""

    state: RuntimeState = field(default_factory=lambda: _current_state)

    @property
    def run_id(self) -> str:
        return self.state.run_id

    def require_current(self) -> None:
        if self.state is not _current_state:
            raise RuntimeError(
                f"Runtime context {self.run_id} is not the active run {_current_state.run_id}"
            )

    def get_owner(self, name: str):
        return self.state.get_owner(name)

    @property
    def design_state(self):
        return self.get_owner("design_state")

    @property
    def mutation_policy(self):
        return self.get_owner("mutation_policy")

    @property
    def input_factory(self):
        return self.get_owner("input_factory")

    @property
    def nonstandard_residues(self):
        return self.get_owner("nonstandard_residues")

    @property
    def initializer_state(self):
        return self.get_owner("initializer_state")

    @property
    def runtime_resources(self):
        return self.get_owner("runtime_resources")

    @property
    def components(self):
        return self.get_owner("components")

    @property
    def decision_policy(self):
        return self.get_owner("decision_policy")

    @property
    def current_run_state(self):
        return self.get_owner("current_run_state")

    @property
    def selector_state(self):
        return self.get_owner("selector_state")

    @property
    def selector_preparation(self):
        return self.selector_state.preparation


def build_runtime_context(state: RuntimeState | None = None) -> RuntimeContext:
    return RuntimeContext(_current_state if state is None else state)


def get_owner(name: str):
    return _current_state.get_owner(name)


def register_owner(name: str, owner) -> None:
    _current_state.register_owner(name, owner)


def reset() -> None:
    """Start a fresh run without changing previously issued contexts."""
    global _current_state
    _current_state = RuntimeState()


def __getattr__(name: str):
    if name in OWNER_NAMES:
        return get_owner(name)
    raise AttributeError(f"module 'global_config' has no attribute {name!r}")


class _ConfigModule(ModuleType):
    def __setattr__(self, name, value):
        if name in OWNER_NAMES:
            register_owner(name, value)
            return
        if not name.startswith("_") and name not in self.__dict__:
            raise AttributeError(f"Unknown run owner {name!r}; register a typed owner instead")
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _ConfigModule
