"""Registry for the active run's typed owners and immutable identity.

Scientific configuration and mutable state live in their owning modules. This
module only keeps references to those owners and a process-local run identity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import sys
from types import ModuleType
import weakref

from astrolabe.core.runtime_owners import OWNER_NAMES, RuntimeState, create_run_owners

_current_state = RuntimeState()
_superseded_states: weakref.WeakSet[RuntimeState] = weakref.WeakSet()
_active_state_resolver = None


def set_active_state_resolver(resolver) -> None:
    global _active_state_resolver
    _active_state_resolver = resolver


def active_state() -> RuntimeState:
    resolver = _active_state_resolver
    if resolver is not None:
        scoped = resolver()
        if isinstance(scoped, RuntimeState):
            return scoped
    return _current_state


def is_global_state(state: RuntimeState) -> bool:
    return state is _current_state or state in _superseded_states


@dataclass(frozen=True)
class RuntimeContext:
    """Explicit owner references for one run."""

    state: RuntimeState = field(default_factory=lambda: _current_state)

    @property
    def run_id(self) -> str:
        return self.state.run_id

    def require_current(self) -> None:
        current = active_state()
        if self.state in _superseded_states or self.state is not current:
            raise RuntimeError(
                f"Runtime context {self.run_id} is not the active run {current.run_id}"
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
    _superseded_states.add(_current_state)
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
