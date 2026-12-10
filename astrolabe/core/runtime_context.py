"""Canonical runtime context boundary for Astrolabe consumers.

This module is the single owner in ``astrolabe.core`` for resolving the active
``RuntimeContext`` across scoped execution (via ``contextvars.ContextVar``) and
legacy process-global fallback (via ``global_config.build_runtime_context()``).
"""
from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass
from typing import Any

from astrolabe.core import global_config
from astrolabe.core.runtime_owners import RuntimeState

RuntimeContext = global_config.RuntimeContext

__all__ = [
    "ActiveRuntimeContext",
    "RuntimeContext",
    "RuntimeState",
    "_ACTIVE_RUNTIME_CONTEXT",
    "bind_runtime_context",
    "is_isolated_runtime_context",
    "isolated_runtime_context",
    "reset_runtime_context",
    "resolve_runtime_context",
    "use_runtime_context",
]


@dataclass(frozen=True)
class ActiveRuntimeContext:
    """Read-through wrapper over a live ``RuntimeContext``.

    Every property delegates directly to the underlying ``RuntimeContext``
    without caching mutable run-state fields across steps.
    """

    runtime_context: Any

    @classmethod
    def from_runtime_context(cls, runtime_context: Any = None) -> ActiveRuntimeContext:
        if isinstance(runtime_context, cls):
            return runtime_context
        if isinstance(runtime_context, RuntimeState):
            return cls(RuntimeContext(runtime_context))
        if runtime_context is not None:
            return cls(runtime_context)
        return cls(global_config.build_runtime_context())

    @property
    def state(self):
        return self.runtime_context.state

    @property
    def run_id(self) -> str:
        return self.runtime_context.run_id

    @property
    def design_state(self):
        return self.runtime_context.design_state

    @property
    def protomers(self):
        design_state = getattr(self.runtime_context, "design_state", None)
        if design_state is not None:
            return design_state.protomers
        return self.runtime_context.protomers

    @property
    def segments(self):
        design_state = getattr(self.runtime_context, "design_state", None)
        if design_state is not None:
            return design_state.segments
        return self.runtime_context.segments

    @property
    def runtime_resources(self):
        return self.runtime_context.runtime_resources

    @property
    def current_run_state(self):
        return self.runtime_context.current_run_state

    @property
    def input_factory(self):
        return self.runtime_context.input_factory

    @property
    def initializer_state(self):
        return self.runtime_context.initializer_state

    @property
    def components(self):
        return self.runtime_context.components

    @property
    def decision_policy(self):
        return self.runtime_context.decision_policy

    @property
    def mutation_policy(self):
        return self.runtime_context.mutation_policy

    @property
    def nonstandard_residues(self):
        return self.runtime_context.nonstandard_residues

    @property
    def selector_state(self):
        return self.runtime_context.selector_state

    @property
    def selector_preparation(self):
        if hasattr(self.runtime_context, "selector_preparation"):
            return self.runtime_context.selector_preparation
        selector_state = getattr(self.runtime_context, "selector_state", None)
        return getattr(selector_state, "preparation", None)

    def require_current(self) -> None:
        self.runtime_context.require_current()

    def get_owner(self, name: str):
        return self.runtime_context.get_owner(name)

    def register_owner(self, name: str, owner: Any) -> None:
        register = getattr(self.runtime_context, "register_owner", None)
        if callable(register):
            register(name, owner)
            return
        self.runtime_context.state.register_owner(name, owner)


_ACTIVE_RUNTIME_CONTEXT: contextvars.ContextVar[ActiveRuntimeContext | None] = (
    contextvars.ContextVar("astrolabe_active_runtime_context", default=None)
)


def _resolve_active_state() -> RuntimeState | None:
    active = _ACTIVE_RUNTIME_CONTEXT.get()
    if active is None:
        return None
    state = getattr(active, "state", None)
    return state if isinstance(state, RuntimeState) else None


global_config.set_active_state_resolver(_resolve_active_state)


def is_isolated_runtime_context(runtime_context: Any) -> bool:
    """Return True when ``runtime_context`` is backed by a non-global RuntimeState."""
    if runtime_context is None:
        return False
    state = runtime_context if isinstance(runtime_context, RuntimeState) else getattr(
        runtime_context, "state", None
    )
    return isinstance(state, RuntimeState) and not global_config.is_global_state(state)


def reset_runtime_context(runtime_context: Any = None) -> ActiveRuntimeContext:
    """Reset the active process run state when falling back to process globals.

    When an explicit ``runtime_context`` is passed or a scoped context is active
    via ``use_runtime_context(...)``, returns that resolved context without
    mutating process-global state.
    """
    if runtime_context is not None:
        return ActiveRuntimeContext.from_runtime_context(runtime_context)
    active = _ACTIVE_RUNTIME_CONTEXT.get()
    if active is not None:
        return active
    global_config.reset()
    return ActiveRuntimeContext.from_runtime_context()


def resolve_runtime_context(runtime_context: Any = None) -> ActiveRuntimeContext:
    """Resolve the active runtime context.

    Precedence:
    1. Explicit ``runtime_context`` passed by the caller.
    2. Scoped context bound via ``use_runtime_context(...)``.
    3. Fresh ``global_config.build_runtime_context()`` for the active process run.
    """
    if runtime_context is not None:
        return ActiveRuntimeContext.from_runtime_context(runtime_context)
    active = _ACTIVE_RUNTIME_CONTEXT.get()
    if active is not None:
        return active
    return ActiveRuntimeContext.from_runtime_context()


@contextlib.contextmanager
def use_runtime_context(runtime_context: Any):
    """Bind a scoped ``ActiveRuntimeContext`` for the current execution context."""
    bound = (
        None
        if runtime_context is None
        else ActiveRuntimeContext.from_runtime_context(runtime_context)
    )
    token = _ACTIVE_RUNTIME_CONTEXT.set(bound)
    try:
        yield bound
    finally:
        _ACTIVE_RUNTIME_CONTEXT.reset(token)


@contextlib.contextmanager
def bind_runtime_context(runtime_context: Any = None):
    """Resolve once and bind the active runtime context without redundant churn."""
    resolved = resolve_runtime_context(runtime_context)
    current = _ACTIVE_RUNTIME_CONTEXT.get()
    current_state = getattr(current, "state", None)
    resolved_state = getattr(resolved, "state", None)
    if current is resolved or (
        current is not None
        and current_state is not None
        and current_state is resolved_state
        and type(current) is type(resolved)
    ):
        yield current
        return
    token = _ACTIVE_RUNTIME_CONTEXT.set(resolved)
    try:
        yield resolved
    finally:
        _ACTIVE_RUNTIME_CONTEXT.reset(token)


@contextlib.contextmanager
def isolated_runtime_context():
    """Allocate a fresh isolated ``RuntimeState`` and bind it for the scope."""
    bound = ActiveRuntimeContext.from_runtime_context(RuntimeState())
    token = _ACTIVE_RUNTIME_CONTEXT.set(bound)
    try:
        yield bound
    finally:
        _ACTIVE_RUNTIME_CONTEXT.reset(token)
