from __future__ import annotations

import logging
from typing import Callable, Dict, List

from astrolabe.design.operations import OperationOwner


MutatorFactory = Callable[..., object]

# Lightweight startup metadata, checked against every built-in factory below.
_STRUCTURE_INITIALIZATION_MUTATORS = frozenset({
    "ligandmpnn", "grouped_ligandmpnn",
})


class DuplicateMutatorRegistrationError(ValueError):
    """Two registrations declare the same mutator name."""


class MutatorRegistry(OperationOwner):
    """Registry for mutator factories keyed by mutator `_type` (case-insensitive)."""

    _registry: Dict[str, MutatorFactory] = {}

    @staticmethod
    def _key(name: str) -> str:
        return str(name).strip().lower()

    @classmethod
    def register(
        cls,
        name: str,
        factory: MutatorFactory,
        *,
        override: bool = False,
    ) -> None:
        key = cls._key(name)
        previous = cls._registry.get(key)
        if previous is not None and previous is not factory:
            if not override:
                raise DuplicateMutatorRegistrationError(
                    f"Mutator {key!r} is already registered by "
                    f"{getattr(previous, '__module__', '')}."
                    f"{getattr(previous, '__qualname__', type(previous).__name__)}; "
                    f"cannot register {getattr(factory, '__module__', '')}."
                    f"{getattr(factory, '__qualname__', type(factory).__name__)} "
                    "without override=True"
                )
            logging.debug(
                "Overriding mutator factory for %s: %s -> %s",
                key,
                getattr(previous, "__name__", type(previous).__name__),
                getattr(factory, "__name__", type(factory).__name__),
            )
        cls._registry[key] = factory
        logging.debug(
            "Registered mutator factory: %s -> %s",
            key,
            getattr(factory, "__name__", type(factory).__name__),
        )

    @classmethod
    def get(cls, name: str) -> MutatorFactory:
        key = cls._key(name)
        if key not in cls._registry:
            raise KeyError(f"Mutator type '{name}' not found in registry")
        return cls._registry[key]

    @classmethod
    def list_available(cls) -> List[str]:
        return sorted(cls._registry.keys())

    @classmethod
    def supports_structure_initialization(cls, name: str, options=None) -> bool:
        """Read the effective variant's capability without loading native models."""
        key = cls._key(name)
        if key == "mpnn":
            from astrolabe.config.mutator_config import mpnn_mutator_variant

            key = mpnn_mutator_variant(options or {})
            # LogitMPNN inherits LigandMPNN's initial sequence design method
            # and capability; the tied ProteinMPNN variant explicitly opts out.
            if key == "mpnn_logits":
                key = "ligandmpnn"
        if key in cls._registry:
            return bool(getattr(cls._registry[key], "initialization_from_structure", False))
        return key in _STRUCTURE_INITIALIZATION_MUTATORS

    @classmethod
    def build_operation(cls, name: str, *, alias: str, options: dict, context):
        from astrolabe.design.native_registry import build_mutator_operation

        return build_mutator_operation(
            cls,
            name,
            alias=alias,
            options=options,
            context=context,
        )


def register_mutator_factory(
    name: str,
    *,
    initialization_from_structure: bool = False,
    override: bool = False,
):
    """Decorator to register a mutator factory under a given `_type`."""

    def decorator(factory: MutatorFactory) -> MutatorFactory:
        if getattr(factory, "__module__", None) == "astrolabe.mutators.base":
            expected = MutatorRegistry._key(name) in _STRUCTURE_INITIALIZATION_MUTATORS
            if initialization_from_structure != expected:
                raise ValueError(
                    f"Mutator {name!r} initialization_from_structure declaration "
                    "does not match registry startup metadata"
                )
        factory.initialization_from_structure = initialization_from_structure
        MutatorRegistry.register(name, factory, override=override)
        return factory

    return decorator
