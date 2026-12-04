from __future__ import annotations

import logging
from typing import Callable, Dict, List

from astrolabe.design.operations import OperationOwner


MutatorFactory = Callable[..., object]


class MutatorRegistry(OperationOwner):
    """Registry for mutator factories keyed by mutator `_type` (case-insensitive)."""

    _registry: Dict[str, MutatorFactory] = {}

    @staticmethod
    def _key(name: str) -> str:
        return str(name).strip().lower()

    @classmethod
    def register(cls, name: str, factory: MutatorFactory) -> None:
        key = cls._key(name)
        previous = cls._registry.get(key)
        if previous is not None and previous is not factory:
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
            from astrolabe.mutator_config import mpnn_mutator_variant

            key = mpnn_mutator_variant(options or {})
            # LogitMPNN inherits LigandMPNN's initial sequence design method
            # and capability; the tied ProteinMPNN variant explicitly opts out.
            if key == "mpnn_logits":
                key = "ligandmpnn"
        if key in cls._registry:
            return bool(getattr(cls._registry[key], "initialization_from_structure", False))
        # Match startup's source-based inventory until first-party factories
        # are imported. The decorator is the declaration, not a second list.
        import ast
        from pathlib import Path

        tree = ast.parse(Path(__file__).with_name("base.py").read_text())
        for node in tree.body:
            for decorator in getattr(node, "decorator_list", ()):
                if (isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name)
                        and decorator.func.id == "register_mutator_factory" and decorator.args
                        and isinstance(decorator.args[0], ast.Constant)
                        and cls._key(decorator.args[0].value) == key):
                    return any(keyword.arg == "initialization_from_structure"
                               and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
                               for keyword in decorator.keywords)
        return False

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


def register_mutator_factory(name: str, *, initialization_from_structure: bool = False):
    """Decorator to register a mutator factory under a given `_type`."""

    def decorator(factory: MutatorFactory) -> MutatorFactory:
        factory.initialization_from_structure = initialization_from_structure
        MutatorRegistry.register(name, factory)
        return factory

    return decorator
