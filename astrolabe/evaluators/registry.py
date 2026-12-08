from __future__ import annotations

from functools import wraps
import logging
import os
from typing import Callable, Dict, List

from astrolabe.design.operations import OperationOwner
from astrolabe.evaluators.contract import CoreExecution, EvaluatorContract


EvaluatorFactory = Callable[..., object]


class EvaluatorRegistry(OperationOwner):
    """Registry for evaluator factories.

    Evaluators often require backend-specific runners and optional dependencies.
    To keep CLI startup fast and allow extension, we register lightweight factory
    callables keyed by evaluator `_type` (case-insensitive).
    """

    _registry: Dict[str, EvaluatorFactory] = {}
    _contracts: Dict[str, EvaluatorContract | None] = {}

    @staticmethod
    def _key(name: str) -> str:
        return str(name).strip().lower()

    @classmethod
    def register(
        cls, name: str, factory: EvaluatorFactory, *,
        contract: EvaluatorContract | None = None,
        _existing: bool = False,
    ) -> None:
        key = cls._key(name)
        if not _existing:
            if (
                not isinstance(contract, EvaluatorContract) or contract.inputs is None
                or contract.execution not in {CoreExecution.DAEMON, CoreExecution.CONTROL}
            ):
                raise ValueError(
                    f"{key}: new evaluator factories must declare input and condition support "
                    "and use daemon execution or a model-free control"
                )
            if key in cls._registry:
                raise ValueError(f"{key}: an evaluator is already registered")
            if contract.execution is CoreExecution.DAEMON and contract.compilation is None:
                raise ValueError(f"{key}: a new model must declare its compilation or fusion strategy")
            factory = _checked_factory(key, factory, contract)
        previous = cls._registry.get(key)
        if previous is not None and previous is not factory:
            logging.debug(
                "Overriding evaluator factory for %s: %s -> %s",
                key,
                getattr(previous, "__name__", type(previous).__name__),
                getattr(factory, "__name__", type(factory).__name__),
            )
        cls._registry[key] = factory
        cls._contracts[key] = contract
        logging.debug(
            "Registered evaluator factory: %s -> %s",
            key,
            getattr(factory, "__name__", type(factory).__name__),
        )

    @classmethod
    def get(cls, name: str) -> EvaluatorFactory:
        key = cls._key(name)
        if key not in cls._registry:
            raise KeyError(f"Evaluator type '{name}' not found in registry")
        return cls._registry[key]

    @classmethod
    def list_available(cls) -> List[str]:
        return sorted(cls._registry.keys())

    @classmethod
    def contract(cls, name: str) -> EvaluatorContract | None:
        cls.get(name)
        return cls._contracts[cls._key(name)]

    @classmethod
    def build_operation(cls, name: str, *, alias: str, options: dict, context):
        from astrolabe.design.native_registry import build_evaluator_operation

        return build_evaluator_operation(
            cls,
            name,
            alias=alias,
            options=options,
            context=context,
        )


def _checked_factory(name: str, factory: EvaluatorFactory, contract: EvaluatorContract):
    @wraps(factory)
    def build(*args, **kwargs):
        from astrolabe.evaluators.base import Evaluator

        evaluator = factory(*args, **kwargs)
        try:
            if not isinstance(evaluator, Evaluator) or evaluator.core_contract != contract:
                raise TypeError(f"{name}: evaluator does not implement its declared contract")
            adapter = type(evaluator)
            if contract.conditions and adapter._project_core_condition is Evaluator._project_core_condition:
                raise TypeError(f"{name}: declared conditions require an adapter projection")
            if contract.execution is CoreExecution.DAEMON:
                from astrolabe.runtime.model_execution import NativeModelClient

                if adapter._evaluate_core_projected is Evaluator._evaluate_core_projected:
                    raise TypeError(f"{name}: daemon evaluators must implement unified output projection")
                daemon = getattr(evaluator, "core_daemon", None)
                if (
                    not isinstance(daemon, NativeModelClient)
                    or daemon.pid is None or daemon.pid == os.getpid()
                ):
                    raise TypeError(f"{name}: a resident NativeModelClient is required")
                lifecycle = daemon.metadata.get("runtime_lifecycle", {})
                if lifecycle.get("stage_contract") != "prepare_complete_model_finalize":
                    raise TypeError(f"{name}: resident model must declare EvaluatorStages")
                if daemon.metadata.get("compilation_strategy") != contract.compilation.value:
                    raise TypeError(f"{name}: ready owner disagrees with the declared compilation strategy")
            return evaluator
        except Exception as error:
            shutdown = getattr(evaluator, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception as cleanup_error:
                    error.add_note(f"{name}: evaluator cleanup failed: {cleanup_error!r}")
            raise

    return build


def register_evaluator_factory(
    name: str, *, contract: EvaluatorContract | None = None, _existing: bool = False
):
    """Decorator to register an evaluator factory under a given `_type`."""

    def decorator(factory: EvaluatorFactory) -> EvaluatorFactory:
        EvaluatorRegistry.register(name, factory, contract=contract, _existing=_existing)
        return factory

    return decorator
