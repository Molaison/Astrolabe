from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from astrolabe.mutators.runtime_stages import mutator_kernel_handler
from astrolabe.mutators.wrappers.dynamicmpnn_multichain import FACTORY as MULTICHAIN_FACTORY


DYNAMICMPNN_DAEMON_FACTORY = (
    "astrolabe.mutators.wrappers.native_dynamicmpnn:create_handler"
)


def _resolve_callable(path: str) -> Any:
    module_name, separator, attr_path = str(path).strip().partition(":")
    if not separator:
        module_name, _, attr_path = str(path).strip().rpartition(".")
    if not module_name or not attr_path:
        raise ValueError(
            "DynamicMPNN backend_factory must use 'module:callable' or "
            "'module.callable'."
        )
    value: Any = importlib.import_module(module_name)
    for part in attr_path.split("."):
        value = getattr(value, part)
    if not callable(value):
        raise TypeError(f"DynamicMPNN backend_factory is not callable: {path!r}")
    return value


def _load_backend(settings: dict[str, Any]):
    factory_path = str(settings.get("backend_factory") or "").strip()
    if not factory_path:
        raise ValueError(
            "DynamicMPNN daemon execution requires backend_factory."
        )
    factory_settings = {
        key: value for key, value in settings.items() if not key.startswith("_")
    }
    backend = _resolve_callable(factory_path)(factory_settings)
    infer = getattr(backend, "infer", None)
    if infer is not None and not callable(infer):
        raise TypeError("DynamicMPNN resident backend infer attribute is not callable.")
    if infer is None and not callable(backend):
        raise TypeError(
            "DynamicMPNN backend_factory must return a callable or an object "
            "with infer(manifest=..., features=...)."
        )

    def run(request: Mapping[str, Any]):
        if set(request) != {"manifest", "features"}:
            raise ValueError(
                "DynamicMPNN daemon request must contain exactly manifest and features."
            )
        kwargs = {
            "manifest": request["manifest"],
            "features": request["features"],
        }
        return infer(**kwargs) if infer is not None else backend(**kwargs)

    metadata = {
        "backend": "dynamicmpnn",
        "residency": "unknown",
        "device": str(getattr(backend, "device", "unknown")),
        "implementation": "Alex-Abrudan/DynamicMPNN",
        "backend_factory": factory_path,
        "resident_backend_type": type(backend).__qualname__,
    }
    if factory_path in {MULTICHAIN_FACTORY, MULTICHAIN_FACTORY.replace(":", ".")}:
        metadata.update(residency="resident_model", explicit_seed_only=True)
    return run, metadata


def kernel_handler(settings, loader, *, torch_device=None):
    # Preserve the existing adapter seam used by CPU wiring checks.
    return mutator_kernel_handler(settings, loader, backend="dynamicmpnn",
                                  residency="unknown", torch_device=torch_device)


def create_handler(settings: dict[str, Any]):
    if settings.get("backend_factory") in {MULTICHAIN_FACTORY, MULTICHAIN_FACTORY.replace(":", ".")}:
        return mutator_kernel_handler(
            settings, _load_backend, backend="dynamicmpnn",
            torch_device=settings.get("torch_device"), residency="resident_model",
        )
    return kernel_handler(
        settings,
        _load_backend,
        torch_device=settings.get("torch_device"),
    )
