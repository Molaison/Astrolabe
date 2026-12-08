"""Translate daemon provider configuration into pinned runtime activation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass, replace
import json
import os
from pathlib import Path
from typing import Any, Literal

from astrolabe.evaluators.backend_catalog import get_backend
from astrolabe.evaluators.optimized_backends import (
    KitSelection,
    OptimizedBackendError,
    UnsupportedActivationError,
    UnknownBackendError,
    activate_provider,
    build_kit_selection,
)


PROVIDER_ENV = "ASTROLABE_MODEL_PROVIDERS"
PROVIDER_REQUEST_KEY = "_provider_request"


class ProviderRuntimeError(OptimizedBackendError):
    """Provider configuration or child activation is invalid."""


class ProviderConfigError(ProviderRuntimeError):
    """The declarative provider configuration is malformed."""


ProviderName = Literal["native", "anthropic"]


@dataclass(frozen=True)
class ProviderConfig:
    provider: ProviderName
    mode: str
    model_variant: str | None = None
    kit_root: str | None = None


def validate_staged_esmfold2_provider(model_name: str, options) -> None:
    """Diagnose an explicit provider request before scientific work is issued."""
    from astrolabe.runtime.model_daemon import DaemonSpec

    spec = DaemonSpec(
        backend="esmfold2", factory="",
        settings={"identity": {**options, "requested_model_name": model_name}},
    )
    config = _provider_config(spec)
    if config is not None and config.provider == "anthropic":
        config = _resolve_model_provider_config(spec, config)
        selection = build_kit_selection(
            spec.backend, config.mode, config.model_variant, kit_root=config.kit_root
        )
        _require_daemon_capability(selection)
    elif config is not None:
        _validate_native_config(config, spec.backend)
    _require_esmfold2_owned_mode(os.environ)


def _require_esmfold2_owned_mode(environment):
    mode = environment.get("ESMFOLD2_OPT", "").strip().lower()
    if mode not in {"", "off"}:
        raise UnsupportedActivationError(
            f"ESMFold2 requested kit mode {mode!r} through ESMFOLD2_OPT; "
            f"select it through {PROVIDER_ENV} so the worker can verify the loaded model"
        )
    if environment.get("ESMFOLD2_OPT_FORCE", "").strip() not in {"", "0"}:
        raise ProviderConfigError("ESMFold2 exact cannot bypass stock pins with ESMFOLD2_OPT_FORCE")


def uses_opendde_served_runner() -> bool:
    from astrolabe.runtime.model_daemon import DaemonSpec

    config = _provider_config(DaemonSpec(backend="opendde", factory="", settings={}))
    return config is not None and config.provider == "anthropic"


def _validate_opendde_served(config, options):
    if config.mode not in {"off", "exact"}:
        raise ProviderConfigError("The OpenDDE served runner supports provider modes 'off' and 'exact'")
    if options.get("execution_mode", "daemon") != "daemon":
        raise ProviderConfigError("The OpenDDE served runner requires daemon execution")
    if options.get("model_name", "opendde_v1") != "opendde_v1":
        raise ProviderConfigError("The OpenDDE served runner requires model_name='opendde_v1'")
    if (options.get("foldcp_mode", "single") != "single"
            or int(options.get("foldcp_size_dp", 1)) != 1
            or int(options.get("foldcp_size_cp", 1)) != 1
            or options.get("foldcp_devices")):
        raise ProviderConfigError("The OpenDDE served runner requires single-device FoldCP settings")


def _validate_opendde_v2_served(config, options):
    if config is not None:
        if config.provider != "native":
            raise ProviderConfigError("opendde_v2 requires the native provider; the Anthropic kit is pinned to v1")
        _validate_native_config(config, "opendde")
    if options.get("execution_mode", "daemon") != "daemon":
        raise ProviderConfigError("opendde_v2 requires execution_mode='daemon'")
    kernel = (options.get("execution_env") or {}).get(
        "OPENDDE_KERNEL", os.environ.get("OPENDDE_KERNEL", ""),
    )
    if str(kernel).strip().lower() not in {"", "auto", "0"}:
        raise ProviderConfigError(
            f"opendde_v2 requires OPENDDE_KERNEL=0 for stock inference; got {kernel!r}"
        )
    if (options.get("foldcp_mode", "single") != "single"
            or options.get("foldcp_size_dp", 1) not in (1, "1")
            or options.get("foldcp_size_cp", 1) not in (1, "1")
            or options.get("foldcp_devices") or options.get("foldcp_metrics_jsonl")):
        raise ProviderConfigError("OpenDDE 2.0.0 removed FoldCP; opendde_v2 does not accept FoldCP controls")
    checkpoint = options.get("load_checkpoint_path")
    if checkpoint not in (None, "", "???") and (
        not isinstance(checkpoint, (str, os.PathLike)) or Path(checkpoint).name != "opendde_v2.pt"
    ):
        raise ProviderConfigError("opendde_v2 supports only the released general-purpose opendde_v2.pt")


def validate_evaluator_provider(backend, options):
    """Reject unsupported providers and signal when OpenDDE uses the served route."""
    from astrolabe.runtime.model_daemon import DaemonSpec

    if backend == "esmfold2":
        from astrolabe.core.component_contracts import ESMFOLD2_DEFAULT_MODEL

        validate_staged_esmfold2_provider(options.get("model_name") or ESMFOLD2_DEFAULT_MODEL, options)
        return
    configured_env = options.get("execution_env") or {}
    if not isinstance(configured_env, Mapping):
        raise ProviderConfigError("Evaluator execution_env must be a mapping")
    if backend == "rf3" and PROVIDER_ENV in configured_env:
        raise ProviderConfigError(f"Set RF3 provider policy through the process {PROVIDER_ENV}")
    spec = DaemonSpec(backend=backend, factory="", settings={"config": options}, env=configured_env)
    config = _provider_config(spec)
    if backend == "opendde" and options.get("model_name") == "opendde_v2":
        _validate_opendde_v2_served(config, options)
        return True
    if config is None:
        return
    if config.provider == "native":
        _validate_native_config(config, backend)
        return
    if config.mode == "off" and backend != "opendde":
        return
    selection = build_kit_selection(
        backend, config.mode, config.model_variant, kit_root=config.kit_root, verify_source=False,
    )
    _require_daemon_capability(selection)
    if backend == "opendde":
        _validate_opendde_served(config, options)
        return True
    execution = (options.get("execution_mode") or options.get("execution")
                 or os.environ.get("ASTROLABE_MODEL_EXECUTION", "daemon"))
    if backend == "rf3" and not options.get("python_bin") and execution == "in_process":
        raise ProviderConfigError("RF3 exact requires the kit's patched worker interpreter")
    if backend in {"protenix", "chai1"} and execution != "daemon":
        raise ProviderConfigError(f"{backend} exact requires daemon execution")
    if backend == "protenix":
        _require_protenix_v2(options)


def prepare_provider_spec(spec: Any) -> Any:
    """Validate provider selection and prepare child startup without activating it."""
    if getattr(spec, "backend", None) == "esmfold2":
        _require_esmfold2_owned_mode({**os.environ, **(getattr(spec, "env", None) or {})})
    config = _provider_config(spec)
    if config is None:
        return spec

    config = _resolve_model_provider_config(spec, config)
    backend = _backend_name(getattr(spec, "backend", None))
    if backend == "opendde" and spec.settings.get("model_name") == "opendde_v2":
        _validate_opendde_v2_served(config, spec.settings)
    if config.provider == "anthropic":
        if backend in {"rf3", "chai1"} and config.mode not in {"off", "exact"}:
            raise ProviderConfigError(f"The resident {backend} evaluator only supports kit mode 'exact'")
        if backend == "protenix" and config.mode != "off":
            _require_protenix_v2(spec.settings.get("config") or {})
    if config.provider == "native":
        _validate_native_config(config, backend)
        request = _native_request(backend)
        startup_env: dict[str, str] = {}
    else:
        if backend == "opendde":
            _validate_opendde_served(config, spec.settings)
        selection = build_kit_selection(
            backend,
            config.mode,
            config.model_variant,
            kit_root=config.kit_root,
            verify_source=False,
        )
        startup_env = dict(selection.env)
        if selection.activation_api.owner == "model_loader":
            # A .pth autoload may import CUDA ahead of the worker's load
            # lease. This provider is activated explicitly by the loader.
            variable = selection.activation_api.startup_env
            configured = (getattr(spec, "env", None) or {}).get(variable, os.environ.get(variable, ""))
            if str(configured).strip().lower() not in {"", "off"}:
                raise ProviderConfigError(f"Select {backend} through {PROVIDER_ENV}, not {variable}")
            _require_exact_without_overrides(selection, {**os.environ, **(getattr(spec, "env", None) or {})})
            startup_env[variable] = ""
        if backend == "chai1":
            configured_env = {**os.environ, **(getattr(spec, "env", None) or {})}
            deterministic = configured_env.get("CHAI_DETERMINISTIC", "").strip()
            if deterministic not in {"", "0", "1"}:
                raise ProviderConfigError("CHAI_DETERMINISTIC must be 0 or 1")
            if deterministic == "1":
                startup_env.update(
                    CHAI_DETERMINISTIC="1",
                    CHAI_JIT_PROFILING_OFF=configured_env.get("CHAI_JIT_PROFILING_OFF", "1"),
                    CUBLAS_WORKSPACE_CONFIG=configured_env.get("CUBLAS_WORKSPACE_CONFIG", ":4096:8"),
                )
        if backend == "opendde":
            # The pinned served kit uses this stock LayerNorm in both modes.
            configured_env = {**os.environ, **(getattr(spec, "env", None) or {})}
            startup_env["LAYERNORM_TYPE"] = configured_env.get("LAYERNORM_TYPE") or "fast_layernorm"
            knobs = {
                flag: spec.settings.get(key, "auto")
                for flag, key in (("triatt_kernel", "triangle_attention"),
                                  ("trimul_kernel", "triangle_multiplicative"))
                if spec.settings.get(key, "auto") != "auto"
            }
            startup_env["ODDE_STOCK_KNOBS"] = (
                ",".join(f"{flag}={value}" for flag, value in knobs.items())
                if selection.mode == "exact" else ""
            )
        request = _selection_request(config, selection)

    settings = dict(getattr(spec, "settings", None) or {})
    settings[PROVIDER_REQUEST_KEY] = request
    environment = dict(getattr(spec, "env", None) or {})
    environment.update(startup_env)
    changes: dict[str, Any] = {
        "settings": settings,
        "env": environment,
    }
    if hasattr(spec, "provider"):
        changes["provider"] = _config_mapping(config)
    return replace(spec, **changes)


def activate_child_provider(spec: Any) -> dict[str, Any] | None:
    """Activate one prepared provider before the child imports its model factory."""
    request = _prepared_request(spec)
    config = _provider_config(spec)
    if config is None:
        if request is None:
            backend = _backend_name(getattr(spec, "backend", None))
            return _activation_event(
                backend=backend,
                provider="native",
                kit=None,
                mode="off",
                revision=None,
                model_identity=f"astrolabe-native:{backend}",
                state="native",
                active=False,
                report={},
            )
        config = _config_from_request(request)

    backend = _backend_name(getattr(spec, "backend", None))
    if config.provider == "native":
        _validate_native_config(config, backend)
        expected = _native_request(backend)
        if request is None:
            raise ProviderConfigError(
                "explicit native provider must pass through prepare_provider_spec "
                "before child activation"
            )
        _require_request_match(request, expected)
        return _activation_event(
            backend=backend,
            provider="native",
            kit=None,
            mode="off",
            revision=None,
            model_identity=expected["model_identity"],
            state="native",
            active=False,
            report={},
        )

    selection = build_kit_selection(
        backend,
        config.mode,
        config.model_variant,
        kit_root=config.kit_root,
        verify_source=True,
    )
    expected = _selection_request(config, selection)
    if request is None:
        raise ProviderConfigError(
            "Anthropic provider must pass through prepare_provider_spec before "
            "child activation"
        )
    _require_request_match(request, expected)
    _require_daemon_capability(selection)
    if selection.activation_api.owner == "model_loader" and (
        selection.mode != "off" or backend == "opendde"
    ):
        return None
    return _activate_selection(config, selection)


def load_with_model_provider(backend, settings, load, configure=None):
    """Bind a loader-owned provider to this model inside the load lease.

    The child publishes the returned attestation in its normal model metadata.
    A request for a kit never returns the unbound model after a refusal.
    """
    request = settings.get(PROVIDER_REQUEST_KEY)
    if request is None or request.get("provider") != "anthropic":
        return load(), None
    if request.get("mode") == "off" and backend != "opendde":
        return load(), None
    config = _config_from_request(request)
    selection = build_kit_selection(
        backend, config.mode, config.model_variant, kit_root=config.kit_root,
    )
    _require_request_match(request, _selection_request(config, selection))
    _require_daemon_capability(selection)
    _require_exact_without_overrides(selection, os.environ)
    if selection.activation_api.owner != "model_loader":
        raise ProviderConfigError(f"{backend} has no model-loader activation contract")
    if selection.mode == "off":
        return load(), _activate_selection(config, selection)
    loaded = []

    def bind_model(kit):
        model = load()
        if configure is not None:
            configure(kit, model)
        loaded.append(model)

    report = _activate_selection(config, selection, bind_model=bind_model)
    return loaded[0], report


def assert_provider_attestation(request, result):
    """Require a response from the configured provider, not a stale native owner."""
    provenance = result.get("provenance") if isinstance(result, Mapping) else None
    if (not isinstance(provenance, Mapping)
            or result.get("active") is not True
            or any(provenance.get(key) != request[key]
                   for key in ("backend", "provider", "kit", "mode", "revision", "model_identity"))):
        raise ProviderRuntimeError("Evaluator response does not attest its requested exact provider")


def _require_exact_without_overrides(selection, environment):
    if selection.mode != "exact":
        return
    force = f"{selection.activation_api.startup_env}_FORCE"
    if str(environment.get(force, "")).strip() not in {"", "0"}:
        raise ProviderConfigError(f"{selection.spec.backend} exact cannot bypass its kit pins with {force}")
    if str(environment.get("MODEL_OPT_LEVERS_OFF", "")).strip():
        raise ProviderConfigError(f"{selection.spec.backend} exact cannot disable kit levers")


def _activate_selection(config, selection, *, bind_model=None):
    report = activate_provider(selection, bind_model=bind_model)
    if selection.mode != "off" and not report.active:
        raise UnsupportedActivationError(
            f"{selection.spec.backend} returned an inactive provider report; "
            "the daemon will not fall back"
        )
    return _activation_event(
        backend=selection.spec.backend,
        provider="anthropic",
        kit=report.kit,
        mode=report.mode,
        revision=report.revision,
        model_identity=report.model_identity,
        state=report.state,
        active=report.active,
        report=_jsonable(dict(report.provider_report)),
        activation_api=report.activation_api,
        kit_root=config.kit_root,
    )


def esmfold2_exact_variant(model_name, mode="exact"):
    variants = {"biohub/ESMFold2": "full_msa", "biohub/ESMFold2-Fast": "fast"}
    if model_name not in variants:
        raise ProviderConfigError(
            f"The ESMFold2 exact kit is qualified only for the 2.0 models, not {model_name!r}; "
            "select the native provider for 2.1"
        )
    if mode != "exact":
        raise ProviderConfigError("The staged ESMFold2 evaluator only supports kit mode 'exact'")
    return variants[model_name]


def _resolve_model_provider_config(spec, config):
    if (getattr(spec, "backend", None) != "esmfold2" or config.provider != "anthropic"
            or config.mode == "off"):
        return config
    identity = (getattr(spec, "settings", None) or {}).get("identity", {})
    model_name = identity.get("requested_model_name")
    variant = esmfold2_exact_variant(model_name, config.mode)
    if identity.get("kernel_backend") != "fused" or identity.get("chunk_size") is not None:
        raise ProviderConfigError(
            "ESMFold2 kit exact is relative to the upstream fused, unchunked baseline; "
            "requires explicit kernel_backend='fused' and chunk_size=null"
        )
    if config.model_variant not in {None, variant}:
        raise ProviderConfigError(
            f"ESMFold2 model {model_name!r} requires exact variant {variant!r}; "
            "the evaluator cannot change its MSA semantics or select other weights"
        )
    return replace(config, model_variant=variant)


def _require_protenix_v2(options):
    if options.get("model_name") != "protenix-v2":
        raise ProviderConfigError(
            "The Protenix v2 kit cannot replace checkpoint preset "
            f"{options.get('model_name')!r}; use the matching native evaluator"
        )


def _provider_config(spec: Any) -> ProviderConfig | None:
    backend = getattr(spec, "backend", None)
    direct = getattr(spec, "provider", None)
    if direct is not None:
        config = _config_for_backend(direct, backend, source="DaemonSpec.provider")
        if config is None:
            raise ProviderConfigError(
                f"DaemonSpec.provider has no entry for backend {backend!r}"
            )
        return config

    environment = os.environ.copy()
    environment.update(
        {
            str(key): str(value)
            for key, value in (getattr(spec, "env", None) or {}).items()
        }
    )
    raw = environment.get(PROVIDER_ENV)
    if raw is None or not str(raw).strip():
        return None
    try:
        value = json.loads(str(raw))
    except json.JSONDecodeError as exc:
        raise ProviderConfigError(
            f"{PROVIDER_ENV} must contain a JSON backend-to-config mapping: {exc}"
        ) from exc
    if not isinstance(value, Mapping):
        raise ProviderConfigError(
            f"{PROVIDER_ENV} must contain a JSON backend-to-config mapping"
        )
    return _config_for_backend(value, backend, source=PROVIDER_ENV)


def _config_for_backend(
    value: Any,
    backend: Any,
    *,
    source: str,
) -> ProviderConfig | None:
    if isinstance(value, ProviderConfig):
        value = asdict(value)
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if not isinstance(value, Mapping):
        raise ProviderConfigError(f"{source} must be a provider config mapping")

    if "provider" in value:
        config_value = value
    else:
        exact = value.get(str(backend))
        canonical: str | None = None
        try:
            canonical = get_backend(str(backend)).name
        except (TypeError, ValueError):
            pass
        config_value = exact if exact is not None else value.get(canonical)
        if config_value is None:
            return None
    if not isinstance(config_value, Mapping):
        raise ProviderConfigError(
            f"{source} entry for backend {backend!r} must be a mapping"
        )
    unknown = set(config_value) - {
        "provider",
        "mode",
        "model_variant",
        "kit_root",
    }
    if unknown:
        raise ProviderConfigError(
            f"{source} provider config has unknown field(s): "
            f"{', '.join(sorted(str(item) for item in unknown))}"
        )
    provider_value = str(config_value.get("provider", "")).strip().lower()
    if provider_value not in {"native", "anthropic"}:
        raise ProviderConfigError(
            f"{source} provider must be 'native' or 'anthropic'; got {provider_value!r}"
        )
    provider: ProviderName = "native" if provider_value == "native" else "anthropic"
    default_mode = "off" if provider == "native" else "exact"
    mode = str(config_value.get("mode", default_mode)).strip().lower()
    variant_value = config_value.get("model_variant")
    if variant_value is not None and (
        not isinstance(variant_value, str) or not variant_value.strip()
    ):
        raise ProviderConfigError(
            f"{source} model_variant must be a non-empty string or null"
        )
    root_value = config_value.get("kit_root")
    if root_value is not None:
        if not isinstance(root_value, (str, os.PathLike)) or not str(root_value).strip():
            raise ProviderConfigError(
                f"{source} kit_root must be a non-empty path string or null"
            )
        root_value = str(Path(root_value).expanduser().resolve())
    return ProviderConfig(
        provider=provider,
        mode=mode,
        model_variant=variant_value.strip() if variant_value else None,
        kit_root=root_value,
    )


def _config_from_request(request: Mapping[str, Any]) -> ProviderConfig:
    fields = {
        key: request[key]
        for key in ("provider", "mode", "model_variant", "kit_root")
        if key in request
    }
    config = _config_for_backend(fields, None, source=PROVIDER_REQUEST_KEY)
    if config is None:
        raise ProviderConfigError(f"{PROVIDER_REQUEST_KEY} has no provider config")
    return config


def _prepared_request(spec: Any) -> Mapping[str, Any] | None:
    settings = getattr(spec, "settings", None)
    if not isinstance(settings, Mapping):
        return None
    raw = settings.get(PROVIDER_REQUEST_KEY)
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ProviderConfigError(f"{PROVIDER_REQUEST_KEY} must be a mapping")
    return raw


def _backend_name(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProviderConfigError("daemon backend must be a non-empty string")
    try:
        return get_backend(value).name
    except ValueError as exc:
        raise UnknownBackendError(str(exc)) from exc


def _validate_native_config(config: ProviderConfig, backend: str) -> None:
    if config.mode != "off":
        raise ProviderConfigError(
            f"native provider for {backend} supports only mode='off'; "
            f"got {config.mode!r}"
        )
    if config.model_variant is not None:
        raise ProviderConfigError(
            f"native provider for {backend} does not accept model_variant"
        )
    if config.kit_root is not None:
        raise ProviderConfigError(
            f"native provider for {backend} does not accept kit_root"
        )


def _native_request(backend: str) -> dict[str, Any]:
    return {
        "backend": backend,
        "provider": "native",
        "kit": None,
        "mode": "off",
        "revision": None,
        "model_identity": f"astrolabe-native:{backend}",
        "model_variant": None,
        "kit_root": None,
        "activation_api": None,
    }


def _selection_request(
    config: ProviderConfig,
    selection: KitSelection,
) -> dict[str, Any]:
    activation_api = asdict(selection.activation_api)
    if activation_api["owner"] == "daemon":
        activation_api.pop("owner")
    return {
        "backend": selection.spec.backend,
        "provider": config.provider,
        "kit": selection.spec.name,
        "mode": selection.mode,
        "revision": selection.revision,
        "model_identity": selection.model_identity,
        "model_variant": config.model_variant,
        "kit_root": config.kit_root,
        "activation_api": activation_api,
    }


def _require_request_match(
    request: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> None:
    required = (
        "backend",
        "provider",
        "kit",
        "mode",
        "revision",
        "model_identity",
        "activation_api",
    )
    mismatched = [
        key
        for key in required
        if _jsonable(request.get(key)) != _jsonable(expected.get(key))
    ]
    if mismatched:
        raise ProviderConfigError(
            "prepared provider request no longer matches the pinned manifest or "
            f"source selection ({', '.join(mismatched)}); rerun provider preparation"
        )


def _require_daemon_capability(selection: KitSelection) -> None:
    api = selection.activation_api
    if (
        api.kind != "library"
        or api.adapter_scope != "exact"
        or not api.daemon_model_compatible
    ):
        raise UnsupportedActivationError(
            f"{selection.spec.backend} cannot use {selection.spec.name} "
            f"{selection.mode} at {selection.revision} in the model worker: {api.note}"
        )


def _activation_event(
    *,
    backend: str,
    provider: str,
    kit: str | None,
    mode: str,
    revision: str | None,
    model_identity: str,
    state: str,
    active: bool,
    report: Mapping[str, Any],
    activation_api: str | None = None,
    kit_root: str | None = None,
) -> dict[str, Any]:
    return _jsonable(
        {
            "active": active,
            "provenance": {
                "backend": backend,
                "provider": provider,
                "kit": kit,
                "mode": mode,
                "revision": revision,
                "model_identity": model_identity,
                "state": state,
                "activation_api": activation_api,
                "kit_root": kit_root,
            },
            "report": dict(report),
        }
    )


def _config_mapping(config: ProviderConfig) -> dict[str, Any]:
    return {
        "provider": config.provider,
        "mode": config.mode,
        "model_variant": config.model_variant,
        "kit_root": config.kit_root,
    }


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    raise ProviderConfigError(
        f"provider activation report is not JSON-compatible: "
        f"{type(value).__name__}"
    )
