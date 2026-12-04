from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys
from typing import Any

import pytest

from astrolabe import optimized_backends as optimized
from astrolabe import provider_runtime as runtime


@dataclass
class Spec:
    backend: str
    settings: dict[str, Any]
    env: dict[str, str] | None = None
    provider: dict[str, Any] | None = None


def _provider_map(backend: str, **config: Any) -> str:
    return json.dumps({backend: config})


def _fake_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    manifest = optimized.load_manifest()
    root = tmp_path / "anthropic-kits"
    root.mkdir()
    (root / ".git").mkdir()
    for kit in optimized.kit_names(manifest):
        (root / kit / "opt").mkdir(parents=True)
        (root / kit / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")
        (root / kit / "opt" / "pyproject.toml").write_text(
            "[project]\nname = 'fixture'\n", encoding="utf-8"
        )
    revision = manifest["source"]["revision"]

    def fake_git(_root: Path, *args: str) -> str:
        if args == ("rev-parse", "--show-toplevel"):
            return str(root)
        if args == ("rev-parse", "HEAD"):
            return revision
        raise AssertionError(f"unexpected git arguments: {args}")

    monkeypatch.setattr(optimized, "_git_output", fake_git)
    for name in ("_ACTIVATION_CACHE", "_PROCESS_ACTIVE", "_PROCESS_STATES", "_PROCESS_FAILURES"):
        monkeypatch.setattr(optimized, name, {})
    return root


def test_missing_provider_module_is_actionable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _fake_source(tmp_path, monkeypatch)
    prepared = runtime.prepare_provider_spec(
        Spec(
            "protenix",
            {"config": {"model_name": "protenix-v2"}},
            provider={
                "provider": "anthropic",
                "mode": "exact",
                "kit_root": str(source),
            },
        )
    )

    def missing(name: str) -> Any:
        if name == "protenix_opt":
            raise ModuleNotFoundError("fixture module is absent")
        raise AssertionError(f"unexpected import: {name}")

    monkeypatch.setattr(optimized.importlib, "import_module", missing)

    with pytest.raises(optimized.UnsupportedActivationError, match="not importable"):
        runtime.load_with_model_provider(
            "protenix", prepared.settings, lambda: pytest.fail("missing provider must block model load"),
        )


def test_inactive_report_fails_without_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _fake_source(tmp_path, monkeypatch)
    prepared = runtime.prepare_provider_spec(
        Spec(
            "protenix",
            {"config": {"model_name": "protenix-v2"}},
            provider={
                "provider": "anthropic",
                "mode": "exact",
                "kit_root": str(source),
            },
        )
    )
    from types import SimpleNamespace

    selection = optimized.build_kit_selection("protenix", "exact", kit_root=source)
    module = SimpleNamespace(
        __file__=str(source / selection.spec.name / "opt/protenix_opt.py"),
        enable=lambda mode, *, strict: {"active": False, "mode": mode},
    )
    monkeypatch.setitem(sys.modules, "protenix_opt", module)

    def load():
        pytest.fail("refused provider must not fall back to native model load")

    with pytest.raises(optimized.ActivationNotActiveError, match="did not arm"):
        runtime.load_with_model_provider("protenix", prepared.settings, load)
    with pytest.raises(optimized.ProviderPoisonedError, match="POISONED"):
        runtime.load_with_model_provider("protenix", prepared.settings, load)


def test_source_revision_drift_is_rejected_in_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _fake_source(tmp_path, monkeypatch)
    prepared = runtime.prepare_provider_spec(
        Spec(
            "protenix",
            {"config": {"model_name": "protenix-v2"}},
            provider={
                "provider": "anthropic",
                "mode": "exact",
                "kit_root": str(source),
            },
        )
    )
    monkeypatch.setattr(
        optimized,
        "_git_output",
        lambda _root, *args: str(source)
        if args == ("rev-parse", "--show-toplevel")
        else "0" * 40,
    )

    with pytest.raises(optimized.SourceRevisionMismatchError, match="revision drift"):
        runtime.activate_child_provider(prepared)


def test_changed_provider_semantics_are_rejected_in_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _fake_source(tmp_path, monkeypatch)
    prepared = runtime.prepare_provider_spec(
        Spec(
            "protenix",
            {"config": {"model_name": "protenix-v2"}},
            provider={
                "provider": "anthropic",
                "mode": "exact",
                "kit_root": str(source),
            },
        )
    )
    request = dict(prepared.settings[runtime.PROVIDER_REQUEST_KEY])
    request["model_identity"] = "different-model@different-revision"
    prepared = replace(
        prepared,
        settings={
            **prepared.settings,
            runtime.PROVIDER_REQUEST_KEY: request,
        },
    )

    with pytest.raises(runtime.ProviderConfigError, match="no longer matches"):
        runtime.activate_child_provider(prepared)


@pytest.mark.parametrize("backend", ["esmif", "alphafold3"])
def test_unsupported_or_outside_adapter_is_refused_before_hook(
    backend: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _fake_source(tmp_path, monkeypatch)
    mode = "fast" if backend == "esmif" else "exact"
    variant = "p2" if backend == "alphafold3" else None
    prepared = runtime.prepare_provider_spec(
        Spec(
            backend,
            {},
            provider={
                "provider": "anthropic",
                "mode": mode,
                "model_variant": variant,
                "kit_root": str(source),
            },
        )
    )
    monkeypatch.setattr(
        runtime,
        "activate_provider",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("unsupported adapter reached hook")
        ),
    )

    with pytest.raises(optimized.UnsupportedActivationError):
        runtime.activate_child_provider(prepared)
