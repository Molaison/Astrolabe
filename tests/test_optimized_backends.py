from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from astrolabe.evaluators import optimized_backends as optimized


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fake_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = optimized.load_manifest()
    source = tmp_path / "anthropic-kits"
    source.mkdir()
    (source / ".git").mkdir()
    for kit in optimized.kit_names(manifest):
        (source / kit / "opt").mkdir(parents=True)
        (source / kit / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")
        (source / kit / "opt" / "pyproject.toml").write_text(
            "[project]\nname = 'fixture'\n", encoding="utf-8"
        )

    revision = manifest["source"]["revision"]

    def fake_git(_root: Path, *args: str) -> str:
        if args == ("rev-parse", "--show-toplevel"):
            return str(source)
        if args == ("rev-parse", "HEAD"):
            return revision
        raise AssertionError(f"unexpected git arguments: {args}")

    monkeypatch.setattr(optimized, "_git_output", fake_git)
    for name in ("_ACTIVATION_CACHE", "_PROCESS_ACTIVE", "_PROCESS_STATES", "_PROCESS_FAILURES"):
        monkeypatch.setattr(optimized, name, {})
    return manifest, source






@pytest.mark.parametrize(
    "pinned,levers,diagnostic",
    [(False, ["W1", "W5"], "vendored.*pinned-wheel"), (True, [], "unqualified")],
)
def test_chai_exact_rejects_unqualified_activation(
    fake_source, monkeypatch, pinned, levers, diagnostic,
):
    manifest, source = fake_source
    selection = optimized.build_kit_selection(
        "chai1", "exact", kit_root=source, manifest=manifest, verify_source=False,
    )
    monkeypatch.setitem(
        sys.modules,
        "chai1_opt",
        SimpleNamespace(enable=lambda mode, *, strict: {
            "active": True,
            "mode": mode,
            "levers_applied": levers,
            "pins": {"chai_lab": {"pinned": pinned}},
        }),
    )
    with pytest.raises(optimized.ActivationNotActiveError, match=diagnostic):
        optimized.activate_provider(selection)
