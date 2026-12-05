from __future__ import annotations

import importlib.util
import hashlib
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "install.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("_test_gh_bootstrap", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_fake_conda_records(module, root: Path, specs) -> None:
    env_root = root / "envs" / module.APPTAINER_BOOTSTRAP_ENV
    conda_meta = env_root / "conda-meta"
    conda_meta.mkdir(parents=True, exist_ok=True)
    (conda_meta / "history").write_text("fake transaction\n", encoding="utf-8")
    for spec in specs:
        name, _separator, version = spec.partition("=")
        (conda_meta / f"{name}-{version}-fake_0.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "version": version,
                    "build": "fake_0",
                    "build_number": 0,
                    "channel": "conda-forge",
                    "subdir": "linux-64",
                    "sha256": "0" * 64,
                    "url": (
                        "https://conda.anaconda.org/conda-forge/linux-64/"
                        f"{name}-{version}-fake_0.conda"
                    ),
                }
            ),
            encoding="utf-8",
        )


def _materialize_fake_apptainer_tiers(module, cmd) -> None:
    root = Path(cmd[cmd.index("--root-prefix") + 1])
    env_root = root / "envs" / module.APPTAINER_BOOTSTRAP_ENV
    installed_specs = []
    if any(spec in cmd for spec in module.APPTAINER_RUNTIME_PACKAGES):
        installed_specs.extend(module.APPTAINER_RUNTIME_PACKAGES)
        for name in ("apptainer", "squashfuse"):
            executable = env_root / "bin" / name
            executable.parent.mkdir(parents=True, exist_ok=True)
            executable.write_text("#!/bin/sh\n", encoding="utf-8")
            executable.chmod(0o755)
    if any(spec in cmd for spec in module.APPTAINER_BUILD_PACKAGES):
        installed_specs.extend(module.APPTAINER_BUILD_PACKAGES)
        for name in ("meson", "ninja"):
            executable = env_root / "bin" / name
            executable.parent.mkdir(parents=True, exist_ok=True)
            executable.write_text("#!/bin/sh\n", encoding="utf-8")
            executable.chmod(0o755)
        capability = env_root / "include" / "sys" / "capability.h"
        capability.parent.mkdir(parents=True, exist_ok=True)
        capability.write_text("/* stub */\n", encoding="utf-8")
        for name in ("setcap", "getcap"):
            executable = env_root / "sbin" / name
            executable.parent.mkdir(parents=True, exist_ok=True)
            executable.write_text("#!/bin/sh\n", encoding="utf-8")
            executable.chmod(0o755)
    _write_fake_conda_records(module, root, installed_specs)


























def test_missing_manual_resource_fails_before_any_install_side_effect(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script_module()
    side_effects = []
    monkeypatch.setattr(
        module,
        "_run",
        lambda *args, **kwargs: side_effects.append(("run", args, kwargs)),
    )
    monkeypatch.setattr(
        module,
        "_download_public_assets",
        lambda **kwargs: side_effects.append(("download", kwargs)),
    )
    monkeypatch.setattr(
        module,
        "_detect_apptainer",
        lambda *args, **kwargs: side_effects.append(("apptainer", args, kwargs)) or "/usr/bin/apptainer",
    )

    with pytest.raises(SystemExit, match="RF3/RFD3 repository"):
        module.main(
            [
                "--root",
                str(tmp_path / "root"),
                "--software",
                "rf3",
                "--download-assets",
                "--skip-import-smoke",
                "--skip-doctor",
            ]
        )

    assert side_effects == []




def test_skip_build_rejects_metadata_free_sif_before_runtime_setup(
    tmp_path: Path,
) -> None:
    module = _load_script_module()
    sif = tmp_path / "image.sif"
    sif.write_bytes(b"x" * 1_000_000)
    af3 = tmp_path / "af3"
    af3.mkdir()

    with pytest.raises(SystemExit, match="adjacent schema-v5 build metadata"):
        module.main(
            [
                "--root",
                str(tmp_path / "root"),
                "--sif",
                str(sif),
                "--software",
                "alphafold3",
                "--af3-weights",
                str(af3),
                "--skip-build",
                "--skip-submodules",
            ]
        )

    assert not Path(str(sif) + ".sha256").exists()




def test_bootstrapped_apptainer_requires_site_uidmap_helpers(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script_module()

    commands = []

    def fake_which(name: str) -> str | None:
        if name == "micromamba":
            return "/bin/sh"
        return None

    def fake_run(cmd, *, cwd=None, dry_run=False):
        commands.append((cmd, cwd, dry_run))
        if cmd[:2] == ["/bin/sh", "create"]:
            _materialize_fake_apptainer_tiers(module, cmd)

    monkeypatch.setattr(module.shutil, "which", fake_which)
    monkeypatch.setattr(module, "_run", fake_run)
    monkeypatch.setattr(module, "_missing_uidmap_helpers", lambda: ("newuidmap", "newgidmap"))

    af3 = tmp_path / "af3"
    af3.mkdir()

    try:
        module.main(
            [
                "--profile",
                "ty2",
                "--root",
                str(tmp_path / "root"),
                "--software",
                "autodock-vina",
                "--af3-weights",
                str(af3),
                "--skip-submodules",
                "--skip-import-smoke",
                "--skip-doctor",
                "--fakeroot",
            ]
        )
    except SystemExit as exc:
        text = str(exc)
        assert "newuidmap" in text
        assert "newgidmap" in text
        assert "--apptainer-bin" in text
        assert "--remote" in text
        assert "--skip-build" in text
        assert "--sif <path>" in text
    else:
        raise AssertionError("bootstrapped Apptainer should fail without uidmap helpers")

    assert any(cmd[0][:2] == ["/bin/sh", "create"] for cmd in commands)
    create_cmd = next(cmd[0] for cmd in commands if cmd[0][:2] == ["/bin/sh", "create"])
    assert all(package in create_cmd for package in module.APPTAINER_BUILD_PACKAGES)
    assert not any(
        any(str(part).endswith("apptainer_build.py") for part in cmd[0])
        for cmd in commands
    )
