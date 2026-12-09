from __future__ import annotations

import json
import importlib.util
import os
import subprocess
import sys
import zipfile
from contextlib import contextmanager
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from astrolabe import __version__

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPORT_SCRIPT = REPO_ROOT / "scripts" / "release" / "export.py"
EXCLUDED_ROOTS = (
    "archive/",
    "build/",
    "container/",
    "docs/",
    "scripts/",
    "tests/",
    "vendor/",
)
CLI_CPU_REQUIREMENTS = {
    "absl-py",
    "biopython",
    "filelock",
    "hydra-core",
    "matplotlib",
    "numpy",
    "omegaconf",
    "prompt-toolkit",
}
MODEL_RUNTIME_REQUIREMENTS = {"torch", "pyrosetta", "alphafold3", "boltz", "protenix", "rdkit"}


@contextmanager
def _chdir(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


@pytest.fixture(scope="module")
def wheel_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from setuptools import build_meta

    out_dir = tmp_path_factory.mktemp("dist")
    source = out_dir / "source"
    subprocess.run([sys.executable, str(EXPORT_SCRIPT), str(source)], check=True)
    for relative in ("config/env/env_local.yaml", "config/d.local.overlay.yaml"):
        (source / relative).write_text("local_only: true\n")
    (source / "config/env/.astrolabe_python_path").write_text("/private/python\n")
    # Setuptools writes its build tree and egg-info in the source checkout.
    with _chdir(source):
        return out_dir / build_meta.build_wheel(str(out_dir))


@pytest.fixture(scope="module")
def wheel_names(wheel_path: Path) -> list[str]:
    with zipfile.ZipFile(wheel_path) as archive:
        return archive.namelist()










def test_public_source_export_has_no_history_and_records_gitlinks(tmp_path: Path) -> None:
    destination = tmp_path / "Astrolabe-0.1.0-public-source"
    subprocess.run(
        [sys.executable, str(EXPORT_SCRIPT), str(destination)],
        cwd=REPO_ROOT,
        check=True,
    )
    export = json.loads((destination / "SOURCE_EXPORT.json").read_text())
    pins = json.loads((destination / "SUBMODULE_PINS.json").read_text())["submodules"]
    scope = export["scope"]
    assert scope["git_history_included"] is False
    assert scope["task_history_included"] is False
    assert scope["submodule_sources_included"] is False
    assert scope["cpu_source_install"] is True
    assert len(pins) == 31
    assert any(item["path"] == "vendor/uplifting-biomolecular-modeling" for item in pins)
    assert (destination / "SOURCE_ARCHIVE_SCOPE.md").is_file()
    assert not (destination / ".git").exists()
    assert not (destination / ".codex-tasks").exists()
    assert not (destination / ".beads").exists()
    proton = destination / "vendor/proton_pottsmpnn"
    provenance = json.loads((proton / "SOURCE_PROVENANCE.json").read_text())
    for source in provenance["files"]:
        assert (proton / source["path"]).is_file()
    for asset in provenance["runtime_assets"]:
        assert not (proton / asset["path"]).exists()
    for patch in provenance["local_patches"]:
        assert (destination / patch).is_file()
    assert not any(path.name.startswith("d.") and path.name.endswith(".overlay.yaml") for path in destination.rglob("*"))

    # The same archive is a model-install source: no public main-repo clone needed.
    spec = importlib.util.spec_from_file_location("archive_installer", destination / "scripts/install.py")
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    installer._prepare_source_archive(dry_run=True)
    assert not (destination / ".git").exists()
    readme = destination / "README.md"
    original = readme.read_bytes()
    readme.write_bytes(original + b"\nlocal edit\n")
    with pytest.raises(SystemExit, match="differs from its manifest: README.md"):
        installer._prepare_source_archive(dry_run=False)
    assert not (destination / ".git").exists()
    readme.write_bytes(original)
    installer._prepare_source_archive(dry_run=False)
    index_before = (destination / ".git/index").read_bytes()
    installer._prepare_source_archive(dry_run=False)
    assert (destination / ".git/index").read_bytes() == index_before
    index = subprocess.check_output(["git", "ls-files", "--stage"], cwd=destination, text=True)
    for pin in pins:
        assert f"160000 {pin['commit']} 0\t{pin['path']}" in index
    assert "\tastrolabe/cli/app.py" in index
    assert not subprocess.check_output(["git", "remote"], cwd=destination, text=True).strip()
    assert subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=destination, capture_output=True).returncode != 0
    subprocess.run(["git", "submodule", "status"], cwd=destination, check=True, capture_output=True)

    spec = importlib.util.spec_from_file_location("archive_builder", destination / "scripts/containers/apptainer_build.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    assert Path("astrolabe/cli/app.py") in builder._tracked_build_context_files(destination)



def test_export_refuses_existing_destination_without_deleting(tmp_path: Path) -> None:
    destination = tmp_path / "existing"
    destination.mkdir()
    marker = destination / "keep.txt"
    marker.write_text("preserve me\n")

    proc = subprocess.run(
        [sys.executable, str(EXPORT_SCRIPT), str(destination)],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
    )

    assert proc.returncode == 2
    assert "destination already exists" in proc.stderr
    assert marker.read_text() == "preserve me\n"
