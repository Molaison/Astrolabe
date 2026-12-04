from __future__ import annotations

from pathlib import Path

import pytest

from astrolabe.evaluators import utils


@pytest.fixture
def patched_vendor(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setattr(utils, "__file__", str(tmp_path / "astrolabe/evaluators/utils.py"))
    vendor = tmp_path / "vendor/alphafold2"
    _write_af2_source(vendor, "def model(initial_prev_pos): pass\n")
    return vendor


def _write_af2_source(root: Path, module_source: str) -> None:
    common = root / "alphafold/common"
    common.mkdir(parents=True)
    (common / "protein.py").touch()
    model = root / "alphafold/model"
    model.mkdir()
    (model / "modules.py").write_text(module_source, encoding="utf-8")


def test_weights_only_data_dir_uses_installed_vendor(tmp_path: Path, patched_vendor: Path) -> None:
    weights = tmp_path / "weights"
    (weights / "params").mkdir(parents=True)
    assert utils._resolve_alphafold2_import_root(weights) == patched_vendor


def test_resolve_alphafold2_import_root_prefers_vendor_with_initial_guess_patch(
    tmp_path: Path, patched_vendor: Path,
) -> None:
    repo_root = tmp_path / "external_af2_repo"
    _write_af2_source(repo_root, "def model_without_initial_guess_patch(): pass\n")

    resolved = utils._resolve_alphafold2_import_root(repo_root)

    assert resolved == patched_vendor
