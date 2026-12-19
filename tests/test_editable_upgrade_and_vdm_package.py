"""Regression checks for existing console wrappers and optional sampler builds."""

import importlib.util
import sys
from types import SimpleNamespace


def test_existing_editable_console_script_delegates_to_canonical_main():
    # pip-generated scripts keep their original import until a reinstall.
    from astrolabe.launcher import main
    from astrolabe.cli.launcher import main as current

    assert main is current


def test_unbundled_vdm_build_points_to_compatible_install(tmp_path, monkeypatch):
    from astrolabe.config.backend_startup import validate_backend_settings

    # Older builds identify as 0.2.0 too. A separate Designer tree cannot
    # provide the package-relative imports used by the new engine.
    package = tmp_path / "vdm_design"
    package.mkdir()
    legacy = tmp_path / "legacy" / "vdm_core"
    legacy.mkdir(parents=True)
    (legacy / "sample_vdm_with_anchor_ligand_polars_cg_first.py").write_text("--defer_clashes")
    atom_map = tmp_path / "map.json"
    atom_map.write_text("{}")
    original = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec",
        lambda name, *args, **kwargs: (
            SimpleNamespace(submodule_search_locations=[str(package)])
            if name == "vdm_design" else original(name, *args, **kwargs)
        ),
    )
    errors = validate_backend_settings(
        "mutator", "vdm_ligand",
        dict(python_bin=sys.executable, repo_path=str(legacy.parent), database_path=str(tmp_path),
             cg_atommap=str(atom_map), interaction_validation={"mode": "fast_physical"}),
        path="mutator.vdm", check_paths=True,
    )
    assert any("missing vdm_core/" in error and "vdm-design[sampler]" in error for error in errors)
