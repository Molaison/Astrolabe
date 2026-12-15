"""vdm_ligand zero-PyRosetta default, external observer opt-in, and unified_catalog contracts."""

from __future__ import annotations

import builtins
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

from omegaconf import OmegaConf
import pytest

import astrolabe
import vdm_design
from astrolabe.config.backend_startup import validate_backend_settings
from astrolabe.config.mutator_config import (
    effective_vdm_ligand_interaction_validation,
    vdm_ligand_uses_builtin_native_adapter,
    vdm_ligand_uses_external_validation,
)
from astrolabe.config.startup_dependencies import StartupDependencyError
from astrolabe.config.startup_validation import validate_startup_config
from astrolabe.mutators.vdm_ligand import VdmLigandMutator
from astrolabe.mutators.vdm_ligand_assets import configured_catalog_files, configured_index
from astrolabe.runtime.runtime_requirements import task_requirements
from astrolabe.runtime.runtime_usage import analyze_runtime_usage, pyrosetta_consumers


def _make_vdm_assets(tmp_path: Path, *, with_sampler: bool = True, with_manifest: bool = True):
    tmp_path.mkdir(parents=True, exist_ok=True)
    python_bin = tmp_path / "python"
    python_bin.write_text("#!/bin/sh\nexit 0\n")
    python_bin.chmod(0o755)
    repo = tmp_path / "repo"
    repo.mkdir()
    if with_sampler:
        sampler = repo / "vdm_core" / "sample_vdm_with_anchor_ligand_polars_cg_first.py"
        sampler.parent.mkdir(parents=True)
        sampler.write_text("# --defer_clashes\n")
    db = tmp_path / "vdm_db"
    (db / "bb_cco").mkdir(parents=True)
    (db / "bb_cco" / "stub.parquet").write_bytes(b"vdm")
    atommap = tmp_path / "cg_atommap.json"
    atommap.write_text(json.dumps({"0_0": {"cg": "bb_cco", "lgd_sel": ["C1", "O1", "C2"]}}))
    unified = tmp_path / "unified_catalog"
    unified.mkdir()
    if with_manifest:
        stub_array = unified / "descriptor_xyz.npy"
        stub_bytes = b"stub-npy-payload"
        stub_array.write_bytes(stub_bytes)
        (unified / "manifest.json").write_text(
            json.dumps({
                "format": "vdm-unified-catalog-v1",
                "files": [{
                    "file": "descriptor_xyz.npy",
                    "bytes": len(stub_bytes),
                    "sha256": hashlib.sha256(stub_bytes).hexdigest(),
                }],
                "entries": {},
            })
        )
    query_groups = tmp_path / "pl_query_groups.json"
    query_groups.write_text(json.dumps({"groups": []}))
    return {
        "python_bin": str(python_bin),
        "repo_path": str(repo),
        "database_path": str(db),
        "cg_atommap": str(atommap),
        "unified_catalog": str(unified),
        "pl_query_groups": str(query_groups),
    }


def _task_cfg(term_overrides: dict) -> dict:
    return {
        "seed": 7,
        "steps": 1,
        "enable_pyrosetta": False,
        "seqs": {"A": "ACDEFGHIKLMNPQRSTVWY", "B": "ATP"},
        "types": {"A": "P", "B": "C"},
        "evaluator": {
            "evaluator_terms": {"eval": {"_type": "dummy"}},
        },
        "mutator": {
            "mutator_terms": {
                "vdm": {
                    "_type": "vdm_ligand",
                    "python_bin": "/usr/bin/python3",
                    "repo_path": "/tmp/repo",
                    "database_path": "/tmp/db",
                    "cg_atommap": "/tmp/map.json",
                    **term_overrides,
                }
            }
        },
        "stages": {
            "default": {
                "evaluator": "eval",
                "mutators": ["vdm"],
                "weighted_score_expression": "0",
                "mutation_num": 1,
            }
        },
    }


def test_vdm_ligand_default_fast_physical_does_not_require_pyrosetta(monkeypatch):
    cfg = _task_cfg({})
    req = task_requirements(cfg, inspect_installation=False)
    assert "vdm_design" in req["required_imports"]
    assert "pyrosetta" not in req["required_imports"]
    assert "molfile_to_params" not in req["required_env_keys"]
    usage = analyze_runtime_usage(cfg)
    assert pyrosetta_consumers(cfg, usage) == []

    fast_cfg = _task_cfg({"interaction_validation": {"mode": "fast_physical", "config": {}}})
    fast_req = task_requirements(fast_cfg, inspect_installation=False)
    assert "vdm_design" in fast_req["required_imports"]
    assert "pyrosetta" not in fast_req["required_imports"]
    assert "molfile_to_params" not in fast_req["required_env_keys"]

    # Startup dependency validation succeeds even when pyrosetta cannot be imported.
    real_import = builtins.__import__

    def _block_pyrosetta(name, *args, **kwargs):
        if name == "pyrosetta" or name.startswith("pyrosetta."):
            raise ModuleNotFoundError("No module named 'pyrosetta'", name="pyrosetta")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "pyrosetta", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_pyrosetta)
    validate_startup_config(OmegaConf.create(cfg), check_dependencies=True, resolve_environment=False)


def test_vdm_ligand_builtin_external_observer_requires_pyrosetta_and_molfile_to_params(monkeypatch):
    validation = {"mode": "external"}
    assert vdm_ligand_uses_external_validation({"interaction_validation": validation}) is True
    assert vdm_ligand_uses_builtin_native_adapter({"interaction_validation": validation}) is True
    cfg = _task_cfg({"interaction_validation": validation})
    req = task_requirements(cfg, inspect_installation=False)
    assert "vdm_design" in req["required_imports"]
    assert "pyrosetta" in req["required_imports"]
    assert "molfile_to_params" in req["required_env_keys"]
    usage = analyze_runtime_usage(cfg)
    assert any("vdm_ligand" in reason for reason in pyrosetta_consumers(cfg, usage))

    real_import = builtins.__import__

    def _block_pyrosetta(name, *args, **kwargs):
        if name == "pyrosetta" or name.startswith("pyrosetta."):
            raise ModuleNotFoundError("No module named 'pyrosetta'", name="pyrosetta")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "pyrosetta", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_pyrosetta)
    with pytest.raises(StartupDependencyError, match="PyRosetta"):
        validate_startup_config(OmegaConf.create(cfg), check_dependencies=True, resolve_environment=False)


@pytest.mark.parametrize("validation", [
    {"mode": "external", "command": ["/custom/python", "-m", "my_worker"]},
    {"command": ["/custom/python", "-m", "my_worker"]},
])
def test_vdm_ligand_custom_external_command_does_not_require_host_pyrosetta(monkeypatch, validation):
    assert vdm_ligand_uses_external_validation({"interaction_validation": validation}) is True
    assert vdm_ligand_uses_builtin_native_adapter({"interaction_validation": validation}) is False
    cfg = _task_cfg({"interaction_validation": validation})
    req = task_requirements(cfg, inspect_installation=False)
    assert "vdm_design" in req["required_imports"]
    assert "pyrosetta" not in req["required_imports"]
    assert "molfile_to_params" not in req["required_env_keys"]
    usage = analyze_runtime_usage(cfg)
    assert pyrosetta_consumers(cfg, usage) == []

    real_import = builtins.__import__

    def _block_pyrosetta(name, *args, **kwargs):
        if name == "pyrosetta" or name.startswith("pyrosetta."):
            raise ModuleNotFoundError("No module named 'pyrosetta'", name="pyrosetta")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "pyrosetta", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_pyrosetta)
    validate_startup_config(OmegaConf.create(cfg), check_dependencies=True, resolve_environment=False)


def test_vdm_ligand_validation_resolution_from_env_and_installed_index(tmp_path, monkeypatch):
    assets = _make_vdm_assets(tmp_path / "env_case", with_sampler=False, with_manifest=True)
    env_file = tmp_path / "env_validation.json"
    env_file.write_text(json.dumps({"mode": "external"}))
    monkeypatch.setenv("VDM_DESIGN_INTERACTION_VALIDATION", str(env_file))

    term = {
        "_type": "vdm_ligand",
        "python_bin": assets["python_bin"],
        "repo_path": str(tmp_path / "nonexistent-placeholder-repo"),
        "database_path": assets["database_path"],
        "cg_atommap": assets["cg_atommap"],
        "unified_catalog": assets["unified_catalog"],
        "pl_query_groups": assets["pl_query_groups"],
    }
    assert effective_vdm_ligand_interaction_validation(term) == {"mode": "external"}
    assert vdm_ligand_uses_builtin_native_adapter(term) is True
    req = task_requirements(_task_cfg({}), inspect_installation=False)
    assert "pyrosetta" in req["required_imports"]
    assert "molfile_to_params" in req["required_env_keys"]

    # Explicit term setting overrides env var.
    assert vdm_ligand_uses_builtin_native_adapter(
        {**term, "interaction_validation": {"mode": "fast_physical"}}
    ) is False

    # Mutator instantiates NativeValidationAdapter when {"mode": "external"} comes from env.
    mutator = VdmLigandMutator(
        python_bin=assets["python_bin"],
        repo_path=str(tmp_path / "nonexistent-placeholder-repo"),
        database_path=assets["database_path"],
        cg_atommap=assets["cg_atommap"],
        unified_catalog=assets["unified_catalog"],
        pl_query_groups=assets["pl_query_groups"],
        output_dir=tmp_path / "out_env_ext",
    )
    assert mutator._native_validation_adapter is not None
    assert "vdm_design.native_worker" in mutator.interaction_validation["command"]

    # Invalid/unreadable VDM_DESIGN_INTERACTION_VALIDATION surfaces cleanly.
    bad_env = tmp_path / "bad_env.json"
    bad_env.write_text("{not valid json")
    monkeypatch.setenv("VDM_DESIGN_INTERACTION_VALIDATION", str(bad_env))
    with pytest.raises(ValueError, match="VDM_DESIGN_INTERACTION_VALIDATION"):
        effective_vdm_ligand_interaction_validation({"_type": "vdm_ligand"})
    errors = validate_backend_settings("mutator", "vdm_ligand", assets, path="mutator.vdm", check_paths=True)
    assert any("interaction_validation" in e for e in errors)
    monkeypatch.delenv("VDM_DESIGN_INTERACTION_VALIDATION")

    # Installed asset index with non-existent repo_path placeholder and builtin external mode.
    idx_case = tmp_path / "index_case"
    idx_assets = _make_vdm_assets(idx_case, with_sampler=False, with_manifest=True)
    asset_root = idx_case / "asset_root"
    asset_root.mkdir()
    compiled = idx_case / "compiled_catalog"
    compiled.mkdir()
    (compiled / "catalog.json").write_text("{}")
    pl = idx_case / "pl_catalog"
    pl.mkdir()
    (pl / "build.json").write_text("{}")
    compiled_pl = idx_case / "compiled_pl_catalog"
    compiled_pl.mkdir()
    (compiled_pl / "catalog.json").write_text("{}")
    roles = idx_case / "protein_roles.json"
    roles.write_text("{}")
    conformers = idx_case / "conformers"
    conformers.mkdir()
    (conformers / "conformers.json").write_text("{}")
    placeholder_repo = idx_case / "missing_repo_placeholder"
    atommap_sha = hashlib.sha256(Path(idx_assets["cg_atommap"]).read_bytes()).hexdigest()
    (asset_root / f"{atommap_sha}.json").write_text(json.dumps({
        "schema": "astrolabe.vdm_ligand_index.v1",
        "database_path": idx_assets["database_path"],
        "repo_path": str(placeholder_repo),
        "compiled_catalog": str(compiled),
        "pl_catalog": str(pl),
        "compiled_pl_catalog": str(compiled_pl),
        "pl_query_groups": idx_assets["pl_query_groups"],
        "protein_roles": str(roles),
        "conformers": str(conformers),
        "unified_catalog": idx_assets["unified_catalog"],
        "interaction_validation": {"mode": "external"},
    }))
    monkeypatch.setenv("VDM_DESIGN_ASSET_ROOT", str(asset_root))
    idx_term = {
        "_type": "vdm_ligand",
        "python_bin": idx_assets["python_bin"],
        "repo_path": str(placeholder_repo),
        "database_path": idx_assets["database_path"],
        "cg_atommap": idx_assets["cg_atommap"],
    }
    loaded_index, _ = configured_index(idx_term)
    assert loaded_index is not None
    assert effective_vdm_ligand_interaction_validation(idx_term) == {"mode": "external"}
    assert vdm_ligand_uses_builtin_native_adapter(idx_term) is True
    idx_mutator = VdmLigandMutator(
        python_bin=idx_assets["python_bin"],
        repo_path=str(placeholder_repo),
        database_path=idx_assets["database_path"],
        cg_atommap=idx_assets["cg_atommap"],
        output_dir=idx_case / "out_idx",
    )
    assert idx_mutator._native_validation_adapter is not None
    assert "vdm_design.native_worker" in idx_mutator.interaction_validation["command"]


def test_backend_startup_validates_unified_catalog_and_interaction_validation(tmp_path, monkeypatch):
    assets = _make_vdm_assets(tmp_path, with_sampler=False, with_manifest=True)
    # Bundled vdm_design/vdm_core satisfies the sampler check even if repo_path lacks vdm_core
    # or is a non-existent placeholder, or points to an older checkout without --defer_clashes.
    assert validate_backend_settings("mutator", "vdm_ligand", assets, path="mutator.vdm", check_paths=True) == []
    assert validate_backend_settings(
        "mutator", "vdm_ligand", {**assets, "repo_path": str(tmp_path / "placeholder-repo")},
        path="mutator.vdm", check_paths=True,
    ) == []
    old_repo = tmp_path / "old_repo"
    old_sampler = old_repo / "vdm_core" / "sample_vdm_with_anchor_ligand_polars_cg_first.py"
    old_sampler.parent.mkdir(parents=True)
    old_sampler.write_text("# legacy sampler without defer flag\n")
    assert validate_backend_settings(
        "mutator", "vdm_ligand", {**assets, "repo_path": str(old_repo), "multi_site": True},
        path="mutator.vdm", check_paths=True,
    ) == []

    # Missing vdm_design package fails preflight instead of falling back to an unused legacy repo_path.
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: None if name == "vdm_design" else real_find_spec(name, *a, **kw),
    )
    legacy_with_defer = _make_vdm_assets(tmp_path / "legacy_ok", with_sampler=True, with_manifest=True)
    errors = validate_backend_settings(
        "mutator", "vdm_ligand", legacy_with_defer, path="mutator.vdm", check_paths=True,
    )
    assert any("vdm_design" in e and "required" in e for e in errors)
    monkeypatch.setattr(importlib.util, "find_spec", real_find_spec)

    missing_manifest = _make_vdm_assets(tmp_path / "bad_manifest", with_manifest=False)
    errors = validate_backend_settings("mutator", "vdm_ligand", missing_manifest, path="mutator.vdm", check_paths=True)
    assert any("unified_catalog" in e and "manifest.json" in e for e in errors)

    # Missing file referenced by manifest["files"] is caught at startup without hashing.
    missing_array = _make_vdm_assets(tmp_path / "missing_array", with_manifest=True)
    (Path(missing_array["unified_catalog"]) / "descriptor_xyz.npy").unlink()
    errors = validate_backend_settings("mutator", "vdm_ligand", missing_array, path="mutator.vdm", check_paths=True)
    assert any("unified_catalog" in e and "descriptor_xyz.npy" in e for e in errors)

    # Empty/non-list/malformed manifest["files"] and byte-size mismatch are caught at startup.
    for bad_files in ([], {}, "descriptor_xyz.npy", ["descriptor_xyz.npy"], [{"bytes": 1}]):
        bad_inv = _make_vdm_assets(tmp_path / f"bad_inv_{type(bad_files).__name__}_{len(str(bad_files))}", with_manifest=True)
        (Path(bad_inv["unified_catalog"]) / "manifest.json").write_text(
            json.dumps({"format": "vdm-unified-catalog-v1", "files": bad_files})
        )
        errors = validate_backend_settings("mutator", "vdm_ligand", bad_inv, path="mutator.vdm", check_paths=True)
        assert any("unified_catalog" in e for e in errors), f"expected error for files={bad_files!r}"

    bad_size = _make_vdm_assets(tmp_path / "bad_size", with_manifest=True)
    (Path(bad_size["unified_catalog"]) / "descriptor_xyz.npy").write_bytes(b"short")
    errors = validate_backend_settings("mutator", "vdm_ligand", bad_size, path="mutator.vdm", check_paths=True)
    assert any("unified_catalog" in e and "size mismatch" in e for e in errors)

    # Existing catalog file missing required "bytes" field in manifest["files"] is rejected.
    missing_bytes = _make_vdm_assets(tmp_path / "missing_bytes", with_manifest=True)
    (Path(missing_bytes["unified_catalog"]) / "manifest.json").write_text(
        json.dumps({"format": "vdm-unified-catalog-v1", "files": [{"file": "descriptor_xyz.npy"}]})
    )
    errors = validate_backend_settings("mutator", "vdm_ligand", missing_bytes, path="mutator.vdm", check_paths=True)
    assert any("unified_catalog" in e and "byte size" in e for e in errors)

    # Wrong manifest format is rejected.
    bad_fmt = _make_vdm_assets(tmp_path / "bad_fmt", with_manifest=True)
    (Path(bad_fmt["unified_catalog"]) / "manifest.json").write_text(json.dumps({"format": "wrong-v0"}))
    errors = validate_backend_settings("mutator", "vdm_ligand", bad_fmt, path="mutator.vdm", check_paths=True)
    assert any("unified_catalog" in e and "vdm-unified-catalog-v1" in e for e in errors)

    errors = validate_backend_settings(
        "mutator", "vdm_ligand", {**assets, "multi_site": False}, path="mutator.vdm", check_paths=True
    )
    assert any("unified_catalog" in e and "multi_site" in e for e in errors)

    only_query_groups = {k: v for k, v in assets.items() if k != "unified_catalog"}
    errors = validate_backend_settings("mutator", "vdm_ligand", only_query_groups, path="mutator.vdm", check_paths=True)
    assert any("pl_query_groups" in e for e in errors)

    # Catalog combination rules matching vdm_design.engine: pl_catalog requires pl_query_groups.
    pl_dir = tmp_path / "pl_cat"
    pl_dir.mkdir()
    (pl_dir / "build.json").write_text("{}")
    compiled_pl_dir = tmp_path / "compiled_pl_cat"
    compiled_pl_dir.mkdir()
    (compiled_pl_dir / "catalog.json").write_text("{}")
    base_no_cat = {k: v for k, v in assets.items() if k not in {"unified_catalog", "pl_query_groups"}}
    errors = validate_backend_settings(
        "mutator", "vdm_ligand", {**base_no_cat, "pl_catalog": str(pl_dir)},
        path="mutator.vdm", check_paths=True,
    )
    assert any("pl_catalog" in e and "pl_query_groups" in e for e in errors)
    errors = validate_backend_settings(
        "mutator", "vdm_ligand",
        {**base_no_cat, "pl_catalog": str(pl_dir), "compiled_pl_catalog": str(compiled_pl_dir)},
        path="mutator.vdm", check_paths=True,
    )
    assert any("pl_catalog" in e and "pl_query_groups" in e for e in errors)
    assert validate_backend_settings(
        "mutator", "vdm_ligand",
        {**base_no_cat, "pl_catalog": str(pl_dir), "pl_query_groups": assets["pl_query_groups"]},
        path="mutator.vdm", check_paths=True,
    ) == []

    # goal_context checks conformers.json existence when referenced.
    compiled_dir = tmp_path / "compiled_cat"
    compiled_dir.mkdir()
    (compiled_dir / "catalog.json").write_text("{}")
    conformer_dir = tmp_path / "conformers"
    conformer_dir.mkdir()
    goal_file = tmp_path / "goals.json"
    goal_file.write_text(json.dumps({
        "schema": "astrolabe.vdm_goal_context.v1",
        "conformer_catalog": {"path": str(conformer_dir)},
    }))
    errors = validate_backend_settings(
        "mutator", "vdm_ligand",
        {**base_no_cat, "compiled_catalog": str(compiled_dir), "goal_context": str(goal_file)},
        path="mutator.vdm", check_paths=True,
    )
    assert any("goal_context" in e and "conformers.json" in e for e in errors)
    (conformer_dir / "conformers.json").write_text("{}")
    assert validate_backend_settings(
        "mutator", "vdm_ligand",
        {**base_no_cat, "compiled_catalog": str(compiled_dir), "goal_context": str(goal_file)},
        path="mutator.vdm", check_paths=True,
    ) == []

    # Malformed goal_context (missing conformer_catalog or wrong schema) fails preflight.
    for bad_goal in (
        {"schema": "wrong.v0", "conformer_catalog": {"path": str(conformer_dir)}},
        {"schema": "astrolabe.vdm_goal_context.v1"},
        {"schema": "astrolabe.vdm_goal_context.v1", "conformer_catalog": {}},
        ["not", "an", "object"],
    ):
        bad_goal_file = tmp_path / "bad_goals.json"
        bad_goal_file.write_text(json.dumps(bad_goal))
        errors = validate_backend_settings(
            "mutator", "vdm_ligand",
            {**base_no_cat, "compiled_catalog": str(compiled_dir), "goal_context": str(bad_goal_file)},
            path="mutator.vdm", check_paths=True,
        )
        assert any("goal_context" in e for e in errors), f"expected error for goal_context={bad_goal!r}"

    assert validate_backend_settings(
        "mutator", "vdm_ligand", {**assets, "interaction_validation": {"mode": "fast_physical"}},
        path="mutator.vdm", check_paths=True,
    ) == []
    assert validate_backend_settings(
        "mutator", "vdm_ligand", {**assets, "interaction_validation": {"mode": "external"}},
        path="mutator.vdm", check_paths=True,
    ) == []
    errors = validate_backend_settings(
        "mutator", "vdm_ligand", {**assets, "interaction_validation": {"mode": "bogus"}},
        path="mutator.vdm", check_paths=True,
    )
    assert any("interaction_validation" in e for e in errors)

    for bad_iv in (
        {"mode": "external", "command": []},
        {"command": []},
        {"mode": "external", "command": [""]},
        {"mode": "external", "command": ["   "]},
        {"mode": "external", "command": [123]},
        {"mode": "fast_physical", "command": ["/bin/true"]},
        {"mode": "fast_physical", "command": None},
        {"mode": "external", "config": {"task_config": "/tmp/evil.json"}},
        {"mode": "external", "config": {"molfile_to_params": "/tmp/evil.py"}},
        {"mode": "external", "config": {"binder_chains": ["Z"]}},
    ):
        errors = validate_backend_settings(
            "mutator", "vdm_ligand", {**assets, "interaction_validation": bad_iv},
            path="mutator.vdm", check_paths=True,
        )
        assert any("interaction_validation" in e for e in errors), f"expected error for {bad_iv!r}"


def test_vdm_ligand_mutator_passes_unified_catalog_and_switches_observer_mode(tmp_path):
    assets = _make_vdm_assets(tmp_path)
    base_kwargs = {
        "python_bin": assets["python_bin"],
        "repo_path": assets["repo_path"],
        "database_path": assets["database_path"],
        "cg_atommap": assets["cg_atommap"],
        "unified_catalog": assets["unified_catalog"],
        "pl_query_groups": assets["pl_query_groups"],
        "output_dir": tmp_path / "out_default",
    }

    default_mutator = VdmLigandMutator(**base_kwargs)
    assert default_mutator.interaction_validation == {"mode": "fast_physical", "config": {}}
    assert default_mutator._native_validation_adapter is None
    assert default_mutator.unified_catalog == Path(assets["unified_catalog"]).resolve()
    assert default_mutator.library_references["unified_catalog"]["path"] == str(
        (Path(assets["unified_catalog"]) / "manifest.json").resolve()
    )

    external_mutator = VdmLigandMutator(
        **{
            **base_kwargs,
            "output_dir": tmp_path / "out_ext",
            "interaction_validation": {
                "mode": "external",
                "env": {"PYTHONPATH": "/custom/site", "CUSTOM_FLAG": "1"},
                "config": {"hbond_energy_cutoff": -0.5, "interface_distance": 4.5},
            },
        }
    )
    assert external_mutator._native_validation_adapter is not None
    assert "command" in external_mutator.interaction_validation
    assert "vdm_design.native_worker" in external_mutator.interaction_validation["command"]
    py_entries = external_mutator.interaction_validation["env"]["PYTHONPATH"].split(os.pathsep)
    assert str(Path(astrolabe.__file__).resolve().parent.parent) in py_entries[:2]
    assert str(Path(vdm_design.__file__).resolve().parent.parent) in py_entries[:2]
    assert "/custom/site" in py_entries
    assert external_mutator.interaction_validation["env"]["CUSTOM_FLAG"] == "1"
    assert external_mutator.interaction_validation["config"]["hbond_energy_cutoff"] == -0.5
    assert external_mutator.interaction_validation["config"]["interface_distance"] == 4.5

    for forbidden_key, bad_val in (
        ("task_config", "/tmp/evil.json"),
        ("binder_chains", ["Z"]),
        ("target_chains", ["Y"]),
        ("extra_residue_params", ["/tmp/evil.params"]),
        ("covalent_ccd", "/tmp/evil.cif"),
        ("molfile_to_params", "/tmp/evil.py"),
    ):
        with pytest.raises(ValueError, match="chemistry config keys"):
            VdmLigandMutator(
                **{
                    **base_kwargs,
                    "output_dir": tmp_path / f"out_bad_{forbidden_key}",
                    "interaction_validation": {"mode": "external", "config": {forbidden_key: bad_val}},
                }
            )

    custom_mutator = VdmLigandMutator(
        **{
            **base_kwargs,
            "output_dir": tmp_path / "out_custom",
            "interaction_validation": {"mode": "external", "command": ["/bin/true"]},
        }
    )
    assert custom_mutator._native_validation_adapter is None
    assert custom_mutator.interaction_validation["command"] == ["/bin/true"]

    catalog_files, index_backend = configured_catalog_files(base_kwargs)
    assert index_backend is None
    assert catalog_files["unified_catalog"] == (Path(assets["unified_catalog"]) / "manifest.json").resolve()
    assert catalog_files["pl_query_groups"] == Path(assets["pl_query_groups"]).resolve()


def test_trajectory_recovery_binds_unified_catalog_manifest(tmp_path):
    from astrolabe.core import global_config
    from astrolabe.core.runtime_context import ActiveRuntimeContext, use_runtime_context
    from astrolabe.design.trajectory_recovery import _scientific_contract

    assets = _make_vdm_assets(tmp_path, with_sampler=False, with_manifest=True)
    args = OmegaConf.create({
        "seed": 7,
        "steps": 1,
        "seqs": {"A": "ACDE", "B": "ATP"},
        "types": {"A": "P", "B": "C"},
        "evaluator": {"enabled_aliases": ["eval"], "evaluator_terms": {"eval": {"_type": "dummy"}}},
        "mutator": {
            "enabled_aliases": ["vdm"],
            "mutator_terms": {
                "vdm": {
                    "_type": "vdm_ligand",
                    **assets,
                }
            },
        },
        "predocker": {"enabled_aliases": [], "predocker_terms": {}},
        "stages": {"default": {"evaluator": "eval", "mutators": ["vdm"], "weighted_score_expression": "0"}},
    })
    ctx = ActiveRuntimeContext.from_runtime_context(global_config.RuntimeState())
    with use_runtime_context(ctx):
        digest_before = _scientific_contract(args)
        manifest = Path(assets["unified_catalog"]) / "manifest.json"
        manifest.write_text(json.dumps({"format": "vdm-unified-catalog-v1", "files": [], "rev": 2}))
        digest_after = _scientific_contract(args)
    assert digest_before != digest_after


def test_task_requirements_resolves_interpolated_interaction_validation_and_propagates_required_index_errors(
    tmp_path, monkeypatch
):
    # OmegaConf interpolation for interaction_validation resolves even with unrelated ??? site keys.
    cfg = OmegaConf.create({
        "observer": {"mode": "external"},
        "molfile_to_params": "${oc.env:UNSET_TEST_MOLFILE_TO_PARAMS,???}",
        **_task_cfg({"interaction_validation": "${observer}"}),
    })
    req = task_requirements(cfg, inspect_installation=False)
    assert "pyrosetta" in req["required_imports"]
    assert "molfile_to_params" in req["required_env_keys"]
    usage = analyze_runtime_usage(cfg)
    assert any("vdm_ligand" in reason for reason in pyrosetta_consumers(cfg, usage))

    # Nested interpolation inside interaction_validation mapping also resolves.
    nested_cfg = OmegaConf.create({
        "observer_mode": "external",
        **_task_cfg({"interaction_validation": {"mode": "${observer_mode}"}}),
    })
    nested_req = task_requirements(nested_cfg, inspect_installation=False)
    assert "pyrosetta" in nested_req["required_imports"]
    assert "molfile_to_params" in nested_req["required_env_keys"]

    # Relative OmegaConf interpolation (${....observer}) preserves real mutator.mutator_terms.<alias> depth.
    rel_cfg = OmegaConf.create({
        "observer": {"mode": "external"},
        "molfile_to_params": "${oc.env:UNSET_TEST_MOLFILE_TO_PARAMS,???}",
        **_task_cfg({"interaction_validation": "${....observer}"}),
    })
    rel_req = task_requirements(rel_cfg, inspect_installation=False)
    assert "pyrosetta" in rel_req["required_imports"]
    assert "molfile_to_params" in rel_req["required_env_keys"]
    rel_usage = analyze_runtime_usage(rel_cfg)
    assert any("vdm_ligand" in reason for reason in pyrosetta_consumers(rel_cfg, rel_usage))
    from astrolabe.config.mutator_config import resolve_vdm_ligand_term

    assert resolve_vdm_ligand_term(
        OmegaConf.to_container(rel_cfg.mutator.mutator_terms.vdm, resolve=False), rel_cfg
    )["interaction_validation"] == {"mode": "external"}

    # When VDM_DESIGN_ASSET_ROOT is set (required index) and term has concrete paths and is eligible,
    # missing/corrupt index errors propagate instead of silently falling back to fast_physical.
    assets = _make_vdm_assets(tmp_path / "req_idx", with_sampler=False, with_manifest=True)
    empty_root = tmp_path / "empty_asset_root"
    empty_root.mkdir()
    monkeypatch.setenv("VDM_DESIGN_ASSET_ROOT", str(empty_root))
    eligible_term = {
        "_type": "vdm_ligand",
        "python_bin": assets["python_bin"],
        "repo_path": assets["repo_path"],
        "database_path": assets["database_path"],
        "cg_atommap": assets["cg_atommap"],
    }
    with pytest.raises(ValueError, match="VDM_DESIGN_ASSET_ROOT"):
        effective_vdm_ligand_interaction_validation(eligible_term)

    # Corrupt index JSON also propagates when VDM_DESIGN_ASSET_ROOT is set.
    atommap_sha = hashlib.sha256(Path(assets["cg_atommap"]).read_bytes()).hexdigest()
    (empty_root / f"{atommap_sha}.json").write_text("{corrupt json")
    with pytest.raises(ValueError, match="VDM_DESIGN_ASSET_ROOT"):
        effective_vdm_ligand_interaction_validation(eligible_term)

    # backend_startup surfaces the required index failure cleanly both when interaction_validation
    # is omitted and when fast_physical is explicitly configured.
    errors = validate_backend_settings("mutator", "vdm_ligand", eligible_term, path="mutator.vdm", check_paths=True)
    assert any("interaction_validation" in e and "VDM_DESIGN_ASSET_ROOT" in e for e in errors)

    monkeypatch.setenv("VDM_DESIGN_ASSET_ROOT", str(tmp_path / "nonexistent_asset_root"))
    explicit_fast_errors = validate_backend_settings(
        "mutator",
        "vdm_ligand",
        {**eligible_term, "interaction_validation": {"mode": "fast_physical"}},
        path="mutator.vdm",
        check_paths=True,
    )
    assert any("VDM_DESIGN_ASSET_ROOT" in e for e in explicit_fast_errors)
    assert validate_backend_settings(
        "mutator",
        "vdm_ligand",
        {**eligible_term, "unified_catalog": assets["unified_catalog"], "interaction_validation": {"mode": "fast_physical"}},
        path="mutator.vdm",
        check_paths=True,
    ) == []

    # Ineligible term (explicit unified_catalog) does NOT touch the required index.
    ineligible_term = {**eligible_term, "unified_catalog": assets["unified_catalog"]}
    assert effective_vdm_ligand_interaction_validation(ineligible_term) == {"mode": "fast_physical", "config": {}}

    # Unresolved placeholder paths do NOT raise even when VDM_DESIGN_ASSET_ROOT is set.
    placeholder_term = {
        "_type": "vdm_ligand",
        "database_path": "${paths.db}",
        "cg_atommap": "${paths.map}",
        "repo_path": "${paths.repo}",
    }
    assert effective_vdm_ligand_interaction_validation(placeholder_term) == {"mode": "fast_physical", "config": {}}


def test_backend_startup_validates_index_selected_unified_catalog_manifest(tmp_path, monkeypatch):
    assets = _make_vdm_assets(tmp_path / "idx_unified", with_sampler=False, with_manifest=True)
    asset_root = tmp_path / "asset_root"
    asset_root.mkdir()
    compiled = tmp_path / "compiled_catalog"
    compiled.mkdir()
    (compiled / "catalog.json").write_text("{}")
    pl = tmp_path / "pl_catalog"
    pl.mkdir()
    (pl / "build.json").write_text("{}")
    compiled_pl = tmp_path / "compiled_pl_catalog"
    compiled_pl.mkdir()
    (compiled_pl / "catalog.json").write_text("{}")
    roles = tmp_path / "protein_roles.json"
    roles.write_text("{}")
    conformers = tmp_path / "conformers"
    conformers.mkdir()
    (conformers / "conformers.json").write_text("{}")

    atommap_sha = hashlib.sha256(Path(assets["cg_atommap"]).read_bytes()).hexdigest()
    (asset_root / f"{atommap_sha}.json").write_text(json.dumps({
        "schema": "astrolabe.vdm_ligand_index.v1",
        "database_path": assets["database_path"],
        "repo_path": assets["repo_path"],
        "compiled_catalog": str(compiled),
        "pl_catalog": str(pl),
        "compiled_pl_catalog": str(compiled_pl),
        "pl_query_groups": assets["pl_query_groups"],
        "protein_roles": str(roles),
        "conformers": str(conformers),
        "unified_catalog": assets["unified_catalog"],
    }))
    monkeypatch.setenv("VDM_DESIGN_ASSET_ROOT", str(asset_root))

    eligible_term = {
        "_type": "vdm_ligand",
        "python_bin": assets["python_bin"],
        "repo_path": assets["repo_path"],
        "database_path": assets["database_path"],
        "cg_atommap": assets["cg_atommap"],
    }
    assert validate_backend_settings(
        "mutator", "vdm_ligand", eligible_term, path="mutator.vdm", check_paths=True
    ) == []
    assert validate_backend_settings(
        "mutator",
        "vdm_ligand",
        {**eligible_term, "interaction_validation": {"mode": "fast_physical"}},
        path="mutator.vdm",
        check_paths=True,
    ) == []

    # Omitting "bytes" from the index-selected unified_catalog/manifest.json must fail check_paths=True.
    manifest_path = Path(assets["unified_catalog"]) / "manifest.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["files"][0].pop("bytes")
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    for term_variant in (
        eligible_term,
        {**eligible_term, "interaction_validation": {"mode": "fast_physical"}},
    ):
        errors = validate_backend_settings(
            "mutator", "vdm_ligand", term_variant, path="mutator.vdm", check_paths=True
        )
        assert any("unified_catalog" in e and "byte size" in e for e in errors), f"expected byte size error, got {errors!r}"
