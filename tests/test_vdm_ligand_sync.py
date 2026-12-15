"""vdm_ligand zero-PyRosetta default, external observer opt-in, and unified_catalog contracts."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
import sys

from omegaconf import OmegaConf
import pytest

from astrolabe.config.backend_startup import validate_backend_settings
from astrolabe.config.mutator_config import vdm_ligand_uses_external_validation
from astrolabe.config.startup_dependencies import StartupDependencyError
from astrolabe.config.startup_validation import validate_startup_config
from astrolabe.mutators.vdm_ligand import VdmLigandMutator
from astrolabe.mutators.vdm_ligand_assets import configured_catalog_files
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
        (unified / "manifest.json").write_text(json.dumps({"schema": "vdm-unified-catalog-v1"}))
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


@pytest.mark.parametrize("validation", [
    {"mode": "external"},
    {"mode": "external", "command": ["python", "-m", "vdm_design.native_worker"]},
    {"command": ["python", "-m", "vdm_design.native_worker"]},
])
def test_vdm_ligand_external_observer_requires_pyrosetta_and_molfile_to_params(monkeypatch, validation):
    assert vdm_ligand_uses_external_validation({"interaction_validation": validation}) is True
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


def test_backend_startup_validates_unified_catalog_and_interaction_validation(tmp_path):
    assets = _make_vdm_assets(tmp_path, with_sampler=False, with_manifest=True)
    # Bundled vdm_design/vdm_core satisfies the sampler check even if repo_path lacks vdm_core.
    assert validate_backend_settings("mutator", "vdm_ligand", assets, path="mutator.vdm", check_paths=True) == []

    missing_manifest = _make_vdm_assets(tmp_path / "bad_manifest", with_manifest=False)
    errors = validate_backend_settings("mutator", "vdm_ligand", missing_manifest, path="mutator.vdm", check_paths=True)
    assert any("unified_catalog" in e and "manifest.json" in e for e in errors)

    errors = validate_backend_settings(
        "mutator", "vdm_ligand", {**assets, "multi_site": False}, path="mutator.vdm", check_paths=True
    )
    assert any("unified_catalog" in e and "multi_site" in e for e in errors)

    only_query_groups = {k: v for k, v in assets.items() if k != "unified_catalog"}
    errors = validate_backend_settings("mutator", "vdm_ligand", only_query_groups, path="mutator.vdm", check_paths=True)
    assert any("pl_query_groups" in e for e in errors)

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
        **{**base_kwargs, "output_dir": tmp_path / "out_ext", "interaction_validation": {"mode": "external"}}
    )
    assert external_mutator._native_validation_adapter is not None
    assert "command" in external_mutator.interaction_validation
    assert "vdm_design.native_worker" in external_mutator.interaction_validation["command"]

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
        manifest.write_text(json.dumps({"schema": "vdm-unified-catalog-v1", "rev": 2}))
        digest_after = _scientific_contract(args)
    assert digest_before != digest_after
