"""Explicit malformed-YAML corpus for the common pre-runtime task contract."""
from __future__ import annotations

import importlib.abc
import json
from pathlib import Path
import sys

from omegaconf import OmegaConf
import pytest

from astrolabe.startup_validation import StartupValidationError, validate_startup_config


FIXTURES = Path(__file__).parent / "fixtures" / "formal_config" / "task"
CASES = json.loads((FIXTURES / "manifest.json").read_text())["cases"]


@pytest.fixture(autouse=True)
def forbid_scientific_imports():
    class Boundary(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".")[0] in {"torch", "jax", "pyrosetta", "tensorflow", "alphafold", "alphafold3", "run"}:
                pytest.fail(f"Scientific runtime imported during task preflight: {fullname}")
            return None

    boundary = Boundary()
    sys.meta_path.insert(0, boundary)
    try:
        yield
    finally:
        sys.meta_path.remove(boundary)


def minimal():
    return OmegaConf.load(FIXTURES / "valid_minimal.yaml")


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_explicit_common_task_corpus(case):
    cfg = OmegaConf.load(FIXTURES / case["file"])
    before = OmegaConf.to_container(cfg, resolve=False)
    if case["expected_error"] is None:
        assert validate_startup_config(cfg, check_dependencies=False,
                                       resolve_environment=not case.get("dry_run", False)) == {}
    else:
        if case.get("native_only", False):
            assert validate_startup_config(cfg, check_dependencies=False) == {}
        with pytest.raises(StartupValidationError) as caught:
            validate_startup_config(cfg, check_dependencies=False,
                                    require_inputs=True)
        assert case["expected_error"] in str(caught.value)
        if case["file"] != "invalid_execution_unbound_actual_run.yaml":
            assert "search.execution.socket_path: required non-empty" not in str(caught.value)
    assert OmegaConf.to_container(cfg, resolve=False) == before


def test_dry_run_still_rejects_literal_sibling_of_deferred_leaf():
    cfg = minimal()
    cfg.seqs.A = "${not_configured.sequence}"
    cfg.debug = "false"
    with pytest.raises(StartupValidationError, match="debug"):
        validate_startup_config(cfg, check_dependencies=False, resolve_environment=False)


@pytest.mark.parametrize("field", ["seqs.A", "types.A", "homologies.A"])
@pytest.mark.parametrize("resolve_environment", [True, False])
def test_mandatory_slots_are_not_optional(field, resolve_environment):
    cfg = minimal()
    OmegaConf.update(cfg, field, "???", force_add=True)
    with pytest.raises(StartupValidationError, match=field):
        validate_startup_config(cfg, check_dependencies=False, resolve_environment=resolve_environment)


def test_selected_nested_homology_resolution_error_names_the_input():
    cfg = minimal()
    cfg.homologies.A = {"unpairedMsa": "${missing.asset}"}
    with pytest.raises(StartupValidationError, match="homologies.A.unpairedMsa"):
        validate_startup_config(cfg, check_dependencies=False)
    validate_startup_config(cfg, check_dependencies=False, resolve_environment=False)


def test_interpolated_sequence_mapping_retains_leaf_validation():
    cfg = minimal()
    cfg.input_sequences = {"A": False}
    cfg.seqs = "${input_sequences}"
    with pytest.raises(StartupValidationError, match="seqs.A"):
        validate_startup_config(cfg, check_dependencies=False)


def test_cli_missing_sequence_fails_before_gpu_or_application(monkeypatch):
    from astrolabe import cli, app
    cfg = OmegaConf.load(FIXTURES / "invalid_missing_seqs.yaml")
    monkeypatch.setattr(cli, "_maybe_autoselect_cuda_visible_devices", lambda **kw: pytest.fail("GPU selection before input validation"))
    monkeypatch.setattr(cli, "_preinitialize_cuda_driver", lambda *a: pytest.fail("CUDA initialization before input validation"))
    monkeypatch.setattr(app, "run_from_cfg", lambda *a: pytest.fail("application before input validation"))
    with pytest.raises(StartupValidationError, match="seqs: required"):
        cli._run_from_config(cfg, autoselect_gpu=True)


def test_permissive_scope_does_not_hide_stronger_input_requirement(monkeypatch):
    from astrolabe import startup_dependencies
    from astrolabe.startup_validation import startup_validation_scope
    monkeypatch.setattr(startup_dependencies, "check_startup_dependencies", lambda cfg: None)
    cfg = minimal()
    del cfg.seqs
    with startup_validation_scope(cfg):
        with pytest.raises(StartupValidationError, match="seqs: required"):
            with startup_validation_scope(cfg, require_inputs=True):
                pytest.fail("input requirement bypassed by permissive scope")


def test_cli_missing_stages_fails_before_gpu_or_application(monkeypatch):
    from astrolabe import cli, app
    cfg = OmegaConf.load(FIXTURES / "invalid_missing_stages.yaml")
    validate_startup_config(cfg, check_dependencies=False)
    monkeypatch.setattr(cli, "_maybe_autoselect_cuda_visible_devices", lambda **kw: pytest.fail("GPU selection before stage validation"))
    monkeypatch.setattr(cli, "_preinitialize_cuda_driver", lambda *a: pytest.fail("CUDA initialization before stage validation"))
    monkeypatch.setattr(app, "run_from_cfg", lambda *a: pytest.fail("application before stage validation"))
    with pytest.raises(StartupValidationError, match="stages.default: required"):
        cli._run_from_config(cfg, autoselect_gpu=True)


@pytest.mark.parametrize("resolve_environment", [False, True])
def test_unbound_execution_is_composition_only(resolve_environment):
    cfg = OmegaConf.load(FIXTURES / "valid_execution_unbound_composition.yaml")
    validate_startup_config(cfg, check_dependencies=False, resolve_environment=resolve_environment)
    with pytest.raises(StartupValidationError, match="search.execution.socket_path: required"):
        validate_startup_config(cfg, check_dependencies=False,
                                resolve_environment=resolve_environment, require_inputs=True)


@pytest.mark.parametrize("file", ["invalid_execution_missing.yaml", "invalid_execution_empty.yaml",
    "invalid_execution_partial.yaml", "invalid_execution_unknown.yaml", "invalid_execution_null.yaml",
    "invalid_execution_unbound_actual_run.yaml"])
def test_execution_schema_fails_before_gpu_or_application(monkeypatch, file):
    from astrolabe import cli, app
    cfg = OmegaConf.load(FIXTURES / file)
    monkeypatch.setattr(cli, "_maybe_autoselect_cuda_visible_devices", lambda **kw: pytest.fail("GPU selection before execution validation"))
    monkeypatch.setattr(cli, "_preinitialize_cuda_driver", lambda *a: pytest.fail("CUDA initialization before execution validation"))
    monkeypatch.setattr(app, "run_from_cfg", lambda *a: pytest.fail("application before execution validation"))
    with pytest.raises(StartupValidationError, match="search.execution"):
        cli._run_from_config(cfg, autoselect_gpu=True)
