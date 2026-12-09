"""Explicit malformed-YAML corpus for the common pre-runtime task contract."""
from __future__ import annotations

import importlib.abc
import json
from pathlib import Path
import sys

from omegaconf import OmegaConf
import pytest

from astrolabe.config.startup_validation import StartupValidationError, validate_startup_config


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












def test_cli_missing_sequence_fails_before_gpu_or_application(monkeypatch):
    from astrolabe.cli import app, main as cli
    cfg = OmegaConf.load(FIXTURES / "invalid_missing_seqs.yaml")
    monkeypatch.setattr(cli, "_maybe_autoselect_cuda_visible_devices", lambda **kw: pytest.fail("GPU selection before input validation"))
    monkeypatch.setattr(cli, "_preinitialize_cuda_driver", lambda *a: pytest.fail("CUDA initialization before input validation"))
    monkeypatch.setattr(app, "run_from_cfg", lambda *a: pytest.fail("application before input validation"))
    with pytest.raises(StartupValidationError, match="seqs: required"):
        cli._run_from_config(cfg, autoselect_gpu=True)


def test_permissive_scope_does_not_hide_stronger_input_requirement(monkeypatch):
    from astrolabe.config import startup_dependencies
    from astrolabe.config.startup_validation import startup_validation_scope
    monkeypatch.setattr(startup_dependencies, "check_startup_dependencies", lambda cfg: None)
    cfg = minimal()
    del cfg.seqs
    with startup_validation_scope(cfg):
        with pytest.raises(StartupValidationError, match="seqs: required"):
            with startup_validation_scope(cfg, require_inputs=True):
                pytest.fail("input requirement bypassed by permissive scope")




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
    from astrolabe.cli import app, main as cli
    cfg = OmegaConf.load(FIXTURES / file)
    monkeypatch.setattr(cli, "_maybe_autoselect_cuda_visible_devices", lambda **kw: pytest.fail("GPU selection before execution validation"))
    monkeypatch.setattr(cli, "_preinitialize_cuda_driver", lambda *a: pytest.fail("CUDA initialization before execution validation"))
    monkeypatch.setattr(app, "run_from_cfg", lambda *a: pytest.fail("application before execution validation"))
    with pytest.raises(StartupValidationError, match="search.execution"):
        cli._run_from_config(cfg, autoselect_gpu=True)
