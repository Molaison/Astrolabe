"""Exercise loss discovery's optional-dependency and import-error boundary."""
import importlib
import importlib.util
import logging
from pathlib import Path
import pkgutil

import pytest

import astrolabe.losses as losses
from astrolabe.losses.utils import DuplicateLossRegistrationError


def _discover_probe(tmp_path, monkeypatch, source):
    probe = tmp_path / "_registration_probe.py"
    probe.write_text(source)
    candidate = pkgutil.ModuleInfo(None, "_registration_probe", False)
    original_import = importlib.import_module

    def import_probe(name, package=None):
        if name == "._registration_probe" and package == losses.__name__:
            spec = importlib.util.spec_from_file_location(f"{package}{name}", probe)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
        return original_import(name, package)

    monkeypatch.setattr(pkgutil, "iter_modules", lambda paths: iter([candidate]))
    monkeypatch.setattr(importlib, "import_module", import_probe)
    importlib.reload(losses)


@pytest.mark.parametrize("source", [
    "import _astrolabe_test_missing_optional_loss_dependency\n",
    "raise ImportError('optional dependency unavailable', name='_astrolabe_test_missing_optional_loss_dependency')\n",
])
def test_loss_discovery_skips_only_missing_third_party_dependency(
    tmp_path, monkeypatch, caplog, source,
):
    with caplog.at_level(logging.DEBUG):
        _discover_probe(tmp_path, monkeypatch, source)
    assert "Skipping loss module _registration_probe" in caplog.text
    assert "_astrolabe_test_missing_optional_loss_dependency" in caplog.text or "optional dependency unavailable" in caplog.text


@pytest.mark.parametrize("source, error_type", [
    ("raise RuntimeError('broken loss import')\n", RuntimeError),
    ("raise NameError('broken loss import')\n", NameError),
    ("raise ValueError('broken loss import')\n", ValueError),
    ("import astrolabe._missing_loss_internal_module\n", ModuleNotFoundError),
    ("from astrolabe.losses.utils import _missing_loss_internal_symbol\n", ImportError),
    ("raise ImportError('unidentified import failure')\n", ImportError),
    ("raise ImportError('stdlib failure', name='os')\n", ImportError),
    ("from numpy import _missing_astrolabe_test_symbol\n", ImportError),
    ("import numpy._missing_astrolabe_test_submodule\n", ModuleNotFoundError),
    ("from astrolabe.losses.utils import LossRegistry\n"
     "registry = LossRegistry()\n"
     "@registry.register(name='duplicate')\n"
     "def first(): pass\n"
     "@registry.register(name='duplicate')\n"
     "def second(): pass\n", DuplicateLossRegistrationError),
])
def test_loss_discovery_raises_broken_imports(tmp_path, monkeypatch, caplog, source, error_type):
    with caplog.at_level(logging.DEBUG), pytest.raises(error_type):
        _discover_probe(tmp_path, monkeypatch, source)
    assert "Skipping loss module _registration_probe" not in caplog.text


def test_all_shipped_loss_modules_import_cleanly():
    modules = list(pkgutil.iter_modules([str(Path(losses.__file__).parent)]))
    assert modules
    for module in modules:
        importlib.import_module(f"{losses.__name__}.{module.name}")
