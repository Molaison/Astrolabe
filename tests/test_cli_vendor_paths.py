from __future__ import annotations

import sys
import importlib.util
from types import SimpleNamespace
import astrolabe.cli as cli


def test_installed_af3_is_not_shadowed_and_doctor_checks_its_data(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    af3_src = repo / "vendor/alphafold3/src"
    af3_src.mkdir(parents=True)
    installed = tmp_path / "site-packages/alphafold3"
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: SimpleNamespace(submodule_search_locations=[str(installed)]))
    cli._ensure_sys_path_has_repo_root(repo / "config")
    assert str(af3_src) not in sys.path
    requirements = cli.runtime_requirements.task_requirements({
        "evaluator": {"evaluator_terms": {"AF3": {"_type": "Alphafold3"}}},
        "stages": {"default": {"evaluator": "AF3", "oligo": ["A"], "mutators": []}},
    })
    assert set(requirements["required_repo_files"]) == {
        str(installed / "constants/converters/ccd.pickle"),
        str(installed / "constants/converters/chemical_component_sets.pickle"),
    }
