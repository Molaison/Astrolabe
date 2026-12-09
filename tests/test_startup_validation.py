from __future__ import annotations

import sys

from omegaconf import OmegaConf
import pytest

from astrolabe.config.startup_validation import StartupValidationError, validate_startup_config


def config(**updates):
    value = {
        "seed": 17, "steps": 2,
        "evaluator": {"alphafold3": {}, "evaluator_terms": {"first": {"_type": "alphafold3"}}},
        "mutator": {"MCMC": {}, "mutator_terms": {"m": {"_type": "mcmc"}}},
        "stages": {"default": {"evaluator": "first", "mutators": ["m"],
                               "weighted_score_expression": "0", "mutation_num": 1}},
    }
    value.update(updates)
    return OmegaConf.create(value)










def test_python_api_fails_before_runner_import(monkeypatch):
    from astrolabe.cli import app
    monkeypatch.setattr(app, "_load_run_module",
                        lambda: pytest.fail("runner imported before validation"))
    with pytest.raises(StartupValidationError, match="steps"):
        app.Astrolabe(config(steps=-1)).run()






def test_mutator_preplans_before_first_factory(monkeypatch, tmp_path):
    from astrolabe.mutators.base import build_mutators
    from astrolabe.mutators.registry import MutatorRegistry
    calls = []
    def factory(*args, **kwargs):
        calls.append(1)
        return object()
    monkeypatch.setitem(MutatorRegistry._registry, "probe", factory)
    cfg = config(mutator={"mutator_terms": {
        "first": {"_type": "probe"}, "later": {"_type": "not_a_mutator"}}})
    cfg.stages.default.mutators = ["first", "later"]
    with pytest.raises(StartupValidationError, match="not_a_mutator"):
        validate_startup_config(cfg, check_dependencies=False)
    with pytest.raises(ValueError, match="not_a_mutator"):
        build_mutators(cfg.mutator, tmp_path)
    assert calls == []




@pytest.mark.parametrize("term, error", [
    (None, "unknown predocker alias"),
    ({"_type": "not_a_predocker"}, "unknown predocker 'not_a_predocker'"),
])
def test_active_predocker_is_rejected_before_model_load(term, error):
    cfg = config(predocker={"predocker_terms": {"p": term}})
    cfg.mutator.mutator_terms.m.predocker = "p"
    with pytest.raises(StartupValidationError, match=error):
        validate_startup_config(cfg, check_dependencies=False)








def test_predocker_consumer_merges_selected_alias_before_resolve(monkeypatch):
    from astrolabe.core import global_config
    from astrolabe.structure_processors.base import (
        StructureProcessor, StructureProcessorRegistry, initialize_predockers,
    )
    class Probe(StructureProcessor):
        def __init__(self, *, value, _type):
            self.value = value
        def _run_impl(self, input_file):
            return input_file
    monkeypatch.setitem(StructureProcessorRegistry._registry, "probe", Probe)
    cfg = OmegaConf.create({
        "target": 7,
        "predocker": {
            "probe": {"value": "${missing.value}"},
            "enabled_aliases": ["p"],
            "predocker_terms": {
                "p": {"_type": "probe", "value": "${target}"},
                "unused": {"_type": "unknown"},
            },
        },
    })
    global_config.reset()
    try:
        initialize_predockers(cfg.predocker)
        assert global_config.components.predockers["p"].value == 7
        assert set(global_config.components.predockers) == {"p"}
    finally:
        global_config.reset()
