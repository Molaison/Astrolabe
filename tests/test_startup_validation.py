from __future__ import annotations

import sys

from omegaconf import OmegaConf
import pytest

from astrolabe.startup_validation import StartupValidationError, validate_startup_config


def config(**updates):
    value = {
        "seed": 17, "steps": 2,
        "evaluator": {"evaluator_terms": {"first": {"_type": "sequence"}}},
        "mutator": {"mutator_terms": {"m": {"_type": "mcmc"}}},
        "stages": {"default": {"evaluator": "first", "mutators": ["m"],
                               "weighted_score_expression": "0", "mutation_num": 1}},
    }
    value.update(updates)
    return OmegaConf.create(value)


def test_aggregate_config_errors_without_scientific_imports():
    before = set(sys.modules)
    cfg = config(seed=-1, steps="many", evaluator={"evaluator_terms": {
        "first": {"_type": "unknown-model"},
        "broken": {},
    }}, stages={"default": {"evaluator": "first"},
                "later": {"evaluator": "broken", "weighted_score_expression": "a + )"}})
    with pytest.raises(StartupValidationError) as caught:
        validate_startup_config(cfg, check_dependencies=False)
    text = str(caught.value)
    for fragment in ("unknown-model", "broken._type", "weighted_score_expression", "seed", "steps"):
        assert fragment in text
    assert not {"torch", "pyrosetta", "jax", "run"} & (set(sys.modules) - before)


@pytest.mark.parametrize("mode", ["resident_serial", "adaptive"])
def test_inprocess_af2_rejects_same_process_resource_owner(mode, monkeypatch):
    monkeypatch.delenv("ASTROLABE_RESOURCE_SOCKET", raising=False)
    cfg = config(
        evaluator={"evaluator_terms": {"first": {
            "_type": "alphafold2", "execution_mode": "in_process",
        }}},
        execution={"mode": mode},
    )
    before = set(sys.modules)
    with pytest.raises(StartupValidationError, match="in_process.*execution.mode=legacy"):
        validate_startup_config(cfg, check_dependencies=False)
    assert not {"torch", "pyrosetta", "jax", "run"} & (set(sys.modules) - before)


def test_later_stage_alias_cannot_disappear():
    cfg = config()
    cfg.stages.later = {"evaluator": "typo"}
    with pytest.raises(StartupValidationError, match="typo.*undefined"):
        validate_startup_config(cfg, check_dependencies=False)


def test_invalid_config_fails_before_gpu_selection_or_application(monkeypatch):
    from astrolabe import cli
    monkeypatch.setattr(cli, "_maybe_autoselect_cuda_visible_devices",
                        lambda **kw: pytest.fail("GPU selection ran before validation"))
    with pytest.raises(StartupValidationError, match="steps"):
        cli._run_from_config(config(steps=-1), autoselect_gpu=True)


def test_python_api_fails_before_runner_import(monkeypatch):
    from astrolabe import app
    monkeypatch.setattr(app, "_load_run_module",
                        lambda: pytest.fail("runner imported before validation"))
    with pytest.raises(StartupValidationError, match="steps"):
        app.Astrolabe(config(steps=-1)).run()


def test_parallel_without_independent_seed_rejected():
    cfg = config()
    cfg.evaluator.initialization = {"workers": 2}
    with pytest.raises(StartupValidationError, match="initialization.seed"):
        validate_startup_config(cfg, check_dependencies=False)


def test_resolved_stage_and_expression_cycle():
    cfg = config()
    cfg.chosen = "first"
    cfg.score = "x"
    cfg.stages.default.evaluator = "${chosen}"
    cfg.stages.default.weighted_score_expression = "${score}"
    cfg.loss = {"expression_terms": {"x": "y", "y": "x"}}
    with pytest.raises(StartupValidationError, match="cyclic dependency"):
        validate_startup_config(cfg, check_dependencies=False)
    cfg.score = "0"
    validate_startup_config(cfg, check_dependencies=False)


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


@pytest.mark.parametrize("overlay,fragment", [
    ({"initializer": {"mode": "wrong"}}, "unknown initializer"),
    ({"structure_start": {"mode": "wrong"}}, "structure_start.mode"),
])
def test_other_config_is_rejected_early(overlay, fragment):
    with pytest.raises(StartupValidationError, match=fragment):
        validate_startup_config(config(**overlay), check_dependencies=False)


@pytest.mark.parametrize("term, error", [
    (None, "unknown predocker alias"),
    ({"_type": "not_a_predocker"}, "unknown predocker 'not_a_predocker'"),
])
def test_active_predocker_is_rejected_before_model_load(term, error):
    cfg = config(predocker={"predocker_terms": {"p": term}})
    cfg.mutator.mutator_terms.m.predocker = "p"
    with pytest.raises(StartupValidationError, match=error):
        validate_startup_config(cfg, check_dependencies=False)


def test_stage_and_active_loss_fail_before_construction():
    cfg = config()
    cfg.stages.default.pop("mutation_num")
    with pytest.raises(StartupValidationError, match="stages.default.mutation_num"):
        validate_startup_config(cfg, check_dependencies=False)
    cfg.stages.default.mutation_num = 1
    cfg.stages.default.active_loss_terms = ["unknown"]
    with pytest.raises(StartupValidationError, match="unknown loss alias"):
        validate_startup_config(cfg, check_dependencies=False)


@pytest.mark.parametrize("bad", ["nonsense", "NaN", float("nan"), float("inf"), [1]])
@pytest.mark.parametrize("stage_name", ["default", "later"])
def test_invalid_stage_mutation_num_fails_preflight(stage_name, bad):
    cfg = config()
    if stage_name == "later":
        cfg.stages.later = {"_entrance": "True", "mutation_num": bad}
    else:
        cfg.stages.default.mutation_num = bad
    with pytest.raises(StartupValidationError, match=rf"stages\.{stage_name}\.mutation_num"):
        validate_startup_config(cfg, check_dependencies=False)


def test_loss_extra_and_required_parameters():
    cfg = config(loss={"loss_terms": {"fraction": {"_type": "sequence_residue_fraction"}}})
    with pytest.raises(StartupValidationError, match="fraction.included_protomers"):
        validate_startup_config(cfg, check_dependencies=False)
    cfg.loss.loss_terms.fraction.included_protomers = "A"
    cfg.loss.loss_terms.fraction.residues = "A"
    cfg.loss.loss_terms.fraction.typo = 1
    with pytest.raises(StartupValidationError, match="fraction.typo"):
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
        assert global_config.predockers["p"].value == 7
        assert set(global_config.predockers) == {"p"}
    finally:
        global_config.reset()
