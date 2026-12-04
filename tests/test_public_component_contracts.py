import sys

from omegaconf import OmegaConf
import pytest

from astrolabe.backend_startup import validate_backend_settings
from astrolabe.component_contracts import INFERENCE_FIELDS, normalize_evaluator_options
from astrolabe.startup_validation import StartupValidationError, validate_startup_config


@pytest.mark.parametrize("kind,options", [
    ("alphafold3", {"recycles": 3, "num_recycles": 4}),
    ("protenix", {"recycles": 3, "model": {"N_cycle": 4}}),
    ("boltz", {"samples": 3, "diffusion_samples": 4}),
])
def test_conflicting_spellings_in_same_layer_fail(kind, options):
    with pytest.raises(ValueError, match="conflicts"):
        normalize_evaluator_options(kind, options)


@pytest.mark.parametrize("kind,options", [
    ("alphafold2", {"samples": 2}),
    ("alphafold3", {"diffusion_steps": 10}),
    ("sequence", {"recycles": 3}),
])
def test_unsupported_common_controls_are_not_ignored(kind, options):
    with pytest.raises(ValueError, match="does not expose"):
        normalize_evaluator_options(kind, options)


@pytest.mark.parametrize("options,field", [
    ({"adam": {"lr": 1}}, "adam"),
    ({"c_s": 1}, "c_s"),
    ({"model": {"pairformer": {"n_blocks": 1}}}, "model.pairformer"),
    ({"model": {"constraint_embedder": {"pocket_embedder": {"enable": True}}}}, "model.constraint_embedder"),
    ({"data": {"train_sets": ["bad"]}}, "data.train_sets"),
    ({"sample_diffusion": {"sigma_data": 1}}, "sample_diffusion.sigma_data"),
    ({"sample_diffusion": {"N_sample_mini_rollout": 1}}, "sample_diffusion.N_sample_mini_rollout"),
    ({"skip_amp": {"confidence_head": False}}, "skip_amp"),
    ({"input_json_path": "frozen.json"}, "input_json_path"),
    ({"dump_dir": "/elsewhere"}, "dump_dir"),
])
def test_native_training_architecture_and_request_overrides_fail(options, field):
    before = set(sys.modules)
    errors = validate_backend_settings("evaluator", "protenix", options,
                                      path="evaluator.evaluator_terms.fold", check_paths=False)
    assert any(f".{field}:" in error for error in errors)
    assert not {"torch", "jax", "pyrosetta"} & (set(sys.modules) - before)


@pytest.mark.parametrize("extra", [{"mutation_num": 4}, {"mutator": {"mutation_num": 4}}])
def test_legacy_count_location_fails_before_model_import(extra):
    config = OmegaConf.create({"steps": 0, "seed": 17,
                              "evaluator": {"evaluator_terms": {"fold": {"_type": "sequence"}}},
                              "mutator": {"mutator_terms": {"m": {"_type": "mcmc"}}},
                              "stages": {"default": {"evaluator": "fold", "mutators": ["m"],
                                                      "weighted_score_expression": "0", "mutation_num": 1}}})
    config = OmegaConf.merge(config, extra)
    with pytest.raises(StartupValidationError, match=r"obsolete count location; configure stages\.\*\.mutation_num"):
        validate_startup_config(config, check_dependencies=False)
