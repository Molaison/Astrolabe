"""Regression tests for Phase 6 Step 1 (T6.3): single construction-config normalization boundary."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path
import subprocess
import sys

from omegaconf import OmegaConf
import pytest

from astrolabe.cli import main as cli
from astrolabe.config.environment_plan import plan_environment, selected_configuration
from astrolabe.config.run_config_lifecycle import (
    build_persisted_run_config,
    prepare_effective_config,
    resolve_construction_config,
)
from astrolabe.runtime.runtime_requirements import task_requirements
from astrolabe.runtime.runtime_usage import analyze_runtime_usage
from astrolabe.config.startup_validation import StartupValidationError, validate_startup_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _minimal_valid_task(**updates):
    base = {
        "task_name": "phase6-norm-test",
        "seed": 17,
        "steps": 2,
        "enable_pyrosetta": False,
        "seqs": {"A": "AAAA"},
        "evaluator": {
            "dummy": {},
            "evaluator_terms": {"eval0": {"_type": "dummy"}},
        },
        "mutator": {
            "MCMC": {},
            "mutator_terms": {"m0": {"_type": "mcmc"}},
        },
        "stages": {
            "default": {
                "evaluator": "eval0",
                "mutators": ["m0"],
                "mutation_num": 1,
                "weighted_score_expression": "0",
            },
        },
    }
    base.update(updates)
    return base


def _construction_cases():
    return [
        pytest.param(
            _minimal_valid_task(),
            {"kind": "sequence_sampling", "sampling": {"method": "random"}},
            id="default_random",
        ),
        pytest.param(
            _minimal_valid_task(
                initializer={"kind": "sequence_sampling", "sampling": {"method": "aa_set", "aa_set": "AGST"}},
            ),
            {"kind": "sequence_sampling", "sampling": {"method": "aa_set", "aa_set": "AGST"}},
            id="sequence_sampling_aa_set",
        ),
        pytest.param(
            _minimal_valid_task(
                initializer={"kind": "sequence_sampling", "sampling": {"method": "x_mix", "aa_set": "A"}},
            ),
            {"kind": "sequence_sampling", "sampling": {"method": "x_mix", "aa_set": "A", "x_fraction": 0.8}},
            id="sequence_sampling_x_mix",
        ),
        pytest.param(
            _minimal_valid_task(
                initializer={"kind": "sequence_sampling", "sampling": {"method": "mask_mix", "mask_fraction": 0.5}},
            ),
            {"kind": "sequence_sampling", "sampling": {"method": "mask_mix", "mask_fraction": 0.5}},
            id="sequence_sampling_mask_mix",
        ),
        pytest.param(
            _minimal_valid_task(
                initializer={"kind": "sequence_sampling", "sampling": {"method": "pssm", "pssm": {"A": {"A": 1.0}}}},
            ),
            {"kind": "sequence_sampling", "sampling": {"method": "pssm", "pssm": {"A": {"A": 1.0}}}},
            id="sequence_sampling_pssm",
        ),
        pytest.param(
            _minimal_valid_task(
                named_files={"start_pdb": "/tmp/start.pdb"},
                structure_references={
                    "start_ref": {"file": "start_pdb", "chain_map": {"A": "A"}},
                },
                initializer={"kind": "from_mutator", "mutator": "m0", "structure": "start_ref"},
            ),
            {"kind": "from_mutator", "mutator": "m0", "structure": "start_ref"},
            id="from_mutator_canonical_reference",
        ),
        pytest.param(
            _minimal_valid_task(
                named_files={"start_pdb": "/tmp/start.pdb"},
                initializer={
                    "kind": "from_mutator",
                    "mutator": "m0",
                    "structure": {"source": "start_pdb", "chain_map": {"A": "A"}},
                },
            ),
            {"kind": "from_mutator", "mutator": "m0", "structure": "initializer_reference"},
            id="from_mutator_legacy_inline_structure_migration",
        ),
        pytest.param(
            _minimal_valid_task(
                mutator={
                    "MCMC": {},
                    "DPLM": {},
                    "mutator_terms": {
                        "m0": {"_type": "mcmc"},
                        "d0": {"_type": "dplm"},
                    },
                },
                initializer={"kind": "generator", "generator": "dplm", "dplm": {"num_samples": 2}},
            ),
            {
                "kind": "generator",
                "generator": "dplm",
                "mutator": None,
                "dplm": {"num_samples": 2},
                "dplm_alias": "d0",
            },
            id="generator_dplm_inferred_alias",
        ),
        pytest.param(
            _minimal_valid_task(
                initializer={
                    "kind": "generator",
                    "generator": "rfd3",
                    "rfd3": {"n_batches": 2, "diffusion_batch_size": 3, "sample_index": 5},
                },
            ),
            {
                "kind": "generator",
                "generator": "rfd3",
                "mutator": None,
                "rfd3": {"n_batches": 2, "diffusion_batch_size": 3, "sample_index": 5},
            },
            id="generator_rfd3",
        ),
    ]


@pytest.mark.parametrize(("raw_task", "expected_init"), _construction_cases())
@pytest.mark.parametrize("as_omegaconf", [False, True])
def test_resolve_construction_config_is_idempotent_across_all_kinds(raw_task, expected_init, as_omegaconf):
    cfg = OmegaConf.create(raw_task) if as_omegaconf else deepcopy(raw_task)

    first = resolve_construction_config(cfg)
    snapshot_after_first = OmegaConf.to_container(cfg, resolve=False) if as_omegaconf else deepcopy(cfg)

    second = resolve_construction_config(cfg)
    snapshot_after_second = OmegaConf.to_container(cfg, resolve=False) if as_omegaconf else deepcopy(cfg)

    assert first == expected_init
    assert second == expected_init
    assert snapshot_after_first == snapshot_after_second
    assert "structure_start" not in snapshot_after_second
    assert "reinitialize_random_segments_with_dplm" not in snapshot_after_second


def test_prepare_effective_config_copy_and_container_do_not_mutate_caller():
    raw_dict = _minimal_valid_task(
        named_files={"start_pdb": "/tmp/start.pdb"},
        initializer={
            "kind": "from_mutator",
            "mutator": "m0",
            "structure": {"source": "start_pdb", "chain_map": {"A": "A"}},
        },
    )
    original_snapshot = deepcopy(raw_dict)

    copied = prepare_effective_config(raw_dict, copy=True)
    assert raw_dict == original_snapshot
    assert copied["initializer"]["structure"] == "initializer_reference"
    assert "initializer_reference" in copied["structure_references"]

    omegaconf_cfg = OmegaConf.create(raw_dict)
    container = prepare_effective_config(omegaconf_cfg, to_container=True)
    assert isinstance(container, dict)
    assert OmegaConf.to_container(omegaconf_cfg, resolve=False) == original_snapshot
    assert container["initializer"]["structure"] == "initializer_reference"


def test_rfd3_interpolated_sample_selection_validated_idempotently():
    cfg = OmegaConf.create(
        _minimal_valid_task(
            batch_count=2,
            initializer={
                "kind": "generator",
                "generator": "rfd3",
                "rfd3": {
                    "n_batches": "${batch_count}",
                    "diffusion_batch_size": 2,
                    "sample_index": 3,
                },
            },
        )
    )
    first = resolve_construction_config(cfg)
    second = resolve_construction_config(cfg)
    assert first == second
    assert first["generator"] == "rfd3"

    cfg.initializer.rfd3.sample_index = 4
    with pytest.raises(ValueError, match="sample_index=4 is outside"):
        resolve_construction_config(cfg)


_INVALID_CONSTRUCTION_CASES = [
    pytest.param(
        _minimal_valid_task(initializer={"mode": "random"}),
        "initializer.mode is retired",
        id="retired_initializer_mode",
    ),
    pytest.param(
        _minimal_valid_task(reinitialize_random_segments_with_dplm=True),
        "reinitialize_random_segments_with_dplm is retired",
        id="retired_dplm_flag",
    ),
    pytest.param(
        _minimal_valid_task(initializer={"kind": "not_a_kind"}),
        "initializer.kind must be one of",
        id="unknown_initializer_kind",
    ),
    pytest.param(
        _minimal_valid_task(initializer={"kind": "from_mutator", "mutator": "m0"}),
        "from_mutator requires initializer.structure reference",
        id="from_mutator_missing_structure",
    ),
    pytest.param(
        _minimal_valid_task(
            initializer={
                "kind": "generator",
                "generator": "rfd3",
                "rfd3": {"n_batches": 1, "diffusion_batch_size": 1, "sample_index": 2},
            },
        ),
        "sample_index=2 is outside",
        id="rfd3_out_of_range_sample_index",
    ),
    pytest.param(
        _minimal_valid_task(
            initializer={"kind": "sequence_sampling", "sampling": {"method": "mask_mix", "mask_fraction": 1.5}},
        ),
        "within \\[0, 1\\]",
        id="invalid_sampling_fraction",
    ),
    pytest.param(
        _minimal_valid_task(
            initializer={"kind": "from_mutator", "mutator": "m0", "structure": "missing_ref"},
        ),
        "unknown structure reference 'missing_ref'",
        id="unknown_structure_reference",
    ),
    pytest.param(
        _minimal_valid_task(note="uses ${initializer.aa_set}"),
        "Retired sampling reference",
        id="retired_sampling_interpolation",
    ),
]


@pytest.mark.parametrize(("bad_task", "pattern"), _INVALID_CONSTRUCTION_CASES)
def test_invalid_construction_configs_rejected_across_all_boundaries(bad_task, pattern):
    with pytest.raises(ValueError, match=pattern):
        resolve_construction_config(deepcopy(bad_task))

    with pytest.raises(ValueError, match=pattern):
        prepare_effective_config(deepcopy(bad_task), copy=True)

    with pytest.raises(ValueError, match=pattern):
        build_persisted_run_config(OmegaConf.create(bad_task))

    with pytest.raises(StartupValidationError, match=pattern):
        validate_startup_config(OmegaConf.create(bad_task), check_dependencies=False, resolve_environment=False)

    with pytest.raises(ValueError, match=pattern):
        selected_configuration(OmegaConf.create(bad_task))

    with pytest.raises(ValueError, match=pattern):
        plan_environment(deepcopy(bad_task))

    with pytest.raises(ValueError, match=pattern):
        task_requirements(deepcopy(bad_task), inspect_installation=False)

    with pytest.raises(ValueError, match=pattern):
        analyze_runtime_usage(deepcopy(bad_task))


def test_mutated_config_revalidates_and_rejects_after_initial_normalization():
    cfg = OmegaConf.create(_minimal_valid_task())
    resolve_construction_config(cfg)
    assert cfg.initializer.kind == "sequence_sampling"

    cfg.initializer = {"kind": "from_mutator", "mutator": "m0", "structure": "nonexistent"}
    with pytest.raises(StartupValidationError, match="unknown structure reference 'nonexistent'"):
        validate_startup_config(cfg, check_dependencies=False, resolve_environment=False)


def test_cli_run_boundary_normalizes_valid_and_rejects_invalid_configs(tmp_path):
    from hydra.core.global_hydra import GlobalHydra

    valid_yaml = tmp_path / "valid.yaml"
    valid_yaml.write_text(
        OmegaConf.to_yaml(_minimal_valid_task(
            initializer={"kind": "sequence_sampling", "sampling": {"method": "x_mix", "aa_set": "AG"}},
        )),
        encoding="utf-8",
    )
    invalid_yaml = tmp_path / "invalid.yaml"
    invalid_yaml.write_text(
        OmegaConf.to_yaml(_minimal_valid_task(initializer={"mode": "random"})),
        encoding="utf-8",
    )
    try:
        captured = []
        parser = cli._build_parser()
        ns = parser.parse_args(["run", "--standalone", str(valid_yaml), "--overrides", "env=env"])
        ns._capture_run_config = captured.append
        assert cli._cmd_run(ns) == 0
        assert len(captured) == 1
        assert OmegaConf.to_container(captured[0].initializer, resolve=False) == {
            "kind": "sequence_sampling",
            "sampling": {"method": "x_mix", "aa_set": "AG", "x_fraction": 0.8},
        }

        bad_ns = parser.parse_args(["run", "--standalone", str(invalid_yaml), "--overrides", "env=env"])
        bad_ns._capture_run_config = lambda _cfg: None
        with pytest.raises(ValueError, match="initializer.mode is retired"):
            cli._cmd_run(bad_ns)
    finally:
        GlobalHydra.instance().clear()


def test_run_module_helpers_delegate_to_single_lifecycle_boundary():
    import run as run_module

    cfg = OmegaConf.create(
        _minimal_valid_task(
            initializer={"kind": "sequence_sampling", "sampling": {"method": "aa_set", "aa_set": "A"}},
        )
    )
    assert run_module._resolve_initializer_mode(cfg) == "sequence_sampling"
    assert OmegaConf.to_container(cfg.initializer, resolve=False) == {
        "kind": "sequence_sampling",
        "sampling": {"method": "aa_set", "aa_set": "A"},
    }

    legacy_cfg = OmegaConf.create(_minimal_valid_task(reinitialize_random_segments_with_dplm=True))
    with pytest.raises(ValueError, match="reinitialize_random_segments_with_dplm is retired"):
        run_module.reinitialize_random_segments_with_dplm(legacy_cfg)


@pytest.mark.parametrize(
    "first_module",
    [
        "astrolabe.config.run_config_lifecycle",
        "astrolabe.runtime.runtime_usage",
        "astrolabe.runtime.runtime_requirements",
        "astrolabe.config.environment_plan",
        "astrolabe.config.startup_validation",
        "astrolabe.cli.main",
    ],
)
def test_no_circular_imports_and_cold_startup_stays_model_free(first_module):
    snippet = f"""
import importlib
import sys

importlib.import_module({first_module!r})
from astrolabe.config.run_config_lifecycle import resolve_construction_config, prepare_effective_config
from astrolabe.runtime.runtime_usage import analyze_runtime_usage
from astrolabe.runtime.runtime_requirements import task_requirements
from astrolabe.config.environment_plan import plan_environment
from astrolabe.config.startup_validation import validate_startup_config

sample = {{"enable_pyrosetta": False}}
resolved = resolve_construction_config(dict(sample))
assert resolved == {{"kind": "sequence_sampling", "sampling": {{"method": "random"}}}}
prepared = prepare_effective_config(sample, copy=True)
assert prepared["initializer"] == resolved
assert analyze_runtime_usage(sample).evaluator_terms == {{}}
assert "absl" in task_requirements(sample, inspect_installation=False)["required_imports"]
assert not ({{"torch", "pyrosetta", "jax"}} & set(sys.modules))
"""
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_architecture_ratchet_reports_single_normalize_construction_config_callsite():
    ratchet_path = REPO_ROOT / "scripts" / "validation" / "architecture_ratchet.py"
    spec = importlib.util.spec_from_file_location("architecture_ratchet", ratchet_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    metrics, _details = module.collect_metrics()
    assert metrics["normalize_construction_config_callsites"] == 1
