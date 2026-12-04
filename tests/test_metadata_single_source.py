"""Contracts for the model-free metadata used by startup and environment planning."""

import subprocess
import sys

from omegaconf import OmegaConf
import pytest

from astrolabe.backend_catalog import BACKENDS, get_backend, normalize_initializer_mode
from astrolabe.component_config import _declared_backend_defaults
from astrolabe.environment_plan import plan_environment
from astrolabe.loss_metadata import loss_index, pyrosetta_loss_types
from astrolabe.predocker_config import SMALL_MOLECULE_METHODS
from astrolabe.runtime_requirements import task_requirements
from astrolabe.runtime_usage import analyze_runtime_usage
from astrolabe.startup_validation import validate_startup_config


def _plan_processor(kind, **options):
    predocker_defaults = {name: {} for name in _declared_backend_defaults("predocker")}
    return plan_environment({
        "enable_pyrosetta": False,
        "mutator": {
            "MCMC": {},
            "mutator_terms": {"design": {"_type": "mcmc", "predocker": "prepare"}},
        },
        "predocker": {
            **predocker_defaults,
            "predocker_terms": {"prepare": {"_type": kind, **options}},
        },
    })


def test_processor_software_plan_matches_catalog():
    reconciled = {
        "all_alanine": ("biotite",),
        "chemnet_placer": ("chemnet_placer",),
        "ligand_centroid_alignment": ("openbabel", "prody"),
        "ligand_fpocket_alignment": ("openbabel", "fpocket", "prody"),
    }
    for name, software in reconciled.items():
        assert get_backend(name, component="processor").software == software

    for backend in BACKENDS:
        if backend.component != "processor":
            continue
        for alias in backend.aliases:
            if alias == "RAPiDock":
                with pytest.raises(ValueError, match="temporarily disabled"):
                    _plan_processor(alias)
            elif alias != "small_molecule":  # The method chooses its concrete processor below.
                assert set(_plan_processor(alias)["software_roots"]) == set(backend.software), alias

    for method, implementation in SMALL_MOLECULE_METHODS.items():
        expected = get_backend(implementation, component="processor").software
        assert set(_plan_processor("small_molecule", method=method)["software_roots"]) == set(expected)
    vina = set(get_backend("autodock_vina", component="processor").software)
    assert set(_plan_processor("autodock_vina", all_alanine=True)["software_roots"]) == vina | {"biotite"}
    assert _plan_processor("symmetry_canonicalizer", backend="rpxdock")["software_roots"] == ["rpxdock"]


@pytest.mark.parametrize(("canonical", "legacy"), [
    ("random", ("none", "default")),
    ("aa_set", ("aa-set", "aaset")),
    ("mask_mix", ("mask-mix", "maskmix")),
    ("all_a", ("all-a", "alla")),
    ("x_mix", ("x-mix", "xmix")),
    ("pssm", ()),
    ("structure", ("start-from-structure", "start_from_structure", "existing-structure", "existing_structure")),
    ("dplm", ()),
    ("rfd3", ("rfd-3",)),
    ("from_mutator", ()),
    ("sequence_sampling", ()),
    ("generator", ()),
])
def test_initializer_mode_spellings(canonical, legacy):
    for value in (canonical, *legacy):
        assert normalize_initializer_mode(value) == canonical
        assert normalize_initializer_mode(f" {value.upper()} ") == canonical


def test_initializer_normalization_does_not_choose_defaults_or_validate():
    assert normalize_initializer_mode(None) == normalize_initializer_mode("") == ""
    assert normalize_initializer_mode("unknown") == "unknown"


def test_legacy_rfd3_and_canonical_initializer_have_the_same_plan():
    options = {"chain_map": {"A": "A"}, "repo_path": "repo", "ckpt_path": "checkpoint", "python_bin": "python3"}
    init = {"kind": "generator", "generator": "rfd3", "mutator": None, "rfd3": options}
    canonical = {"enable_pyrosetta": False, "initializer": init}
    legacy = {"enable_pyrosetta": False, "initializer": {"mode": "rfd-3", "rfd3": options}}

    plans = [plan_environment(config) for config in (canonical, legacy)]
    assert plans[0] == plans[1]
    assert plans[0]["software_roots"] == ["rfd3"]
    assert "weight_path.rfd3" in plans[0]["required_env_keys"]
    cfg = OmegaConf.create(legacy)
    validate_startup_config(cfg, check_dependencies=False, resolve_environment=False)
    assert OmegaConf.to_container(cfg.initializer) == init


def test_argparser_and_runtime_usage_require_the_initializer_only_dplm_alias(tmp_path):
    from astrolabe.argparser import parse_arguments

    raw = {
        "task_name": "initializer-alias", "seed": 17, "debug": False, "named_files": None,
        "seqs": {"A": "AAA"}, "types": None,
        "initializer": {"mode": "DPLM", "dplm_alias": "initial"},
        "mutator": {
            "mutator_terms": {"stage": {"_type": "mcmc"}, "initial": {"_type": "dplm"}},
            "selector_expression": None,
        },
        "stages": {"default": {"mutators": ["stage"]}},
    }
    assert list(analyze_runtime_usage(raw).mutator_terms) == ["stage", "initial"]
    del raw["mutator"]["mutator_terms"]["initial"]
    with pytest.raises(ValueError, match="including initializer Mutator aliases.*initial"):
        parse_arguments(OmegaConf.create(raw), existing_run_dir=tmp_path,
                        persist_config=False, retain_default_raw=True)


def test_pyrosetta_classification_matches_scoring_paths():
    native = pyrosetta_loss_types()
    assert native <= loss_index().keys()
    for backend in BACKENDS:
        if backend.component == "loss" and "pyrosetta" in backend.software:
            assert set(backend.aliases) <= native
    assert {
        "com_distance",  # Unlike the PAE losses, it requires a Rosetta Pose.
        "protomer_shape_complementarity", "ligand_shape_complementarity",
        "interface_shape_complementarity", "sap_score", "ph_binding_endpoint",
        "ph_core_network", "ph_score", "contact_molecular_surface_norm", "interface_holes",
    } <= native
    assert native.isdisjoint({
        "ipae", "ipae_min", "ipae_minimal", "ipae_max", "ligand_pocket_occupancy",
        "ligand_aligned_reference_pose_distance", "bindcraft_interface_nres",
        "bindcraft_binder_loop_pct", "proton_state_gap", "rosetta_crystal_metric",
    })


@pytest.mark.parametrize("implicit", [False, True])
def test_requirements_use_pyrosetta_classification_for_selected_losses(implicit):
    for name, expected in (("ipae_min", False), ("com_distance", True), ("ph_score", True)):
        config = {"enable_pyrosetta": False}
        if implicit:
            config["stages"] = {"default": {"weighted_score_expression": name}}
        else:
            config["loss"] = {"loss_terms": {"selected": {"_type": name}}}
        requirements = task_requirements(config, inspect_installation=False)
        assert ("pyrosetta" in requirements["required_imports"]) is expected, name


def test_startup_validates_against_the_cold_loss_index():
    # The runtime registry, if loaded by other tests, would mask a source-index gap.
    program = """
import sys

from omegaconf import OmegaConf
from astrolabe.loss_metadata import loss_index
from astrolabe.startup_validation import StartupValidationError, validate_startup_config

index = loss_index()
assert index["sequence_residue_fraction"].required_params == ("included_protomers", "residues")
assert "ca_cutoff" in index["ipae"].optional_params
assert index["cross_iptm"].supports_oligomer_specific
assert index["bindcraft_interface_aa_count_A"].description.endswith("for A (hotspot residues)")
assert "selector" in index["peptide_pore_occlusion"].optional_params
assert "selector" not in index["peptide_terminal_distance"].optional_params

terms = {
    "fraction": {"_type": "sequence_residue_fraction", "included_protomers": "A", "residues": "A"},
    "pae": {"_type": "ipae", "ca_cutoff": 7.0},
    "chain_pair": {"_type": "cross_iptm"},
    "iface_count": {"_type": "bindcraft_interface_aa_count_A", "chain_a": "A", "chain_b": "B"},
    "plug": {"_type": "peptide_terminal_distance", "binder_chain": "B"},
}
cfg = OmegaConf.create({"enable_pyrosetta": False, "loss": {"loss_terms": terms}})
cache = loss_index.cache_info()
assert validate_startup_config(cfg, check_dependencies=False) == terms
assert loss_index.cache_info().misses == cache.misses
assert loss_index.cache_info().hits > cache.hits

del cfg.loss.loss_terms.fraction.residues
cfg.loss.loss_terms.pae.typo = 1
try:
    validate_startup_config(cfg, check_dependencies=False)
except StartupValidationError as exc:
    assert "fraction.residues: required" in str(exc)
    assert "pae.typo: invalid parameter" in str(exc)
else:
    raise AssertionError("startup accepted invalid loss parameters")
assert not {"astrolabe.losses", "torch", "pyrosetta", "jax"} & sys.modules.keys()
"""
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_run_and_cli_interactive_share_loss_metadata_single_source():
    from astrolabe.app import _load_run_module
    from astrolabe.cli_interactive import _loss_index_from_source
    from astrolabe.loss_metadata import PYROSETTA_LOSS_TYPES, loss_index

    run_module = _load_run_module()
    assert run_module.PYROSETTA_LOSS_TYPES is PYROSETTA_LOSS_TYPES

    cli_index = _loss_index_from_source()
    canonical = loss_index()
    assert set(cli_index.keys()) == set(canonical.keys())
    for name, spec in canonical.items():
        assert cli_index[name]["required_params"] == list(spec.required_params)
        assert cli_index[name]["optional_params"] == list(spec.optional_params)
        assert cli_index[name]["supports_oligomer_specific"] is bool(spec.supports_oligomer_specific)
