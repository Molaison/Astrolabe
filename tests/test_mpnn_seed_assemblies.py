"""Step-one MPNN selection must agree with the stage's positive assemblies."""
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from astrolabe.config.startup_validation import StartupValidationError, validate_startup_config


def _config(tmp_path, oligos):
    defaults = OmegaConf.load(Path(__file__).parents[1] / "config/components/mutator/LigandMPNN.yaml")
    return OmegaConf.create({
        "enable_pyrosetta": False, "dry_run": True, "seed": 1, "exclude_AA": [],
        "seqs": {"A": "CA", "B": "A"}, "named_files": {"ref": str(tmp_path / "source.pdb")},
        "structure_references": {"seed": {"file": "ref", "chain_map": {"X": "A", "Y": "B"}, "oligo": "AB"}},
        "weight_path": {"ligandmpnn": str(tmp_path)},
        "mutator": {"LigandMPNN": defaults, "mutator_terms": {"design": {
            "_type": "mpnn", "backend": "ligandmpnn", "initial_structure_reference": "seed"}}},
        "evaluator": {"evaluator_terms": {"model": {"_type": "dummy", "write_structure": True}}},
        "stages": {"default": {"oligo": oligos, "mutators": ["design"], "evaluator": "model",
                               "mutation_num": 1, "weighted_score_expression": "0"}},
    })


@pytest.mark.parametrize("oligos", [["AB", "A"], ["~AB", "A"], ["-AB"], ["-AB", "~A"]])
def test_seed_rejects_multiple_wrong_or_no_active_assemblies(tmp_path, oligos):
    cfg = _config(tmp_path, oligos)
    with pytest.raises(StartupValidationError, match=r"design.initial_structure_reference.*one active assembly"):
        validate_startup_config(cfg, check_dependencies=False)
    del cfg.mutator.mutator_terms.design.initial_structure_reference
    validate_startup_config(cfg, check_dependencies=False)


def test_seed_allows_negative_and_ignored_assemblies(tmp_path):
    cfg = _config(tmp_path, ["AB", "-A", "~B"])
    messages = []
    validate_startup_config(cfg, check_dependencies=False, preview_messages=messages)
    assert any("step=1 initial_structure_reference=seed" in note for note in messages)


def test_later_assembly_cannot_supply_step_one_reference(tmp_path):
    cfg = _config(tmp_path, ["A"])
    cfg.stages.later = {"_entrance": "False", "oligo": ["AB"]}
    with pytest.raises(StartupValidationError, match=r"design.initial_structure_reference.*one active assembly"):
        validate_startup_config(cfg, check_dependencies=False)


def test_early_transition_uses_actual_step_one_assemblies(tmp_path):
    cfg = _config(tmp_path, ["AB", "A"])
    cfg.stages.next = {"_entrance": "True", "oligo": ["AB", "-A"]}
    validate_startup_config(cfg, check_dependencies=False)
    cfg.stages.next.oligo = ["AB", "A"]
    with pytest.raises(StartupValidationError, match=r"design.initial_structure_reference.*one active assembly"):
        validate_startup_config(cfg, check_dependencies=False)


def test_runtime_selection_and_preview_agree(tmp_path):
    from astrolabe.design.stage_manager import StageUnit
    from astrolabe.evaluators.scores import Scores
    from astrolabe.mutators.ligandmpnn import LigandMPNNMutator

    cfg = _config(tmp_path, ["~B", "AB", "-A"])
    stage = StageUnit(**OmegaConf.to_container(cfg.stages.default))
    active = LigandMPNNMutator(None, initial_structure_reference="seed").structure_input_assemblies(
        Scores(names=stage.oligo),
        {"ignored_complexes": stage.ignored_complexes, "negative_design_complexes": stage.negative_design_complexes},
    )
    assert active == ["AB"]
    validate_startup_config(cfg, check_dependencies=False)


def test_rejected_step_zero_transition_keeps_default_assembly(tmp_path):
    cfg = _config(tmp_path, ["AB"])
    cfg.stages.next = {"_entrance": "True", "oligo": ["AB", "A"], "acceptance_gate": "False"}
    cfg.stages.later = {"_entrance": "True", "oligo": ["AB", "A"]}
    validate_startup_config(cfg, check_dependencies=False)
    cfg.stages.default.oligo = ["AB", "A"]
    cfg.stages.next.oligo = ["AB"]
    with pytest.raises(StartupValidationError, match=r"design.initial_structure_reference.*one active assembly"):
        validate_startup_config(cfg, check_dependencies=False)


def test_score_dependent_entry_commit_is_checked_at_runtime(tmp_path):
    cfg = _config(tmp_path, ["AB"])
    cfg.stages.next = {"_entrance": "True", "oligo": ["AB", "A"], "acceptance_gate": "stage_entry < 0"}
    validate_startup_config(cfg, check_dependencies=False)
    cfg.stages.next.acceptance_gate = "True"
    with pytest.raises(StartupValidationError, match=r"design.initial_structure_reference.*one active assembly"):
        validate_startup_config(cfg, check_dependencies=False)
