"""CPU-only input, startup and score contracts; never imports BioEmu2 weights."""
from dataclasses import replace
import sys

import pytest
from astrolabe.core.folding_input import Input, Ligand, ProteinChain
from astrolabe.evaluators.bioemu2 import BioEmu2Evaluator
from astrolabe.structure_only_startup import validate_structure_only_scores
@pytest.fixture
def options(tmp_path):
    return dict(python_bin=sys.executable, cache_dir=str(tmp_path))


@pytest.mark.parametrize("change", [
    {"chains": [Ligand(id="A", ccd_ids=["CFF"])]},
    {"chains": [ProteinChain(id="A", sequence="ACDE", ptms=[("SEP", 2)])]},
    {"chains": [ProteinChain(id="A", sequence="ACDX", ptms=[])]},
    {"bonded_atom_pairs": [("A", 1, "SG", "A", 2, "SG")]},
    {"cyclic_chain_ids": ["A"]},
    {"cyclic_relative_patches": [object()]},
])
def test_unsupported_inputs_fail_before_subprocess(options, tmp_path, change):
    evaluator = BioEmu2Evaluator(output_dir=tmp_path / "raw", **options)
    data = Input(name="A", chains=[ProteinChain(id="A", sequence="ACDE", ptms=[])], rng_seeds=[17])
    with pytest.raises(ValueError):
        evaluator.prepare_input({"A": replace(data, **change)}, {})
    assert not evaluator.output_dir.exists()


def test_builtin_confidence_expression_is_rejected_without_defined_loss():
    errors = validate_structure_only_scores(
        active_evaluators=[("emu", "bioemu2", None, {})], active_mutators=[],
        active_losses={}, stages={"default": {"evaluator": "emu", "weighted_score_expression": "quality"}},
        expression_terms={"quality": "plddt"},
    )
    assert any("no confidence metrics" in error and "plddt" in error for error in errors)


def test_confidence_in_separate_prediction_stage_does_not_reject_structure_stage():
    errors = validate_structure_only_scores(
        active_evaluators=[("emu", "bioemu2", None, {}), ("fold", "alphafold3", None, {})],
        active_mutators=[("confidence_mutator", "mcmc", {"position_selector": "bfactor(0, 70)"})],
        active_losses={"confidence": {"_type": "plddt"}, "rg": {"_type": "radius_of_gyration"}},
        stages={
            "default": {"evaluator": "emu", "weighted_score_expression": "rg",
                        "active_loss_terms": ["rg"], "mutators": ["plain"]},
            "refold": {"evaluator": "fold", "weighted_score_expression": "confidence",
                       "active_loss_terms": ["confidence"], "mutators": ["confidence_mutator"]},
        },
    )
    assert errors == []
