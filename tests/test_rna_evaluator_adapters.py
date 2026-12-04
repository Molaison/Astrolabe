from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from astrolabe.core.folding_input import Input, RnaChain
from astrolabe.evaluators.rna import RnaEvaluator
def rna_input(*sequences):
    return Input(
        name="rna",
        chains=[
            RnaChain(id=chr(65 + i), sequence=seq, modifications=[])
            for i, seq in enumerate(sequences)
        ],
        rng_seeds=[17],
    )


def test_rna_requests_have_private_directories_and_preserve_seed(tmp_path):
    evaluator = RnaEvaluator("numonomer", tmp_path, {"device": "cpu"})
    first = evaluator.prepare_input({"A": rna_input("ACGU")}, {"step": 2})["A"]
    second = evaluator.prepare_input({"A": rna_input("ACGU")}, {"step": 2})["A"]
    assert first["seed"] == second["seed"] == 17
    assert first["output_dir"] != second["output_dir"]
    assert Path(first["output_dir"]).parent == tmp_path


def test_multichain_validates_all_chains_before_creating_outputs(tmp_path):
    evaluator = RnaEvaluator("numonomer", tmp_path / "outputs", {"multichain_mode": "experimental"})
    valid = rna_input("AC", "GU")
    bad = SimpleNamespace(chains=[valid.chains[0], object()], rng_seeds=[17])
    with pytest.raises(ValueError, match="RNA chains only"):
        evaluator.prepare_input({"AB": bad})
    assert not evaluator.output_dir.exists()


def test_multichain_confidence_keeps_full_array_and_protomer_copies(tmp_path):
    evaluator = RnaEvaluator("numonomer", tmp_path, {"multichain_mode": "experimental"})
    evaluator.model_runner = SimpleNamespace(metadata={})
    physical = rna_input("AC", "AC", "GUA")
    inputs = {"AAB": SimpleNamespace(name="AAB", chains=physical.chains, rng_seeds=[17])}
    request = evaluator.prepare_input(inputs)["AAB"]
    path = Path(request["output_dir"]) / "model.cif"
    path.write_text("fixture\n")
    values = np.arange(7, dtype=float) + 70
    result = evaluator.prepare_output({
        "AAB": {"request": request, "prediction": {"structure_path": str(path), "plddt": values}},
    }, inputs)
    # StandardScores converts native 0..100 pLDDT to 0..1.
    np.testing.assert_array_equal(result.plddt["AAB"][0], values / 100)
    np.testing.assert_array_equal(result.per_proto_scores["A"][0], values[:2] / 100)
    np.testing.assert_array_equal(result.per_proto_scores["A"][1], values[2:4] / 100)
    np.testing.assert_array_equal(result.per_proto_scores["B"][0], values[4:] / 100)


def test_missing_confidence_is_not_manufactured(tmp_path):
    evaluator = RnaEvaluator("drfold2", tmp_path, {"device": "cpu"})
    evaluator.model_runner = SimpleNamespace(metadata={"stage_contract": "fixture"})
    inputs = {"A": rna_input("ACGU")}
    request = evaluator.prepare_input(inputs)["A"]
    path = Path(request["output_dir"]) / "model.pdb"
    path.write_text("END\n")
    result = evaluator.prepare_output({
        "A": {"request": request, "prediction": {"structure_path": str(path)}},
    }, inputs)
    assert result.plddt == {}
    assert result.iptm is None
    assert result.complex_paths == {"A": path}


def test_confidence_matches_residue_count(tmp_path):
    evaluator = RnaEvaluator("numonomer", tmp_path, {"device": "cpu"})
    evaluator.model_runner = SimpleNamespace(metadata={})
    inputs = {"A": rna_input("ACGU")}
    request = evaluator.prepare_input(inputs)["A"]
    path = Path(request["output_dir"]) / "model.pdb"
    path.write_text("END\n")
    with pytest.raises(ValueError, match="per-residue confidence"):
        evaluator.prepare_output({
            "A": {
                "request": request,
                "prediction": {"structure_path": str(path), "plddt": np.ones(3)},
            },
        }, inputs)
