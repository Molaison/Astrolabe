from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
AF2_VENDOR = REPO_ROOT / "vendor" / "alphafold2"
if str(AF2_VENDOR) not in sys.path:
    sys.path.insert(0, str(AF2_VENDOR))

from alphafold.common import protein, residue_constants
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.evaluators.alphafold2 import AlphaFold2Evaluator
from astrolabe.losses.confidence import binder_iptm, binder_ptm, chain_pair_iptm


def test_af2_evaluator_exposes_chain_pair_scores_without_changing_global_iptm(
    tmp_path: Path,
) -> None:
    global_config.reset()
    global_config.init_const("out_dir", tmp_path)
    global_config.init_const(
        "protomers",
        {
            name: SimpleNamespace(type=ProtomerTypes.PROTEIN)
            for name in "ABCD"
        },
    )
    global_config.set_variable("step", 0)
    atom_count = residue_constants.atom_type_num
    predicted_protein = protein.Protein(
        atom_positions=np.zeros((4, atom_count, 3), dtype=np.float32),
        atom_mask=np.zeros((4, atom_count), dtype=np.float32),
        aatype=np.zeros(4, dtype=np.int32),
        residue_index=np.arange(1, 5, dtype=np.int32),
        chain_index=np.arange(4, dtype=np.int32),
        b_factors=np.zeros((4, atom_count), dtype=np.float32),
    )
    matrix = np.array(
        [
            [0.0, 0.2, 0.4, 0.6],
            [0.2, 0.0, 0.3, 0.5],
            [0.4, 0.3, 0.0, 0.7],
            [0.6, 0.5, 0.7, 0.0],
        ],
        dtype=np.float32,
    )
    chain_ptm = np.array([0.61, 0.72, 0.83, 0.94], dtype=np.float32)
    prediction = {
        "plddt": np.full(4, 80.0, dtype=np.float32),
        "ptm": 0.71,
        "iptm": 0.83,
        "predicted_aligned_error": np.zeros((4, 4), dtype=np.float32),
        "chain_pair_iptm": matrix,
        "chain_ptm": chain_ptm,
        "ranking_confidence": 0.8,
    }
    inputs = {
        "ABCD": SimpleNamespace(
            name="ABCD",
            chains=[SimpleNamespace(sequence="A") for _ in range(4)],
        )
    }
    outputs = {
        "ABCD": [
            {"seed": 1, "prediction": prediction, "protein": predicted_protein}
        ]
    }

    evaluator = AlphaFold2Evaluator(model_runners={})
    evaluator.alias = "AF2/complex"
    scores = evaluator.prepare_output(
        outputs, inputs, runtime_config={}
    )

    assert scores.complex_paths["ABCD"] == (
        tmp_path / "structures/evaluators/alias-AF2%2Fcomplex/step_000_ABCD_model.pdb"
    )
    assert scores.iptm["ABCD"] == [0.83]
    assert np.allclose(
        scores.chain_pair_scores["ABCD"]["chain_pair_iptm"][0], matrix
    )
    assert np.allclose(scores.chain_pair_scores["ABCD"]["chain_ptm"][0], chain_ptm)
    assert binder_ptm(scores, binder_chain="A")["ABCD"] == pytest.approx(0.61)
    assert binder_iptm(scores, binder_chain="A")["ABCD"] == pytest.approx(
        np.mean(matrix[0, 1:])
    )
    assert chain_pair_iptm(scores, chain_a="A", chain_b="B")["ABCD"] == pytest.approx(0.2)
    assert chain_pair_iptm(scores, chain_a="A", chain_b="C")["ABCD"] == pytest.approx(0.4)
    assert chain_pair_iptm(scores, chain_a="A", chain_b="D") == {
        "ABCD": pytest.approx(0.6)
    }
    global_config.reset()


def test_af2_evaluator_does_not_invent_chain_pair_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prediction = {
        "plddt": np.full(2, 80.0, dtype=np.float32),
        "iptm": 0.72,
        "ranking_confidence": 0.72,
    }
    predicted_protein = SimpleNamespace(
        aatype=np.zeros(2),
        b_factors=np.zeros((2, residue_constants.atom_type_num)),
    )
    evaluator = AlphaFold2Evaluator(model_runners={})
    evaluator._apply_plddt_to_b_factors = lambda prot, _prediction: prot
    inputs = {
        "AB": SimpleNamespace(
            name="AB", chains=[SimpleNamespace(sequence="A") for _ in range(2)]
        )
    }

    global_config.reset()
    global_config.init_const("out_dir", tmp_path)
    global_config.init_const(
        "protomers",
        {name: SimpleNamespace(type=ProtomerTypes.PROTEIN) for name in "AB"},
    )
    global_config.set_variable("step", 0)
    monkeypatch.setattr(protein, "to_pdb", lambda _prot: "END\n")
    scores = evaluator.prepare_output(
        {
            "AB": [
                {
                    "seed": 1,
                    "prediction": prediction,
                    "protein": predicted_protein,
                }
            ]
        },
        inputs,
        runtime_config={},
    )

    assert scores.iptm["AB"] == [0.72]
    assert scores.chain_pair_scores is None
    global_config.reset()
