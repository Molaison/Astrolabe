from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from alphafold3.common.folding_input import Input, Ligand, ProteinChain
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.evaluators import alphafold3 as af3_eval


def test_prepare_output_remaps_ccd_ligand_resname_in_canonical_structure(
    monkeypatch, tmp_path: Path
) -> None:
    global_config.reset()
    global_config.init_const("out_dir", tmp_path)
    global_config.init_const(
        "protomers",
        {
            "A": SimpleNamespace(type=ProtomerTypes.PROTEIN),
            "B": SimpleNamespace(
                type=ProtomerTypes.CCD,
                sequence="B49",
                name="B49",
            ),
        },
    )
    global_config.init_const("ligand_resnames", {"B": "Z49", "B49": "Z49"})
    global_config.init_const(
        "structure_start", SimpleNamespace(config=SimpleNamespace(mode="soft_select"))
    )
    global_config.set_variable("step", 0)

    evaluator = af3_eval.AlphaFold3Evaluator(
        model_runner=None,
        output_dir=tmp_path / "raw" / "alphafold3",
    )
    fold_input = Input(
        name="AB",
        chains=[
            ProteinChain(
                id="A",
                sequence="AA",
                ptms=[],
                unpaired_msa="",
                paired_msa="",
                templates=[],
            ),
            Ligand(id="B", ccd_ids=["B49"]),
        ],
        rng_seeds=[1],
    )
    outputs = {"AB": [af3_eval.ResultsForSeed(
        seed=1, inference_results=[object()], full_fold_input=fold_input, embeddings=None,
    )]}

    def fake_write_outputs(*, output_dir, job_name, **_kwargs):
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"{job_name}_model.cif").write_text(
            "\n".join(
                [
                    'data_step_000_AB',
                    'HETATM 1 C C1 . B49 B 1 . ? 0.0 0.0 0.0 1.00 1.00 1 B 1',
                    '_pdbx_nonpoly_scheme.mon_id B49',
                    '_chem_comp.id B49',
                    '_struct_conn.ptnr1_label_comp_id LIG_B',
                ]
            ),
            encoding="utf-8",
        )

    scores = {
        "per_res_scores": {
            "per_res_plddt": [[70.0, 90.0, 80.0]],
            "per_chain_plddt": [{"B": [70.0], "A": [90.0, 80.0]}],
        },
        "per_str_scores": {
            "ptm": [0.1],
            "iptm": [0.2],
            "predicted_distance_error": [0.3],
        },
        "inter_o_cross_scores": {"pae_xchain": [np.array([[0.0]])]},
        "chain_pair_scores": {"chain_pair_lis": [np.array([[1.0]])]},
    }

    monkeypatch.setattr(af3_eval, "write_outputs", fake_write_outputs)
    monkeypatch.setattr(af3_eval, "get_af3_scores", lambda _results: scores)

    try:
        prepared = evaluator.prepare_output(outputs, {"AB": fold_input}, runtime_config={})
    finally:
        global_config.reset()

    canonical = tmp_path / "structures" / "step_000_AB_model.cif"
    np.testing.assert_allclose(prepared.per_proto_scores["A"][0], [0.9, 0.8])
    assert len(prepared.candidate_scores) == 1
    np.testing.assert_allclose(prepared.candidate_scores[0].per_proto_scores["A"][0], [0.9, 0.8])
    text = canonical.read_text(encoding="utf-8")
    assert "Z49" in text
    assert "B49" not in text
    assert "LIG_B" not in text
