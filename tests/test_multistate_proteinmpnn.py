from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from prody import parsePDB, writeMMCIF

from astrolabe.core import global_config
from astrolabe.mutators.proteinmpnn import (
    MultistateProteinMPNNMutator,
    ProteinMPNNMutator,
)


_AA3 = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "L": "LEU",
    "M": "MET",
    "N": "ASN",
    "P": "PRO",
    "Q": "GLN",
    "R": "ARG",
    "S": "SER",
    "T": "THR",
    "V": "VAL",
    "W": "TRP",
    "Y": "TYR",
}


class _RecordingRunner:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def design_sequences(self, **kwargs):
        self.calls.append(dict(kwargs))
        rows = []
        for prob in (0.91, 0.82, 0.73):
            rows.append(_row(prob))
        rows.extend([_row(0.21), _row(0.22)])
        for prob in (0.91, 0.82, 0.73):
            rows.append(_row(prob))
        rows.extend([_row(0.31), _row(0.32), _row(0.33), _row(0.34)])
        return {
            "sampling_probs": np.asarray([rows], dtype=float),
            "chain_letters": tuple("AAABBCCCDDDD"),
        }


def _row(a_prob: float) -> list[float]:
    row = [0.0] * 20
    row[0] = a_prob
    row[1] = 1.0 - a_prob
    return row


def _reset_global(tmp_path: Path) -> None:
    global_config.reset()
    global_config.init_const("out_dir", tmp_path)
    global_config.init_const("raw_model_results_dir", tmp_path / "raw")
    global_config.set_variable("step", 11)


def _write_two_chain_pdb(path: Path, binder_seq: str, target_seq: str) -> None:
    lines = []
    serial = 1
    for chain_id, seq, y_base in (("A", binder_seq, 0.0), ("B", target_seq, 30.0)):
        for resi, aa in enumerate(seq, start=1):
            resname = _AA3[aa]
            for atom_index, atom_name in enumerate(("N", "CA", "C", "O")):
                x = resi * 3.8 + atom_index * 0.4
                y = y_base + atom_index * 0.2
                z = atom_index * 0.1
                element = atom_name[0]
                lines.append(
                    f"ATOM  {serial:5d} {atom_name:<4} {resname:>3} {chain_id}"
                    f"{resi:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
                    f"  1.00 20.00           {element:>2}"
                )
                serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_multistate_proteinmpnn_rejects_short_translation() -> None:
    with pytest.raises(ValueError, match="translation_x"):
        MultistateProteinMPNNMutator(
            sequence_model_runner=_RecordingRunner(),
            translation_x=999.0,
        )


def test_multistate_proteinmpnn_applies_explicit_signed_state_betas(
    tmp_path: Path,
) -> None:
    _reset_global(tmp_path)
    ab_pdb = tmp_path / "AB.pdb"
    ac_pdb = tmp_path / "AC.pdb"
    _write_two_chain_pdb(ab_pdb, binder_seq="ACD", target_seq="EF")
    _write_two_chain_pdb(ac_pdb, binder_seq="ACD", target_seq="GHIK")
    runner = _RecordingRunner()
    mutator = MultistateProteinMPNNMutator(
        sequence_model_runner=runner,
        state_betas={"AB": 1.0, "AC": -2.0},
    )

    output = mutator.compute_mutation(
        {
            "AB": {"pdb_path": str(ab_pdb), "fixed_residues": ""},
            "AC": {"pdb_path": str(ac_pdb), "fixed_residues": ""},
        }
    )

    assert runner.calls[0]["symmetry_weights"].split("|") == ["0.5,-1.0"] * 3
    provenance = output["AB"]["multistate_proteinmpnn_provenance"]
    assert provenance["state_betas"] == {"AB": 1.0, "AC": -2.0}
    assert provenance["effective_state_logit_weights"] == {
        "AB": 0.5,
        "AC": -1.0,
    }
    assert provenance["negative_state_oligos"] == ["AC"]


@pytest.mark.parametrize(
    ("state_betas", "message"),
    [
        ({"AB": 0.0, "AC": 0.0}, "non-zero"),
        ({"AB": 1.0, "AC": float("nan")}, "finite"),
    ],
)
def test_multistate_proteinmpnn_rejects_invalid_state_betas(
    state_betas,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        MultistateProteinMPNNMutator(
            sequence_model_runner=_RecordingRunner(),
            state_betas=state_betas,
        )


def test_multistate_proteinmpnn_rejects_state_beta_keys_not_in_stage_oligo() -> None:
    mutator = MultistateProteinMPNNMutator(
        sequence_model_runner=_RecordingRunner(),
        state_betas={"AB": 1.0},
    )

    with pytest.raises(ValueError, match="non-ignored stage oligos"):
        mutator.compute_mutation({"AB": {}, "AC": {}})


def test_multistate_proteinmpnn_infers_non_a_shared_protomer_from_stage_oligo(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        ProteinMPNNMutator,
        "prepare_mutation_input",
        lambda *_args, **_kwargs: {"AB": {}, "BC": {}},
    )
    mutator = MultistateProteinMPNNMutator(
        sequence_model_runner=_RecordingRunner(),
    )

    prepared = mutator.prepare_mutation_input(
        {},
        SimpleNamespace(names=["AB", "BC", "AD"]),
        {
            "oligo": ["AB", "BC", "AD"],
            "ignored_complexes": ["AD"],
            "negative_design_complexes": ["BC"],
        },
    )

    assert list(prepared) == ["AB", "BC"]
    assert mutator.state_oligos == ["AB", "BC"]
    assert mutator.shared_protomer == "B"
    assert prepared["AB"]["_multistate_beta"] == 1.0
    assert prepared["BC"]["_multistate_beta"] == -1.0


def test_multistate_proteinmpnn_rejects_ambiguous_shared_protomer() -> None:
    mutator = MultistateProteinMPNNMutator(
        sequence_model_runner=_RecordingRunner(),
    )

    with pytest.raises(ValueError, match="exactly one shared protomer"):
        mutator.prepare_mutation_input(
            {},
            SimpleNamespace(names=["AB", "ABC"]),
            {
                "oligo": ["AB", "ABC"],
                "ignored_complexes": [],
                "negative_design_complexes": ["ABC"],
            },
        )


def test_multistate_proteinmpnn_rejects_mismatched_shared_binder(
    tmp_path: Path,
) -> None:
    _reset_global(tmp_path)
    ab_pdb = tmp_path / "AB.pdb"
    ac_pdb = tmp_path / "AC.pdb"
    _write_two_chain_pdb(ab_pdb, binder_seq="ACD", target_seq="EF")
    _write_two_chain_pdb(ac_pdb, binder_seq="AGD", target_seq="GHIK")
    runner = _RecordingRunner()
    mutator = MultistateProteinMPNNMutator(
        sequence_model_runner=runner,
        translation_x=5000.0,
    )

    with pytest.raises(ValueError, match="binder sequences differ"):
        mutator.compute_mutation(
            {
                "AB": {"pdb_path": str(ab_pdb), "fixed_residues": ""},
                "AC": {"pdb_path": str(ac_pdb), "fixed_residues": ""},
            }
        )
    assert runner.calls == []


def test_multistate_proteinmpnn_accepts_cif_and_separates_alias_artifacts(
    tmp_path: Path,
) -> None:
    _reset_global(tmp_path)
    ab_pdb = tmp_path / "AB.pdb"
    ac_pdb = tmp_path / "AC.pdb"
    _write_two_chain_pdb(ab_pdb, binder_seq="ACD", target_seq="EF")
    _write_two_chain_pdb(ac_pdb, binder_seq="ACD", target_seq="GHIK")
    ab_cif = Path(writeMMCIF(str(tmp_path / "AB.cif"), parsePDB(str(ab_pdb))))
    ac_cif = Path(writeMMCIF(str(tmp_path / "AC.cif"), parsePDB(str(ac_pdb))))

    paths = []
    for alias in ("LigandMPNN_itf", "LigandMPNN_noitf"):
        runner = _RecordingRunner()
        mutator = MultistateProteinMPNNMutator(
            sequence_model_runner=runner,
            translation_x=5000.0,
        )
        mutator.alias = alias
        mutator.compute_mutation(
            {
                "AB": {"pdb_path": str(ab_cif), "fixed_residues": ""},
                "AC": {"pdb_path": str(ac_cif), "fixed_residues": ""},
            }
        )
        paths.append(Path(runner.calls[0]["pdb_path"]))

    assert paths[0] != paths[1]
    assert all(path.exists() for path in paths)
