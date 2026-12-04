from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.mutators.ligandmpnn import GroupedLigandMPNNMutator


def _init_global(tmp_path: Path) -> None:
    global_config.reset()
    global_config.init_const("out_dir", tmp_path)
    global_config.init_const("raw_model_results_dir", tmp_path / "raw")
    global_config.init_const("segments", {})
    global_config.init_const(
        "protomers",
        {
            name: SimpleNamespace(
                type=ProtomerTypes.PROTEIN,
                mutable_length=1,
                length=1,
            )
            for name in "ABCDE"
        },
    )
    global_config.set_variable("step", 7)


def test_dynamic_mpnn_groups_protomers_that_share_alias_segment(tmp_path: Path) -> None:
    _init_global(tmp_path)
    shared_segment = SimpleNamespace(is_fixed=False)
    global_config.segments["A_1"] = shared_segment
    global_config.segments["B_1"] = shared_segment
    global_config.protomers["A"] = SimpleNamespace(
        type=ProtomerTypes.PROTEIN,
        mutable_length=1,
        length=1,
        components=["A_1"],
    )
    global_config.protomers["B"] = SimpleNamespace(
        type=ProtomerTypes.PROTEIN,
        mutable_length=1,
        length=1,
        components=["B_1"],
    )

    class _AliasRunner:
        def __init__(self) -> None:
            self.calls = []

        def design_sequences(self, **kwargs):
            self.calls.append(dict(kwargs))
            paths = json.loads(Path(kwargs["pdb_path_multi"]).read_text(encoding="utf-8"))
            assert paths == ["A.pdb", "B.pdb"]
            return {
                "multi_outputs": {
                    "A.pdb": {"sampling_probs": np.asarray([[[0.9, 0.1]]])},
                    "B.pdb": {"sampling_probs": np.asarray([[[0.4, 0.6]]])},
                }
            }

    runner = _AliasRunner()
    mutator = GroupedLigandMPNNMutator(sequence_model_runner=runner)
    result = mutator.compute_mutation(
        {
            "A": {"pdb_path": "A.pdb", "fixed_residues": ""},
            "B": {"pdb_path": "B.pdb", "fixed_residues": ""},
        }
    )

    assert len(runner.calls) == 1
    assert runner.calls[0]["pdb_path_multi"]
    assert result["A"]["sampling_probs"][0, 0, 0] == 0.9
    assert result["B"]["sampling_probs"][0, 0, 0] == 0.4


def test_dynamic_mpnn_requires_multi_output_for_shared_group(tmp_path: Path) -> None:
    _init_global(tmp_path)

    class _BadRunner:
        def design_sequences(self, **_kwargs):
            return {"sampling_probs": np.asarray([[[1.0, 0.0]]], dtype=float)}

    mutator = GroupedLigandMPNNMutator(sequence_model_runner=_BadRunner())

    try:
        mutator.compute_mutation(
            {
                "AB": {
                    "pdb_path": "AB.pdb",
                    "fixed_residues": "",
                    "parse_these_chains_only": "AB",
                },
                "AC": {
                    "pdb_path": "AC.pdb",
                    "fixed_residues": "",
                    "parse_these_chains_only": "AB",
                },
            }
        )
    except RuntimeError as exc:
        assert "multi_outputs" in str(exc)
    else:
        raise AssertionError("Expected grouped DynamicMPNN call to require multi_outputs")
