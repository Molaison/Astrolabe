from __future__ import annotations

import csv
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.mutators import utils as mutator_utils

AA_ORDER = [mutator_utils.restype_int_to_str[i] for i in range(20)]


class _Protomer(SimpleNamespace):
    def propagating_probs(self, probs):
        self.last_probs = probs

    def propagating_scores(self, scores):
        self.last_scores = scores


class _SegmentManager:
    def collect_mutations(self):
        return []

    def add_mutations(self, mutations, n_mutations):
        self.added = (mutations, n_mutations)


def _init_runtime(tmp_path):
    global_config.reset()
    global_config.init_const("out_dir", tmp_path)
    global_config.init_const(
        "protomers",
        {
            "A": _Protomer(
                type=ProtomerTypes.PROTEIN,
                length=2,
                sequence="AC",
                components=["segA"],
            ),
            "B": _Protomer(
                type=ProtomerTypes.PROTEIN,
                length=1,
                sequence="G",
                components=["segB"],
            ),
            "C": _Protomer(
                type=ProtomerTypes.PROTEIN,
                length=1,
                sequence="S",
                components=["segC"],
            ),
        },
    )
    global_config.init_const("segment_manager", _SegmentManager())
    global_config.set_variable("mutation_num", 0)
    global_config.set_variable("step", 7)
    global_config.set_variable("ignored_complexes", [])
    global_config.set_variable("negative_design_complexes", [])


def _protein_probs(rows):
    arr = np.full((1, len(rows), 20), 1e-6, dtype=float)
    for i, aa_probs in enumerate(rows):
        for aa, value in aa_probs.items():
            arr[0, i, mutator_utils.restype_str_to_int[aa]] = value
    arr /= arr.sum(axis=-1, keepdims=True)
    return arr


def test_state_conflict_diagnostics_requires_sampling_probs_when_enabled(tmp_path):
    _init_runtime(tmp_path)
    eval_scores = SimpleNamespace(names=["AB"])

    with pytest.raises(ValueError, match="State conflict diagnostics require"):
        mutator_utils.sample_mutations_by_aa_probs(
            eval_scores,
            {"AB": {"sequence": "ACG"}},
            AA_ORDER,
            mutation_weight=1.0,
            runtime_config={"state_conflict_diagnostics": {"enabled": True}},
        )


def test_state_conflict_diagnostics_averages_repeated_protomer_occurrences(tmp_path):
    _init_runtime(tmp_path)
    eval_scores = SimpleNamespace(names=["AA", "AB"])
    mutation_output = {
        "AA": {
            "sampling_probs": _protein_probs(
                [{"A": 0.9}, {"C": 0.8}, {"D": 0.9}, {"E": 0.8}]
            )
        },
        "AB": {"sampling_probs": _protein_probs([{"V": 0.9}, {"D": 0.8}, {"G": 0.7}])},
    }
    output_dir = tmp_path / "repeat_diagnostics"

    mutator_utils.sample_mutations_by_aa_probs(
        eval_scores,
        mutation_output,
        AA_ORDER,
        mutation_weight=1.0,
        runtime_config={
            "step": 4,
            "current_mutator_alias": "LigandMPNN",
            "state_conflict_diagnostics": {
                "enabled": True,
                "output_dir": str(output_dir),
            },
        },
    )

    rows = list(csv.DictReader((output_dir / "step_004_LigandMPNN.csv").open(encoding="utf-8")))
    assert len(rows) == 2
    assert rows[0]["oligo_a"] == "AA"
    assert rows[0]["oligo_b"] == "AB"
    assert rows[0]["top_aa_a"] in {"A", "D"}
