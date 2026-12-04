from __future__ import annotations

import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.evaluators.utils import StandardScores
from astrolabe.per_residue_scores import (
    attach_per_residue_scores,
    build_mutator_selector_score_context,
    combine_per_proto_mutator_scores,
    mutator_selector_score_delta_details,
)


class _Protomer:
    type = ProtomerTypes.PROTEIN

    def __init__(self, length: int) -> None:
        self.length = int(length)
        self.mutable_mask = np.ones(self.length, dtype=bool)

    def aggregate_bool(self, mask):
        return np.asarray(mask, dtype=bool)


def setup_function() -> None:
    global_config.reset()


def teardown_function() -> None:
    global_config.reset()


@pytest.mark.parametrize("proposal_length", [2, 6])
def test_pose_scores_follow_pending_reconstruction_without_changing_parent(proposal_length):
    from astrolabe.per_residue_scores import _split_pose_metric_by_proto
    protein = _Protomer(4)
    protein.mutated_sequence = "A" * proposal_length
    global_config.init_const("protomers", {"A": protein})
    pose = SimpleNamespace(num_chains=lambda: 1, chain_begin=lambda _: 1,
                           chain_end=lambda _: proposal_length)
    values = np.arange(proposal_length, dtype=float)
    result = _split_pose_metric_by_proto(pose, values, oligo_name="A")
    np.testing.assert_array_equal(result["A"][0], values)
    assert protein.length == 4  # Accepted layout remains unchanged before decision.
    protein.mutated_sequence = "AAAA"
    with pytest.raises(ValueError, match="length mismatch"):
        _split_pose_metric_by_proto(pose, values, oligo_name="A")


def test_ligand_scores_never_become_protein_mutation_scores() -> None:
    global_config.init_const("protomers", {
        "A": _Protomer(2),
        # Deliberately no protein length or sequence attributes on this ligand.
        "B": SimpleNamespace(type=ProtomerTypes.CCD),
    })
    scores = SimpleNamespace(
        per_proto_scores={"A": np.array([0.6, 0.7]), "B": np.array([0.9])},
        per_proto_score_terms={"B": {"plddt": np.array([0.9])}},
    )
    attach_per_residue_scores(scores, {"enabled": True, "terms": {"plddt": {}}})
    assert set(scores.per_proto_score_terms) == {"A"}
    combined = combine_per_proto_mutator_scores(scores, {
        "per_residue_scores": {"mutator_score_terms": {"plddt": 1.0}},
    })
    assert set(combined) == {"A"}
    np.testing.assert_array_equal(combined["A"], [0.6, 0.7])


def test_pose_metric_split_skips_ligand_before_protein_length_indexing() -> None:
    from astrolabe.per_residue_scores import _split_pose_metric_by_proto

    global_config.init_const("protomers", {
        "A": SimpleNamespace(type=ProtomerTypes.CCD),
        "B": _Protomer(2),
    })
    pose = SimpleNamespace(
        num_chains=lambda: 2,
        chain_begin=lambda chain: {1: 1, 2: 2}[chain],
        chain_end=lambda chain: {1: 1, 2: 3}[chain],
    )
    split = _split_pose_metric_by_proto(pose, np.array([999.0, 0.2, 0.3]), oligo_name="AB")
    assert set(split) == {"B"}
    np.testing.assert_array_equal(split["B"][0], [0.2, 0.3])
    # RFD4 writes ligand B first, but physical protein A must keep its scores.
    global_config.protomers.update(A=_Protomer(2), B=SimpleNamespace(type=ProtomerTypes.CCD))
    pose.pdb_info = lambda: SimpleNamespace(chain=lambda residue: "B" if residue == 1 else "A")
    split = _split_pose_metric_by_proto(pose, np.array([999.0, 0.2, 0.3]), oligo_name="AB")
    assert set(split) == {"A"}
    np.testing.assert_array_equal(split["A"][0], [0.2, 0.3])


def test_mutator_selector_delta_uses_fixed_before_mutation_positions() -> None:
    before_scores = StandardScores(
        names=["A"],
        plddt={"A": [0.5]},
        complex_paths={"A": pathlib.Path("unused.pdb")},
        per_proto_scores={"A": np.array([0.2, 0.8, 0.4], dtype=float)},
        per_proto_score_terms={
            "A": {
                "plddt": np.array([0.2, 0.8, 0.4], dtype=float),
                "sap": np.array([3.0, 1.0, 5.0], dtype=float),
            }
        },
    )
    after_scores = StandardScores(
        names=["A"],
        plddt={"A": [0.5]},
        complex_paths={"A": pathlib.Path("unused.pdb")},
        per_proto_scores={"A": np.array([0.7, 0.1, 0.6], dtype=float)},
        per_proto_score_terms={
            "A": {
                "plddt": np.array([0.7, 0.1, 0.6], dtype=float),
                "sap": np.array([1.0, 9.0, 2.0], dtype=float),
            }
        },
    )
    runtime_config = {
        "per_residue_scores": {
            "mutator_score_terms": {
                "plddt": 1.0,
                "sap": -0.1,
            }
        }
    }
    context = build_mutator_selector_score_context(
        mutator_alias="LigandMPNN_pocket",
        selector_expression="unit_test_selector",
        evaluation_result=before_scores,
        selected_masks={"A": np.array([True, False, True])},
        runtime_config=runtime_config,
    )
    runtime_config["mutator_selector_score_contexts"] = [context]

    details = mutator_selector_score_delta_details(after_scores, runtime_config)

    assert details["mutator_selector_LigandMPNN_pocket_selected_count"] == 2.0
    assert details["mutator_selector_LigandMPNN_pocket_plddt_before_mean"] == pytest.approx(0.3)
    assert details["mutator_selector_LigandMPNN_pocket_plddt_after_mean"] == pytest.approx(0.65)
    assert details["mutator_selector_LigandMPNN_pocket_plddt_delta"] == pytest.approx(0.35)
    assert details["mutator_selector_LigandMPNN_pocket_sap_before_mean"] == pytest.approx(4.0)
    assert details["mutator_selector_LigandMPNN_pocket_sap_after_mean"] == pytest.approx(1.5)
    assert details["mutator_selector_LigandMPNN_pocket_sap_delta"] == pytest.approx(-2.5)
    assert details["mutator_selector_LigandMPNN_pocket_combined_delta"] == pytest.approx(0.6)
