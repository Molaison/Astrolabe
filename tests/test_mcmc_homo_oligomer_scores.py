from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.evaluators.utils import StandardScores
from astrolabe.mutators.random_substitution import RandomSubstitutionMutator, PoreBlockingSubstitutionMutator
from astrolabe.mutators.utils import aggregate_per_proto_scores
from astrolabe.utils.constant import restype_str_to_int


class _RecordingProtomer:
    def __init__(self, sequence: str = "AA") -> None:
        self.sequence = sequence
        self.length = len(sequence)
        self.type = ProtomerTypes.PROTEIN
        self.mutable_mask = np.ones(self.length, dtype=bool)
        self.calls: list[np.ndarray] = []
        self.prob_calls: list[np.ndarray] = []

    def propagating_scores(self, scores) -> None:
        self.calls.append(np.asarray(scores, dtype=float))

    def propagating_probs(self, probs) -> None:
        self.prob_calls.append(np.asarray(probs, dtype=float))

    @staticmethod
    def aggregate_bool(mask):
        return mask


class _SegmentManager:
    def __init__(self) -> None:
        self.added: tuple[list, int] | None = None
        self.mutations: list = []

    def collect_mutations(self) -> list:
        return list(self.mutations)

    def add_mutations(self, mutations, n_mutations) -> None:
        self.added = (list(mutations), int(n_mutations))


def _init_global(name: str, value) -> None:
    setattr(global_config, f"_{name}", value)
    global_config._initialized_constants[name] = True


def test_mcmc_maps_homo_oligomer_chain_scores_back_to_single_protomer() -> None:
    global_config.reset()
    try:
        protomer_a = _RecordingProtomer()
        segment_manager = _SegmentManager()
        _init_global("protomers", {"A": protomer_a})
        _init_global("segment_manager", segment_manager)
        global_config.set_variable("mutation_num", 1)

        mutator = RandomSubstitutionMutator(mutation_method="random", select_positions="random")
        mutator.mutation_weight = 1.0
        scores = StandardScores(
            names=["AAAA"],
            plddt={"AAAA": [0.9]},
            complex_paths={"AAAA": SimpleNamespace()},
            per_proto_scores={
                "A": np.array([0.1, 0.2], dtype=float),
                "B": np.array([0.3, 0.4], dtype=float),
                "C": np.array([0.5, 0.6], dtype=float),
                "D": np.array([0.7, 0.8], dtype=float),
            },
        )

        mutator.prepare_mutation_output(
            mutation_output={},
            protomer=None,
            evaluation_scores=scores,
            runtime_config={},
        )

        assert len(protomer_a.calls) == 1
        assert np.allclose(
            protomer_a.calls[0],
            np.array(
                [
                    [0.1, 0.2],
                    [0.3, 0.4],
                    [0.5, 0.6],
                    [0.7, 0.8],
                ],
                dtype=float,
            ),
        )
        assert segment_manager.added is not None
        assert segment_manager.added[0] == []
    finally:
        global_config.reset()


def test_pore_blocker_mcmc_requires_position_selector() -> None:
    try:
        try:
            PoreBlockingSubstitutionMutator(position_selector=None)
        except ValueError as exc:
            assert "requires a position_selector" in str(exc)
        else:
            raise AssertionError("Expected pore blocker mutator to require a selector")
    finally:
        global_config.reset()


@pytest.mark.parametrize("budget, expected", [(0, 0), (1, 1), ("all", 3)])
def test_pore_blocker_mcmc_respects_stage_budget(budget, expected) -> None:
    global_config.reset()
    try:
        protomer_a = _RecordingProtomer("YFLS")
        segment_manager = _SegmentManager()
        segment_manager.mutations = [
            ("segA", (0, "Y", "G", 0.1, 0.3)),
            ("segA", (1, "F", "A", 0.2, 0.2)),
            ("segA", (2, "L", "S", 0.3, 0.1)),
        ]
        _init_global("protomers", {"A": protomer_a})
        _init_global("segments", {})
        _init_global("segment_manager", segment_manager)
        global_config.set_variable("mutation_num", budget)

        mutator = PoreBlockingSubstitutionMutator(
            position_selector="dummy_selector()",
            target_residues="GAST",
        )
        mutator.mutation_weight = 1.0
        mutator.prepare_mutation_output(
            mutation_output={},
            protomer=None,
            evaluation_scores=StandardScores(names=[], plddt={}, complex_paths={}),
            runtime_config={},
        )

        assert segment_manager.added is not None
        assert segment_manager.added[1] == expected
        assert [mutation[1][-1] for mutation in segment_manager.added[0]] == [
            0.1,
            0.2,
            0.3,
        ]
    finally:
        global_config.reset()


def test_pore_blocker_mcmc_does_not_fallback_when_selector_hits_only_fixed_positions(monkeypatch) -> None:
    global_config.reset()
    try:
        protomer_a = _RecordingProtomer("YFLS")
        protomer_a.mutable_mask = np.array([False, True, True, True])
        _init_global("protomers", {"A": protomer_a})
        _init_global("segments", {})
        _init_global("exclude_AA", [])

        def fixed_only_selector(_position_selector, _evaluation_result, protomers):
            return {
                proto: np.array([True, False, False, False], dtype=bool)
                for proto in protomers
            }

        monkeypatch.setattr(
            "astrolabe.mutators.utils.construct_position_selector",
            fixed_only_selector,
        )

        mutator = PoreBlockingSubstitutionMutator(
            position_selector="dummy_selector()",
            target_residues="GAST",
        )
        mutation_input = mutator.prepare_mutation_input(
            {"A": protomer_a},
            evaluation_scores=SimpleNamespace(),
            runtime_config={},
        )

        assert mutation_input["excluded_pos_per_proto"] == {"A": [0, 1, 2, 3]}

        mutator.compute_mutation(mutation_input)
        probs = protomer_a.prob_calls[0]
        for pos, aa in enumerate(protomer_a.sequence):
            assert probs[0, pos, restype_str_to_int[aa]] == 1.0
            assert np.count_nonzero(probs[0, pos]) == 1
    finally:
        global_config.reset()


def test_aggregate_per_proto_scores_keeps_direct_protomer_scores_for_mixed_order_oligos() -> None:
    global_config.reset()
    try:
        _init_global(
            "protomers",
            {
                "A": _RecordingProtomer(),
                "B": _RecordingProtomer(),
            },
        )
        scores = StandardScores(
            names=["AB", "BA"],
            plddt={"AB": [0.9], "BA": [0.8]},
            complex_paths={"AB": SimpleNamespace(), "BA": SimpleNamespace()},
            per_proto_scores={
                "A": np.array([0.1, 0.2], dtype=float),
                "B": np.array([0.3, 0.4], dtype=float),
            },
        )

        aggregated = aggregate_per_proto_scores(scores, runtime_config={})

        assert set(aggregated) == {"A", "B"}
        assert np.allclose(aggregated["A"], np.array([[0.1, 0.2]], dtype=float))
        assert np.allclose(aggregated["B"], np.array([[0.3, 0.4]], dtype=float))
    finally:
        global_config.reset()


def test_aggregate_per_proto_scores_prefers_chain_mapping_for_homooligomers_even_when_chain_ids_overlap_protomers() -> None:
    global_config.reset()
    try:
        _init_global(
            "protomers",
            {
                "A": _RecordingProtomer(),
                "B": _RecordingProtomer(),
                "C": _RecordingProtomer(),
                "D": _RecordingProtomer(),
            },
        )
        scores = StandardScores(
            names=["AAAA"],
            plddt={"AAAA": [0.9]},
            complex_paths={"AAAA": SimpleNamespace()},
            per_proto_scores={
                "A": np.array([0.1, 0.2], dtype=float),
                "B": np.array([0.3, 0.4], dtype=float),
                "C": np.array([0.5, 0.6], dtype=float),
                "D": np.array([0.7, 0.8], dtype=float),
            },
        )

        aggregated = aggregate_per_proto_scores(scores, runtime_config={})

        assert set(aggregated) == {"A"}
        assert np.allclose(
            aggregated["A"],
            np.array(
                [
                    [0.1, 0.2],
                    [0.3, 0.4],
                    [0.5, 0.6],
                    [0.7, 0.8],
                ],
                dtype=float,
            ),
        )
    finally:
        global_config.reset()
