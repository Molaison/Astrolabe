from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from astrolabe.evaluators.utils import StandardScores


def test_standard_scores_normalizes_plddt_scales_to_unit_interval() -> None:
    scores = StandardScores(
        names=["AB"],
        plddt={"AB": [np.array([50.0, 90.0], dtype=float)]},
        complex_paths={"AB": Path("ab.pdb")},
        per_proto_scores={"A": [np.array([10.0, 20.0], dtype=float)]},
    )
    assert np.allclose(scores.plddt["AB"][0], np.array([0.5, 0.9]))
    assert np.allclose(scores.per_proto_scores["A"][0], np.array([0.1, 0.2]))


def test_standard_scores_scaling_does_not_double_scale_mixed_lists() -> None:
    scores = StandardScores(
        names=["AB"],
        plddt={"AB": [0.5, 50.0]},
        complex_paths={"AB": Path("ab.pdb")},
        per_proto_scores={
            "A": [np.array([0.1, 0.2], dtype=float), np.array([10.0, 20.0], dtype=float)]
        },
    )
    assert scores.plddt["AB"] == [0.5, 0.5]
    assert np.allclose(scores.per_proto_scores["A"][0], np.array([0.1, 0.2]))
    assert np.allclose(scores.per_proto_scores["A"][1], np.array([0.1, 0.2]))


def test_filter_by_oligomer_keeps_empty_complex_pose_container() -> None:
    @dataclass
    class _ComplexPoses:
        poses: dict[str, object]

    scores = StandardScores(
        names=["A"],
        plddt={"A": [0.5]},
        complex_paths={"A": Path("a.pdb")},
        complex_poses=_ComplexPoses({"A": object()}),
    )

    filtered = scores.filter_by_oligomer(["AB"])

    assert filtered.names == []
    assert filtered.complex_poses is not None
    assert filtered.complex_poses.poses == {}
