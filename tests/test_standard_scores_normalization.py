from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from astrolabe.evaluators.utils import StandardScores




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
