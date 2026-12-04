from __future__ import annotations

from pathlib import Path


from astrolabe.evaluators.score_snapshot import (
    merge_score_details,
)
from astrolabe.evaluators.utils import StandardScores
from astrolabe.losses.base import LossEngine


def test_merge_score_details_preserves_explicit_loss_values() -> None:
    scores = StandardScores(
        names=["AB"],
        plddt={"AB": [0.9]},
        ptm={"AB": [0.8]},
        complex_paths={"AB": Path("ab.pdb")},
    )

    merged = merge_score_details(
        scores,
        {
            "plddt": -1.0,
            "AB": {"plddt": -2.0},
            "custom_loss": 0.25,
        },
    )

    assert merged["plddt"] == -1.0
    assert merged["AB"]["plddt"] == -2.0
    assert merged["AB"]["ptm"] == 0.8
    assert merged["custom_loss"] == 0.25


def test_merge_score_details_preserves_attribute_access_for_expression_context() -> None:
    engine = LossEngine(
        {
            "loss_terms": {},
            "expression_terms": {"pair_min_iptm": "min(AB.iptm, AC.iptm)"},
        },
        validate_config=False,
    )
    engine.setup(
        weighted_score_expression="pair_min_iptm",
        early_stopping="pair_min_iptm > 0.5",
        acceptance_threshold=None,
        validate_config=False,
    )
    scores = StandardScores(
        names=["AB", "AC"],
        plddt={"AB": [0.9], "AC": [0.8]},
        iptm={"AB": [0.4], "AC": [0.6]},
        complex_paths={"AB": Path("ab.pdb"), "AC": Path("ac.pdb")},
    )

    _, detail = engine.compute_loss(scores, runtime_config={})
    merged = merge_score_details(scores, detail)

    assert merged["AB"].iptm == 0.4
    assert merged["AC"].iptm == 0.6
    assert engine.is_early_stopping(merged) is False
