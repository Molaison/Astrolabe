"""Best-effort proposal contracts with synthetic anchors, without Rosetta/model runs."""

from __future__ import annotations

import numpy as np
import pytest

from astrolabe.evaluators.scores import Scores
from astrolabe.mutators.proton_network_geometry import (
    NetworkProposalParameters,
    _best_effort_pair_preferences,
)


_ONE_LETTER = {"HIS": "H", "LYS": "K", "ARG": "R"}


def _assert_legal_preferences(prefs, sequence, mutable_positions, pair):
    """Every role is legal, preserves fixed identities, and changes the sequence."""
    assert prefs
    free = set(mutable_positions)
    assert {frozenset((p["i"], p["j"])) for p in prefs} == {frozenset(pair)}
    for pref in prefs:
        assert pref["aa_i"] == "HIS"
        assert pref["aa_j"] in _ONE_LETTER
        assert pref["quality"] == 0.0
        edited = []
        for position, token in ((pref["i"], pref["aa_i"]),
                                (pref["j"], pref["aa_j"])):
            aa = _ONE_LETTER[token]
            if position not in free:
                assert aa == sequence[position]
            if aa != sequence[position]:
                edited.append(position)
        assert edited
        assert set(edited) <= free


def _anchors(**positions):
    return {int(i): np.asarray(xyz, dtype=float) for i, xyz in positions.items()}














@pytest.mark.parametrize("target_internal_iptm", [0.0, 0.99])
def test_abcd_score_uses_a_to_bcd_interfaces_and_a_chain_ptm(target_internal_iptm):
    from astrolabe.losses.base import LossEngine
    from astrolabe.losses.confidence import binder_ptm, chain_pair_iptm

    # Synthetic confidence values: target-only interfaces must not affect iPTM_A_BCD.
    matrix = np.array([
        [0.0, 0.1, 0.2, 0.3],
        [0.1, 0.0, target_internal_iptm, target_internal_iptm],
        [0.2, target_internal_iptm, 0.0, target_internal_iptm],
        [0.3, target_internal_iptm, target_internal_iptm, 0.0],
    ])
    evaluation = Scores(names=["ABCD"], chain_pair_scores={"ABCD": {
        "chain_pair_iptm": [matrix],
        "chain_ptm": [np.array([0.65, 0.95, 0.95, 0.95])],
    }})
    interface = chain_pair_iptm(evaluation, chain_a="A", chain_b=["B", "C", "D"])["ABCD"]
    ptm_a = binder_ptm(evaluation, binder_chain="A")["ABCD"]
    assert interface == pytest.approx(0.2)
    assert ptm_a == pytest.approx(0.65)

    expression = "iptm_A_BCD + 0.4 * ptm_A + R"
    engine = LossEngine({"loss_terms": {}}, validate_config=False)
    engine.setup(weighted_score_expression=expression, early_stopping=None,
                 acceptance_threshold=None, validate_config=False)
    # R is an arbitrary synthetic scalar here; its scientific definition is unchanged.
    scores = {"iptm_A_BCD": interface, "ptm_A": ptm_a, "R": 0.125}
    assert engine.weighted_score(scores, expression) == pytest.approx(0.2 + 0.4 * 0.65 + 0.125)
