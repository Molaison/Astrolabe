from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from astrolabe.core import global_config
from astrolabe.decision_context import (
    build_decision_score_context,
    passes_stage_entry_acceptance_gate,
)
from astrolabe.evaluators.utils import StandardScores
from astrolabe.stage_transition import TransitionConsistencyGateResult


def _scores() -> StandardScores:
    return StandardScores(
        names=["A"],
        plddt={"A": [0.8]},
        complex_paths={"A": Path("a.pdb")},
    )


def test_active_transition_gate_requires_explicit_runtime_metadata() -> None:
    global_config.reset()
    global_config.init_const("protomers", {})
    global_config.init_const(
        "stage_manager",
        SimpleNamespace(
            transition_consistency_gate_context=SimpleNamespace(
                source_stage="global_source",
                target_stage="global_target",
            ),
            transition_consistency_gate_attempts=7,
        ),
    )
    loss = SimpleNamespace(
        compute_loss=lambda _eval_result, _runtime_config: (1.0, {"plddt": 0.8}),
    )

    with pytest.raises(ValueError, match="transition_consistency_gate_metadata"):
        build_decision_score_context(
            eval_result=_scores(),
            loss_computer=loss,
            runtime_config={
                "transition_consistency_gate_result": TransitionConsistencyGateResult(
                    gate_active=True,
                    score=0.95,
                    threshold=0.9,
                    passed=True,
                    comparisons={},
                ),
            },
        )


def test_stage_entry_acceptance_helper_uses_gate_and_self_delta_context() -> None:
    global_config.reset()
    global_config.init_const("protomers", {})
    seen = {}

    def _passes(scores_detail):
        seen.update(scores_detail)
        return (
            scores_detail["stage_entry"] == 1.0
            and scores_detail["transition_consistency_gate_score"] >= 0.8
            and scores_detail["previous_plddt"] == scores_detail["plddt"]
            and scores_detail["delta_plddt"] == 0.0
        )

    loss = SimpleNamespace(
        compute_loss=lambda _eval_result, _runtime_config: (
            1.0,
            {"plddt": 0.9},
        ),
        passes_acceptance_gate=_passes,
    )

    assert passes_stage_entry_acceptance_gate(
        eval_result=_scores(),
        loss_computer=loss,
        runtime_config={
            "transition_consistency_gate_result": TransitionConsistencyGateResult(
                gate_active=True,
                score=0.91,
                threshold=0.8,
                passed=True,
                comparisons={},
            ),
            "transition_consistency_gate_metadata": {
                "source_stage": "default",
                "target_stage": "stage_1",
                "attempt": 1,
            },
        },
    )

    assert seen["stage_entry"] == 1.0
    assert seen["transition_consistency_gate_score"] == 0.91
    assert seen["delta_plddt"] == 0.0
