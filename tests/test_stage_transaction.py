from __future__ import annotations

from types import SimpleNamespace

import pytest

from astrolabe.stage_transaction import (
    begin_direct_stage_entry,
    finish_direct_stage_entry_decision,
    plan_stage_transaction,
)


class _StageManager:
    def __init__(self) -> None:
        self.default_setting = SimpleNamespace(evaluator="Eval0", oligo=["A"])
        self.stage_args = {
            "default": self.default_setting,
            "stage_1": SimpleNamespace(evaluator="Eval1", oligo=["AB"]),
        }
        self.current_setting = self.default_setting
        self.current_stage = "default"
        self.stage_set_calls = []

    def get_transition_consistency_gate(self, stage_name):
        return None

    def register_stage_entry_reference(self, **kwargs):
        pass

    def set_stage(self, stage_name):
        self.stage_set_calls.append(stage_name)
        self.current_stage = stage_name
        self.current_setting = self.stage_args[stage_name]


def test_target_evaluation_failure_restores_source_stage_and_allows_retry() -> None:
    stage_manager = _StageManager()
    plan = plan_stage_transaction(stage_manager, "stage_1")
    source = SimpleNamespace(name="source")

    def fail():
        raise RuntimeError("target evaluation failed")

    with pytest.raises(RuntimeError, match="target evaluation failed"):
        begin_direct_stage_entry(
            stage_manager, plan, previous_stage_result=source,
            evaluate_target=fail, clone_result=lambda result: result,
        )
    assert stage_manager.current_stage == "default"
    assert stage_manager.current_setting is stage_manager.default_setting

    target = SimpleNamespace(name="target")
    attempt = begin_direct_stage_entry(
        stage_manager, plan, previous_stage_result=source,
        evaluate_target=lambda: target, clone_result=lambda result: result,
    )
    assert attempt.evaluation_result is target
    assert stage_manager.current_stage == "stage_1"


def test_finish_direct_stage_entry_decision_rejects_and_rolls_back() -> None:
    stage_manager = _StageManager()
    plan = plan_stage_transaction(stage_manager, "stage_1")
    previous_stage_result = SimpleNamespace(name="source")
    evaluation_result = SimpleNamespace(name="target")
    attempt = begin_direct_stage_entry(
        stage_manager,
        plan,
        previous_stage_result=previous_stage_result,
        evaluate_target=lambda: evaluation_result,
        clone_result=lambda result: result,
    )

    decision = finish_direct_stage_entry_decision(
        stage_manager,
        attempt,
        previous_stage_result=previous_stage_result,
        evaluation_result=evaluation_result,
        is_accepted=False,
    )

    assert decision.evaluation_result is previous_stage_result
    assert decision.is_accepted is False
    assert decision.entered_stage_name == "stage_1"
    assert stage_manager.current_stage == "default"
    assert stage_manager.stage_set_calls == ["stage_1", "default"]
