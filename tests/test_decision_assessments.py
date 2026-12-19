from types import SimpleNamespace
from dataclasses import replace
import csv

import pytest

from astrolabe.core import global_config
from astrolabe.design.decision_maker import Decisions
from astrolabe.evaluators.scores import Scores
from astrolabe.design.stage_manager import StageState


def stage_manager():
    return SimpleNamespace(current_mutators=(), stage_state=StageState(
        stage_name="one", execution_stage_name="one", entrance_condition=None,
        evaluator_alias=(), oligos=(), ignored_complexes=(), negative_design_complexes=(),
        mutators=(), mutator_weights=None, weighted_score_expression="",
        acceptance_gate=None, acceptance_threshold=None, early_stopping=None,
        prefix_early_stopping=None, active_loss_terms=None, mutation_num=None,
        transition_consistency_gate=None,
    ))


class Loss:
    def __init__(self, score):
        self.score = score

    def compute_loss(self, result, runtime):
        return self.score, {"metric": {"value": self.score}}

    def is_early_stopping(self, detail):
        return False

    def is_soft_accepted(self, detail):
        return False


def test_attempts_and_stage_reassessment_preserve_evidence_and_csv(tmp_path):
    global_config.reset()
    calls = []
    stage = stage_manager()
    global_config.components.stage_manager = stage
    global_config.design_state.segment_manager = SimpleNamespace(
        apply_mutations=lambda: calls.append("apply"),
        clear_mutations=lambda: calls.append("clear"),
    )
    global_config.runtime_resources.out_dir = tmp_path
    global_config.design_state.protomers = {
        "A": SimpleNamespace(type=SimpleNamespace(value="p"), mutated_sequence="BBB")
    }
    global_config.decision_policy.use_metropolis_acceptance = False
    initial = Scores(names=[])
    decisions = Decisions({0: {"pA": "AAA"}}, {0: 1.0}, {0: initial},
                          {0: {"metric": {"value": 1.0}}}, [0], 0, {0: "one"})
    decisions.dump_results(tmp_path)
    rejected, accepted = Scores(names=[]), Scores(names=[])
    assert decisions.make_mutation_decision(1, rejected, Loss(0), {})[2] is False
    assert decisions.make_mutation_decision(2, accepted, Loss(2), {})[2] is True
    stage.stage_state = replace(stage.stage_state, stage_name="two", execution_stage_name="two")
    reevaluated = Scores(names=[])
    decisions.recompute_last_score(Loss(3), {}, reevaluated)
    stage.stage_state = replace(stage.stage_state, stage_name="three", execution_stage_name="three")
    decisions.recompute_last_score(Loss(4), {}, Scores(names=[]))
    items = decisions.assessments
    assert [(x.kind, x.step, x.attempt_id, x.accepted_revision, x.accepted) for x in items] == [
        ("initial", 0, None, 0, True), ("mutation", 1, 1, 0, False),
        ("mutation", 2, 2, 1, True), ("stage_reassessment", 2, 2, 1, True),
        ("stage_reassessment", 2, 2, 1, True),
    ]
    assert [x.assessment_id for x in items] == list(range(5))
    assert [x.weighted_score for x in items] == [1, 0, 2, 3, 4]
    assert items[1].evaluation_result is rejected
    assert items[2].evaluation_result is accepted
    assert items[3].evaluation_result is reevaluated
    decisions.scores_detail[2]["metric"]["value"] = 99
    assert items[2].score_details["metric"]["value"] == 2
    assert calls == ["clear", "apply"]
    assert decisions.last_accepted == 2
    with (tmp_path / "scores.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["step"], r["accepted"], r["stage"]) for r in rows] == [
        ("0", "True", "one"), ("1", "False", "one"), ("2", "True", "one"),
        ("2", "True", "two"), ("2", "True", "three"),
    ]
    assert not {"attempt_id", "assessment_id", "accepted_revision"} & rows[0].keys()
    global_config.reset()


def test_failed_decision_does_not_record_completed_assessment(tmp_path):
    global_config.reset()
    global_config.components.stage_manager = stage_manager()
    decisions = Decisions({0: {}}, {0: 1}, {0: Scores(names=[])}, {0: {}}, [0], 0, {0: "one"})
    class Broken:
        def compute_loss(self, result, runtime):
            raise RuntimeError("failure")
    with pytest.raises(RuntimeError, match="failure"):
        decisions.make_mutation_decision(1, Scores(names=[]), Broken(), {})
    assert len(decisions.assessments) == 1
    global_config.reset()


@pytest.mark.parametrize("failure", ["apply", "clear", "dump"])
def test_commit_failure_keeps_existing_mutation_boundary(tmp_path, monkeypatch, failure):
    global_config.reset()
    events = []

    def action(name):
        events.append(name)
        if name == failure:
            raise RuntimeError(name)

    global_config.components.stage_manager = stage_manager()
    global_config.design_state.segment_manager = SimpleNamespace(
        apply_mutations=lambda: action("apply"),
        clear_mutations=lambda: action("clear"),
    )
    global_config.runtime_resources.out_dir = tmp_path
    global_config.decision_policy.use_metropolis_acceptance = False
    decisions = Decisions({0: {}}, {0: 1}, {0: Scores(names=[])}, {0: {}}, [0], 0, {0: "one"})
    if failure == "dump":
        monkeypatch.setattr(decisions, "dump_results", lambda *args, **kwargs: action("dump"))
    score = 0 if failure == "clear" else 2
    with pytest.raises(RuntimeError, match=failure):
        decisions.make_mutation_decision(1, Scores(names=[]), Loss(score), {})
    assert decisions.last_accepted == (0 if failure == "clear" else 1)
    assert decisions.accepted_steps == ([0] if failure == "clear" else [0, 1])
    assert events == (["apply", "dump"] if failure == "dump" else [failure])
    assert len(decisions.row_history) == (1 if failure == "dump" else 0)
    assert len(decisions.assessments) == 1
    global_config.reset()


def test_observation_failure_does_not_undo_decision_and_marks_revision_unknown(tmp_path, monkeypatch):
    import json
    import astrolabe.design.decision_maker as module

    global_config.reset()
    events = []
    global_config.components.stage_manager = stage_manager()
    global_config.design_state.segment_manager = SimpleNamespace(
        apply_mutations=lambda: events.append("apply"),
        clear_mutations=lambda: events.append("clear"),
    )
    global_config.runtime_resources.out_dir = tmp_path
    global_config.decision_policy.use_metropolis_acceptance = False
    decisions = Decisions({0: {}}, {0: 1}, {0: Scores(names=[])}, {0: {}}, [0], 0, {0: "one"})
    original_snapshot = module._snapshot_result
    monkeypatch.setattr(module, "_snapshot_result", lambda result, details: (_ for _ in ()).throw(RuntimeError("snapshot failed")))
    result = decisions.make_mutation_decision(1, Scores(names=[]), Loss(2), {})
    assert result[2] is True
    assert events == ["apply"]
    assert decisions.last_accepted == 1
    assert decisions.accepted_steps == [0, 1]
    assert decisions.row_history[-1]["accepted"] is True
    assert (tmp_path / "scores.csv").exists()
    assert len(decisions.assessments) == 1
    assert decisions._attempt_count == 0
    assert json.loads(json.dumps(decisions.observation_errors))[0]["error_type"] == "RuntimeError"
    monkeypatch.setattr(module, "_snapshot_result", original_snapshot)
    assert decisions.make_mutation_decision(2, Scores(names=[]), Loss(3), {})[2] is True
    assert decisions.assessments[-1].attempt_id == 1
    assert decisions.assessments[-1].accepted_revision is None
    assert decisions._attempt_count == 1
    global_config.reset()


def test_observation_failure_preserves_rng_and_policy_outcome(tmp_path, monkeypatch):
    import numpy as np
    import astrolabe.design.decision_maker as module

    original_snapshot = module._snapshot_result

    def run_case(fail_observation):
        global_config.reset()
        operations = []
        global_config.components.stage_manager = stage_manager()
        global_config.design_state.segment_manager = SimpleNamespace(
            apply_mutations=lambda: operations.append("apply"),
            clear_mutations=lambda: operations.append("clear"),
        )
        global_config.runtime_resources.out_dir = tmp_path
        global_config.decision_policy.use_metropolis_acceptance = True
        global_config.decision_policy.initial_temperature = 1.0
        monkeypatch.setattr(module, "_snapshot_result", original_snapshot)
        decisions = Decisions({0: {}}, {0: 1}, {0: Scores(names=[])}, {0: {}}, [0], 0, {0: "one"})
        if fail_observation:
            monkeypatch.setattr(module, "_snapshot_result", lambda result, details: (_ for _ in ()).throw(RuntimeError("observer")))
        np.random.seed(12)
        early, _, accepted = decisions.make_mutation_decision(1, Scores(names=[]), Loss(0), {})
        return early, accepted, decisions.last_accepted, decisions.row_history, operations, float(np.random.uniform())

    assert run_case(False) == run_case(True)
    global_config.reset()
