from __future__ import annotations

import csv
from types import SimpleNamespace

import pytest

import run as run_mod
from astrolabe.core import global_config
from astrolabe.design import native_flow
from native_flow_test_support import _project as project_test_scores
from native_flow_test_support import native_flow_test_projections


@pytest.fixture(autouse=True)
def stage_score_projection(native_flow_test_projections, monkeypatch):
    def project(scores, translation, data, decisions, stage_manager, history, *, process_resource):
        return project_test_scores(
            scores, translation, data, None, decisions, stage_manager,
            len(history.records), history,
        )

    monkeypatch.setattr(native_flow, "_project", project)


class _EvalResult:
    def __init__(self, names, *, score: float = 0.0, iptm: float = 0.0):
        self.names = list(names)
        self.score = score
        self.iptm = iptm

    def clone(self):
        return _EvalResult(self.names, score=self.score, iptm=self.iptm)


class _StageManager:
    def __init__(self, entrance):
        self.default_setting = SimpleNamespace(evaluator="Eval0", oligo=["A"])
        self.stage_args = {
            "default": self.default_setting,
            "target_protenix": SimpleNamespace(evaluator="Eval1", oligo=["AB"]),
        }
        self.find_entrance_stage = entrance
        self.current_mutators = []
        self.set_stage("default")

    def set_stage(self, stage_name):
        self.current_stage = stage_name
        self.current_setting = self.stage_args[stage_name]
        self.current_evaluator = self.current_setting.evaluator
        self.current_oligo = self.current_setting.oligo

    def get_transition_consistency_gate(self, stage_name):
        return None

    def resolve_stage_evaluator_instance(self, stage_unit):
        return stage_unit.evaluator


def test_run_optimization_loop_preserves_source_row_for_direct_stage_reevaluation(
    monkeypatch,
    tmp_path,
) -> None:
    global_config.reset()
    global_config.init_const("initial_temperature", 0.05)
    global_config.init_const("use_metropolis_acceptance", False)
    global_config.init_const(
        "segment_manager",
        SimpleNamespace(apply_mutations=lambda: None, clear_mutations=lambda: None),
    )
    global_config.init_const(
        "protomers",
        {
            "A": SimpleNamespace(
                type=SimpleNamespace(value="p"),
                sequence="AAAA",
                mutated_sequence="AAAT",
            )
        },
    )
    global_config.init_const("out_dir", tmp_path)

    initial_eval = _EvalResult(["A"], score=0.1, iptm=0.1)
    source_eval = _EvalResult(["A"], score=2.5, iptm=0.71)
    target_eval = _EvalResult(["AB"], score=0.8, iptm=0.075)

    stage_manager = _StageManager(
        lambda _result, _loss: "target_protenix" if int(global_config.step) == 1 else None
    )
    global_config.init_const("stage_manager", stage_manager)

    class _Loss:
        def compute_loss(self, eval_result, _runtime_config):
            return eval_result.score, {"iptm": eval_result.iptm}

        def is_early_stopping(self, _scores_detail):
            return False

        def is_soft_accepted(self, _scores_detail):
            return False

        def passes_acceptance_gate(self, _scores_detail):
            return True

    eval_results = iter([source_eval, target_eval])
    monkeypatch.setattr(run_mod, "execute_mutation_step", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        run_mod,
        "perform_evaluation",
        lambda *_args, **_kwargs: next(eval_results),
    )

    run_mod.run_optimization_loop(
        args=SimpleNamespace(steps=2),
        loss_computer=_Loss(),
        initial_evaluation_result=initial_eval,
        stage_manager=stage_manager,
        runtime_config={},
    )

    rows = list(csv.DictReader((tmp_path / "scores.csv").open("r", encoding="utf-8")))
    step_rows = [row for row in rows if row["step"] == "1"]

    assert len(step_rows) == 2
    source_row, target_row = step_rows
    assert source_row["stage"] == "default"
    assert source_row["note"] == "enter stage"
    assert float(source_row["weighted_score"]) == 2.5
    assert float(source_row["iptm"]) == 0.71

    assert target_row["stage"] == "target_protenix"
    assert target_row["note"] == "re-evaluate due to stage change"
    assert float(target_row["weighted_score"]) == 0.8
    assert float(target_row["iptm"]) == 0.075


def test_run_optimization_loop_does_not_enter_stage_from_rejected_candidate(
    monkeypatch,
) -> None:
    global_config.reset()

    decision_calls: list[tuple[int, tuple[str, ...], bool]] = []
    entrance_scores: list[float] = []

    eval_default = _EvalResult(["A"], score=0.5)
    eval_candidate = _EvalResult(["A"], score=0.25)

    class _FakeDecisions:
        last_accepted = 0

        def make_mutation_decision(
            self,
            step,
            eval_result,
            loss_computer,
            runtime_config,
            force_accept: bool = False,
            stage_entry: float = 0.0,
        ):
            decision_calls.append((int(step), tuple(eval_result.names), bool(force_accept)))
            return False, eval_default, False

        def recompute_last_score(self, loss_computer, runtime_config, evaluation_result):
            return None

    def entrance(result, _loss):
        entrance_scores.append(result.score)
        return "target_protenix" if result.score <= 0.25 else None

    stage_manager = _StageManager(entrance)

    monkeypatch.setattr(
        run_mod,
        "Decisions",
        SimpleNamespace(create=lambda *_args, **_kwargs: _FakeDecisions()),
    )
    monkeypatch.setattr(run_mod, "execute_mutation_step", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        run_mod,
        "perform_evaluation",
        lambda *args, **kwargs: eval_candidate,
    )

    runtime_config = {}
    run_mod.run_optimization_loop(
        args=SimpleNamespace(steps=2),
        loss_computer=SimpleNamespace(compute_loss=lambda *_args, **_kwargs: (0.0, {})),
        initial_evaluation_result=eval_default,
        stage_manager=stage_manager,
        runtime_config=runtime_config,
    )

    assert stage_manager.current_stage == "default"
    assert entrance_scores and all(score == 0.5 for score in entrance_scores)
    assert all(force_accept is False for _, _, force_accept in decision_calls)
