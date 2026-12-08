from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

import run as run_mod
from astrolabe.core import global_config
from astrolabe.design import native_flow
from astrolabe.evaluators.scores import Scores
from astrolabe.losses.base import LossEngine
from astrolabe.design.stage_manager import StageManager
from astrolabe.design.stage_transition import compute_reference_consistency
from astrolabe.core.reference_selection import ReferenceGateResult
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


pytestmark = pytest.mark.usefixtures("stage_score_projection")


def _scores_at(tmp_path: Path, *names: str) -> Scores:
    complex_paths = {}
    for name in names:
        structure_path = tmp_path / f"{name.lower()}.pdb"
        structure_path.write_text(f"{name}\n", encoding="utf-8")
        complex_paths[name] = structure_path
    return Scores(
        names=list(names),
        plddt={name: [1.0] for name in names},
        complex_paths=complex_paths,
    )


def _init_loss() -> LossEngine:
    global_config.reset()
    loss_computer = LossEngine({"loss_terms": {}})
    global_config.components.loss_computer = loss_computer
    global_config.design_state.protomers = {}
    return loss_computer


def test_run_optimization_loop_stays_in_source_stage_after_attempt_limit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    loss_computer = _init_loss()
    global_config.components.mutators = {"MCMC": SimpleNamespace()}
    global_config.components.evaluators = {"Eval0": object(), "Eval1": object()}
    global_config.runtime_resources.out_dir = tmp_path

    stage_args = {
        "default": {
            "oligo": ["A"],
            "mutation_num": 1,
            "weighted_score_expression": "plddt",
            "evaluator": "Eval0",
            "mutators": ["MCMC"],
        },
        "stage_1": {
            "oligo": ["AB"],
            "_entrance": "plddt > 0.0",
            "evaluator": "Eval1",
            "transition_consistency_gate": {
                "weight": 0.5,
                "consistency_threshold": 0.9,
                "max_attempts": 1,
            },
        },
    }
    stage_manager = StageManager(stage_args, loss_computer=loss_computer)
    global_config.components.stage_manager = stage_manager

    initial_eval = _scores_at(tmp_path, "A")
    accepted_eval = _scores_at(tmp_path, "A")
    gate_seed = _scores_at(tmp_path, "AB")

    class _Decisions:
        last_accepted = 0

        def __init__(self):
            self.calls = 0

        def make_mutation_decision(
            self, step, evaluation_result, loss_computer, runtime_config, force_accept=False,
            stage_entry=0.0,
        ):
            self.calls += 1
            return False, evaluation_result, True if self.calls == 1 else False

        def recompute_last_score(self, loss_computer, runtime_config, evaluation_result):
            return None

    decisions = _Decisions()

    monkeypatch.setattr(run_mod, "execute_mutation_step", lambda *args, **kwargs: None)
    eval_results = iter([accepted_eval, gate_seed, gate_seed])
    monkeypatch.setattr(
        run_mod, "perform_evaluation", lambda *args, **kwargs: next(eval_results)
    )
    monkeypatch.setattr(run_mod.Decisions, "create", lambda *args, **kwargs: decisions)
    monkeypatch.setattr(
        stage_manager,
        "find_entrance_stage",
        lambda evaluation_result, loss_computer: "stage_1" if int(global_config.current_run_state.step) == 1 else None,
    )
    monkeypatch.setattr(
        stage_manager,
        "evaluate_transition_consistency",
        lambda eval_result: SimpleNamespace(
            gate_active=True,
            score=0.4,
            threshold=0.9,
            passed=False,
            comparisons={},
        ),
    )

    result = run_mod.run_optimization_loop(
        args=SimpleNamespace(steps=3),
        loss_computer=SimpleNamespace(compute_loss=lambda *args, **kwargs: (0.0, {})),
        initial_evaluation_result=initial_eval,
        stage_manager=stage_manager,
        runtime_config={},
    )

    assert stage_manager.transition_consistency_gate_context is None
    assert stage_manager.current_stage == "default"
    assert result.names == accepted_eval.names


def test_initial_gated_stage_entry_strips_reference_gate_from_seed_acceptance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    loss_computer = _init_loss()
    global_config.components.mutators = {"MCMC": SimpleNamespace()}
    global_config.components.evaluators = {"Eval0": object()}
    global_config.runtime_resources.out_dir = tmp_path

    stage_args = {
        "default": {
            "oligo": ["AB"],
            "mutation_num": 1,
            "weighted_score_expression": "plddt",
            "evaluator": "Eval0",
            "mutators": ["MCMC"],
        },
        "stage_1": {
            "oligo": ["AB"],
            "_entrance": "plddt > 0.0",
            "evaluator": "Eval0",
            "transition_consistency_gate": {
                "consistency_threshold": 0.8,
            },
        },
    }
    stage_manager = StageManager(stage_args, loss_computer=loss_computer)
    global_config.components.stage_manager = stage_manager

    initial_eval = _scores_at(tmp_path, "AB")
    passed_gate = SimpleNamespace(
        gate_active=True,
        score=0.91,
        threshold=0.8,
        passed=True,
        comparisons={"AB~AB": 0.91},
    )

    class _Decisions:
        last_accepted = 0

        def __init__(self):
            self.recompute_runtime = None

        def dump_results(self, *_args, **_kwargs):
            return None

        def recompute_last_score(self, loss_computer, runtime_config, evaluation_result):
            self.recompute_runtime = dict(runtime_config)

    class _GateLoss:
        def __init__(self):
            self.acceptance_scores_detail = None

        def compute_loss(self, eval_result, runtime_config):
            return 0.0, {"plddt": 0.9}

        def passes_acceptance_gate(self, scores_detail):
            self.acceptance_scores_detail = dict(scores_detail)
            assert "transition_consistency_gate_score" in scores_detail
            assert "reference_gate_active" not in scores_detail
            assert "reference_tmscore" not in scores_detail
            return True

    decisions = _Decisions()
    gate_loss = _GateLoss()

    def _fake_prepare(evaluation_result, *, timing, loss_computer, runtime_config):
        runtime_config["reference_gate_result"] = ReferenceGateResult(
            gate_active=True,
            score=0.91,
            threshold=0.87,
            passed=True,
            comparisons={},
            per_oligo_tmscore={"AB": 0.91},
        )
        return evaluation_result

    monkeypatch.setattr(run_mod, "_prepare_structure_start_runtime", _fake_prepare)
    monkeypatch.setattr(run_mod.Decisions, "create", lambda *args, **kwargs: decisions)
    monkeypatch.setattr(
        stage_manager,
        "find_entrance_stage",
        lambda evaluation_result, loss_computer: "stage_1"
        if int(global_config.current_run_state.step) == 0
        else None,
    )
    monkeypatch.setattr(
        stage_manager,
        "evaluate_transition_consistency",
        lambda eval_result: passed_gate,
    )

    runtime_config = {}
    result = run_mod.run_optimization_loop(
        args=SimpleNamespace(steps=1),
        loss_computer=gate_loss,
        initial_evaluation_result=initial_eval,
        stage_manager=stage_manager,
        runtime_config=runtime_config,
    )

    assert result.names == ["AB"]
    assert stage_manager.current_stage == "stage_1"
    assert gate_loss.acceptance_scores_detail is not None
    assert decisions.recompute_runtime is not None
    assert "transition_consistency_gate_result" in decisions.recompute_runtime
    assert "reference_gate_result" not in decisions.recompute_runtime
    assert "reference_gate_result" not in runtime_config


def test_run_optimization_loop_blocks_seed_pass_on_acceptance_gate(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    loss_computer = _init_loss()
    global_config.components.mutators = {"MCMC": SimpleNamespace()}
    global_config.components.evaluators = {"Eval0": object(), "Eval1": object()}
    global_config.runtime_resources.out_dir = tmp_path

    stage_args = {
        "default": {
            "oligo": ["A"],
            "mutation_num": 1,
            "weighted_score_expression": "plddt",
            "evaluator": "Eval0",
            "mutators": ["MCMC"],
        },
        "stage_1": {
            "oligo": ["AB"],
            "_entrance": "plddt > 0.0",
            "evaluator": "Eval1",
            "acceptance_gate": "pair_hotspot_support >= 0.14",
            "transition_consistency_gate": {
                "consistency_threshold": 0.8,
            },
        },
    }
    stage_manager = StageManager(stage_args, loss_computer=loss_computer)
    global_config.components.stage_manager = stage_manager

    initial_eval = _scores_at(tmp_path, "A")
    accepted_eval = _scores_at(tmp_path, "A")
    gate_seed = _scores_at(tmp_path, "AB")
    passed_gate = SimpleNamespace(
        gate_active=True,
        score=0.91,
        threshold=0.8,
        passed=True,
        comparisons={"AB~A": 0.91},
    )

    class _Decisions:
        last_accepted = 0

        def __init__(self):
            self.recompute_called = False

        def make_mutation_decision(
            self, step, evaluation_result, loss_computer, runtime_config, force_accept=False,
            stage_entry=0.0,
        ):
            return False, evaluation_result, True

        def recompute_last_score(self, loss_computer, runtime_config, evaluation_result):
            self.recompute_called = True

    decisions = _Decisions()

    hard_gate_loss = SimpleNamespace(
        compute_loss=lambda eval_result, runtime_config: (
            0.0,
            {"pair_hotspot_support": 0.0},
        ),
        passes_acceptance_gate=lambda scores_detail: scores_detail[
            "pair_hotspot_support"
        ]
        >= 0.14,
    )

    monkeypatch.setattr(run_mod, "execute_mutation_step", lambda *args, **kwargs: None)
    eval_results = iter([accepted_eval, gate_seed])
    monkeypatch.setattr(
        run_mod, "perform_evaluation", lambda *args, **kwargs: next(eval_results)
    )
    monkeypatch.setattr(run_mod.Decisions, "create", lambda *args, **kwargs: decisions)
    monkeypatch.setattr(
        stage_manager,
        "find_entrance_stage",
        lambda evaluation_result, loss_computer: "stage_1" if int(global_config.current_run_state.step) == 1 else None,
    )
    monkeypatch.setattr(
        stage_manager,
        "evaluate_transition_consistency",
        lambda eval_result: passed_gate,
    )

    runtime_config = {}
    with caplog.at_level(logging.INFO):
        result = run_mod.run_optimization_loop(
            args=SimpleNamespace(steps=2),
            loss_computer=hard_gate_loss,
            initial_evaluation_result=initial_eval,
            stage_manager=stage_manager,
            runtime_config=runtime_config,
        )

    assert decisions.recompute_called is False
    assert stage_manager.current_stage == "default"
    assert stage_manager.transition_consistency_gate_context is not None
    assert stage_manager.current_transition_input_scores is gate_seed
    assert "transition_consistency_gate_result" not in runtime_config
    assert "transition_consistency_gate_metadata" not in runtime_config
    assert result is gate_seed
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "transition_consistency_gate" in message
        and "seed_reject reason=acceptance_gate" in message
        for message in messages
    )



def test_run_optimization_loop_preserves_source_reference_before_target_reevaluation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    loss_computer = _init_loss()
    global_config.components.mutators = {"MCMC": SimpleNamespace()}
    global_config.components.evaluators = {"Eval0": object(), "Eval1": object()}
    global_config.runtime_resources.out_dir = tmp_path

    stage_args = {
        "default": {
            "oligo": ["AB"],
            "mutation_num": 1,
            "weighted_score_expression": "plddt",
            "evaluator": "Eval0",
            "mutators": ["MCMC"],
        },
        "stage_1": {
            "oligo": ["AB"],
            "_entrance": "plddt > 0.0",
            "evaluator": "Eval1",
            "transition_consistency_gate": {
                "consistency_threshold": 0.8,
            },
        },
    }
    stage_manager = StageManager(stage_args, loss_computer=loss_computer)
    global_config.components.stage_manager = stage_manager

    canonical = tmp_path / "structures" / "step_001_AB_model.cif"
    canonical.parent.mkdir(parents=True, exist_ok=True)
    canonical.write_text("SOURCE\n", encoding="utf-8")

    initial_eval = Scores(
        names=["AB"],
        plddt={"AB": [1.0]},
        complex_paths={"AB": canonical},
    )
    accepted_eval = initial_eval.clone()

    class _Decisions:
        last_accepted = 0

        def make_mutation_decision(
            self, step, evaluation_result, loss_computer, runtime_config, force_accept=False,
            stage_entry=0.0,
        ):
            return False, evaluation_result, True

        def recompute_last_score(self, loss_computer, runtime_config, evaluation_result):
            return None

    decisions = _Decisions()

    def _perform_target_evaluation(*args, **kwargs):
        canonical.write_text("TARGET\n", encoding="utf-8")
        return Scores(
            names=["AB"],
            plddt={"AB": [1.0]},
            complex_paths={"AB": canonical},
        )

    eval_call_count = {"count": 0}

    def _perform_evaluation(*args, **kwargs):
        eval_call_count["count"] += 1
        if eval_call_count["count"] == 1:
            return accepted_eval
        return _perform_target_evaluation(*args, **kwargs)

    monkeypatch.setattr(run_mod, "execute_mutation_step", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_mod, "perform_evaluation", _perform_evaluation)
    monkeypatch.setattr(run_mod.Decisions, "create", lambda *args, **kwargs: decisions)
    monkeypatch.setattr(
        stage_manager,
        "find_entrance_stage",
        lambda evaluation_result, loss_computer: "stage_1" if int(global_config.current_run_state.step) == 1 else None,
    )

    def _evaluate_transition_consistency(eval_result):
        assert stage_manager.transition_consistency_gate_context is not None
        return compute_reference_consistency(
            current_scores=eval_result,
            reference_scores=stage_manager.transition_consistency_gate_context.reference_scores,
            threshold=0.8,
            compare_fn=lambda current_structure, reference_structure, **kwargs: (
                1.0
                if Path(current_structure).read_text(encoding="utf-8")
                == Path(reference_structure).read_text(encoding="utf-8")
                else 0.0
            ),
        )

    monkeypatch.setattr(
        stage_manager,
        "evaluate_transition_consistency",
        _evaluate_transition_consistency,
    )

    result = run_mod.run_optimization_loop(
        args=SimpleNamespace(steps=2),
        loss_computer=SimpleNamespace(compute_loss=lambda *args, **kwargs: (0.0, {})),
        initial_evaluation_result=initial_eval,
        stage_manager=stage_manager,
        runtime_config={},
    )

    assert stage_manager.current_stage == "default"
    assert stage_manager.transition_consistency_gate_context is not None
    assert result.names == ["AB"]


def test_run_optimization_loop_keeps_active_gate_after_acceptance_gate_reject(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    loss_computer = _init_loss()
    loss_computer.compute_loss = lambda *_args, **_kwargs: (
        0.0,
        {"pair_hotspot_support": 0.0},
    )
    global_config.design_state.segment_manager = SimpleNamespace(
        apply_mutations=lambda: None,
        clear_mutations=lambda: None,
    )
    global_config.components.mutators = {"MCMC": SimpleNamespace()}
    global_config.components.evaluators = {"Eval0": object(), "Eval1": object()}
    global_config.runtime_resources.out_dir = tmp_path
    global_config.decision_policy.use_metropolis_acceptance = False

    stage_args = {
        "default": {
            "oligo": ["A"],
            "mutation_num": 1,
            "weighted_score_expression": "plddt",
            "evaluator": "Eval0",
            "mutators": ["MCMC"],
        },
        "stage_1": {
            "oligo": ["AB"],
            "_entrance": "plddt > 0.0",
            "evaluator": "Eval1",
            "acceptance_gate": "pair_hotspot_support >= 0.14",
            "transition_consistency_gate": {
                "consistency_threshold": 0.8,
                "max_attempts": 3,
            },
        },
    }
    stage_manager = StageManager(stage_args, loss_computer=loss_computer)
    global_config.components.stage_manager = stage_manager

    initial_eval = _scores_at(tmp_path, "A")
    accepted_default = _scores_at(tmp_path, "A")
    gate_seed = _scores_at(tmp_path, "AB")
    gate_attempt = _scores_at(tmp_path, "AB")
    eval_results = iter([accepted_default, gate_seed, gate_attempt])

    monkeypatch.setattr(run_mod, "execute_mutation_step", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        run_mod,
        "perform_evaluation",
        lambda *args, **kwargs: next(eval_results),
    )
    monkeypatch.setattr(
        stage_manager,
        "find_entrance_stage",
        lambda evaluation_result, loss_computer: "stage_1"
        if int(global_config.current_run_state.step) == 1
        else None,
    )
    monkeypatch.setattr(
        stage_manager,
        "evaluate_transition_consistency",
        lambda eval_result: SimpleNamespace(
            gate_active=True,
            score=0.91,
            threshold=0.8,
            passed=True,
            comparisons={},
        ),
    )

    runtime_config = {}
    result = run_mod.run_optimization_loop(
        args=SimpleNamespace(steps=3),
        loss_computer=loss_computer,
        initial_evaluation_result=initial_eval,
        stage_manager=stage_manager,
        runtime_config=runtime_config,
    )

    assert stage_manager.current_stage == "default"
    assert stage_manager.transition_consistency_gate_context is not None
    assert stage_manager.transition_consistency_gate_attempts == 1
    assert "transition_consistency_gate_result" not in runtime_config
    assert "transition_consistency_gate_metadata" not in runtime_config
    assert result is gate_seed
