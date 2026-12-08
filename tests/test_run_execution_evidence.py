from __future__ import annotations

import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest

import run
from astrolabe.core import global_config
from astrolabe.core.folding_input import Input, ProteinChain
from astrolabe.evaluators.evidence import attach_evaluation_records, observe_evaluation_inputs
from astrolabe.evaluators.contract import CoreEvaluation
from astrolabe.evaluators.scores import Scores
from astrolabe.runtime.execution_audit import EvaluationJournal, write_execution_audit


@pytest.fixture(autouse=True)
def reset_state():
    global_config.reset()
    yield
    global_config.reset()


def _input(name="A"):
    return Input(name=name, chains=[ProteinChain(id="A", sequence="AAA", ptms=[])], rng_seeds=[17])


def _scores(name="A"):
    return Scores(names=[name], plddt={name: [0.75]}, complex_paths={name: Path(f"{name}.pdb")})


def _journal(tmp_path):
    journal = EvaluationJournal(str(tmp_path))
    global_config.components.evaluation_journal = journal
    global_config.components.stage_manager = SimpleNamespace(
        current_stage="source", transition_consistency_gate_context=SimpleNamespace(target_stage="target")
    )
    return journal


def test_dispatch_preserves_caller_inputs_rng_and_requested_stage(tmp_path):
    journal = _journal(tmp_path)
    inputs = {"A": _input()}
    calls = []

    class Backend:
        alias = "ObservedBackend"

        def evaluate_core(self, request):
            return CoreEvaluation(
                request.request_id, self.evaluate(request.inputs, request.runtime_config), (), ()
            )

        def evaluate(self, outgoing, runtime):
            calls.append(outgoing)
            outgoing["A"].rng_seeds.append(99)
            outgoing["A"].chains[0].ptms.append(("MOD", 1))
            return _scores()

    random.seed(53)
    np.random.seed(53)
    py_state, np_state = random.getstate(), np.random.get_state()
    result = run._evaluate_with_observability(
        Backend(), inputs, {}, step=1, oligo_names=["A"], detail="test"
    )
    assert len(calls) == 1
    assert inputs["A"].rng_seeds == [17]
    assert inputs["A"].chains[0].ptms == []
    assert random.getstate() == py_state
    assert np.random.get_state()[0] == np_state[0]
    assert np.array_equal(np.random.get_state()[1], np_state[1])
    assert np.random.get_state()[2:] == np_state[2:]
    record = result.evaluation_records[0]
    assert record.input.rng_seeds == (17,)
    assert record.committed_stage == "source"
    assert record.execution_stage == "target"
    assert record.sample_identity is None
    assert journal.invocations[0].status == "completed"
    assert result.plddt == {"A": [0.75]}






def test_audit_write_failure_does_not_replace_old_evidence_or_raise(tmp_path, monkeypatch):
    path = tmp_path / "execution_audit.json"
    path.write_text("old")

    def fail_dump(*args, **kwargs):
        args[1].write("partial")
        raise OSError("disk error")

    monkeypatch.setattr("astrolabe.runtime.execution_audit.json.dump", fail_dump)
    assert write_execution_audit(tmp_path, status="completed") is None
    assert path.read_text() == "old"
    assert not list(tmp_path.glob(".*.tmp"))




@pytest.mark.parametrize("phase", ["observe_evaluation_inputs", "attach_evaluation_records"])
def test_observer_failure_never_changes_completed_backend_result(tmp_path, monkeypatch, phase):
    journal = _journal(tmp_path)
    result = _scores()
    calls = []

    class Backend:
        def evaluate_core(self, request):
            return CoreEvaluation(
                request.request_id, self.evaluate(request.inputs, request.runtime_config), (), ()
            )

        def evaluate(self, outgoing, runtime):
            calls.append("called")
            return result

    def fail(*args, **kwargs):
        raise ValueError("injected metadata failure")

    monkeypatch.setattr(run, phase, fail)
    observed = run._evaluate_with_observability(
        Backend(), {"A": _input()}, {}, step=1, oligo_names=["A"], detail="review")
    assert observed is result
    assert calls == ["called"]
    assert journal.observation_errors[0]["error_type"] == "ValueError"
    if phase == "attach_evaluation_records":
        assert journal.invocations[0].status == "completed"
        assert journal.invocations[0].observation_errors
    else:
        assert journal.invocations == []


def test_cached_origin_is_explicit_and_never_relabelled_a_fresh_prediction(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEBUG", "1")
    (tmp_path / "A.pdb").write_text("retained structure bytes")
    monkeypatch.setattr(run, "_apply_post_eval_hooks", lambda args, result, **kwargs: result)
    monkeypatch.setattr(run, "_finalize_evaluation_result", lambda args, result, loss: result)
    calls = []

    class Backend:
        alias = "backend"
        def debug_cache_identity(self):
            return {"fixture": "stateless/v1"}

        def evaluate_core(self, request):
            return CoreEvaluation(
                request.request_id, self.evaluate(request.inputs, request.runtime_config), (), ()
            )

        def evaluate(self, outgoing, runtime):
            calls.append("predicted")
            return _scores()

    first_journal = _journal(tmp_path / "first")
    first = run.load_or_evaluate_initial(None, Backend(), {"A": _input()}, {}, "cache_case")
    origin = first.evaluation_records[0].invocation_id
    global_config.reset()
    second_journal = _journal(tmp_path / "second")
    second = run.load_or_evaluate_initial(None, Backend(), {"A": _input()}, {}, "cache_case")
    assert calls == ["predicted"]
    assert second.evaluation_records[0].invocation_id == origin
    assert second_journal.invocations == []
    assert second_journal.cache_reuses == [{
        "kind": "debug_initial_evaluation_cache", "step": 0,
        "artifact": str(tmp_path / "cache_case_initial_debug.cache"),
        "backend_alias": "backend", "origin_invocation_ids": [origin],
        "executed_backend": False,
    }]
