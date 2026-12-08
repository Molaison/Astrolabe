from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import run as run_module
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.design import coordinator
from astrolabe.design import native_flow
from astrolabe.design.runtime import OutcomeUnknown
from astrolabe.evaluators.scores import Scores
from astrolabe.evaluators.utils import ComplexPoses
from astrolabe.losses.base import LossEngine
from astrolabe.design.stage_manager import StageManager


@pytest.fixture(autouse=True)
def clean_default_coordinator_globals():
    global_config.reset()
    global_config.design_state.segments = {}
    global_config.design_state.protomers = {}
    global_config.design_state.mutable_protomers = {}
    global_config.initializer_state.named_files = {}
    global_config.design_state.segment_manager = SegmentManager()
    global_config.decision_policy.use_metropolis_acceptance = False
    yield
    global_config.reset()


def _shared_segment_state(tmp_path: Path):
    first = Protomer("A", "AC@shared", "p")
    second = Protomer("B", "shared", "p")
    global_config.design_state.protomers.update({"A": first, "B": second})
    global_config.design_state.mutable_protomers["A"] = first
    shared = global_config.design_state.segments["A_1"]
    assert global_config.design_state.segments["shared"] is shared
    assert global_config.design_state.segments["B_1"] is shared

    loss = LossEngine({"loss_terms": {}})
    global_config.components.loss_computer = loss
    global_config.runtime_resources.out_dir = tmp_path
    stages = StageManager(
        {
            "default": {
                "oligo": ["AB"],
                "mutation_num": 1,
                "weighted_score_expression": "plddt",
                "evaluator": "Eval",
                "mutators": ["Mutate"],
            }
        },
        loss_computer=loss,
    )
    global_config.components.stage_manager = stages
    args = SimpleNamespace(
        steps=2,
        seed=17,
        out_dir=tmp_path,
        task_name="default-coordinator-smoke",
        mutator=None,
        logging=None,
        _raw_model_results_dir_auto_managed=False,
    )
    return shared, loss, stages, args


def _scores(tmp_path: Path, name: str, value: float) -> Scores:
    path = tmp_path / f"{name}.cif"
    path.write_text(f"data_{name}\n# synthetic structure\n", encoding="utf-8")
    return Scores(
        names=["AB"],
        plddt={
            "AB": [np.full(4, value, dtype=np.float32)],
        },
        complex_paths={"AB": path},
    )


def test_native_flow_failure_marks_attempt_unknown_and_does_not_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, loss, stages, args = _shared_segment_state(tmp_path)
    initial_scores = _scores(tmp_path, "failure-initial", 0.25)
    decisions = SimpleNamespace(scores={0: 0.25}, last_accepted=0)
    calls = []
    observed = {}

    def initialize(args, loss_computer, initial_result, stage_manager, runtime_config):
        return decisions, initial_result

    def fail_prediction():
        calls.append("prediction")
        raise RuntimeError("synthetic model failure")

    def advance(
        args,
        loss_computer,
        current,
        stage_manager,
        runtime_config,
        decisions_arg,
        step,
    ):
        native_flow.native_call("prediction", fail_prediction)
        raise AssertionError("failed prediction returned")

    monkeypatch.setattr(run_module, "_initialize_optimization_state", initialize)
    monkeypatch.setattr(run_module, "_advance_optimization_state", advance)
    original_coordinator_run = coordinator.run

    def event_spy(system, initial, trial, policy, runtime, *, capacity=1):
        try:
            return original_coordinator_run(
                system,
                initial,
                trial,
                policy,
                runtime,
                capacity=capacity,
            )
        finally:
            observed["attempts"] = runtime.attempts()

    monkeypatch.setattr(native_flow.coordinator, "run", event_spy)
    with pytest.raises(OutcomeUnknown):
        run_module.run_optimization_loop(
            args,
            loss,
            initial_scores,
            stages,
            {},
        )

    assert calls == ["prediction"]
    attempts = observed["attempts"]
    failed = [item for item in attempts if item.key.named_round.startswith("prediction/")]
    assert len(failed) == 1
    assert failed[0].status == "unknown"

    execution = json.loads((tmp_path / "execution.json").read_text(encoding="utf-8"))
    assert execution["state"] == "failed"
    assert execution["advances"] == 0
    assert execution["attempts"] == [
        {
            "component": "prepare",
            "boundary": "",
            "status": "completed",
        },
        {
            "component": "prediction",
            "boundary": "native_prediction",
            "status": "unknown",
        },
    ]
