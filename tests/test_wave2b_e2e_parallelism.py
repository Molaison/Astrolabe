"""End-to-end activation tests for the Wave 2B performance primitives.

These tests deliberately drive the *production* orchestration seams instead of
the helper modules in isolation:

* ``model_execution.NativeModelClient`` multi-slot routing through
  ``GpuEvaluatorPool`` (``ASTROLABE_WORKERS_PER_GPU>1``) plus the shallow
  ``evaluator.queue_wait`` / ``evaluator.infer`` spans.
* ``native_flow.advance_optimization`` same-parent proposal buffering with a
  genuinely slow producer, FIFO consumption, and invalidation on ACCEPT.
* A single unified run that records ``controller.step``, ``mutator.propose``,
  ``mutator.wait``, ``evaluator.queue_wait``, ``evaluator.infer`` and
  ``loss.total`` in one ``StageRecorder``.
* The run-exit ``flush_default_writer`` barrier, including synchronous
  propagation of a real background archival write failure.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest

import run as run_module
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.design import native_flow
from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.contract import CoreExecution, CoreInputField, EvaluatorContract
from astrolabe.evaluators.scores import Scores
from astrolabe.losses.base import LossEngine
from astrolabe.runtime.model_execution import NativeModelClient
from astrolabe.profiling import StageRecorder, format_stage_summary_table
from astrolabe.design.stage_manager import StageManager


_FAKE_ADAPTER = '''
import os
import threading
import time

from astrolabe.runtime.model_execution import EvaluatorStages, kernel_handler

# One inference at a time per owner process: the wall-clock speedup under test
# must come from separate pooled owner slots, not in-process threads.
_INFER_LOCK = threading.Lock()


def _make(settings):
    sleep_s = float(settings.get("sleep", 0.0))

    def loader(raw_settings):
        sleep = float(raw_settings.get("sleep", sleep_s))

        def prepare(payload):
            return payload

        def execute(payload):
            with _INFER_LOCK:
                time.sleep(sleep)
                return {
                    "token": payload.get("token"),
                    "value": payload.get("value"),
                    "pid": os.getpid(),
                }

        stages = EvaluatorStages(
            prepare=prepare,
            execute=execute,
            resource="cpu",
            prepare_resource="cpu",
            finalize_resource="cpu",
            request_local_rng=True,
        )
        metadata = {
            "backend": "wave2b-fake",
            "device": "cpu",
            "residency": "resident_model",
            "weights_loaded": True,
        }
        return stages, metadata

    return kernel_handler(settings, loader, torch_device="cpu")
'''


def _write_fake_adapter(tmp_path: Path) -> dict[str, str]:
    (tmp_path / "wave2b_fake_adapter.py").write_text(_FAKE_ADAPTER, encoding="utf-8")
    pythonpath = str(tmp_path) + os.pathsep + os.environ.get("PYTHONPATH", "")
    return {
        "PYTHONPATH": pythonpath,
        "CUDA_VISIBLE_DEVICES": "",
        "ASTROLABE_RESOURCE_SOCKET": "",
    }


def _make_client(tmp_path: Path, *, workers_per_gpu, sleep=0.0, max_pending=1):
    env = _write_fake_adapter(tmp_path)
    return NativeModelClient(
        "wave2b-fake",
        "wave2b_fake_adapter:_make",
        {"sleep": float(sleep)},
        env=env,
        startup_timeout=60,
        shutdown_timeout=30,
        max_pending=max_pending,
        poolable=False,
        workers_per_gpu=workers_per_gpu,
    )


def test_multi_slot_pool_real_concurrency_and_default_preserved(tmp_path, monkeypatch):
    """workers_per_gpu=2 overlaps independent owner slots on the same GPU."""
    monkeypatch.delenv("ASTROLABE_WORKERS_PER_GPU", raising=False)
    per_request_s = 0.080
    requests = [{"token": index, "value": f"v{index}"} for index in range(4)]

    def run_batch(workers):
        client = _make_client(
            tmp_path / f"workers-{workers}",
            workers_per_gpu=workers,
            sleep=per_request_s,
        )
        started = time.monotonic()
        try:
            with ThreadPoolExecutor(max_workers=len(requests)) as pool:
                results = list(pool.map(client.request, requests))
            elapsed = time.monotonic() - started
            telemetry = client.pool_telemetry()
            receipts = client.request_receipts
        finally:
            client.shutdown()
        return results, elapsed, telemetry, receipts

    (tmp_path / "workers-1").mkdir()
    (tmp_path / "workers-2").mkdir()
    results1, elapsed1, telemetry1, receipts1 = run_batch(1)
    results2, elapsed2, telemetry2, _ = run_batch(2)

    # Exact request/response association: no cross-request state corruption.
    assert [row["token"] for row in results1] == list(range(len(requests)))
    assert [row["token"] for row in results2] == list(range(len(requests)))
    assert [row["value"] for row in results2] == [f"v{i}" for i in range(len(requests))]
    # Two slots are two real owner processes, not one shared process.
    assert len({row["pid"] for row in results2}) == 2
    assert len({row["pid"] for row in results1}) == 1

    # Default single-slot behavior is unchanged (no pool facade, real queue).
    assert telemetry1 is None
    assert receipts1
    assert elapsed2 < elapsed1 * 0.72, (
        f"expected real multi-slot speedup, got {elapsed1:.3f}s -> {elapsed2:.3f}s"
    )

    assert telemetry2 is not None
    assert telemetry2["workers_per_gpu"] == 2
    assert telemetry2["peak_active_workers"] == 2
    assert telemetry2["completed_requests"] == len(requests)
    assert telemetry2["failed_requests"] == 0
    assert telemetry2["max_queue_wait_ms"] >= 40.0


def test_workers_per_gpu_env_opt_in(tmp_path, monkeypatch):
    monkeypatch.setenv("ASTROLABE_WORKERS_PER_GPU", "2")
    (tmp_path / "env").mkdir()
    client = _make_client(tmp_path / "env", workers_per_gpu=None)
    try:
        assert client._pool is not None
        assert client.workers_per_gpu == 2
    finally:
        client.shutdown()


# ---------------------------------------------------------------------------
# Native-flow proposal-buffer / profiling harness
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ScriptedStep:
    sequence: str
    weighted: float
    early_stop: bool = False
    soft_accepted: bool = False
    gate_passed: bool = True


_SCRIPT = {
    1: _ScriptedStep("GAAA", 1.4),
    2: _ScriptedStep("CAAA", 1.3),
    3: _ScriptedStep("GGAA", 1.4),
    4: _ScriptedStep("GAGA", 1.3, soft_accepted=True),
    5: _ScriptedStep("GAAA", 1.5, gate_passed=False),
    6: _ScriptedStep("GAGG", 1.2, early_stop=True, soft_accepted=True),
}


def _scores(tmp_path: Path, step: int, scripted: _ScriptedStep) -> Scores:
    path = tmp_path / f"step_{step:02d}.cif"
    path.write_text(
        f"data_step_{step}\n# sequence={scripted.sequence} synthetic CPU fixture\n",
        encoding="utf-8",
    )
    scores = Scores(
        names=["A"],
        plddt={"A": [np.asarray([1.0], dtype=np.float32)]},
        complex_paths={"A": path},
    )
    scores.weighted = float(scripted.weighted)
    scores.early_stop = bool(scripted.early_stop)
    scores.soft_accepted = bool(scripted.soft_accepted)
    scores.gate_passed = bool(scripted.gate_passed)
    scores.sequence = scripted.sequence
    return scores


class _ScriptedLoss(LossEngine):
    """Decision loss; emits the framework ``loss.total`` stage for the run."""

    def __init__(self) -> None:
        super().__init__(
            {"loss_terms": {}},
            runtime_context=global_config.build_runtime_context(),
            validate_config=False,
        )

    def compute_loss(self, eval_result, runtime_config):
        from astrolabe.profiling.stages import stage_span

        step = int(runtime_config.get("step", 0) or 0)
        with stage_span("loss", "total", step=step, alias="scripted"):
            detail = {
                "weighted": float(eval_result.weighted),
                "early_stop": 1.0 if eval_result.early_stop else 0.0,
                "soft_accepted": 1.0 if eval_result.soft_accepted else 0.0,
                "gate_passed": 1.0 if eval_result.gate_passed else 0.0,
            }
        return detail["weighted"], detail

    def is_early_stopping(self, scores_detail):
        return bool(scores_detail.get("early_stop"))

    def is_soft_accepted(self, scores_detail):
        return bool(scores_detail.get("soft_accepted"))

    def passes_acceptance_gate(self, scores_detail):
        return bool(scores_detail.get("gate_passed", 1.0))


class _SequenceEvaluator(Evaluator):
    alias = "Wave2BEvaluator"
    core_contract = EvaluatorContract(
        conditions=frozenset(),
        execution=CoreExecution.CONTROL,
        inputs=frozenset({CoreInputField.PROTEIN}),
    )

    def __init__(self, tmp_path: Path, *, evaluator_sleep_s=0.0, client=None):
        self._tmp_path = tmp_path
        self._evaluator_sleep_s = float(evaluator_sleep_s)
        self._client = client
        self.observed_inputs: list[tuple[int, str]] = []

    def evaluate(self, inputs, runtime_config):
        step = int(runtime_config["step"])
        expected = _SCRIPT[step]
        sequence = inputs["A"].chains[0].sequence
        assert sequence == expected.sequence
        assert global_config.design_state.protomers["A"].mutated_sequence == expected.sequence
        self.observed_inputs.append((step, sequence))
        if self._client is not None:
            self._client.request(
                {"token": step, "value": sequence, "rng_seed": step},
            )
        if self._evaluator_sleep_s:
            time.sleep(self._evaluator_sleep_s)
        return _scores(self._tmp_path, step, expected)


class _StagedMutator:
    """Parity-style ordinary mutator: stages exactly the scripted K=1 change."""

    name = "Wave2BMutator"
    alias = "Wave2BMutator"
    see_previous_mutations = None

    def __init__(self) -> None:
        self.mutation_weight = 1.0
        self.last_mutation_telemetry = {"metrics": {}}
        self.observed_pending: list[tuple[int, str]] = []

    def mutate(self, mutable_protomers, evaluation_result, runtime_config):
        step = int(runtime_config["step"])
        expected = _SCRIPT[step]
        protomer = mutable_protomers["A"]
        segment = global_config.design_state.segments[protomer.components[0]]
        before = protomer.mutated_sequence
        differences = [
            (index, current, target)
            for index, (current, target) in enumerate(zip(before, expected.sequence, strict=True))
            if current != target
        ]
        assert len(differences) == 1
        if segment.mutations:
            raise AssertionError("mutation step started with residual pending mutations")
        index, current, target = differences[0]
        segment.add_mutations((index, current, target, 0.0, 0.0))
        self.observed_pending.append((step, protomer.mutated_sequence))


class _ForbiddenMutator:
    """Fails if buffering is bypassed; the buffer must own ordinary proposals."""

    name = "Wave2BMutator"
    alias = "Wave2BMutator"
    see_previous_mutations = None

    def __init__(self) -> None:
        self.mutation_weight = 1.0
        self.last_mutation_telemetry = {"metrics": {}}

    def mutate(self, mutable_protomers, evaluation_result, runtime_config):
        raise AssertionError(
            "ordinary mutator ran while the same-parent proposal buffer was active"
        )


def _stage_manager(loss, evaluator, mutator) -> StageManager:
    stages = OmegaConf.create(
        {
            "default": {
                "oligo": ["A"],
                "mutation_num": 1,
                "weighted_score_expression": "weighted",
                "early_stopping": "early_stop > 0.0",
                "acceptance_threshold": "soft_accepted > 0.0",
                "acceptance_gate": "gate_passed > 0.0",
                "evaluator": "Wave2BEvaluator",
                "mutators": ["Wave2BMutator"],
            }
        }
    )
    manager = StageManager(
        stages,
        loss_computer=loss,
        runtime_context=global_config.build_runtime_context(),
    )
    global_config.components.stage_manager = manager
    global_config.components.mutators = {"Wave2BMutator": mutator}
    global_config.components.evaluators = {"Wave2BEvaluator": evaluator}
    return manager


def _prepare_design_state(tmp_path: Path) -> None:
    global_config.design_state.segment_manager = SegmentManager()
    protomer = Protomer("A", "AAAA", "p")
    global_config.design_state.protomers["A"] = protomer
    global_config.design_state.mutable_protomers["A"] = protomer
    global_config.runtime_resources.out_dir = tmp_path
    global_config.decision_policy.initial_temperature = 1.0
    global_config.decision_policy.use_metropolis_acceptance = False


def _run_flow(tmp_path: Path, *, steps: int, evaluator: Evaluator, mutator=None):
    loss = _ScriptedLoss()
    global_config.components.loss_computer = loss
    manager = _stage_manager(loss, evaluator, mutator or _StagedMutator())
    initial = _scores(tmp_path, 0, _ScriptedStep("AAAA", 1.0))
    args = SimpleNamespace(
        steps=steps,
        seed=23,
        out_dir=tmp_path,
        task_name="wave2b-e2e",
        post_eval_hooks=None,
        enable_pyrosetta=False,
        skip_complex_poses=True,
        per_residue_scores=None,
        evaluator=None,
    )
    result = run_module.run_optimization_loop(
        args, loss, initial, manager, {"mutator_stack_pre_update": True},
    )
    return result


class _ScriptedProposalProducer:
    """Pure, slow producer over the parity script keyed by accepted parent."""

    def __init__(self, sleep_s: float = 0.030):
        self.sleep_s = float(sleep_s)
        self._lock = threading.Lock()
        self._by_parent: dict[tuple, tuple[list[str], int]] = {}
        self.call_count = 0

    @staticmethod
    def _script_for(parent_key) -> list[str]:
        accepted = int(parent_key[0])
        if accepted == 0:
            return ["GAAA"]
        if accepted == 1:
            return ["CAAA", "GGAA", "GAGA"]
        if accepted == 4:
            return ["GAAA", "GAGG"]
        return ["AAAA"]

    def __call__(self, parent_key, seed):
        with self._lock:
            values, index = self._by_parent.get(parent_key, (self._script_for(parent_key), 0))
            self._by_parent[parent_key] = (values, index + 1)
            self.call_count += 1
        time.sleep(self.sleep_s)
        if index < len(values):
            return values[index]
        return f"PAD{index}"


def _apply_scripted_proposal(sequence, runtime_config):
    """Stage one buffered proposal exactly like the ordinary mutator path."""
    protomer = global_config.design_state.protomers["A"]
    segment = global_config.design_state.segments[protomer.components[0]]
    before = protomer.mutated_sequence
    differences = [
        (index, current, target)
        for index, (current, target) in enumerate(zip(before, sequence, strict=True))
        if current != target
    ]
    if len(differences) != 1:
        raise AssertionError(f"buffered proposal must change exactly one residue: {differences}")
    index, current, target = differences[0]
    segment.add_mutations((index, current, target, 0.0, 0.0))
    return None


@pytest.fixture(autouse=True)
def _clean_global_config():
    global_config.reset()
    native_flow.shutdown_proposal_buffer()
    yield
    native_flow.shutdown_proposal_buffer()
    global_config.reset()


def test_same_parent_buffer_anti_starvation_and_accept_invalidation(tmp_path, monkeypatch):
    monkeypatch.setenv("ASTROLABE_PROPOSAL_BUFFER_SIZE", "8")
    _prepare_design_state(tmp_path)
    captured: dict[str, dict] = {}
    original_shutdown = native_flow.shutdown_proposal_buffer

    def capturing_shutdown():
        snapshot = native_flow.proposal_buffer_telemetry()
        if snapshot is not None:
            captured.setdefault("telemetry", snapshot)
        original_shutdown()

    monkeypatch.setattr(native_flow, "shutdown_proposal_buffer", capturing_shutdown)
    producer = _ScriptedProposalProducer(sleep_s=0.020)
    native_flow.configure_proposal_buffer(
        producer,
        _apply_scripted_proposal,
        batch_size=4,
        max_buffer_size=8,
        base_seed=11,
    )
    evaluator = _SequenceEvaluator(tmp_path, evaluator_sleep_s=0.050)
    _run_flow(
        tmp_path, steps=7, evaluator=evaluator, mutator=_ForbiddenMutator(),
    )

    # K=1 scientific order is unchanged.
    assert evaluator.observed_inputs == [
        (step, _SCRIPT[step].sequence) for step in range(1, 7)
    ]
    decisions = global_config.components.decisions
    assert decisions.accepted_steps == [0, 1, 4, 6]
    assert decisions.sequences[1] == {"pA": "GAAA"}

    telemetry = captured.get("telemetry")
    assert telemetry is not None, "run exit must publish buffer telemetry"
    assert telemetry["buffer_hits"] >= 2
    assert telemetry["buffer_misses"] >= 1
    assert telemetry["proposals_wasted_on_accept"] >= 1
    # A 20 ms producer overlapped with 50 ms evaluation keeps the consumer
    # waiting well under the serial 6 x 20 ms producer cost.
    assert telemetry["starvation_wait_ms"] < 100.0, telemetry
    assert producer.call_count >= 6


def test_unified_stage_profiling_single_run(tmp_path, monkeypatch):
    """One real run records every shallow stage and formats a summary table."""
    monkeypatch.setenv("ASTROLABE_PROPOSAL_BUFFER_SIZE", "8")
    _prepare_design_state(tmp_path)
    producer = _ScriptedProposalProducer(sleep_s=0.020)
    native_flow.configure_proposal_buffer(
        producer,
        _apply_scripted_proposal,
        batch_size=4,
        max_buffer_size=8,
        base_seed=13,
    )
    (tmp_path / "slot").mkdir()
    client = _make_client(tmp_path / "slot", workers_per_gpu=1, sleep=0.010)
    evaluator = _SequenceEvaluator(tmp_path, client=client)
    recorder = StageRecorder(output_dir=tmp_path)
    try:
        with recorder:
            _run_flow(
                tmp_path, steps=7, evaluator=evaluator, mutator=_ForbiddenMutator(),
            )
    finally:
        client.shutdown()
        native_flow.shutdown_proposal_buffer()

    summary = recorder.summary()
    stages = summary["stages"]
    for required in (
        "controller.step",
        "mutator.propose",
        "mutator.wait",
        "evaluator.queue_wait",
        "evaluator.infer",
        "loss.total",
    ):
        assert required in stages, f"missing recorded stage {required}: {sorted(stages)}"
        assert stages[required]["count"] >= 1
    table = format_stage_summary_table(summary)
    assert "controller.step" in table
    assert "pct_of_total" in table
    assert sum(entry["pct_of_total"] for entry in stages.values()) == pytest.approx(100.0, abs=5e-2)


def test_run_exit_flush_barrier_invoked_and_propagates_background_error(tmp_path, monkeypatch):
    _prepare_design_state(tmp_path)
    calls: list[int] = []

    def recording_flush():
        calls.append(1)

    monkeypatch.setattr(native_flow, "flush_default_writer", recording_flush)
    evaluator = _SequenceEvaluator(tmp_path)
    _run_flow(tmp_path, steps=1, evaluator=evaluator)
    assert calls, "run completion must flush the default async writer"
    assert len(calls) >= 2, "checkpoint and run-exit barriers must both flush"

    marker = RuntimeError("background archival write failed")

    def failing_flush():
        calls.append(1)
        raise marker

    monkeypatch.setattr(native_flow, "flush_default_writer", failing_flush)
    global_config.reset()
    (tmp_path / "failing").mkdir(exist_ok=True)
    _prepare_design_state(tmp_path / "failing")
    failing_evaluator = _SequenceEvaluator(tmp_path / "failing")
    with pytest.raises(RuntimeError, match="background archival write failed"):
        _run_flow(tmp_path / "failing", steps=1, evaluator=failing_evaluator)
    # The completion marker is written only after the flush barrier succeeds.
    execution = json.loads(
        (tmp_path / "failing" / "execution.json").read_text(encoding="utf-8")
    )
    assert execution["state"] == "failed"


def test_run_exit_flush_surfaces_real_async_writer_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("ASTROLABE_ASYNC_IO", "1")
    from astrolabe.evaluators.async_io import (
        get_default_writer, reset_default_writer,
    )

    reset_default_writer()
    writer = get_default_writer()

    def _boom():
        raise RuntimeError("real async artifact write failed")

    writer.submit(_boom, path=tmp_path / "background-artifact.bin")
    _prepare_design_state(tmp_path)
    evaluator = _SequenceEvaluator(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="real async artifact write failed"):
            _run_flow(tmp_path, steps=1, evaluator=evaluator)
    finally:
        # The run's synchronous flush already popped the captured error.
        reset_default_writer()


# ---------------------------------------------------------------------------
# Review 1 regression coverage: proposal-input identity and exit barriers
# ---------------------------------------------------------------------------


def _proposal_stage(**overrides):
    base = {
        "transition_consistency_gate_context": None,
        "current_transition_input_scores": None,
        "stage_state": SimpleNamespace(
            evaluator_alias="EvalA", execution_stage_name="default", mutation_num=1,
        ),
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _bound_scores(request_id: str = "r1"):
    return SimpleNamespace(loss_input_binding={
        "candidate_id": "c1", "system_id": "s1", "request_id": request_id,
    })


def test_proposal_parent_key_tracks_full_effective_input_identity():
    scores = _bound_scores()
    base_stage = _proposal_stage()
    base_key = native_flow._proposal_parent_key(
        0, "default", native_flow._proposal_input_state(base_stage, scores),
    )
    assert base_key[0] == 0
    assert base_key[6] == ("c1", "s1", "r1")

    evaluator_key = native_flow._proposal_parent_key(
        0, "default",
        native_flow._proposal_input_state(
            _proposal_stage(stage_state=SimpleNamespace(
                evaluator_alias="EvalB", execution_stage_name="default", mutation_num=1,
            )),
            scores,
        ),
    )
    mutation_key = native_flow._proposal_parent_key(
        0, "default",
        native_flow._proposal_input_state(
            _proposal_stage(stage_state=SimpleNamespace(
                evaluator_alias="EvalA", execution_stage_name="default", mutation_num=2,
            )),
            scores,
        ),
    )
    gate_key = native_flow._proposal_parent_key(
        0, "default",
        native_flow._proposal_input_state(
            _proposal_stage(
                transition_consistency_gate_context=object(),
                current_transition_input_scores=scores,
            ),
            scores,
        ),
    )
    assert gate_key[2] is True
    fallback_key = native_flow._proposal_parent_key(
        0, "default",
        native_flow._proposal_input_state(
            _proposal_stage(transition_consistency_gate_context=object()),
            scores,
        ),
    )
    assert fallback_key[3] is True
    evidence_key = native_flow._proposal_parent_key(
        0, "default",
        native_flow._proposal_input_state(base_stage, _bound_scores("r2")),
    )

    keys = {base_key, evaluator_key, mutation_key, gate_key, fallback_key, evidence_key}
    assert len(keys) == 6


class _RecordingBuffer:
    def __init__(self) -> None:
        self.reasons: list[str] = []
        self.closed = False

    def invalidate(self, reason: str = "parent_changed") -> int:
        self.reasons.append(reason)
        return 0

    def close(self, *, wait: bool = True) -> None:
        self.closed = True


def test_proposal_input_invalidation_on_gate_fallback_and_evidence_change():
    state = native_flow._ProposalBufferState(_RecordingBuffer(), lambda p, c: None)

    def step(**kwargs):
        native_flow._invalidate_proposal_input_if_changed(state, **kwargs)
        return list(state.buffer.reasons)

    assert step(gate_active=False, fallback=False, evidence_identity=("c", "s", "r1")) == []
    assert step(gate_active=False, fallback=False, evidence_identity=("c", "s", "r1")) == []
    assert step(gate_active=True, fallback=False, evidence_identity=("c", "s", "r1")) == [
        "proposal_input_changed"
    ]
    assert step(gate_active=True, fallback=True, evidence_identity=("c", "s", "r1")) == [
        "proposal_input_changed",
    ] * 2
    assert step(gate_active=False, fallback=False, evidence_identity=("c", "s", "r1")) == [
        "proposal_input_changed",
    ] * 3
    assert step(gate_active=False, fallback=False, evidence_identity=("c", "s", "r2")) == [
        "proposal_input_changed",
    ] * 4


def test_proposal_buffer_registry_is_reference_counted():
    native_flow.configure_proposal_buffer(
        lambda parent_key, seed: "proposal",
        lambda proposal, config: None,
        batch_size=1,
        base_seed=3,
    )
    state = native_flow._capture_proposal_buffer()
    assert state is not None

    native_flow.shutdown_proposal_buffer()
    # A live trajectory still owns the buffer, so the registry release must not
    # close it underneath that trajectory.
    assert state.closed is False

    native_flow._release_proposal_buffer(state)
    assert state.closed is True


def test_exit_flush_barrier_preserves_primary_exception(monkeypatch):
    marker = KeyboardInterrupt("primary")

    def failing_flush():
        raise RuntimeError("flush failed")

    monkeypatch.setattr(native_flow, "flush_default_writer", failing_flush)
    try:
        try:
            raise marker
        finally:
            native_flow._flush_exit_barrier()
    except KeyboardInterrupt as error:
        assert error is marker
    else:  # pragma: no cover - failure path
        pytest.fail("flush failure masked the primary exception")
    assert any("flush failed" in note for note in getattr(marker, "__notes__", ()))


def test_exit_flush_barrier_raises_without_primary_exception(monkeypatch):
    def failing_flush():
        raise RuntimeError("flush failed")

    monkeypatch.setattr(native_flow, "flush_default_writer", failing_flush)
    with pytest.raises(RuntimeError, match="flush failed"):
        native_flow._flush_exit_barrier()
