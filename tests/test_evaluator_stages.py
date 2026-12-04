"""Stage ownership with a real broker and synthetic device completions."""
from concurrent.futures import Future, ThreadPoolExecutor
import copy
import threading
import uuid

import pytest

import astrolabe.model_execution as execution
from astrolabe.inference_pipeline import Pending
from astrolabe.runtime import AdmissionError, AdmissionTimeout, ResourceBroker, ResourceClient, admission


@pytest.fixture
def broker(tmp_path, monkeypatch):
    monkeypatch.setattr(admission, "_gpu_lock_directory", lambda: tmp_path)
    for name in ("CUDA_VISIBLE_DEVICES", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS",
                 "ASTROLABE_RESOURCE_SOCKET"):
        monkeypatch.delenv(name, raising=False)
    device = "GPU-stage-test-" + uuid.uuid4().hex
    row = dict(index=0, uuid=device, total_bytes=1000, free_bytes=1000,
               utilization=0, processes=[])
    owner = ResourceBroker(
        dict(devices=[dict(uuid=device, index=0, vram_bytes=800)],
             socket_dir=str(tmp_path), cpu_slots=2, ram_bytes=1000,
             output_bytes=1000, max_pending_bytes=10000,
             sample_interval=.02, sample_max_age=2, shutdown_timeout=2,
             max_concurrency=1),
        lambda: [copy.deepcopy(row)],
    ).start()
    client = ResourceClient(owner.socket_path)
    yield owner, client
    for model_id in list(owner._models):
        client.unregister_model(model_id)
    owner.close()


def records(owner):
    with owner._cv:
        return list(owner._leases.values())


def test_capacity_cannot_be_borrowed_by_another_identity_or_released_early(broker):
    owner, client = broker
    memory = client.lease(backend="b", identity="i", scratch_bytes=200,
                          capacity_only=True).__enter__()
    with pytest.raises(AdmissionError, match="another request"):
        with client.lease(backend="b", identity="other",
                          reservation_token=memory.token, timeout=.1):
            pass
    operation = client.lease(backend="b", identity="i",
                              reservation_token=memory.token,
                              evaluator_inference=True).__enter__()
    try:
        with pytest.raises(AdmissionTimeout):
            with client.lease(backend="b", identity="i", phase="finalize",
                              reservation_token=memory.token, timeout=.05):
                pass
        with pytest.raises(AdmissionError, match="lease retained"):
            memory.finish()
        assert any(r["capacity_only"] for r in records(owner))
    finally:
        operation.finish()
        memory.finish()
    assert client.snapshot()["active"] == 0


def test_pending_failure_keeps_unknown_device_fenced(broker):
    owner, client = broker
    completion = Future()
    completion.set_exception(RuntimeError("device outcome unknown"))
    finalized = []
    handler = execution.kernel_handler({}, lambda _: (
        execution.EvaluatorStages(lambda x: x, lambda x: Pending(x, completion),
                                  lambda x: finalized.append(x)), {}),
        lifecycle=dict(backend="failure-stage", device="cuda:0",
                       resident_bytes=100, scratch_bytes=200))
    result = handler(dict(operation="infer", payload=1,
                          random_state=execution.capture_random_state()))
    assert not result["ok"] and not finalized
    assert result["runtime"]["lifecycle"]["state"] == "quarantined"
    assert any(r.get("evaluator_inference") for r in records(owner))
    assert any(r.get("capacity_only") for r in records(owner))
    with pytest.raises(RuntimeError, match="quarantined"):
        handler(dict(operation="infer", payload=2,
                     random_state=execution.capture_random_state()))
    # This test's synthetic Future has no actual device work. Explicitly finish
    # only for test cleanup; real unknown device work requires owner exit.
    for record in sorted(records(owner), key=lambda r: r["capacity_only"]):
        client._rpc(dict(op="finish", token=record["token"]))


@pytest.mark.parametrize("limit", [1, 3])
def test_infer_gate_fifo_prevents_barging_past_slow_head(monkeypatch, limit):
    from astrolabe.runtime.evaluation import EvaluatorInferController

    controller = EvaluatorInferController(dict(max_concurrency=3))
    slow_head = threading.Event()
    resume_head = threading.Event()
    older_ident = []
    names = ["older"] + [f"later{i}" for i in range(max(1, limit - 1))]
    entered = {name: threading.Event() for name in names}
    release = {name: threading.Event() for name in names}
    original_wait = controller._cv.wait

    def delayed_wait(timeout=None):
        result = original_wait(timeout)
        if older_ident == [threading.get_ident()] and not slow_head.is_set():
            # Model an awakened head that is slow to reacquire the gate lock.
            controller._cv.release()
            try:
                slow_head.set()
                assert resume_head.wait(5)
            finally:
                controller._cv.acquire()
        return result

    monkeypatch.setattr(controller._cv, "wait", delayed_wait)

    def request(name):
        if name == "older":
            older_ident.append(threading.get_ident())
        with controller.inference_slot():
            entered[name].set()
            with controller._cv:
                controller._cv.notify_all()
            assert release[name].wait(5)

    with ThreadPoolExecutor(len(names)) as pool:
        try:
            with controller.inference_slot():
                older = pool.submit(request, "older")
                with controller._cv:
                    assert controller._cv.wait_for(lambda: controller.ready == 1, timeout=5)
            assert slow_head.wait(5)
            with controller._cv:
                controller.limit = limit
                controller._cv.notify_all()
            later = [pool.submit(request, name) for name in names[1:]]
            with controller._cv:
                assert controller._cv.wait_for(
                    lambda: controller.ready == len(names)
                    or any(entered[name].is_set() for name in names[1:]), timeout=5)
                assert not any(event.is_set() for event in entered.values()), "later arrival barged"
                assert (controller.ready, controller.active, controller.completed) == (len(names), 0, 1)
            resume_head.set()
            assert entered["older"].wait(5)
            if limit == 1:
                assert not entered[names[1]].is_set()
                release["older"].set()
            for name in names[1:]:
                assert entered[name].wait(5), "free capacity was not filled"
            if limit > 1:
                assert (controller.ready, controller.active, controller.completed) == (0, limit, 1)
            for event in release.values():
                event.set()
            for future in [older, *later]:
                future.result(5)
            assert (controller.ready, controller.active, controller.completed) == (0, 0, len(names) + 1)
            assert not controller._inference_waiters
            controller.control(enabled=True, reset=True)
            assert controller.limit == 1 and controller.completed == 0
            with controller.inference_slot():
                pass
            assert controller.completed == 1
        finally:
            resume_head.set()
            for event in release.values():
                event.set()
            controller.close()


@pytest.mark.parametrize("stop", ["close", "quarantine"])
def test_infer_gate_fifo_stop_releases_waiters_but_retains_active(stop):
    from astrolabe.runtime.evaluation import EvaluatorInferController

    controller = EvaluatorInferController({})

    def waiter():
        with controller.inference_slot():
            pytest.fail("stopped waiter entered inference")

    with ThreadPoolExecutor(2) as pool:
        try:
            with pytest.raises(ValueError, match="active failure"):
                with controller.inference_slot():
                    waiting = [pool.submit(waiter) for _ in range(2)]
                    with controller._cv:
                        assert controller._cv.wait_for(lambda: controller.ready == 2, timeout=5)
                    with pytest.raises(RuntimeError, match="drained"):
                        controller.control(enabled=True, reset=True)
                    getattr(controller, stop)()
                    for future in waiting:
                        with pytest.raises(RuntimeError, match="quarantined or stopping"):
                            future.result(5)
                    assert (controller.ready, controller.active, controller.completed) == (0, 1, 0)
                    assert not controller._inference_waiters
                    with pytest.raises(RuntimeError, match="quarantined or stopping"):
                        with controller.inference_slot():
                            pytest.fail("stopped owner accepted a new arrival")
                    assert not controller._inference_waiters and controller.ready == 0
                    raise ValueError("active failure")
            assert (controller.ready, controller.active, controller.completed) == (0, 0, 0)
            if stop == "quarantine":
                with pytest.raises(RuntimeError, match="quarantined"):
                    controller.control(enabled=True, reset=True)
        finally:
            controller.close()


def test_adaptive_mixed_window_does_not_expand_on_starvation_sm(monkeypatch):
    from astrolabe.runtime.evaluation import EvaluatorInferController

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    now = [0.0]
    controller = EvaluatorInferController(
        dict(enabled=True, max_concurrency=3, observation_window_s=8,
             sample_interval_s=1, memory_per_request_bytes=100,
             memory_reserve_bytes=10), clock=lambda: now[0])
    controller.completed = 1
    row = dict(index=0, uuid="GPU-mixed-window", total_bytes=1000,
               free_bytes=900, processes=[])
    for second, (sm, ready) in enumerate(
            zip([66, 99, 0, 0, 0, 100, 99, 99],
                [0, 0, 0, 0, 0, 4, 4, 3]), start=1):
        now[0] = float(second)
        controller.ready = ready
        controller.observe([dict(row, utilization=sm)], sampled_at=now[0])
    decision = controller.snapshot()["last_decision"]
    assert decision["utilization"] == 57.875
    assert decision["ready"] == 3
    assert decision["window_loaded"] is False
    assert decision["reason"] == "supply_limited_window"
    assert controller.limit == 1

    for second in range(9, 17):
        now[0] = float(second)
        controller.observe([dict(row, utilization=20)], sampled_at=now[0])
    decision = controller.snapshot()["last_decision"]
    assert decision["window_loaded"] is True
    assert decision["reason"] == "increase" and controller.limit == 2


def test_quarantined_owner_rejects_accepted_request_before_gpu_prepare(monkeypatch):
    """Request acceptance is not permission to upload after quarantine."""
    from astrolabe.runtime.evaluation import EvaluatorInferController

    monkeypatch.delenv("ASTROLABE_RESOURCE_SOCKET", raising=False)
    monkeypatch.setattr(execution, "_resource_client", lambda: None)
    monkeypatch.setattr(EvaluatorInferController, "start", lambda self: None)
    accepted = threading.Event()
    resume = threading.Event()
    prepared, executed, finalized = [], [], []

    def resource_shape(payload):
        if payload == "B":
            accepted.set()  # request_local_handle has already accepted B.
            assert resume.wait(5)
        return "unclassified"

    def prepare(payload):
        prepared.append(payload)
        return payload

    def execute(payload):
        executed.append(payload)
        raise RuntimeError("synthetic GPU failure")

    monkeypatch.setattr(execution, "resource_shape", resource_shape)
    handle = execution.kernel_handler({}, lambda _: (
        execution.EvaluatorStages(prepare, execute, finalized.append,
                                  request_local_rng=True), {}),
        lifecycle=dict(backend="alphafold3", device="cuda:0"))

    def request(payload):
        return dict(operation="infer", payload=payload, random_state={})

    try:
        with ThreadPoolExecutor(1) as pool:
            delayed = pool.submit(handle, request("B"))
            try:
                assert accepted.wait(5)
                assert handle.describe_snapshot()["runtime_lifecycle"]["active_requests"] == 1
                assert prepared == []
                failed = handle(request("A"))
                assert not failed["ok"] and failed["error"] == "synthetic GPU failure"
                snapshot = handle.describe_snapshot()
                assert snapshot["runtime_lifecycle"]["state"] == "quarantined"
                assert snapshot["runtime_lifecycle"]["active_requests"] == 1
                assert snapshot["adaptive"]["quarantined"]
            finally:
                resume.set()
            rejected = delayed.result(5)
        assert not rejected["ok"]
        assert "quarantined; refusing a new device stage" in rejected["error"]
        assert prepared == ["A"] and executed == ["A"] and finalized == []
        snapshot = handle.describe_snapshot()["runtime_lifecycle"]
        assert snapshot["state"] == "quarantined" and snapshot["active_requests"] == 0
    finally:
        handle.close()
