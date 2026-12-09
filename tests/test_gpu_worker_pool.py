"""Tests for framework-wide single-GPU multi-slot GpuEvaluatorPool & broker integration."""

from __future__ import annotations

from concurrent.futures import CancelledError, Future
import copy
from contextvars import ContextVar, copy_context
import os
from pathlib import Path
from types import SimpleNamespace
import threading
import time
from unittest import mock
import uuid

import pytest

import astrolabe.runtime.model_execution as model_execution
from astrolabe.evaluators.worker_pool import (
    WORKERS_PER_GPU_ENV,
    GpuEvaluatorPool,
    PoolExhaustedError,
    resolve_vram_workers,
    resolve_workers_per_gpu,
)
from astrolabe.runtime import admission
from astrolabe.runtime.admission import (
    AdmissionError,
    AdmissionTimeout,
    ResourceBroker,
    ResourceClient,
)


class _FakeSampler:
    def __init__(self, device_uuid: str, *, total_bytes: int = 1000, free_bytes: int = 1000):
        self.row = dict(
            index=0,
            uuid=device_uuid,
            total_bytes=total_bytes,
            free_bytes=free_bytes,
            utilization=35,
            processes=[],
        )

    def __call__(self):
        return [copy.deepcopy(self.row)]


def test_resolve_workers_per_gpu_defaults_and_env(monkeypatch):
    monkeypatch.delenv(WORKERS_PER_GPU_ENV, raising=False)
    assert resolve_workers_per_gpu() == 1
    assert resolve_workers_per_gpu(3) == 3

    monkeypatch.setenv(WORKERS_PER_GPU_ENV, "4")
    assert resolve_workers_per_gpu() == 4
    assert resolve_workers_per_gpu(2) == 2

    monkeypatch.setenv(WORKERS_PER_GPU_ENV, "0")
    with pytest.raises(ValueError):
        resolve_workers_per_gpu()

    monkeypatch.setenv(WORKERS_PER_GPU_ENV, "not-an-int")
    with pytest.raises(ValueError):
        resolve_workers_per_gpu()


def test_gpu_worker_pool_concurrent_speedup_and_isolation():
    """workers_per_gpu=2 delivers real speedup vs 1 while isolating each worker."""
    per_request_s = 0.060
    num_requests = 8

    class IsolatedWorker:
        def __init__(self, slot: int, device: str):
            self.slot = slot
            self.device = device
            self._busy = False
            self._lock = threading.Lock()
            self.overlap_detected = False
            self.calls = 0

        def evaluate(self, request):
            with self._lock:
                if self._busy:
                    self.overlap_detected = True
                self._busy = True
            try:
                time.sleep(per_request_s)
                self.calls += 1
                return {"req": request, "slot": self.slot, "device": self.device}
            finally:
                with self._lock:
                    self._busy = False

    requests = list(range(num_requests))

    # 1 worker baseline
    t0 = time.monotonic()
    with GpuEvaluatorPool(
        worker_factory=IsolatedWorker,
        workers_per_gpu=1,
        device="cuda:0",
    ) as pool1:
        res1 = pool1.map(requests)
        tel1 = pool1.telemetry()
    elapsed1_ms = (time.monotonic() - t0) * 1000.0

    # 2 workers on same single GPU
    t1 = time.monotonic()
    with GpuEvaluatorPool(
        worker_factory=IsolatedWorker,
        workers_per_gpu=2,
        device="cuda:0",
    ) as pool2:
        futures2 = pool2.map_async(requests)
        res2 = [f.result() for f in futures2]
        tel2 = pool2.telemetry()
        per_req_tel2 = [f.telemetry for f in futures2]
    elapsed2_ms = (time.monotonic() - t1) * 1000.0

    # Exact input ordering preserved
    assert [r["req"] for r in res1] == requests
    assert [r["req"] for r in res2] == requests

    # Real concurrent speedup & saturation
    speedup = elapsed1_ms / elapsed2_ms
    assert speedup >= 1.55, f"expected >=1.55x speedup, got {speedup:.2f}x ({elapsed1_ms:.1f}ms vs {elapsed2_ms:.1f}ms)"
    assert tel1["peak_active_workers"] == 1
    assert tel2["peak_active_workers"] == 2
    assert tel2["peak_in_flight"] == 2
    assert tel2["completed_requests"] == num_requests
    assert tel2["failed_requests"] == 0
    assert {r["slot"] for r in res2} == {0, 1}
    assert all(t is not None and t.ok for t in per_req_tel2)
    # Later requests in the 8-item batch waited in queue behind the first 2
    assert max(t.queue_wait_ms for t in per_req_tel2) >= 40.0
    assert max(t.utilization_slots for t in per_req_tel2) == pytest.approx(1.0)


def test_gpu_worker_pool_vram_budget_guard_raise_and_clamp():
    def factory(slot, device):
        return lambda req: (slot, req)

    # 3 * 6000 MiB = 18000 MiB > 16000 MiB -> raises by default
    with pytest.raises(ValueError, match="exceeds usable GPU VRAM budget"):
        GpuEvaluatorPool(
            worker_factory=factory,
            workers_per_gpu=3,
            vram_budget_mb=16000,
            per_worker_vram_mb=6000,
        )

    # Clamp mode reduces workers_per_gpu to floor((16000 - 2000) / 6000) = 2
    with GpuEvaluatorPool(
        worker_factory=factory,
        workers_per_gpu=4,
        vram_budget_mb=16000,
        vram_headroom_mb=2000,
        per_worker_vram_mb=6000,
        vram_budget_policy="clamp",
    ) as pool:
        assert pool.workers_per_gpu == 2
        assert pool.vram_clamped is True
        assert pool.vram_reserved_mb == pytest.approx(12000.0)
        assert pool.submit("ok").result() == (0, "ok")

    # Even 1 worker exceeding budget fails even under clamp policy
    with pytest.raises(ValueError, match="exceeds usable GPU VRAM budget"):
        GpuEvaluatorPool(
            worker_factory=factory,
            workers_per_gpu=2,
            vram_budget_mb=4000,
            per_worker_vram_mb=5000,
            vram_budget_policy="clamp",
        )


def test_gpu_worker_pool_least_pending_routing():
    slot0_entered = threading.Event()
    slot0_release = threading.Event()

    def make_worker(slot, device):
        def run(req):
            if slot == 0 and req == "block":
                slot0_entered.set()
                slot0_release.wait(timeout=3.0)
            return (slot, req)
        return run

    with GpuEvaluatorPool(worker_factory=make_worker, workers_per_gpu=2) as pool:
        f0 = pool.submit("block")
        assert slot0_entered.wait(timeout=2.0)

        # While slot 0 is blocked, both subsequent requests must route immediately to idle slot 1
        assert pool.evaluate("fast-1") == (1, "fast-1")
        assert pool.evaluate("fast-2") == (1, "fast-2")

        slot0_release.set()
        assert f0.result(timeout=2.0) == (0, "block")


def test_gpu_worker_pool_quarantine_error_propagation_and_recycle():
    closed_workers = []

    class FlakyWorker:
        def __init__(self, slot: int, device: str):
            self.slot = slot
            self.device = device

        def __call__(self, req):
            if req == "crash" or (req == "crash-slot0" and self.slot == 0):
                raise RuntimeError(f"fatal cuda error on slot {self.slot}")
            return (self.slot, req)

        def close(self):
            closed_workers.append(self.slot)

    with GpuEvaluatorPool(
        worker_factory=FlakyWorker,
        workers_per_gpu=2,
        quarantine_on_error=True,
        recycle_quarantined=False,
    ) as pool:
        # First request goes to slot 0 and crashes -> error propagates cleanly & slot 0 quarantined
        fut = pool.submit("crash-slot0")
        with pytest.raises(RuntimeError, match="fatal cuda error on slot 0"):
            fut.result()
        assert fut.telemetry is not None and not fut.telemetry.ok
        assert fut.telemetry.error_type == "RuntimeError"

        snap = pool.telemetry()
        assert snap["healthy_workers"] == 1
        assert snap["quarantined_workers"] == 1
        assert snap["workers"][0]["quarantined"] is True
        assert snap["workers"][1]["healthy"] is True

        # Subsequent requests cleanly route only to healthy slot 1
        assert [pool.evaluate(f"ok-{i}") for i in range(4)] == [(1, f"ok-{i}") for i in range(4)]

        # Crash the last remaining worker -> pool exhausted, never hangs
        with pytest.raises(RuntimeError, match="fatal cuda error on slot 1"):
            pool.evaluate("crash")

        with pytest.raises(PoolExhaustedError):
            pool.submit("after-exhausted")

    assert 0 in closed_workers and 1 in closed_workers

    # Test optional recycling when recycle_quarantined=True
    created_ids = []

    def recyclable_factory(slot, device):
        gen = len(created_ids)
        created_ids.append((slot, gen))

        def run(req):
            if req == "crash-once" and gen == 0:
                raise RuntimeError("transient worker crash")
            return (slot, gen, req)
        return run

    with GpuEvaluatorPool(
        worker_factory=recyclable_factory,
        workers_per_gpu=1,
        quarantine_on_error=True,
        recycle_quarantined=True,
        max_recycles_per_worker=1,
    ) as pool:
        with pytest.raises(RuntimeError, match="transient worker crash"):
            pool.evaluate("crash-once")
        # Worker is automatically recycled cleanly on next request
        assert pool.evaluate("recovered") == (0, 1, "recovered")
        assert pool.telemetry()["workers"][0]["recycled_count"] == 1


def test_gpu_worker_pool_integrates_with_resource_broker_concurrent_slots(tmp_path, monkeypatch):
    for key in ("CUDA_VISIBLE_DEVICES", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "ASTROLABE_RESOURCE_SOCKET"):
        monkeypatch.delenv(key, raising=False)
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    monkeypatch.setattr(admission, "_gpu_lock_directory", lambda: lock_dir)

    gpu_uuid = "GPU-pool-" + uuid.uuid4().hex
    sampler = _FakeSampler(gpu_uuid, total_bytes=1000, free_bytes=1000)

    # Broker explicitly opted into 2 concurrent certified GPU slots with per-slot VRAM cap:
    # 800 // 300 = 2 slots max even though broker cap=3.
    broker = ResourceBroker(
        dict(
            devices=[dict(uuid=gpu_uuid, index=0, vram_bytes=800, per_slot_vram_bytes=300)],
            socket_dir=str(tmp_path),
            cpu_slots=2,
            ram_bytes=1000,
            output_bytes=1000,
            sample_interval=0.02,
            sample_max_age=0.5,
            rpc_timeout=0.5,
            shutdown_timeout=2.0,
            max_concurrency=3,
            initial_concurrency=3,
            min_observations=2,
            observation_window=0.02,
        ),
        sampler=sampler,
    ).start()

    try:
        client = ResourceClient(broker.socket_path)
        snap = client.snapshot()
        assert snap["devices"][gpu_uuid]["max_concurrency"] == 2
        assert snap["devices"][gpu_uuid]["concurrency"] == 2

        overlap_barrier = threading.Barrier(2, timeout=3.0)
        observed_active_slots = []

        def make_worker(slot, device):
            def run(req):
                if req == "oom":
                    raise RuntimeError("CUDA out of memory")
                if req.startswith("concurrent-"):
                    overlap_barrier.wait()
                    observed_active_slots.append(client.snapshot()["devices"][gpu_uuid]["active_slots"])
                    time.sleep(0.03)
                else:
                    time.sleep(0.03)
                return (slot, req)
            return run

        with GpuEvaluatorPool(
            worker_factory=make_worker,
            workers_per_gpu=2,
            device=gpu_uuid,
            resource_client=client,
            backend="rf3",
            identity="test-model",
            shape="L128",
            scratch_bytes=300,
            concurrency_certified=True,
            lease_timeout=2.0,
            broker_device=gpu_uuid,
        ) as pool:
            # 2 certified requests truly overlap on the single GPU under broker leases
            futs = pool.map_async(["concurrent-0", "concurrent-1", "queued-2", "queued-3"])
            results = [f.result(timeout=3.0) for f in futs]
            assert [r[1] for r in results] == ["concurrent-0", "concurrent-1", "queued-2", "queued-3"]
            assert 2 in observed_active_slots
            assert pool.telemetry()["peak_active_workers"] == 2
            # Requests 2 & 3 waited in queue / lease wait
            assert max(f.telemetry.queue_wait_ms for f in futs) >= 20.0
            assert client.snapshot()["active"] == 0
            assert client.snapshot()["devices"][gpu_uuid]["active_slots"] == 0

            # OOM propagates cleanly AND signals broker to halve concurrency back to 1
            with pytest.raises(RuntimeError, match="CUDA out of memory"):
                pool.evaluate("oom")
            after_oom = client.snapshot()
            assert after_oom["active"] == 0
            assert after_oom["devices"][gpu_uuid]["concurrency"] == 1

        # Verify AdmissionTimeout does NOT quarantine healthy workers
        blocker = client.lease(scratch_bytes=700, concurrency_certified=False).__enter__()
        try:
            with GpuEvaluatorPool(
                worker_factory=lambda s, d: (lambda req: (s, req)),
                workers_per_gpu=1,
                device=gpu_uuid,
                resource_client=client,
                scratch_bytes=300,
                concurrency_certified=True,
                lease_timeout=0.05,
                broker_device=gpu_uuid,
            ) as pool_timeout:
                with pytest.raises(AdmissionTimeout):
                    pool_timeout.evaluate("blocked-by-broker")
                # Worker was never invoked -> must remain healthy!
                assert pool_timeout.telemetry()["healthy_workers"] == 1
                assert pool_timeout.telemetry()["quarantined_workers"] == 0
        finally:
            blocker.finish()
    finally:
        broker.close()


def test_resource_broker_default_max_concurrency_and_validation(tmp_path, monkeypatch):
    for key in ("CUDA_VISIBLE_DEVICES", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "ASTROLABE_RESOURCE_SOCKET"):
        monkeypatch.delenv(key, raising=False)
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    monkeypatch.setattr(admission, "_gpu_lock_directory", lambda: lock_dir)

    gpu_uuid = "GPU-def-" + uuid.uuid4().hex
    sampler = _FakeSampler(gpu_uuid, total_bytes=1000, free_bytes=1000)

    # Default max_concurrency=1, initial_concurrency=1 preserved
    broker = ResourceBroker(
        dict(
            devices=[dict(uuid=gpu_uuid, index=0, vram_bytes=800)],
            socket_dir=str(tmp_path),
        ),
        sampler=sampler,
    ).start()
    try:
        assert broker.cap == 1
        assert broker.initial_concurrency == 1
        snap = ResourceClient(broker.socket_path).snapshot()
        assert snap["devices"][gpu_uuid]["concurrency"] == 1
        assert snap["devices"][gpu_uuid]["max_concurrency"] == 1
    finally:
        broker.close()

    # initial_concurrency > max_concurrency rejected
    with pytest.raises(ValueError, match="initial_concurrency"):
        ResourceBroker(
            dict(
                devices=[dict(uuid=gpu_uuid, index=0, vram_bytes=800)],
                max_concurrency=1,
                initial_concurrency=2,
            ),
            sampler=sampler,
        )

    # per_slot_vram_bytes > vram_bytes rejected
    with pytest.raises(AdmissionError, match="per_slot_vram_bytes"):
        ResourceBroker(
            dict(
                devices=[dict(uuid=gpu_uuid, index=0, vram_bytes=800, per_slot_vram_bytes=900)],
                socket_dir=str(tmp_path),
                max_concurrency=2,
            ),
            sampler=sampler,
        ).start()


# ---------------------------------------------------------------------------
# Review 2 regressions: unknown-outcome fencing, generation-safe quarantine,
# cancellation, context propagation, non-blocking close, device hard caps,
# and NativeModelClient multi-slot preflight checks.
# ---------------------------------------------------------------------------

class _UnknownOutcome(RuntimeError):
    outcome_unknown = True


class _RecordingLease:
    def __init__(self):
        self.finishes: list[dict] = []
        self.cancelled = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def finish(self, **kwargs):
        self.finishes.append(kwargs)

    def cancel(self):
        self.cancelled += 1


class _LeaseClient:
    def __init__(self):
        self.lease_obj = _RecordingLease()
        self.leases = 0

    def lease(self, **kwargs):
        self.leases += 1
        return self.lease_obj


def test_unknown_outcome_fences_lease_and_never_recycles():
    client = _LeaseClient()
    closed: list[int] = []

    def factory(slot, device):
        def run(req):
            raise _UnknownOutcome("daemon disconnected")

        def close():
            closed.append(slot)

        return SimpleNamespace(predict=run, close=close)

    pool = GpuEvaluatorPool(
        worker_factory=factory,
        workers_per_gpu=1,
        resource_client=client,
        quarantine_on_error=True,
        recycle_quarantined=True,
        max_recycles_per_worker=1,
    )
    try:
        with pytest.raises(_UnknownOutcome, match="daemon disconnected"):
            pool.evaluate("boom")
        # The device outcome is unknown: never report synchronized completion.
        assert client.lease_obj.finishes == []
        assert client.lease_obj.cancelled >= 1
        assert pool.telemetry()["quarantined_workers"] == 1
        # Unknown-outcome slots are never silently recycled.
        with pytest.raises(PoolExhaustedError):
            pool.submit("after")
        assert closed == [0]
    finally:
        pool.close()


def test_quarantine_defers_worker_close_until_inflight_calls_exit():
    entered = threading.Event()
    release = threading.Event()
    closed: list[float] = []

    def factory(slot, device):
        def run(req):
            if req == "fail":
                raise RuntimeError("worker exploded")
            entered.set()
            release.wait(timeout=5.0)
            return req

        def close():
            closed.append(time.monotonic())

        return SimpleNamespace(predict=run, close=close)

    pool = GpuEvaluatorPool(
        worker_factory=factory,
        workers_per_gpu=1,
        max_inflight_per_worker=2,
        quarantine_on_error=True,
    )
    try:
        blocker = pool.submit("block")
        assert entered.wait(timeout=2.0)
        failing = pool.submit("fail")
        with pytest.raises(RuntimeError, match="worker exploded"):
            failing.result(timeout=5.0)
        # The same worker is still executing the blocker: it must not be closed.
        time.sleep(0.05)
        assert closed == []
        assert pool.telemetry()["quarantined_workers"] == 1
        with pytest.raises(PoolExhaustedError):
            pool.submit("late")

        release.set()
        assert blocker.result(timeout=5.0) == "block"
        deadline = time.monotonic() + 2.0
        while not closed and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(closed) == 1
    finally:
        release.set()
        pool.close()


def test_generation_mismatch_aborts_reserved_but_unstarted_work():
    entered = threading.Event()
    fail_gate = threading.Event()
    lease_gate = threading.Event()
    second_leasing = threading.Event()
    invoked: list[str] = []
    lease_calls = {"count": 0}

    def factory(slot, device):
        def run(req):
            invoked.append(req)
            if req == "first":
                entered.set()
                fail_gate.wait(timeout=5.0)
                raise RuntimeError("first failed")
            return req

        return SimpleNamespace(predict=run, close=lambda: None)

    class _Lease:
        def __enter__(self):
            return self

        def finish(self, **kwargs):
            pass

        def cancel(self):
            pass

    def acquire_lease():
        lease_calls["count"] += 1
        if lease_calls["count"] == 2:
            second_leasing.set()
            lease_gate.wait(timeout=5.0)
        return _Lease(), 0.0

    pool = GpuEvaluatorPool(
        worker_factory=factory,
        workers_per_gpu=1,
        max_inflight_per_worker=2,
        quarantine_on_error=True,
    )
    pool._acquire_broker_lease = acquire_lease
    try:
        first = pool.submit("first")
        assert entered.wait(timeout=2.0)
        second = pool.submit("second")
        # The second request already reserved the slot and is waiting for its
        # broker lease before it has invoked the worker.
        assert second_leasing.wait(timeout=2.0)
        fail_gate.set()
        with pytest.raises(RuntimeError, match="first failed"):
            first.result(timeout=5.0)
        assert pool.telemetry()["quarantined_workers"] == 1
        lease_gate.set()
        with pytest.raises(PoolExhaustedError):
            second.result(timeout=5.0)
        assert invoked == ["first"]
    finally:
        fail_gate.set()
        lease_gate.set()
        pool.close()


def test_pool_future_cancel_before_start_never_invokes_worker():
    entered = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def factory(slot, device):
        def run(req):
            calls.append(req)
            if req == "block":
                entered.set()
                release.wait(timeout=5.0)
            return req

        return SimpleNamespace(predict=run, close=lambda: None)

    pool = GpuEvaluatorPool(worker_factory=factory, workers_per_gpu=1)
    try:
        first = pool.submit("block")
        assert entered.wait(timeout=2.0)
        second = pool.submit("second")
        assert second.cancel()
        release.set()
        assert first.result(timeout=5.0) == "block"
        with pytest.raises(CancelledError):
            second.result(timeout=5.0)
        assert calls == ["block"]
    finally:
        release.set()
        pool.close()


def test_pool_propagates_contextvars_into_worker_calls():
    context = ContextVar("pool_context", default="unset")

    def factory(slot, device):
        return SimpleNamespace(predict=lambda req: context.get())

    pool = GpuEvaluatorPool(worker_factory=factory, workers_per_gpu=2)
    token = context.set("caller-bound-value")
    try:
        assert pool.evaluate("request") == "caller-bound-value"
    finally:
        context.reset(token)
        pool.close()


def test_close_wait_false_never_closes_an_active_worker():
    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    close_calls: list[float] = []

    def factory(slot, device):
        def run(req):
            entered.set()
            release.wait(timeout=5.0)
            return req

        def close():
            close_calls.append(time.monotonic())
            closed.set()

        return SimpleNamespace(predict=run, close=close)

    pool = GpuEvaluatorPool(worker_factory=factory, workers_per_gpu=1)
    future = pool.submit("work")
    assert entered.wait(timeout=2.0)
    pool.close(wait=False)
    time.sleep(0.1)
    assert close_calls == []
    assert not future.done()

    release.set()
    assert future.result(timeout=5.0) == "work"
    assert closed.wait(timeout=2.0)
    # Idempotent second close.
    pool.close(wait=True)


def test_af3_peer_overlap_never_exceeds_per_device_hard_cap(monkeypatch):
    device = "GPU-hardcap"
    broker = ResourceBroker(dict(
        devices=[dict(uuid=device, index=0, vram_bytes=1000, max_concurrency=1)],
        max_concurrency=2,
        initial_concurrency=1,
    ))
    broker._devices = {device: dict(index=0, vram_bytes=1000, max_concurrency=1)}
    broker._device_limits = {device: 1}
    broker._models = {}
    broker._controllers = {}
    key = ("alphafold3", "identity", "shape", "infer", device)
    active = dict(
        resource="gpu", capacity_only=False, reservation_token=None,
        evaluator_inference=False, device=device, certified=True, phase="infer",
        key=key, output_bytes=0, ram_bytes=0,
    )
    broker._leases = {"token": active}
    request = dict(
        owner=(1, 1), resource="gpu", backend="alphafold3", identity="identity",
        shape="shape", phase="infer", resident_bytes=0, scratch_bytes=0,
        ram_bytes=0, output_bytes=0, certified=True, capacity_only=False,
        evaluator_inference=False, reservation_token=None, key=key,
        unknown=False, bytes=0, unknown_ram_initialization=False, affinity=device,
    )
    peer_calls: list[int] = []
    monkeypatch.setattr(
        broker, "_qualified_af3_peer",
        lambda req, active_leases: peer_calls.append(1) or active,
    )
    monkeypatch.setattr(broker, "_device_fit", lambda req, dev: 100)

    assert broker._fit(request) is None
    assert peer_calls == []

    # An explicit hard cap of 2 admits the qualified peer.
    broker._devices[device]["max_concurrency"] = 2
    assert broker._fit(request) == (device, 100, active)
    assert peer_calls == [1]


def test_resolve_vram_workers_rejects_infeasible_budget():
    with pytest.raises(ValueError, match="exceeds usable GPU VRAM budget"):
        resolve_vram_workers(2, vram_budget_mb=100, per_worker_vram_mb=60)
    effective, clamped, budget, per_worker, _headroom = resolve_vram_workers(
        4, vram_budget_mb=16000, vram_headroom_mb=2000, per_worker_vram_mb=6000,
        vram_budget_policy="clamp",
    )
    assert (effective, clamped) == (2, True)
    assert (budget, per_worker) == (16000.0, 6000.0)


def _install_fake_children(monkeypatch, factory):
    real = model_execution.NativeModelClient
    monkeypatch.setattr(model_execution, "NativeModelClient", factory)
    return real


def test_multi_slot_rejects_vram_budget_before_spawning_children(monkeypatch):
    created: list[tuple] = []
    real = _install_fake_children(monkeypatch, lambda *a, **kw: created.append((a, kw)))
    with pytest.raises(ValueError, match="exceeds usable GPU VRAM budget"):
        real(
            "fake", "astrolabe.fake:factory", {},
            workers_per_gpu=2, vram_budget_mb=100, per_worker_vram_mb=60,
        )
    assert created == []


def test_multi_slot_rejects_resident_registry_before_spawning_children(monkeypatch):
    monkeypatch.setenv("ASTROLABE_RESIDENT_MODEL_REGISTRY", "/tmp/registry.json")
    created: list[tuple] = []
    real = _install_fake_children(monkeypatch, lambda *a, **kw: created.append((a, kw)))
    with pytest.raises(ValueError, match="ASTROLABE_RESIDENT_MODEL_REGISTRY"):
        real("fake", "astrolabe.fake:factory", {}, workers_per_gpu=2)
    assert created == []


def test_multi_slot_requires_request_local_rng_declaration(monkeypatch):
    created: list[object] = []

    class _Child:
        def __init__(self, *args, **kwargs):
            self.metadata = {"runtime_lifecycle": {"request_local_rng": False}}
            self.shutdown_calls = 0
            created.append(self)

        def shutdown(self):
            self.shutdown_calls += 1

    real = _install_fake_children(monkeypatch, _Child)
    with pytest.raises(ValueError, match="request_local_rng=True"):
        real("legacy", "astrolabe.fake:factory", {}, workers_per_gpu=2)
    assert len(created) == 1
    assert created[0].shutdown_calls == 1


def test_multi_slot_child_creation_failure_cleans_up_started_children(monkeypatch):
    created: list[object] = []
    calls = {"count": 0}

    class _Child:
        def __init__(self, *args, **kwargs):
            calls["count"] += 1
            if calls["count"] == 2:
                raise RuntimeError("second child failed")
            self.metadata = {"runtime_lifecycle": {"request_local_rng": True}}
            self.shutdown_calls = 0
            created.append(self)

        def shutdown(self):
            self.shutdown_calls += 1

    real = _install_fake_children(monkeypatch, _Child)
    with pytest.raises(RuntimeError, match="second child failed"):
        real("fake", "astrolabe.fake:factory", {}, workers_per_gpu=2)
    assert len(created) == 1
    assert created[0].shutdown_calls == 1


def test_runtime_receipt_is_call_scoped_across_threads():
    client = object.__new__(model_execution.NativeModelClient)
    client._closed = False
    client._receipt_local = threading.local()
    client._fallback_runtime_receipt = None
    client._receipt_lock = threading.RLock()
    client.last_pool_telemetry = None

    class _FakePool:
        def submit(self, payload):
            sink = model_execution._CALL_RECEIPT.get()
            context = copy_context()
            future = Future()
            future.telemetry = None

            def run():
                if sink is not None:
                    sink.append({"request": payload})
                future.set_result(payload)

            threading.Thread(target=context.run, args=(run,)).start()
            return future

    client._pool = _FakePool()
    barrier = threading.Barrier(2)
    seen: dict[str, object] = {}

    def call(tag):
        barrier.wait()
        client.request({"tag": tag})
        seen[tag] = client.last_runtime_receipt

    threads = [threading.Thread(target=call, args=(tag,)) for tag in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5.0)
    assert seen["a"] == {"request": {"tag": "a"}}
    assert seen["b"] == {"request": {"tag": "b"}}


def test_evaluator_queue_shutdown_unblocks_cancelled_started_wait():
    from astrolabe.evaluators.contract import EvaluationDispatchReceipt

    def receipt(request_id):
        return EvaluationDispatchReceipt(
            request_id=request_id, evaluation_request_id=request_id, sequence=0,
            seed=1, input_identity="fake", status="queued",
        )

    queue = model_execution.EvaluatorRequestQueue(max_pending=2, workers=1)
    first_running = threading.Event()
    release_first = threading.Event()
    queue.submit(
        receipt("r1"),
        lambda: (first_running.set(), release_first.wait(timeout=5.0)),
    )
    assert first_running.wait(timeout=2.0)

    outcome: dict[str, BaseException] = {}

    def call_second():
        try:
            queue.call(receipt("r2"), lambda: None)
        except BaseException as exc:
            outcome["error"] = exc

    caller = threading.Thread(target=call_second)
    caller.start()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        with queue._lock:
            queued = any(
                entry["request_id"] == "r2" and entry["status"] == "queued"
                for entry in queue._entries
            )
        if queued:
            break
        time.sleep(0.005)
    assert queued

    stopper = threading.Thread(target=queue.shutdown)
    stopper.start()
    release_first.set()
    stopper.join(timeout=5.0)
    caller.join(timeout=5.0)
    assert not caller.is_alive()
    assert isinstance(outcome.get("error"), CancelledError)
