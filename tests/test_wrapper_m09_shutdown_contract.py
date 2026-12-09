"""Systemic M09 shutdown contract regressions for all pooled runner wrappers.

Covers ESMFold2Runner, OpenDDERunner, RF3RunnerService, and Mol1Runner across:
- partial ``__new__`` initialization without ``_pool_lock`` / pool attributes,
- exact exception identity preservation for single direct cleanup faults,
- real multi-worker ``GpuEvaluatorPool`` (``workers_per_gpu > 1``) cleanup
  failure retention, fencing, and retry recovery,
- simultaneous pool + single-daemon failure handling without dropping either
  cleanup attempt or wiping the unresolved fence.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest


ALL_WRAPPERS = ("esmfold2", "opendde", "rf3", "mol1")


class _ControllableDaemon:
    def __init__(self, fault: BaseException | None = None):
        self.fault = fault
        self.calls = 0

    def shutdown(self) -> None:
        self.calls += 1
        if self.fault is not None:
            raise self.fault


class _ControllablePool:
    def __init__(self, fault: BaseException | None = None):
        self.fault = fault
        self.calls = 0

    def close(self, *, wait: bool = True) -> None:
        assert wait is True
        self.calls += 1
        if self.fault is not None:
            raise self.fault


def _wrapper_class(which: str):
    if which == "esmfold2":
        from astrolabe.evaluators.wrappers.esmfold2 import ESMFold2Runner

        return ESMFold2Runner
    if which == "opendde":
        from astrolabe.evaluators.wrappers.opendde import OpenDDERunner

        return OpenDDERunner
    if which == "rf3":
        from astrolabe.evaluators.wrappers.rf3 import RF3RunnerService

        return RF3RunnerService
    if which == "mol1":
        from astrolabe.evaluators.wrappers.mol1 import Mol1Runner

        return Mol1Runner
    raise AssertionError(f"Unknown wrapper: {which}")


def _attach_single_handle(which: str, runner, monkeypatch, fault: BaseException):
    """Attach a controllable single-daemon handle to ``runner``."""
    if which == "rf3":
        from astrolabe.evaluators.wrappers import rf3 as rf3_module

        proc = SimpleNamespace(pid=424242)
        state = {"fault": fault, "calls": 0}

        def stop_owned(target):
            assert target is proc
            state["calls"] += 1
            if state["fault"] is not None:
                raise state["fault"]

        monkeypatch.setattr(rf3_module, "stop_owned_stdio_process", stop_owned)
        runner._proc = proc
        runner._lock = threading.Lock()
        return {
            "handle_attr": "_proc",
            "settings_attr": None,
            "handle": proc,
            "clear_fault": lambda: state.__setitem__("fault", None),
            "calls": lambda: state["calls"],
        }

    daemon = _ControllableDaemon(fault=fault)
    if which == "esmfold2":
        runner._daemon = daemon
        runner._daemon_settings = {"seed": 7}
        runner.execution_mode = "daemon"
        return {
            "handle_attr": "_daemon",
            "settings_attr": "_daemon_settings",
            "handle": daemon,
            "clear_fault": lambda: setattr(daemon, "fault", None),
            "calls": lambda: daemon.calls,
        }
    if which == "opendde":
        runner._owned_daemon = daemon
        runner._owned_settings = {"seed": 7}
        runner._daemon_lock = threading.Lock()
        runner.execution_mode = "daemon"
        return {
            "handle_attr": "_owned_daemon",
            "settings_attr": "_owned_settings",
            "handle": daemon,
            "clear_fault": lambda: setattr(daemon, "fault", None),
            "calls": lambda: daemon.calls,
        }
    if which == "mol1":
        runner._client = daemon
        runner._owned_settings = {"model_name": "mol-1-base"}
        return {
            "handle_attr": "_client",
            "settings_attr": "_owned_settings",
            "handle": daemon,
            "clear_fault": lambda: setattr(daemon, "fault", None),
            "calls": lambda: daemon.calls,
        }
    raise AssertionError(f"Unknown wrapper: {which}")


def _assert_single_entry_fenced(which: str, runner) -> None:
    with pytest.raises(RuntimeError, match="unresolved"):
        if which == "esmfold2":
            runner._ensure_daemon({"seed": 7})
        elif which == "opendde":
            runner.prepare_shared_model()
        elif which == "rf3":
            runner._ensure_daemon()
        elif which == "mol1":
            runner.prepare_shared_model()
        else:
            raise AssertionError(which)


def _assert_pool_entry_fenced(runner) -> None:
    with pytest.raises(RuntimeError, match="unresolved"):
        runner._get_pool()


def _make_pooled_runner_with_clones(which: str, monkeypatch, slot_faults: list[BaseException | None]):
    """Build a runner configured for ``workers_per_gpu=len(slot_faults)`` with fake clones."""
    cls = _wrapper_class(which)
    runner = cls.__new__(cls)
    runner._pool = None
    runner._pool_lock = threading.Lock()
    runner._pool_cleanup_errors = []
    runner._failed_pool_workers = []
    runner._cleanup_pending = False

    if which == "rf3":
        runner.workers_per_gpu = len(slot_faults)
        runner._lock = threading.Lock()
        runner._proc = None
        runner._unknown = None
        runner._unknown_lock = threading.Lock()
    elif which == "opendde":
        runner._workers_per_gpu = len(slot_faults)
        runner._owned_daemon = None
        runner._owned_settings = None
        runner._daemon_lock = threading.Lock()
        runner._cleanup_running = False
        runner.execution_mode = "daemon"
    elif which == "esmfold2":
        runner._workers_per_gpu = len(slot_faults)
        runner._daemon = None
        runner._daemon_settings = None
        runner.execution_mode = "daemon"
    elif which == "mol1":
        runner._workers_per_gpu = len(slot_faults)
        runner._client = None
        runner._owned_settings = None
        runner._request_failure = None

    clones = []
    handles = []
    rf3_states = {}

    if which == "rf3":
        from astrolabe.evaluators.wrappers import rf3 as rf3_module

        def stop_owned(target):
            entry = rf3_states[id(target)]
            entry["calls"] += 1
            if entry["fault"] is not None:
                raise entry["fault"]

        monkeypatch.setattr(rf3_module, "stop_owned_stdio_process", stop_owned)

    next_index = {"value": 0}
    clone_lock = threading.Lock()

    def make_clone():
        with clone_lock:
            idx = next_index["value"]
            next_index["value"] += 1
        fault = slot_faults[idx] if idx < len(slot_faults) else None
        worker = cls.__new__(cls)
        worker._pool = None
        worker._pool_lock = threading.Lock()
        worker._pool_cleanup_errors = []
        worker._failed_pool_workers = []
        worker._cleanup_pending = False

        if which == "rf3":
            proc = SimpleNamespace(pid=7000 + idx)
            state = {"fault": fault, "calls": 0}
            rf3_states[id(proc)] = state
            worker.workers_per_gpu = 1
            worker._lock = threading.Lock()
            worker._proc = proc
            worker._unknown = None
            worker._unknown_lock = threading.Lock()
            worker.submit = lambda request, _idx=idx: f"slot-{_idx}:{request}"
            handle_info = {
                "worker": worker,
                "handle_attr": "_proc",
                "handle": proc,
                "clear_fault": lambda _s=state: _s.__setitem__("fault", None),
                "calls": lambda _s=state: _s["calls"],
            }
        elif which == "esmfold2":
            daemon = _ControllableDaemon(fault=fault)
            worker._workers_per_gpu = 1
            worker._daemon = daemon
            worker._daemon_settings = {"slot": idx}
            worker.execution_mode = "daemon"
            worker.run = lambda jobs, out_dir, _idx=idx: {"slot": _idx, "jobs": jobs}
            handle_info = {
                "worker": worker,
                "handle_attr": "_daemon",
                "handle": daemon,
                "clear_fault": lambda _d=daemon: setattr(_d, "fault", None),
                "calls": lambda _d=daemon: _d.calls,
            }
        elif which == "opendde":
            daemon = _ControllableDaemon(fault=fault)
            worker._workers_per_gpu = 1
            worker._owned_daemon = daemon
            worker._owned_settings = {"slot": idx}
            worker._daemon_lock = threading.Lock()
            worker._cleanup_running = False
            worker.execution_mode = "daemon"
            worker.run_inference = lambda *, input_json, out_dir, _idx=idx: f"slot-{_idx}:{input_json}"
            handle_info = {
                "worker": worker,
                "handle_attr": "_owned_daemon",
                "handle": daemon,
                "clear_fault": lambda _d=daemon: setattr(_d, "fault", None),
                "calls": lambda _d=daemon: _d.calls,
            }
        elif which == "mol1":
            daemon = _ControllableDaemon(fault=fault)
            worker._workers_per_gpu = 1
            worker._client = daemon
            worker._owned_settings = {"slot": idx}
            worker._request_failure = None
            worker.run_inference = lambda *, input_json, out_dir, _idx=idx: f"slot-{_idx}:{input_json}"
            handle_info = {
                "worker": worker,
                "handle_attr": "_client",
                "handle": daemon,
                "clear_fault": lambda _d=daemon: setattr(_d, "fault", None),
                "calls": lambda _d=daemon: _d.calls,
            }
        else:
            raise AssertionError(which)

        clones.append(worker)
        handles.append(handle_info)
        return worker

    runner._clone = make_clone
    return runner, clones, handles


@pytest.mark.parametrize("which", ALL_WRAPPERS)
def test_partial_new_shutdown_without_pool_lock_preserves_exact_fault_and_retries(which, monkeypatch):
    cls = _wrapper_class(which)
    runner = cls.__new__(cls)
    assert not hasattr(runner, "_pool_lock")

    fault = OSError(f"{which} single cleanup fault")
    info = _attach_single_handle(which, runner, monkeypatch, fault)

    with pytest.raises(OSError) as caught:
        runner.shutdown()
    assert caught.value is fault
    assert info["calls"]() == 1
    assert getattr(runner, info["handle_attr"]) is info["handle"]
    if info["settings_attr"] is not None:
        assert getattr(runner, info["settings_attr"]) is not None

    _assert_single_entry_fenced(which, runner)
    _assert_pool_entry_fenced(runner)

    info["clear_fault"]()
    runner.shutdown()
    assert info["calls"]() == 2
    assert getattr(runner, info["handle_attr"]) is None
    if info["settings_attr"] is not None:
        assert getattr(runner, info["settings_attr"]) is None
    assert runner._cleanup_pending is False

    # Idempotent repeat shutdown after full cleanup.
    runner.shutdown()
    assert info["calls"]() == 2


@pytest.mark.parametrize("which", ALL_WRAPPERS)
def test_direct_pool_close_failure_retains_pool_preserves_fault_and_retries(which):
    cls = _wrapper_class(which)
    runner = cls.__new__(cls)
    if which == "opendde":
        runner._daemon_lock = threading.Lock()
        runner.execution_mode = "daemon"
    elif which == "rf3":
        runner._lock = threading.Lock()
    elif which == "esmfold2":
        runner.execution_mode = "daemon"

    fault = OSError(f"{which} pool close fault")
    pool = _ControllablePool(fault=fault)
    runner._pool = pool

    with pytest.raises(OSError) as caught:
        runner.shutdown()
    assert caught.value is fault
    assert pool.calls == 1
    assert runner._pool is pool
    assert runner._cleanup_pending is True

    _assert_pool_entry_fenced(runner)
    _assert_single_entry_fenced(which, runner)

    pool.fault = None
    runner.shutdown()
    assert pool.calls == 2
    assert runner._pool is None
    assert runner._cleanup_pending is False


@pytest.mark.parametrize("which", ALL_WRAPPERS)
def test_multiworker_gpu_pool_worker_cleanup_failure_fences_and_recovers_on_retry(which, monkeypatch):
    slot0_fault = OSError(f"{which} slot 0 cleanup fault")
    runner, clones, handles = _make_pooled_runner_with_clones(which, monkeypatch, [slot0_fault, None])

    pool = runner._get_pool()
    barrier = threading.Barrier(2)

    orig_invoke = pool._invoke

    def synced_invoke(worker, request):
        barrier.wait(timeout=5)
        return orig_invoke(worker, request)

    pool._invoke = synced_invoke
    results = pool.map([("req-a", "out-a"), ("req-b", "out-b")])
    assert len(results) == 2
    assert len(clones) == 2

    with pytest.raises(RuntimeError, match=f"cleanup failed.*{which} slot 0 cleanup fault") as caught:
        runner.shutdown()
    assert caught.value.__cause__ is slot0_fault

    # Healthy slot 1 closed cleanly; failed slot 0 retained its handle and stayed tracked.
    assert handles[0]["calls"]() == 1
    assert handles[1]["calls"]() == 1
    assert getattr(handles[0]["worker"], handles[0]["handle_attr"]) is handles[0]["handle"]
    assert getattr(handles[1]["worker"], handles[1]["handle_attr"]) is None
    assert runner._pool is None
    assert runner._failed_pool_workers == [handles[0]["worker"]]
    assert runner._cleanup_pending is True

    _assert_pool_entry_fenced(runner)
    _assert_single_entry_fenced(which, runner)

    # Retrying shutdown while slot 0 still fails keeps the fence and failed worker.
    with pytest.raises(RuntimeError, match=f"cleanup failed.*{which} slot 0 cleanup fault") as retry_caught:
        runner.shutdown()
    assert retry_caught.value.__cause__ is slot0_fault
    assert handles[0]["calls"]() == 2
    assert runner._failed_pool_workers == [handles[0]["worker"]]
    assert runner._cleanup_pending is True

    # Once slot 0 recovers, retry shutdown clears the handle and lifts the fence.
    handles[0]["clear_fault"]()
    runner.shutdown()
    assert handles[0]["calls"]() == 3
    assert getattr(handles[0]["worker"], handles[0]["handle_attr"]) is None
    assert runner._failed_pool_workers == []
    assert runner._cleanup_pending is False

    # Pool creation succeeds again once cleanup is resolved.
    fresh_pool = runner._get_pool()
    assert fresh_pool is not None
    runner.shutdown()
    assert runner._pool is None


@pytest.mark.parametrize("which", ALL_WRAPPERS)
def test_pool_failure_still_attempts_daemon_cleanup_and_keeps_fence(which, monkeypatch):
    cls = _wrapper_class(which)
    runner = cls.__new__(cls)
    runner._pool_lock = threading.Lock()
    runner._pool_cleanup_errors = []
    runner._failed_pool_workers = []

    pool_fault = RuntimeError(f"{which} pool close fault")
    daemon_fault = OSError(f"{which} daemon fault")
    pool = _ControllablePool(fault=pool_fault)
    runner._pool = pool
    info = _attach_single_handle(which, runner, monkeypatch, daemon_fault)

    # Case 1: Both pool and daemon fail -> both attempted, both retained, aggregated RuntimeError.
    with pytest.raises(RuntimeError, match="cleanup failed") as caught:
        runner.shutdown()
    assert caught.value.__cause__ is pool_fault
    assert f"{which} pool close fault" in str(caught.value)
    assert f"{which} daemon fault" in str(caught.value)
    assert pool.calls == 1 and info["calls"]() == 1
    assert runner._pool is pool
    assert getattr(runner, info["handle_attr"]) is info["handle"]
    assert runner._cleanup_pending is True

    # Case 2: Daemon now succeeds while pool STILL fails -> daemon clears, pool stays retained & fenced.
    info["clear_fault"]()
    with pytest.raises(RuntimeError) as second:
        runner.shutdown()
    assert second.value is pool_fault
    assert pool.calls == 2 and info["calls"]() == 2
    assert getattr(runner, info["handle_attr"]) is None
    assert runner._pool is pool
    assert runner._cleanup_pending is True
    _assert_pool_entry_fenced(runner)
    _assert_single_entry_fenced(which, runner)

    # Case 3: Pool now succeeds -> fully cleared and unfenced.
    pool.fault = None
    runner.shutdown()
    assert pool.calls == 3
    assert runner._pool is None
    assert runner._cleanup_pending is False


@pytest.mark.parametrize("which", ALL_WRAPPERS)
def test_multiworker_gpu_pool_clean_shutdown_and_idempotency(which, monkeypatch):
    runner, clones, handles = _make_pooled_runner_with_clones(which, monkeypatch, [None, None])
    pool = runner._get_pool()
    results = pool.map([("req-1", "out-1"), ("req-2", "out-2")])
    assert len(results) == 2
    assert len(clones) >= 1

    runner.shutdown()
    assert runner._pool is None
    assert runner._failed_pool_workers == []
    assert runner._cleanup_pending is False
    for info in handles:
        assert info["calls"]() == 1
        assert getattr(info["worker"], info["handle_attr"]) is None

    # Second shutdown is a clean no-op.
    runner.shutdown()
    for info in handles:
        assert info["calls"]() == 1
