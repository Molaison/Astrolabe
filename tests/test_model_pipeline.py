"""Request-local RNG receipts and host/device overlap on one loaded model."""
from concurrent.futures import ThreadPoolExecutor
import copy
import random
import threading

import pytest

from astrolabe.model_execution import (
    KernelStages, capture_random_state, kernel_handler,
)


def request(state, index, **payload):
    return dict(operation="infer", random_state=copy.deepcopy(state),
                runtime_request_id=f"request-{index}",
                payload=dict(index=index, **payload))


def test_invalid_pipeline_flag_rejects_before_weight_loading(monkeypatch):
    monkeypatch.setenv("ASTROLABE_MODEL_PIPELINE", "true")
    loaded = []
    with pytest.raises(ValueError, match="ASTROLABE_MODEL_PIPELINE"):
        kernel_handler({}, lambda _: loaded.append(True))
    assert loaded == []


def test_failed_execute_keeps_advanced_rng_and_next_request_is_independent(monkeypatch):
    monkeypatch.setenv("ASTROLABE_MODEL_PIPELINE", "1")
    random.seed(37)
    initial = capture_random_state()
    random.random()
    expected_after = capture_random_state()

    def execute(payload):
        value = random.random()
        if payload.get("fail"):
            raise ValueError("after one draw")
        return value

    handler = kernel_handler({}, lambda _: (
        KernelStages(lambda x: x, execute, resource="cpu",
                     pipeline_slots=2, rng_free_host_stages=True), {}))
    failed = handler(request(initial, 0, fail=True))
    assert not failed["ok"] and failed["random_state"] == expected_after
    succeeded = handler(request(initial, 1))
    assert succeeded["ok"]
    assert succeeded["random_state"] == expected_after
    assert succeeded["runtime"]["request_id"] == "request-1"


def test_oom_is_published_before_rng_unlock_even_if_failure_response_is_delayed(monkeypatch):
    import astrolabe.model_execution as execution

    monkeypatch.setenv("ASTROLABE_MODEL_PIPELINE", "1")
    entered = threading.Event()
    prepared = threading.Event()
    unlocked = threading.Event()
    return_failure = threading.Event()
    executed = []
    failing_thread = []

    class PauseAfterUnlock:
        def __init__(self):
            self.lock = threading.RLock()

        def __enter__(self):
            self.lock.acquire()

        def __exit__(self, *args):
            self.lock.release()
            if failing_thread and threading.get_ident() == failing_thread[0]:
                unlocked.set()
                assert return_failure.wait(5)

    monkeypatch.setattr(execution, "_KERNEL_RANDOM_LOCK", PauseAfterUnlock())

    def prepare(payload):
        if payload["index"] == 1:
            assert entered.wait(5)
            prepared.set()
        return payload

    def execute(payload):
        executed.append(payload["index"])
        if payload["index"] == 0:
            failing_thread.append(threading.get_ident())
            entered.set()
            assert prepared.wait(5)
            random.random()
            raise RuntimeError("out of memory")
        pytest.fail("execution passed a quarantined RNG owner")

    random.seed(71)
    state = capture_random_state()
    random.random()
    after_failure = capture_random_state()
    handler = kernel_handler({}, lambda _: (
        KernelStages(prepare, execute, resource="cpu",
                     pipeline_slots=2, rng_free_host_stages=True), {}))
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(handler, request(state, 0))
        following = pool.submit(handler, request(state, 1))
        try:
            assert unlocked.wait(5)
            blocked = following.result(5)
            assert not blocked["ok"] and executed == [0]
        finally:
            return_failure.set()
        failed = first.result(5)
    assert not failed["ok"] and failed["random_state"] == after_failure
