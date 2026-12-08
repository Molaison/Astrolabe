"""CPU contracts for real thread-pool scheduling, completion and RPC transport.

These tests do not emulate a GPU or qualify either model's numerical outputs.
"""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
import gc
import threading
import time
import weakref

import pytest

from astrolabe.evaluators.inference_pipeline import Pending, PipelineExecutor, Stage


def resources(stack):
    return {name: stack.enter_context(ThreadPoolExecutor(max_workers=count,
                                                        thread_name_prefix=name))
            for name, count in (('cpu', 2), ('owner', 1), ('io', 2))}


def test_pending_lifetime_ends_even_when_completion_future_is_retained():
    class Buffer:
        pass

    completion = Future()
    dispatched = threading.Event()
    refs = []

    def dispatch(value):
        buffer = Buffer()
        refs.append(weakref.ref(buffer))
        dispatched.set()
        return Pending(value, completion, keepalive=buffer)

    with ExitStack() as stack:
        pools = resources(stack)
        with PipelineExecutor(pools, max_pending=1) as pipeline:
            result = pipeline.submit([Stage('dispatch', 'owner', dispatch)], 3)
            assert dispatched.wait(2)
            assert refs[0]() is not None
            completion.set_result(None)
            assert result.result(timeout=2) == 3
    gc.collect()
    assert refs[0]() is None


@pytest.mark.parametrize('asynchronous', [False, True])
def test_errors_finalize_and_shutdown_drains(asynchronous):
    finalized = threading.Event()
    release = threading.Event()
    shutdown_done = threading.Event()
    caught = []

    def fail(value):
        def operation():
            return int(value)
        return Pending(value, operation) if asynchronous else operation()

    def finalize(value, error):
        caught.append(error)
        finalized.set()
        assert release.wait(3)

    with ExitStack() as stack:
        pools = resources(stack)
        supervisor = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        pipeline = PipelineExecutor(pools, max_pending=2)
        failed = pipeline.submit([Stage('parse', 'owner', fail)], 'invalid', finalize=finalize)
        assert finalized.wait(2)
        valid = pipeline.submit([Stage('sum', 'cpu', sum)], [3, 5])

        def shutdown():
            pipeline.shutdown()
            shutdown_done.set()

        stopped = supervisor.submit(shutdown)
        try:
            assert valid.result(timeout=2) == 8
            assert not shutdown_done.wait(0.05)
        finally:
            release.set()
        with pytest.raises(ValueError):
            failed.result(timeout=2)
        stopped.result(timeout=2)
        assert isinstance(caught[0], ValueError)
        with pytest.raises(RuntimeError, match='closed'):
            pipeline.submit([], None)


def test_telemetry_failure_does_not_lose_pending_or_strand_shutdown():
    completion = Future()
    dispatched = threading.Event()
    def broken_event(record):
        raise OSError('injected telemetry failure')
    def dispatch(value):
        dispatched.set()
        return Pending(value, completion)
    with ExitStack() as stack:
        pools = resources(stack)
        pipeline = PipelineExecutor(pools, max_pending=1, on_event=broken_event)
        future = pipeline.submit([Stage('dispatch','owner',dispatch)], 42)
        assert dispatched.wait(2) and not future.done()
        completion.set_result(None)
        assert future.result(timeout=2) == 42
        pipeline.shutdown()
        assert pipeline.telemetry_errors >= 3
