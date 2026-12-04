from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from astrolabe import model_execution
from astrolabe.design.collection import CollectionExecutionError, JobResult
from astrolabe.design.fixed_list import (
    FixedTask,
    FixedTaskListPolicy,
    run_fixed_task_list,
)
from astrolabe.design.types import key_for


def _completed(job, payload):
    return JobResult(
        job=job,
        status="completed",
        score=0.0,
        payload=payload,
    )


def test_fixed_list_records_ordinary_failure_and_continues() -> None:
    def worker(job):
        if job.job_id == "bad":
            raise RuntimeError("ordinary terminal failure")
        return _completed(job, "ok")

    result = run_fixed_task_list(
        (FixedTask("bad"), FixedTask("good")),
        worker,
        max_in_flight=1,
    )

    assert [(item.job_id, item.status) for item in result.results] == [
        ("bad", "failed"),
        ("good", "completed"),
    ]
    assert result.results[0].error == "ordinary terminal failure"


def test_fixed_list_synchronous_worker_preserves_python_numpy_rng(
    monkeypatch,
) -> None:
    import random

    random.seed(4101)
    np.random.seed(4102)
    control_thread = threading.get_ident()
    initial = model_execution.capture_random_state()
    observed: list[tuple[str, int]] = []
    restore_calls: list[dict] = []
    worker_waiting = threading.Event()
    transition_window = threading.Event()
    overlap_observed: list[bool] = []
    real_capture = model_execution.capture_random_state
    real_restore = model_execution.restore_random_state

    def spy_capture():
        state = real_capture()
        if worker_waiting.is_set():
            transition_window.set()
            time.sleep(0.05)
        return state

    def spy_restore(state) -> None:
        restore_calls.append(dict(state))
        real_restore(state)

    monkeypatch.setattr(model_execution, "capture_random_state", spy_capture)
    monkeypatch.setattr(model_execution, "restore_random_state", spy_restore)

    def worker(job):
        if threading.get_ident() != control_thread:
            worker_waiting.set()
            if transition_window.wait(5):
                overlap_observed.append(True)
        random.random()
        np.random.random()
        observed.append((job.job_id, threading.get_ident()))
        return _completed(job, job.job_id)

    result = run_fixed_task_list(
        (FixedTask("one"), FixedTask("two")),
        worker,
        worker_execution="synchronous",
    )
    actual = key_for(real_capture())
    real_restore(initial)
    random.random()
    np.random.random()
    random.random()
    np.random.random()
    expected = key_for(real_capture())

    assert [item.payload for item in result.results] == ["one", "two"]
    assert observed == [("one", control_thread), ("two", control_thread)]
    assert overlap_observed == []
    assert restore_calls == []
    assert actual == expected


def test_synchronous_worker_mode_rejects_parallel_execution() -> None:
    with pytest.raises(
        ValueError,
        match="synchronous fixed-list execution requires max_in_flight=1",
    ):
        run_fixed_task_list(
            (FixedTask("one"), FixedTask("two")),
            lambda job: _completed(job, "ok"),
            max_in_flight=2,
            worker_execution="synchronous",
        )


def test_policy_rejects_an_incomplete_collection_without_advancing() -> None:
    from astrolabe.design.collection import ResultCollection
    from astrolabe.design.collection_search import CollectionEvent

    policy = FixedTaskListPolicy(
        (FixedTask("one"), FixedTask("two")),
        batch_size=2,
    )
    state = policy.initial_state()
    action = policy.ask(state)
    state = policy.tell(state, CollectionEvent(action=action))
    drain = policy.ask(state)
    assert drain.kind == "drain"
    partial = ResultCollection(
        collection_index=1,
        trigger="drain",
        results=(_completed(action.jobs[0], "one"),),
        selected=None,
        carried_forward_job_ids=(action.jobs[1].job_id,),
        started_at_s=0.0,
        finished_at_s=1.0,
    )

    with pytest.raises(
        CollectionExecutionError,
        match="incomplete job proof",
    ):
        policy.tell(
            state,
            CollectionEvent(
                action=drain,
                collections=(partial,),
            ),
        )
    assert not policy.finished(state)
