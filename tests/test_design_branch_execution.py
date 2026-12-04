from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import threading

import pytest

from astrolabe.design.branch_execution import BranchExecutor, gather_ordered
from astrolabe.design.branch_types import (
    BranchAction,
    BranchJob,
    BranchMember,
    BranchProposal,
    BranchTerminal,
    BranchingState,
)
from astrolabe.design.types import Blob, Key


def _blob(value: str) -> Blob:
    return Blob(Key(value), "branch-execution-test/v1")


def _member(identifier: int) -> BranchMember:
    return BranchMember(
        id=identifier,
        key=f"member-{identifier}",
        value=_blob(f"member-{identifier}"),
        score=float(identifier),
    )


def _job(
    phase: str,
    identifier: int,
    *,
    seed: int = 7,
    slot: int = 0,
) -> BranchJob:
    parent = _member(0)
    proposal = (
        BranchProposal(
            id=identifier,
            parent_id=parent.id,
            key=f"proposal-{identifier}",
            value=_blob(f"proposal-{identifier}"),
        )
        if phase == "evaluate"
        else None
    )
    return BranchJob(
        phase=phase,
        id=identifier,
        generation=1,
        seed=seed,
        parent=parent,
        proposal=proposal,
        slot=slot,
    )


def _terminal(job: BranchJob) -> BranchTerminal:
    value = (
        BranchProposal(
            id=job.id,
            parent_id=0,
            key=f"result-{job.id}",
            value=_blob(f"result-{job.id}"),
        )
        if job.phase == "propose"
        else _member(job.id)
    )
    return BranchTerminal(job=job, status="completed", value=value)


def test_gather_ordered_refills_freed_slots_and_preserves_input_order() -> None:
    released = threading.Event()
    fourth_started = threading.Event()
    lock = threading.Lock()
    active = 0
    maximum = 0

    def worker(task):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        try:
            if task["id"] == 0:
                assert fourth_started.wait(5)
                released.set()
            if task["id"] == 3:
                assert not released.is_set()
                fourth_started.set()
            return dict(task, payload=f"payload-{task['id']}")
        finally:
            with lock:
                active -= 1

    tasks = tuple(dict(id=index) for index in range(7))
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = gather_ordered(
            pool,
            tasks,
            3,
            worker,
            lambda task: task["id"],
        )

    assert results == [
        dict(task, payload=f"payload-{task['id']}") for task in tasks
    ]
    assert fourth_started.is_set()
    assert maximum <= 3


def test_gather_ordered_rejects_duplicates_before_submission() -> None:
    class Pool:
        def __init__(self) -> None:
            self.calls = []

        def submit(self, worker, task):
            self.calls.append(task)
            future = Future()
            future.set_result(task)
            return future

    pool = Pool()
    with pytest.raises(ValueError, match="duplicate task identity"):
        gather_ordered(
            pool,
            ({"id": 1}, {"id": 1}),
            1,
            lambda task: task,
            lambda task: task["id"],
        )
    assert pool.calls == []


def test_gather_ordered_checks_whole_ready_group_before_refill() -> None:
    class Pool:
        def __init__(self) -> None:
            self.calls = []
            self.result_calls = []

        def submit(self, worker, task):
            self.calls.append(task["id"])
            pool = self

            class ObservedFuture(Future):
                def result(self, timeout=None):
                    pool.result_calls.append(task["id"])
                    return super().result(timeout)

            future = ObservedFuture()
            if task["id"] != 0:
                future.set_exception(RuntimeError("ready group failed"))
            else:
                future.set_result(task)
            return future

    pool = Pool()
    with pytest.raises(RuntimeError, match="ready group failed"):
        gather_ordered(
            pool,
            ({"id": 0}, {"id": 1}, {"id": 2}),
            3,
            lambda task: task,
            lambda task: task["id"],
        )
    assert pool.calls == [0, 1, 2]
    assert pool.result_calls == [0, 1, 2]


def test_restore_rejects_same_job_identity_conflicts() -> None:
    executor = BranchExecutor(
        object(),
        worker=_terminal,
    )
    job = _job("evaluate", 1)
    future = Future()
    executor.restore(job, future)

    with pytest.raises(ValueError, match="conflicts"):
        executor.restore(job, Future())

    differently_seeded = _job("evaluate", 1, seed=8)
    with pytest.raises(ValueError, match="conflicts"):
        executor.restore(differently_seeded, future)
    assert executor.one_pending == {future: job}


def test_all_ready_errors_call_on_error_before_raise_without_resolve() -> None:
    jobs = (_job("propose", 2), _job("evaluate", 3), _job("evaluate", 1))
    submitted: list[str] = []
    resolver_calls = []
    callback_calls: list[tuple[str, str, int]] = []

    class KnownTerminalFailure(RuntimeError):
        pass

    class UnknownFailure(RuntimeError):
        pass

    def submit(pool, job):
        submitted.append(job.identity)
        future = Future()
        if job.identity == "evaluate/1":
            future.set_exception(KnownTerminalFailure("known"))
        elif job.identity == "evaluate/3":
            future.set_exception(UnknownFailure("unknown"))
        else:
            future.set_result({"owner_result": job.identity})
        return future

    def on_error(job, error):
        status = (
            "unknown" if isinstance(error, UnknownFailure) else "failed"
        )
        callback_calls.append(
            (job.identity, status, threading.get_ident())
        )

    def resolve(job, raw):
        resolver_calls.append((job, raw))
        return _terminal(job)

    executor = BranchExecutor(
        object(),
        submit=submit,
        resolve=resolve,
        on_error=on_error,
    )
    caller_thread = threading.get_ident()

    with pytest.raises(KnownTerminalFailure, match="known"):
        executor.perform(
            BranchAction(
                BranchingState(),
                jobs=jobs,
                wait="all",
            )
        )

    assert callback_calls == [
        ("evaluate/1", "failed", caller_thread),
        ("evaluate/3", "unknown", caller_thread),
    ]
    assert resolver_calls == []
    assert executor.observed == {}
    assert len(executor.one_pending) == 3
    assert submitted == ["propose/2", "evaluate/3", "evaluate/1"]


def test_resolved_terminal_must_match_complete_admitted_job() -> None:
    admitted = _job("evaluate", 1, seed=7, slot=0)
    differently_seeded = _job("evaluate", 1, seed=8, slot=0)

    def submit(pool, job):
        future = Future()
        future.set_result({"owner_result": job.identity})
        return future

    executor = BranchExecutor(
        object(),
        submit=submit,
        resolve=lambda job, raw: _terminal(differently_seeded),
    )

    with pytest.raises(ValueError, match="does not match"):
        executor.perform(
            BranchAction(
                BranchingState(),
                jobs=(admitted,),
                wait="all",
            )
        )

    assert list(executor.one_pending.values()) == [admitted]
    assert executor.observed == {}
