from __future__ import annotations

from concurrent.futures import Future
from dataclasses import replace
import threading

import pytest

from astrolabe.design.branch_execution import BranchExecutor
from astrolabe.design.branch_types import (
    BranchEvent,
    BranchJob,
    BranchMember,
    BranchProposal,
    BranchTerminal,
    BranchingState,
)
from astrolabe.design.branching import BranchingPolicy
from astrolabe.design.coordinator import drive
from astrolabe.design.types import Blob, Key, key_for


def _blob(name: str) -> Blob:
    return Blob(Key(key_for(name).digest), "test/branching/v1")


def _member(
    identifier: int,
    *,
    score: float | None = None,
    key: str | None = None,
    context: Key | None = None,
) -> BranchMember:
    member_key = key or f"member-{identifier}"
    return BranchMember(
        id=identifier,
        key=member_key,
        value=_blob(member_key),
        score=float(identifier if score is None else score),
        comparison_context=context,
    )


def _proposal_result(
    job: BranchJob,
    key: str,
    *,
    valid: bool = True,
) -> BranchProposal:
    return BranchProposal(
        id=job.id,
        parent_id=job.parent.id,
        key=key,
        value=_blob(key),
        valid=valid,
        reasons=() if valid else ("invalid-test-proposal",),
    )


def _proposal_terminal(
    job: BranchJob,
    key: str,
    *,
    valid: bool = True,
) -> BranchTerminal:
    return BranchTerminal(
        job=job,
        status="completed",
        value=_proposal_result(job, key, valid=valid),
    )


def _evaluation_terminal(
    job: BranchJob,
    *,
    score: float | None = None,
    context: Key | None = None,
) -> BranchTerminal:
    key = job.proposal.key if job.proposal is not None else "root"
    return BranchTerminal(
        job=job,
        status="completed",
        value=_member(
            job.id,
            score=score,
            key=key,
            context=context,
        ),
    )


def _root_job(policy: BranchingPolicy) -> BranchJob:
    return BranchJob(
        phase="evaluate",
        id=0,
        generation=0,
        seed=policy.evaluation_seed,
    )


def _started(policy: BranchingPolicy) -> BranchingState:
    root = _root_job(policy)
    state = policy.start(root)
    action = policy.ask(state)
    assert action.jobs == (root,)
    state = policy.admit(state, action)
    return policy.tell(state, BranchEvent((_evaluation_terminal(root),)))


def _advance_empty(
    policy: BranchingPolicy,
    state: BranchingState,
) -> BranchingState:
    action = policy.ask(state)
    assert action.jobs == ()
    state = policy.admit(state, action)
    assert policy.tell(state, BranchEvent(())) == state
    return state


def _ready_generation(
    policy: BranchingPolicy,
    *,
    parents: tuple[BranchMember, ...] | None = None,
) -> BranchingState:
    state = _advance_empty(policy, _started(policy))
    if parents is not None:
        state = replace(
            state,
            generation=1,
            parents=parents,
            frontier=parents,
        )
    return state


def _policy(**overrides) -> BranchingPolicy:
    options = dict(
        width=2,
        proposals_per_parent=2,
        max_evaluations=12,
        proposal_cap=20,
        seed=7,
        evaluation_seed=13,
        proposal_batch_size=2,
        evaluation_width=2,
    )
    options.update(overrides)
    return BranchingPolicy(**options)


def test_pipeline_commits_only_contiguous_remaining_proposal_prefix() -> None:
    policy = _policy(pipeline=True, quota_mode="attempts",
                     proposal_batch_size=3, proposals_per_parent=4)
    state = _ready_generation(policy)
    action = policy.ask(state)
    state = policy.admit(state, action)
    first, second, third = action.jobs
    state = policy.tell(state, BranchEvent((_proposal_terminal(second, "child-2"),)))
    assert state.batch == action.jobs
    assert state.queued == ()
    assert policy.ask(state).wait == "any"

    state = policy.tell(state, BranchEvent((_proposal_terminal(first, "child-1"),)))
    assert state.batch == (third,)
    assert tuple(job.proposal.key for job in state.queued) == ("child-1", "child-2")
    state = policy.tell(state, BranchEvent((_proposal_terminal(third, "child-2"),)))
    assert state.batch == ()
    assert state.duplicates == 1
    dispatch = policy.ask(state)
    state = policy.admit(state, dispatch)
    later = policy.ask(state)
    assert tuple(job.id for job in later.jobs) == (4,)
    state = policy.tell(policy.admit(state, later),
                        BranchEvent((_proposal_terminal(later.jobs[0], "child-4"),)))
    assert state.batch == ()
    assert tuple(job.id for job in state.queued) == (3,)
    assert state.queued[0].proposal.key == "child-4"
    assert state.duplicates == 1
    assert state.proposals == 4


def test_pipeline_refusal_prefix_does_not_restart_evaluation_queue() -> None:
    policy = _policy(pipeline=True, quota_mode="attempts")
    state = _ready_generation(policy)
    action = policy.ask(state)
    first, second = action.jobs
    state = policy.tell(policy.admit(state, action),
                        BranchEvent((BranchTerminal(first, "refused"),)))
    assert state.batch == (second,)
    assert state.stop_reason == "native_call_budget"
    assert policy.ask(state).wait == "any"
    state = policy.tell(state, BranchEvent((_proposal_terminal(second, "child-2"),)))
    assert state.batch == ()
    assert state.queued == ()
    assert state.refused == (first,)
    assert state.stop_reason == "native_call_budget"


def test_attempt_quota_consumes_invalid_and_duplicate_slots_without_refill() -> None:
    policy = _policy(quota_mode="attempts")
    state = _ready_generation(policy)

    action = policy.ask(state)
    state = policy.tell(
        policy.admit(state, action),
        BranchEvent(
            (
                _proposal_terminal(action.jobs[0], "invalid", valid=False),
                _proposal_terminal(action.jobs[1], "root"),
            )
        ),
    )

    assert state.counts == ((0, 2),)
    assert state.proposals == 2
    assert state.queued == ()
    assert state.duplicates == 1
    assert state.rejected == 1

    action = policy.ask(state)
    assert action.jobs == ()
    advanced = policy.admit(state, action)
    assert advanced.generation == 2
    next_attempt = policy.ask(advanced)
    assert tuple(job.id for job in next_attempt.jobs) == (3, 4)


def test_global_dedup_precedes_evaluation_and_seen_survives_generation() -> None:
    policy = _policy(
        proposals_per_parent=2,
        proposal_batch_size=2,
        quota_mode="attempts",
    )
    state = _ready_generation(policy)

    proposals = policy.ask(state)
    state = policy.tell(
        policy.admit(state, proposals),
        BranchEvent(
            (
                _proposal_terminal(proposals.jobs[0], "shared-child"),
                _proposal_terminal(proposals.jobs[1], "shared-child"),
            )
        ),
    )
    assert state.duplicates == 1
    assert len(state.queued) == 1
    assert state.seen == ("root", "shared-child")


@pytest.mark.parametrize("quota_mode", ["admitted", "attempts"])
def test_evaluation_room_clips_batch_and_refills_one_attempt_at_a_time(
    quota_mode: str,
) -> None:
    policy = _policy(
        max_evaluations=2,
        proposals_per_parent=3,
        proposal_batch_size=3,
        quota_mode=quota_mode,
    )
    state = _ready_generation(policy)

    first = policy.ask(state)
    assert tuple(job.id for job in first.jobs) == (1,)
    assert first.jobs[0].slot == 0
    state = policy.tell(
        policy.admit(state, first),
        BranchEvent(
            (_proposal_terminal(first.jobs[0], "invalid", valid=False),)
        ),
    )
    assert state.next_evaluation == 1
    assert state.counts == (((0, 1),) if quota_mode == "attempts" else ())

    retry = policy.ask(state)
    assert tuple(job.id for job in retry.jobs) == (2,)
    assert retry.jobs[0].slot == (1 if quota_mode == "attempts" else 0)
    state = policy.tell(
        policy.admit(state, retry),
        BranchEvent((_proposal_terminal(retry.jobs[0], "unique-child"),)),
    )
    assert state.next_evaluation == 2
    assert state.proposals == 2
    assert len(state.queued) == 1

    dispatch = policy.ask(state)
    assert tuple(job.id for job in dispatch.jobs) == (1,)
    state = policy.tell(
        policy.admit(state, dispatch),
        BranchEvent((_evaluation_terminal(dispatch.jobs[0]),)),
    )
    state = policy.admit(state, policy.ask(state))

    assert state.finished
    assert state.stop_reason == "evaluation_budget"
    assert state.proposals == 2


def test_mixed_comparison_contexts_require_reassessment() -> None:
    policy = _policy()
    first = _member(1, context=Key("context-a"))
    second = _member(2, context=Key("context-b"))
    state = BranchingState(
        generation=1,
        next_evaluation=3,
        records=(first, second),
        frontier=(first, second),
        parents=(first, second),
        stop_reason="proposal_cap",
    )

    with pytest.raises(ValueError, match="comparison_context mismatch"):
        policy.ask(state)


def test_refusal_drops_queued_work_and_drains_already_pending_calls() -> None:
    policy = _policy(
        proposals_per_parent=3,
        proposal_batch_size=1,
        evaluation_width=2,
        quota_mode="attempts",
        pipeline=True,
    )
    state = _ready_generation(policy)

    first = policy.ask(state)
    state = policy.tell(
        policy.admit(state, first),
        BranchEvent((_proposal_terminal(first.jobs[0], "child-1"),)),
    )
    dispatch_one = policy.ask(state)
    state = policy.admit(state, dispatch_one)

    second = policy.ask(state)
    state = policy.tell(
        policy.admit(state, second),
        BranchEvent((_proposal_terminal(second.jobs[0], "child-2"),)),
    )
    dispatch_two = policy.ask(state)
    state = policy.admit(state, dispatch_two)

    third = policy.ask(state)
    state = policy.tell(
        policy.admit(state, third),
        BranchEvent((_proposal_terminal(third.jobs[0], "child-3"),)),
    )
    assert len(state.queued) == 1
    queued_evaluation = state.queued[0]
    first_evaluation = dispatch_one.jobs[0]
    second_evaluation = dispatch_two.jobs[0]

    state = policy.tell(
        state,
        BranchEvent(
            (BranchTerminal(first_evaluation, "refused"),)
        ),
    )
    assert state.stop_reason == "native_call_budget"
    assert state.refused == (first_evaluation,)
    assert state.pending == (second_evaluation,)
    assert state.queued == ()
    assert queued_evaluation not in state.queued

    drain = policy.ask(state)
    assert drain.jobs == ()
    state = policy.tell(
        policy.admit(state, drain),
        BranchEvent((_evaluation_terminal(second_evaluation),)),
    )
    state = policy.admit(state, policy.ask(state))
    assert state.finished
    assert state.stop_reason == "native_call_budget"
    assert tuple(member.key for member in state.frontier) == (
        "child-2",
        "root",
    )


def test_proposal_cap_stops_partial_generation_and_cap_error_is_explicit() -> None:
    policy = _policy(
        proposals_per_parent=5,
        proposal_cap=2,
        proposal_batch_size=2,
        quota_mode="attempts",
    )
    state = _ready_generation(policy)
    proposals = policy.ask(state)
    state = policy.tell(
        policy.admit(state, proposals),
        BranchEvent(
            (
                _proposal_terminal(proposals.jobs[0], "child-1"),
                _proposal_terminal(proposals.jobs[1], "child-2"),
            )
        ),
    )
    dispatch = policy.ask(state)
    state = policy.tell(
        policy.admit(state, dispatch),
        BranchEvent(
            (
                _evaluation_terminal(dispatch.jobs[0]),
                _evaluation_terminal(dispatch.jobs[1]),
            )
        ),
    )
    state = policy.admit(state, policy.ask(state))
    assert state.finished
    assert state.stop_reason == "proposal_cap"
    assert tuple(member.id for member in state.frontier) == (2, 1)

    failing = _policy(
        proposals_per_parent=5,
        proposal_cap=2,
        proposal_batch_size=2,
        quota_mode="attempts",
        cap_error=True,
    )
    state = _ready_generation(failing)
    proposals = failing.ask(state)
    state = failing.admit(state, proposals)
    state = failing.tell(
        state,
        BranchEvent(
            (
                _proposal_terminal(proposals.jobs[0], "child-1", valid=False),
                _proposal_terminal(proposals.jobs[1], "child-2", valid=False),
            )
        ),
    )
    with pytest.raises(ValueError, match="proposal cap 2"):
        failing.ask(state)


def test_proposal_request_budget_counts_duplicate_attempts_before_scientific_cap() -> None:
    policy = _policy(
        proposals_per_parent=4,
        proposal_cap=20,
        proposal_request_budget=2,
        proposal_batch_size=2,
        quota_mode="attempts",
    )
    state = _ready_generation(policy)

    proposals = policy.ask(state)
    state = policy.tell(
        policy.admit(state, proposals),
        BranchEvent(
            (
                _proposal_terminal(proposals.jobs[0], "root"),
                _proposal_terminal(proposals.jobs[1], "root"),
            )
        ),
    )

    final = policy.admit(state, policy.ask(state))
    assert final.finished
    assert final.stop_reason == "native_call_budget"
    assert final.proposals == 2
    assert final.duplicates == 2
    assert final.queued == ()
    assert tuple(member.key for member in final.frontier) == ("root",)


def test_pipeline_evaluation_can_unblock_a_later_proposal_batch() -> None:
    policy = _policy(
        width=2,
        proposals_per_parent=4,
        max_evaluations=6,
        proposal_cap=4,
        proposal_batch_size=3,
        evaluation_width=3,
        quota_mode="attempts",
        pipeline=True,
        max_generations=1,
    )
    initial = _ready_generation(policy)

    def terminal_for(job: BranchJob) -> BranchTerminal:
        if job.phase == "propose":
            return _proposal_terminal(job, f"generated-{job.id}")
        return _evaluation_terminal(job, score=float(job.id))

    class Pool:
        def __init__(self) -> None:
            self.calls: list[BranchJob] = []
            self.worker = terminal_for
            self.first_evaluation: Future[object] = Future()
            self.first_evaluation_job: BranchJob | None = None

        def submit(self, worker, job):
            self.calls.append(job)
            if job.phase == "evaluate" and job.id == 1:
                self.first_evaluation_job = job
                return self.first_evaluation
            if job.phase == "propose" and job.id == 4:
                assert self.first_evaluation_job is not None
                self.first_evaluation.set_result(
                    worker(self.first_evaluation_job)
                )
            future = Future()
            future.set_result(worker(job))
            return future

    pool = Pool()
    executor = BranchExecutor(pool, worker=terminal_for)
    outcome: dict[str, object] = {}

    def run_drive() -> None:
        try:
            outcome["value"] = drive(policy, executor, initial)
        except BaseException as error:
            outcome["error"] = error

    thread = threading.Thread(target=run_drive, daemon=True)
    thread.start()
    thread.join(3)
    if thread.is_alive():
        pytest.fail("pipeline deadlocked waiting across proposal/evaluation lanes")
    if "error" in outcome:
        raise outcome["error"]  # type: ignore[misc]

    final = outcome["value"]
    assert isinstance(final, BranchingState)
    assert final.finished
    assert final.stop_reason == "generation_limit"
    assert tuple(member.id for member in final.records) == (0, 1, 2, 3, 4)
    assert final.pending == ()
    assert pool.calls.index(pool.first_evaluation_job) < next(
        index
        for index, job in enumerate(pool.calls)
        if job.phase == "propose" and job.id == 4
    )
