"""Identity guards at the shared pool boundary, independent of worker receipts."""

from dataclasses import replace

import pytest

from astrolabe.design.collection import (
    CollectionConfig,
    CollectionExecutionError,
    CompletionPool,
    InlineExecutor,
    Job,
    JobResult,
)
from astrolabe.design.runtime import OutcomeUnknown


def _pool(worker, **kwargs):
    return CompletionPool(
        CollectionConfig(num_jobs=1, min_completed=1, max_wait_s=1),
        worker,
        executor_factory=InlineExecutor,
        **kwargs,
    )


@pytest.mark.parametrize("state", ["pending", "completed", "failed", "admitted"])
def test_duplicate_job_is_rejected_before_new_prefix_dispatch(state):
    job = Job("original", generation=1)
    executed, admitted = [], []

    def worker(request):
        executed.append(request)
        if state == "failed":
            raise ValueError("worker failed")
        return 0.5

    def admission(request):
        admitted.append(request)
        if state == "admitted":
            return JobResult(job=request, score=0.5)
        return None

    with _pool(worker, admission=admission) as pool:
        pool.submit_generation(1, [job])
        if state in {"completed", "failed"}:
            pool.collect_until_ready()
        before = (list(admitted), list(executed))
        with pytest.raises(CollectionExecutionError, match="already submitted"):
            pool.submit_generation(1, [Job("new", generation=1), job])
        assert (admitted, executed) == before
        if state in {"pending", "admitted"}:
            pool.collect_until_ready()
        with pytest.raises(CollectionExecutionError, match="already submitted"):
            pool.submit_generation(1, [job])








@pytest.mark.parametrize("foreign", [Job("other", 1), Job("submitted", 2)])
@pytest.mark.parametrize("status", ["completed", "failed"])
@pytest.mark.parametrize("collect", ["collect_until_ready", "drain"])
def test_foreign_worker_result_is_failed_under_submitted_identity(foreign, status, collect):
    job = Job("submitted", 1)
    observed = []
    with _pool(
        lambda request: JobResult(foreign, status=status, score=100, payload="foreign"),
        terminal_observed=lambda request, result: observed.append((request, result)),
    ) as pool:
        pool.submit_generation(1, [job])
        result = getattr(pool, collect)()
        collection = result[0] if collect == "drain" else result
        assert collection.selected is None
        failed, = collection.failed
        assert failed.job is job
        assert failed.score is None and failed.payload is None
        assert "identity" in failed.error
        assert observed == [(job, failed)]
        assert pool.collect_until_ready(target_generation=2) is None
