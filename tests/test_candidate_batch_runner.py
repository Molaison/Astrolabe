from __future__ import annotations

from dataclasses import replace
import subprocess
import time
from pathlib import Path

import pytest

import astrolabe.cli.main as gh_cli
import astrolabe.experimental.candidate_batch_runner as candidate_batch_runner
from astrolabe.experimental.candidate_batch_runner import (
    CandidateExecutionError,
    CandidatePoolConfig,
    CandidatePoolScheduler,
    CandidateResult,
    CandidateTask,
    ProcessCandidateBatchAdapters,
    ProcessCandidateRunnerConfig,
    run_process_candidate_batch,
)


def _task(candidate_id: str, score: float, delay_s: float = 0.0) -> CandidateTask:
    return CandidateTask(
        candidate_id=candidate_id,
        generation=1,
        payload={"score": score, "delay_s": delay_s},
    )


def _fake_worker(task: CandidateTask) -> CandidateResult:
    payload = dict(task.payload or {})
    delay_s = float(payload.get("delay_s", 0.0) or 0.0)
    if delay_s:
        time.sleep(delay_s)
    if payload.get("error"):
        raise RuntimeError(str(payload["error"]))
    return CandidateResult(
        task=task,
        status="completed",
        score=float(payload["score"]),
        payload={"candidate_id": task.candidate_id},
    )




def test_candidate_pool_max_wait_s_fails_when_no_candidate_finishes() -> None:
    cfg = CandidatePoolConfig(num_candidates=1, min_completed=1, max_wait_s=0.01)
    with pytest.raises(CandidateExecutionError, match="No candidate finished"):
        with CandidatePoolScheduler(cfg, _fake_worker) as scheduler:
            scheduler.submit_generation(1, [_task("slow", 0.9, 0.2)])
            scheduler.collect_until_ready()


def test_candidate_pool_fail_fast_raises_on_failed_candidate() -> None:
    cfg = CandidatePoolConfig(
        num_candidates=1,
        min_completed=1,
        max_wait_s=1.0,
        fail_policy="fail-fast",
    )
    failing = CandidateTask(
        candidate_id="failed",
        generation=1,
        payload={"score": 0.0, "error": "model failed"},
    )
    with CandidatePoolScheduler(cfg, _fake_worker) as scheduler:
        scheduler.submit_generation(1, [failing])
        with pytest.raises(CandidateExecutionError, match="model failed"):
            scheduler.collect_until_ready()




def test_process_candidate_batch_late_previous_generation_drains_not_decides(
    tmp_path: Path,
) -> None:
    config_yaml = tmp_path / "base.yaml"
    config_yaml.write_text(
        "\n".join(
            [
                "task_name: base",
                f"out_dir: {tmp_path / 'runs'}",
                "seed: 10",
                "steps: 5",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    delays = {
        "cand_0001": 0.01,
        "cand_0002": 0.08,
        "cand_0003": 0.15,
        "cand_0004": 0.16,
    }
    scores = {
        "cand_0001": 0.5,
        "cand_0002": 0.99,
        "cand_0003": 0.7,
        "cand_0004": 0.6,
    }
    observed_generation2_sequences: list[dict[str, str]] = []

    def _worker(_config, _base_cfg):
        def _run(task: CandidateTask) -> CandidateResult:
            if task.generation == 2:
                observed_generation2_sequences.append(
                    dict((task.payload or {}).get("sequences") or {})
                )
            time.sleep(delays[task.candidate_id])
            return CandidateResult(
                task=task,
                status="completed",
                score=scores[task.candidate_id],
                payload=candidate_batch_runner.ProcessCandidatePayload(
                    config_yaml="",
                    out_dir="",
                    task_name="",
                    stdout_log="",
                    stderr_log="",
                    sequences={"A": task.candidate_id},
                ),
            )

        return _run

    summary = run_process_candidate_batch(
        ProcessCandidateRunnerConfig(
            config_yaml=config_yaml,
            out_root=tmp_path / "out",
            runner=Path("/tmp/fake-gh-dev"),
            num_candidates=2,
            min_completed=1,
            max_wait_s=1.0,
            decision_rounds=2,
            candidate_steps=2,
        ),
        adapters=ProcessCandidateBatchAdapters(worker_factory=_worker),
    )

    assert summary["selected_candidate_ids"] == ["cand_0001", "cand_0003"]
    assert "cand_0002" in summary["drain_selected_candidate_ids"]
    assert observed_generation2_sequences == [{"A": "cand_0001"}] * 2
