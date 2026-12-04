from __future__ import annotations

from dataclasses import replace
import subprocess
import time
from pathlib import Path

import pytest

import astrolabe.cli as gh_cli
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


def test_candidate_pool_collects_min_completed_and_carries_straggler() -> None:
    cfg = CandidatePoolConfig(num_candidates=3, min_completed=2, max_wait_s=1.0)
    with CandidatePoolScheduler(cfg, _fake_worker) as scheduler:
        scheduler.submit_generation(
            1,
            [
                _task("fast_best", 0.8, 0.01),
                _task("slow_straggler", 0.9, 0.2),
                _task("fast_worse", 0.5, 0.01),
            ],
        )
        first = scheduler.collect_until_ready()

        assert first is not None
        assert first.trigger == "min_completed"
        assert first.selected is not None
        assert first.selected.candidate_id == "fast_best"
        assert first.carried_forward_candidate_ids == ("slow_straggler",)

        second = scheduler.collect_until_ready()

    assert second is not None
    assert second.trigger == "drain"
    assert second.selected is not None
    assert second.selected.candidate_id == "slow_straggler"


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


def test_process_candidate_batch_raises_when_decision_round_has_no_success(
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

    def _failed_worker(_config, _base_cfg):
        def _run(task: CandidateTask) -> CandidateResult:
            return CandidateResult(task=task, status="failed", error="candidate failed")

        return _run

    with pytest.raises(CandidateExecutionError, match="No successful candidate"):
        run_process_candidate_batch(
            ProcessCandidateRunnerConfig(
                config_yaml=config_yaml,
                out_root=tmp_path / "out",
                runner=Path("/tmp/fake-gh-dev"),
                num_candidates=2,
                min_completed=2,
                max_wait_s=1.0,
                decision_rounds=1,
                candidate_steps=2,
            ),
            adapters=ProcessCandidateBatchAdapters(worker_factory=_failed_worker),
        )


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


def test_candidate_batch_cli_invalid_config_reports_clean_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_yaml = tmp_path / "bad.yaml"
    config_yaml.write_text("task_name: [\n", encoding="utf-8")
    parser = gh_cli._build_parser()
    ns = parser.parse_args(
        [
            "experimental",
            "candidate-batch",
            "--config-yaml",
            str(config_yaml),
            "--out-root",
            str(tmp_path / "out"),
            "--dry-run",
        ]
    )

    with pytest.raises(SystemExit) as exc:
        ns._handler(ns)

    captured = capsys.readouterr()
    assert exc.value.code == 1
    assert "error: failed to load candidate batch config" in captured.err
    assert str(config_yaml) in captured.err
    assert "Traceback" not in captured.err


def test_process_candidate_worker_uses_explicit_candidate_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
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
    base_cfg = candidate_batch_runner._load_base_cfg(config_yaml)
    monkeypatch.setattr(candidate_batch_runner, "_source_manifest", lambda: ())
    monkeypatch.setattr(
        candidate_batch_runner,
        "_asset_manifest",
        lambda _cfg: {"schema": "test-assets/v1", "files": []},
    )
    monkeypatch.setattr(
        candidate_batch_runner,
        "_scientific_config",
        lambda cfg: {"seed": int(cfg.seed), "steps": int(cfg.steps)},
    )
    calls: list[list[str]] = []

    def _fake_run(command, **_kwargs):
        calls.append(command)
        receipt_path = Path(command[command.index("--receipt") + 1])
        receipt = candidate_batch_runner._read_candidate_receipt(receipt_path)
        result = CandidateResult(
            task=CandidateTask(
                candidate_id=receipt.job_id,
                generation=receipt.generation,
                payload={"sequences": receipt.sequences},
            ),
            status="failed",
            error=f"candidate CLI failed; stderr={receipt.stderr_log}",
            payload=candidate_batch_runner.ProcessCandidatePayload(
                config_yaml=receipt.config_yaml,
                out_dir=receipt.out_dir,
                task_name=receipt.task_name,
                stdout_log=receipt.stdout_log,
                stderr_log=receipt.stderr_log,
                sequences=receipt.sequences,
            ),
        )
        candidate_batch_runner._write_candidate_receipt(
            receipt_path,
            replace(
                receipt,
                status="failed",
                error=result.error,
                result=result,
            ),
        )
        return subprocess.CompletedProcess(args=command, returncode=0)

    monkeypatch.setattr(candidate_batch_runner.subprocess, "run", _fake_run)
    worker = candidate_batch_runner.ProcessCandidateWorker(
        ProcessCandidateRunnerConfig(
            config_yaml=config_yaml,
            out_root=tmp_path / "out",
            runner=Path("/tmp/fake-gh-dev"),
            max_wait_s=0.01,
            candidate_steps=2,
            candidate_timeout_s=5.0,
        ),
        base_cfg,
    )

    result = worker(CandidateTask(candidate_id="cand_0001", generation=1))

    assert result.status == "failed"
    assert calls
    assert calls[0][calls[0].index("--timeout-s") + 1] == "5.0"
    assert "stderr.log" in str(result.error)
    assert isinstance(result.payload, candidate_batch_runner.ProcessCandidatePayload)
