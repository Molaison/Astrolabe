from __future__ import annotations

import sys
from pathlib import Path

import pytest

from astrolabe.mutators.wrappers.dplm_runner import DPLMRunner


def _make_runner(tmp_path: Path, *, cache_dir: Path, num_samples: int = 4) -> DPLMRunner:
    repo_dir = tmp_path / "dplm_repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    work_dir = tmp_path / "work_dir"
    work_dir.mkdir(parents=True, exist_ok=True)
    return DPLMRunner(
        {
            "python_bin": sys.executable,
            "repo_path": str(repo_dir),
            "daemon": True,
            "num_samples": int(num_samples),
            "work_dir": str(work_dir),
            "response_cache": True,
            "response_cache_dir": str(cache_dir),
        }
    )


def test_dplm_runner_response_cache_persists_between_instances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "cache"
    task = {"name": "A", "masked_sequence": "AB<mask>CD", "num_samples": 1}

    runner1 = _make_runner(tmp_path / "r1", cache_dir=cache_dir, num_samples=3)

    def _fake_infer(task_list):
        outputs = {}
        for task_i in task_list:
            name = str(task_i["name"])
            n = int(task_i.get("num_samples", 1))
            outputs[name] = [f"{name}_CACHED_{i}" for i in range(n)]
        return outputs

    monkeypatch.setattr(runner1, "_infer_tasks_no_cache", _fake_infer)
    first = runner1.design_sequences([task])
    assert first["A"] == ["A_CACHED_0"]

    runner2 = _make_runner(tmp_path / "r2", cache_dir=cache_dir, num_samples=3)
    monkeypatch.setattr(
        runner2,
        "_infer_tasks_no_cache",
        lambda _tasks: pytest.fail("Runner should have used persisted cache instead of inferring again."),
    )
    second = runner2.design_sequences([task])
    assert second["A"] == ["A_CACHED_1"]

    key = runner2._cache_key(task)
    assert runner2._load_cached_samples(key) == ["A_CACHED_2"]
