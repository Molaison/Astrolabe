"""Focused tests for the minimal `provenance.json` written by every real run.

Covers the machine-readable metadata collected at run start (version, Git, config
digest, seed, Python/dependency versions, hardware, explicit input file identities)
and the started/completed/failed/interrupted state contract, without running the
pipeline.
"""

from __future__ import annotations

import hashlib
import json
import pathlib

import pytest
from omegaconf import OmegaConf

from astrolabe import app
from astrolabe import run_config_lifecycle as lifecycle
from astrolabe.argparser import parse_arguments

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_provenance(run_dir: pathlib.Path) -> dict:
    return json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))


def test_resolved_config_identity_tracks_environment_without_changing_saved_yaml(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = OmegaConf.create({"out_dir": str(tmp_path), "seed": "${oc.env:ASTROLABE_TEST_SEED}"})
    OmegaConf.save(cfg, tmp_path / "config.yaml")
    before = OmegaConf.to_container(cfg, resolve=False)

    monkeypatch.setenv("ASTROLABE_TEST_SEED", "7")
    first = lifecycle.build_run_provenance(cfg)
    monkeypatch.setenv("ASTROLABE_TEST_SEED", "11")
    second = lifecycle.build_run_provenance(cfg)

    assert first["config"]["sha256"] == second["config"]["sha256"] == _sha256(tmp_path / "config.yaml")
    assert first["config"]["resolved"]["sha256"]
    assert first["config"]["resolved"]["sha256"] != second["config"]["resolved"]["sha256"]
    assert second["config"]["resolved"]["reason"] is None
    assert OmegaConf.to_container(cfg, resolve=False) == before


@pytest.mark.parametrize("value", ["${missing.value}", "???", float("nan"), {1: "value"}])
def test_unavailable_resolved_config_keeps_provenance_and_terminal_state(
    tmp_path: pathlib.Path, value
) -> None:
    cfg = OmegaConf.create({"out_dir": str(tmp_path), "seed": 7, "custom": value})
    OmegaConf.save(cfg, tmp_path / "config.yaml")

    assert lifecycle.start_run_provenance(cfg) == tmp_path / "provenance.json"
    initial = _read_provenance(tmp_path)
    assert initial["config"]["sha256"] == _sha256(tmp_path / "config.yaml")
    assert initial["config"]["resolved"]["sha256"] is None
    assert initial["config"]["resolved"]["reason"]
    lifecycle.finish_run_provenance(cfg, "failed", error=RuntimeError("actual run error"))
    final = _read_provenance(tmp_path)
    assert final["state"] == "failed"
    assert final["error"]["message"] == "actual run error"
    assert final["config"] == initial["config"]


def test_git_provenance_does_not_infer_from_cwd(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # cwd is a real checkout here, but an installed-wheel-like source root has no .git.
    monkeypatch.chdir(_REPO_ROOT)
    record = lifecycle.collect_git_provenance(
        tmp_path / "site-packages" / "astrolabe"
    )

    assert record["available"] is False
    assert record["commit"] is None
    assert record["dirty"] is None
    assert ".git" in record["reason"]


def test_run_pipeline_records_completed_failed_and_interrupted(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = app._load_run_module()
    monkeypatch.setattr(run, "setup_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(run, "_shutdown_pipeline_resources", lambda: None)

    class _StageManager:
        current_evaluator = "eval"

    def _run_once(run_dir: pathlib.Path, failure: BaseException | None) -> dict:
        run_dir.mkdir()
        args = OmegaConf.create(
            {"task_name": run_dir.name, "out_dir": str(run_dir), "seed": 5, "mutator": {}}
        )

        def _parse(cfg):
            # Mirrors the real parse_arguments: started provenance is written first.
            lifecycle.start_run_provenance(args)
            return args

        def _initialize(args):
            if failure is not None:
                raise failure
            return (None, _StageManager(), None)

        monkeypatch.setattr(run, "parse_arguments", _parse)
        monkeypatch.setattr(run, "initialize_pipeline_components", _initialize)
        monkeypatch.setattr(run, "load_or_evaluate_initial", lambda *a, **k: "initial")
        monkeypatch.setattr(run, "run_optimization_loop", lambda *a, **k: None)

        if failure is None:
            run._run_pipeline(OmegaConf.create({}))
        else:
            with pytest.raises(type(failure)):
                run._run_pipeline(OmegaConf.create({}))
        return _read_provenance(run_dir)

    completed = _run_once(tmp_path / "completed", None)
    assert completed["state"] == "completed"
    assert completed["terminal"] is True
    assert [entry["state"] for entry in completed["status_history"]] == [
        "started",
        "completed",
    ]

    failed = _run_once(tmp_path / "failed", RuntimeError("boom"))
    assert failed["state"] == "failed"
    assert failed["error"] == {"type": "RuntimeError", "message": "boom"}

    interrupted = _run_once(tmp_path / "interrupted", KeyboardInterrupt())
    assert interrupted["state"] == "interrupted"
    assert interrupted["state"] != "completed"
    assert "completed" not in [entry["state"] for entry in interrupted["status_history"]]
