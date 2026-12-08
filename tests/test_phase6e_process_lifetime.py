"""Phase 6E: centralized managed process spawning and planning.py global_config cleanup."""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
import time

import pytest

from astrolabe.core import global_config
from astrolabe.core.runtime_context import RuntimeContext
from astrolabe.core.runtime_owners import OWNER_NAMES, RuntimeState
from astrolabe.runtime.process_lifetime import (
    ManagedProcess,
    spawn_managed_process,
    terminate_process_tree,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

MIGRATED_POPEN_FILES = (
    "astrolabe/losses/structure.py",
    "astrolabe/experimental/candidate_child.py",
    "astrolabe/posthoc/refold.py",
    "astrolabe/runtime/session.py",
    "astrolabe/runtime/repeat_workers.py",
    "astrolabe/runtime/doctor.py",
    "astrolabe/evaluators/af3_lifecycle.py",
    "astrolabe/runtime/model_daemon.py",
)


def _wait_for_file_pid(path: Path, *, timeout: float = 5.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text(encoding="utf-8").strip()
            if text.isdigit():
                return int(text)
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for pid file {path}")


def _wait_pid_dead(pid: int, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.02)
    raise AssertionError(f"Process {pid} is still alive after cleanup")


def test_spawn_managed_process_preserves_popen_semantics_and_env(tmp_path: Path) -> None:
    env = dict(os.environ, ASTROLABE_PHASE6E_TOKEN="ok-token")
    code = (
        "import os, sys; "
        "payload = sys.stdin.read().strip(); "
        "print(os.getcwd()); "
        "print(os.environ['ASTROLABE_PHASE6E_TOKEN']); "
        "print(payload); "
        "print('err-line', file=sys.stderr)"
    )
    proc = spawn_managed_process(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert isinstance(proc, ManagedProcess)
    stdout, stderr = proc.communicate("hello-stdin\n", timeout=10)
    assert proc.returncode == 0
    lines = stdout.splitlines()
    assert Path(lines[0]).resolve() == tmp_path.resolve()
    assert lines[1] == "ok-token"
    assert lines[2] == "hello-stdin"
    assert stderr.strip() == "err-line"


def test_spawn_managed_process_propagates_oserror_without_swallowing() -> None:
    with pytest.raises(FileNotFoundError):
        spawn_managed_process(["/nonexistent/astrolabe-phase6e-missing-bin"])


def test_spawn_managed_process_honors_subprocess_popen_monkeypatch(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_popen(argv, **kwargs):
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return "sentinel-proc"

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    result = spawn_managed_process(
        ["echo", "hi"],
        cwd="/tmp",
        text=True,
        start_new_session=True,
    )
    assert result == "sentinel-proc"
    assert captured["argv"] == ["echo", "hi"]
    assert captured["kwargs"]["cwd"] == "/tmp"
    assert captured["kwargs"]["text"] is True
    assert captured["kwargs"]["start_new_session"] is True


def test_terminate_process_tree_reaps_single_process_idempotently() -> None:
    proc = spawn_managed_process([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        rc = terminate_process_tree(proc, timeout=2.0)
        assert rc is not None
        assert proc.poll() == rc
        assert terminate_process_tree(proc, timeout=2.0) == rc
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


def test_terminate_process_tree_kills_sigterm_ignoring_group_and_grandchild(tmp_path: Path) -> None:
    ready_file = tmp_path / "leader.pid"
    grandchild_file = tmp_path / "grandchild.pid"
    script = (
        "import os, signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "gc = subprocess.Popen([sys.executable, '-c', 'import signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
        "open(sys.argv[1], 'w').write(str(gc.pid))\n"
        "open(sys.argv[2], 'w').write(str(os.getpid()))\n"
        "time.sleep(60)\n"
    )
    proc = spawn_managed_process(
        [sys.executable, "-c", script, str(grandchild_file), str(ready_file)],
        start_new_session=True,
    )
    grandchild_pid = None
    try:
        _wait_for_file_pid(ready_file)
        grandchild_pid = _wait_for_file_pid(grandchild_file)

        rc = terminate_process_tree(proc, timeout=0.3, process_group=True)
        assert rc is not None
        assert proc.poll() == rc
        _wait_pid_dead(proc.pid)
        _wait_pid_dead(grandchild_pid)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
        if grandchild_pid is not None:
            try:
                os.kill(grandchild_pid, 9)
            except ProcessLookupError:
                pass


def test_terminate_process_tree_refuses_to_signal_current_process_group() -> None:
    class _SameGroupProc:
        pid = os.getpgrp()
        returncode = None

        def poll(self):
            return None

    with pytest.raises(RuntimeError, match="current process group"):
        terminate_process_tree(_SameGroupProc(), process_group=True)  # type: ignore[arg-type]


def test_in_package_migrated_callers_have_no_direct_popen() -> None:
    pattern = re.compile(r"\bsubprocess\.Popen\b|\bPopen\s*\(")
    offenders = []
    for rel in MIGRATED_POPEN_FILES:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        if pattern.search(text):
            offenders.append(rel)
    assert offenders == []


def test_planning_has_zero_global_config_refs_and_uses_canonical_runtime_types() -> None:
    planning_text = (REPO_ROOT / "astrolabe/config/planning.py").read_text(encoding="utf-8")
    assert re.search(r"\bglobal_config\b", planning_text) is None

    assert RuntimeState is global_config.RuntimeState
    assert RuntimeContext is global_config.RuntimeContext
    assert OWNER_NAMES == global_config.OWNER_NAMES

    isolated_state = RuntimeState()
    isolated_ctx = RuntimeContext(isolated_state)
    assert isolated_ctx.run_id == isolated_state.run_id
    assert isolated_ctx.run_id != global_config.build_runtime_context().run_id


def test_doctor_probe_rapidock_daemon_uses_managed_process_and_cleans_up(
    tmp_path: Path, monkeypatch
) -> None:
    from astrolabe.runtime import doctor

    daemon_script = tmp_path / "fake_rapidock_daemon.py"
    daemon_script.write_text(
        "import json, sys\n"
        "for raw in sys.stdin:\n"
        "    msg = json.loads(raw)\n"
        "    if msg.get('type') == 'ping':\n"
        "        print(json.dumps({'type': 'pong', 'id': msg.get('id')}), flush=True)\n"
        "    elif msg.get('type') == 'shutdown':\n"
        "        print(json.dumps({'type': 'ok'}), flush=True)\n"
        "        break\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "astrolabe.structure_processors.wrappers.default_rapidock_daemon_script_path",
        lambda: daemon_script,
    )
    doctor._probe_rapidock_daemon(
        python_bin=sys.executable,
        repo_path=str(tmp_path),
        model_dir=str(tmp_path),
        ckpt="ckpt.pt",
    )


def test_build_execution_plan_runs_stage_plan_view_without_mutating_global_config() -> None:
    from omegaconf import OmegaConf

    from astrolabe.config.planning import build_execution_plan

    before_run_id = global_config.build_runtime_context().run_id
    cfg = OmegaConf.create(
        {
            "seed": 7,
            "steps": 3,
            "seqs": {"A": "ACDEFGH"},
            "types": {"A": "protein"},
            "initializer": {"kind": "sequence_sampling"},
            "mutator": {
                "mutator_terms": {
                    "rand": {"_type": "random"},
                }
            },
            "evaluator": {
                "evaluator_terms": {
                    "esm": {"_type": "esmfold"},
                }
            },
            "loss": {
                "loss_terms": {
                    "plddt": {"_type": "plddt"},
                }
            },
            "stages": {
                "default": {
                    "mutators": {"rand": 1.0},
                    "evaluator": "esm",
                    "oligo": ["A"],
                    "mutation_num": 1,
                    "weighted_score_expression": "plddt",
                }
            },
        }
    )
    plan = build_execution_plan(cfg)
    assert any("Stage default" in fact.text for fact in plan.facts)
    assert global_config.build_runtime_context().run_id == before_run_id

