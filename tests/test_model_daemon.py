from __future__ import annotations

from dataclasses import replace
import json
import math
import os
import socket
import sys
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from astrolabe.model_daemon import (
    DaemonChildExited,
    DaemonSpec,
    DaemonStartupError,
    IdentityMismatch,
    ModelDaemonError,
    OwnedModelDaemon,
    RequestOutcomeUnknown,
    model_identity,
)
from astrolabe.model_execution import model_run_scope
from astrolabe import model_daemon


def test_delayed_spawn_after_timeout_is_reaped(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    real_popen = model_daemon.subprocess.Popen
    def delayed_popen(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return real_popen(*args, **kwargs)
    monkeypatch.setattr(model_daemon.subprocess, "Popen", delayed_popen)
    owner = OwnedModelDaemon(_spec(tmp_path), startup_timeout=0.1)
    try:
        with pytest.raises(DaemonStartupError, match="launch timed out"):
            owner.request({"action": "snapshot"})
        assert entered.is_set()
        owner.shutdown()
        owner.shutdown()
    finally:
        release.set()
        owner._launch_thread.join(timeout=5)
        owner.shutdown()
    assert not owner._launch_thread.is_alive()
    lifecycle = json.loads((owner.temp_dir / "lifecycle.json").read_text())
    assert lifecycle["status"] == "stopped"
    with pytest.raises(ProcessLookupError):
        os.kill(lifecycle["pid"], 0)


def test_ready_owner_keeps_serving_after_its_startup_deadline(tmp_path):
    import sys
    owner = OwnedModelDaemon(_spec(tmp_path, python_bin=sys.executable), startup_timeout=20)
    try:
        first = owner.request({"operation": "describe", "action": "snapshot"})
        owner._startup_deadline = time.monotonic() - 1
        ordinary = owner.request({"action": "snapshot", "value": "continued"})
        described = owner.request({"operation": "describe", "action": "snapshot"})
        assert ordinary["pid"] == described["pid"] == first["pid"]
        assert ordinary["load_count"] == described["load_count"] == 1
        assert ordinary["value"] == "continued"
        assert owner.status()["state"] == "running"
    finally:
        owner.shutdown()


@pytest.mark.skipif(not Path("/proc").exists(), reason="requires Linux procfs")
def test_cancel_loading_owner_stops_process_group_descendant(tmp_path):
    adapter_dir = tmp_path / "adapters"
    adapter_dir.mkdir()
    descendant_pid = tmp_path / "descendant.pid"
    (adapter_dir / "spawn_descendant.py").write_text(
        "import subprocess, sys, time\n"
        "def make(settings):\n"
        "    code = 'import os, signal, sys, time; from pathlib import Path; signal.signal(signal.SIGTERM, signal.SIG_IGN); Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)'\n"
        "    subprocess.Popen([sys.executable, '-c', code, settings['pidfile']])\n"
        "    while True: time.sleep(1)\n", encoding="utf-8")
    spec = DaemonSpec(backend="descendant", factory="spawn_descendant:make",
                      settings={"pidfile": str(descendant_pid)}, python_bin=sys.executable,
                      env={"PYTHONPATH": str(adapter_dir), "CUDA_VISIBLE_DEVICES": ""})
    owner = OwnedModelDaemon(spec, startup_timeout=15)
    errors = []
    def request():
        try:
            owner.request({"operation": "describe"})
        except BaseException as error:
            errors.append(error)
    thread = threading.Thread(target=request)
    thread.start()
    try:
        _wait_for(descendant_pid)
        daemon_pid, child_pid = owner.pid, int(descendant_pid.read_text())
        owner.shutdown()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert errors
        with pytest.raises(ProcessLookupError):
            os.kill(daemon_pid, 0)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            stat_path = Path(f"/proc/{child_pid}/stat")
            try:
                state = stat_path.read_text().split(") ", 1)[1][0]
            except (FileNotFoundError, ProcessLookupError):
                break
            if state == "Z":
                break
            time.sleep(0.02)
        else:
            pytest.fail("owned process-group descendant remains running")
    finally:
        owner.shutdown()


ADAPTER_SOURCE = r'''
from pathlib import Path
import numpy as np
import os
import time

LOAD_COUNT = 0


def _increment(path):
    path = Path(path)
    value = int(path.read_text() or "0") if path.exists() else 0
    path.write_text(str(value + 1))


class Handler:
    def __init__(self, settings):
        global LOAD_COUNT
        LOAD_COUNT += 1
        self.settings = settings

    def infer(self, payload):
        action = payload.get("action")
        if action == "provider":
            return {
                "provider_request": self.settings.get("_provider_request"),
                "pid": os.getpid(),
            }
        if action == "snapshot":
            return {
                "load_count": LOAD_COUNT,
                "pid": os.getpid(),
                "value": payload.get("value"),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            }
        if action == "arrays":
            array = np.asarray(payload["array"])
            return {
                "array": array[:, ::-1].copy(),
                "dtype": str(array.dtype),
                "shape": array.shape,
            }
        if action == "fail":
            raise ValueError("adapter failure")
        if action == "wait":
            Path(payload["started"]).write_text("started")
            release = Path(payload["release"])
            deadline = time.monotonic() + 10
            while not release.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            return {"released": release.exists()}
        if action == "slow_count":
            _increment(payload["counter"])
            time.sleep(0.5)
            return {"count": int(Path(payload["counter"]).read_text())}
        if action == "exit":
            os._exit(17)
        raise ValueError(f"unknown action: {action}")


def make(settings):
    return Handler(settings)


def broken(settings):
    raise RuntimeError("factory failed")
'''


def _spec(tmp_path: Path, **updates) -> DaemonSpec:
    adapter_dir = tmp_path / "adapters"
    adapter_dir.mkdir(exist_ok=True)
    (adapter_dir / "adapter.py").write_text(ADAPTER_SOURCE, encoding="utf-8")
    values = {
        "backend": "cpu-test",
        "factory": "adapter:make",
        "settings": {"variant": "a"},
        "python_bin": sys.executable,
        "env": {
            "PYTHONPATH": str(adapter_dir),
            "CUDA_VISIBLE_DEVICES": "",
        },
    }
    values.update(updates)
    return DaemonSpec(**values)


def _wait_for(path: Path, timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {path}")


def test_attach_is_identity_checked_and_never_stops_owner(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    owner = OwnedModelDaemon(spec, startup_timeout=20)
    attached = None
    try:
        owner.request({"action": "snapshot"})
        socket_path = owner.status()["socket"]
        attached = OwnedModelDaemon(spec, socket_path=socket_path, startup_timeout=20)
        assert attached.request({"action": "snapshot"})["pid"] == owner.pid
        attached.shutdown()
        assert owner.status()["state"] == "running"

        mismatched = OwnedModelDaemon(
            replace(spec, settings={"variant": "b"}),
            socket_path=socket_path,
            startup_timeout=20,
        )
        with pytest.raises(IdentityMismatch):
            mismatched.request({"action": "snapshot"})
        assert owner.status()["state"] == "running"
        lexical_python = replace(spec, python_bin="python3")
        assert model_identity(lexical_python, max_pending=4) != model_identity(spec, max_pending=4)
    finally:
        if attached is not None:
            attached.shutdown()
        owner.shutdown()


def test_timeout_is_outcome_unknown_without_replay(tmp_path: Path) -> None:
    counter = tmp_path / "counter"
    daemon = OwnedModelDaemon(
        _spec(tmp_path),
        startup_timeout=20,
        request_timeout=0.15,
    )
    try:
        with pytest.raises(RequestOutcomeUnknown, match="outcome unknown") as caught:
            daemon.request({"action": "slow_count", "counter": str(counter)})
        assert caught.value.request_id
        assert caught.value.generation == daemon.generation
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not counter.exists():
            time.sleep(0.01)
        time.sleep(0.6)
        assert counter.read_text() == "1"
        daemon.request_timeout = 2
        snapshot = daemon.request({"action": "snapshot"})
        assert snapshot["load_count"] == 1
        assert counter.read_text() == "1"
    finally:
        daemon.shutdown()


@pytest.mark.parametrize("outcome", ["result", "model_error", "disconnect", "send_error"])
def test_drain_waits_for_infer_response_finalization(tmp_path, monkeypatch, outcome):
    send_entered = threading.Event()
    release_send = threading.Event()
    join_entered = threading.Event()
    stop_response_attempted = threading.Event()

    def handle(_payload):
        if outcome == "model_error":
            raise ValueError("model failed")
        return {"released": True}

    server = model_daemon._Server(
        handle, socket_path=tmp_path / "unused.sock", identity="test-identity",
        backend="test", max_pending=1, max_frame_bytes=model_daemon.MAX_FRAME_BYTES,
        parent_pid=None,
    )
    real_send = server._send_bytes
    real_join = server.tasks.join

    def gated_send(connection, frame):
        import pickle
        payload = pickle.loads(frame[8:])
        if payload.get("request_id") == "infer-request":
            send_entered.set()
            assert release_send.wait(5)
            if outcome == "send_error":
                raise BrokenPipeError("injected send failure")
        elif payload.get("request_id") == "stop-request":
            stop_response_attempted.set()
        return real_send(connection, frame)

    def observed_join():
        join_entered.set()
        real_join()

    monkeypatch.setattr(server, "_send_bytes", gated_send)
    monkeypatch.setattr(server.tasks, "join", observed_join)
    infer_client, infer_server = socket.socketpair()
    stop_client, stop_server = socket.socketpair()
    for worker in server.workers:
        worker.start()
    infer_thread = threading.Thread(target=server._handle, args=(infer_server,))
    stop_thread = threading.Thread(target=server._handle, args=(stop_server,))
    try:
        infer_thread.start()
        infer_client.sendall(model_daemon._frame({
            "protocol": model_daemon.PROTOCOL, "identity": server.identity,
            "request_id": "infer-request", "generation": "test-generation",
            "type": "infer", "payload": {},
        }))
        assert send_entered.wait(5)
        if outcome == "disconnect":
            infer_client.close()
        stop_thread.start()
        stop_client.sendall(model_daemon._frame({
            "protocol": model_daemon.PROTOCOL, "identity": server.identity,
            "request_id": "stop-request", "generation": "test-generation",
            "type": "stop",
        }))
        assert join_entered.wait(5)
        assert not stop_response_attempted.wait(0.2)
        assert server.tasks.unfinished_tasks == 1
        assert not server.shutdown_complete.is_set()
    finally:
        release_send.set()
        infer_thread.join(timeout=5)
        stop_thread.join(timeout=5)
        for worker in server.workers:
            worker.join(timeout=5)
        infer_client.close()
        stop_client.close()
    assert not infer_thread.is_alive() and not stop_thread.is_alive()
    assert not any(worker.is_alive() for worker in server.workers)
    assert server.tasks.unfinished_tasks == 0
    assert server.shutdown_complete.is_set()


def test_child_import_failure_reports_cause_without_log_dump(tmp_path):
    daemon = OwnedModelDaemon(_spec(tmp_path, factory="missing_startup_fixture:make"),
                              startup_timeout=5)
    try:
        with pytest.raises(DaemonStartupError,
                           match="ModuleNotFoundError: No module named 'missing_startup_fixture'") as error:
            daemon.request({"action": "snapshot"})
        assert "Traceback" not in str(error.value)
    finally:
        daemon.shutdown()
    lifecycle = json.loads((daemon.temp_dir / "lifecycle.json").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(lifecycle["pid"], 0)


def test_child_death_is_explicit(tmp_path: Path) -> None:
    daemon = OwnedModelDaemon(_spec(tmp_path), startup_timeout=20)
    try:
        with pytest.raises(DaemonChildExited):
            daemon.request({"action": "exit"})
    finally:
        daemon.shutdown()
    assert not daemon.socket_path.exists()
    assert daemon.log_path.exists()


def test_run_scope_stops_owned_children_and_detaches_clients(tmp_path: Path) -> None:
    outer = OwnedModelDaemon(_spec(tmp_path), startup_timeout=20)
    try:
        outer.request({"action": "snapshot"})
        with model_run_scope():
            inner = OwnedModelDaemon(_spec(tmp_path), startup_timeout=20)
            inner.request({"action": "snapshot"})
            attached = OwnedModelDaemon(
                outer.spec,
                socket_path=outer.socket_path,
                startup_timeout=20,
            )
            attached.request({"action": "snapshot"})
        with pytest.raises(ModelDaemonError, match="closed"):
            inner.status()
        assert outer.status()["state"] == "running"
        attached.shutdown()
        assert outer.status()["state"] == "running"
    finally:
        outer.shutdown()
