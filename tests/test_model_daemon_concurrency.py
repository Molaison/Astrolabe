"""CPU-only transport contracts; no scientific model or RNG qualification."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
import pytest

from astrolabe.runtime.model_daemon import (
    MAX_FRAME_BYTES,
    PROTOCOL,
    DaemonRequestFailed,
    DaemonDisconnected,
    DaemonSpec,
    IdentityMismatch,
    OwnedModelDaemon,
    RequestOutcomeUnknown,
    _Server,
    _read_frame,
    _send_frame,
)


ADAPTER = '''
import json
import os
from pathlib import Path
import threading
import time

class Handler:
    def __init__(self, settings):
        self.directory = Path(settings["directory"])
        self.barrier = threading.Barrier(2)
        if "declaration" in settings:
            self.max_concurrency = settings["declaration"]

    def __call__(self, payload):
        token = payload["token"]
        def marker(name):
            return self.directory / (name + "-" + token)
        with marker("calls").open("a") as handle:
            handle.write("call\\n")
        marker("entered").touch()
        try:
            if payload.get("barrier"):
                self.barrier.wait(timeout=10)
                marker("crossed").touch()
            if payload.get("wait", True):
                deadline = time.monotonic() + 15
                while not marker("release").exists():
                    if (self.directory / "release-all").exists():
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError("test gate was not released")
                    time.sleep(0.005)
            if payload.get("fail"):
                raise ValueError("failure-" + token)
            return {"token": token, "pid": os.getpid(), "values": payload.get("values")}
        finally:
            marker("exited").touch()

def make(settings):
    with Path(settings["factory_events"]).open("a") as handle:
        handle.write(json.dumps({"event": "factory_initialized", "pid": os.getpid()}) + "\\n")
    return Handler(settings)
'''

_UNDECLARED = object()


def _wait(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("timed out waiting for transport test condition")


def _marker(directory, kind, token):
    return directory / f"{kind}-{token}"


@contextmanager
def _owner(tmp_path, declaration=_UNDECLARED, *, max_pending=4, pipeline="0"):
    (tmp_path / "transport_adapter.py").write_text(ADAPTER)
    settings = {"directory": str(tmp_path), "factory_events": str(tmp_path / "factory.jsonl")}
    if declaration is not _UNDECLARED:
        settings["declaration"] = declaration
    spec = DaemonSpec(
        backend="cpu-transport-test",
        factory="transport_adapter:make",
        settings=settings,
        python_bin=sys.executable,
        env={"PYTHONPATH": str(tmp_path), "CUDA_VISIBLE_DEVICES": "",
             "ASTROLABE_RESOURCE_SOCKET": "", "ASTROLABE_MODEL_OWNER": "daemon"},
    )
    if pipeline is not None:
        spec.env["ASTROLABE_MODEL_PIPELINE"] = pipeline
    daemon = OwnedModelDaemon(spec, startup_timeout=20, shutdown_timeout=20,
                              max_pending=max_pending)
    pool = ThreadPoolExecutor(max_workers=8)
    try:
        daemon.status()
        yield daemon, pool
    finally:
        (tmp_path / "release-all").touch()
        pool.shutdown(wait=True)
        daemon.shutdown()


def _submit(pool, daemon, token, *, request_id=None, timeout=10, **payload):
    return pool.submit(daemon._exchange,
                       {"type": "infer", "request_id": request_id or token,
                        "payload": {"token": token, **payload}}, timeout=timeout)


def test_failure_and_colliding_request_ids_are_isolated_by_generation(tmp_path):
    with _owner(tmp_path, 2) as (daemon, pool):
        attached = OwnedModelDaemon(daemon.spec, socket_path=daemon.socket_path,
                                    max_pending=daemon.max_pending)
        try:
            good = _submit(pool, daemon, "good", request_id="same-id", barrier=True)
            bad = _submit(pool, attached, "bad", request_id="same-id", barrier=True, fail=True)
            _wait(lambda: all(_marker(tmp_path, "crossed", token).exists()
                              for token in ("good", "bad")))
            assert daemon.generation != attached.generation
            assert daemon.status()["active_requests"] == ["same-id", "same-id"]
            _marker(tmp_path, "release", "bad").touch()
            with pytest.raises(DaemonRequestFailed, match="failure-bad") as error:
                bad.result(10)
            assert error.value.remote_type == "ValueError"
            assert not good.done()
            status = daemon.status()
            assert status["active_requests"] == ["same-id"]
            assert status["failed_count"] == 1 and status["completed_count"] == 0
            _marker(tmp_path, "release", "good").touch()
            response = good.result(10)
            assert response["request_id"] == "same-id"
            assert response["generation"] == daemon.generation
            assert response["result"]["token"] == "good"
            for token in ("good", "bad"):
                assert _marker(tmp_path, "calls", token).read_text().splitlines() == ["call"]
            assert daemon.request({"token": "after", "wait": False})["token"] == "after"
        finally:
            attached.shutdown()


def test_inherited_pipeline_flag_cannot_attach_to_serial_owner(tmp_path, monkeypatch):
    monkeypatch.setenv("ASTROLABE_MODEL_PIPELINE", "0")
    with _owner(tmp_path, pipeline=None) as (daemon, _):
        monkeypatch.setenv("ASTROLABE_MODEL_PIPELINE", "1")
        attached = OwnedModelDaemon(daemon.spec, socket_path=daemon.socket_path)
        try:
            assert attached.identity != daemon.identity
            with pytest.raises(IdentityMismatch):
                attached.status()
            assert daemon.status()["worker_count"] == 1
        finally:
            attached.shutdown()




@contextmanager
def _socket_transport(tmp_path, handler, *, max_pending=1, io_timeout=2,
                      max_frame_bytes=MAX_FRAME_BYTES):
    """Exercise the transport with small socket buffers and explicit cleanup."""
    server = _Server(handler, socket_path=tmp_path / "toy.sock", identity="toy",
                     backend="cpu-toy", max_pending=max_pending,
                     max_frame_bytes=max_frame_bytes, parent_pid=None,
                     io_timeout=io_timeout)
    clients = []
    pool = ThreadPoolExecutor(max_workers=server.max_connections + 2)

    def connect(kind=None, request_id="toy-request", **payload):
        client, connection = socket.socketpair()
        client.settimeout(5)
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1024)
        clients.append(client)
        future = pool.submit(server._handle, connection)
        if kind is not None:
            _send_frame(client, dict(protocol=PROTOCOL, identity="toy", type=kind,
                                    request_id=request_id, generation=request_id,
                                    payload=payload))
        return client, future

    for worker in server.workers:
        worker.start()
    try:
        yield server, connect
    finally:
        for client in clients:
            client.close()
        if not server.workers_stopped:
            # Input and output deadlines reclaim any remaining connection slots.
            _wait(lambda: server._status()["connection_count"] == 0)
            client, future = connect("stop", "cleanup")
            try:
                _read_frame(client)
            except (DaemonDisconnected, ConnectionError):
                # Deliberately tiny frame limits can preclude the stop receipt.
                pass
            future.result(10)
        pool.shutdown(wait=True)
        for client in clients:
            client.close()
        assert server.tasks.unfinished_tasks == 0
        assert server._status()["inflight_requests"] == 0
        assert server._status()["connection_count"] == 0
        assert server._status()["output_responses"] == 0
        assert server._status()["output_frame_bytes"] == 0
        assert all(not worker.is_alive() for worker in server.workers)












def test_disconnect_after_sent_inference_is_unknown_with_identity_and_no_replay(tmp_path):
    endpoint = tmp_path / "dropped.sock"
    tmp_path.chmod(0o700)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(endpoint))
    endpoint.chmod(0o600)
    listener.listen(1)
    spec = DaemonSpec(backend="cpu-toy", factory="json:dumps", settings={})
    attached = OwnedModelDaemon(spec, socket_path=endpoint)
    requests = []

    def drop_response():
        connection, _ = listener.accept()
        with connection:
            requests.append(_read_frame(connection))
            # Simulate a delivery deadline after part of a large response.
            connection.sendall((512 * 1024).to_bytes(8, "big") + b"partial")

    peer = threading.Thread(target=drop_response)
    peer.start()
    try:
        with pytest.raises(RequestOutcomeUnknown, match="disconnected after send") as error:
            attached._exchange({"type": "infer", "request_id": "one", "payload": {}}, timeout=2)
        peer.join(5)
        assert not peer.is_alive()
        assert error.value.request_id == "one"
        assert error.value.generation == attached.generation
        assert len(requests) == 1
        assert requests[0]["identity"] == attached.identity
        assert requests[0]["generation"] == attached.generation
    finally:
        listener.close()
        attached.shutdown()
