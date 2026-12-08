"""Exercise real JSONL pipes and owned Linux processes without model weights."""
from __future__ import annotations

from contextlib import suppress
from dataclasses import replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from astrolabe.evaluators.wrappers import rf3
from astrolabe.runtime.model_daemon import RequestOutcomeUnknown
from astrolabe.runtime.stdio_daemon import json_line_request, stop_owned_stdio_process


def _worker(program, frames):
    return subprocess.run(
        [sys.executable, "-u", "-c", program],
        input=frames, capture_output=True, text=True, timeout=20,
    )


def test_shared_jsonl_isolates_stdio_and_binds_every_reply_through_eof():
    child = _worker(
        r'''
import os
import sys
from astrolabe.runtime.stdio_daemon import serve_json_lines

sys.set_int_max_str_digits(640)

def handle(message):
    print("python noise")
    os.write(1, b"native noise\n")
    if message["id"] == "raise":
        raise RuntimeError("handler failed")
    if message["id"] == "unencodable":
        return {"value": object()}
    message["id"] = "mutated in handler"
    return {"type": "result", "id": "wrong reply id", "value": message["value"]}

raise SystemExit(serve_json_lines(handle))
''',
        '\n{"id":"raise"}\n{broken\n[]\n{"id":' + "1" * 641
        + '}\n{"id":"unencodable"}\n{"id":"last","value":7}\n',
    )
    assert child.returncode == 0, child.stderr
    error, malformed, not_object, invalid_number, unencodable, result = map(json.loads, child.stdout.splitlines())
    assert error == {"type": "error", "id": "raise", "error_type": "RuntimeError", "message": "handler failed"}
    assert malformed["type"] == "error" and malformed["error_type"] == "JSONDecodeError"
    assert malformed["id"] is None
    assert not_object == {"type": "error", "id": None, "error_type": "ValueError",
                          "message": "JSONL request must be an object."}
    assert invalid_number["id"] is None and invalid_number["error_type"] == "ValueError"
    assert unencodable["id"] == "unencodable" and unencodable["error_type"] == "TypeError"
    assert result == {"type": "result", "id": "last", "value": 7}
    assert child.stderr.count("python noise") == child.stderr.count("native noise") == 3


def test_dplm_daemon_keeps_legacy_control_frames_and_disconnect_on_infer_error():
    program = r'''
import os
from astrolabe.mutators.wrappers import dplm_daemon as daemon

def load(settings):
    os.write(1, b"load diagnostic\n")
    def handler(message):
        return {"metadata": {"device": "cpu"}}
    return handler

def infer(handler, message):
    assert message["seed"] == 17
    if message["id"] == "fault":
        raise RuntimeError("native fixture failure")
    handler.last_runtime = {"model_id": "fixture"}
    return [{"name": "A", "samples": ["ACD"]}]

daemon.create_handler = load
daemon.protocol_infer = infer
daemon._seed_everything = lambda seed: None
raise SystemExit(daemon.main())
'''
    controls = _worker(program, '{broken\n{"type":"ping","id":"legacy"}\n'
                        '{"type":"infer","id":"one","seed":17}\n{"type":"shutdown","id":"end"}\n')
    assert controls.returncode == 0, controls.stderr
    invalid, unsupported, result, shutdown = map(json.loads, controls.stdout.splitlines())
    assert invalid.keys() == {"type", "message"} and invalid["message"].startswith("invalid json:")
    assert unsupported == {"type": "error", "message": "unknown type: ping"}
    assert result == {"type": "result", "id": "one", "results": [{"name": "A", "samples": ["ACD"]}],
                      "metadata": {"device": "cpu"}, "runtime": {"model_id": "fixture"}}
    assert shutdown == {"type": "ok", "message": "bye"}
    assert "load diagnostic" in controls.stderr

    failure = _worker(program, '{"type":"infer","id":"fault","seed":17}\n')
    assert failure.returncode != 0 and failure.stdout == ""
    assert "native fixture failure" in failure.stderr


def test_custom_scientific_type_fences_an_unproven_error():
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", '''
from astrolabe.runtime.stdio_daemon import serve_json_lines
def fail(request):
    raise RuntimeError("unproven failure")
serve_json_lines(fail)
'''],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True,
    )
    try:
        with pytest.raises(RequestOutcomeUnknown, match="unproven failure") as caught:
            json_line_request(proc, {"type": "score_states", "id": "score-1"},
                              timeout=5, scientific_types={"score_states"})
        assert caught.value.request_id == "score-1"
        assert caught.value.generation == str(proc.pid)
    finally:
        stop_owned_stdio_process(proc)


_GROUP_DAEMON = r'''
import json
import os
from pathlib import Path
import signal
import sys
import time

root = Path(__file__).parent
if os.fork() == 0:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    # Do not keep the protocol pipe open if the leader exits mid-frame.
    for fd in (0, 1, 2):
        os.close(fd)
    info = root / "descendant.tmp"
    info.write_text(str(os.getpid()))
    info.rename(root / "descendant.pid")
    time.sleep(15)
    os._exit(0)

mode = (root / "mode").read_text()
if mode == "proton":
    print(json.dumps({"type": "ready", "model_load_count": 1,
                      "device": "cpu", "pid": os.getpid()}), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if request["type"] == "shutdown":
        print('{"type":"ok","message":"bye"}', flush=True)
        break
    with (root / "issued.jsonl").open("a") as stream:
        stream.write(line)
    if mode.startswith("partial"):
        sys.stdout.write('{"type": "result",')
        sys.stdout.flush()
        if mode == "partial-eof":
            break
    elif mode in {"wrong-id", "missing-structure"}:
        response_id = "stale" if mode == "wrong-id" else request["id"]
        print(json.dumps({"type": "result", "status": "success", "id": response_id}), flush=True)
    time.sleep(10)
'''


def _group_daemon(tmp_path, mode):
    script = tmp_path / "daemon.py"
    script.write_text(_GROUP_DAEMON)
    (tmp_path / "mode").write_text(mode)
    return script


def _descendant_pid(tmp_path):
    path = tmp_path / "descendant.pid"
    deadline = time.monotonic() + 5
    while not path.exists():
        assert time.monotonic() < deadline, "daemon descendant did not start"
        time.sleep(0.01)
    return int(path.read_text())


def _rf3_runner(tmp_path, monkeypatch, script):
    monkeypatch.delenv("ASTROLABE_MODEL_PROVIDERS", raising=False)
    monkeypatch.delenv("ROSETTAFOLD3_OPT", raising=False)
    runner = rf3.RF3RunnerService({"python_bin": sys.executable, "request_timeout": 0.5})
    runner.daemon_script_path = script
    prepared = tmp_path / "input.json"
    prepared.write_text('{"name":"example"}')
    return runner, rf3.RF3RunnerRequest("rf3-fixture", prepared, tmp_path / "out", [], [], {})


def test_rf3_submits_two_requests_to_the_same_noisy_resident_daemon(tmp_path, monkeypatch, capfd):
    monkeypatch.delenv("ASTROLABE_RESOURCE_SOCKET", raising=False)
    trace = tmp_path / "rf3.trace.jsonl"
    monkeypatch.setenv("ASTROLABE_MODEL_REQUEST_TRACE_PATH", str(trace))
    package = tmp_path / "vendor" / "src" / "rf3" / "inference_engines"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").touch()
    (package / "__init__.py").touch()
    (package / "rf3.py").write_text(r'''
import os
from pathlib import Path

class RF3InferenceEngine:
    def initialize(self):
        print("RF3 fixture load")
    def run(self, inputs, out_dir, template_selection, **kwargs):
        os.write(1, b"RF3 fixture infer\n")
        Path(out_dir, "example_model.cif").write_text(template_selection[0])
''')
    runner, request = _rf3_runner(tmp_path, monkeypatch, Path(rf3.__file__).with_name("rf3_daemon.py"))
    runner.base_config["repo_path"] = str(tmp_path / "vendor")
    runner.request_timeout = 20
    first = replace(request, request_id="first", template_selection=["A"])
    second = replace(request, request_id="second", template_selection=["B"], output_dir=tmp_path / "second")
    try:
        for expected, call in zip(("A", "B"), (first, second), strict=True):
            reply = runner.submit(call)
            assert reply.status == "success" and reply.request_id == call.request_id
            assert reply.predicted_structure_path.read_text() == expected
        proc = runner._proc
    finally:
        runner.shutdown()
    assert proc.poll() is not None and runner._proc is None
    evidence = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [row["request_id"] for row in evidence] == ["first", "second"]
    assert {row["model_pid"] for row in evidence} == {proc.pid}
    assert len({row["runtime"]["lifecycle"]["model_id"] for row in evidence}) == 1
    output = capfd.readouterr()
    assert output.out == ""
    assert output.err.count("RF3 fixture load") == 1 and output.err.count("RF3 fixture infer") == 2


@pytest.mark.skipif(sys.platform != "linux", reason="owned process groups use Linux procfs")
@pytest.mark.parametrize(("mode", "cause"), [
    ("timeout", TimeoutError),
    ("partial", TimeoutError),
    ("partial-eof", EOFError),
    ("wrong-id", ValueError),
    ("missing-structure", FileNotFoundError),
])
def test_rf3_partial_or_unproven_reply_is_fenced_and_owned_group_stops(
    tmp_path, monkeypatch, mode, cause,
):
    runner, request = _rf3_runner(tmp_path, monkeypatch, _group_daemon(tmp_path, mode))
    descendant = None
    try:
        proc = runner._ensure_daemon()
        descendant = _descendant_pid(tmp_path)
        assert os.getpgid(proc.pid) == os.getpgid(descendant) == proc.pid
        with pytest.raises(RequestOutcomeUnknown) as caught:
            runner.submit(request)
        assert isinstance(caught.value.__cause__, cause)
        assert caught.value.request_id == request.request_id
        assert caught.value.generation == str(proc.pid)
        with pytest.raises(RequestOutcomeUnknown) as retry:
            runner.submit(request)
        assert retry.value is caught.value
        issued, = map(json.loads, (tmp_path / "issued.jsonl").read_text().splitlines())
        assert issued["id"] == request.request_id and issued["type"] == "infer"
        assert "request_timeout" not in issued["config"]

        runner.shutdown()
        assert runner._proc is None and proc.poll() is not None
        assert proc.stdin.closed and proc.stdout.closed
        stat = Path(f"/proc/{descendant}/stat")
        try:
            state = stat.read_text().rsplit(")", 1)[1].split()[0]
        except FileNotFoundError:
            pass
        else:
            assert state == "Z", "descendant still capable of executing after shutdown"
        descendant = None
        with pytest.raises(RequestOutcomeUnknown) as after_shutdown:
            runner.submit(request)
        assert after_shutdown.value is caught.value
    finally:
        runner.shutdown()
        if descendant is not None:
            with suppress(ProcessLookupError):
                os.kill(descendant, signal.SIGKILL)


def test_rf3_failed_cleanup_keeps_original_process_until_explicit_retry(tmp_path, monkeypatch):
    script = tmp_path / "idle.py"
    script.write_text("import sys\nsys.stdin.read()\n")
    runner, request = _rf3_runner(tmp_path, monkeypatch, script)
    proc = runner._ensure_daemon()

    def fail_wait(*, timeout):
        raise OSError("injected wait fault")

    try:
        with monkeypatch.context() as fault:
            fault.setattr(proc, "wait", fail_wait)
            with pytest.raises(OSError, match="injected wait fault"):
                runner.shutdown()
            assert runner._proc is proc and not proc.stdin.closed and not proc.stdout.closed
            blocked = runner.submit(request)
            assert blocked.status == "failed" and "cleanup is unresolved" in blocked.error
    finally:
        runner.shutdown()
    assert runner._proc is None and proc.poll() is not None


@pytest.mark.skipif(sys.platform != "linux", reason="requires a Linux subreaper")
def test_proton_graceful_close_reaps_group_descendant_after_leader_exits(tmp_path, monkeypatch):
    script = _group_daemon(tmp_path, "proton")
    monkeypatch.delenv("ASTROLABE_RESOURCE_SOCKET", raising=False)
    # A dedicated subreaper makes the assertion independent of host PID 1.
    child = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(script)],
        text=True, capture_output=True, timeout=30,
    )
    assert child.returncode == 0, child.stderr


def _check_proton_reaping(script):
    import ctypes
    from astrolabe.mutators.wrappers.proton_pottsmpnn_runner import ProtonPottsMPNNRunner

    # PR_SET_CHILD_SUBREAPER: adopt this test's orphan after the leader exits.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "could not become test subreaper")
    root = script.parent
    engine = root / ProtonPottsMPNNRunner._ENGINE_REL
    engine.parent.mkdir(parents=True)
    engine.touch()
    checkpoint = root / "fixture.ckpt"
    checkpoint.touch()
    runner = ProtonPottsMPNNRunner({
        "python_bin": sys.executable, "repo_path": str(root), "checkpoint_path": str(checkpoint),
        "hbplus_bin": sys.executable, "output_dir": str(root / "output"), "device": "cpu",
        "daemon_script_path": str(script), "startup_timeout": 5,
    })
    descendant = None
    try:
        proc = runner._ensure_daemon()
        descendant = _descendant_pid(root)
        assert os.getpgid(proc.pid) == os.getpgid(descendant) == proc.pid
        runner.close()
        assert proc.returncode == 0, "leader did not acknowledge graceful shutdown"
        assert runner._closed and runner._proc is None
        reaped, status = os.waitpid(descendant, os.WNOHANG)
        assert reaped == descendant, "daemon descendant still alive after graceful shutdown"
        descendant = None
        assert os.waitstatus_to_exitcode(status) == -signal.SIGKILL
    finally:
        runner.close()
        if descendant is not None:
            with suppress(ProcessLookupError):
                os.kill(descendant, signal.SIGKILL)
            os.waitpid(descendant, 0)


if __name__ == "__main__":
    _check_proton_reaping(Path(sys.argv[1]))
