"""Exercise foreground drain and independent command cleanup on Linux, without models."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from astrolabe.evaluators.contract import EvaluationDispatchReceipt
from astrolabe.runtime.model_daemon import (
    PROTOCOL, DaemonDisconnected, DaemonRequestCancelled, DaemonRequestFailed, DaemonSpec,
    OwnedModelDaemon, RequestOutcomeUnknown, _read_frame, _send_frame,
)
from astrolabe.runtime.model_execution import EvaluatorRequestQueue

PYTHON = [sys.executable, "-B", "-m"]
DAEMON = [*PYTHON, "astrolabe", "daemon"]
LARGE_REPLY = 4 * 1024 * 1024


def wait_for(condition, description):
    deadline = time.monotonic() + 15
    while not condition():
        if time.monotonic() >= deadline:
            raise TimeoutError(description)
        time.sleep(0.02)


class Echo:
    """The caller releases the active request after observing the external stop."""

    def __init__(self, settings):
        self.root = Path(settings["root"])
        self.case = settings["case"]
        self.active = False

    def close(self):
        (self.root / "close").write_text("active" if self.active else "idle")
        if self.active:
            raise RuntimeError("closed during an active call")
        if self.case == "close_error":
            raise RuntimeError("controlled close failure")

    def __call__(self, payload):
        action = payload["action"]
        if action == "large":
            return bytes(LARGE_REPLY)
        if action == "warm" and self.case == "log_error":
            with open("/dev/full", "wb", buffering=0) as full:
                os.dup2(full.fileno(), sys.stdout.fileno())
        if action in {"drain", "crash", "stall"}:
            self.active = True
            (self.root / "entered").touch()
            wait_for((self.root / "release").exists, "external stop never arrived")
            if action == "crash":
                os._exit(17)
            time.sleep(6 if action == "drain" else 60)
            self.active = False
        return [action, os.getpid()]


def request_error(call):
    try:
        call()
    except (DaemonRequestFailed, RequestOutcomeUnknown) as error:
        return error
    raise AssertionError("unexpected request success")


def damaged_reply(client, root, payload, field):
    """Relay a real rejection, dropping or changing just one receipt field."""
    path = root / field
    payload = {**payload, "_queue_receipt": {**payload["_queue_receipt"], "request_id": field}}
    with socket.socket(socket.AF_UNIX) as listener, ThreadPoolExecutor(1) as pool:
        listener.settimeout(5)
        listener.bind(str(path))
        path.chmod(0o600)
        listener.listen(1)
        caller = OwnedModelDaemon(client.spec, socket_path=path, max_pending=1, request_timeout=5)
        future = pool.submit(caller.request, payload)
        with listener.accept()[0] as downstream, socket.socket(socket.AF_UNIX) as upstream:
            upstream.settimeout(5)
            downstream.settimeout(5)
            upstream.connect(str(client.socket_path))
            _send_frame(upstream, _read_frame(downstream))
            response = _read_frame(upstream)
            if field == "client_sequence":
                response.pop(field, None)
            else:
                response[field] = "different-input"
            _send_frame(downstream, response)
        return request_error(future.result)


def full_queue(client, root):
    receipt = EvaluationDispatchReceipt("extra", "evaluation", 0, 7, "cpu-input", "queued")
    payload = {"action": "extra", "_queue_receipt": {
        "request_id": receipt.request_id, "client_sequence": receipt.sequence,
        "evaluation_request_id": receipt.evaluation_request_id, "seed": receipt.seed,
        "input_identity": receipt.input_identity, "device": "cpu",
    }}
    plain = request_error(lambda: client.request({"action": "extra"}))
    queue = EvaluatorRequestQueue(max_pending=1, device="cpu")
    try:
        rejected = request_error(lambda: queue.call(receipt, lambda: client.request(payload)))
        entry, = queue.receipts
    finally:
        queue.shutdown()
    duplicate = request_error(lambda: client.request({
        "action": "extra", "_queue_receipt": {"request_id": "pending"},
    }))
    damaged = [damaged_reply(client, root, payload, field)
               for field in ("client_sequence", "input_identity")]
    accepted = client.status()["request_count"]
    print(f"daemon full: plain={type(plain).__name__} receipt={type(rejected).__name__} "
          f"queue={entry['status']} admitted={accepted} duplicate={type(duplicate).__name__} "
          f"damaged={[type(error).__name__ for error in damaged]}")
    return (type(plain) is type(rejected) is DaemonRequestFailed
            and entry["status"] == "failed" and not entry["outcome_unknown"]
            and entry["daemon_sequence"] is None and accepted == 3
            and rejected.request_id == receipt.request_id and rejected.client_sequence == 0
            and rejected.input_identity == receipt.input_identity
            and all(isinstance(error, RequestOutcomeUnknown) for error in [duplicate, *damaged]))


def manage(root, env, command, directory=None):
    args = [*DAEMON, command, "--json"]
    if directory is not None:
        args.extend(["--directory", directory])
    run = subprocess.run(args, cwd=root, env=env, stdout=subprocess.PIPE, text=True, timeout=30)
    return run.returncode, json.loads(run.stdout)


def check_discovery(root, env, ready):
    auto_code, auto = manage(root, env, "status")
    code, explicit = manage(root, env, "status", ready["directory"])
    unrelated = root / "ad-unrelated"
    unrelated.mkdir(mode=0o700)
    directory = Path(ready["directory"])
    shutil.copy(directory / "spec.json", unrelated)
    record = json.loads((directory / "lifecycle.json").read_text())
    record["socket"] = str(unrelated / "model.sock")
    (unrelated / "lifecycle.json").write_text(json.dumps(record))
    refused, _ = manage(root, env, "status", unrelated)
    print(f"daemon discovery: automatic={len(auto['daemons'])} explicit={code} "
          f"unrelated={refused} error={explicit.get('error')}")
    return (auto_code == code == 0 and refused == 2
            and directory.parent != Path(env["TMPDIR"])
            and len(os.fsencode(ready["socket"])) <= 100
            and all(len(data["daemons"]) == 1
                    and data["daemons"][0]["directory"] == ready["directory"]
                    and data["daemons"][0]["pid"] == ready["status"]["pid"]
                    and data["daemons"][0]["generation_verified"]
                    and data["daemons"][0]["ready"] for data in (auto, explicit)))


def listener_closed(client):
    try:
        client.status()
    except DaemonDisconnected:
        return True
    return False


def blocked_output_stop(client, root, env):
    # Leave the reply unread until stop has closed the listener.
    with socket.socket(socket.AF_UNIX) as reader, ThreadPoolExecutor(1) as pool:
        reader.settimeout(10)
        reader.connect(str(client.socket_path))
        _send_frame(reader, {
            "protocol": PROTOCOL, "identity": client.identity, "generation": client.generation,
            "type": "infer", "request_id": "large", "payload": {"action": "large"},
        })
        wait_for(lambda: client.status()["output_frame_bytes"] > LARGE_REPLY, "no blocked output")
        status = client.status()
        stop = pool.submit(manage, root, env, "stop", client.socket_path.parent)
        wait_for(lambda: listener_closed(client), "listener still open")
        early = (root / "close").exists()
        response = _read_frame(reader)
        ok = (not early and status["inflight_requests"] == 1
              and response["request_id"] == "large" and response["result"] == bytes(LARGE_REPLY))
        return status, f"closed_before_read={early}", stop.result(), ok


def active_stop(client, root, env, action):
    with ThreadPoolExecutor(3) as pool:
        request = pool.submit(client.request, {"action": action})
        wait_for((root / "entered").exists, "no active request")
        status = client.status()
        ok = bool(status["active_request"])
        if action == "drain":
            pending = pool.submit(client.request, {
                "action": "pending", "_queue_receipt": {"request_id": "pending"},
            })
            wait_for(lambda: client.status()["queue_depth"] == 1, "no pending request")
            ok = full_queue(client, root) and ok
        stop = pool.submit(manage, root, env, "stop", client.socket_path.parent)
        try:
            wait_for(lambda: listener_closed(client), "stop did not close the listener")
        finally:
            (root / "release").touch()
        try:
            result = request.result()
        except RequestOutcomeUnknown:
            result = "RequestOutcomeUnknown"
        if action == "drain":
            cancelled = request_error(pending.result)
            ok = isinstance(cancelled, DaemonRequestCancelled) and ok
        return status, result, stop.result(), ok


def foreground(tmp, env, action):
    root = tmp / action
    root.mkdir(mode=0o700)
    if action == "long_path":
        deep = root / ("t" * 110)
        deep.mkdir()
        env = dict(env, TMPDIR=str(deep))
    spec = DaemonSpec("cpu-echo", f"scripts.validation.{Path(__file__).stem}:Echo",
                      {"root": str(root), "case": action})
    path = root / "spec.json"
    path.write_text(json.dumps({**asdict(spec), "max_pending": 1}))
    service = subprocess.Popen(
        [*DAEMON, "serve", "--spec", path], env=env, cwd=root,
        stdout=subprocess.PIPE, text=True,
    )
    fallback = None
    try:
        if not select.select([service.stdout], [], [], 30)[0]:
            raise TimeoutError("service did not start")
        ready = json.loads(service.stdout.readline())
        if ready["event"] != "service_ready":
            raise RuntimeError(ready)
        directory = Path(ready["directory"])
        client = OwnedModelDaemon(spec, socket_path=ready["socket"], max_pending=1,
                                  request_timeout=55)
        pid = ready["status"]["pid"]
        if not directory.is_relative_to(tmp):
            if json.loads((directory / "spec.json").read_text())["settings"] != spec.settings:
                raise RuntimeError("unexpected fallback directory")
            fallback = directory
        warm = client.request({"action": "warm"})
        if action == "output":
            status, result, (code, stopped), ok = blocked_output_stop(client, root, env)
        elif action in {"drain", "crash", "stall"}:
            status, result, (code, stopped), ok = active_stop(client, root, env, action)
        else:
            result = warm
            status = client.status()
            ok = action != "long_path" or check_discovery(root, env, ready)
            code, stopped = manage(root, env, "stop", directory)
            if action == "long_path" and code and "must start with" in stopped["error"]:
                # The old CLI rejects this directory before sending a stop.
                client.request_stop()
        events = service.communicate(timeout=40)[0].splitlines()
        lifecycle = json.loads((directory / "lifecycle.json").read_text())
        ok = ok and not client.socket_path.exists()
    finally:
        if service.poll() is None:
            service.kill()
            service.wait(timeout=5)
        if fallback is not None:
            shutil.rmtree(fallback)
    outcome = next(event for event in map(json.loads, events)
                   if event["event"] in {"service_stopped", "service_failed"})
    reason = outcome.get("reason", outcome.get("error_type"))
    close = (root / "close").read_text() if (root / "close").exists() else None
    print(f"daemon {action}: request={result} stop={code}/{stopped['state']} "
          f"foreground={service.returncode}/{reason} child={lifecycle['exit_code']} "
          f"close={close} telemetry={stopped.get('last_telemetry_error')} "
          f"error={stopped.get('error')}", flush=True)
    if not (ok and warm == ["warm", pid] and status["pid"] == pid and status["model_load_count"] == 1
            and status["completed_count"] == 1 and lifecycle["pid"] == pid):
        return False
    if action == "close_error":
        return (close == "idle" and code == service.returncode == 2
                and stopped["state"] == "error" and stopped["actual_rpc"]
                and "controlled close failure" in stopped["error"]
                and reason != "drained" and lifecycle["exit_code"] != 0)
    if action in {"drain", "output", "long_path", "log_error"}:
        if action == "log_error":
            ok = (stopped.get("telemetry_error_count", 0) > 0
                  and stopped.get("last_telemetry_error") == "OSError")
        if action == "drain":
            ok = result == ["drain", pid] and stopped.get("cancelled_count") == 1
        completed = 2 if action in {"drain", "output"} else 1
        return (ok and close == "idle" and code == 0 and stopped["actual_rpc"]
                and stopped["state"] == "drained" and stopped["completed_count"] == completed
                and stopped["failed_count"] == 0 and service.returncode == 0
                and reason == "drained" and lifecycle["exit_code"] == 0)
    if not (result == "RequestOutcomeUnknown" and code == service.returncode == 2
            and stopped["state"] == "error" and reason != "drained"):
        return False
    if action == "crash":
        return reason == "child_failed" and lifecycle["exit_code"] == 17
    return "outcome unknown" in stopped["error"] and lifecycle["exit_code"] != 0


def independent(root, env, expected, finish):
    output = root / expected
    manifest = root / "commands.json"
    report = root / f"{expected}.json"
    manifest.write_text(json.dumps({
        "schema": "astrolabe.independent-commands/1",
        "command_timeout_seconds": 1,
        "commands": [{
            "identity": expected, "output_dir": str(output),
            "argv": ["sh", "-c", f"sleep 3 & echo $$ $!; {finish}"],
        }],
    }))
    run = subprocess.run(
        [*PYTHON, "astrolabe.runtime", "--manifest", manifest, "--report", report],
        cwd=root, env=env, timeout=30,
    )
    leader, child = map(int, (output / "stdout.log").read_text().split())
    try:
        stat = Path(f"/proc/{child}/stat").read_text().rsplit(")", 1)[1].split()
        live = stat[0] not in {"Z", "X"}
        if live and int(stat[2]) == leader:
            os.kill(child, signal.SIGTERM)
    except (FileNotFoundError, ProcessLookupError):
        live = False
    receipt = json.loads(report.read_text())
    result, = receipt["results"]
    print(f"runtime {expected}: exit={run.returncode} state={result['state']} "
          f"leader={result['returncode']} descendant_live={live}")
    return (not live and result["state"] == result["identity"] == expected
            and result == json.loads((output / "command_result.json").read_text())
            and result["returncode"] == {"completed": 0, "failed": 7, "outcome_unknown": -15}[expected]
            and receipt["all_completed"] == (expected == "completed")
            and run.returncode == int(expected != "completed"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daemon-only", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="p1-runtime-") as tmp:
        root = Path(tmp)
        env = dict(os.environ, TMPDIR=tmp, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES="",
                   ASTROLABE_RUNTIME_ACTIVE="1")
        env.pop("ASTROLABE_RESOURCE_SOCKET", None)
        results = [] if args.daemon_only else [independent(root, env, state, finish) for state, finish in (
            ("completed", "exit 0"), ("failed", "exit 7"), ("outcome_unknown", "exec sleep 20"),
        )]
        results.extend(foreground(root, env, action) for action in (
            "drain", "output", "close_error", "long_path", "log_error", "crash", "stall",
        ))
        print("PASS" if all(results) else "FAIL")
        return int(not all(results))


if __name__ == "__main__":
    raise SystemExit(main())
