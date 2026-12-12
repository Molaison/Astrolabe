"""Exercise foreground drain and independent command cleanup on Linux, without models."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from astrolabe.runtime.model_daemon import DaemonSpec, OwnedModelDaemon, RequestOutcomeUnknown

PYTHON = [sys.executable, "-B", "-m"]


class Echo:
    """Keep a real request active for a fixed interval after the external stop arrives."""

    def __init__(self, settings):
        self.stopping = threading.Event()

    def close(self):
        self.stopping.set()

    def __call__(self, payload):
        action = payload["action"]
        if action != "warm":
            if not self.stopping.wait(20):
                raise TimeoutError("external stop never arrived")
            if action == "crash":
                os._exit(17)
            time.sleep(6 if action == "drain" else 60)
        return [action, os.getpid()]


def foreground(root, env, action):
    spec = DaemonSpec("cpu-echo", f"scripts.validation.{Path(__file__).stem}:Echo", {})
    path = root / "spec.json"
    path.write_text(json.dumps(asdict(spec)))
    daemon = [*PYTHON, "astrolabe", "daemon"]
    service = subprocess.Popen(
        [*daemon, "serve", "--spec", path], env=env, cwd=root,
        stdout=subprocess.PIPE, text=True,
    )
    try:
        if not select.select([service.stdout], [], [], 30)[0]:
            raise TimeoutError("service did not start")
        ready = json.loads(service.stdout.readline())
        if ready["event"] != "service_ready":
            raise RuntimeError(ready)
        client = OwnedModelDaemon(spec, socket_path=ready["socket"], request_timeout=55)
        pid = ready["status"]["pid"]
        warm = client.request({"action": "warm"})
        with ThreadPoolExecutor(max_workers=1) as pool:
            request = pool.submit(client.request, {"action": action})
            deadline = time.monotonic() + 5
            while not (status := client.status())["active_request"]:
                if time.monotonic() >= deadline:
                    raise TimeoutError("no active request")
                time.sleep(0.02)
            stop = subprocess.run(
                [*daemon, "stop", "--directory", ready["directory"], "--json"],
                cwd=root, env=env, stdout=subprocess.PIPE, text=True, timeout=30,
            )
            events = service.communicate(timeout=40)[0].splitlines()
            try:
                result = request.result()
            except RequestOutcomeUnknown:
                result = "RequestOutcomeUnknown"
    finally:
        if service.poll() is None:
            service.kill()
            service.wait(timeout=5)
    stopped = json.loads(stop.stdout)
    outcome = next(event for event in map(json.loads, events)
                   if event["event"] in {"service_stopped", "service_failed"})
    reason = outcome.get("reason", outcome.get("error_type"))
    lifecycle = json.loads((Path(ready["directory"]) / "lifecycle.json").read_text())
    print(f"daemon {action}: request={result} stop={stop.returncode}/{stopped['state']} "
          f"foreground={service.returncode}/{reason} child={lifecycle['exit_code']}")
    if not (warm == ["warm", pid] and status["pid"] == pid and status["model_load_count"] == 1
            and status["completed_count"] == 1 and lifecycle["pid"] == pid):
        return False
    if action == "drain":
        return (result == ["drain", pid] and stop.returncode == 0 and stopped["actual_rpc"]
                and stopped["state"] == "drained" and stopped["completed_count"] == 2
                and stopped["failed_count"] == 0 and service.returncode == 0
                and reason == "drained" and lifecycle["exit_code"] == 0)
    if not (result == "RequestOutcomeUnknown" and stop.returncode == service.returncode == 2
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
    with tempfile.TemporaryDirectory(prefix="p1-runtime-") as tmp:
        root = Path(tmp)
        env = dict(os.environ, TMPDIR=tmp, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES="",
                   ASTROLABE_RUNTIME_ACTIVE="1")
        env.pop("ASTROLABE_RESOURCE_SOCKET", None)
        results = [independent(root, env, state, finish) for state, finish in (
            ("completed", "exit 0"), ("failed", "exit 7"), ("outcome_unknown", "exec sleep 20"),
        )]
        results.extend(foreground(root, env, action) for action in ("drain", "crash", "stall"))
        print("PASS" if all(results) else "FAIL")
        return int(not all(results))


if __name__ == "__main__":
    raise SystemExit(main())
