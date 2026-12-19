"""A signal asks the foreground owner to drain. Only the child can confirm it."""
import json
from pathlib import Path
import signal

import pytest

from test_daemon_cli import (
    _service_env, _start_service, _stop_owned_service, _write_cpu_adapter,
    service_temp_root,
)


@pytest.mark.parametrize(("sig", "close", "exit_code"), [
    (signal.SIGTERM, "os._exit(0)", 0),
    (signal.SIGINT, "os.kill(os.getpid(), signal.SIGKILL)", -signal.SIGKILL),
    (signal.SIGTERM, "raise RuntimeError('controlled close failure')", 1),
])
def test_signal_requires_confirmed_child_drain(tmp_path, service_temp_root, sig, close, exit_code):
    adapter, spec = _write_cpu_adapter(tmp_path)
    with (adapter / "cpu_adapter.py").open("a") as source:
        source.write(f"\nimport os, signal\ndef close(self):\n    {close}\nHandler.close = close\n")
        if exit_code != 1:
            source.write("Handler.__call__ = Handler.infer\n")
    process, master, ready = _start_service(spec, _service_env(adapter, service_temp_root))
    try:
        process.send_signal(sig)
        assert process.wait(timeout=10) == 2
        record = json.loads((Path(ready["directory"]) / "lifecycle.json").read_text())
        assert record["exit_code"] == exit_code
        assert record["status"] == "failed"
        assert record["drained"] is False
        if exit_code == 1:
            assert "controlled close failure" in record["message"]
    finally:
        _stop_owned_service(process, master)
