"""CPU acceptance of real wrapper boundaries; all scientific vendors are fake.

The IPC tests use the real broker with a synthetic GPU inventory, never CUDA.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import json
import io
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import uuid

import pytest

import astrolabe.model_execution as execution
from astrolabe.initializers.wrappers import rfd3_worker
from astrolabe.structure_processors.wrappers import placer_daemon, rapidock_daemon


class RecordingClient:
    socket_path = "cpu-test-only"

    def __init__(self):
        self.active = []
        self.events = []
        self.models = []

    @contextmanager
    def lease(self, **kwargs):
        assert not self.active, "a local helper reentered the broker"
        self.active.append(kwargs)
        self.events.append(("enter", kwargs["resource"], kwargs["phase"]))
        try:
            yield SimpleNamespace(device="GPU-synthetic")
        finally:
            self.events.append(("exit", kwargs["resource"], kwargs["phase"]))
            self.active.pop()

    def register_model(self, model_id, **kwargs):
        assert self.active[-1]["phase"] == "load"
        self.models.append((model_id, kwargs))

    def check(self, resource, phase):
        assert len(self.active) == 1
        assert self.active[0]["resource"] == resource
        assert self.active[0]["phase"] == phase


@pytest.fixture
def recorder(monkeypatch):
    client = RecordingClient()
    monkeypatch.setattr(execution, "_resource_client", lambda: client)
    monkeypatch.delenv("ASTROLABE_RESOURCE_SOCKET", raising=False)
    return client


def test_placer_splits_input_and_output_and_releases_on_error(tmp_path, monkeypatch, recorder):
    inputs = []
    failure = [False]
    origin = tmp_path / "PLACER.py"
    origin.write_text("# fake vendor\n")

    class Input:
        def __init__(self):
            recorder.check("cpu", "prepare")
            inputs.append(self)

        def pdb(self, value):
            recorder.check("cpu", "prepare")

        def name(self, value):
            recorder.check("cpu", "prepare")

    class Model:
        def __init__(self):
            recorder.check("gpu", "load")

        def run(self, input_object, nsamples):
            recorder.check("gpu", "execute")
            assert nsamples == 3
            if failure[0]:
                raise ValueError("synthetic PLACER failure")
            return {2: {"prmsd": .3, "model": "model-two"}, 0: {"prmsd": .1, "model": "model-zero"}}

    monkeypatch.setitem(sys.modules, "PLACER", SimpleNamespace(PLACER=Model, PLACERinput=Input, __file__=str(origin)))
    client = placer_daemon.PlacerClient({}, mode="in_process")
    lifecycle = client.metadata["runtime_lifecycle"]
    assert lifecycle["residency"] == "resident_model"
    assert lifecycle["weights_loaded"] is True
    assert lifecycle["gpu_resident"] is None
    assert lifecycle["split_stages"] is True
    path = tmp_path / "input.pdb"
    path.write_text("ATOM\n")
    payload = {"input_file": str(path), "num_samples": 3}
    assert [item["key"] for item in client.predict(payload)] == [2, 0]
    failure[0] = True
    with pytest.raises(RuntimeError, match="synthetic PLACER failure"):
        client.predict(payload)
    assert len(inputs) == 2 and inputs[0] is not inputs[1]
    assert not recorder.active
    client.shutdown()
    # In-process logical close does not establish allocator/PID death.
    assert len(recorder.models) == 1


def test_rapidock_jsonl_does_not_report_ready_after_partial_load(tmp_path, monkeypatch, recorder):
    checkpoint = tmp_path / "fake.pt"
    checkpoint.write_text("fake")

    class Runtime:
        def load(self):
            recorder.check("gpu", "load")
            raise RuntimeError("partial initialization failed")

        def status(self):
            return {"model_ready": True}

    monkeypatch.setattr(rapidock_daemon, "_parse_args", lambda: SimpleNamespace(
        repo_path=str(tmp_path), model_dir=str(tmp_path), ckpt="fake.pt",
        confidence_model_dir=None, confidence_ckpt="fake", device=None,
        isolated_bytecode_prefix=None))
    monkeypatch.setattr(rapidock_daemon, "build_rapidock_runtime", lambda **_: Runtime())
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"type":"ping","id":"p"}\n{"type":"shutdown"}\n'))
    output = io.StringIO()
    monkeypatch.setattr(rapidock_daemon, "_PROTOCOL_STDOUT", output)
    assert rapidock_daemon.main() == 0
    ping = json.loads(output.getvalue().splitlines()[0])
    assert ping["model_ready"] is False
    assert "partial initialization failed" in ping["message"]
    assert not recorder.models and not recorder.active


def test_placer_rejects_cpu_admission_for_upstream_cuda_load(tmp_path, monkeypatch, recorder):
    import torch
    origin = tmp_path / "PLACER.py"
    origin.write_text("# fake vendor\n")

    class Model:
        def __init__(self):
            pytest.fail("an incompatible device request must fail before construction")

        def run(self, input_object, nsamples):
            pass

    class Input:
        pass

    monkeypatch.setitem(sys.modules, "PLACER", SimpleNamespace(PLACER=Model, PLACERinput=Input, __file__=str(origin)))
    monkeypatch.setenv("ASTROLABE_RESOURCE_SOCKET", "synthetic")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(ValueError, match="PLACER selects cuda:0; requested cpu"):
        placer_daemon.create_handler({"torch_device": "cpu"})
    assert not recorder.active and not recorder.models


def test_placer_nonzero_device_is_not_silently_loaded_on_zero(tmp_path, monkeypatch, recorder):
    import torch
    origin = tmp_path / "PLACER.py"
    origin.write_text("# fixed cuda:0 upstream\n")

    class Model:
        def __init__(self):
            pytest.fail("fixed-device upstream must not load on the wrong GPU")

        def run(self, input_object, nsamples):
            pass

    class Input:
        pass

    monkeypatch.setenv("ASTROLABE_RESOURCE_SOCKET", "synthetic")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(execution, "_kernel_random_scope", lambda *args: nullcontext())
    monkeypatch.setitem(sys.modules, "PLACER", SimpleNamespace(PLACER=Model, PLACERinput=Input, __file__=str(origin)))
    lease_devices = []

    def check_available():
        recorder.check("gpu", "load")
        lease_devices.append(recorder.active[0]["device"])
        return True

    monkeypatch.setattr(torch.cuda, "is_available", check_available)
    with pytest.raises(ValueError, match="PLACER selects cuda:0; requested cuda:1"):
        placer_daemon.create_handler({"torch_device": "cuda:1"})
    assert lease_devices == ["cuda:1"]
    assert not recorder.models and not recorder.active


def test_rfd3_distributed_workers_fail_before_unadmitted_ranks(monkeypatch, recorder):
    monkeypatch.setenv("ASTROLABE_RESOURCE_SOCKET", "synthetic")
    monkeypatch.setattr(rfd3_worker, "_load_engine", lambda *args: pytest.fail("distributed engine was constructed"))
    with pytest.raises(ValueError, match="distributed ranks need their own admission"):
        rfd3_worker.daemon_factory({"repo_path": ".", "engine_config": {"devices_per_node": 2}})
    assert not recorder.models and not recorder.active


def test_rapidock_rejects_mixed_default_and_nonzero_device_before_load(tmp_path, monkeypatch, recorder):
    from astrolabe.structure_processors.wrappers import rapidock_runtime
    monkeypatch.setenv("ASTROLABE_RESOURCE_SOCKET", "synthetic")
    monkeypatch.setattr(rapidock_runtime, "_load_inference_class", lambda _: pytest.fail("unsafe device load"))
    runtime = rapidock_runtime.RAPiDockRuntime(
        repo_path=tmp_path, model_dir=tmp_path, ckpt="fake", confidence_model_dir=None,
        confidence_ckpt="fake", device="cuda:1")
    with pytest.raises(ValueError, match="logical cuda:0"):
        runtime.load()
    assert not recorder.models and not recorder.active


@pytest.fixture
def broker(tmp_path, monkeypatch):
    from astrolabe.runtime import admission

    monkeypatch.setattr(admission, "_gpu_lock_directory", lambda: tmp_path)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    gpu_id = "GPU-test-" + uuid.uuid4().hex
    sampler = lambda: [dict(index=0, uuid=gpu_id, total_bytes=1000, free_bytes=1000,
                            utilization=0, processes=[])]
    owner = admission.ResourceBroker(dict(
        devices=[dict(uuid=gpu_id, index=0, vram_bytes=800)], socket_dir=str(tmp_path / "broker"),
        cpu_slots=2, ram_bytes=1000, output_bytes=1000, sample_interval=.02,
        sample_max_age=2, rpc_timeout=2, shutdown_timeout=3,
        telemetry_path=str(tmp_path / "broker.jsonl"),
    ), sampler=sampler).start()
    client = admission.ResourceClient(owner.socket_path)
    # start()/close() own this env var. A monkeypatch here would restore the
    # dead socket after close() and contaminate subsequent test modules.
    monkeypatch.setenv("AUXILIARY_TELEMETRY", str(tmp_path / "broker.jsonl"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    yield client
    deadline = time.monotonic() + 3
    while (client.snapshot()["resident_models"] or client.snapshot()["active"]) and time.monotonic() < deadline:
        time.sleep(.02)
    owner.close()


def _package(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
    directory = path.parent
    while directory.name not in ("src", "vendor"):
        (directory / "__init__.py").touch()
        directory = directory.parent


_AUDIT_SOURCE = '''
import json, os
from pathlib import Path
from astrolabe.runtime.admission import ResourceClient
def check(phase):
    snapshot = ResourceClient.from_env().snapshot()
    assert snapshot["active"] == 1, snapshot
    events = [json.loads(line) for line in Path(os.environ["AUXILIARY_TELEMETRY"]).read_text().splitlines()]
    acquire = [event for event in events if event["event"] == "acquire"][-1]
    assert acquire["pid"] == os.getpid(), acquire
    assert acquire["key"][3] == phase, acquire
    assert (acquire["device"] is None) == (phase in ("prepare", "finalize")), acquire
    with Path(os.environ["AUXILIARY_AUDIT"]).open("a") as handle:
        handle.write(json.dumps({"pid": os.getpid(), "phase": phase}) + "\\n")
'''


def test_rapidock_raw_jsonl_runner_has_only_child_leases(tmp_path, monkeypatch, broker):
    from astrolabe.structure_processors.wrappers.rapidock_runner import RAPiDockRunner
    from astrolabe.model_daemon import RequestOutcomeUnknown

    repo = tmp_path / "vendor"
    repo.mkdir()
    (repo / "aux_audit.py").write_text(_AUDIT_SOURCE)
    _package(repo / "RAPiDock/API.py", '''
from aux_audit import check
class RAPiDockInference:
    def __init__(self, **kwargs):
        check("load")
        self.confidence_model = None
    def run_inference_strict(self, **kwargs):
        check("execute")
        raise ValueError("synthetic request failure")
''')
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "fake.pt").write_text("fake")
    audit = tmp_path / "audit.jsonl"
    monkeypatch.setenv("AUXILIARY_AUDIT", str(audit))
    runner = RAPiDockRunner(dict(python_bin=sys.executable, repo_path=str(repo),
        model_dir=str(model_dir), ckpt="fake.pt", device="cpu", response_cache=False,
        response_cache_dir=str(tmp_path / "cache")))
    protein = tmp_path / "protein.pdb"
    peptide = tmp_path / "peptide.pdb"
    protein.write_text("END\n")
    peptide.write_text("END\n")
    try:
        assert runner.ping() == "pong"
        with pytest.raises(RequestOutcomeUnknown, match="synthetic request failure"):
            runner.dock_candidates(name="case", protein_pdb=str(protein), peptide_pdb=str(peptide))
        # A device exception is not a completion barrier. Keep the fence and
        # resident until the actual child exits, rather than replaying work.
        deadline = time.monotonic() + 2
        while not broker.snapshot()["fenced"] and time.monotonic() < deadline:
            time.sleep(.01)
        assert broker.snapshot()["fenced"] == 1
        rows = [json.loads(line) for line in audit.read_text().splitlines()]
        assert {row["pid"] for row in rows} == {runner._proc.pid}
        assert rows[0]["pid"] != os.getpid()
        assert [row["phase"] for row in rows] == ["load", "execute"]
        assert broker.snapshot()["models"][0]["pid"] == runner._proc.pid
    finally:
        proc = runner._proc
        runner.shutdown()
        if proc is not None:
            proc.wait(timeout=10)
    deadline = time.monotonic() + 3
    while (broker.snapshot()["resident_models"] or broker.snapshot()["active"]) and time.monotonic() < deadline:
        time.sleep(.02)
    assert broker.snapshot()["resident_models"] == broker.snapshot()["active"] == 0
